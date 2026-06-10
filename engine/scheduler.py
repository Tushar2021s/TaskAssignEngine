"""
engine/scheduler.py
====================
Real-time Task Assignment Engine.

This is the central nervous system of the whole project — it ties
together the greedy algorithm (Phase 2) and NSGA-II (Phase 3) into a
live platform that processes tasks as they arrive.

ARCHITECTURE
------------

  ┌─────────────┐     submit_task()      ┌──────────────────┐
  │  Task stream │ ──────────────────────▶│  Priority queue  │ (min-heap, EDF)
  └─────────────┘                         └────────┬─────────┘
                                                   │ run_cycle()
                                          ┌────────▼─────────┐
  ┌─────────────┐   register_worker()    │  Dispatch engine  │
  │ Worker pool │ ──────────────────────▶│  - Smart router   │
  └─────────────┘                         │  - Greedy / NSGA2 │
                                          └────────┬─────────┘
                                                   │
                                          ┌────────▼─────────┐
                                          │  Assignment store │
                                          │  + Metrics        │
                                          └──────────────────┘

KEY DESIGN DECISIONS
--------------------
1. Priority queue = min-heap ordered by deadline (EDF scheduling).
   Proven optimal for minimising deadline misses when capacity allows.

2. Smart algorithm router: the engine decides greedy vs NSGA-II
   per-task based on budget and complexity. High-stakes tasks get
   NSGA-II's Pareto-optimal solution; routine tasks get greedy's
   sub-millisecond speed.

3. Thread-safe: a single RLock guards all mutable state.
   The engine can receive new tasks while a dispatch cycle runs.

4. Simulation mode: run_simulation() replays a list of tasks in
   Poisson-arrival order, measuring throughput and latency under
   controlled load — used by the benchmarker in Phase 5.

ALGORITHM ROUTING HEURISTIC
----------------------------
  Use NSGA-II when ALL of the following hold:
    • task.budget        ≥ NSGA2_BUDGET_THRESHOLD   (worth the compute cost)
    • task.complexity    ≥ NSGA2_COMPLEXITY_THRESHOLD
    • eligible workers   ≥ NSGA2_MIN_POOL_SIZE       (need diversity)
    • time_to_deadline   ≥ NSGA2_MIN_TTD_SECONDS     (enough time to run it)
  Otherwise: greedy.

  This mirrors the real-world trade-off from the professor's 2021 TETC paper:
  "budget and deadline aware task assignment" — tight deadlines force greedy.
"""

from __future__ import annotations

import heapq
import threading
import time
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Deque, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'algorithms'))

from models import Worker, Task, Assignment, TaskStatus, WorkerStatus, PlatformSnapshot
from greedy import greedy_assign_deadline, _is_eligible
from nsga2_optimizer import nsga2_assign, select_solution


# ---------------------------------------------------------------------------
# Routing thresholds — tune these for your platform
# ---------------------------------------------------------------------------

NSGA2_BUDGET_THRESHOLD    = 30.0   # credits — only use NSGA-II for valuable tasks
NSGA2_COMPLEXITY_THRESHOLD = 3     # complexity score (1–5)
NSGA2_MIN_POOL_SIZE        = 10    # need enough workers for genetic diversity
NSGA2_MIN_TTD_SECONDS      = 300   # 5 min — don't run NSGA-II if deadline is imminent
NSGA2_POP_SIZE             = 60    # smaller population for engine (speed vs quality)
NSGA2_N_GEN                = 35    # fewer generations in engine (real-time constraint)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class CycleMetrics:
    """Stats from one dispatch cycle."""
    cycle_id:         int
    timestamp:        float
    tasks_processed:  int
    tasks_assigned:   int
    tasks_expired:    int
    tasks_failed:     int
    greedy_used:      int
    nsga2_used:       int
    cycle_latency_ms: float   # wall time for the whole cycle
    avg_quality:      float
    avg_cost:         float
    queue_depth:      int     # tasks still pending after cycle


@dataclass
class EngineMetrics:
    """
    Cumulative metrics across the full engine lifetime.
    Updated after every dispatch cycle.
    """
    total_tasks_submitted:  int   = 0
    total_tasks_assigned:   int   = 0
    total_tasks_expired:    int   = 0
    total_tasks_failed:     int   = 0
    total_greedy_calls:     int   = 0
    total_nsga2_calls:      int   = 0

    # Latency tracking (per-assignment, milliseconds)
    _latencies: List[float]  = field(default_factory=list)

    # Quality tracking
    _qualities: List[float]  = field(default_factory=list)

    # Throughput tracking (assignments per second per cycle)
    _throughputs: List[float] = field(default_factory=list)

    # Cycle history
    cycles: List[CycleMetrics] = field(default_factory=list)

    # Engine start time
    started_at: float = field(default_factory=time.time)

    def record_assignment(self, a: Assignment):
        self._latencies.append(a.latency_ms)
        self._qualities.append(a.expected_quality)

    def record_cycle(self, m: CycleMetrics):
        self.cycles.append(m)
        if m.cycle_latency_ms > 0 and m.tasks_assigned > 0:
            tps = m.tasks_assigned / (m.cycle_latency_ms / 1000)
            self._throughputs.append(tps)

    # ------------------------------------------------------------------
    # Derived statistics
    # ------------------------------------------------------------------

    @property
    def assignment_rate(self) -> float:
        """Fraction of submitted tasks that were successfully assigned."""
        if self.total_tasks_submitted == 0:
            return 0.0
        return self.total_tasks_assigned / self.total_tasks_submitted

    @property
    def latency_p50(self) -> float:
        return statistics.median(self._latencies) if self._latencies else 0.0

    @property
    def latency_p95(self) -> float:
        if not self._latencies:
            return 0.0
        s = sorted(self._latencies)
        return s[int(len(s) * 0.95)]

    @property
    def latency_p99(self) -> float:
        if not self._latencies:
            return 0.0
        s = sorted(self._latencies)
        return s[int(len(s) * 0.99)]

    @property
    def avg_quality(self) -> float:
        return sum(self._qualities) / len(self._qualities) if self._qualities else 0.0

    @property
    def peak_throughput(self) -> float:
        return max(self._throughputs) if self._throughputs else 0.0

    @property
    def avg_throughput(self) -> float:
        return sum(self._throughputs) / len(self._throughputs) if self._throughputs else 0.0

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self.started_at

    def summary(self) -> str:
        lines = [
            "=" * 56,
            " ENGINE METRICS SUMMARY",
            "=" * 56,
            f"  Uptime          : {self.uptime_seconds:.1f}s",
            f"  Tasks submitted : {self.total_tasks_submitted:,}",
            f"  Tasks assigned  : {self.total_tasks_assigned:,} "
            f"({self.assignment_rate:.1%})",
            f"  Tasks expired   : {self.total_tasks_expired:,}",
            f"  Algorithm split : Greedy={self.total_greedy_calls} "
            f"| NSGA-II={self.total_nsga2_calls}",
            "",
            f"  Latency p50     : {self.latency_p50:.3f} ms",
            f"  Latency p95     : {self.latency_p95:.3f} ms",
            f"  Latency p99     : {self.latency_p99:.3f} ms",
            "",
            f"  Avg quality     : {self.avg_quality:.3f}",
            f"  Avg throughput  : {self.avg_throughput:,.0f} tasks/sec",
            f"  Peak throughput : {self.peak_throughput:,.0f} tasks/sec",
            "=" * 56,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Engine
# ---------------------------------------------------------------------------

class TaskAssignmentEngine:
    """
    Real-time crowdsourcing task assignment engine.

    Usage
    -----
    engine = TaskAssignmentEngine(workers)
    engine.submit_task(task)          # add a task
    assignments = engine.run_cycle()  # process queue once
    print(engine.metrics.summary())   # view stats
    """

    def __init__(
        self,
        workers:       Optional[List[Worker]] = None,
        algorithm:     str   = "auto",   # "greedy" | "nsga2" | "auto"
        nsga2_strategy: str  = "balanced",
        verbose:       bool  = False,
    ):
        """
        Parameters
        ----------
        workers        : initial worker pool (can add more later)
        algorithm      : which algorithm to force. "auto" = smart routing
        nsga2_strategy : solution-selection strategy when NSGA-II is used
        verbose        : print cycle summaries
        """
        # Task queue: min-heap of (deadline, sequence_num, Task)
        # sequence_num breaks ties deterministically
        self._task_heap:   List[Tuple]   = []
        self._seq_counter: int           = 0

        # Worker pool: fast O(1) lookup by worker_id
        self._worker_pool: Dict[str, Worker] = {}

        # Assignment store
        self._assignments: Dict[str, Assignment] = {}

        # Metrics
        self.metrics = EngineMetrics()
        self._cycle_count = 0

        # Config
        self.algorithm      = algorithm
        self.nsga2_strategy = nsga2_strategy
        self.verbose        = verbose

        # Thread safety
        self._lock = threading.RLock()

        # Register initial worker pool
        if workers:
            for w in workers:
                self.register_worker(w)

    # ------------------------------------------------------------------
    # Public API: task submission
    # ------------------------------------------------------------------

    def submit_task(self, task: Task):
        """Add a task to the priority queue. Thread-safe."""
        with self._lock:
            self._seq_counter += 1
            # Heap entry: (deadline, seq_num, task)
            # seq_num ensures stable ordering when deadlines are equal
            heapq.heappush(self._task_heap, (task.deadline, self._seq_counter, task))
            self.metrics.total_tasks_submitted += 1

    def submit_batch(self, tasks: List[Task]):
        """Add many tasks at once. More efficient than repeated submit_task()."""
        with self._lock:
            for task in tasks:
                self._seq_counter += 1
                heapq.heappush(self._task_heap,
                               (task.deadline, self._seq_counter, task))
            self.metrics.total_tasks_submitted += len(tasks)

    # ------------------------------------------------------------------
    # Public API: worker management
    # ------------------------------------------------------------------

    def register_worker(self, worker: Worker):
        """Add a worker to the pool. Thread-safe."""
        with self._lock:
            self._worker_pool[worker.worker_id] = worker

    def deregister_worker(self, worker_id: str):
        """Remove a worker (e.g. they go offline). Thread-safe."""
        with self._lock:
            if worker_id in self._worker_pool:
                self._worker_pool[worker_id].status = WorkerStatus.OFFLINE
                del self._worker_pool[worker_id]

    def complete_task(self, task_id: str):
        """
        Mark a task as completed and free up the assigned workers.
        Call this when workers report back that they finished.
        """
        with self._lock:
            if task_id not in self._assignments:
                return
            a = self._assignments[task_id]
            for wid in a.worker_ids:
                if wid in self._worker_pool:
                    self._worker_pool[wid].complete_task()

    # ------------------------------------------------------------------
    # Core dispatch cycle
    # ------------------------------------------------------------------

    def run_cycle(self) -> List[Assignment]:
        """
        Process all tasks currently in the queue.

        For each task (in EDF order):
          1. Expire it if deadline has passed
          2. Route to greedy or NSGA-II based on task properties
          3. Record the assignment and update worker loads

        Returns the list of Assignments produced this cycle.

        This is O(Q × W log W) where Q = queue depth, W = worker pool size.
        """
        cycle_start = time.perf_counter()
        cycle_assignments: List[Assignment] = []

        with self._lock:
            self._cycle_count += 1
            cycle_id = self._cycle_count

            # Snapshot of available workers for this cycle
            # (prevents a worker being double-assigned within one cycle)
            available = [w for w in self._worker_pool.values() if w.is_available]

            # Track which workers have been reserved this cycle
            reserved: Dict[str, int] = {w.worker_id: w.current_load
                                         for w in available}

            n_expired = n_failed = n_greedy = n_nsga2 = 0
            snapshot_depth = len(self._task_heap)

            # Drain the queue (EDF order guaranteed by min-heap)
            pending = []
            while self._task_heap:
                _, _, task = heapq.heappop(self._task_heap)
                pending.append(task)

            for task in pending:
                # ── 1. Expiry check ──────────────────────────────────
                if task.is_expired:
                    task.mark_expired()
                    self.metrics.total_tasks_expired += 1
                    n_expired += 1
                    continue

                # ── 2. Build available pool for this task ─────────────
                pool = [
                    w for w in available
                    if reserved[w.worker_id] < w.max_load
                    and w.reliability >= task.quality_requirement * 0.80
                    and (w.skills & task.required_skills)
                ]

                if not pool:
                    # No eligible workers — re-queue for next cycle
                    self._seq_counter += 1
                    heapq.heappush(self._task_heap,
                                   (task.deadline, self._seq_counter, task))
                    n_failed += 1
                    continue

                # ── 3. Algorithm routing ──────────────────────────────
                t_assign_start = time.perf_counter()
                use_nsga2 = self._should_use_nsga2(task, pool)

                if use_nsga2:
                    assignment = self._dispatch_nsga2(task, pool)
                    n_nsga2 += 1
                else:
                    assignment = self._dispatch_greedy(task, pool)
                    n_greedy += 1

                assignment.latency_ms = (time.perf_counter() - t_assign_start) * 1000

                # ── 4. Record result ──────────────────────────────────
                if assignment.is_valid:
                    # Update reservation counters (no double-booking)
                    for wid in assignment.worker_ids:
                        reserved[wid] += 1
                        # Actually update worker load in the pool
                        if wid in self._worker_pool:
                            self._worker_pool[wid].assign_task()

                    task.mark_assigned(assignment.worker_ids, assignment.total_cost)
                    self._assignments[task.task_id] = assignment
                    self.metrics.total_tasks_assigned += 1
                    self.metrics.record_assignment(assignment)
                    cycle_assignments.append(assignment)
                else:
                    # Assignment failed — re-queue (budget too tight, etc.)
                    self._seq_counter += 1
                    heapq.heappush(self._task_heap,
                                   (task.deadline, self._seq_counter, task))
                    n_failed += 1

            # ── 5. Update algo counters ───────────────────────────────
            self.metrics.total_greedy_calls += n_greedy
            self.metrics.total_nsga2_calls  += n_nsga2

        # ── 6. Record cycle metrics ───────────────────────────────────
        cycle_ms = (time.perf_counter() - cycle_start) * 1000
        avg_q = (sum(a.expected_quality for a in cycle_assignments)
                 / max(len(cycle_assignments), 1))
        avg_c = (sum(a.total_cost for a in cycle_assignments)
                 / max(len(cycle_assignments), 1))

        cm = CycleMetrics(
            cycle_id         = cycle_id,
            timestamp        = time.time(),
            tasks_processed  = len(pending) if 'pending' in dir() else 0,
            tasks_assigned   = len(cycle_assignments),
            tasks_expired    = n_expired,
            tasks_failed     = n_failed,
            greedy_used      = n_greedy,
            nsga2_used       = n_nsga2,
            cycle_latency_ms = cycle_ms,
            avg_quality      = avg_q,
            avg_cost         = avg_c,
            queue_depth      = len(self._task_heap),
        )
        self.metrics.record_cycle(cm)

        if self.verbose:
            self._print_cycle(cm)

        return cycle_assignments

    # ------------------------------------------------------------------
    # Algorithm routing logic
    # ------------------------------------------------------------------

    def _should_use_nsga2(self, task: Task, pool: List[Worker]) -> bool:
        """
        Decide whether this task warrants NSGA-II's multi-objective
        optimization or greedy's speed.

        Rules (all must hold for NSGA-II):
          1. Algorithm config allows it ("auto" or "nsga2")
          2. Budget is high enough to matter
          3. Task is complex enough to have meaningful trade-offs
          4. Worker pool is large enough for genetic diversity
          5. Deadline is far enough away to afford NSGA-II's runtime
        """
        if self.algorithm == "greedy":
            return False
        if self.algorithm == "nsga2":
            return True

        # "auto" mode — smart routing
        return (
            task.budget           >= NSGA2_BUDGET_THRESHOLD
            and task.complexity   >= NSGA2_COMPLEXITY_THRESHOLD
            and len(pool)         >= NSGA2_MIN_POOL_SIZE
            and task.time_to_deadline >= NSGA2_MIN_TTD_SECONDS
        )

    def _dispatch_greedy(self, task: Task, pool: List[Worker]) -> Assignment:
        """Route to deadline-aware greedy."""
        return greedy_assign_deadline(task, pool, mutate=False)

    def _dispatch_nsga2(self, task: Task, pool: List[Worker]) -> Assignment:
        """Route to NSGA-II, fall back to greedy if NSGA-II fails."""
        pareto, _ = nsga2_assign(
            task, pool,
            pop_size=NSGA2_POP_SIZE,
            n_gen=NSGA2_N_GEN,
            mutate=False,
            verbose=False,
        )
        chosen = select_solution(pareto, strategy=self.nsga2_strategy)
        if chosen and chosen.is_valid:
            return chosen.to_assignment(task.task_id)
        # Fallback to greedy if NSGA-II produced nothing
        return self._dispatch_greedy(task, pool)

    # ------------------------------------------------------------------
    # Simulation mode
    # ------------------------------------------------------------------

    def run_simulation(
        self,
        tasks:          List[Task],
        tick_interval_s: float = 0.0,
        tasks_per_tick:  int   = 50,
        show_progress:   bool  = True,
    ) -> List[Assignment]:
        """
        Replay a task stream through the engine in controlled ticks.

        Simulates a platform where tasks arrive in batches (ticks).
        Each tick: submit the next `tasks_per_tick` tasks, then run_cycle().

        Parameters
        ----------
        tasks           : all tasks to process (sorted by arrival_time)
        tick_interval_s : wall-clock pause between ticks (0 = as fast as possible)
        tasks_per_tick  : how many tasks to inject per tick
        show_progress   : print a progress bar

        Returns all Assignments produced across the whole simulation.
        """
        # Sort by arrival time
        stream = sorted(tasks, key=lambda t: t.arrival_time)
        all_assignments: List[Assignment] = []
        total = len(stream)
        cursor = 0

        sim_start = time.perf_counter()
        tick = 0

        while cursor < total or len(self._task_heap) > 0:
            tick += 1
            batch_end = min(cursor + tasks_per_tick, total)

            # Inject next batch into queue
            if cursor < total:
                self.submit_batch(stream[cursor:batch_end])
                cursor = batch_end

            # Run one dispatch cycle
            cycle_results = self.run_cycle()
            all_assignments.extend(cycle_results)

            if show_progress and tick % 5 == 0:
                pct = min(100, cursor * 100 // total)
                done = self.metrics.total_tasks_assigned
                rate = done / max((time.perf_counter() - sim_start), 0.001)
                bar  = "█" * (pct // 4) + "░" * (25 - pct // 4)
                print(f"\r  [{bar}] {pct:3d}%  "
                      f"assigned={done:,}  "
                      f"rate={rate:,.0f}/s  "
                      f"queue={len(self._task_heap):,}  ",
                      end="", flush=True)

            if tick_interval_s > 0:
                time.sleep(tick_interval_s)

            # Break when all tasks are submitted and queue is empty
            if cursor >= total and len(self._task_heap) == 0:
                break
            # Break when all tasks submitted but queue is stuck (no progress)
            if cursor >= total and len(cycle_results) == 0:
                break

        if show_progress:
            print()  # newline after progress bar

        return all_assignments

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    @property
    def queue_depth(self) -> int:
        return len(self._task_heap)

    @property
    def worker_count(self) -> int:
        return len(self._worker_pool)

    @property
    def available_worker_count(self) -> int:
        return sum(1 for w in self._worker_pool.values() if w.is_available)

    def get_assignment(self, task_id: str) -> Optional[Assignment]:
        return self._assignments.get(task_id)

    def all_assignments(self) -> List[Assignment]:
        return list(self._assignments.values())

    def snapshot(self) -> Dict:
        """Live platform state snapshot."""
        with self._lock:
            workers = list(self._worker_pool.values())
            return {
                "timestamp":           time.time(),
                "queue_depth":         len(self._task_heap),
                "worker_count":        len(workers),
                "available_workers":   sum(1 for w in workers if w.is_available),
                "avg_worker_load":     (sum(w.load_factor for w in workers)
                                        / max(len(workers), 1)),
                "total_assigned":      self.metrics.total_tasks_assigned,
                "total_expired":       self.metrics.total_tasks_expired,
                "assignment_rate":     self.metrics.assignment_rate,
                "latency_p50_ms":      self.metrics.latency_p50,
                "latency_p99_ms":      self.metrics.latency_p99,
                "avg_quality":         self.metrics.avg_quality,
            }

    def _print_cycle(self, m: CycleMetrics):
        algo = f"G={m.greedy_used} N={m.nsga2_used}"
        print(f"  Cycle {m.cycle_id:4d} | "
              f"assigned={m.tasks_assigned:4d} "
              f"expired={m.tasks_expired:3d} "
              f"failed={m.tasks_failed:3d} | "
              f"{algo} | "
              f"quality={m.avg_quality:.3f} | "
              f"{m.cycle_latency_ms:.1f}ms | "
              f"queue={m.queue_depth}")
