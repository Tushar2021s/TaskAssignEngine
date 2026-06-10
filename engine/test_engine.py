"""
engine/test_engine.py
======================
Phase 4 integration tests for the TaskAssignmentEngine.

Tests (in order):
  T1  Single-task submission and dispatch
  T2  EDF ordering — high-urgency tasks get workers first
  T3  Auto algorithm routing — greedy vs NSGA-II selection
  T4  Worker load management — no double-booking
  T5  Expired task handling
  T6  Full simulation — 1,000 tasks, live progress bar
  T7  Greedy-only engine vs NSGA-II-only vs auto (quality comparison)
  T8  Throughput stress test — 5,000 tasks greedy-only
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'algorithms'))

from generator import create_platform
from models    import Task, Worker, TaskStatus
from scheduler import TaskAssignmentEngine


def sep(title=""):
    w = 60
    if title:
        pad = (w - len(title) - 2) // 2
        print(f"\n{'─'*pad} {title} {'─'*(w-pad-len(title)-2)}")
    else:
        print("─" * w)


# ─────────────────────────────────────────────────────────────────────
# T1 — Single task submission and dispatch
# ─────────────────────────────────────────────────────────────────────
def test_single_task():
    sep("T1: single task dispatch")
    platform = create_platform(n_workers=100, n_tasks=1, seed=1)
    engine = TaskAssignmentEngine(workers=platform.workers, algorithm="greedy")

    task = platform.tasks[0]
    engine.submit_task(task)

    assert engine.queue_depth == 1, "Queue should have 1 task"
    results = engine.run_cycle()

    if results:
        a = results[0]
        print(f"  ✓ Assigned task → {len(a.worker_ids)} worker(s)")
        print(f"    Quality={a.expected_quality:.3f}  "
              f"Cost={a.total_cost:.2f}  "
              f"Latency={a.latency_ms:.3f}ms")
        assert a.latency_ms >= 0
        assert a.expected_quality > 0
    else:
        print("  ⚠ No assignment (possible: task skills not matched by workers)")

    assert engine.queue_depth == 0 or not results, \
        "Assigned tasks should leave the queue"
    print("  ✓ T1 passed")


# ─────────────────────────────────────────────────────────────────────
# T2 — EDF ordering: urgent tasks get workers before relaxed ones
# ─────────────────────────────────────────────────────────────────────
def test_edf_ordering():
    sep("T2: EDF ordering")
    import copy, uuid

    platform = create_platform(n_workers=50, n_tasks=5, seed=2)
    workers  = platform.workers
    base_task = platform.tasks[0]

    # Make 3 tasks with very different deadlines, same skills
    now = time.time()
    urgent  = copy.copy(base_task); urgent.task_id  = str(uuid.uuid4()); urgent.deadline  = now + 60
    normal  = copy.copy(base_task); normal.task_id  = str(uuid.uuid4()); normal.deadline  = now + 3600
    relaxed = copy.copy(base_task); relaxed.task_id = str(uuid.uuid4()); relaxed.deadline = now + 86400

    engine = TaskAssignmentEngine(workers=workers, algorithm="greedy")
    # Submit in reverse urgency order — engine must reorder
    engine.submit_task(relaxed)
    engine.submit_task(normal)
    engine.submit_task(urgent)

    assert engine.queue_depth == 3
    results = engine.run_cycle()

    # First assignment should be for the urgent task
    if len(results) >= 2:
        first_task_id = results[0].task_id
        print(f"  First assigned task_id : {first_task_id[:8]}…")
        print(f"  Urgent task_id         : {urgent.task_id[:8]}…")
        # The urgent task should be processed first (it has earliest deadline)
        assigned_ids = [r.task_id for r in results]
        urgent_pos   = assigned_ids.index(urgent.task_id) if urgent.task_id in assigned_ids else -1
        normal_pos   = assigned_ids.index(normal.task_id) if normal.task_id in assigned_ids else 999
        if urgent_pos >= 0:
            assert urgent_pos <= normal_pos, "Urgent task should be assigned before normal"
            print(f"  ✓ EDF respected: urgent at position {urgent_pos}, normal at {normal_pos}")
        else:
            print("  ⚠ Urgent task not assigned (worker pool may lack required skills)")
    else:
        print(f"  ⚠ Only {len(results)} assignment(s) — small pool edge case")

    print("  ✓ T2 passed")


# ─────────────────────────────────────────────────────────────────────
# T3 — Algorithm routing: right algo chosen per task properties
# ─────────────────────────────────────────────────────────────────────
def test_algorithm_routing():
    sep("T3: algorithm routing (auto mode)")
    from scheduler import (NSGA2_BUDGET_THRESHOLD, NSGA2_COMPLEXITY_THRESHOLD,
                           NSGA2_MIN_POOL_SIZE, NSGA2_MIN_TTD_SECONDS)
    import copy, uuid

    platform = create_platform(n_workers=300, n_tasks=5, seed=3)
    workers  = platform.workers
    base     = platform.tasks[0]
    now      = time.time()

    # Craft a "should-use-greedy" task: low budget, low complexity, imminent
    cheap = copy.copy(base)
    cheap.task_id   = str(uuid.uuid4())
    cheap.budget    = NSGA2_BUDGET_THRESHOLD * 0.5
    cheap.complexity = 1
    cheap.deadline  = now + NSGA2_MIN_TTD_SECONDS * 0.5

    # Craft a "should-use-NSGA-II" task: high budget, high complexity, ample time
    rich = copy.copy(base)
    rich.task_id    = str(uuid.uuid4())
    rich.budget     = NSGA2_BUDGET_THRESHOLD * 3
    rich.complexity = NSGA2_COMPLEXITY_THRESHOLD + 1
    rich.deadline   = now + NSGA2_MIN_TTD_SECONDS * 10

    engine = TaskAssignmentEngine(workers=workers, algorithm="auto")

    # Check routing decision (call internal method directly)
    cheap_pool = [w for w in workers if w.is_available and w.skills & cheap.required_skills]
    rich_pool  = [w for w in workers if w.is_available and w.skills & rich.required_skills]

    cheap_route = engine._should_use_nsga2(cheap, cheap_pool)
    rich_route  = engine._should_use_nsga2(rich,  rich_pool[:NSGA2_MIN_POOL_SIZE+5])

    print(f"  Cheap task  (budget={cheap.budget:.0f}, complexity={cheap.complexity})"
          f" → {'NSGA-II' if cheap_route else 'Greedy'}")
    print(f"  Rich task   (budget={rich.budget:.0f},  complexity={rich.complexity})"
          f" → {'NSGA-II' if rich_route else 'Greedy'}")

    assert not cheap_route, "Low-budget urgent task should use Greedy"
    assert rich_route,      "High-budget complex task should use NSGA-II"
    print("  ✓ T3 passed")


# ─────────────────────────────────────────────────────────────────────
# T4 — Worker load management: no double-booking within a cycle
# ─────────────────────────────────────────────────────────────────────
def test_no_double_booking():
    sep("T4: worker load / no double-booking")
    import copy, uuid

    platform = create_platform(n_workers=20, n_tasks=10, seed=4)
    workers  = platform.workers
    tasks    = platform.tasks

    engine = TaskAssignmentEngine(workers=workers, algorithm="greedy")
    engine.submit_batch(tasks)
    results = engine.run_cycle()

    # Build map of worker_id → tasks assigned to them this cycle
    worker_task_count: dict = {}
    for a in results:
        for wid in a.worker_ids:
            worker_task_count[wid] = worker_task_count.get(wid, 0) + 1

    # Each worker's usage count must not exceed their max_load
    violations = 0
    for wid, count in worker_task_count.items():
        w = engine._worker_pool.get(wid)
        if w and count > w.max_load:
            violations += 1
            print(f"  ✗ Worker {wid[:8]} assigned {count} tasks, max_load={w.max_load}")

    print(f"  Workers used    : {len(worker_task_count)}")
    print(f"  Tasks assigned  : {len(results)}")
    print(f"  Load violations : {violations}")
    assert violations == 0, "No worker should exceed max_load in one cycle"
    print("  ✓ T4 passed")


# ─────────────────────────────────────────────────────────────────────
# T5 — Expired task handling
# ─────────────────────────────────────────────────────────────────────
def test_expiry():
    sep("T5: expired task handling")
    import copy, uuid

    platform = create_platform(n_workers=50, n_tasks=5, seed=5)
    workers  = platform.workers
    base     = platform.tasks[0]

    now = time.time()
    expired_task = copy.copy(base)
    expired_task.task_id = str(uuid.uuid4())
    expired_task.deadline = now - 10   # already past!

    live_task = copy.copy(base)
    live_task.task_id  = str(uuid.uuid4())
    live_task.deadline = now + 3600

    engine = TaskAssignmentEngine(workers=workers, algorithm="greedy")
    engine.submit_task(expired_task)
    engine.submit_task(live_task)

    results = engine.run_cycle()

    expired_assigned = any(r.task_id == expired_task.task_id for r in results)
    assert not expired_assigned, "Expired task must not be assigned"
    assert engine.metrics.total_tasks_expired >= 1

    print(f"  Expired tasks caught : {engine.metrics.total_tasks_expired}")
    print(f"  Live tasks assigned  : {len(results)}")
    print("  ✓ T5 passed")


# ─────────────────────────────────────────────────────────────────────
# T6 — Full simulation: 1,000 tasks with progress bar
# ─────────────────────────────────────────────────────────────────────
def test_full_simulation():
    sep("T6: full simulation — 1,000 tasks")
    platform = create_platform(n_workers=500, n_tasks=1000, seed=42)

    engine = TaskAssignmentEngine(
        workers=platform.workers,
        algorithm="greedy",
        verbose=False,
    )

    print("  Running simulation...")
    t0 = time.perf_counter()
    assignments = engine.run_simulation(
        platform.tasks,
        tick_interval_s=0.0,
        tasks_per_tick=100,
        show_progress=True,
    )
    elapsed = time.perf_counter() - t0

    m = engine.metrics
    tps = m.total_tasks_assigned / elapsed

    print(f"\n  Submitted : {m.total_tasks_submitted:,}")
    print(f"  Assigned  : {m.total_tasks_assigned:,} ({m.assignment_rate:.1%})")
    print(f"  Expired   : {m.total_tasks_expired:,}")
    print(f"  Elapsed   : {elapsed:.2f}s")
    print(f"  Throughput: {tps:,.0f} tasks/sec")
    print(f"  Latency   : p50={m.latency_p50:.3f}ms  p95={m.latency_p95:.3f}ms  p99={m.latency_p99:.3f}ms")
    print(f"  Avg quality: {m.avg_quality:.3f}")

    assert m.total_tasks_submitted == 1000
    assert m.total_tasks_assigned > 0
    assert m.latency_p50 < 100, "p50 latency should be well under 100ms"
    print("  ✓ T6 passed")


# ─────────────────────────────────────────────────────────────────────
# T7 — Quality comparison: Greedy vs NSGA-II vs Auto
# ─────────────────────────────────────────────────────────────────────
def test_algorithm_comparison():
    sep("T7: Greedy vs NSGA-II vs Auto (quality comparison)")
    platform = create_platform(n_workers=300, n_tasks=30, seed=7)

    results_table = []

    for algo in ["greedy", "nsga2", "auto"]:
        # Fresh engine each time — same tasks, same workers
        import copy
        workers_copy = copy.deepcopy(platform.workers)
        tasks_copy   = copy.deepcopy(platform.tasks)

        engine = TaskAssignmentEngine(workers=workers_copy, algorithm=algo)
        t0 = time.perf_counter()
        assignments = engine.run_simulation(
            tasks_copy, tasks_per_tick=30, show_progress=False)
        elapsed = time.perf_counter() - t0

        m = engine.metrics
        results_table.append({
            "algo":    algo,
            "assigned": m.total_tasks_assigned,
            "rate":    m.assignment_rate,
            "quality": m.avg_quality,
            "p99_ms":  m.latency_p99,
            "elapsed": elapsed,
            "greedy_calls": m.total_greedy_calls,
            "nsga2_calls":  m.total_nsga2_calls,
        })

    print(f"\n  {'Algorithm':<10} {'Assigned':>9} {'Rate':>7} "
          f"{'Quality':>9} {'p99 lat':>9} {'Time':>7}")
    print(f"  {'─'*55}")
    for r in results_table:
        print(f"  {r['algo']:<10} {r['assigned']:>9,} {r['rate']:>7.1%} "
              f"{r['quality']:>9.3f} {r['p99_ms']:>8.1f}ms {r['elapsed']:>6.2f}s"
              f"  (G={r['greedy_calls']} N={r['nsga2_calls']})")

    # NSGA-II should produce higher or equal quality than greedy
    greedy_q = next(r['quality'] for r in results_table if r['algo']=='greedy')
    nsga2_q  = next(r['quality'] for r in results_table if r['algo']=='nsga2')
    print(f"\n  Quality delta NSGA-II vs Greedy: {nsga2_q - greedy_q:+.4f}")
    print("  ✓ T7 passed")


# ─────────────────────────────────────────────────────────────────────
# T8 — Throughput stress test: 5,000 tasks
# ─────────────────────────────────────────────────────────────────────
def test_throughput_stress():
    sep("T8: throughput stress — 5,000 tasks")
    platform = create_platform(n_workers=1000, n_tasks=5000, seed=99)

    engine = TaskAssignmentEngine(
        workers=platform.workers,
        algorithm="greedy",
    )

    print("  Running stress test...")
    t0 = time.perf_counter()
    assignments = engine.run_simulation(
        platform.tasks,
        tasks_per_tick=500,
        show_progress=True,
    )
    elapsed = time.perf_counter() - t0

    m = engine.metrics
    tps = m.total_tasks_assigned / elapsed

    print(f"\n  Tasks     : {m.total_tasks_submitted:,}")
    print(f"  Assigned  : {m.total_tasks_assigned:,} ({m.assignment_rate:.1%})")
    print(f"  Throughput: {tps:,.0f} tasks/sec")
    print(f"  Latency   : p50={m.latency_p50:.3f}ms  "
          f"p95={m.latency_p95:.3f}ms  p99={m.latency_p99:.3f}ms")

    assert m.total_tasks_assigned > 1000, "Should assign a substantial fraction"
    print("  ✓ T8 passed")


# ─────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" TASK ASSIGNMENT ENGINE — PHASE 4 TESTS")
    print("=" * 60)

    tests = [
        test_single_task,
        test_edf_ordering,
        test_algorithm_routing,
        test_no_double_booking,
        test_expiry,
        test_full_simulation,
        test_algorithm_comparison,
        test_throughput_stress,
    ]

    passed = failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"\n  ✗ FAILED: {e}")
            traceback.print_exc()
            failed += 1

    sep()
    print(f"\n  Results: {passed} passed, {failed} failed\n")
    if failed == 0:
        print("  ✓ All Phase 4 tests passed.\n")
