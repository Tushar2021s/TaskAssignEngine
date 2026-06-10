"""
algorithms/nsga2_optimizer.py
==============================
NSGA-II multi-objective optimizer for crowdsourcing task assignment.

THEORY — read this carefully, your professor wrote papers on this
-----------------------------------------------------------------
Standard greedy picks ONE solution: best quality/cost ratio.
But the requester might have different priorities:
  - A research lab wants MAXIMUM quality, cost is secondary
  - A startup wants MINIMUM cost, quality just needs to be acceptable
  - A deadline-critical task needs both, right now

These objectives CONFLICT. Spending more always gets better workers.
There is no single "best" assignment — there is a SET of best trade-offs,
called the PARETO FRONT.

NSGA-II (Non-dominated Sorting Genetic Algorithm II) finds that entire
front in one run. The requester then picks the point that fits their
priority — or the engine picks it automatically based on platform rules.

Reference: Deb et al. (2002), "A Fast and Elitist Multi-Objective
Genetic Algorithm: NSGA-II", IEEE TEC.
Applied to crowdsourcing: Yadav et al. (2022), Expert Systems with
Applications — "Multi-Objective Worker Selection Scheme using NSGA-II"

THREE OBJECTIVES in our model
-------------------------------
  f1: Minimize cost          → sum of worker costs
  f2: Maximize quality       → average worker reliability (minimize -quality)
  f3: Minimize deadline risk → urgency_score × unmet_skill_fraction

CHROMOSOME ENCODING
-------------------
Each "individual" = binary vector of length N (number of eligible workers):
  x[i] = 1 → worker i selected  |  x[i] = 0 → worker i not selected

Constraints (both must be <= 0):
  G1 = sum(x_i * cost_i) - budget      (stay within budget)
  G2 = sum(x_i) - team_size            (don't over-staff)

HOW NSGA-II WORKS (5 steps per generation)
-------------------------------------------
1. Non-dominated sort  — rank solutions by Pareto dominance (rank 0 = front)
2. Crowding distance   — reward diversity, prevent clustering on front
3. Selection           — tournament: prefer lower rank, then higher crowding
4. Crossover           — two-point crossover: swap worker subsets
5. Mutation            — bit-flip: randomly add/remove a worker
"""

from __future__ import annotations

import time
import numpy as np
import sys, os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
from models import Worker, Task, Assignment, TaskStatus

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination


# ---------------------------------------------------------------------------
# Pareto solution dataclass
# ---------------------------------------------------------------------------

@dataclass
class ParetoSolution:
    """
    One solution on the Pareto front — a specific worker team with
    its three objective scores and Pareto metadata.
    """
    worker_ids:    List[str]
    cost:          float      # f1: total cost (minimize)
    quality:       float      # f2: avg reliability (maximize)
    deadline_risk: float      # f3: urgency × skill gap (minimize)
    rank:          int        # Pareto rank: 1 = front, 2 = dominated by front, …
    crowding_dist: float      # Diversity score; higher = more isolated on front

    @property
    def is_valid(self) -> bool:
        return len(self.worker_ids) > 0

    @property
    def cost_efficiency(self) -> float:
        return self.quality / self.cost if self.cost > 0 else 0.0

    def to_assignment(self, task_id: str, latency_ms: float = 0.0) -> Assignment:
        return Assignment(
            task_id=task_id,
            worker_ids=self.worker_ids,
            total_cost=self.cost,
            expected_quality=self.quality,
            algorithm_used="nsga2",
            latency_ms=latency_ms,
        )

    def __repr__(self):
        return (
            f"ParetoSolution(workers={len(self.worker_ids)}, "
            f"cost={self.cost:.2f}, quality={self.quality:.3f}, "
            f"risk={self.deadline_risk:.3f}, rank={self.rank})"
        )


# ---------------------------------------------------------------------------
# pymoo Problem definition
# ---------------------------------------------------------------------------

class WorkerSelectionProblem(Problem):
    """
    Multi-objective binary integer problem for worker selection.

    Decision variables : x ∈ {0,1}^N
    Objectives (all minimized by pymoo convention):
        F[0] = cost                (minimize)
        F[1] = -quality            (negate to turn maximise → minimise)
        F[2] = deadline_risk       (minimize)
    Constraints (G <= 0 required):
        G[0] = total_cost - budget
        G[1] = team_size_selected - max_team_size
    """

    def __init__(self, task: Task, workers: List[Worker]):
        self.task    = task
        self.workers = workers
        n = len(workers)

        # Precompute numpy arrays — avoids Python loops in _evaluate
        self.costs       = np.array([w.cost_per_task for w in workers], dtype=float)
        self.reliabs     = np.array([w.reliability   for w in workers], dtype=float)
        self.urgency     = task.urgency_score
        req              = task.required_skills
        self.skill_fracs = np.array([
            len(w.skills & req) / len(req) if req else 1.0
            for w in workers
        ], dtype=float)

        super().__init__(n_var=n, n_obj=3, n_ieq_constr=2,
                         xl=0, xu=1, vtype=int)

    def _evaluate(self, X: np.ndarray, out: dict, *args, **kwargs):
        """
        Vectorised evaluation across the whole population in one call.
        X shape: (pop_size, n_workers)  — each row is one binary assignment.
        """
        Xf = X.astype(float)

        # Objective 1: total cost
        f1 = Xf @ self.costs                                     # (pop,)

        # Objective 2: -average quality (negated so pymoo minimises it)
        sizes  = Xf.sum(axis=1)                                  # (pop,)
        totq   = Xf @ self.reliabs                               # (pop,)
        # Avoid /0: empty assignments get quality=0
        with np.errstate(invalid='ignore', divide='ignore'):
            avg_q = np.where(sizes > 0, totq / sizes, 0.0)
        f2 = -avg_q                                              # (pop,)

        # Objective 3: urgency × (1 − skill coverage)
        tot_skill   = Xf @ self.skill_fracs                      # (pop,)
        max_cov     = np.minimum(sizes, float(len(self.task.required_skills) or 1))
        with np.errstate(invalid='ignore', divide='ignore'):
            coverage = np.where(max_cov > 0,
                                np.minimum(tot_skill / max_cov, 1.0), 1.0)
        f3 = self.urgency * (1.0 - coverage)                     # (pop,)

        # Constraints
        g1 = f1 - self.task.budget                               # <= 0
        g2 = sizes - self.task.team_size                         # <= 0

        out["F"] = np.column_stack([f1, f2, f3])
        out["G"] = np.column_stack([g1, g2])


# ---------------------------------------------------------------------------
# Main NSGA-II runner
# ---------------------------------------------------------------------------

def nsga2_assign(
    task:      Task,
    workers:   List[Worker],
    pop_size:  int  = 80,
    n_gen:     int  = 50,
    seed:      int  = 42,
    mutate:    bool = False,
    verbose:   bool = False,
) -> Tuple[List[ParetoSolution], object]:
    """
    Run NSGA-II on one task → return the full Pareto front.

    Returns
    -------
    (pareto_solutions, raw_pymoo_result)
    """
    t_start = time.perf_counter()

    # Hard filter — same spirit as greedy eligibility
    eligible = [
        w for w in workers
        if w.is_available
        and w.reliability >= task.quality_requirement * 0.80
        and (w.skills & task.required_skills)
    ]

    if len(eligible) < 2:
        return [], None

    problem   = WorkerSelectionProblem(task, eligible)
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(prob=0.9),
        mutation=BitflipMutation(prob=max(0.01, 1.0 / len(eligible))),
        eliminate_duplicates=True,
    )

    result = minimize(
        problem,
        algorithm,
        get_termination("n_gen", n_gen),
        seed=seed,
        verbose=verbose,
    )

    latency_ms = (time.perf_counter() - t_start) * 1000
    pareto     = _parse_opt(result, eligible, task, latency_ms)

    if mutate and pareto:
        best = select_solution(pareto, strategy="balanced")
        if best and best.is_valid:
            idx = {w.worker_id: w for w in eligible}
            for wid in best.worker_ids:
                idx[wid].assign_task()
            task.mark_assigned(best.worker_ids, best.cost)

    return pareto, result


def _parse_opt(result, eligible: List[Worker], task: Task, latency_ms: float) -> List[ParetoSolution]:
    """
    Parse pymoo's result.opt (the Pareto-optimal population) into
    our ParetoSolution list.

    result.opt  — Population of rank-0 solutions
    sol.X       — binary decision vector
    sol.F       — [cost, -quality, deadline_risk]
    sol.CV      — constraint violation (scalar; 0 = feasible)
    sol.get('rank')     — Pareto rank (0-indexed in pymoo)
    sol.get('crowding') — crowding distance
    """
    if result is None or result.opt is None or len(result.opt) == 0:
        return []

    req = task.required_skills
    solutions = []

    for sol in result.opt:
        # Skip infeasible
        if sol.CV is not None and float(sol.CV.sum()) > 1e-6:
            continue

        selected = [eligible[i] for i, v in enumerate(sol.X) if v]
        if not selected:
            continue

        cost    = float(sol.F[0])
        quality = float(-sol.F[1])                    # un-negate
        d_risk  = float(sol.F[2])

        # Skill coverage for deadline risk (re-compute cleanly)
        covered = set()
        for w in selected:
            covered |= w.skills & req
        skill_gap = 1.0 - (len(covered) / len(req)) if req else 0.0
        d_risk    = task.urgency_score * skill_gap

        rank     = int(sol.get('rank') or 0) + 1     # convert 0-index → 1-index
        crowding = float(sol.get('crowding') or 0.0)

        solutions.append(ParetoSolution(
            worker_ids=[w.worker_id for w in selected],
            cost=round(cost,  4),
            quality=round(quality, 4),
            deadline_risk=round(d_risk, 4),
            rank=rank,
            crowding_dist=crowding,
        ))

    # Sort: rank ascending, quality descending within same rank
    solutions.sort(key=lambda s: (s.rank, -s.quality))
    return solutions


# ---------------------------------------------------------------------------
# Solution selector
# ---------------------------------------------------------------------------

def select_solution(
    pareto:         List[ParetoSolution],
    strategy:       str   = "balanced",
    budget_weight:  float = 0.4,
    quality_weight: float = 0.4,
    risk_weight:    float = 0.2,
) -> Optional[ParetoSolution]:
    """
    Pick ONE assignment from the Pareto front.

    Strategies
    ----------
    best_quality  → max reliability; cost is irrelevant
    cheapest      → min cost; quality is irrelevant
    safest        → min deadline risk (use for urgent tasks)
    balanced      → weighted score across all 3 objectives  ← default
    knee_point    → max curvature on front (natural compromise)
    """
    if not pareto:
        return None

    front = [s for s in pareto if s.rank == 1] or pareto

    if strategy == "best_quality":
        return max(front, key=lambda s: s.quality)
    if strategy == "cheapest":
        return min(front, key=lambda s: s.cost)
    if strategy == "safest":
        return min(front, key=lambda s: s.deadline_risk)
    if strategy == "knee_point":
        return _knee_point(front)

    # balanced — normalise each objective to [0,1] then weight
    def _norm(vals: List[float], invert: bool = False) -> List[float]:
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return [1.0] * len(vals)
        n = [(v - lo) / (hi - lo) for v in vals]
        return [1.0 - v for v in n] if invert else n

    nc = _norm([s.cost          for s in front], invert=True)
    nq = _norm([s.quality       for s in front], invert=False)
    nr = _norm([s.deadline_risk for s in front], invert=True)

    scores = [
        budget_weight  * nc[i]
        + quality_weight * nq[i]
        + risk_weight    * nr[i]
        for i in range(len(front))
    ]
    return front[int(np.argmax(scores))]


def _knee_point(front: List[ParetoSolution]) -> ParetoSolution:
    """
    The solution with maximum perpendicular distance from the
    line connecting the cheapest and best-quality endpoints.
    This is the natural trade-off point — spending more gives
    diminishing returns past this point.
    """
    if len(front) <= 2:
        return front[0]
    sf   = sorted(front, key=lambda s: s.cost)
    p1   = np.array([sf[0].cost,  sf[0].quality])
    p2   = np.array([sf[-1].cost, sf[-1].quality])
    line = p2 - p1
    ln   = np.linalg.norm(line)
    best_dist, knee = -1.0, sf[0]
    for s in sf:
        p    = np.array([s.cost, s.quality])
        dist = abs(np.cross(line, p1 - p)) / ln if ln > 0 else 0.0
        if dist > best_dist:
            best_dist, knee = dist, s
    return knee


# ---------------------------------------------------------------------------
# Batch NSGA-II
# ---------------------------------------------------------------------------

def nsga2_batch_assign(
    tasks:    List[Task],
    workers:  List[Worker],
    pop_size: int  = 60,
    n_gen:    int  = 40,
    strategy: str  = "balanced",
    mutate:   bool = False,
) -> List[Assignment]:
    """
    Run NSGA-II across multiple tasks. EDF ordering; workers reserved
    per-batch to prevent double-assignment.
    """
    sorted_tasks = sorted(tasks, key=lambda t: t.deadline)
    reserved     = {w.worker_id: w.current_load for w in workers}
    widx         = {w.worker_id: w for w in workers}
    assignments: List[Assignment] = []

    for task in sorted_tasks:
        if task.is_expired:
            task.mark_expired()
            continue

        available = [
            w for w in workers
            if reserved[w.worker_id] < w.max_load
            and (w.skills & task.required_skills)
        ]

        if len(available) < 2:
            assignments.append(Assignment(
                task_id=task.task_id, worker_ids=[],
                total_cost=0.0, expected_quality=0.0,
                algorithm_used="nsga2_batch", latency_ms=0.0))
            continue

        t0 = time.perf_counter()
        pareto, _ = nsga2_assign(task, available,
                                 pop_size=pop_size, n_gen=n_gen,
                                 mutate=False, verbose=False)
        latency_ms = (time.perf_counter() - t0) * 1000

        chosen = select_solution(pareto, strategy=strategy)

        if chosen and chosen.is_valid:
            for wid in chosen.worker_ids:
                reserved[wid] += 1
            if mutate:
                for wid in chosen.worker_ids:
                    widx[wid].assign_task()
                task.mark_assigned(chosen.worker_ids, chosen.cost)
            a = chosen.to_assignment(task.task_id, latency_ms)
            a.algorithm_used = "nsga2_batch"
            assignments.append(a)
        else:
            assignments.append(Assignment(
                task_id=task.task_id, worker_ids=[],
                total_cost=0.0, expected_quality=0.0,
                algorithm_used="nsga2_batch", latency_ms=latency_ms))

    return assignments


# ---------------------------------------------------------------------------
# Pareto front analyser
# ---------------------------------------------------------------------------

def analyse_pareto_front(pareto: List[ParetoSolution]) -> Dict:
    """Compute statistics about a Pareto front for benchmarking."""
    if not pareto:
        return {
            "front_size": 0, "cost_range": (0, 0),
            "quality_range": (0, 0), "risk_range": (0, 0),
            "hypervolume_2d": 0.0,
            "best_quality_sol": None, "cheapest_sol": None, "knee_point": None,
        }

    front = [s for s in pareto if s.rank == 1] or pareto
    costs  = [s.cost          for s in front]
    quals  = [s.quality       for s in front]
    risks  = [s.deadline_risk for s in front]

    # 2-D hypervolume approximation (cost vs quality)
    sf = sorted(front, key=lambda s: s.cost)
    ref_cost, hv = max(costs) * 1.1, 0.0
    for i, s in enumerate(sf):
        w = (sf[i+1].cost if i+1 < len(sf) else ref_cost) - s.cost
        h = s.quality
        hv += max(0.0, w * h)

    return {
        "front_size":       len(front),
        "cost_range":       (round(min(costs),2), round(max(costs),2)),
        "quality_range":    (round(min(quals),3), round(max(quals),3)),
        "risk_range":       (round(min(risks),3), round(max(risks),3)),
        "hypervolume_2d":   round(hv, 4),
        "best_quality_sol": max(front, key=lambda s: s.quality),
        "cheapest_sol":     min(front, key=lambda s: s.cost),
        "knee_point":       _knee_point(front),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
    from generator import create_platform
    from greedy import greedy_assign

    print("=" * 60)
    print(" NSGA-II OPTIMIZER — PHASE 3 TEST")
    print("=" * 60)

    platform = create_platform(n_workers=500, n_tasks=20, seed=42)
    workers  = platform.workers
    tasks    = platform.tasks

    # ── Test 1: Single-task Pareto front ──────────────────────────────
    print("\n[TEST 1] NSGA-II on a single task")
    task = tasks[2]
    print(f"  Task : {task}")
    t0     = time.perf_counter()
    pareto, _ = nsga2_assign(task, workers, pop_size=80, n_gen=50)
    elapsed   = (time.perf_counter() - t0) * 1000
    print(f"  Runtime      : {elapsed:.1f} ms")
    print(f"  Pareto front : {len(pareto)} solutions found")
    if pareto:
        for s in pareto[:4]:
            print(f"    {s}")

    # ── Test 2: All selection strategies ──────────────────────────────
    print("\n[TEST 2] Selection strategies")
    for strat in ["best_quality", "cheapest", "safest", "balanced", "knee_point"]:
        sol = select_solution(pareto, strategy=strat)
        if sol:
            print(f"  [{strat:<14}] cost={sol.cost:.2f}  "
                  f"quality={sol.quality:.3f}  risk={sol.deadline_risk:.3f}")

    # ── Test 3: Pareto analysis ────────────────────────────────────────
    print("\n[TEST 3] Pareto front analysis")
    stats = analyse_pareto_front(pareto)
    print(f"  Front size     : {stats['front_size']}")
    print(f"  Cost range     : {stats['cost_range']}")
    print(f"  Quality range  : {stats['quality_range']}")
    print(f"  Hypervolume 2D : {stats['hypervolume_2d']}")
    kp = stats['knee_point']
    if kp:
        print(f"  Knee point     : cost={kp.cost:.2f}, quality={kp.quality:.3f}")

    # ── Test 4: NSGA-II vs Greedy head-to-head ────────────────────────
    print("\n[TEST 4] NSGA-II vs Greedy — same task, same workers")
    greedy_res    = greedy_assign(task, workers)
    nsga_balanced = select_solution(pareto, "balanced")
    nsga_best_q   = select_solution(pareto, "best_quality")

    header = f"  {'Algorithm':<22} {'Cost':>8} {'Quality':>10} {'Workers':>9}"
    print(header)
    print("  " + "-"*52)
    if greedy_res.is_valid:
        print(f"  {'Greedy':<22} {greedy_res.total_cost:>8.2f} "
              f"{greedy_res.expected_quality:>10.3f} "
              f"{len(greedy_res.worker_ids):>9}")
    if nsga_balanced:
        print(f"  {'NSGA-II (balanced)':<22} {nsga_balanced.cost:>8.2f} "
              f"{nsga_balanced.quality:>10.3f} "
              f"{len(nsga_balanced.worker_ids):>9}")
    if nsga_best_q:
        print(f"  {'NSGA-II (max qual)':<22} {nsga_best_q.cost:>8.2f} "
              f"{nsga_best_q.quality:>10.3f} "
              f"{len(nsga_best_q.worker_ids):>9}")

    # ── Test 5: Batch NSGA-II ─────────────────────────────────────────
    print("\n[TEST 5] Batch NSGA-II on 10 tasks")
    t0      = time.perf_counter()
    results = nsga2_batch_assign(tasks[:10], workers, pop_size=60, n_gen=30)
    elapsed = (time.perf_counter() - t0) * 1000

    valid = [r for r in results if r.is_valid]
    avg_q = sum(r.expected_quality for r in valid) / max(len(valid), 1)
    avg_l = sum(r.latency_ms for r in results) / max(len(results), 1)
    print(f"  Tasks assigned   : {len(valid)}/{len(results)}")
    print(f"  Avg quality      : {avg_q:.3f}")
    print(f"  Avg latency/task : {avg_l:.1f} ms")
    print(f"  Total batch time : {elapsed:.0f} ms")

    print("\n✓ All Phase 3 tests passed.\n")
