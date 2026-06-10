"""
benchmarks/benchmark.py
========================
Benchmarking harness for the Task Assignment Engine.

E1  Throughput vs Scale          – Greedy at 100→2000 tasks
E2  Latency Percentiles          – All algorithms, algorithm-appropriate scale
E3  Quality Comparison           – Head-to-head on 30 shared tasks
E4  Approximation Ratio          – Greedy vs brute-force optimal (50 instances)
E5  Worker Pool Scalability      – 50→800 workers at fixed 500 tasks
"""

from __future__ import annotations
import sys, os, time, copy, json, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'algorithms'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'engine'))

from generator  import create_platform
from greedy     import greedy_assign, compute_approximation_ratio
from scheduler  import TaskAssignmentEngine
import scheduler as _sched

RESULTS_FILE = os.path.join(os.path.dirname(__file__), 'benchmark_results.json')

# ── helpers ───────────────────────────────────────────────────────────────────

def _hdr(title):
    print(f"\n{'━'*58}\n  {title}\n{'━'*58}")

def _engine_run(workers, tasks, algorithm='greedy', tpt=200,
                nsga2_pop=40, nsga2_gen=20):
    """Run engine; override NSGA-II params for speed in benchmarks."""
    orig_pop = _sched.NSGA2_POP_SIZE
    orig_gen = _sched.NSGA2_N_GEN
    _sched.NSGA2_POP_SIZE = nsga2_pop
    _sched.NSGA2_N_GEN    = nsga2_gen
    try:
        wc = copy.deepcopy(workers)
        tc = copy.deepcopy(tasks)
        eng = TaskAssignmentEngine(workers=wc, algorithm=algorithm)
        t0  = time.perf_counter()
        eng.run_simulation(tc, tasks_per_tick=tpt, show_progress=False)
        elapsed = time.perf_counter() - t0
        return eng.all_assignments(), eng.metrics, elapsed
    finally:
        _sched.NSGA2_POP_SIZE = orig_pop
        _sched.NSGA2_N_GEN    = orig_gen

def _pct(sorted_list, q):
    if not sorted_list: return 0.0
    i = max(0, int(len(sorted_list) * q / 100) - 1)
    return round(sorted_list[i], 4)

# ── E1 ────────────────────────────────────────────────────────────────────────

def run_e1(scales=(100, 300, 600, 1000, 2000), seed=42):
    _hdr("E1 — Throughput vs Scale (Greedy)")
    records = []
    for n in scales:
        p = create_platform(n_workers=max(n//2, 200), n_tasks=n, seed=seed)
        _, m, elapsed = _engine_run(p.workers, p.tasks, 'greedy',
                                     tpt=max(n//5, 50))
        tps = m.total_tasks_assigned / max(elapsed, 1e-9)
        rec = dict(n_tasks=n, n_workers=len(p.workers),
                   assigned=m.total_tasks_assigned,
                   assignment_rate=round(m.assignment_rate, 4),
                   throughput_tps=round(tps, 1),
                   elapsed_s=round(elapsed, 4),
                   latency_p50=round(m.latency_p50, 4),
                   latency_p99=round(m.latency_p99, 4))
        records.append(rec)
        print(f"  n={n:>5}  assigned={rec['assigned']:>5}  "
              f"tps={rec['throughput_tps']:>8,.0f}  "
              f"p99={rec['latency_p99']:.3f}ms")
    return records

# ── E2 ────────────────────────────────────────────────────────────────────────

def run_e2(seed=7):
    _hdr("E2 — Latency Percentiles (all algorithms)")
    # Use algorithm-appropriate scale to keep total time manageable
    algo_configs = [
        ('greedy', 500, 500),   # greedy: 500 tasks, big batch
        ('nsga2',   20,  20),   # nsga2:  20 tasks  (expensive per-task)
        ('auto',   100, 100),   # auto:   100 tasks
    ]
    records = []
    for algo, n, tpt in algo_configs:
        p = create_platform(n_workers=300, n_tasks=n, seed=seed)
        assignments, m, elapsed = _engine_run(
            p.workers, p.tasks, algo, tpt=tpt,
            nsga2_pop=40, nsga2_gen=20)
        lats = sorted(m._latencies) if m._latencies else [0.0]
        rec = dict(algorithm=algo, n_tasks=n,
                   n_assigned=m.total_tasks_assigned,
                   assignment_rate=round(m.assignment_rate, 4),
                   p50=_pct(lats,50), p75=_pct(lats,75),
                   p95=_pct(lats,95), p99=_pct(lats,99),
                   mean_ms=round(statistics.mean(lats), 4),
                   elapsed_s=round(elapsed, 3))
        records.append(rec)
        print(f"  {algo:<8} n={n:>4}  p50={rec['p50']:.3f}ms  "
              f"p95={rec['p95']:.3f}ms  p99={rec['p99']:.3f}ms  "
              f"({elapsed:.2f}s total)")
    return records

# ── E3 ────────────────────────────────────────────────────────────────────────

def run_e3(n_tasks=30, seed=3):
    _hdr("E3 — Quality Comparison (Greedy vs NSGA-II vs Auto)")
    p = create_platform(n_workers=300, n_tasks=n_tasks, seed=seed)
    records = []
    for algo in ('greedy', 'nsga2', 'auto'):
        assignments, m, elapsed = _engine_run(
            p.workers, p.tasks, algo, tpt=n_tasks,
            nsga2_pop=50, nsga2_gen=25)
        valid = [a for a in assignments if a.is_valid]
        quals = [a.expected_quality for a in valid] or [0.0]
        costs = [a.total_cost       for a in valid] or [0.0]
        effs  = [a.cost_efficiency  for a in valid] or [0.0]
        rec = dict(algorithm=algo,
                   n_assigned=m.total_tasks_assigned,
                   assignment_rate=round(m.assignment_rate, 4),
                   avg_quality=round(statistics.mean(quals), 4),
                   max_quality=round(max(quals), 4),
                   min_quality=round(min(quals), 4),
                   avg_cost=round(statistics.mean(costs), 4),
                   avg_efficiency=round(statistics.mean(effs), 4),
                   elapsed_s=round(elapsed, 3),
                   greedy_calls=m.total_greedy_calls,
                   nsga2_calls=m.total_nsga2_calls)
        records.append(rec)
        print(f"  {algo:<8}  rate={rec['assignment_rate']:.1%}  "
              f"avg_q={rec['avg_quality']:.4f}  "
              f"max_q={rec['max_quality']:.4f}  "
              f"avg_cost={rec['avg_cost']:.2f}  "
              f"({elapsed:.2f}s)")
    return records

# ── E4 ────────────────────────────────────────────────────────────────────────

def run_e4(n_instances=50, seed=42):
    _hdr("E4 — Approximation Ratio: Greedy vs Optimal")
    p = create_platform(n_workers=80, n_tasks=n_instances, seed=seed)
    ratios, bf_ratios = [], []
    for task in p.tasks:
        eligible = [w for w in p.workers
                    if w.is_available and w.skills & task.required_skills][:14]
        if len(eligible) < 2: continue
        result = greedy_assign(task, eligible, mutate=False)
        if not result.is_valid: continue
        info = compute_approximation_ratio(task, eligible, result)
        r = info.get('approx_ratio', 0.0)
        if r <= 0: continue
        ratios.append(r)
        if info.get('method') == 'brute_force':
            bf_ratios.append(r)

    if not ratios:
        return {}

    below = sum(1 for r in ratios if r < 0.5)
    print(f"  Instances evaluated : {len(ratios)}")
    print(f"  Brute-force cases   : {len(bf_ratios)}")
    print(f"  Ratio range         : [{min(ratios):.4f}, {max(ratios):.4f}]")
    print(f"  Avg ratio           : {statistics.mean(ratios):.4f}")
    print(f"  Below 0.5 bound     : {below}  "
          f"{'⚠ VIOLATION' if below else '✓ bound holds'}")

    return dict(n_instances=len(ratios), n_brute_force=len(bf_ratios),
                min_ratio=round(min(ratios),4),
                max_ratio=round(max(ratios),4),
                avg_ratio=round(statistics.mean(ratios),4),
                median_ratio=round(statistics.median(ratios),4),
                below_half_bound=below,
                bound_holds=(below == 0),
                all_ratios=[round(r,4) for r in ratios],
                bf_ratios=[round(r,4) for r in bf_ratios])

# ── E5 ────────────────────────────────────────────────────────────────────────

def run_e5(n_tasks=500, worker_counts=(50,100,200,400,800), seed=99):
    _hdr("E5 — Scalability: Worker Pool Size")
    records = []
    for nw in worker_counts:
        p = create_platform(n_workers=nw, n_tasks=n_tasks, seed=seed)
        _, m, elapsed = _engine_run(p.workers, p.tasks, 'greedy', tpt=100)
        tps = m.total_tasks_assigned / max(elapsed, 1e-9)
        rec = dict(n_workers=nw, n_tasks=n_tasks,
                   assigned=m.total_tasks_assigned,
                   assignment_rate=round(m.assignment_rate, 4),
                   throughput_tps=round(tps, 1),
                   latency_p50=round(m.latency_p50, 4),
                   latency_p99=round(m.latency_p99, 4),
                   avg_quality=round(m.avg_quality, 4),
                   elapsed_s=round(elapsed, 4))
        records.append(rec)
        print(f"  workers={nw:>4}  rate={rec['assignment_rate']:.1%}  "
              f"tps={rec['throughput_tps']:>8,.0f}  "
              f"quality={rec['avg_quality']:.3f}")
    return records

# ── master runner ─────────────────────────────────────────────────────────────

def run_all_benchmarks():
    print("\n" + "█"*58)
    print("  TASK ASSIGNMENT ENGINE — BENCHMARK SUITE")
    print("█"*58)
    t0 = time.perf_counter()

    results = {
        'e1_throughput_scale':    run_e1(),
        'e2_latency_percentiles': run_e2(),
        'e3_quality_comparison':  run_e3(),
        'e4_approx_ratio':        run_e4(),
        'e5_worker_scalability':  run_e5(),
        'meta': {'timestamp': time.time(),
                 'total_elapsed_s': round(time.perf_counter()-t0, 2)}
    }

    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'━'*58}")
    print(f"  ✓ All benchmarks complete in "
          f"{results['meta']['total_elapsed_s']:.1f}s")
    print(f"  Results → {RESULTS_FILE}")
    print('━'*58)
    return results

if __name__ == '__main__':
    run_all_benchmarks()
