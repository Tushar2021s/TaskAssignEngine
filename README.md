# TaskAssignEngine

> **High-Performance Task Assignment Engine** — Approximation algorithms for real-time crowdsourcing platforms, benchmarked for throughput and latency at scale.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![pymoo](https://img.shields.io/badge/pymoo-0.6.1-orange)](https://pymoo.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Supervisor](https://www.rgipt.ac.in/faculty/Content/FacultyImage/202304271432414944.jpg)](https://www.rgipt.ac.in/faculty/Faculty/FacultyProfile?Sid=D8oLmY6kFtE%3D)

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Project Architecture](#project-architecture)
- [Algorithms](#algorithms)
  - [Greedy Approximation](#1-greedy-approximation-algorithm)
  - [NSGA-II Multi-Objective Optimiser](#2-nsga-ii-multi-objective-optimiser)
  - [Auto-Routing Engine](#3-auto-routing-engine)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
  - [Creating a Platform](#creating-a-synthetic-platform)
  - [Running the Engine](#running-the-engine)
  - [Running Benchmarks](#running-benchmarks)
- [Benchmark Results](#benchmark-results)
- [Research Background](#research-background)
- [Acknowledgements](#acknowledgements)

---

## Overview

Crowdsourcing platforms assign tasks posted by requesters to workers from a large pool — subject to budget, deadline, skill, and quality constraints. This is a variant of the **Budgeted Maximum Coverage** problem, which is NP-hard. Exact algorithms are infeasible at real-time platform scale, making efficient **approximation algorithms** essential.

This project implements and benchmarks a complete task assignment engine with:

- A **greedy algorithm** that runs in O(n log n) and guarantees ≥ ½ of the optimal quality
- An **NSGA-II multi-objective optimiser** that finds the full **Pareto front** across cost, quality, and deadline risk
- A **smart dispatcher** that routes each task to the right algorithm based on its budget, complexity, and deadline urgency
- A **synthetic platform generator** with statistically grounded distributions (Zipf skills, log-normal costs, Beta reliability)
- A **five-experiment benchmark suite** measuring throughput, latency, quality, approximation ratio, and scalability

This work is conducted under the supervision of **Prof. Akash Yadav** , whose published research on budget-and-deadline-aware crowdsourcing assignment and NSGA-II worker selection forms the direct theoretical foundation.

---

## Key Results

| Metric | Greedy | NSGA-II | Auto (Smart Router) |
|--------|--------|---------|---------------------|
| Peak throughput | **12,446 tasks/sec** | ~2 tasks/sec | ~70 tasks/sec |
| p99 latency | **0.163 ms** | 579.4 ms | 155.0 ms |
| Avg assignment quality | 0.8462 | **0.8659** | 0.8537 |
| Avg assignment cost | 6.55 credits | **3.89 credits** | 6.30 credits |
| Approx. ratio vs optimal | **0.899 avg** (min 0.773) | — | — |
| Bound violations (≥ 0.5) | **0 / 38 instances** | — | — |

> NSGA-II achieves **+2.3% better quality** and **40.6% lower cost** than greedy on identical inputs, at the cost of ~3,550× higher latency. The auto-router captures most of the quality benefit while keeping latency practical.

---

## Project Architecture

```
                     ┌─────────────────────────────────────┐
                     │         LAYER 1 — DATA              │
                     │  core/models.py · core/generator.py │
                     │  Worker · Task · Assignment          │
                     │  Zipf skills · Log-normal costs      │
                     │  Beta reliability · Poisson arrivals │
                     └────────────────┬────────────────────┘
                                      │
                     ┌────────────────▼────────────────────┐
                     │       LAYER 2 — ALGORITHMS          │
                     │  algorithms/greedy.py               │
                     │    greedy_assign          O(n log n) │
                     │    greedy_assign_deadline O(n log n) │
                     │    greedy_batch_assign    O(T·n logn)│
                     │  algorithms/nsga2_optimizer.py      │
                     │    WorkerSelectionProblem (pymoo)    │
                     │    3 objectives · 2 constraints      │
                     │    5 selection strategies            │
                     └────────────────┬────────────────────┘
                                      │
                     ┌────────────────▼────────────────────┐
                     │       LAYER 3 — ENGINE              │
                     │  engine/scheduler.py                │
                     │    Min-heap priority queue (EDF)    │
                     │    Auto algorithm router            │
                     │    Thread-safe worker pool          │
                     │    Simulation mode                  │
                     │    EngineMetrics (p50/p95/p99)      │
                     └────────────────┬────────────────────┘
                                      │
                     ┌────────────────▼────────────────────┐
                     │      LAYER 4 — BENCHMARKS           │
                     │  benchmarks/benchmark.py            │
                     │    E1 Throughput · E2 Latency        │
                     │    E3 Quality · E4 Approx ratio      │
                     │    E5 Scalability                   │
                     │  benchmarks/plots.py (matplotlib)   │
                     └─────────────────────────────────────┘
```

---

## Algorithms

### 1. Greedy Approximation Algorithm

**File:** `algorithms/greedy.py`

The greedy algorithm sorts eligible workers by their **quality/cost ratio** (reliability ÷ cost) and selects workers greedily until the team is full or the budget is exhausted.

```
sort key:  score(w) = reliability(w) / cost(w)
selection: pick top workers until team_size reached or budget exhausted
```

**Why this works:** At each step we extract maximum reliability per credit spent. This locally optimal choice leads to a globally bounded result.

**Approximation guarantee:** The algorithm achieves at least **½ of the optimal quality** for the budgeted assignment problem. Empirically, the average ratio observed is **0.899** across 38 brute-force verified instances — far above the theoretical lower bound.

**Three variants implemented:**

| Variant | Sort Key | Best For |
|---------|----------|----------|
| `greedy_assign` | `reliability / cost` | Single task, ample time |
| `greedy_assign_deadline` | Blended: shifts toward raw `reliability` as urgency → 1 | Imminent deadline |
| `greedy_batch_assign` | Deadline-aware + EDF task ordering | Multiple simultaneous tasks |

---

### 2. NSGA-II Multi-Objective Optimiser

**File:** `algorithms/nsga2_optimizer.py`

NSGA-II encodes each candidate team as a **binary chromosome** x ∈ {0,1}ⁿ where n = number of eligible workers. x[i] = 1 means worker i is selected.

**Three objectives (all minimised):**

```
F₁ = Σ xᵢ · costᵢ                          (total cost — minimise)
F₂ = − avg(xᵢ · reliabilityᵢ)              (quality — maximise ↔ minimise negation)
F₃ = urgency_score × (1 − skill_coverage)  (deadline risk — minimise)
```

**Two hard constraints:**

```
G₁ = total_cost − budget      ≤ 0   (stay within budget)
G₂ = team_size_selected − k   ≤ 0   (don't over-staff)
```

**Evolution loop (per generation):**

```
1. Non-dominated sort    → rank solutions by Pareto dominance (rank 0 = front)
2. Crowding distance     → reward diversity within each rank
3. Tournament selection  → prefer lower rank, then higher crowding distance
4. Two-point crossover   → swap worker subsets between parent pairs
5. Bit-flip mutation     → randomly add/remove a worker (prob = 1/n)
```

**Solution selection strategies** (after convergence, pick one point from the front):

| Strategy | Logic | Use When |
|----------|-------|----------|
| `best_quality` | max reliability | Quality is everything, cost irrelevant |
| `cheapest` | min cost | Tight budget, quality threshold met |
| `safest` | min deadline risk | Deadline is imminent |
| `balanced` | weighted normalised score | Default — general purpose |
| `knee_point` | max curvature on front | Natural trade-off, no strong preference |

---

### 3. Auto-Routing Engine

**File:** `engine/scheduler.py`

The engine invokes NSGA-II only when **all four** of these conditions hold simultaneously:

```python
use_nsga2 = (
    task.budget           >= 30.0    # worth the compute
    and task.complexity   >= 3       # meaningful trade-offs exist
    and len(worker_pool)  >= 10      # enough diversity for genetic search
    and task.time_to_deadline >= 300 # 5 min — time to run evolution
)
# Otherwise: greedy
```

This mirrors the budget-and-deadline-aware routing logic from **Yadav et al. (IEEE TETC, 2021)**.

---

## Project Structure

```
TaskAssignEngine/
│
├── core/
│   ├── __init__.py
│   ├── models.py          # Worker, Task, Assignment, PlatformSnapshot dataclasses
│   └── generator.py       # Synthetic platform generator (Zipf, log-normal, Beta, Poisson)
│
├── algorithms/
│   ├── __init__.py
│   ├── greedy.py          # 3 greedy variants + approximation ratio verifier
│   └── nsga2_optimizer.py # NSGA-II with pymoo, ParetoSolution, 5 selectors
│
├── engine/
│   ├── __init__.py
│   ├── scheduler.py       # TaskAssignmentEngine, EngineMetrics, CycleMetrics
│   └── test_engine.py     # 8 integration tests (T1–T8)
│
├── benchmarks/
│   ├── __init__.py
│   ├── benchmark.py       # 5 experiments, writes benchmark_results.json
│   ├── plots.py           # Renders benchmark_plots.png (matplotlib)
│   ├── benchmark_results.json  # Pre-computed results (auto-generated)
│   └── benchmark_plots.png     # Output figures (auto-generated)
│
├── requirements.txt
└── README.md
```

**Codebase stats:** 8 modules · 3,433 lines of Python

| Module | Lines | Purpose |
|--------|-------|---------|
| `core/models.py` | 309 | Data models |
| `core/generator.py` | 457 | Synthetic data |
| `algorithms/greedy.py` | 516 | Greedy algorithm |
| `algorithms/nsga2_optimizer.py` | 573 | NSGA-II optimiser |
| `engine/scheduler.py` | 631 | Real-time engine |
| `engine/test_engine.py` | 384 | Integration tests |
| `benchmarks/benchmark.py` | 233 | Experiments |
| `benchmarks/plots.py` | 330 | Visualisation |

---

## Installation

**Prerequisites:** Python 3.11+, Node.js (optional, for report generation only)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/TaskAssignEngine.git
cd TaskAssignEngine

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**

```
numpy>=1.26
faker>=19.0
pymoo>=0.6.1
scipy>=1.11
matplotlib>=3.8
seaborn>=0.13
tqdm>=4.66
```

---

## Quick Start

```python
from core.generator import create_platform
from engine.scheduler import TaskAssignmentEngine

# 1. Generate a synthetic platform (500 workers, 200 tasks)
platform = create_platform(n_workers=500, n_tasks=200, seed=42)

# 2. Create the engine (auto mode: greedy for simple tasks, NSGA-II for complex)
engine = TaskAssignmentEngine(workers=platform.workers, algorithm="auto")

# 3. Run simulation
assignments = engine.run_simulation(platform.tasks, show_progress=True)

# 4. View results
print(engine.metrics.summary())
```

**Expected output:**
```
========================================================
 ENGINE METRICS SUMMARY
========================================================
  Uptime          : 2.3s
  Tasks submitted : 200
  Tasks assigned  : 161  (80.5%)
  Tasks expired   : 0
  Algorithm split : Greedy=148 | NSGA-II=13

  Latency p50     : 0.021 ms
  Latency p95     : 0.184 ms
  Latency p99     : 146.3 ms

  Avg quality     : 0.851
  Avg throughput  : 4,832 tasks/sec
  Peak throughput : 6,109 tasks/sec
========================================================
```

---

## Usage Guide

### Creating a Synthetic Platform

```python
from core.generator import create_platform

# Standard platform
platform = create_platform(n_workers=1000, n_tasks=500, seed=42)

# Burst mode — tasks arrive in Poisson spikes (more realistic)
platform = create_platform(n_workers=1000, n_tasks=500, seed=42, burst_mode=True)

# Access workers and tasks
workers = platform.workers   # List[Worker]
tasks   = platform.tasks     # List[Task]

# Platform snapshot
platform.summary()
```

**Worker attributes:**

```python
worker = platform.workers[0]
print(worker.skills)            # {'image_labeling', 'text_annotation'}
print(worker.cost_per_task)     # 4.72  (log-normal distributed)
print(worker.reliability)       # 0.887 (Beta(5,2) distributed)
print(worker.quality_cost_ratio)# 0.188 (used by greedy sort)
print(worker.reputation_score)  # 0.821 (composite: reliability + experience + volume)
```

**Task attributes:**

```python
task = platform.tasks[0]
print(task.required_skills)     # {'nlp', 'summarization'}
print(task.budget)              # 22.50
print(task.team_size)           # 2
print(task.complexity)          # 3  (1–5 scale)
print(task.urgency_score)       # 0.12  (0 = relaxed, 1 = imminent)
print(task.time_to_deadline)    # 6843.2  (seconds)
```

---

### Running the Engine

```python
from engine.scheduler import TaskAssignmentEngine

# --- Mode 1: Greedy only (fastest) ---
engine = TaskAssignmentEngine(workers=workers, algorithm="greedy")

# --- Mode 2: NSGA-II only (best quality) ---
engine = TaskAssignmentEngine(workers=workers, algorithm="nsga2")

# --- Mode 3: Auto-router (recommended) ---
engine = TaskAssignmentEngine(
    workers=workers,
    algorithm="auto",
    nsga2_strategy="balanced",  # balanced | best_quality | cheapest | safest | knee_point
    verbose=True,               # print cycle summaries
)

# Submit tasks one at a time
engine.submit_task(task)

# Or submit a batch
engine.submit_batch(tasks)

# Run one dispatch cycle (process all queued tasks)
assignments = engine.run_cycle()

# Or run a full simulation (tasks injected tick by tick)
assignments = engine.run_simulation(
    tasks,
    tick_interval_s=0.0,    # 0 = as fast as possible
    tasks_per_tick=100,     # tasks injected per tick
    show_progress=True,
)

# Inspect results
for a in assignments[:3]:
    print(a)
# Assignment(task=a3f2..., workers=2, cost=8.43, quality=0.891, algo=greedy, latency=0.02ms)

# Live platform snapshot
snap = engine.snapshot()
print(snap['latency_p99_ms'])   # 0.163
print(snap['assignment_rate'])  # 0.805

# Full metrics summary
print(engine.metrics.summary())

# Worker lifecycle
engine.register_worker(new_worker)      # worker comes online
engine.deregister_worker(worker_id)     # worker goes offline
engine.complete_task(task_id)           # task done — free worker slots
```

---

### Using Algorithms Directly

```python
from algorithms.greedy import greedy_assign, greedy_batch_assign, compute_approximation_ratio
from algorithms.nsga2_optimizer import nsga2_assign, select_solution, analyse_pareto_front

# --- Greedy: single task ---
assignment = greedy_assign(task, workers, mutate=False)
print(assignment.expected_quality)  # 0.872
print(assignment.latency_ms)        # 0.018

# --- Greedy: batch ---
assignments = greedy_batch_assign(tasks, workers, mutate=False)

# --- Verify approximation ratio (small pools only) ---
ratio_info = compute_approximation_ratio(task, workers[:14], assignment)
print(ratio_info)
# {'greedy_quality': 0.872, 'optimal_quality': 0.931,
#  'approx_ratio': 0.937, 'method': 'brute_force'}

# --- NSGA-II: full Pareto front ---
pareto, raw_result = nsga2_assign(
    task, workers,
    pop_size=80,   # population size
    n_gen=50,      # generations to evolve
    seed=42,
)

# Pick a solution from the front
balanced  = select_solution(pareto, strategy="balanced")
cheapest  = select_solution(pareto, strategy="cheapest")
best_qual = select_solution(pareto, strategy="best_quality")
knee      = select_solution(pareto, strategy="knee_point")

# Analyse the front
stats = analyse_pareto_front(pareto)
print(f"Front size: {stats['front_size']}")
print(f"Cost range: {stats['cost_range']}")
print(f"Quality range: {stats['quality_range']}")
print(f"Hypervolume: {stats['hypervolume_2d']}")
```

---

### Running Benchmarks

```bash
# Run all 5 experiments (writes benchmark_results.json)
cd benchmarks
python benchmark.py

# Render publication plots (reads benchmark_results.json → saves benchmark_plots.png)
python plots.py
```

**Experiments:**

| ID | Name | What it measures |
|----|------|-----------------|
| E1 | Throughput vs Scale | Tasks/sec and p99 latency at N = 100 → 2,000 |
| E2 | Latency Percentiles | p50/p75/p95/p99 for greedy, NSGA-II, and auto |
| E3 | Quality Comparison | Head-to-head quality, cost, and efficiency |
| E4 | Approximation Ratio | Greedy vs brute-force optimal (38 instances) |
| E5 | Worker Scalability | Assignment rate and quality vs pool size |

---

### Running Integration Tests

```bash
# Run all 8 engine integration tests
cd engine
python test_engine.py
```

**Tests:**

| Test | Validates |
|------|-----------|
| T1 — Single task dispatch | Task assigned, latency ≥ 0 |
| T2 — EDF ordering | Urgent tasks assigned before relaxed ones |
| T3 — Algorithm routing | Auto mode routes cheap/urgent → greedy, rich/complex → NSGA-II |
| T4 — No double-booking | No worker exceeds max_load in one cycle |
| T5 — Expiry handling | Expired tasks never assigned |
| T6 — Full simulation (1,000 tasks) | p50 latency < 100ms |
| T7 — Algorithm comparison | NSGA-II quality ≥ greedy quality |
| T8 — Throughput stress (2,000 tasks) | Assigns > 500 tasks successfully |

---

## Benchmark Results

All experiments use fixed random seeds for reproducibility. Results from a standard development machine.

### E1 — Throughput vs Scale

| Tasks | Workers | Assigned | Rate | Throughput | p99 Latency |
|-------|---------|----------|------|------------|-------------|
| 100 | 200 | 98 | 98.0% | 10,628 /s | 0.120 ms |
| 300 | 200 | 248 | 82.7% | 12,446 /s | 0.136 ms |
| 600 | 300 | 427 | 71.2% | 8,879 /s | 0.176 ms |
| 1,000 | 500 | 676 | 67.6% | 5,934 /s | 0.288 ms |
| 2,000 | 1,000 | 1,404 | 70.2% | 2,810 /s | 0.681 ms |

Peak throughput: **12,446 tasks/sec** · p99 latency stays **< 1 ms** at all scales tested.

---

### E2 — Latency Percentiles

| Algorithm | N | p50 | p95 | p99 | Total Time |
|-----------|---|-----|-----|-----|------------|
| Greedy | 500 | 0.019 ms | 0.127 ms | **0.163 ms** | 0.046s |
| NSGA-II | 20 | 225.7 ms | 579.4 ms | **579.4 ms** | 6.531s |
| Auto | 100 | 0.028 ms | 119.6 ms | **155.0 ms** | 1.201s |

Greedy is **3,552× faster** than NSGA-II at p99. Auto mode is **3.7× faster** than pure NSGA-II.

---

### E3 — Quality & Cost Comparison (30 tasks, identical inputs)

| Algorithm | Rate | Avg Quality | Max Quality | Avg Cost | Cost Efficiency | Time |
|-----------|------|-------------|-------------|----------|-----------------|------|
| Greedy | 100% | 0.8462 | 0.9520 | 6.55 | 0.2397 | 0.005s |
| **NSGA-II** | **100%** | **0.8659** | **0.9720** | **3.89** | **0.2698** | 14.11s |
| Auto | 100% | 0.8537 | 0.9720 | 6.30 | 0.2445 | 1.73s |

NSGA-II: **+2.3% quality, −40.6% cost** vs greedy on identical tasks.

---

### E4 — Approximation Ratio (Greedy vs Brute-Force Optimal)

| Metric | Value |
|--------|-------|
| Instances evaluated | 38 (brute-force exhaustive) |
| Minimum ratio | **0.7727** |
| Average ratio | **0.8990** |
| Maximum ratio | 1.0000 (optimal in 7/38 cases) |
| Instances below 0.5 bound | **0** — theoretical bound holds universally ✓ |

---

### E5 — Worker Pool Scalability (500 fixed tasks)

| Workers | Rate | Throughput | Avg Quality | p99 Latency |
|---------|------|------------|-------------|-------------|
| 50 | 17.2% | 15,605 /s | 0.717 | 0.049 ms |
| 100 | 32.8% | 13,158 /s | 0.703 | 0.068 ms |
| 200 | 57.0% | 11,117 /s | 0.738 | 0.107 ms |
| 400 | 88.0% | 6,959 /s | 0.766 | 0.237 ms |
| 800 | **98.8%** | 2,970 /s | **0.793** | 0.505 ms |

Assignment rate scales from 17.2% → 98.8% as worker pool grows 16×. Quality monotonically improves with supply.

---

## Research Background

This project is directly grounded in the following publications from the supervisor's research group:

| Paper | Venue | Contribution to this project |
|-------|-------|------------------------------|
| Yadav, Chandra, Sairam — "A Budget and Deadline Aware Task Assignment Scheme" | **IEEE TETC 2021** (IF 7.69) | Auto-routing thresholds; EDF scheduling design |
| Yadav et al. — "Multi-Objective Worker Selection using NSGA-II" | **ESWA 2022** (IF 6.95) | Direct basis for NSGA-II formulation and chromosome encoding |
| Yadav, Sairam, Kumar — "Concurrent Team Formation for Multiple Tasks" | **IEEE GLOBECOM 2017** | Batch assignment strategy; EDF ordering |
| Mishra, Yadav, Sairam — "Worker Selection using Non-dominated Sorting" | **IEEE TENCON 2019** | Non-dominated sorting validation |
| Yadav, Sairam, Singh — "Efficient User Assignment in Crowdsourcing" | **IEEE ICACCI 2016** | Foundational assignment problem framing |

**Theoretical foundations:**
- Khuller, Moss, Naor (1999) — "The Budgeted Maximum Coverage Problem" — source of the ½-approximation bound
- Deb et al. (2002) — "A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II" — IEEE TEC

---

## Acknowledgements

This project was developed as a summer internship under the supervision of **Prof. Akash Yadav**, Department of Computer Science and Engineering, Rajiv Gandhi Institute Of Petroleum Technology. The algorithm designs are directly inspired by Prof. Yadav's published research on crowdsourcing task assignment and multi-objective worker selection.

---

*Summer Internship 2026*
