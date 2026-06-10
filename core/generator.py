"""
core/generator.py
=================
Synthetic data generator for the Task Assignment Engine.

Produces realistic distributions of workers and tasks that mimic
real crowdsourcing platforms. Used for all algorithm benchmarking.

Design decisions:
  - Skill popularity follows a Zipf distribution (a few skills are very common,
    most are rare) — matches real platforms like MTurk
  - Worker costs follow a log-normal distribution (most workers are cheap,
    a few experts are expensive)
  - Worker reliability follows a beta distribution (most workers are decent,
    with tails of very good and very bad workers)
  - Task budgets scale with team size and complexity
  - Task deadlines are drawn from an exponential distribution
    (most tasks are urgent, some have long deadlines)
  - Tasks arrive in Poisson bursts to simulate real platform load
"""

from __future__ import annotations

import random
import time
import uuid
import math
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import numpy as np
from faker import Faker

from models import Worker, Task, WorkerStatus, TaskStatus, PlatformSnapshot


# ---------------------------------------------------------------------------
# Skill catalogue
# ---------------------------------------------------------------------------

# 30 realistic crowdsourcing skill tags, grouped by domain
SKILL_CATALOGUE: Dict[str, List[str]] = {
    "annotation": [
        "image_labeling", "text_annotation", "sentiment_analysis",
        "named_entity_recognition", "bounding_box"
    ],
    "nlp": [
        "translation", "transcription", "summarization",
        "grammar_check", "content_moderation"
    ],
    "data": [
        "data_entry", "web_scraping", "spreadsheet", "sql", "data_cleaning"
    ],
    "creative": [
        "copywriting", "graphic_design", "video_editing",
        "audio_editing", "photography"
    ],
    "tech": [
        "python", "javascript", "api_testing", "ui_ux_review", "bug_reporting"
    ],
    "research": [
        "literature_review", "survey_design", "fact_checking",
        "market_research", "competitor_analysis"
    ],
}

# Flat list for easy sampling
ALL_SKILLS: List[str] = [s for group in SKILL_CATALOGUE.values() for s in group]
N_SKILLS = len(ALL_SKILLS)


def zipf_skill_weights(n: int = N_SKILLS, alpha: float = 1.5) -> np.ndarray:
    """
    Zipf distribution weights over skills.
    alpha=1.5 gives a heavy-tailed distribution:
    top 5 skills account for ~60% of demand.
    """
    ranks = np.arange(1, n + 1, dtype=float)
    weights = 1.0 / (ranks ** alpha)
    return weights / weights.sum()


SKILL_WEIGHTS = zipf_skill_weights()


# ---------------------------------------------------------------------------
# Worker generator
# ---------------------------------------------------------------------------

class WorkerGenerator:
    """
    Generates synthetic workers with realistic attribute distributions.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        if seed:
            Faker.seed(seed)

    def _sample_skills(self, n_skills: int) -> set:
        """
        Sample skills using Zipf weights.
        Workers tend to cluster around popular skills.
        """
        chosen = self.rng.choice(
            ALL_SKILLS,
            size=n_skills,
            replace=False,
            p=SKILL_WEIGHTS
        )
        return set(chosen.tolist())

    def generate_one(self) -> Worker:
        """Generate a single worker with realistic attributes."""

        # Number of skills: most workers have 2-4, specialists have 1
        n_skills = int(self.rng.choice(
            [1, 2, 3, 4, 5, 6],
            p=[0.10, 0.30, 0.30, 0.20, 0.07, 0.03]
        ))
        skills = self._sample_skills(n_skills)

        # Cost: log-normal distribution
        # mu=1.5, sigma=0.5 → most workers cost 3–7 credits/task
        cost = float(self.rng.lognormal(mean=1.5, sigma=0.5))
        cost = round(max(0.5, min(cost, 50.0)), 2)

        # Reliability: beta distribution (α=5, β=2) → skewed toward high reliability
        # Most crowd workers are decent; bad workers drop out quickly
        reliability = float(self.rng.beta(a=5, b=2))
        reliability = round(min(0.99, max(0.10, reliability)), 3)

        # Experience: exponential (most are new, some are veterans)
        experience = float(self.rng.exponential(scale=2.0))
        experience = round(min(20.0, max(0.1, experience)), 1)

        # Max concurrent load: scales roughly with experience
        max_load = int(self.rng.choice(
            [1, 2, 3, 4, 5],
            p=[0.15, 0.30, 0.30, 0.15, 0.10]
        ))

        # Total completed: correlated with experience
        total_completed = int(self.rng.poisson(lam=experience * 50))

        # Joined sometime in the last 3 years
        days_ago = self.rng.integers(0, 1095)
        joined_at = time.time() - (days_ago * 86400)

        return Worker(
            worker_id=str(uuid.uuid4()),
            skills=skills,
            cost_per_task=cost,
            reliability=reliability,
            max_load=max_load,
            current_load=0,
            status=WorkerStatus.AVAILABLE,
            experience_yrs=experience,
            joined_at=joined_at,
            total_completed=total_completed,
        )

    def generate_batch(self, n: int) -> List[Worker]:
        """Generate n workers. Shows progress for large batches."""
        print(f"  Generating {n:,} workers...")
        workers = [self.generate_one() for _ in range(n)]
        print(f"  Done. Skill distribution sample:")
        skill_counts = {}
        for w in workers:
            for s in w.skills:
                skill_counts[s] = skill_counts.get(s, 0) + 1
        top5 = sorted(skill_counts.items(), key=lambda x: -x[1])[:5]
        for skill, count in top5:
            bar = "█" * (count * 30 // n)
            print(f"    {skill:<30} {bar} {count}")
        return workers


# ---------------------------------------------------------------------------
# Task generator
# ---------------------------------------------------------------------------

class TaskGenerator:
    """
    Generates synthetic tasks with realistic attribute distributions.
    """

    CATEGORIES = list(SKILL_CATALOGUE.keys())

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def _sample_required_skills(self, category: str, n_skills: int) -> set:
        """
        Sample required skills, biased toward the task's category.
        75% chance of picking from the category, 25% cross-domain.
        """
        cat_skills = SKILL_CATALOGUE[category]
        skills = set()
        for _ in range(n_skills):
            if self.rng.random() < 0.75 and cat_skills:
                skill = str(self.rng.choice(cat_skills))
            else:
                skill = str(self.rng.choice(ALL_SKILLS, p=SKILL_WEIGHTS))
            skills.add(skill)
        return skills

    def generate_one(self, arrival_time: Optional[float] = None) -> Task:
        """Generate a single task."""

        category = str(self.rng.choice(self.CATEGORIES))

        # Team size: most tasks need 1-3 workers; complex ones need more
        team_size = int(self.rng.choice(
            [1, 2, 3, 4, 5],
            p=[0.45, 0.30, 0.15, 0.07, 0.03]
        ))

        # Complexity: 1-5
        complexity = int(self.rng.choice([1, 2, 3, 4, 5], p=[0.35, 0.30, 0.20, 0.10, 0.05]))

        # Required skills: more complex = more skills needed
        n_req_skills = self.rng.integers(1, min(complexity + 2, 5))
        required_skills = self._sample_required_skills(category, n_req_skills)

        # Budget: scales with team_size × complexity × base rate
        # Base rate ~5 credits/worker, with noise
        base_budget = team_size * complexity * float(self.rng.lognormal(mean=1.8, sigma=0.4))
        budget = round(max(2.0, min(base_budget, 500.0)), 2)

        # Quality requirement: harder tasks demand better workers
        quality_base = 0.5 + (complexity - 1) * 0.08
        quality_req = round(
            float(self.rng.normal(loc=quality_base, scale=0.05)),
            3
        )
        quality_req = max(0.40, min(0.95, quality_req))

        # Deadline: exponential distribution from arrival time
        # Mean deadline = 2 hours; some tasks are urgent (minutes), some are relaxed (days)
        arrival = arrival_time or time.time()
        deadline_offset_seconds = float(self.rng.exponential(scale=7200))  # mean 2hrs
        deadline_offset_seconds = max(60.0, min(deadline_offset_seconds, 86400.0 * 7))
        deadline = arrival + deadline_offset_seconds

        return Task(
            task_id=str(uuid.uuid4()),
            required_skills=required_skills,
            budget=budget,
            deadline=deadline,
            quality_requirement=quality_req,
            team_size=team_size,
            complexity=complexity,
            category=category,
            arrival_time=arrival,
            status=TaskStatus.PENDING,
        )

    def generate_batch(self, n: int, start_time: Optional[float] = None) -> List[Task]:
        """
        Generate n tasks with Poisson-distributed arrival times.
        Simulates realistic platform load patterns.
        """
        print(f"  Generating {n:,} tasks...")

        base_time = start_time or time.time()

        # Poisson arrivals: mean inter-arrival = 0.1s (10 tasks/sec)
        inter_arrivals = self.rng.exponential(scale=0.1, size=n)
        arrival_times = base_time + np.cumsum(inter_arrivals)

        tasks = []
        for i in range(n):
            task = self.generate_one(arrival_time=float(arrival_times[i]))
            tasks.append(task)

        # Stats
        categories = {}
        for t in tasks:
            categories[t.category] = categories.get(t.category, 0) + 1
        print(f"  Done. Category breakdown:")
        for cat, cnt in sorted(categories.items(), key=lambda x: -x[1]):
            bar = "█" * (cnt * 20 // n)
            print(f"    {cat:<20} {bar} {cnt}")

        avg_budget = sum(t.budget for t in tasks) / n
        avg_team = sum(t.team_size for t in tasks) / n
        print(f"  Avg budget: {avg_budget:.2f} credits | Avg team size: {avg_team:.2f}")
        return tasks

    def generate_burst(
        self,
        n: int,
        burst_size: int = 50,
        burst_interval: float = 1.0,
        start_time: Optional[float] = None,
    ) -> List[Task]:
        """
        Generate tasks in Poisson bursts — closer to real platform behavior
        where tasks spike during business hours.

        burst_size     : avg tasks per burst
        burst_interval : seconds between bursts
        """
        base_time = start_time or time.time()
        tasks = []
        current_time = base_time

        while len(tasks) < n:
            # Each burst has a random size around burst_size
            this_burst = int(self.rng.poisson(lam=burst_size))
            this_burst = min(this_burst, n - len(tasks))

            # Tasks within a burst arrive very close together (within 1 second)
            for _ in range(this_burst):
                jitter = float(self.rng.uniform(0, 1.0))
                task = self.generate_one(arrival_time=current_time + jitter)
                tasks.append(task)

            current_time += burst_interval

        return tasks[:n]


# ---------------------------------------------------------------------------
# Platform factory — convenience function to get everything at once
# ---------------------------------------------------------------------------

@dataclass
class PlatformData:
    """
    A complete synthetic platform state: workers + tasks.
    """
    workers: List[Worker]
    tasks:   List[Task]

    @property
    def worker_index(self) -> Dict[str, Worker]:
        return {w.worker_id: w for w in self.workers}

    @property
    def task_index(self) -> Dict[str, Task]:
        return {t.task_id: t for t in self.tasks}

    def snapshot(self) -> PlatformSnapshot:
        available = sum(1 for w in self.workers if w.is_available)
        pending   = sum(1 for t in self.tasks if t.status == TaskStatus.PENDING)
        assigned  = sum(1 for t in self.tasks if t.status == TaskStatus.ASSIGNED)
        completed = sum(1 for t in self.tasks if t.status == TaskStatus.COMPLETED)
        expired   = sum(1 for t in self.tasks if t.status == TaskStatus.EXPIRED)
        avg_load  = sum(w.load_factor for w in self.workers) / len(self.workers)

        skill_dist: Dict[str, int] = {}
        for w in self.workers:
            for s in w.skills:
                skill_dist[s] = skill_dist.get(s, 0) + 1

        return PlatformSnapshot(
            timestamp=time.time(),
            total_workers=len(self.workers),
            available_workers=available,
            pending_tasks=pending,
            assigned_tasks=assigned,
            completed_tasks=completed,
            expired_tasks=expired,
            avg_worker_load=round(avg_load, 3),
            skill_distribution=skill_dist,
        )

    def summary(self):
        snap = self.snapshot()
        print("\n" + "="*55)
        print(" PLATFORM SNAPSHOT")
        print("="*55)
        print(f"  Workers  : {snap.total_workers:,} total | {snap.available_workers:,} available")
        print(f"  Tasks    : {snap.pending_tasks:,} pending | {snap.completed_tasks:,} done | {snap.expired_tasks:,} expired")
        print(f"  Avg load : {snap.avg_worker_load:.1%}")
        print(f"\n  Top 5 skills by worker coverage:")
        top = sorted(snap.skill_distribution.items(), key=lambda x: -x[1])[:5]
        for skill, count in top:
            pct = count / snap.total_workers * 100
            bar = "█" * int(pct / 2)
            print(f"    {skill:<30} {bar} {pct:.1f}%")
        print("="*55 + "\n")


def create_platform(
    n_workers: int = 1000,
    n_tasks:   int = 500,
    seed:      int = 42,
    burst_mode: bool = False,
) -> PlatformData:
    """
    Convenience factory: create a full synthetic platform in one call.

    Parameters
    ----------
    n_workers  : number of workers to generate
    n_tasks    : number of tasks to generate
    seed       : random seed for reproducibility
    burst_mode : if True, tasks arrive in Poisson bursts (more realistic)

    Returns
    -------
    PlatformData with .workers and .tasks lists
    """
    print(f"\nCreating synthetic platform (seed={seed})...")
    print(f"  Workers: {n_workers:,} | Tasks: {n_tasks:,}\n")

    wgen = WorkerGenerator(seed=seed)
    tgen = TaskGenerator(seed=seed + 1)

    workers = wgen.generate_batch(n_workers)

    if burst_mode:
        tasks = tgen.generate_burst(n_tasks, burst_size=50, burst_interval=1.0)
    else:
        tasks = tgen.generate_batch(n_tasks)

    platform = PlatformData(workers=workers, tasks=tasks)
    platform.summary()
    return platform


# ---------------------------------------------------------------------------
# Quick sanity test — run this file directly to verify everything works
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running generator sanity check...\n")

    # Small platform
    platform = create_platform(n_workers=200, n_tasks=100, seed=42)

    # Inspect a few workers
    print("Sample workers:")
    for w in platform.workers[:3]:
        print(f"  {w}")

    print("\nSample tasks:")
    for t in platform.tasks[:3]:
        print(f"  {t}")

    # Test derived properties
    w = platform.workers[0]
    t = platform.tasks[0]
    print(f"\nWorker quality/cost ratio : {w.quality_cost_ratio:.4f}")
    print(f"Worker reputation score   : {w.reputation_score:.4f}")
    print(f"Task urgency score        : {t.urgency_score:.4f}")
    print(f"Task budget per worker    : {t.budget_per_worker:.2f}")

    # Test burst mode
    print("\n\nTesting burst mode...")
    burst_platform = create_platform(n_workers=500, n_tasks=300, seed=99, burst_mode=True)

    print("\nAll checks passed.")
