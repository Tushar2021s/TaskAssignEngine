"""
core/models.py
==============
Data models for the Task Assignment Engine.

These are the fundamental building blocks that every other module depends on.
Designed to mirror real crowdsourcing platform entities based on:
  - Yadav et al. "Budget and Deadline Aware Task Assignment" (IEEE TETC 2021)
  - Yadav et al. "Multi-Objective Worker Selection using NSGA-II" (ESWA 2022)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Set, Optional, Dict
from enum import Enum
import time
import uuid


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class TaskStatus(Enum):
    PENDING    = "pending"      # arrived, not yet assigned
    ASSIGNED   = "assigned"     # workers allocated
    IN_PROGRESS = "in_progress" # workers working on it
    COMPLETED  = "completed"    # done
    EXPIRED    = "expired"      # deadline passed before assignment
    FAILED     = "failed"       # assigned but not completed


class WorkerStatus(Enum):
    AVAILABLE   = "available"   # ready to take tasks
    BUSY        = "busy"        # at max load
    OFFLINE     = "offline"     # not accepting tasks


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

@dataclass
class Worker:
    """
    Represents a crowdsourcing worker on the platform.

    Attributes
    ----------
    worker_id       : unique identifier
    skills          : set of skill tags, e.g. {"NLP", "image_labeling", "transcription"}
    cost_per_task   : payment demanded per task (in platform credits)
    reliability     : historical task completion quality, 0.0 – 1.0
                      (derived from past acceptance rate × quality scores)
    max_load        : max concurrent tasks this worker can handle
    current_load    : tasks currently assigned to this worker
    status          : WorkerStatus enum
    experience_yrs  : proxy for expertise level (used in team formation)
    location        : optional geo tag for location-sensitive tasks
    joined_at       : unix timestamp of when worker joined
    total_completed : lifetime completed tasks (reputation signal)
    """

    worker_id:       str
    skills:          Set[str]
    cost_per_task:   float
    reliability:     float                  # 0.0 – 1.0
    max_load:        int        = 3
    current_load:    int        = 0
    status:          WorkerStatus = WorkerStatus.AVAILABLE
    experience_yrs:  float      = 1.0
    location:        Optional[str] = None
    joined_at:       float      = field(default_factory=time.time)
    total_completed: int        = 0

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return (
            self.status == WorkerStatus.AVAILABLE
            and self.current_load < self.max_load
        )

    @property
    def load_factor(self) -> float:
        """0.0 = idle, 1.0 = at max capacity."""
        return self.current_load / self.max_load if self.max_load > 0 else 1.0

    @property
    def quality_cost_ratio(self) -> float:
        """
        Bang-per-buck score used in greedy sorting.
        Higher = better worker to pick first.
        """
        return self.reliability / self.cost_per_task if self.cost_per_task > 0 else 0.0

    @property
    def reputation_score(self) -> float:
        """
        Composite score blending reliability, experience, and volume.
        Used in NSGA-II fitness evaluation.
        """
        volume_bonus = min(self.total_completed / 1000.0, 0.2)  # caps at +0.2
        return min(1.0, self.reliability * 0.7 + (self.experience_yrs / 10.0) * 0.1 + volume_bonus)

    # ------------------------------------------------------------------
    # State mutations
    # ------------------------------------------------------------------

    def assign_task(self):
        """Call this when a task is assigned to the worker."""
        self.current_load += 1
        if self.current_load >= self.max_load:
            self.status = WorkerStatus.BUSY

    def complete_task(self):
        """Call this when a task is completed by the worker."""
        self.current_load = max(0, self.current_load - 1)
        self.total_completed += 1
        if self.status == WorkerStatus.BUSY:
            self.status = WorkerStatus.AVAILABLE

    def __repr__(self):
        return (
            f"Worker(id={self.worker_id[:8]}, "
            f"skills={self.skills}, "
            f"cost={self.cost_per_task:.2f}, "
            f"reliability={self.reliability:.2f}, "
            f"load={self.current_load}/{self.max_load})"
        )

    def __hash__(self):
        return hash(self.worker_id)

    def __eq__(self, other):
        return isinstance(other, Worker) and self.worker_id == other.worker_id


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

@dataclass
class Task:
    """
    Represents a task posted by a requester on the platform.

    Attributes
    ----------
    task_id            : unique identifier
    required_skills    : skills at least one team member must cover collectively
    budget             : max total payment the requester will pay (all workers combined)
    deadline           : unix timestamp — task expires if not completed by then
    quality_requirement: min acceptable average reliability of assigned team, 0.0 – 1.0
    team_size          : how many workers are needed to complete this task
    complexity         : 1 (simple) – 5 (expert-level), affects time estimate
    category           : task type label, e.g. "annotation", "transcription"
    status             : TaskStatus enum
    arrival_time       : when this task entered the system
    assigned_workers   : list of worker IDs after assignment
    actual_cost        : what was actually paid (set after assignment)
    """

    task_id:             str
    required_skills:     Set[str]
    budget:              float
    deadline:            float          # unix timestamp
    quality_requirement: float = 0.7   # default: need at least 0.7 reliability
    team_size:           int   = 1
    complexity:          int   = 1      # 1–5
    category:            str   = "general"
    status:              TaskStatus = TaskStatus.PENDING
    arrival_time:        float = field(default_factory=time.time)
    assigned_workers:    List[str] = field(default_factory=list)
    actual_cost:         float = 0.0

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def time_to_deadline(self) -> float:
        """Seconds remaining until deadline. Negative = already expired."""
        return self.deadline - time.time()

    @property
    def is_expired(self) -> bool:
        return time.time() > self.deadline

    @property
    def urgency_score(self) -> float:
        """
        0.0 = plenty of time, 1.0 = deadline imminent.
        Used for priority queue ordering.
        """
        ttd = self.time_to_deadline
        if ttd <= 0:
            return 1.0
        # Normalize: tasks due within 60 seconds score close to 1.0
        return max(0.0, min(1.0, 1.0 - (ttd / 3600.0)))

    @property
    def budget_per_worker(self) -> float:
        """Max each worker can be paid if budget is split evenly."""
        return self.budget / self.team_size if self.team_size > 0 else self.budget

    # ------------------------------------------------------------------
    # State mutations
    # ------------------------------------------------------------------

    def mark_assigned(self, worker_ids: List[str], cost: float):
        self.assigned_workers = worker_ids
        self.actual_cost = cost
        self.status = TaskStatus.ASSIGNED

    def mark_expired(self):
        self.status = TaskStatus.EXPIRED

    def mark_completed(self):
        self.status = TaskStatus.COMPLETED

    def __repr__(self):
        return (
            f"Task(id={self.task_id[:8]}, "
            f"skills={self.required_skills}, "
            f"budget={self.budget:.2f}, "
            f"team={self.team_size}, "
            f"ttd={self.time_to_deadline:.0f}s, "
            f"status={self.status.value})"
        )

    def __hash__(self):
        return hash(self.task_id)

    def __lt__(self, other):
        """Enables min-heap ordering by deadline."""
        return self.deadline < other.deadline


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

@dataclass
class Assignment:
    """
    The output of the assignment algorithm — a mapping of workers to a task.

    This is what the engine produces and the benchmarker measures.
    """

    task_id:          str
    worker_ids:       List[str]
    total_cost:       float
    expected_quality: float                   # avg reliability of assigned workers
    algorithm_used:   str       = "greedy"    # which algorithm produced this
    assigned_at:      float     = field(default_factory=time.time)
    latency_ms:       float     = 0.0         # time from task arrival to assignment

    @property
    def is_valid(self) -> bool:
        """An assignment is only valid if at least one worker was assigned."""
        return len(self.worker_ids) > 0

    @property
    def cost_efficiency(self) -> float:
        """Quality per unit cost — key metric for benchmarking."""
        return self.expected_quality / self.total_cost if self.total_cost > 0 else 0.0

    def __repr__(self):
        return (
            f"Assignment(task={self.task_id[:8]}, "
            f"workers={len(self.worker_ids)}, "
            f"cost={self.total_cost:.2f}, "
            f"quality={self.expected_quality:.3f}, "
            f"algo={self.algorithm_used}, "
            f"latency={self.latency_ms:.2f}ms)"
        )


# ---------------------------------------------------------------------------
# Platform snapshot (used for benchmarking state)
# ---------------------------------------------------------------------------

@dataclass
class PlatformSnapshot:
    """
    A frozen view of platform state at a moment in time.
    Used to feed consistent state to benchmark runs.
    """
    timestamp:    float
    total_workers: int
    available_workers: int
    pending_tasks: int
    assigned_tasks: int
    completed_tasks: int
    expired_tasks: int
    avg_worker_load: float
    skill_distribution: Dict[str, int]   # skill -> count of workers with that skill

    def __repr__(self):
        return (
            f"Snapshot(t={self.timestamp:.0f}, "
            f"workers={self.available_workers}/{self.total_workers} avail, "
            f"tasks=pending:{self.pending_tasks} done:{self.completed_tasks})"
        )
