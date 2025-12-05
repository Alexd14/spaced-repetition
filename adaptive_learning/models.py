from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import Field, field_validator
from pydantic.dataclasses import dataclass

from adaptive_learning.services.dspy_models import (
    TopicExtraction,
    TopicPrerequisiteExtraction,
)


@dataclass(kw_only=True, frozen=True)
class Source:
    source_id: str
    name: str
    file_path: str
    added_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(kw_only=True)
class Topic:
    topic_id: str
    name: str
    description: str
    source_id: str
    last_practice_time: datetime
    created_dt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    curve_state: Dict[str, Any] = Field(default_factory=dict)

    def to_extraction(self) -> TopicExtraction:
        return TopicExtraction(
            name=self.name,
            description=self.description,
        )


@dataclass(frozen=True, kw_only=True)
class Prerequisite:
    prerequisite: Topic
    dependent: Topic
    strength: int

    def to_prerequisite(self) -> TopicPrerequisiteExtraction:
        return TopicPrerequisiteExtraction(
            topic=self.dependent.name,
            prerequisite=self.prerequisite.name,
            explanation=self.strength,
        )


@dataclass(kw_only=True, frozen=True)
class TopicCluster:
    topics: List[Topic]

    def __post_init__(self):
        if not self.topics:
            raise ValueError("TopicCluster.topics must contain at least one Topic")

    @property
    def is_multi_topic(self) -> bool:
        return len(self.topics) > 1


@dataclass(kw_only=True, frozen=True)
class Problem:
    problem_id: str
    topic_ids: List[str]
    topic_name: str
    question: str
    solution: str
    time_to_solve: int
    difficulty: str
    topic_last_practiced_at: Optional[datetime] = None

    @field_validator("topic_ids", mode="before")
    @classmethod
    def validate_topic_ids(cls, v):
        if isinstance(v, str):
            return [v]
        return v


@dataclass(frozen=True, kw_only=True)
class ProblemResult:
    problem_id: str
    topic_id: str
    outcome: int  # 0/1
    timestamp: datetime


@dataclass(frozen=True, kw_only=True)
class TopicProblemHistory:
    problem: Problem
    result: ProblemResult

    def format_for_llm(self) -> str:
        outcome_str = "CORRECT" if self.result.outcome == 1 else "INCORRECT"
        return f"[{self.result.timestamp}] {outcome_str}:\n{self.problem.question}"


@dataclass(frozen=True, kw_only=True)
class ProblemSet:
    problem_set_id: str
    problems: List[Problem]
    results: List[ProblemResult]
    created_dt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def empty(cls) -> "ProblemSet":
        """Create an empty problem set."""
        from nanoid import generate

        return cls(
            problem_set_id=generate(size=6),
            problems=[],
            results=[],
            created_dt=datetime.now(timezone.utc),
        )
