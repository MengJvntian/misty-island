from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


def clamp(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    return max(minimum, min(maximum, float(value)))


class GoalStatus(str, Enum):
    INACTIVE = "inactive"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


@dataclass
class Persona:
    agent_id: str
    name: str
    role: str
    background: str
    personality: dict[str, float]
    abilities: list[str] = field(default_factory=list)
    initial_knowledge: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id cannot be empty")
        if not self.name:
            raise ValueError("name cannot be empty")

        for trait, value in list(self.personality.items()):
            self.personality[trait] = clamp(value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RelationshipState:
    trust: float = 0.5
    suspicion: float = 0.0
    affinity: float = 0.5

    def __post_init__(self) -> None:
        self.trust = clamp(self.trust)
        self.suspicion = clamp(self.suspicion)
        self.affinity = clamp(self.affinity)

    def apply_changes(self, changes: dict[str, float]) -> None:
        self.trust = clamp(self.trust + changes.get("trust", 0.0))
        self.suspicion = clamp(
            self.suspicion + changes.get("suspicion", 0.0)
        )
        self.affinity = clamp(self.affinity + changes.get("affinity", 0.0))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RelationshipState":
        return cls(
            trust=data.get("trust", 0.5),
            suspicion=data.get("suspicion", 0.0),
            affinity=data.get("affinity", 0.5),
        )


@dataclass
class AgentState:
    agent_id: str
    emotions: dict[str, float] = field(
        default_factory=lambda: {
            "joy": 0.0,
            "sadness": 0.0,
            "anger": 0.0,
            "fear": 0.0,
        }
    )
    relationships: dict[str, RelationshipState] = field(default_factory=dict)
    energy: float = 1.0
    health: float = 1.0
    task_state: str = "idle"
    location_id: str = "unknown"

    def __post_init__(self) -> None:
        self.energy = clamp(self.energy)
        self.health = clamp(self.health)

        for emotion, value in list(self.emotions.items()):
            self.emotions[emotion] = clamp(value)

        converted: dict[str, RelationshipState] = {}
        for target_id, value in self.relationships.items():
            if isinstance(value, RelationshipState):
                converted[target_id] = value
            elif isinstance(value, dict):
                converted[target_id] = RelationshipState.from_dict(value)
            else:
                raise TypeError(
                    "relationship value must be a dict or RelationshipState"
                )
        self.relationships = converted

    def update_emotions(self, changes: dict[str, float]) -> None:
        for emotion, delta in changes.items():
            current = self.emotions.get(emotion, 0.0)
            self.emotions[emotion] = clamp(current + delta)

    def apply_emotion_decay(self, decay_rate: float = 0.05) -> None:
        decay_rate = clamp(decay_rate)
        for emotion, value in self.emotions.items():
            self.emotions[emotion] = clamp(
                value * (1.0 - decay_rate)
            )

    def update_relationship(
        self,
        target_id: str,
        changes: dict[str, float],
    ) -> None:
        relationship = self.relationships.setdefault(
            target_id,
            RelationshipState(),
        )
        relationship.apply_changes(changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Goal:
    goal_id: str
    description: str
    base_priority: float
    status: GoalStatus = GoalStatus.INACTIVE
    emotion_weights: dict[str, float] = field(default_factory=dict)
    task_state_bonus: dict[str, float] = field(default_factory=dict)
    success_conditions: list[dict[str, Any]] = field(default_factory=list)
    failure_conditions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.goal_id:
            raise ValueError("goal_id cannot be empty")
        self.base_priority = clamp(self.base_priority)

        if isinstance(self.status, str):
            self.status = GoalStatus(self.status)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["status"] = self.status.value
        return result


@dataclass
class GameEvent:
    event_id: str
    event_type: str
    actor_id: str
    target_id: str | None
    location_id: str
    intensity: float = 0.5
    timestamp: int = 0
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.intensity = clamp(self.intensity)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    persona: Persona
    initial_state: AgentState
    goals: list[Goal]


@dataclass
class PlanStep:
    action: str
    target_id: str | None = None
    purpose: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Plan:
    agent_id: str
    goal_id: str
    steps: list[PlanStep]
    planner_type: str = "rule_based"
    reasoning_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldContext:
    agent_id: str
    location_id: str
    nearby_entities: list[str] = field(default_factory=list)
    available_actions: list[str] = field(default_factory=list)
    reachable_locations: list[str] = field(default_factory=list)
    interactable_targets: list[str] = field(default_factory=list)
    world_facts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlanValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class GoalEvaluationResult:
    goal_id: str
    previous_status: GoalStatus
    new_status: GoalStatus
    reason: str
    matched_condition: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["previous_status"] = self.previous_status.value
        result["new_status"] = self.new_status.value
        return result


@dataclass
class ReplanResult:
    original_plan: Plan
    original_validation: PlanValidationResult
    final_plan: Plan
    final_validation: PlanValidationResult
    replanned: bool
    used_fallback: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class PlanRuntimeInfo:
    plan_id: str
    created_revision: int | float | str | None = None
    expires_revision: int | float | None = None
    request_id: str | None = None
    executed_steps: list[int] = field(default_factory=list)
    planner_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentDecisionResult:
    agent_id: str
    state: AgentState
    active_goal: Goal
    plan: Plan
    validation: PlanValidationResult
    plan_id: str | None = None
    used_fallback: bool = False
    planner_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "state": self.state.to_dict(),
            "active_goal": self.active_goal.to_dict(),
            "plan": self.plan.to_dict(),
            "validation": self.validation.to_dict(),
            "plan_id": self.plan_id,
            "used_fallback": self.used_fallback,
            "planner_error": self.planner_error,
        }


@dataclass
class FeedbackProcessingResult:
    agent_id: str
    evaluation: GoalEvaluationResult
    next_goal: Goal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "evaluation": self.evaluation.to_dict(),
            "next_goal": (
                self.next_goal.to_dict()
                if self.next_goal is not None
                else None
            ),
        }
