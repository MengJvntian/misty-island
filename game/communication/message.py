from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from time import time
from typing import Any
from uuid import uuid4


class MessageType(str, Enum):
    """Supported communication categories between agents and systems."""

    DIRECT = "direct"
    BROADCAST = "broadcast"
    SYSTEM = "system"
    ACTION_RESULT = "action_result"


@dataclass(frozen=True)
class AgentMessage:
    """Low-coupling message protocol used by Role 4.

    The shape mirrors the plan document's minimal sender/receiver/content
    contract while adding IDs, timestamps, and metadata needed by an event bus.
    """

    sender: str
    receiver: str | None
    content: str
    message_type: MessageType = MessageType.DIRECT
    message_id: str = field(default_factory=lambda: f"msg_{uuid4().hex}")
    timestamp: float = field(default_factory=time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sender:
            raise ValueError("sender cannot be empty")
        if self.message_type == MessageType.DIRECT and not self.receiver:
            raise ValueError("direct messages require receiver")
        if not self.content:
            raise ValueError("content cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["message_type"] = self.message_type.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMessage":
        normalized = dict(data)
        if "message_type" in normalized:
            normalized["message_type"] = MessageType(normalized["message_type"])
        return cls(**normalized)
