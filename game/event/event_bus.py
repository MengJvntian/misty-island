from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from time import time
from typing import Any, Callable
from uuid import uuid4


@dataclass(frozen=True)
class EventEnvelope:
    """Generic event payload for Role 4 orchestration."""

    event_type: str
    source: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: f"evt_{uuid4().hex}")
    timestamp: float = field(default_factory=time)
    sequence: int = 0

    def __post_init__(self) -> None:
        if not self.event_type:
            raise ValueError("event_type cannot be empty")
        if not self.source:
            raise ValueError("source cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EventHandler = Callable[[EventEnvelope], None]


class EventBus:
    """Small synchronous pub/sub bus.

    The bus keeps Role 4 modules decoupled: the adapter can publish action
    results, communication can publish messages, and evaluation can observe
    without creating circular dependencies.
    """

    WILDCARD = "*"

    def __init__(self) -> None:
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)
        self._history: list[EventEnvelope] = []
        self._next_sequence = 1

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        self._subscribers[event_type].append(handler)

    @property
    def next_sequence(self) -> int:
        return self._next_sequence

    def publish(self, event: EventEnvelope) -> EventEnvelope:
        for previous in self._history:
            if previous.event_id == event.event_id:
                if previous.to_dict() != event.to_dict():
                    raise ValueError(f"Conflicting duplicate event_id: {event.event_id}")
                return previous
        if event.sequence <= 0:
            event = EventEnvelope(
                event_type=event.event_type,
                source=event.source,
                payload=dict(event.payload),
                event_id=event.event_id,
                timestamp=event.timestamp,
                sequence=self._next_sequence,
            )
        self._next_sequence = max(self._next_sequence, event.sequence + 1)
        self._history.append(event)
        handlers = [
            *self._subscribers.get(event.event_type, []),
            *self._subscribers.get(self.WILDCARD, []),
        ]
        for handler in handlers:
            handler(event)
        return event

    def emit(
        self,
        event_type: str,
        source: str,
        payload: dict[str, Any] | None = None,
    ) -> EventEnvelope:
        return self.publish(
            EventEnvelope(
                event_type=event_type,
                source=source,
                payload=payload or {},
            )
        )

    def history(self, event_type: str | None = None) -> list[EventEnvelope]:
        if event_type is None:
            return list(self._history)
        return [event for event in self._history if event.event_type == event_type]

    def export_snapshot(self, limit: int = 1000) -> dict[str, Any]:
        """Export the local event log and cursor for restart-safe replay."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        return {
            "schema_version": "role4-event-bus.v1",
            "next_sequence": self._next_sequence,
            "history": [event.to_dict() for event in self._history[-limit:]],
        }

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Validate and replace the event log without notifying subscribers."""
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != "role4-event-bus.v1":
            raise ValueError("Unsupported Role4 event bus snapshot version")
        raw_history = snapshot.get("history")
        next_sequence = snapshot.get("next_sequence")
        if not isinstance(raw_history, list) or not isinstance(next_sequence, int) or next_sequence < 1:
            raise ValueError("Invalid Role4 event bus snapshot")
        restored: list[EventEnvelope] = []
        seen_ids: set[str] = set()
        seen_sequences: set[int] = set()
        for raw in raw_history:
            if not isinstance(raw, dict):
                raise ValueError("Event history entries must be objects")
            event = EventEnvelope(
                event_type=str(raw.get("event_type", "")),
                source=str(raw.get("source", "")),
                payload=dict(raw.get("payload", {})),
                event_id=str(raw.get("event_id", "")),
                timestamp=float(raw.get("timestamp", 0)),
                sequence=int(raw.get("sequence", 0)),
            )
            if not event.event_id or event.sequence <= 0:
                raise ValueError("Event history requires event_id and positive sequence")
            if event.event_id in seen_ids or event.sequence in seen_sequences:
                raise ValueError("Event history contains duplicate IDs or sequences")
            seen_ids.add(event.event_id)
            seen_sequences.add(event.sequence)
            restored.append(event)
        if restored and next_sequence <= max(event.sequence for event in restored):
            raise ValueError("next_sequence must be greater than the last event sequence")
        self._history = restored
        self._next_sequence = next_sequence
