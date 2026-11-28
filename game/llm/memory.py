"""In-memory episodic memory with transparent, dependency-free retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4
from copy import deepcopy
import re


MEMORY_SNAPSHOT_VERSION = "role3-memory.v1"


EVENT_MEMORY_TAGS: dict[str, tuple[str, ...]] = {
    "trade_result": ("trade_result", "trade"),
    "promise": ("promise",),
    "breach": ("breach", "suspicion"),
    "overheard": ("overheard", "private_information"),
    "team_result": ("team_result", "team"),
    "duty_assignment": ("duty_assignment", "duty"),
    "vote_result": ("vote_result", "vote"),
    "elimination": ("elimination",),
}


def _terms(text: str) -> set[str]:
    terms = set(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text.lower()))
    return terms | {
        term[index:index + 2]
        for term in terms if re.fullmatch(r"[\u4e00-\u9fff]+", term)
        for index in range(len(term) - 1)
    }


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    agent_id: str
    summary: str
    tags: tuple[str, ...]
    importance: int
    timestamp: int
    location_id: str | None = None
    participants: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        data["participants"] = list(self.participants)
        return data


class MemoryStore:
    """Stores memories per agent and ranks them by relevance, importance, and recency."""

    def __init__(self) -> None:
        self._records: dict[str, list[MemoryRecord]] = {}

    def add(
        self,
        agent_id: str,
        summary: str,
        *,
        tags: Iterable[str] = (),
        importance: int = 5,
        timestamp: int | None = None,
        location_id: str | None = None,
        participants: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        if not agent_id or not summary.strip():
            raise ValueError("agent_id and summary are required")
        record = MemoryRecord(
            memory_id=str(uuid4()),
            agent_id=agent_id,
            summary=summary.strip(),
            tags=tuple(sorted({tag.strip() for tag in tags if tag.strip()})),
            importance=max(1, min(10, int(importance))),
            timestamp=int(timestamp if timestamp is not None else datetime.now(timezone.utc).timestamp()),
            location_id=location_id,
            participants=tuple(sorted({person for person in participants if person})),
            metadata=metadata or {},
        )
        self._records.setdefault(agent_id, []).append(record)
        return record

    def add_event(self, agent_id: str, event: dict[str, Any], tags: Iterable[str] = ()) -> MemoryRecord:
        event_type = str(event.get("type") or event.get("event_type") or "event")
        event_tags = EVENT_MEMORY_TAGS.get(event_type, (event_type,))
        metadata = dict(event.get("metadata", event.get("payload", {})))
        event_id = event.get("event_id") or event.get("eventId")
        if event_id:
            metadata.setdefault("event_id", event_id)
        return self.add(
            agent_id=agent_id,
            summary=str(event.get("description", event_type or "world event")),
            tags=[*tags, *event_tags],
            importance=int(event.get("importance", event.get("intensity", 0.5) * 10)),
            timestamp=_event_timestamp(event.get("timestamp")),
            location_id=event.get("locationId") or event.get("location_id"),
            participants=event.get("participants", []),
            metadata=metadata,
        )

    def retrieve(self, agent_id: str, query: str, *, top_k: int = 5, now: int | None = None) -> list[MemoryRecord]:
        records = self._records.get(agent_id, [])
        if not records:
            return []
        query_terms = _terms(query)
        exact_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        reference_time = int(now if now is not None else max(record.timestamp for record in records))

        def score(record: MemoryRecord) -> tuple[float, int, int]:
            haystack = " ".join([record.summary, *record.tags, *record.participants, record.location_id or ""])
            overlap = len(query_terms & _terms(haystack))
            participant_matches = len(exact_terms.intersection(record.participants))
            age = max(0, reference_time - record.timestamp)
            recency = 1 / (1 + age / 3600)
            weighted = overlap * 4 + participant_matches * 8 + record.importance * 0.6 + recency
            return (weighted, record.importance, record.timestamp)

        return sorted(records, key=score, reverse=True)[:max(1, top_k)]

    def list_for_agent(self, agent_id: str) -> list[MemoryRecord]:
        return list(self._records.get(agent_id, []))

    def export_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable, versioned copy of all private memories."""
        return {
            "schema_version": MEMORY_SNAPSHOT_VERSION,
            "records_by_agent": {
                agent_id: [record.to_dict() for record in records]
                for agent_id, records in sorted(self._records.items())
            },
        }

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Atomically replace memory contents after validating the full snapshot."""
        if not isinstance(snapshot, dict):
            raise ValueError("Memory snapshot must be an object")
        if snapshot.get("schema_version") != MEMORY_SNAPSHOT_VERSION:
            raise ValueError("Unsupported Role3 memory snapshot version")
        raw_records = snapshot.get("records_by_agent")
        if not isinstance(raw_records, dict):
            raise ValueError("records_by_agent must be an object")

        restored: dict[str, list[MemoryRecord]] = {}
        seen_ids: set[str] = set()
        for agent_id, records in raw_records.items():
            if not isinstance(agent_id, str) or not agent_id:
                raise ValueError("Memory snapshot contains an invalid agent ID")
            if not isinstance(records, list):
                raise ValueError(f"Memory records for {agent_id} must be a list")
            restored[agent_id] = []
            for raw in records:
                record = _record_from_snapshot(agent_id, raw)
                if record.memory_id in seen_ids:
                    raise ValueError(f"Duplicate memory_id: {record.memory_id}")
                seen_ids.add(record.memory_id)
                restored[agent_id].append(record)

        self._records = restored


def _record_from_snapshot(agent_id: str, raw: Any) -> MemoryRecord:
    if not isinstance(raw, dict):
        raise ValueError(f"Memory record for {agent_id} must be an object")
    required = {"memory_id", "agent_id", "summary", "tags", "importance", "timestamp"}
    missing = required - set(raw)
    if missing:
        raise ValueError(
            f"Memory record is missing fields: {', '.join(sorted(missing))}"
        )
    if raw["agent_id"] != agent_id:
        raise ValueError("Memory record agent_id does not match its owner")
    if not isinstance(raw["memory_id"], str) or not raw["memory_id"]:
        raise ValueError("memory_id must be a non-empty string")
    if not isinstance(raw["summary"], str) or not raw["summary"].strip():
        raise ValueError("Memory summary must be a non-empty string")
    tags = raw["tags"]
    participants = raw.get("participants", [])
    metadata = raw.get("metadata", {})
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("Memory tags must be a string list")
    if not isinstance(participants, list) or not all(
        isinstance(value, str) for value in participants
    ):
        raise ValueError("Memory participants must be a string list")
    if not isinstance(metadata, dict):
        raise ValueError("Memory metadata must be an object")
    importance = raw["importance"]
    timestamp = raw["timestamp"]
    if not isinstance(importance, int) or isinstance(importance, bool) or not 1 <= importance <= 10:
        raise ValueError("Memory importance must be an integer from 1 to 10")
    if not isinstance(timestamp, int) or isinstance(timestamp, bool):
        raise ValueError("Memory timestamp must be an integer")
    location_id = raw.get("location_id")
    if location_id is not None and not isinstance(location_id, str):
        raise ValueError("Memory location_id must be a string or null")
    return MemoryRecord(
        memory_id=raw["memory_id"],
        agent_id=agent_id,
        summary=raw["summary"].strip(),
        tags=tuple(tags),
        importance=importance,
        timestamp=timestamp,
        location_id=location_id,
        participants=tuple(participants),
        metadata=deepcopy(metadata),
    )


def _event_timestamp(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
        except ValueError:
            pass
    return int(datetime.now(timezone.utc).timestamp())
