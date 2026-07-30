from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Iterable

from .message import AgentMessage, MessageType


class CommunicationManager:
    """In-memory message router for Role 4.

    It does not know about Role 2 internals or Role 3 memory storage. Callers can
    drain messages and decide whether to turn them into GameEvent objects.
    """

    def __init__(self) -> None:
        self._inboxes: dict[str, Deque[AgentMessage]] = defaultdict(deque)
        self._broadcasts: Deque[AgentMessage] = deque()
        self._history: list[AgentMessage] = []

    def send(self, message: AgentMessage) -> AgentMessage:
        self._history.append(message)
        if message.message_type == MessageType.BROADCAST:
            self._broadcasts.append(message)
        elif message.receiver is not None:
            self._inboxes[message.receiver].append(message)
        return message

    def direct(
        self,
        sender: str,
        receiver: str,
        content: str,
        **metadata: object,
    ) -> AgentMessage:
        return self.send(
            AgentMessage(
                sender=sender,
                receiver=receiver,
                content=content,
                metadata=dict(metadata),
            )
        )

    def broadcast(
        self,
        sender: str,
        content: str,
        receivers: Iterable[str] | None = None,
        **metadata: object,
    ) -> AgentMessage:
        receiver_list = list(receivers or [])
        return self.send(
            AgentMessage(
                sender=sender,
                receiver=None,
                content=content,
                message_type=MessageType.BROADCAST,
                metadata={**dict(metadata), "receivers": receiver_list},
            )
        )

    def drain(self, agent_id: str) -> list[AgentMessage]:
        messages = list(self._inboxes.pop(agent_id, deque()))
        remaining_broadcasts: Deque[AgentMessage] = deque()
        for message in self._broadcasts:
            receivers = message.metadata.get("receivers", [])
            if not receivers or agent_id in receivers:
                messages.append(message)
            else:
                remaining_broadcasts.append(message)
        self._broadcasts = remaining_broadcasts
        return messages

    def history(self) -> list[AgentMessage]:
        return list(self._history)
