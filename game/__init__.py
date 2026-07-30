"""Unified local runtime for the multi-agent survival game."""

from .adapter.agent_adapter import Role4IntegrationAdapter, WorldRuntime
from .communication import AgentMessage, CommunicationManager, MessageType
from .event import EventBus, EventEnvelope
from .evaluation import EvaluationResult, IntegrationEvaluator

__all__ = [
    "AgentMessage", "CommunicationManager", "EvaluationResult", "EventBus",
    "EventEnvelope", "IntegrationEvaluator", "MessageType",
    "Role4IntegrationAdapter", "WorldRuntime",
]
