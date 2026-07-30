"""Test package and compatibility aliases for legacy test imports.

Production code imports only from ``game``.  The aliases keep the recovered
role-level tests executable while their historical module names are retired.
"""

import sys

from game import communication, evaluation, event
from game import adapter as adapter
from game import agents, llm
from game.world import unified_api

sys.modules.setdefault("agent_system", agents)
sys.modules.setdefault("role3_agent", llm)
sys.modules.setdefault("unified_api", unified_api)
sys.modules.setdefault("integration", sys.modules["game"])
sys.modules.setdefault("integration.adapter", adapter)
sys.modules.setdefault("integration.communication", communication)
sys.modules.setdefault("integration.evaluation", evaluation)
sys.modules.setdefault("integration.event", event)
