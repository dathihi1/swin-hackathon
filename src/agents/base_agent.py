"""
Base agent interface implementing the ReAct (Reasoning + Acting) pattern.

All specialized agents inherit from this base class. Each agent follows
a think-act-observe loop and produces structured investigation traces.
"""

import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.utils.helpers import AgentTrace, RiskScore, setup_logging


class BaseAgent(ABC):
    """Abstract base class for all fraud detection agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.agent_id = str(uuid.uuid4())[:8]
        self.logger = setup_logging(f"agent.{name}")
        self.traces: List[AgentTrace] = []
        self.step_counter = 0

    @abstractmethod
    def analyze(self, context: dict) -> RiskScore:
        """Analyze the given context and return a risk score."""
        pass

    @abstractmethod
    def investigate(self, entity_id: str, context: dict) -> dict:
        """Conduct a deeper investigation on a flagged entity."""
        pass

    def think(self, observation: str) -> str:
        """Reasoning step - decide what action to take next."""
        self.step_counter += 1
        trace = AgentTrace(
            agent_name=self.name,
            step=self.step_counter,
            action="think",
            reasoning=observation,
            result="",
        )
        self.traces.append(trace)
        return observation

    def act(self, action: str, result: str) -> AgentTrace:
        """Acting step - execute an action and record the result."""
        self.step_counter += 1
        trace = AgentTrace(
            agent_name=self.name,
            step=self.step_counter,
            action=action,
            reasoning="",
            result=result,
        )
        self.traces.append(trace)
        return trace

    def observe(self, observation: str) -> str:
        """Observation step - process the result of an action."""
        self.step_counter += 1
        trace = AgentTrace(
            agent_name=self.name,
            step=self.step_counter,
            action="observe",
            reasoning=observation,
            result="",
        )
        self.traces.append(trace)
        return observation

    def get_traces(self) -> List[dict]:
        """Return all investigation traces."""
        return [t.to_dict() for t in self.traces]

    def reset_traces(self):
        """Clear investigation traces for a new investigation."""
        self.traces = []
        self.step_counter = 0
