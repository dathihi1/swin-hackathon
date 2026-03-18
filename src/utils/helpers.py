"""Utility functions for the fraud detection system."""

import yaml
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field, asdict


PROJECT_ROOT = Path(__file__).parent.parent.parent


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


@dataclass(frozen=True)
class RiskScore:
    """Immutable risk score from a detection layer."""
    source: str
    score: float
    confidence: float
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Alert:
    """Immutable alert raised by the system."""
    alert_id: str
    transaction_id: str
    user_id: str
    timestamp: str
    risk_scores: tuple
    composite_score: float
    decision: str  # "approve", "investigate", "decline"
    agent_traces: tuple = ()
    case_report: str = ""

    def to_dict(self) -> dict:
        result = asdict(self)
        result["risk_scores"] = [rs for rs in self.risk_scores]
        result["agent_traces"] = [at for at in self.agent_traces]
        return result


@dataclass(frozen=True)
class AgentTrace:
    """Immutable trace of an agent's reasoning step."""
    agent_name: str
    step: int
    action: str
    reasoning: str
    result: str
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


class Timer:
    """Context manager for timing operations."""

    def __init__(self, name: str, logger: logging.Logger = None):
        self.name = name
        self.logger = logger
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = (time.perf_counter() - self.start) * 1000
        if self.logger:
            self.logger.info(f"{self.name}: {self.elapsed:.1f}ms")
