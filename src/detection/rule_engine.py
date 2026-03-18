"""
Rule-based fraud detection engine.

Applies configurable business rules to flag suspicious transactions.
Each rule produces a risk score component that feeds into the composite score.
"""

from dataclasses import dataclass
from typing import List

import pandas as pd

from src.utils.helpers import RiskScore, setup_logging, load_config

logger = setup_logging("rule_engine")


@dataclass(frozen=True)
class RuleResult:
    """Immutable result from a single rule evaluation."""
    rule_name: str
    triggered: bool
    score: float
    details: str


class RuleEngine:
    """Configurable rule-based fraud detection."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.rules_config = config["detection"]["rule_engine"]

    def evaluate(self, transaction: dict) -> RiskScore:
        """Evaluate all rules against a transaction and return composite risk score."""
        results = [
            self._check_high_amount(transaction),
            self._check_velocity_1h(transaction),
            self._check_velocity_24h(transaction),
            self._check_international_amount(transaction),
            self._check_new_device_high_amount(transaction),
            self._check_odd_hours(transaction),
            self._check_login_attempts(transaction),
            self._check_amount_deviation(transaction),
        ]

        triggered = [r for r in results if r.triggered]
        if not triggered:
            return RiskScore(
                source="rule_engine",
                score=0.0,
                confidence=0.9,
                details={"triggered_rules": [], "num_triggered": 0},
            )

        composite = min(1.0, sum(r.score for r in triggered))
        return RiskScore(
            source="rule_engine",
            score=composite,
            confidence=0.9,
            details={
                "triggered_rules": [
                    {"rule": r.rule_name, "score": r.score, "details": r.details}
                    for r in triggered
                ],
                "num_triggered": len(triggered),
            },
        )

    def evaluate_batch(self, transactions: pd.DataFrame) -> List[RiskScore]:
        """Evaluate rules on a batch of transactions."""
        return [
            self.evaluate(row.to_dict())
            for _, row in transactions.iterrows()
        ]

    def _check_high_amount(self, txn: dict) -> RuleResult:
        threshold = self.rules_config["high_amount_threshold"]
        amount = txn.get("amount", 0)
        triggered = amount > threshold
        return RuleResult(
            rule_name="high_amount",
            triggered=triggered,
            score=min(0.4, (amount / threshold - 1) * 0.2) if triggered else 0.0,
            details=f"Amount ${amount:.2f} exceeds ${threshold}" if triggered else "",
        )

    def _check_velocity_1h(self, txn: dict) -> RuleResult:
        threshold = self.rules_config["velocity_threshold_1h"]
        velocity = txn.get("transaction_velocity_1h", 0)
        triggered = velocity > threshold
        return RuleResult(
            rule_name="velocity_1h",
            triggered=triggered,
            score=min(0.3, (velocity - threshold) * 0.1) if triggered else 0.0,
            details=f"{velocity} txns in 1h (threshold: {threshold})" if triggered else "",
        )

    def _check_velocity_24h(self, txn: dict) -> RuleResult:
        threshold = self.rules_config["velocity_threshold_24h"]
        velocity = txn.get("transaction_velocity_24h", 0)
        triggered = velocity > threshold
        return RuleResult(
            rule_name="velocity_24h",
            triggered=triggered,
            score=min(0.25, (velocity - threshold) * 0.05) if triggered else 0.0,
            details=f"{velocity} txns in 24h (threshold: {threshold})" if triggered else "",
        )

    def _check_international_amount(self, txn: dict) -> RuleResult:
        threshold = self.rules_config["international_amount_threshold"]
        is_intl = txn.get("is_international", 0)
        amount = txn.get("amount", 0)
        triggered = bool(is_intl) and amount > threshold
        return RuleResult(
            rule_name="international_high_amount",
            triggered=triggered,
            score=0.3 if triggered else 0.0,
            details=f"International txn ${amount:.2f}" if triggered else "",
        )

    def _check_new_device_high_amount(self, txn: dict) -> RuleResult:
        threshold = self.rules_config["new_device_amount_threshold"]
        unique_devices = txn.get("unique_devices_7d", 1)
        amount = txn.get("amount", 0)
        triggered = unique_devices > 1 and amount > threshold
        return RuleResult(
            rule_name="new_device_high_amount",
            triggered=triggered,
            score=0.35 if triggered else 0.0,
            details=f"New device + ${amount:.2f}" if triggered else "",
        )

    def _check_odd_hours(self, txn: dict) -> RuleResult:
        start = self.rules_config["odd_hours_start"]
        end = self.rules_config["odd_hours_end"]
        hour = txn.get("hour_of_day", 12)
        amount = txn.get("amount", 0)
        triggered = start <= hour <= end and amount > 500
        return RuleResult(
            rule_name="odd_hours_activity",
            triggered=triggered,
            score=0.2 if triggered else 0.0,
            details=f"Activity at {hour}:00 with ${amount:.2f}" if triggered else "",
        )

    def _check_login_attempts(self, txn: dict) -> RuleResult:
        attempts = txn.get("login_attempts", 1)
        triggered = attempts > 3
        return RuleResult(
            rule_name="multiple_login_attempts",
            triggered=triggered,
            score=min(0.4, attempts * 0.05) if triggered else 0.0,
            details=f"{attempts} login attempts" if triggered else "",
        )

    def _check_amount_deviation(self, txn: dict) -> RuleResult:
        deviation = abs(txn.get("amount_deviation", 0))
        triggered = deviation > 3.0
        return RuleResult(
            rule_name="amount_deviation",
            triggered=triggered,
            score=min(0.3, deviation * 0.05) if triggered else 0.0,
            details=f"Amount {deviation:.1f} std devs from mean" if triggered else "",
        )
