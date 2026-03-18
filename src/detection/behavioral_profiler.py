"""
Behavioral profiling for account takeover detection.

Maintains per-user behavioral baselines and detects deviations
that indicate potential account takeover. Uses statistical
profiling of transaction patterns, session behavior, and
device/location patterns.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.helpers import RiskScore, setup_logging, load_config

logger = setup_logging("behavioral_profiler")


@dataclass(frozen=True)
class BehavioralBaseline:
    """Immutable behavioral baseline for a user."""
    user_id: str
    avg_amount: float
    std_amount: float
    typical_hours: tuple
    avg_session_duration: float
    std_session_duration: float
    primary_devices: tuple
    primary_ips: tuple
    avg_login_attempts: float
    transaction_count: int
    avg_velocity_1h: float
    avg_velocity_24h: float


class BehavioralProfiler:
    """Statistical behavioral profiling for account takeover detection."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.deviation_threshold = config["detection"]["behavioral"]["deviation_threshold"]
        self.baselines: Dict[str, BehavioralBaseline] = {}

    def build_baselines(self, transactions: pd.DataFrame):
        """Build behavioral baselines from historical transaction data."""
        # Only use non-fraud transactions for baselines
        clean_txns = transactions[transactions["is_fraud"] == 0]

        for user_id, group in clean_txns.groupby("user_id"):
            if len(group) < 5:
                continue

            typical_hours = tuple(
                group["hour_of_day"].value_counts().head(5).index.tolist()
            )
            primary_devices = tuple(
                group["device_id"].value_counts().head(3).index.tolist()
            )
            primary_ips = tuple(
                group["ip_address"].value_counts().head(3).index.tolist()
            )

            baseline = BehavioralBaseline(
                user_id=user_id,
                avg_amount=float(group["amount"].mean()),
                std_amount=float(group["amount"].std()) if len(group) > 1 else 0.0,
                typical_hours=typical_hours,
                avg_session_duration=float(group["session_duration"].mean()),
                std_session_duration=float(group["session_duration"].std()) if len(group) > 1 else 0.0,
                primary_devices=primary_devices,
                primary_ips=primary_ips,
                avg_login_attempts=float(group["login_attempts"].mean()),
                transaction_count=len(group),
                avg_velocity_1h=float(group["transaction_velocity_1h"].mean()),
                avg_velocity_24h=float(group["transaction_velocity_24h"].mean()),
            )
            self.baselines[user_id] = baseline

        logger.info(f"Built baselines for {len(self.baselines)} users")

    def analyze(self, transaction: dict) -> RiskScore:
        """Analyze a transaction against the user's behavioral baseline."""
        user_id = transaction.get("user_id", "")
        baseline = self.baselines.get(user_id)

        if baseline is None:
            return RiskScore(
                source="behavioral_profiler",
                score=0.3,  # slight risk for unknown users
                confidence=0.3,
                details={"reason": "no_baseline", "user_id": user_id},
            )

        deviations = self._compute_deviations(transaction, baseline)
        anomaly_score = self._compute_anomaly_score(deviations)

        return RiskScore(
            source="behavioral_profiler",
            score=anomaly_score,
            confidence=min(0.9, baseline.transaction_count / 100),
            details={
                "deviations": deviations,
                "baseline_txn_count": baseline.transaction_count,
                "is_new_device": deviations.get("new_device", False),
                "is_new_ip": deviations.get("new_ip", False),
            },
        )

    def analyze_batch(self, transactions: pd.DataFrame) -> List[RiskScore]:
        """Analyze a batch of transactions."""
        return [
            self.analyze(row.to_dict())
            for _, row in transactions.iterrows()
        ]

    def _compute_deviations(self, txn: dict, baseline: BehavioralBaseline) -> dict:
        """Compute behavioral deviations from baseline."""
        deviations = {}

        # Amount deviation
        if baseline.std_amount > 0:
            amount_z = abs(txn.get("amount", 0) - baseline.avg_amount) / baseline.std_amount
            deviations["amount_zscore"] = float(amount_z)
        else:
            deviations["amount_zscore"] = 0.0

        # Hour deviation
        hour = txn.get("hour_of_day", 12)
        deviations["unusual_hour"] = hour not in baseline.typical_hours

        # Session duration deviation
        if baseline.std_session_duration > 0:
            session_z = abs(
                txn.get("session_duration", 0) - baseline.avg_session_duration
            ) / baseline.std_session_duration
            deviations["session_zscore"] = float(session_z)
        else:
            deviations["session_zscore"] = 0.0

        # Device deviation
        device = txn.get("device_id", "")
        deviations["new_device"] = device not in baseline.primary_devices

        # IP deviation
        ip = txn.get("ip_address", "")
        deviations["new_ip"] = ip not in baseline.primary_ips

        # Login attempt deviation
        login_attempts = txn.get("login_attempts", 1)
        deviations["excess_login_attempts"] = max(
            0, login_attempts - baseline.avg_login_attempts - 2
        )

        # Velocity deviation
        velocity_1h = txn.get("transaction_velocity_1h", 0)
        if baseline.avg_velocity_1h > 0:
            deviations["velocity_1h_ratio"] = velocity_1h / baseline.avg_velocity_1h
        else:
            deviations["velocity_1h_ratio"] = velocity_1h

        return deviations

    def _compute_anomaly_score(self, deviations: dict) -> float:
        """Convert deviations into a composite anomaly score (0-1)."""
        score = 0.0

        # Amount anomaly
        z = deviations.get("amount_zscore", 0)
        if z > self.deviation_threshold:
            score += min(0.25, (z - self.deviation_threshold) * 0.1)

        # Unusual hour
        if deviations.get("unusual_hour", False):
            score += 0.1

        # Session anomaly
        sz = deviations.get("session_zscore", 0)
        if sz > self.deviation_threshold:
            score += min(0.15, (sz - self.deviation_threshold) * 0.05)

        # New device (strong signal for ATO)
        if deviations.get("new_device", False):
            score += 0.2

        # New IP
        if deviations.get("new_ip", False):
            score += 0.1

        # Excess login attempts (strong ATO signal)
        excess = deviations.get("excess_login_attempts", 0)
        if excess > 0:
            score += min(0.3, excess * 0.1)

        # Velocity anomaly
        ratio = deviations.get("velocity_1h_ratio", 0)
        if ratio > 3:
            score += min(0.15, (ratio - 3) * 0.05)

        return min(1.0, score)

    def get_user_profile(self, user_id: str) -> Optional[dict]:
        """Get a user's behavioral profile summary."""
        baseline = self.baselines.get(user_id)
        if baseline is None:
            return None
        return {
            "user_id": baseline.user_id,
            "avg_amount": baseline.avg_amount,
            "typical_hours": list(baseline.typical_hours),
            "primary_devices": list(baseline.primary_devices),
            "transaction_count": baseline.transaction_count,
        }
