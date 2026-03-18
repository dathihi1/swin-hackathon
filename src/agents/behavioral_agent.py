"""
Behavioral Profiler Agent.

Maintains per-user behavioral baselines and detects account takeover
by identifying deviations from established behavioral fingerprints.
Uses the BehavioralProfiler for statistical deviation analysis.
"""

from typing import Dict, List

from src.agents.base_agent import BaseAgent
from src.detection.behavioral_profiler import BehavioralProfiler
from src.utils.helpers import RiskScore


class BehavioralProfilerAgent(BaseAgent):
    """Agent for behavioral anomaly and account takeover detection."""

    def __init__(self, profiler: BehavioralProfiler, lstm_detector=None):
        super().__init__(
            name="behavioral_profiler",
            description="Detects account takeover via behavioral deviation and LSTM sequence analysis",
        )
        self.profiler = profiler
        self.lstm_detector = lstm_detector

    def analyze(self, context: dict) -> RiskScore:
        """
        Analyze transaction against user's behavioral baseline.

        ReAct loop:
        1. THINK: Review user's behavioral history
        2. ACT: Compute deviations from baseline
        3. OBSERVE: Determine if account takeover is likely
        """
        self.reset_traces()
        transaction = context.get("transaction", {})
        user_id = transaction.get("user_id", "unknown")

        # THINK
        profile = self.profiler.get_user_profile(user_id)
        if profile:
            self.think(
                f"Checking user {user_id} with {profile['transaction_count']} "
                f"historical transactions, avg amount ${profile['avg_amount']:.2f}"
            )
        else:
            self.think(f"User {user_id} has no behavioral baseline - flagging as unknown")

        # ACT: Behavioral analysis
        risk_score = self.profiler.analyze(transaction)
        self.act(
            action="behavioral_analysis",
            result=f"Anomaly score: {risk_score.score:.3f}, "
            f"new_device: {risk_score.details.get('is_new_device', False)}, "
            f"new_ip: {risk_score.details.get('is_new_ip', False)}",
        )

        # ACT: LSTM sequence analysis
        lstm_score = None
        if self.lstm_detector is not None:
            lstm_score = self.lstm_detector.predict(transaction)
            self.act(
                action="lstm_sequence_analysis",
                result=f"LSTM anomaly score: {lstm_score.score:.3f}, "
                f"sequence anomalous: {lstm_score.details.get('anomalous', False)}",
            )

        # Combine statistical and LSTM scores
        if lstm_score and lstm_score.confidence > 0.1:
            combined_score = risk_score.score * 0.5 + lstm_score.score * 0.5
            combined_confidence = (risk_score.confidence + lstm_score.confidence) / 2
        else:
            combined_score = risk_score.score
            combined_confidence = risk_score.confidence

        # OBSERVE
        is_ato = self._assess_account_takeover(risk_score, transaction)
        self.observe(
            f"Account takeover assessment: {'LIKELY' if is_ato else 'unlikely'}. "
            f"Behavioral risk: {combined_score:.3f}"
        )

        return RiskScore(
            source=self.name,
            score=combined_score,
            confidence=combined_confidence,
            details={
                **risk_score.details,
                "lstm_score": lstm_score.to_dict() if lstm_score else None,
                "account_takeover_likely": is_ato,
                "user_profile_exists": profile is not None,
            },
        )

    def investigate(self, entity_id: str, context: dict) -> dict:
        """Deep investigation of potential account takeover."""
        self.reset_traces()

        self.think(f"Investigating potential ATO for user: {entity_id}")

        profile = self.profiler.get_user_profile(entity_id)
        transaction = context.get("transaction", {})

        if profile is None:
            self.act("profile_lookup", "No profile found - possible synthetic identity")
            return {
                "agent": self.name,
                "entity_id": entity_id,
                "finding": "no_profile",
                "recommendation": "investigate_synthetic_identity",
                "traces": self.get_traces(),
            }

        # Analyze the specific transaction
        risk_score = self.profiler.analyze(transaction)

        # Check specific ATO indicators
        ato_indicators = []

        deviations = risk_score.details.get("deviations", {})
        if risk_score.details.get("is_new_device"):
            ato_indicators.append("new_device")
            self.act("device_check", f"NEW device detected: {transaction.get('device_id')}")

        if risk_score.details.get("is_new_ip"):
            ato_indicators.append("new_ip")
            self.act("ip_check", f"NEW IP detected: {transaction.get('ip_address')}")

        if deviations.get("amount_zscore", 0) > 3:
            ato_indicators.append("extreme_amount")
            self.act("amount_check", f"Amount is {deviations['amount_zscore']:.1f} std devs from norm")

        if deviations.get("excess_login_attempts", 0) > 0:
            ato_indicators.append("brute_force_attempt")
            self.act("login_check", f"Excess login attempts: {transaction.get('login_attempts')}")

        if deviations.get("unusual_hour"):
            ato_indicators.append("unusual_hour")

        severity = "high" if len(ato_indicators) >= 3 else "medium" if len(ato_indicators) >= 2 else "low"

        self.observe(
            f"ATO investigation complete. Indicators: {ato_indicators}. "
            f"Severity: {severity}"
        )

        return {
            "agent": self.name,
            "entity_id": entity_id,
            "ato_indicators": ato_indicators,
            "severity": severity,
            "risk_score": risk_score.score,
            "user_profile": profile,
            "recommendation": "block" if severity == "high" else "investigate",
            "traces": self.get_traces(),
        }

    def _assess_account_takeover(self, risk_score: RiskScore, transaction: dict) -> bool:
        """Assess whether an account takeover is likely."""
        is_new_device = risk_score.details.get("is_new_device", False)
        is_new_ip = risk_score.details.get("is_new_ip", False)
        login_attempts = transaction.get("login_attempts", 1)

        # ATO is likely if: new device + new IP + multiple login attempts
        indicators = sum([
            is_new_device,
            is_new_ip,
            login_attempts > 3,
            risk_score.score > 0.6,
        ])
        return indicators >= 3
