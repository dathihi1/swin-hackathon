"""
Transaction Sentinel Agent.

Monitors the real-time event stream, applies rule-based and ML-based scoring,
and raises alerts when composite risk scores exceed dynamic thresholds.
Contextualizes anomalies against recent fraud intelligence.
"""

from typing import Dict, List

from src.agents.base_agent import BaseAgent
from src.detection.rule_engine import RuleEngine
from src.detection.ml_detector import MLDetector
from src.utils.helpers import RiskScore


class TransactionSentinelAgent(BaseAgent):
    """Real-time transaction monitoring and scoring agent."""

    def __init__(self, rule_engine: RuleEngine, ml_detector: MLDetector, autoencoder=None):
        super().__init__(
            name="transaction_sentinel",
            description="Monitors transactions and applies rule + ML + autoencoder scoring",
        )
        self.rule_engine = rule_engine
        self.ml_detector = ml_detector
        self.autoencoder = autoencoder
        self.alert_threshold = 0.5
        self.recent_alerts: List[dict] = []

    def analyze(self, context: dict) -> RiskScore:
        """
        Analyze a transaction using rule engine and ML model.

        ReAct loop:
        1. THINK: Evaluate transaction metadata
        2. ACT: Apply rule engine
        3. ACT: Apply ML model
        4. OBSERVE: Synthesize scores
        """
        self.reset_traces()
        transaction = context.get("transaction", {})

        # THINK
        self.think(
            f"Analyzing transaction {transaction.get('transaction_id', 'unknown')} "
            f"for user {transaction.get('user_id', 'unknown')}, "
            f"amount: ${transaction.get('amount', 0):.2f}"
        )

        # ACT: Rule engine
        rule_score = self.rule_engine.evaluate(transaction)
        self.act(
            action="apply_rules",
            result=f"Rule score: {rule_score.score:.3f}, "
            f"triggered: {rule_score.details.get('num_triggered', 0)} rules",
        )

        # ACT: ML model
        ml_score = self.ml_detector.predict(transaction)
        self.act(
            action="apply_ml_model",
            result=f"ML fraud probability: {ml_score.score:.3f}",
        )

        # ACT: Autoencoder anomaly detection
        ae_score = None
        if self.autoencoder is not None:
            ae_score = self.autoencoder.predict(transaction)
            self.act(
                action="apply_autoencoder",
                result=f"Autoencoder anomaly: {ae_score.score:.3f} "
                f"(error: {ae_score.details.get('reconstruction_error', 0):.4f})",
            )

        # OBSERVE: Compute composite score
        composite = self._compute_composite_score(rule_score, ml_score, ae_score)
        self.observe(
            f"Composite risk score: {composite:.3f}. "
            f"{'ALERT RAISED' if composite > self.alert_threshold else 'Normal'}"
        )

        if composite > self.alert_threshold:
            self.recent_alerts.append({
                "transaction_id": transaction.get("transaction_id"),
                "user_id": transaction.get("user_id"),
                "score": composite,
            })

        all_scores = [rule_score, ml_score]
        if ae_score:
            all_scores.append(ae_score)

        return RiskScore(
            source=self.name,
            score=composite,
            confidence=sum(s.confidence for s in all_scores) / len(all_scores),
            details={
                "rule_score": rule_score.to_dict(),
                "ml_score": ml_score.to_dict(),
                "ae_score": ae_score.to_dict() if ae_score else None,
                "composite_method": "weighted_average",
                "alert_raised": composite > self.alert_threshold,
            },
        )

    def investigate(self, entity_id: str, context: dict) -> dict:
        """Investigate a flagged transaction with deeper analysis."""
        self.reset_traces()

        self.think(f"Investigating flagged entity: {entity_id}")

        transaction = context.get("transaction", {})
        rule_score = self.rule_engine.evaluate(transaction)
        ml_score = self.ml_detector.predict(transaction)

        self.act(
            "deep_rule_analysis",
            f"Triggered rules: {[r['rule'] for r in rule_score.details.get('triggered_rules', [])]}",
        )

        # Check recent alert pattern
        user_id = transaction.get("user_id", "")
        recent_user_alerts = [
            a for a in self.recent_alerts if a.get("user_id") == user_id
        ]

        self.act(
            "check_alert_history",
            f"User has {len(recent_user_alerts)} recent alerts",
        )

        escalate = len(recent_user_alerts) > 2 or ml_score.score > 0.8

        self.observe(
            f"Investigation complete. Escalation: {escalate}. "
            f"ML score: {ml_score.score:.3f}, Recent alerts: {len(recent_user_alerts)}"
        )

        return {
            "agent": self.name,
            "entity_id": entity_id,
            "rule_details": rule_score.to_dict(),
            "ml_details": ml_score.to_dict(),
            "recent_alert_count": len(recent_user_alerts),
            "recommendation": "escalate" if escalate else "monitor",
            "traces": self.get_traces(),
        }

    def _compute_composite_score(
        self, rule_score: RiskScore, ml_score: RiskScore,
        ae_score: RiskScore = None,
    ) -> float:
        """Weighted combination of rule, ML, and autoencoder scores."""
        ml_weight = 0.5 if ml_score.confidence > 0.5 else 0.25
        ae_weight = 0.15 if ae_score and ae_score.confidence > 0.3 else 0.0
        rule_weight = 1.0 - ml_weight - ae_weight

        composite = rule_score.score * rule_weight + ml_score.score * ml_weight
        if ae_score and ae_weight > 0:
            composite += ae_score.score * ae_weight

        return min(1.0, composite)
