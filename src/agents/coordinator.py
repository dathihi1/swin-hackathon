"""
Coordinator Agent.

Orchestration hub that receives signals from all specialized agents,
synthesizes multi-dimensional evidence, makes autonomous decisions
(approve/investigate/decline), and generates comprehensive case reports.
Uses a ReAct prompting pattern to plan investigation steps iteratively.
"""

import uuid
from datetime import datetime
from typing import Dict, List, Optional

from src.agents.base_agent import BaseAgent
from src.agents.transaction_sentinel import TransactionSentinelAgent
from src.agents.behavioral_agent import BehavioralProfilerAgent
from src.agents.graph_investigator import GraphInvestigatorAgent
from src.utils.helpers import Alert, RiskScore, setup_logging

logger = setup_logging("coordinator")


class CoordinatorAgent(BaseAgent):
    """Central orchestration agent that synthesizes all agent signals."""

    def __init__(
        self,
        sentinel: TransactionSentinelAgent,
        behavioral: BehavioralProfilerAgent,
        graph_investigator: GraphInvestigatorAgent,
        config: dict = None,
    ):
        super().__init__(
            name="coordinator",
            description="Orchestrates all agents and makes final fraud decisions",
        )
        self.sentinel = sentinel
        self.behavioral = behavioral
        self.graph_investigator = graph_investigator

        if config is None:
            from src.utils.helpers import load_config
            config = load_config()

        thresholds = config["agents"]["coordinator"]["decision_thresholds"]
        self.approve_threshold = thresholds["approve"]
        self.investigate_threshold = thresholds["investigate"]
        self.decline_threshold = thresholds["decline"]
        self.max_depth = config["agents"]["max_investigation_depth"]

        self.cases: List[Alert] = []
        self.stats = {
            "total_processed": 0,
            "approved": 0,
            "investigated": 0,
            "declined": 0,
        }

    def analyze(self, context: dict) -> RiskScore:
        """
        Orchestrate all agents to analyze a transaction.

        ReAct loop:
        1. THINK: Review transaction context
        2. ACT: Dispatch to Transaction Sentinel
        3. ACT: Dispatch to Behavioral Profiler
        4. ACT: Dispatch to Graph Investigator
        5. OBSERVE: Synthesize all signals
        6. ACT: Make decision (approve/investigate/decline)
        """
        self.reset_traces()
        transaction = context.get("transaction", {})
        txn_id = transaction.get("transaction_id", "unknown")
        user_id = transaction.get("user_id", "unknown")

        # THINK
        self.think(
            f"Coordinating analysis for txn {txn_id}, "
            f"user {user_id}, amount ${transaction.get('amount', 0):.2f}"
        )

        # ACT: Transaction Sentinel
        sentinel_score = self.sentinel.analyze(context)
        self.act(
            "dispatch_sentinel",
            f"Sentinel score: {sentinel_score.score:.3f} "
            f"(alert: {sentinel_score.details.get('alert_raised', False)})",
        )

        # ACT: Behavioral Profiler
        behavioral_score = self.behavioral.analyze(context)
        self.act(
            "dispatch_behavioral",
            f"Behavioral score: {behavioral_score.score:.3f} "
            f"(ATO: {behavioral_score.details.get('account_takeover_likely', False)})",
        )

        # ACT: Graph Investigator
        graph_score = self.graph_investigator.analyze(context)
        self.act(
            "dispatch_graph",
            f"Graph score: {graph_score.score:.3f} "
            f"(ring: {graph_score.details.get('in_fraud_ring') is not None})",
        )

        # OBSERVE: Synthesize
        scores = [sentinel_score, behavioral_score, graph_score]
        composite = self._synthesize_scores(scores)
        decision = self._make_decision(composite, scores)

        self.observe(
            f"Composite score: {composite:.3f}. Decision: {decision}. "
            f"Sentinel={sentinel_score.score:.3f}, "
            f"Behavioral={behavioral_score.score:.3f}, "
            f"Graph={graph_score.score:.3f}"
        )

        # Deep investigation if warranted
        investigation_report = None
        if decision == "investigate":
            investigation_report = self._conduct_investigation(user_id, context, scores)

        # Build alert
        alert = Alert(
            alert_id=str(uuid.uuid4())[:12],
            transaction_id=txn_id,
            user_id=user_id,
            timestamp=datetime.now().isoformat(),
            risk_scores=tuple(s.to_dict() for s in scores),
            composite_score=composite,
            decision=decision,
            agent_traces=tuple(self.get_traces()),
            case_report=self._generate_case_report(
                transaction, scores, decision, investigation_report
            ),
        )

        self.cases.append(alert)
        self.stats["total_processed"] += 1
        self.stats[f"{decision}d" if decision != "investigate" else "investigated"] += 1

        return RiskScore(
            source=self.name,
            score=composite,
            confidence=sum(s.confidence for s in scores) / len(scores),
            details={
                "decision": decision,
                "alert_id": alert.alert_id,
                "agent_scores": {s.source: s.score for s in scores},
                "investigation": investigation_report,
            },
        )

    def investigate(self, entity_id: str, context: dict) -> dict:
        """Coordinator-level investigation dispatching to all sub-agents."""
        self.reset_traces()

        self.think(f"Initiating full investigation for entity: {entity_id}")

        sentinel_report = self.sentinel.investigate(entity_id, context)
        self.act("sentinel_investigation", f"Result: {sentinel_report.get('recommendation')}")

        behavioral_report = self.behavioral.investigate(entity_id, context)
        self.act("behavioral_investigation", f"Result: {behavioral_report.get('recommendation')}")

        graph_report = self.graph_investigator.investigate(entity_id, context)
        self.act("graph_investigation", f"Result: {graph_report.get('recommendation')}")

        self.observe(
            f"Full investigation complete for {entity_id}. "
            f"Sentinel: {sentinel_report.get('recommendation')}, "
            f"Behavioral: {behavioral_report.get('recommendation')}, "
            f"Graph: {graph_report.get('recommendation')}"
        )

        return {
            "agent": self.name,
            "entity_id": entity_id,
            "sentinel_report": sentinel_report,
            "behavioral_report": behavioral_report,
            "graph_report": graph_report,
            "traces": self.get_traces(),
        }

    def _synthesize_scores(self, scores: List[RiskScore]) -> float:
        """Synthesize multiple risk scores into a composite score."""
        if not scores:
            return 0.0

        # Weighted by confidence
        total_weight = sum(s.confidence for s in scores)
        if total_weight == 0:
            return sum(s.score for s in scores) / len(scores)

        weighted_sum = sum(s.score * s.confidence for s in scores)
        base_score = weighted_sum / total_weight

        # Boost if multiple agents flag the same entity
        high_risk_count = sum(1 for s in scores if s.score > 0.5)
        if high_risk_count >= 2:
            base_score = min(1.0, base_score * 1.2)

        return min(1.0, base_score)

    def _make_decision(self, composite: float, scores: List[RiskScore]) -> str:
        """Make autonomous decision based on composite score."""
        if composite >= self.decline_threshold:
            return "decline"
        if composite >= self.investigate_threshold:
            return "investigate"
        return "approve"

    def _conduct_investigation(
        self, user_id: str, context: dict, scores: List[RiskScore]
    ) -> Optional[dict]:
        """Conduct a deeper investigation when score is in investigate range."""
        self.act("initiate_investigation", f"Starting investigation for user {user_id}")

        findings = []

        # Check behavioral ATO indicators
        for score in scores:
            if score.source == "behavioral_profiler":
                if score.details.get("account_takeover_likely"):
                    findings.append({
                        "type": "account_takeover",
                        "confidence": score.score,
                        "details": "Behavioral deviation suggests ATO",
                    })

            if score.source == "graph_analyzer":
                ring = score.details.get("in_fraud_ring")
                if ring:
                    findings.append({
                        "type": "fraud_ring",
                        "confidence": score.score,
                        "details": f"Member of fraud ring {ring}",
                    })

        self.act(
            "investigation_findings",
            f"Found {len(findings)} significant findings",
        )

        return {
            "user_id": user_id,
            "findings": findings,
            "finding_count": len(findings),
        }

    def _generate_case_report(
        self,
        transaction: dict,
        scores: List[RiskScore],
        decision: str,
        investigation: Optional[dict],
    ) -> str:
        """Generate a human-readable case report."""
        report_lines = [
            f"FRAUD DETECTION CASE REPORT",
            f"{'=' * 40}",
            f"Transaction: {transaction.get('transaction_id', 'N/A')}",
            f"User: {transaction.get('user_id', 'N/A')}",
            f"Amount: ${transaction.get('amount', 0):.2f}",
            f"Time: {transaction.get('timestamp', 'N/A')}",
            f"",
            f"DECISION: {decision.upper()}",
            f"",
            f"RISK SCORES:",
        ]

        for score in scores:
            report_lines.append(
                f"  - {score.source}: {score.score:.3f} (confidence: {score.confidence:.2f})"
            )

        if investigation and investigation.get("findings"):
            report_lines.append("")
            report_lines.append("INVESTIGATION FINDINGS:")
            for finding in investigation["findings"]:
                report_lines.append(
                    f"  - [{finding['type']}] {finding['details']} "
                    f"(confidence: {finding['confidence']:.2f})"
                )

        return "\n".join(report_lines)

    def get_stats(self) -> dict:
        """Return processing statistics."""
        return {
            **self.stats,
            "decline_rate": (
                self.stats["declined"] / max(1, self.stats["total_processed"])
            ),
            "investigation_rate": (
                self.stats["investigated"] / max(1, self.stats["total_processed"])
            ),
        }

    def get_recent_cases(self, limit: int = 50) -> List[dict]:
        """Return recent cases for the dashboard."""
        return [c.to_dict() for c in self.cases[-limit:]]
