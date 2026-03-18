"""
Graph Investigator Agent.

Operates on the entity relationship graph. Upon receiving a flagged entity,
autonomously traverses the graph to identify connected suspicious entities,
runs community detection, and assesses fraud ring probability.
"""

from typing import Dict, List

from src.agents.base_agent import BaseAgent
from src.graph.graph_analyzer import GraphAnalyzer
from src.utils.helpers import RiskScore


class GraphInvestigatorAgent(BaseAgent):
    """Agent for graph-based fraud ring detection and investigation."""

    def __init__(self, graph_analyzer: GraphAnalyzer):
        super().__init__(
            name="graph_investigator",
            description="Detects fraud rings via graph relationship analysis",
        )
        self.graph_analyzer = graph_analyzer

    def analyze(self, context: dict) -> RiskScore:
        """
        Analyze an entity's graph neighborhood for fraud signals.

        ReAct loop:
        1. THINK: Identify the entity and its known connections
        2. ACT: Traverse graph and check community membership
        3. ACT: Check for fraud ring indicators
        4. OBSERVE: Assess coordinated fraud probability
        """
        self.reset_traces()
        transaction = context.get("transaction", {})
        user_id = transaction.get("user_id", "unknown")

        # THINK
        self.think(
            f"Analyzing graph neighborhood for user {user_id}. "
            f"Checking for shared entities and fraud ring membership."
        )

        # ACT: Graph investigation
        risk_score = self.graph_analyzer.investigate_entity(user_id)
        self.act(
            action="graph_traversal",
            result=(
                f"Connected users: {risk_score.details.get('connected_users', 0)}, "
                f"community: {risk_score.details.get('community_id', -1)}, "
                f"centrality: {risk_score.details.get('centrality', 0):.4f}"
            ),
        )

        # ACT: Check fraud ring membership
        in_ring = risk_score.details.get("in_fraud_ring")
        if in_ring:
            self.act(
                action="fraud_ring_check",
                result=f"FOUND in fraud ring {in_ring} with risk {risk_score.details.get('ring_risk_score', 0):.3f}",
            )
        else:
            self.act(
                action="fraud_ring_check",
                result="Not found in any known fraud ring",
            )

        # OBSERVE
        self.observe(
            f"Graph analysis complete. Risk: {risk_score.score:.3f}. "
            f"In ring: {in_ring is not None}. "
            f"Shared entities: {risk_score.details.get('shared_entities', 0)}"
        )

        return risk_score

    def investigate(self, entity_id: str, context: dict) -> dict:
        """Deep graph investigation for a flagged entity."""
        self.reset_traces()

        self.think(f"Deep graph investigation for entity: {entity_id}")

        # Step 1: Get entity's risk score
        entity_risk = self.graph_analyzer.investigate_entity(entity_id, max_depth=3)
        self.act(
            "entity_risk_assessment",
            f"Entity risk: {entity_risk.score:.3f}",
        )

        # Step 2: Get subgraph for visualization
        subgraph = self.graph_analyzer.get_subgraph_data(entity_id, max_depth=2)
        self.act(
            "subgraph_extraction",
            f"Subgraph: {len(subgraph['nodes'])} nodes, {len(subgraph['edges'])} edges",
        )

        # Step 3: Identify connected fraud rings
        connected_rings = []
        for ring in self.graph_analyzer.fraud_rings:
            if entity_id in ring["users"]:
                connected_rings.append({
                    "ring_id": ring["ring_id"],
                    "size": ring["size"],
                    "risk_score": ring["risk_score"],
                    "shared_devices": len(ring["shared_devices"]),
                    "shared_ips": len(ring["shared_ips"]),
                })
                self.act(
                    "ring_analysis",
                    f"Connected to ring {ring['ring_id']}: {ring['size']} members, "
                    f"risk {ring['risk_score']:.3f}",
                )

        # Step 4: Identify high-centrality bridge nodes
        bridge_nodes = []
        for node_data in subgraph["nodes"]:
            if node_data["centrality"] > 0.1 and node_data["type"] == "user":
                bridge_nodes.append(node_data)

        if bridge_nodes:
            self.act(
                "bridge_node_detection",
                f"Found {len(bridge_nodes)} high-centrality bridge nodes",
            )

        severity = "critical" if connected_rings else "medium" if entity_risk.score > 0.3 else "low"

        self.observe(
            f"Investigation complete. Severity: {severity}. "
            f"Connected rings: {len(connected_rings)}, Bridge nodes: {len(bridge_nodes)}"
        )

        return {
            "agent": self.name,
            "entity_id": entity_id,
            "risk_score": entity_risk.score,
            "entity_details": entity_risk.details,
            "connected_rings": connected_rings,
            "bridge_nodes": bridge_nodes,
            "subgraph": subgraph,
            "severity": severity,
            "recommendation": "block_ring" if severity == "critical" else "monitor",
            "traces": self.get_traces(),
        }
