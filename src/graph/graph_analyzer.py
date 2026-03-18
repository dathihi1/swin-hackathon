"""
Graph-based entity relationship analysis for fraud ring detection.

Uses NetworkX as a local substitute for Amazon Neptune. Implements:
- Community detection (Louvain algorithm)
- Centrality analysis (betweenness, degree)
- Fraud ring identification via shared entities
- Entity relationship visualization data
"""

from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict

import networkx as nx
import numpy as np
import community as community_louvain

from src.utils.helpers import RiskScore, setup_logging, load_config

logger = setup_logging("graph_analyzer")


class GraphAnalyzer:
    """Graph-based fraud detection using entity relationships."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.config = config["graph"]
        self.graph = nx.Graph()
        self.communities: Dict[str, int] = {}
        self.centrality_scores: Dict[str, float] = {}
        self.fraud_rings: List[dict] = []

    def build_graph(self, edges: List[dict]):
        """Build the entity relationship graph from edge data."""
        self.graph = nx.Graph()

        for edge in edges:
            source = edge["source"]
            target = edge["target"]
            self.graph.add_node(source, node_type=edge["source_type"])
            self.graph.add_node(target, node_type=edge["target_type"])
            self.graph.add_edge(
                source,
                target,
                relationship=edge["relationship"],
                weight=edge.get("weight", 1.0),
            )

        logger.info(
            f"Graph built: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    def detect_communities(self) -> Dict[str, int]:
        """Run Louvain community detection on the graph."""
        if self.graph.number_of_nodes() == 0:
            return {}

        resolution = self.config["community_detection_resolution"]
        self.communities = community_louvain.best_partition(
            self.graph, resolution=resolution
        )

        num_communities = len(set(self.communities.values()))
        logger.info(f"Detected {num_communities} communities")
        return self.communities

    def compute_centrality(self) -> Dict[str, float]:
        """Compute betweenness centrality for all nodes."""
        if self.graph.number_of_nodes() == 0:
            return {}

        self.centrality_scores = nx.betweenness_centrality(self.graph)

        # Log high-centrality nodes
        threshold = self.config["centrality_threshold"]
        high_centrality = {
            k: v for k, v in self.centrality_scores.items()
            if v > threshold
        }
        if high_centrality:
            logger.info(f"Found {len(high_centrality)} high-centrality bridge nodes")

        return self.centrality_scores

    def detect_fraud_rings(self) -> List[dict]:
        """Identify potential fraud rings based on shared entities."""
        if not self.communities:
            self.detect_communities()

        min_ring_size = self.config["min_ring_size"]
        self.fraud_rings = []

        # Group users by community
        community_users: Dict[int, List[str]] = defaultdict(list)
        for node, comm_id in self.communities.items():
            node_type = self.graph.nodes[node].get("node_type", "")
            if node_type == "user":
                community_users[comm_id].append(node)

        for comm_id, users in community_users.items():
            if len(users) < min_ring_size:
                continue

            # Analyze shared entities within community
            shared_devices = self._find_shared_entities(users, "device")
            shared_ips = self._find_shared_entities(users, "ip")

            if not shared_devices and not shared_ips:
                continue

            # Compute ring risk score
            risk_score = self._compute_ring_risk(
                users, shared_devices, shared_ips
            )

            ring = {
                "ring_id": f"ring_{comm_id}",
                "community_id": comm_id,
                "users": users,
                "size": len(users),
                "shared_devices": shared_devices,
                "shared_ips": shared_ips,
                "risk_score": risk_score,
                "centrality_scores": {
                    u: self.centrality_scores.get(u, 0) for u in users
                },
            }
            self.fraud_rings.append(ring)

        self.fraud_rings.sort(key=lambda r: r["risk_score"], reverse=True)
        logger.info(f"Identified {len(self.fraud_rings)} potential fraud rings")
        return self.fraud_rings

    def investigate_entity(self, entity_id: str, max_depth: int = 2) -> RiskScore:
        """Investigate an entity by traversing its graph neighborhood."""
        if entity_id not in self.graph:
            return RiskScore(
                source="graph_analyzer",
                score=0.0,
                confidence=0.2,
                details={"reason": "entity_not_in_graph"},
            )

        # Get neighborhood
        neighbors = self._get_neighborhood(entity_id, max_depth)
        connected_users = [
            n for n in neighbors
            if self.graph.nodes[n].get("node_type") == "user"
        ]

        # Check community membership
        community = self.communities.get(entity_id, -1)
        same_community_users = [
            u for u in connected_users
            if self.communities.get(u, -2) == community
        ]

        # Check if entity is in a known fraud ring
        in_ring = None
        for ring in self.fraud_rings:
            if entity_id in ring["users"]:
                in_ring = ring
                break

        # Compute entity risk
        centrality = self.centrality_scores.get(entity_id, 0)
        shared_count = self._count_shared_entities(entity_id)

        risk = 0.0
        if in_ring:
            risk += 0.5
        if centrality > self.config["centrality_threshold"]:
            risk += 0.2
        if shared_count > 2:
            risk += min(0.3, shared_count * 0.05)
        if len(connected_users) > 10:
            risk += 0.1

        return RiskScore(
            source="graph_analyzer",
            score=min(1.0, risk),
            confidence=0.75,
            details={
                "entity_id": entity_id,
                "community_id": community,
                "centrality": centrality,
                "connected_users": len(connected_users),
                "same_community_users": len(same_community_users),
                "shared_entities": shared_count,
                "in_fraud_ring": in_ring["ring_id"] if in_ring else None,
                "ring_risk_score": in_ring["risk_score"] if in_ring else 0,
                "neighbors_at_depth_2": len(neighbors),
            },
        )

    def get_subgraph_data(self, entity_id: str, max_depth: int = 2) -> dict:
        """Get subgraph data for visualization."""
        if entity_id not in self.graph:
            return {"nodes": [], "edges": []}

        neighbors = self._get_neighborhood(entity_id, max_depth)
        neighbors.add(entity_id)

        subgraph = self.graph.subgraph(neighbors)

        nodes = [
            {
                "id": n,
                "type": self.graph.nodes[n].get("node_type", "unknown"),
                "centrality": self.centrality_scores.get(n, 0),
                "community": self.communities.get(n, -1),
            }
            for n in subgraph.nodes()
        ]

        edges = [
            {
                "source": u,
                "target": v,
                "relationship": d.get("relationship", ""),
                "weight": d.get("weight", 1.0),
            }
            for u, v, d in subgraph.edges(data=True)
        ]

        return {"nodes": nodes, "edges": edges}

    def _find_shared_entities(
        self, users: List[str], entity_type: str
    ) -> List[dict]:
        """Find entities shared between multiple users."""
        entity_users: Dict[str, Set[str]] = defaultdict(set)

        for user in users:
            for neighbor in self.graph.neighbors(user):
                if self.graph.nodes[neighbor].get("node_type") == entity_type:
                    entity_users[neighbor].add(user)

        shared = [
            {"entity": entity, "shared_by": list(user_set), "count": len(user_set)}
            for entity, user_set in entity_users.items()
            if len(user_set) > 1
        ]
        return sorted(shared, key=lambda x: x["count"], reverse=True)

    def _compute_ring_risk(
        self,
        users: List[str],
        shared_devices: List[dict],
        shared_ips: List[dict],
    ) -> float:
        """Compute risk score for a potential fraud ring."""
        score = 0.0

        # Size factor
        size = len(users)
        score += min(0.3, size * 0.03)

        # Shared device factor
        if shared_devices:
            max_sharing = max(d["count"] for d in shared_devices)
            score += min(0.3, max_sharing / size * 0.5)

        # Shared IP factor
        if shared_ips:
            max_sharing = max(ip["count"] for ip in shared_ips)
            score += min(0.2, max_sharing / size * 0.4)

        # Density factor
        subgraph = self.graph.subgraph(users)
        if size > 1:
            density = nx.density(subgraph)
            score += density * 0.2

        return min(1.0, score)

    def _get_neighborhood(self, node: str, max_depth: int) -> Set[str]:
        """Get all nodes within max_depth hops."""
        visited = set()
        current_level = {node}

        for _ in range(max_depth):
            next_level = set()
            for n in current_level:
                for neighbor in self.graph.neighbors(n):
                    if neighbor not in visited and neighbor != node:
                        next_level.add(neighbor)
            visited.update(current_level)
            current_level = next_level

        visited.update(current_level)
        visited.discard(node)
        return visited

    def _count_shared_entities(self, entity_id: str) -> int:
        """Count how many other users share entities with this user."""
        if self.graph.nodes[entity_id].get("node_type") != "user":
            return 0

        shared_users = set()
        for neighbor in self.graph.neighbors(entity_id):
            ntype = self.graph.nodes[neighbor].get("node_type", "")
            if ntype in ("device", "ip"):
                for nn in self.graph.neighbors(neighbor):
                    if nn != entity_id and self.graph.nodes[nn].get("node_type") == "user":
                        shared_users.add(nn)
        return len(shared_users)

    def get_graph_stats(self) -> dict:
        """Return summary statistics of the graph."""
        node_types = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            node_types[data.get("node_type", "unknown")] += 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_types": dict(node_types),
            "num_communities": len(set(self.communities.values())) if self.communities else 0,
            "num_fraud_rings": len(self.fraud_rings),
            "graph_density": nx.density(self.graph) if self.graph.number_of_nodes() > 0 else 0,
        }
