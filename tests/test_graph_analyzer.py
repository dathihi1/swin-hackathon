"""Tests for the graph-based fraud analyzer."""

import pytest
from src.graph.graph_analyzer import GraphAnalyzer


class TestGraphAnalyzer:
    def test_build_graph(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        assert analyzer.graph.number_of_nodes() > 0
        assert analyzer.graph.number_of_edges() > 0

    def test_detect_communities(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        communities = analyzer.detect_communities()
        assert len(communities) > 0

    def test_compute_centrality(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        centrality = analyzer.compute_centrality()
        assert len(centrality) > 0
        assert all(0 <= v <= 1 for v in centrality.values())

    def test_detect_fraud_rings(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        analyzer.detect_communities()
        analyzer.compute_centrality()
        rings = analyzer.detect_fraud_rings()
        assert isinstance(rings, list)

    def test_fraud_ring_has_shared_entities(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        analyzer.detect_communities()
        analyzer.compute_centrality()
        rings = analyzer.detect_fraud_rings()
        if rings:
            ring = rings[0]
            assert "users" in ring
            assert "shared_devices" in ring or "shared_ips" in ring
            assert ring["size"] >= config["graph"]["min_ring_size"]

    def test_investigate_known_entity(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        analyzer.detect_communities()
        analyzer.compute_centrality()
        analyzer.detect_fraud_rings()

        result = analyzer.investigate_entity("user_0015")
        assert result.source == "graph_analyzer"
        assert 0.0 <= result.score <= 1.0
        assert "community_id" in result.details

    def test_investigate_unknown_entity(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        result = analyzer.investigate_entity("nonexistent_entity")
        assert result.score == 0.0
        assert result.confidence == 0.2

    def test_get_subgraph_data(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        data = analyzer.get_subgraph_data("user_0015")
        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) > 0

    def test_get_subgraph_unknown_entity(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        data = analyzer.get_subgraph_data("nonexistent")
        assert data == {"nodes": [], "edges": []}

    def test_graph_stats(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        stats = analyzer.get_graph_stats()
        assert stats["total_nodes"] > 0
        assert stats["total_edges"] > 0
        assert "node_types" in stats

    def test_empty_graph(self, config):
        analyzer = GraphAnalyzer(config)
        assert analyzer.detect_communities() == {}
        assert analyzer.compute_centrality() == {}
