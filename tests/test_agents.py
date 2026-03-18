"""Tests for the AI fraud detection agents."""

import pytest
from src.detection.rule_engine import RuleEngine
from src.detection.ml_detector import MLDetector
from src.detection.autoencoder import AutoencoderDetector
from src.detection.lstm_model import LSTMDetector
from src.detection.behavioral_profiler import BehavioralProfiler
from src.graph.graph_analyzer import GraphAnalyzer
from src.agents.transaction_sentinel import TransactionSentinelAgent
from src.agents.behavioral_agent import BehavioralProfilerAgent
from src.agents.graph_investigator import GraphInvestigatorAgent
from src.agents.coordinator import CoordinatorAgent


class TestTransactionSentinel:
    def test_analyze_produces_risk_score(self, config, sample_transactions, normal_transaction):
        rule_engine = RuleEngine(config)
        ml_detector = MLDetector(config)
        ml_detector.train(sample_transactions)

        agent = TransactionSentinelAgent(rule_engine, ml_detector)
        result = agent.analyze({"transaction": normal_transaction})

        assert result.source == "transaction_sentinel"
        assert 0.0 <= result.score <= 1.0

    def test_traces_recorded(self, config, sample_transactions, normal_transaction):
        rule_engine = RuleEngine(config)
        ml_detector = MLDetector(config)
        ml_detector.train(sample_transactions)

        agent = TransactionSentinelAgent(rule_engine, ml_detector)
        agent.analyze({"transaction": normal_transaction})

        traces = agent.get_traces()
        assert len(traces) > 0
        actions = [t["action"] for t in traces]
        assert "think" in actions
        assert "apply_rules" in actions
        assert "apply_ml_model" in actions

    def test_with_autoencoder(self, config, sample_transactions, normal_transaction):
        rule_engine = RuleEngine(config)
        ml_detector = MLDetector(config)
        ml_detector.train(sample_transactions)
        autoencoder = AutoencoderDetector(config)
        autoencoder.train(sample_transactions)

        agent = TransactionSentinelAgent(rule_engine, ml_detector, autoencoder)
        result = agent.analyze({"transaction": normal_transaction})

        assert result.details.get("ae_score") is not None
        actions = [t["action"] for t in agent.get_traces()]
        assert "apply_autoencoder" in actions

    def test_investigate(self, config, sample_transactions, suspicious_transaction):
        rule_engine = RuleEngine(config)
        ml_detector = MLDetector(config)
        ml_detector.train(sample_transactions)

        agent = TransactionSentinelAgent(rule_engine, ml_detector)
        result = agent.investigate("txn_001", {"transaction": suspicious_transaction})

        assert "recommendation" in result
        assert result["recommendation"] in ("escalate", "monitor")
        assert "traces" in result


class TestBehavioralAgent:
    def test_analyze_produces_risk_score(self, config, sample_transactions, normal_transaction):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        agent = BehavioralProfilerAgent(profiler)
        result = agent.analyze({"transaction": normal_transaction})

        assert result.source == "behavioral_profiler"
        assert 0.0 <= result.score <= 1.0

    def test_with_lstm(self, config, sample_transactions, normal_transaction):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)
        lstm = LSTMDetector(config)
        lstm.train(sample_transactions)

        agent = BehavioralProfilerAgent(profiler, lstm)
        result = agent.analyze({"transaction": normal_transaction})

        assert result.source == "behavioral_profiler"
        if lstm.is_trained:
            actions = [t["action"] for t in agent.get_traces()]
            assert "lstm_sequence_analysis" in actions

    def test_investigate_with_profile(self, config, sample_transactions, suspicious_transaction):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        agent = BehavioralProfilerAgent(profiler)
        result = agent.investigate("user_0001", {"transaction": suspicious_transaction})

        assert "agent" in result
        assert "severity" in result or "finding" in result

    def test_investigate_without_profile(self, config):
        profiler = BehavioralProfiler(config)

        agent = BehavioralProfilerAgent(profiler)
        result = agent.investigate("unknown_user", {"transaction": {}})

        assert result["finding"] == "no_profile"


class TestGraphInvestigator:
    def _build_analyzer(self, config, sample_edges):
        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        analyzer.detect_communities()
        analyzer.compute_centrality()
        analyzer.detect_fraud_rings()
        return analyzer

    def test_analyze(self, config, sample_edges, normal_transaction):
        analyzer = self._build_analyzer(config, sample_edges)
        agent = GraphInvestigatorAgent(analyzer)
        result = agent.analyze({"transaction": normal_transaction})

        assert result.source == "graph_analyzer"
        assert 0.0 <= result.score <= 1.0

    def test_traces_include_graph_traversal(self, config, sample_edges, normal_transaction):
        analyzer = self._build_analyzer(config, sample_edges)
        agent = GraphInvestigatorAgent(analyzer)
        agent.analyze({"transaction": normal_transaction})

        actions = [t["action"] for t in agent.get_traces()]
        assert "graph_traversal" in actions
        assert "fraud_ring_check" in actions

    def test_investigate(self, config, sample_edges):
        analyzer = self._build_analyzer(config, sample_edges)
        agent = GraphInvestigatorAgent(analyzer)
        result = agent.investigate("user_0015", {})

        assert "severity" in result
        assert "subgraph" in result
        assert "traces" in result


class TestCoordinator:
    def _build_coordinator(self, config, sample_transactions, sample_edges):
        rule_engine = RuleEngine(config)
        ml_detector = MLDetector(config)
        ml_detector.train(sample_transactions)

        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        analyzer = GraphAnalyzer(config)
        analyzer.build_graph(sample_edges)
        analyzer.detect_communities()
        analyzer.compute_centrality()
        analyzer.detect_fraud_rings()

        sentinel = TransactionSentinelAgent(rule_engine, ml_detector)
        behavioral = BehavioralProfilerAgent(profiler)
        graph_inv = GraphInvestigatorAgent(analyzer)

        return CoordinatorAgent(sentinel, behavioral, graph_inv, config)

    def test_analyze_makes_decision(self, config, sample_transactions, sample_edges, normal_transaction):
        coordinator = self._build_coordinator(config, sample_transactions, sample_edges)
        result = coordinator.analyze({"transaction": normal_transaction})

        assert result.details["decision"] in ("approve", "investigate", "decline")
        assert 0.0 <= result.score <= 1.0

    def test_case_recorded(self, config, sample_transactions, sample_edges, normal_transaction):
        coordinator = self._build_coordinator(config, sample_transactions, sample_edges)
        coordinator.analyze({"transaction": normal_transaction})

        assert len(coordinator.cases) == 1
        case = coordinator.cases[0]
        assert case.decision in ("approve", "investigate", "decline")
        assert case.case_report != ""

    def test_stats_updated(self, config, sample_transactions, sample_edges, normal_transaction):
        coordinator = self._build_coordinator(config, sample_transactions, sample_edges)
        coordinator.analyze({"transaction": normal_transaction})

        stats = coordinator.get_stats()
        assert stats["total_processed"] == 1

    def test_recent_cases(self, config, sample_transactions, sample_edges, normal_transaction):
        coordinator = self._build_coordinator(config, sample_transactions, sample_edges)
        coordinator.analyze({"transaction": normal_transaction})

        cases = coordinator.get_recent_cases(limit=10)
        assert len(cases) == 1
        assert "transaction_id" in cases[0]
        assert "decision" in cases[0]

    def test_suspicious_triggers_investigation(self, config, sample_transactions, sample_edges, suspicious_transaction):
        coordinator = self._build_coordinator(config, sample_transactions, sample_edges)
        result = coordinator.analyze({"transaction": suspicious_transaction})

        # Suspicious transaction should not be approved
        assert result.details["decision"] in ("investigate", "decline")
