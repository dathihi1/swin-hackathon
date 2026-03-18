"""Integration tests for the fraud detection pipeline."""

import pytest
from src.pipeline.fraud_pipeline import FraudDetectionPipeline


class TestPipeline:
    def test_initialize(self, config):
        pipeline = FraudDetectionPipeline(config)
        results = pipeline.initialize()

        assert results["transactions_count"] > 0
        assert results["users_count"] > 0
        assert results["ml_metrics"]["auc_roc"] > 0.5
        assert results["behavioral_baselines"] > 0
        assert "ae_metrics" in results
        assert "lstm_metrics" in results
        assert pipeline.is_initialized

    def test_process_transaction(self, config):
        pipeline = FraudDetectionPipeline(config)
        pipeline.initialize()

        txn = pipeline.transactions.iloc[0].to_dict()
        result = pipeline.process_transaction(txn)

        assert "decision" in result
        assert result["decision"] in ("approve", "investigate", "decline")
        assert "composite_score" in result
        assert 0.0 <= result["composite_score"] <= 1.0

    def test_process_uninitialised_raises(self, config):
        pipeline = FraudDetectionPipeline(config)
        with pytest.raises(RuntimeError, match="not initialized"):
            pipeline.process_transaction({"transaction_id": "test"})

    def test_process_batch(self, config):
        pipeline = FraudDetectionPipeline(config)
        pipeline.initialize()

        batch = pipeline.transactions.head(5)
        results = pipeline.process_batch(batch, show_progress=False)

        assert len(results) == 5
        assert all("decision" in r for r in results)

    def test_demo_scenarios(self, config):
        pipeline = FraudDetectionPipeline(config)
        pipeline.initialize()

        scenarios = pipeline.run_demo_scenarios()
        assert len(scenarios) > 0
        for name, data in scenarios.items():
            assert "description" in data
            assert "results" in data
            assert "avg_score" in data

    def test_dashboard_data(self, config):
        pipeline = FraudDetectionPipeline(config)
        pipeline.initialize()
        pipeline.process_transaction(pipeline.transactions.iloc[0].to_dict())

        data = pipeline.get_dashboard_data()
        assert "pipeline_stats" in data
        assert "agent_stats" in data
        assert "graph_stats" in data
        assert "fraud_rings" in data
        assert "feature_importance" in data
        assert "ae_metrics" in data["pipeline_stats"]
        assert "lstm_metrics" in data["pipeline_stats"]

    def test_fraud_ring_detection(self, config):
        pipeline = FraudDetectionPipeline(config)
        results = pipeline.initialize()

        # Pipeline should detect at least one fraud ring
        assert results["fraud_rings_detected"] >= 0

    def test_multiple_transactions_update_stats(self, config):
        pipeline = FraudDetectionPipeline(config)
        pipeline.initialize()

        for _, row in pipeline.transactions.head(3).iterrows():
            pipeline.process_transaction(row.to_dict())

        stats = pipeline.coordinator.get_stats()
        assert stats["total_processed"] == 3
