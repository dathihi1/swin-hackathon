"""Tests for the XGBoost ML fraud detector."""

import pytest
from src.detection.ml_detector import MLDetector


class TestMLDetector:
    def test_untrained_prediction_returns_zero(self, normal_transaction):
        detector = MLDetector()
        result = detector.predict(normal_transaction)
        assert result.score == 0.0
        assert result.confidence == 0.0

    def test_train_produces_metrics(self, config, sample_transactions):
        detector = MLDetector(config)
        metrics = detector.train(sample_transactions)

        assert "auc_roc" in metrics
        assert metrics["auc_roc"] > 0.5
        assert "precision" in metrics
        assert "recall" in metrics
        assert detector.is_trained

    def test_predict_after_training(self, config, sample_transactions, normal_transaction):
        detector = MLDetector(config)
        detector.train(sample_transactions)

        result = detector.predict(normal_transaction)
        assert 0.0 <= result.score <= 1.0
        assert result.confidence > 0
        assert result.source == "ml_detector"
        assert "fraud_probability" in result.details

    def test_top_features_in_prediction(self, config, sample_transactions, normal_transaction):
        detector = MLDetector(config)
        detector.train(sample_transactions)

        result = detector.predict(normal_transaction)
        top_features = result.details.get("top_features", [])
        assert len(top_features) > 0
        assert "feature" in top_features[0]
        assert "importance" in top_features[0]

    def test_feature_importance(self, config, sample_transactions):
        detector = MLDetector(config)
        detector.train(sample_transactions)

        importance = detector.get_feature_importance()
        assert len(importance) == len(detector.feature_columns)
        assert all(isinstance(v, float) for v in importance.values())

    def test_batch_prediction(self, config, sample_transactions):
        detector = MLDetector(config)
        detector.train(sample_transactions)

        results = detector.predict_batch(sample_transactions.head(10))
        assert len(results) == 10
        assert all(0.0 <= r.score <= 1.0 for r in results)
        assert all(r.source == "ml_detector" for r in results)

    def test_untrained_batch_returns_zeros(self, sample_transactions):
        detector = MLDetector()
        results = detector.predict_batch(sample_transactions.head(5))
        assert len(results) == 5
        assert all(r.score == 0.0 for r in results)
