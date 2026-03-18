"""Tests for the autoencoder anomaly detector."""

import pytest
from src.detection.autoencoder import AutoencoderDetector


class TestAutoencoder:
    def test_untrained_returns_zero(self, normal_transaction):
        detector = AutoencoderDetector()
        result = detector.predict(normal_transaction)
        assert result.score == 0.0
        assert result.confidence == 0.0

    def test_train_produces_metrics(self, config, sample_transactions):
        detector = AutoencoderDetector(config)
        metrics = detector.train(sample_transactions)

        assert "final_loss" in metrics
        assert "threshold" in metrics
        assert metrics["threshold"] > 0
        assert metrics["training_samples"] > 0
        assert detector.is_trained

    def test_predict_after_training(self, config, sample_transactions, normal_transaction):
        detector = AutoencoderDetector(config)
        detector.train(sample_transactions)

        result = detector.predict(normal_transaction)
        assert 0.0 <= result.score <= 1.0
        assert result.source == "autoencoder"
        assert result.confidence == 0.7
        assert "reconstruction_error" in result.details

    def test_batch_prediction(self, config, sample_transactions):
        detector = AutoencoderDetector(config)
        detector.train(sample_transactions)

        results = detector.predict_batch(sample_transactions.head(10))
        assert len(results) == 10
        assert all(0.0 <= r.score <= 1.0 for r in results)
        assert all(r.source == "autoencoder" for r in results)

    def test_untrained_batch_returns_zeros(self, sample_transactions):
        detector = AutoencoderDetector()
        results = detector.predict_batch(sample_transactions.head(5))
        assert len(results) == 5
        assert all(r.score == 0.0 for r in results)
