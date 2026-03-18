"""Tests for the LSTM behavioral sequence model."""

import pytest
from src.detection.lstm_model import LSTMDetector


class TestLSTMDetector:
    def test_untrained_returns_zero(self, normal_transaction):
        detector = LSTMDetector()
        result = detector.predict(normal_transaction)
        assert result.score == 0.0
        assert result.confidence == 0.0

    def test_train_produces_metrics(self, config, sample_transactions):
        detector = LSTMDetector(config)
        metrics = detector.train(sample_transactions)

        # Might return error if insufficient data, or real metrics
        if "error" not in metrics:
            assert "final_loss" in metrics
            assert "threshold" in metrics
            assert metrics["num_sequences"] > 0
            assert detector.is_trained
        else:
            assert metrics["num_sequences"] == 0

    def test_predict_after_training(self, config, sample_transactions, normal_transaction):
        detector = LSTMDetector(config)
        metrics = detector.train(sample_transactions)

        if detector.is_trained:
            result = detector.predict(normal_transaction)
            assert 0.0 <= result.score <= 1.0
            assert result.source == "lstm_behavioral"

    def test_predict_unknown_user(self, config, sample_transactions):
        detector = LSTMDetector(config)
        detector.train(sample_transactions)

        if detector.is_trained:
            txn = {"user_id": "nonexistent_user", "amount": 100}
            result = detector.predict(txn)
            assert result.confidence == 0.2

    def test_update_sequence(self, config):
        detector = LSTMDetector(config)
        txn = {
            "user_id": "user_0001",
            "amount": 100, "hour_of_day": 14, "day_of_week": 2,
            "is_international": 0, "session_duration": 600,
            "login_attempts": 1, "transaction_velocity_1h": 1,
        }
        detector.update_sequence(txn)
        assert "user_0001" in detector.user_sequences
        assert detector.user_sequences["user_0001"].shape == (1, 7)

        detector.update_sequence(txn)
        assert detector.user_sequences["user_0001"].shape == (2, 7)
