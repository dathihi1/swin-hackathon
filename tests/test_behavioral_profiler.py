"""Tests for the behavioral profiler."""

import pytest
from src.detection.behavioral_profiler import BehavioralProfiler


class TestBehavioralProfiler:
    def test_build_baselines(self, config, sample_transactions):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)
        assert len(profiler.baselines) > 0

    def test_analyze_known_user(self, config, sample_transactions, normal_transaction):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        result = profiler.analyze(normal_transaction)
        assert result.source == "behavioral_profiler"
        assert 0.0 <= result.score <= 1.0

    def test_analyze_unknown_user_returns_slight_risk(self, config):
        profiler = BehavioralProfiler(config)
        txn = {"user_id": "unknown_user", "amount": 100}
        result = profiler.analyze(txn)
        assert result.score == 0.3
        assert result.confidence == 0.3
        assert result.details["reason"] == "no_baseline"

    def test_high_deviation_detected(self, config, sample_transactions):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        txn = {
            "user_id": "user_0001",
            "amount": 50000,
            "hour_of_day": 3,
            "session_duration": 10,
            "device_id": "totally_new_device",
            "ip_address": "99.99.99.99",
            "login_attempts": 8,
            "transaction_velocity_1h": 10,
        }
        result = profiler.analyze(txn)
        assert result.score > 0.3

    def test_new_device_flagged(self, config, sample_transactions):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        txn = {
            "user_id": "user_0001",
            "amount": 100,
            "hour_of_day": 14,
            "session_duration": 600,
            "device_id": "brand_new_device",
            "ip_address": "192.168.1.1",
            "login_attempts": 1,
            "transaction_velocity_1h": 1,
        }
        result = profiler.analyze(txn)
        assert result.details.get("is_new_device") is True

    def test_get_user_profile(self, config, sample_transactions):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        profile = profiler.get_user_profile("user_0001")
        if profile:
            assert "avg_amount" in profile
            assert "typical_hours" in profile
            assert "transaction_count" in profile

    def test_get_user_profile_unknown_returns_none(self, config):
        profiler = BehavioralProfiler(config)
        assert profiler.get_user_profile("nonexistent") is None

    def test_batch_analysis(self, config, sample_transactions):
        profiler = BehavioralProfiler(config)
        profiler.build_baselines(sample_transactions)

        results = profiler.analyze_batch(sample_transactions.head(10))
        assert len(results) == 10
        assert all(r.source == "behavioral_profiler" for r in results)
