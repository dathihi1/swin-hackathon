"""Tests for the rule-based fraud detection engine."""

import pytest
from src.detection.rule_engine import RuleEngine


class TestRuleEngine:
    def setup_method(self):
        self.engine = RuleEngine()

    def test_normal_transaction_low_score(self, normal_transaction):
        result = self.engine.evaluate(normal_transaction)
        assert result.score < 0.3
        assert result.source == "rule_engine"

    def test_high_amount_triggers(self):
        txn = {
            "amount": 15000, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "high_amount" in triggered

    def test_velocity_1h_triggers(self):
        txn = {
            "amount": 100, "transaction_velocity_1h": 10,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "velocity_1h" in triggered

    def test_velocity_24h_triggers(self):
        txn = {
            "amount": 100, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 30, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "velocity_24h" in triggered

    def test_odd_hours_triggers(self):
        txn = {
            "amount": 1000, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 3,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "odd_hours_activity" in triggered

    def test_multiple_login_attempts_triggers(self):
        txn = {
            "amount": 100, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 8, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "multiple_login_attempts" in triggered

    def test_international_high_amount_triggers(self):
        txn = {
            "amount": 8000, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 1,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "international_high_amount" in triggered

    def test_new_device_high_amount_triggers(self):
        txn = {
            "amount": 5000, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 3, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "new_device_high_amount" in triggered

    def test_amount_deviation_triggers(self):
        txn = {
            "amount": 100, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 4.5,
        }
        result = self.engine.evaluate(txn)
        triggered = [r["rule"] for r in result.details["triggered_rules"]]
        assert "amount_deviation" in triggered

    def test_no_rules_triggered(self):
        txn = {
            "amount": 50, "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 1, "is_international": 0,
            "unique_devices_7d": 1, "hour_of_day": 14,
            "login_attempts": 1, "amount_deviation": 0,
        }
        result = self.engine.evaluate(txn)
        assert result.score == 0.0
        assert result.details["num_triggered"] == 0

    def test_suspicious_transaction_high_score(self, suspicious_transaction):
        result = self.engine.evaluate(suspicious_transaction)
        assert result.score > 0.3
        assert result.details["num_triggered"] >= 2

    def test_score_capped_at_one(self):
        txn = {
            "amount": 50000, "transaction_velocity_1h": 20,
            "transaction_velocity_24h": 50, "is_international": 1,
            "unique_devices_7d": 5, "hour_of_day": 3,
            "login_attempts": 10, "amount_deviation": 10.0,
        }
        result = self.engine.evaluate(txn)
        assert result.score <= 1.0

    def test_batch_evaluation(self, sample_transactions):
        results = self.engine.evaluate_batch(sample_transactions.head(10))
        assert len(results) == 10
        assert all(r.source == "rule_engine" for r in results)

    def test_confidence_is_fixed(self, normal_transaction):
        result = self.engine.evaluate(normal_transaction)
        assert result.confidence == 0.9
