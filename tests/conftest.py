"""Shared test fixtures for the fraud detection system."""

import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def config():
    """Minimal test configuration with small params for fast tests."""
    return {
        "data_generation": {
            "num_users": 30,
            "num_transactions": 500,
            "fraud_ratio": 0.05,
            "fraud_ring_size": 5,
            "fraud_ring_shared_devices": 2,
            "fraud_ring_shared_ips": 1,
            "account_takeover_users": 3,
            "synthetic_identity_users": 3,
            "seed": 42,
        },
        "detection": {
            "rule_engine": {
                "high_amount_threshold": 10000,
                "velocity_threshold_1h": 5,
                "velocity_threshold_24h": 20,
                "international_amount_threshold": 5000,
                "new_device_amount_threshold": 3000,
                "odd_hours_start": 1,
                "odd_hours_end": 5,
            },
            "ml_model": {
                "type": "xgboost",
                "params": {
                    "n_estimators": 50,
                    "max_depth": 4,
                    "learning_rate": 0.1,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "scale_pos_weight": 19,
                    "eval_metric": "aucpr",
                    "random_state": 42,
                },
            },
            "behavioral": {
                "sequence_length": 5,
                "embedding_dim": 16,
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "deviation_threshold": 2.5,
                "lstm_epochs": 3,
                "lstm_batch_size": 32,
                "lstm_learning_rate": 0.001,
            },
            "autoencoder": {
                "encoding_dim": 4,
                "epochs": 3,
                "batch_size": 64,
                "learning_rate": 0.001,
            },
        },
        "graph": {
            "community_detection_resolution": 1.0,
            "centrality_threshold": 0.7,
            "min_ring_size": 3,
            "shared_entity_weight": 0.5,
            "temporal_decay_factor": 0.95,
        },
        "agents": {
            "confidence_threshold": 0.7,
            "escalation_threshold": 0.5,
            "max_investigation_depth": 3,
            "coordinator": {
                "decision_thresholds": {
                    "approve": 0.3,
                    "investigate": 0.6,
                    "decline": 0.85,
                },
            },
        },
        "pipeline": {
            "batch_size": 100,
            "processing_timeout_ms": 500,
            "feature_cache_ttl_seconds": 300,
        },
    }


@pytest.fixture
def sample_transactions():
    """Small sample transaction dataset with realistic fraud patterns."""
    np.random.seed(42)
    n = 200
    n_normal = 160
    n_fraud_ring = 20
    n_ato = 20

    data = {
        "transaction_id": [f"txn_{i:04d}" for i in range(n)],
        "user_id": [f"user_{i % 20:04d}" for i in range(n)],
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="h").astype(str).tolist(),
        "amount": np.concatenate([
            np.random.lognormal(4.5, 1.0, n_normal),
            np.random.lognormal(7.0, 0.8, n_fraud_ring),
            np.random.lognormal(6.0, 1.0, n_ato),
        ]).round(2),
        "currency": ["USD"] * n,
        "merchant": [f"merchant_{i % 10}" for i in range(n)],
        "is_international": np.concatenate([
            np.zeros(n_normal, dtype=int),
            np.random.choice([0, 1], n_fraud_ring),
            np.random.choice([0, 1], n_ato),
        ]),
        "device_id": (
            [f"device_{i % 20}" for i in range(n_normal)]
            + ["ring_device_0"] * n_fraud_ring
            + [f"new_device_{i}" for i in range(n_ato)]
        ),
        "ip_address": (
            [f"192.168.1.{i % 20}" for i in range(n_normal)]
            + ["10.0.0.1"] * n_fraud_ring
            + [f"10.10.10.{i}" for i in range(n_ato)]
        ),
        "session_duration": np.random.randint(60, 1800, n),
        "login_attempts": np.concatenate([
            np.ones(n_normal, dtype=int),
            np.random.choice([1, 2], n_fraud_ring),
            np.random.randint(3, 10, n_ato),
        ]),
        "hour_of_day": np.concatenate([
            np.random.choice(range(8, 22), n_normal),
            np.random.randint(0, 24, n_fraud_ring),
            np.random.choice([1, 2, 3, 4, 23], n_ato),
        ]),
        "day_of_week": np.random.randint(0, 7, n),
        "fraud_type": ["normal"] * n_normal + ["fraud_ring"] * n_fraud_ring + ["account_takeover"] * n_ato,
        "is_fraud": [0] * n_normal + [1] * (n_fraud_ring + n_ato),
        "transaction_velocity_1h": np.concatenate([
            np.random.uniform(1, 3, n_normal),
            np.random.uniform(3, 8, n_fraud_ring),
            np.random.uniform(1, 5, n_ato),
        ]).round(1),
        "transaction_velocity_24h": np.concatenate([
            np.random.uniform(1, 10, n_normal),
            np.random.uniform(10, 30, n_fraud_ring),
            np.random.uniform(5, 15, n_ato),
        ]).round(1),
        "avg_amount_7d": np.random.lognormal(4.5, 0.5, n).round(2),
        "amount_deviation": np.concatenate([
            np.random.normal(0, 1, n_normal),
            np.random.normal(3, 1, n_fraud_ring),
            np.random.normal(4, 1, n_ato),
        ]).round(2),
        "unique_merchants_24h": np.random.randint(1, 5, n),
        "unique_devices_7d": np.concatenate([
            np.ones(n_normal, dtype=int),
            np.ones(n_fraud_ring, dtype=int) * 2,
            np.ones(n_ato, dtype=int) * 3,
        ]),
        "device_risk_score": np.concatenate([
            np.random.uniform(0, 0.2, n_normal),
            np.random.uniform(0.3, 0.8, n_fraud_ring),
            np.random.uniform(0.1, 0.5, n_ato),
        ]).round(3),
        "ip_risk_score": np.concatenate([
            np.random.uniform(0, 0.2, n_normal),
            np.random.uniform(0.3, 0.8, n_fraud_ring),
            np.random.uniform(0.1, 0.5, n_ato),
        ]).round(3),
        "login_frequency": np.random.uniform(1, 3, n).round(2),
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_edges():
    """Entity relationship edges including a fraud ring with shared entities."""
    edges = []
    # Normal user-device and user-IP edges
    for i in range(20):
        edges.append({
            "source": f"user_{i:04d}", "target": f"device_{i}",
            "source_type": "user", "target_type": "device",
            "relationship": "uses_device", "weight": 1.0,
        })
        edges.append({
            "source": f"user_{i:04d}", "target": f"192.168.1.{i}",
            "source_type": "user", "target_type": "ip",
            "relationship": "uses_ip", "weight": 1.0,
        })

    # Fraud ring: users 15-19 share ring_device_0 and IP 10.0.0.1
    for i in range(15, 20):
        edges.append({
            "source": f"user_{i:04d}", "target": "ring_device_0",
            "source_type": "user", "target_type": "device",
            "relationship": "uses_device", "weight": 1.0,
        })
        edges.append({
            "source": f"user_{i:04d}", "target": "10.0.0.1",
            "source_type": "user", "target_type": "ip",
            "relationship": "uses_ip", "weight": 1.0,
        })
    return edges


@pytest.fixture
def normal_transaction():
    """A typical normal transaction."""
    return {
        "transaction_id": "txn_normal_001",
        "user_id": "user_0001",
        "timestamp": "2025-01-15T14:30:00",
        "amount": 85.50,
        "currency": "USD",
        "merchant": "merchant_1",
        "is_international": 0,
        "device_id": "device_1",
        "ip_address": "192.168.1.1",
        "session_duration": 600,
        "login_attempts": 1,
        "hour_of_day": 14,
        "day_of_week": 2,
        "fraud_type": "normal",
        "is_fraud": 0,
        "transaction_velocity_1h": 1.0,
        "transaction_velocity_24h": 3.0,
        "avg_amount_7d": 90.0,
        "amount_deviation": 0.1,
        "unique_merchants_24h": 2,
        "unique_devices_7d": 1,
        "device_risk_score": 0.05,
        "ip_risk_score": 0.05,
        "login_frequency": 1.2,
    }


@pytest.fixture
def suspicious_transaction():
    """A highly suspicious transaction resembling account takeover."""
    return {
        "transaction_id": "txn_fraud_001",
        "user_id": "user_0001",
        "timestamp": "2025-01-15T03:00:00",
        "amount": 15000.0,
        "currency": "EUR",
        "merchant": "unknown_merchant",
        "is_international": 1,
        "device_id": "new_device_999",
        "ip_address": "10.10.10.99",
        "session_duration": 30,
        "login_attempts": 7,
        "hour_of_day": 3,
        "day_of_week": 2,
        "fraud_type": "account_takeover",
        "is_fraud": 1,
        "transaction_velocity_1h": 8.0,
        "transaction_velocity_24h": 25.0,
        "avg_amount_7d": 90.0,
        "amount_deviation": 5.5,
        "unique_merchants_24h": 5,
        "unique_devices_7d": 4,
        "device_risk_score": 0.6,
        "ip_risk_score": 0.5,
        "login_frequency": 5.0,
    }
