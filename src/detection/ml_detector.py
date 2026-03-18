"""
Machine Learning fraud detector using XGBoost.

Trains a binary classifier on transaction features to produce
fraud probability scores. Supports training, prediction, and
feature importance analysis.
"""

import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
from xgboost import XGBClassifier

from src.utils.helpers import RiskScore, setup_logging, load_config, PROJECT_ROOT

logger = setup_logging("ml_detector")

FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "is_international",
    "device_risk_score",
    "ip_risk_score",
    "session_duration",
    "login_frequency",
    "transaction_velocity_1h",
    "transaction_velocity_24h",
    "avg_amount_7d",
    "amount_deviation",
    "unique_merchants_24h",
    "unique_devices_7d",
    "login_attempts",
]


class MLDetector:
    """XGBoost-based fraud detection model."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.config = config["detection"]["ml_model"]
        self.model: Optional[XGBClassifier] = None
        self.feature_columns = FEATURE_COLUMNS
        self.model_path = PROJECT_ROOT / "data" / "models"
        self.is_trained = False

    def train(self, transactions: pd.DataFrame) -> dict:
        """Train the XGBoost model on transaction data."""
        X = transactions[self.feature_columns].values
        y = transactions["is_fraud"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        params = dict(self.config["params"])
        self.model = XGBClassifier(**params)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )
        self.is_trained = True

        # Evaluate
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)

        auc_roc = roc_auc_score(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)

        report = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            "auc_roc": auc_roc,
            "avg_precision": avg_precision,
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"],
            "test_size": len(y_test),
        }

        logger.info(
            f"Model trained. AUC-ROC: {auc_roc:.4f}, "
            f"Precision: {metrics['precision']:.4f}, "
            f"Recall: {metrics['recall']:.4f}"
        )
        return metrics

    def predict(self, transaction: dict) -> RiskScore:
        """Score a single transaction."""
        if not self.is_trained:
            return RiskScore(
                source="ml_detector",
                score=0.0,
                confidence=0.0,
                details={"error": "Model not trained"},
            )

        features = np.array([[transaction.get(col, 0) for col in self.feature_columns]])
        proba = self.model.predict_proba(features)[0, 1]

        return RiskScore(
            source="ml_detector",
            score=float(proba),
            confidence=0.85,
            details={
                "fraud_probability": float(proba),
                "top_features": self._get_top_features(features[0]),
            },
        )

    def predict_batch(self, transactions: pd.DataFrame) -> List[RiskScore]:
        """Score a batch of transactions."""
        if not self.is_trained:
            return [
                RiskScore(source="ml_detector", score=0.0, confidence=0.0, details={})
                for _ in range(len(transactions))
            ]

        X = transactions[self.feature_columns].values
        probas = self.model.predict_proba(X)[:, 1]

        return [
            RiskScore(
                source="ml_detector",
                score=float(p),
                confidence=0.85,
                details={"fraud_probability": float(p)},
            )
            for p in probas
        ]

    def _get_top_features(self, features: np.ndarray, top_k: int = 5) -> list:
        """Get top contributing features for a prediction."""
        if self.model is None:
            return []

        importances = self.model.feature_importances_
        feature_contributions = [
            {"feature": self.feature_columns[i], "importance": float(importances[i]), "value": float(features[i])}
            for i in range(len(self.feature_columns))
        ]
        return sorted(feature_contributions, key=lambda x: x["importance"], reverse=True)[:top_k]

    def get_feature_importance(self) -> dict:
        """Return feature importance rankings."""
        if self.model is None:
            return {}
        importances = self.model.feature_importances_
        return {
            self.feature_columns[i]: float(importances[i])
            for i in np.argsort(importances)[::-1]
        }

    def save(self, filename: str = "xgboost_fraud_model.pkl"):
        """Save model to disk."""
        self.model_path.mkdir(parents=True, exist_ok=True)
        path = self.model_path / filename
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "features": self.feature_columns}, f)
        logger.info(f"Model saved to {path}")

    def load(self, filename: str = "xgboost_fraud_model.pkl"):
        """Load model from disk."""
        path = self.model_path / filename
        if not path.exists():
            logger.warning(f"Model file not found: {path}")
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.feature_columns = data["features"]
        self.is_trained = True
        logger.info(f"Model loaded from {path}")
