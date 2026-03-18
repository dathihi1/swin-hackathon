"""
Autoencoder-based anomaly detection for fraud detection.

Trains a feed-forward autoencoder on normal transaction features.
Transactions with high reconstruction error are flagged as anomalous,
complementing the XGBoost classifier with unsupervised detection.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from src.utils.helpers import RiskScore, setup_logging, load_config

logger = setup_logging("autoencoder")

FEATURE_COLUMNS = [
    "amount", "hour_of_day", "day_of_week", "is_international",
    "device_risk_score", "ip_risk_score", "session_duration",
    "login_frequency", "transaction_velocity_1h", "transaction_velocity_24h",
    "avg_amount_7d", "amount_deviation", "unique_merchants_24h",
    "unique_devices_7d", "login_attempts",
]


class TransactionAutoencoder(nn.Module):
    """Feed-forward autoencoder network for transaction anomaly detection."""

    def __init__(self, input_dim: int, encoding_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, encoding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderDetector:
    """Autoencoder-based fraud detection using reconstruction error."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        ae_config = config.get("detection", {}).get("autoencoder", {})
        self.encoding_dim = ae_config.get("encoding_dim", 8)
        self.epochs = ae_config.get("epochs", 50)
        self.batch_size = ae_config.get("batch_size", 256)
        self.lr = ae_config.get("learning_rate", 0.001)

        self.model: Optional[TransactionAutoencoder] = None
        self.scaler = StandardScaler()
        self.threshold = 0.0
        self.feature_columns = FEATURE_COLUMNS
        self.is_trained = False
        self.device = torch.device("cpu")

    def train(self, transactions: pd.DataFrame) -> dict:
        """Train autoencoder on normal (non-fraud) transactions."""
        normal = transactions[transactions["is_fraud"] == 0]
        X = normal[self.feature_columns].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        X = self.scaler.fit_transform(X)

        input_dim = X.shape[1]
        self.model = TransactionAutoencoder(input_dim, self.encoding_dim).to(self.device)

        dataset = TensorDataset(torch.FloatTensor(X))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        final_loss = 0.0
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                output = self.model(batch)
                loss = criterion(output, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            final_loss = epoch_loss / len(loader)

        # Compute anomaly threshold (95th percentile of reconstruction error on normal data)
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).cpu().numpy()

        self.threshold = float(np.percentile(errors, 95))
        self.is_trained = True

        logger.info(
            f"Autoencoder trained. Final loss: {final_loss:.6f}, "
            f"anomaly threshold: {self.threshold:.6f}"
        )
        return {
            "final_loss": final_loss,
            "threshold": self.threshold,
            "training_samples": len(X),
        }

    def predict(self, transaction: dict) -> RiskScore:
        """Score a single transaction using reconstruction error."""
        if not self.is_trained:
            return RiskScore(
                source="autoencoder", score=0.0, confidence=0.0,
                details={"error": "Model not trained"},
            )

        features = np.array(
            [[transaction.get(col, 0) for col in self.feature_columns]],
            dtype=np.float32,
        )
        features = np.nan_to_num(features, nan=0.0)
        features = self.scaler.transform(features)

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(features).to(self.device)
            reconstructed = self.model(x)
            error = torch.mean((x - reconstructed) ** 2, dim=1).item()

        # Convert reconstruction error to 0-1 anomaly score
        score = min(1.0, error / (self.threshold * 3)) if self.threshold > 0 else 0.0

        return RiskScore(
            source="autoencoder",
            score=float(score),
            confidence=0.7,
            details={
                "reconstruction_error": float(error),
                "threshold": self.threshold,
                "anomalous": error > self.threshold,
            },
        )

    def predict_batch(self, transactions: pd.DataFrame) -> List[RiskScore]:
        """Score a batch of transactions."""
        if not self.is_trained:
            return [
                RiskScore(source="autoencoder", score=0.0, confidence=0.0, details={})
                for _ in range(len(transactions))
            ]

        X = transactions[self.feature_columns].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        X = self.scaler.transform(X)

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(x)
            errors = torch.mean((x - reconstructed) ** 2, dim=1).cpu().numpy()

        return [
            RiskScore(
                source="autoencoder",
                score=float(min(1.0, e / (self.threshold * 3)) if self.threshold > 0 else 0.0),
                confidence=0.7,
                details={"reconstruction_error": float(e), "anomalous": e > self.threshold},
            )
            for e in errors
        ]
