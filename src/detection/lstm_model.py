"""
LSTM-based behavioral sequence model for account takeover detection.

Trains an LSTM autoencoder on normal user transaction sequences.
At inference, high reconstruction error indicates the current
behavioral pattern deviates from the learned normal baseline,
signaling potential account takeover.
"""

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from src.utils.helpers import RiskScore, setup_logging, load_config

logger = setup_logging("lstm_model")

SEQUENCE_FEATURES = [
    "amount", "hour_of_day", "day_of_week", "is_international",
    "session_duration", "login_attempts", "transaction_velocity_1h",
]


class BehavioralLSTM(nn.Module):
    """LSTM autoencoder for behavioral sequence anomaly detection."""

    def __init__(
        self, input_dim: int, hidden_dim: int = 64,
        num_layers: int = 2, dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0, batch_first=True,
        )
        self.decoder = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0, batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # Encode: compress sequence into hidden state
        _, (h_n, c_n) = self.encoder(x)
        # Decode: reconstruct sequence from hidden state
        seq_len = x.size(1)
        decoder_input = h_n[-1].unsqueeze(1).repeat(1, seq_len, 1)
        decoder_output, _ = self.decoder(decoder_input, (h_n, c_n))
        output = self.output_layer(decoder_output)
        return output


class LSTMDetector:
    """LSTM-based behavioral anomaly detector for account takeover detection."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        beh_config = config["detection"]["behavioral"]
        self.sequence_length = beh_config.get("sequence_length", 50)
        self.hidden_dim = beh_config.get("hidden_dim", 64)
        self.num_layers = beh_config.get("num_layers", 2)
        self.dropout = beh_config.get("dropout", 0.3)
        self.epochs = beh_config.get("lstm_epochs", 30)
        self.batch_size = beh_config.get("lstm_batch_size", 64)
        self.lr = beh_config.get("lstm_learning_rate", 0.001)

        self.model: Optional[BehavioralLSTM] = None
        self.scaler = StandardScaler()
        self.feature_columns = SEQUENCE_FEATURES
        self.threshold = 0.0
        self.is_trained = False
        self.device = torch.device("cpu")
        self.user_sequences: Dict[str, np.ndarray] = {}

    def train(self, transactions: pd.DataFrame) -> dict:
        """Train LSTM autoencoder on normal user behavioral sequences."""
        normal = transactions[transactions["is_fraud"] == 0].copy()
        normal = normal.sort_values("timestamp")

        # Build fixed-length sequences from normal transaction history
        sequences = self._build_training_sequences(normal)
        if len(sequences) == 0:
            logger.warning("No sequences built for LSTM training (insufficient data per user)")
            return {"error": "insufficient_data", "num_sequences": 0}

        # Scale features
        all_features = normal[self.feature_columns].values.astype(np.float32)
        all_features = np.nan_to_num(all_features, nan=0.0)
        self.scaler.fit(all_features)

        scaled_sequences = [
            self.scaler.transform(seq) for seq in sequences
        ]
        X = np.array(scaled_sequences, dtype=np.float32)
        input_dim = X.shape[2]

        # Build model
        self.model = BehavioralLSTM(
            input_dim, self.hidden_dim, self.num_layers, self.dropout,
        ).to(self.device)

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

        # Compute anomaly threshold (95th percentile of reconstruction error)
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(X_tensor)
            errors = torch.mean(
                (X_tensor - reconstructed) ** 2, dim=(1, 2),
            ).cpu().numpy()

        self.threshold = float(np.percentile(errors, 95))
        self.is_trained = True

        # Pre-build per-user sequence buffers for inference
        self._build_user_sequences(transactions)

        logger.info(
            f"LSTM trained on {len(sequences)} sequences. "
            f"Final loss: {final_loss:.6f}, threshold: {self.threshold:.6f}"
        )
        return {
            "final_loss": final_loss,
            "threshold": self.threshold,
            "num_sequences": len(sequences),
        }

    def predict(self, transaction: dict) -> RiskScore:
        """Score a transaction against its user's behavioral sequence."""
        if not self.is_trained:
            return RiskScore(
                source="lstm_behavioral", score=0.0, confidence=0.0,
                details={"error": "Model not trained"},
            )

        user_id = transaction.get("user_id", "")
        sequence = self.user_sequences.get(user_id)

        if sequence is None or len(sequence) < 3:
            return RiskScore(
                source="lstm_behavioral", score=0.0, confidence=0.2,
                details={"reason": "insufficient_history"},
            )

        # Use last sequence_length transactions, pad if needed
        seq = sequence[-self.sequence_length:]
        if len(seq) < self.sequence_length:
            padding = np.zeros(
                (self.sequence_length - len(seq), len(self.feature_columns)),
                dtype=np.float32,
            )
            seq = np.vstack([padding, seq])

        scaled = self.scaler.transform(seq).astype(np.float32)

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(scaled).unsqueeze(0).to(self.device)
            reconstructed = self.model(x)
            error = torch.mean((x - reconstructed) ** 2).item()

        score = min(1.0, error / (self.threshold * 3)) if self.threshold > 0 else 0.0

        return RiskScore(
            source="lstm_behavioral",
            score=float(score),
            confidence=0.65,
            details={
                "reconstruction_error": float(error),
                "threshold": self.threshold,
                "sequence_length": len(sequence),
                "anomalous": error > self.threshold,
            },
        )

    def update_sequence(self, transaction: dict):
        """Append a new transaction to the user's sequence buffer (for streaming)."""
        user_id = transaction.get("user_id", "")
        features = np.array(
            [transaction.get(col, 0) for col in self.feature_columns],
            dtype=np.float32,
        )
        if user_id not in self.user_sequences:
            self.user_sequences[user_id] = features.reshape(1, -1)
        else:
            self.user_sequences[user_id] = np.vstack([
                self.user_sequences[user_id], features.reshape(1, -1),
            ])

    def _build_training_sequences(self, transactions: pd.DataFrame) -> List[np.ndarray]:
        """Build fixed-length sequences from per-user transaction history."""
        sequences = []
        stride = max(1, self.sequence_length // 2)

        for user_id, group in transactions.groupby("user_id"):
            if len(group) < self.sequence_length:
                continue
            features = group[self.feature_columns].values.astype(np.float32)
            features = np.nan_to_num(features, nan=0.0)

            for i in range(0, len(features) - self.sequence_length + 1, stride):
                sequences.append(features[i:i + self.sequence_length])

        # Cap total sequences to prevent memory issues
        if len(sequences) > 10000:
            rng = np.random.RandomState(42)
            indices = rng.choice(len(sequences), 10000, replace=False)
            sequences = [sequences[i] for i in indices]

        return sequences

    def _build_user_sequences(self, transactions: pd.DataFrame):
        """Pre-build per-user sequence buffers from transaction history."""
        self.user_sequences = {}
        for user_id, group in transactions.sort_values("timestamp").groupby("user_id"):
            features = group[self.feature_columns].values.astype(np.float32)
            features = np.nan_to_num(features, nan=0.0)
            self.user_sequences[user_id] = features
