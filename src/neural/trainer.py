"""Training and scoring utilities for the LSTM autoencoder."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import ANOMALY_PERCENTILE, AUTOENCODER_CKPT, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS
from src.neural.autoencoder import LSTMAutoencoder

logger = logging.getLogger(__name__)


@dataclass
class TrainingArtifacts:
    threshold: float
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)


class AutoencoderTrainer:
    """Train the autoencoder on normal sequences and derive anomaly scores."""

    def __init__(
        self,
        model: Optional[LSTMAutoencoder] = None,
        learning_rate: float = LEARNING_RATE,
        batch_size: int = BATCH_SIZE,
        num_epochs: int = NUM_EPOCHS,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model or LSTMAutoencoder()
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.threshold_: Optional[float] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> TrainingArtifacts:
        normal_train = X_train[y_train == 0]
        if len(normal_train) == 0:
            raise ValueError("No normal samples available for autoencoder training.")

        train_loader = self._create_loader(normal_train, shuffle=True)
        train_losses: list[float] = []
        val_losses: list[float] = []

        for epoch in range(self.num_epochs):
            self.model.train()
            epoch_losses = []
            for batch, in train_loader:
                batch = batch.to(self.device)
                self.optimizer.zero_grad()
                reconstructed = self.model(batch)
                loss = self.criterion(reconstructed, batch)
                loss.backward()
                self.optimizer.step()
                epoch_losses.append(loss.item())

            train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            val_scores = self.score_samples(X_val)
            val_normal_scores = val_scores[y_val == 0] if np.any(y_val == 0) else val_scores
            val_loss = float(np.mean(val_normal_scores)) if len(val_normal_scores) else 0.0

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            logger.info(
                "Epoch %s/%s train_loss=%.4f val_normal_score=%.4f",
                epoch + 1,
                self.num_epochs,
                train_loss,
                val_loss,
            )

        final_val_scores = self.score_samples(X_val)
        val_normal_scores = final_val_scores[y_val == 0] if np.any(y_val == 0) else final_val_scores
        self.threshold_ = float(np.percentile(val_normal_scores, ANOMALY_PERCENTILE))
        return TrainingArtifacts(threshold=self.threshold_, train_losses=train_losses, val_losses=val_losses)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = self._create_loader(X, shuffle=False)
        scores = []
        with torch.no_grad():
            for batch, in loader:
                batch = batch.to(self.device)
                reconstructed = self.model(batch)
                error = torch.mean((reconstructed - batch) ** 2, dim=(1, 2))
                scores.extend(error.detach().cpu().numpy())
        return np.asarray(scores, dtype=float)

    def score_feature_contributions(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = self._create_loader(X, shuffle=False)
        contributions = []
        with torch.no_grad():
            for batch, in loader:
                batch = batch.to(self.device)
                reconstructed = self.model(batch)
                feature_error = torch.mean((reconstructed - batch) ** 2, dim=1)
                contributions.extend(feature_error.detach().cpu().numpy())
        return np.asarray(contributions, dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise ValueError("Trainer has no threshold. Fit the model first.")
        return (self.score_samples(X) >= self.threshold_).astype(int)

    def to_risk_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise ValueError("Trainer has no threshold. Fit the model first.")
        scaled = raw_scores / max(self.threshold_, 1e-8)
        return 1.0 - np.exp(-scaled)

    def save(self, path: Path = AUTOENCODER_CKPT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, object] = {
            "state_dict": self.model.state_dict(),
            "threshold": self.threshold_,
        }
        torch.save(payload, path)

    def load(self, path: Path = AUTOENCODER_CKPT) -> None:
        payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.threshold_ = payload.get("threshold")

    def _create_loader(self, X: np.ndarray, shuffle: bool) -> DataLoader:
        tensor = torch.tensor(X, dtype=torch.float32)
        dataset = TensorDataset(tensor)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)
