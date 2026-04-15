"""LSTM autoencoder used for sequence reconstruction and anomaly scoring."""

from __future__ import annotations

import torch
from torch import nn

from config import LSTM_DROPOUT, LSTM_HIDDEN_SIZE, LSTM_INPUT_SIZE, LSTM_NUM_LAYERS


class LSTMAutoencoder(nn.Module):
    """Compact sequence autoencoder for financial time-series windows."""

    def __init__(
        self,
        input_size: int = LSTM_INPUT_SIZE,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers: int = LSTM_NUM_LAYERS,
        dropout: float = LSTM_DROPOUT,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, cell) = self.encoder(x)
        repeated_hidden = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated_hidden, (hidden, cell))
        return self.output_layer(decoded)
