"""Model definitions for autoencoder-based anomaly detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """LSTM autoencoder for reconstructing multivariate time-series windows.

    Args:
        seq_len: Sequence length for each input window.
        n_features: Number of sensor features at each timestep.
        embedding_dim: Size of latent embedding produced by the encoder.
    """

    def __init__(self, seq_len: int, n_features: int, embedding_dim: int = 64) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.embedding_dim = embedding_dim

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=embedding_dim,
            num_layers=1,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=n_features,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor of shape [batch_size, seq_len, n_features].

        Returns:
            Reconstructed tensor with the same shape as the input.
        """

        _, (hidden_state, _) = self.encoder(x)
        repeated_embedding = hidden_state.repeat(self.seq_len, 1, 1).permute(1, 0, 2)
        decoded, _ = self.decoder(repeated_embedding)
        return decoded