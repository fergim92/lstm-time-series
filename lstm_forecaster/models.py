"""LSTM model architectures for time series forecasting."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .config import ModelConfig


class LSTMForecaster(nn.Module):
    """LSTM model for time series forecasting."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()

        self.lstm = nn.LSTM(
            input_size=self.config.input_size,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=self.config.bidirectional
        )

        lstm_output_size = self.config.hidden_size * (2 if self.config.bidirectional else 1)
        self.fc = nn.Linear(lstm_output_size, self.config.output_size)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass."""
        lstm_out, hidden = self.lstm(x, hidden)
        output = self.fc(lstm_out[:, -1, :])
        return output, hidden

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions without hidden state."""
        self.eval()
        with torch.no_grad():
            output, _ = self.forward(x)
        return output


class GRUForecaster(nn.Module):
    """GRU model for time series forecasting."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()

        self.gru = nn.GRU(
            input_size=self.config.input_size,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=self.config.bidirectional
        )

        gru_output_size = self.config.hidden_size * (2 if self.config.bidirectional else 1)
        self.fc = nn.Linear(gru_output_size, self.config.output_size)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        gru_out, hidden = self.gru(x, hidden)
        output = self.fc(gru_out[:, -1, :])
        return output, hidden

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions without hidden state."""
        self.eval()
        with torch.no_grad():
            output, _ = self.forward(x)
        return output


class Seq2SeqForecaster(nn.Module):
    """Encoder-Decoder LSTM for multi-step forecasting."""

    def __init__(self, config: Optional[ModelConfig] = None, forecast_steps: int = 10):
        super().__init__()
        self.config = config or ModelConfig()
        self.forecast_steps = forecast_steps

        # Encoder
        self.encoder = nn.LSTM(
            input_size=self.config.input_size,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0,
            batch_first=True
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=self.config.input_size,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0,
            batch_first=True
        )

        self.fc = nn.Linear(self.config.hidden_size, self.config.output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with autoregressive decoding."""
        batch_size = x.size(0)

        # Encode
        _, (hidden, cell) = self.encoder(x)

        # Decode
        decoder_input = x[:, -1:, :]
        outputs = []

        for _ in range(self.forecast_steps):
            decoder_out, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            prediction = self.fc(decoder_out)
            outputs.append(prediction)
            decoder_input = prediction

        return torch.cat(outputs, dim=1).squeeze(-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)
