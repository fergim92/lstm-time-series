"""Configuration classes for LSTM forecaster."""

from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class ModelConfig:
    """LSTM model configuration."""
    input_size: int = 1
    hidden_size: int = 64
    num_layers: int = 2
    output_size: int = 1
    dropout: float = 0.2
    bidirectional: bool = False


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    device: str = "auto"


@dataclass
class DataConfig:
    """Data configuration."""
    sequence_length: int = 30
    forecast_horizon: int = 1
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    scale_data: bool = True
