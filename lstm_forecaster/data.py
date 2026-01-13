"""Data loading and preprocessing utilities."""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional, List, Union
from dataclasses import dataclass

from .config import DataConfig


@dataclass
class ScalerState:
    """Stores scaler parameters for inverse transform."""
    mean: float = 0.0
    std: float = 1.0
    min_val: float = 0.0
    max_val: float = 1.0
    method: str = "standard"


class TimeSeriesDataset(Dataset):
    """Dataset for time series sequences."""

    def __init__(
        self,
        data: np.ndarray,
        sequence_length: int,
        forecast_horizon: int = 1
    ):
        self.data = torch.FloatTensor(data)
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon

    def __len__(self) -> int:
        return len(self.data) - self.sequence_length - self.forecast_horizon + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx:idx + self.sequence_length]
        y = self.data[idx + self.sequence_length:idx + self.sequence_length + self.forecast_horizon]

        if len(x.shape) == 1:
            x = x.unsqueeze(-1)
        if len(y.shape) == 1:
            y = y.squeeze()

        return x, y


class DataManager:
    """Manages time series data loading and preprocessing."""

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DataConfig()
        self.scaler_state = ScalerState()

    def scale(self, data: np.ndarray, method: str = "standard") -> np.ndarray:
        """Scale data and store parameters."""
        self.scaler_state.method = method

        if method == "standard":
            self.scaler_state.mean = float(np.mean(data))
            self.scaler_state.std = float(np.std(data))
            return (data - self.scaler_state.mean) / (self.scaler_state.std + 1e-8)
        elif method == "minmax":
            self.scaler_state.min_val = float(np.min(data))
            self.scaler_state.max_val = float(np.max(data))
            return (data - self.scaler_state.min_val) / (self.scaler_state.max_val - self.scaler_state.min_val + 1e-8)
        return data

    def inverse_scale(self, data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Inverse transform scaled data."""
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()

        if self.scaler_state.method == "standard":
            return data * self.scaler_state.std + self.scaler_state.mean
        elif self.scaler_state.method == "minmax":
            return data * (self.scaler_state.max_val - self.scaler_state.min_val) + self.scaler_state.min_val
        return data

    def prepare_data(
        self,
        data: np.ndarray,
        scale_method: str = "standard"
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Prepare train/val/test data loaders."""
        if self.config.scale_data:
            data = self.scale(data, method=scale_method)

        # Split data
        n = len(data)
        train_end = int(n * self.config.train_split)
        val_end = int(n * (self.config.train_split + self.config.val_split))

        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]

        # Create datasets
        train_dataset = TimeSeriesDataset(
            train_data,
            self.config.sequence_length,
            self.config.forecast_horizon
        )
        val_dataset = TimeSeriesDataset(
            val_data,
            self.config.sequence_length,
            self.config.forecast_horizon
        )
        test_dataset = TimeSeriesDataset(
            test_data,
            self.config.sequence_length,
            self.config.forecast_horizon
        )

        # Create loaders
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        return train_loader, val_loader, test_loader

    @staticmethod
    def generate_synthetic_data(
        n_samples: int = 1000,
        noise_level: float = 0.1,
        pattern: str = "sine"
    ) -> np.ndarray:
        """Generate synthetic time series data for demos."""
        t = np.linspace(0, 4 * np.pi, n_samples)

        if pattern == "sine":
            data = np.sin(t)
        elif pattern == "trend":
            data = np.sin(t) + 0.1 * t
        elif pattern == "seasonal":
            data = np.sin(t) + 0.5 * np.sin(3 * t)
        elif pattern == "complex":
            data = np.sin(t) + 0.5 * np.sin(3 * t) + 0.05 * t
        else:
            data = np.sin(t)

        noise = np.random.normal(0, noise_level, n_samples)
        return data + noise
