"""Visualization utilities."""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
from pathlib import Path

from .trainer import TrainingHistory


def plot_training_history(
    history: TrainingHistory,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot training history."""
    fig, ax = plt.subplots(figsize=(10, 4))

    epochs = range(1, len(history.train_loss) + 1)
    ax.plot(epochs, history.train_loss, 'b-', label='Train Loss')
    ax.plot(epochs, history.val_loss, 'r-', label='Validation Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('Training and Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    return fig


def plot_predictions(
    targets: np.ndarray,
    predictions: np.ndarray,
    title: str = "Predictions vs Actual",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot predictions against actual values."""
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(targets, 'b-', label='Actual', alpha=0.7)
    ax.plot(predictions, 'r-', label='Predicted', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    return fig


def plot_forecast(
    historical: np.ndarray,
    forecast: np.ndarray,
    title: str = "Time Series Forecast",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot historical data with forecast."""
    fig, ax = plt.subplots(figsize=(12, 4))

    hist_x = range(len(historical))
    forecast_x = range(len(historical), len(historical) + len(forecast))

    ax.plot(hist_x, historical, 'b-', label='Historical')
    ax.plot(forecast_x, forecast, 'r-', label='Forecast', linewidth=2)
    ax.axvline(x=len(historical) - 1, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    return fig


def plot_residuals(
    targets: np.ndarray,
    predictions: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot prediction residuals."""
    residuals = targets - predictions

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Residuals over time
    axes[0].plot(residuals, 'g-', alpha=0.7)
    axes[0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[0].set_xlabel('Time Step')
    axes[0].set_ylabel('Residual')
    axes[0].set_title('Residuals Over Time')
    axes[0].grid(True, alpha=0.3)

    # Histogram
    axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Residual')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    return fig
