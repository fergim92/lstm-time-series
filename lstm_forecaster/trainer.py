"""Training and evaluation utilities."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import time
from pathlib import Path
import numpy as np

from .config import TrainingConfig


@dataclass
class TrainingHistory:
    """Stores training history."""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)


class Trainer:
    """Handles model training and evaluation."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None
    ):
        self.model = model
        self.config = config or TrainingConfig()

        # Setup device
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self.model.to(self.device)

        # Loss and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        # History
        self.history = TrainingHistory()
        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            output, _ = self.model(x)
            loss = self.criterion(output.squeeze(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                output, _ = self.model(x)
                loss = self.criterion(output.squeeze(), y)
                total_loss += loss.item()
                n_batches += 1

        return total_loss / n_batches

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None
    ) -> TrainingHistory:
        """Train the model."""
        print(f"Training on {self.device}")
        print(f"Epochs: {self.config.epochs}")
        print("-" * 50)

        for epoch in range(self.config.epochs):
            start_time = time.time()

            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            self.scheduler.step(val_loss)

            # Record history
            self.history.train_loss.append(train_loss)
            self.history.val_loss.append(val_loss)
            self.history.learning_rates.append(self.optimizer.param_groups[0]['lr'])

            elapsed = time.time() - start_time
            print(f"Epoch {epoch + 1}/{self.config.epochs} ({elapsed:.1f}s) - "
                  f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                if save_path:
                    self.save_model(save_path)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.early_stopping_patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break

        return self.history

    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Evaluate model on test set."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                output, _ = self.model(x)
                loss = self.criterion(output.squeeze(), y)
                total_loss += loss.item()

                all_predictions.extend(output.squeeze().cpu().numpy())
                all_targets.extend(y.cpu().numpy())

        predictions = np.array(all_predictions)
        targets = np.array(all_targets)

        mse = np.mean((predictions - targets) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - targets))

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "predictions": predictions,
            "targets": targets
        }

    def forecast(
        self,
        initial_sequence: torch.Tensor,
        steps: int
    ) -> np.ndarray:
        """Generate multi-step forecast."""
        self.model.eval()
        predictions = []

        current_sequence = initial_sequence.to(self.device)
        if len(current_sequence.shape) == 2:
            current_sequence = current_sequence.unsqueeze(0)

        with torch.no_grad():
            for _ in range(steps):
                output, _ = self.model(current_sequence)
                predictions.append(output.squeeze().cpu().item())

                # Shift sequence and add prediction
                new_val = output.unsqueeze(-1)
                current_sequence = torch.cat([current_sequence[:, 1:, :], new_val], dim=1)

        return np.array(predictions)

    def save_model(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', TrainingHistory())
