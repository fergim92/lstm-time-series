"""Entry point for LSTM Time Series Forecaster demo."""

import torch
import numpy as np
from lstm_forecaster import (
    LSTMForecaster,
    ModelConfig,
    TrainingConfig,
    DataConfig,
    DataManager,
    Trainer,
    plot_training_history,
    plot_predictions,
    plot_forecast
)


def run_demo():
    """Run LSTM forecaster demo on synthetic data."""
    print("=" * 60)
    print("LSTM TIME SERIES FORECASTER - DEMO")
    print("=" * 60)

    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    # Configuration
    model_config = ModelConfig(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        output_size=1,
        dropout=0.2
    )

    training_config = TrainingConfig(
        batch_size=32,
        epochs=50,
        learning_rate=0.001,
        early_stopping_patience=10
    )

    data_config = DataConfig(
        sequence_length=30,
        forecast_horizon=1
    )

    print(f"\nModel Configuration:")
    print(f"  Hidden size: {model_config.hidden_size}")
    print(f"  Num layers: {model_config.num_layers}")
    print(f"  Dropout: {model_config.dropout}")

    # Generate synthetic data
    print("\n" + "-" * 60)
    print("Generating synthetic time series data...")
    data_manager = DataManager(data_config)

    data = data_manager.generate_synthetic_data(
        n_samples=2000,
        noise_level=0.1,
        pattern="complex"
    )
    print(f"  Generated {len(data)} samples")

    # Prepare data loaders
    print("\nPreparing data loaders...")
    train_loader, val_loader, test_loader = data_manager.prepare_data(data)
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Create model
    print("\n" + "-" * 60)
    print("Creating LSTM model...")
    model = LSTMForecaster(model_config)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Train
    print("\n" + "-" * 60)
    print("Training model...")
    trainer = Trainer(model, training_config)
    history = trainer.train(train_loader, val_loader, save_path="checkpoints/best_model.pt")

    # Evaluate
    print("\n" + "-" * 60)
    print("Evaluating on test set...")
    results = trainer.evaluate(test_loader)

    print(f"\nTest Results:")
    print(f"  MSE: {results['mse']:.6f}")
    print(f"  RMSE: {results['rmse']:.6f}")
    print(f"  MAE: {results['mae']:.6f}")

    # Forecast
    print("\n" + "-" * 60)
    print("Generating forecast...")
    last_sequence = torch.FloatTensor(data[-data_config.sequence_length:]).unsqueeze(-1)
    forecast = trainer.forecast(last_sequence, steps=50)
    forecast_unscaled = data_manager.inverse_scale(forecast)
    print(f"  Generated {len(forecast)} future predictions")

    # Save plots
    print("\n" + "-" * 60)
    print("Saving plots...")
    try:
        plot_training_history(history, "outputs/training_history.png")
        print("  Saved: outputs/training_history.png")

        plot_predictions(
            results['targets'][:200],
            results['predictions'][:200],
            save_path="outputs/predictions.png"
        )
        print("  Saved: outputs/predictions.png")

        plot_forecast(
            data_manager.inverse_scale(data[-100:]),
            forecast_unscaled,
            save_path="outputs/forecast.png"
        )
        print("  Saved: outputs/forecast.png")
    except Exception as e:
        print(f"  Could not save plots: {e}")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


def _show_features():
    """Display available features."""
    print("""
FEATURES:

1. LSTM ARCHITECTURES
   - Basic LSTM with configurable layers
   - GRU alternative (faster training)
   - Seq2Seq for multi-step forecasting
   - Bidirectional support

2. DATA HANDLING
   - Automatic train/val/test splitting
   - Standard and MinMax scaling
   - Synthetic data generation for demos
   - Custom dataset support

3. TRAINING
   - Adam optimizer with weight decay
   - Learning rate scheduling
   - Early stopping
   - Gradient clipping

4. FORECASTING
   - Single-step prediction
   - Multi-step autoregressive forecasting
   - Inverse scaling for interpretable results

USAGE:
    from lstm_forecaster import LSTMForecaster, Trainer, DataManager

    model = LSTMForecaster(ModelConfig(hidden_size=128))
    trainer = Trainer(model)

    data_manager = DataManager()
    train_loader, val_loader, test_loader = data_manager.prepare_data(your_data)

    trainer.train(train_loader, val_loader)
    results = trainer.evaluate(test_loader)
    """)


if __name__ == "__main__":
    run_demo()
