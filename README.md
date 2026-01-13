# LSTM Time Series Forecaster

PyTorch implementation of LSTM networks for time series forecasting.

## Features

- **Multiple Architectures**: LSTM, GRU, and Seq2Seq encoder-decoder
- **Flexible Configuration**: Configurable layers, hidden size, dropout
- **Data Preprocessing**: Automatic scaling with inverse transform
- **Training Utilities**: Early stopping, learning rate scheduling, gradient clipping
- **Forecasting**: Single-step and multi-step autoregressive prediction
- **Visualization**: Training curves, predictions, forecasts, residual analysis

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from lstm_forecaster import LSTMForecaster, ModelConfig, Trainer, DataManager

# Configure model
config = ModelConfig(
    hidden_size=64,
    num_layers=2,
    dropout=0.2
)

# Create model
model = LSTMForecaster(config)

# Prepare data
data_manager = DataManager()
train_loader, val_loader, test_loader = data_manager.prepare_data(your_time_series)

# Train
trainer = Trainer(model)
history = trainer.train(train_loader, val_loader)

# Evaluate
results = trainer.evaluate(test_loader)
print(f"RMSE: {results['rmse']:.4f}")

# Forecast future values
forecast = trainer.forecast(last_sequence, steps=30)
```

## Run Demo

```bash
python main.py
```

Trains on synthetic data and generates forecasts.

## Project Structure

```
lstm_forecaster/
├── config.py      # Configuration dataclasses
├── models.py      # LSTM, GRU, Seq2Seq architectures
├── data.py        # Data loading and preprocessing
├── trainer.py     # Training and evaluation
└── visualize.py   # Plotting functions
```

## Model Architectures

### LSTMForecaster
Standard LSTM with configurable depth and hidden size.

### GRUForecaster
GRU alternative (faster training, similar performance).

### Seq2SeqForecaster
Encoder-decoder architecture for multi-step forecasting.

## License

MIT
