"""
src/models/__init__.py
Exposes model builder functions for convenient importing.
"""
from .baseline import build_rf_pipeline, build_xgb_pipeline, evaluate_model
from .cnn_1d import build_cnn, train_cnn, save_keras_model, load_keras_model
from .lstm import build_lstm, train_lstm
from .anomaly import (
    build_autoencoder,
    train_autoencoder,
    compute_anomaly_scores,
    flag_anomalies,
)

__all__ = [
    "build_rf_pipeline",
    "build_xgb_pipeline",
    "evaluate_model",
    "build_cnn",
    "train_cnn",
    "save_keras_model",
    "load_keras_model",
    "build_lstm",
    "train_lstm",
    "build_autoencoder",
    "train_autoencoder",
    "compute_anomaly_scores",
    "flag_anomalies",
]
