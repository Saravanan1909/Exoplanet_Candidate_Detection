"""
src/models/lstm.py

LSTM-based neural network for sequential modelling of light curve time-series.

Architecture (default):
    Input(L, 1)
    → LSTM(128, return_sequences=True) + Dropout(0.3)
    → LSTM(64) + Dropout(0.3)
    → Dense(32, relu)
    → Dense(1, sigmoid)

Input shape:  (batch, sequence_length, 1)
Output shape: (batch, 1) — transit probability ∈ [0, 1]
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def build_lstm(
    input_length: int = 2000,
    lstm_units: List[int] = None,
    dropout_rate: float = 0.3,
    dense_units: int = 32,
    learning_rate: float = 1e-3,
    bidirectional: bool = False,
) -> "keras.Model":
    """
    Build and compile an LSTM model for binary light curve classification.

    Parameters
    ----------
    input_length : int  Number of time steps (default 2000).
    lstm_units : list  Units in each LSTM layer (default [128, 64]).
    dropout_rate : float  Recurrent + standard dropout rate.
    dense_units : int  Units in Dense layer before output.
    learning_rate : float  Adam learning rate.
    bidirectional : bool  Wrap LSTM layers in Bidirectional wrappers.

    Returns
    -------
    keras.Model  Compiled model.
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        raise ImportError("TensorFlow is not installed. Run: pip install tensorflow")

    if lstm_units is None:
        lstm_units = [128, 64]

    inputs = keras.Input(shape=(input_length, 1), name="lightcurve_input")
    x = inputs

    # ── LSTM Layers ────────────────────────────────────────────────────────────
    for i, units in enumerate(lstm_units):
        is_last = (i == len(lstm_units) - 1)
        return_seq = not is_last  # only last layer does NOT return sequences

        lstm_layer = layers.LSTM(
            units=units,
            return_sequences=return_seq,
            dropout=dropout_rate,
            recurrent_dropout=0.0,  # set 0 for GPU compatibility
            name=f"lstm_{i+1}",
        )

        if bidirectional:
            x = layers.Bidirectional(lstm_layer, name=f"bilstm_{i+1}")(x)
        else:
            x = lstm_layer(x)

        x = layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)

    # ── Dense Head ─────────────────────────────────────────────────────────────
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs, outputs, name="ExoplanetLSTM")

    # ── Compile ────────────────────────────────────────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    logger.info(
        f"Built LSTM — input_length={input_length}, "
        f"units={lstm_units}, bidirectional={bidirectional}, "
        f"params={model.count_params():,}"
    )
    return model


def train_lstm(
    model: "keras.Model",
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
    model_save_path: Optional[str] = None,
    class_weight: Optional[Dict[int, float]] = None,
) -> "keras.callbacks.History":
    """
    Train the LSTM model with EarlyStopping and ReduceLROnPlateau.

    Note: batch_size default is 32 (smaller than CNN) because LSTM is
    more memory-intensive on long sequences.

    Parameters
    ----------
    model : compiled keras.Model
    X_train, y_train : training arrays, X shape (N, L, 1)
    X_val, y_val : validation arrays
    epochs : int  Max training epochs.
    batch_size : int  Mini-batch size.
    patience : int  EarlyStopping patience.
    model_save_path : str, optional  Save best checkpoint here.
    class_weight : dict, optional  Class imbalance weights.

    Returns
    -------
    keras.callbacks.History
    """
    try:
        from tensorflow import keras
    except ImportError:
        raise ImportError("TensorFlow is not installed.")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=patience,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    if model_save_path:
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor="val_auc",
                save_best_only=True,
                mode="max",
                verbose=1,
            )
        )

    logger.info(
        f"Training LSTM: epochs={epochs}, batch_size={batch_size}, "
        f"train={len(X_train)}, val={len(X_val)}"
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    best_val_auc = max(history.history.get("val_auc", [0.0]))
    logger.info(f"LSTM training complete. Best val_auc = {best_val_auc:.4f}")
    return history


def compare_histories(
    cnn_history: "keras.callbacks.History",
    lstm_history: "keras.callbacks.History",
) -> dict:
    """
    Compare CNN vs LSTM training histories.

    Returns a dictionary of peak metrics for side-by-side comparison
    (used in notebook 05).

    Parameters
    ----------
    cnn_history : CNN training history
    lstm_history : LSTM training history

    Returns
    -------
    dict with best val_auc, val_accuracy, val_loss for both models.
    """
    def _peak(h, metric):
        vals = h.history.get(metric, [])
        if not vals:
            return float("nan")
        return max(vals) if "auc" in metric or "accuracy" in metric else min(vals)

    comparison = {
        "CNN": {
            "best_val_auc": _peak(cnn_history, "val_auc"),
            "best_val_accuracy": _peak(cnn_history, "val_accuracy"),
            "best_val_loss": _peak(cnn_history, "val_loss"),
            "epochs_trained": len(cnn_history.history.get("loss", [])),
        },
        "LSTM": {
            "best_val_auc": _peak(lstm_history, "val_auc"),
            "best_val_accuracy": _peak(lstm_history, "val_accuracy"),
            "best_val_loss": _peak(lstm_history, "val_loss"),
            "epochs_trained": len(lstm_history.history.get("loss", [])),
        },
    }
    return comparison
