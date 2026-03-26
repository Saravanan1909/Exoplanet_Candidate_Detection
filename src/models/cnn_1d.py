"""
src/models/cnn_1d.py

1D Convolutional Neural Network for transit detection on TESS/Kepler light curves.

Architecture (default):
    Input(L, 1)
    → Conv1D(64, 7, relu) + BatchNorm + MaxPool(2)
    → Conv1D(128, 5, relu) + BatchNorm + MaxPool(2)
    → Conv1D(256, 3, relu) + BatchNorm + GlobalAvgPool
    → Dense(128, relu) + Dropout(0.3)
    → Dense(1, sigmoid)

Input shape:  (batch, sequence_length, 1)
Output shape: (batch, 1) — transit probability ∈ [0, 1]
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def build_cnn(
    input_length: int = 2000,
    filters: List[int] = None,
    kernel_sizes: List[int] = None,
    dense_units: int = 128,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    use_batch_norm: bool = True,
) -> "keras.Model":
    """
    Build and compile a 1D CNN for binary light curve classification.

    Parameters
    ----------
    input_length : int  Number of time steps (default 2000).
    filters : list  Conv1D filter counts per layer (default [64, 128, 256]).
    kernel_sizes : list  Kernel sizes per layer (default [7, 5, 3]).
    dense_units : int  Units in the penultimate Dense layer.
    dropout_rate : float  Dropout applied after Dense layer.
    learning_rate : float  Adam learning rate.
    use_batch_norm : bool  Add BatchNorm after each Conv block.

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

    if filters is None:
        filters = [64, 128, 256]
    if kernel_sizes is None:
        kernel_sizes = [7, 5, 3]

    if len(filters) != len(kernel_sizes):
        raise ValueError("filters and kernel_sizes must have the same length.")

    inputs = keras.Input(shape=(input_length, 1), name="lightcurve_input")
    x = inputs

    # ── Convolutional Blocks ───────────────────────────────────────────────────
    for i, (f, k) in enumerate(zip(filters, kernel_sizes)):
        x = layers.Conv1D(
            filters=f,
            kernel_size=k,
            padding="same",
            activation="relu",
            name=f"conv_{i+1}",
        )(x)
        if use_batch_norm:
            x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        # Use MaxPool on all but the last conv block
        if i < len(filters) - 1:
            x = layers.MaxPooling1D(pool_size=2, name=f"pool_{i+1}")(x)

    # ── Global Average Pooling (replaces Flatten — more robust to length variation) ──
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)

    # ── Dense Head ─────────────────────────────────────────────────────────────
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs, outputs, name="ExoplanetCNN1D")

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

    logger.info(f"Built CNN1D — input_length={input_length}, filters={filters}, params={model.count_params():,}")
    return model


def train_cnn(
    model: "keras.Model",
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
    patience: int = 10,
    model_save_path: Optional[str] = None,
    class_weight: Optional[Dict[int, float]] = None,
) -> "keras.callbacks.History":
    """
    Train the 1D CNN with EarlyStopping and ReduceLROnPlateau callbacks.

    Parameters
    ----------
    model : compiled keras.Model
    X_train, y_train : training data — X shape (N, L, 1)
    X_val, y_val : validation data
    epochs : int  Maximum training epochs.
    batch_size : int  Mini-batch size.
    patience : int  EarlyStopping patience (epochs without improvement).
    model_save_path : str, optional  If provided, save best weights here.
    class_weight : dict, optional  e.g. {0: 1.0, 1: 3.0} for imbalance.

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
        f"Training CNN1D: epochs={epochs}, batch_size={batch_size}, "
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
    logger.info(f"Training complete. Best val_auc = {best_val_auc:.4f}")
    return history


def predict_proba_cnn(
    model: "keras.Model",
    X: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """
    Return transit probability scores for an array of light curves.

    Parameters
    ----------
    model : trained keras.Model
    X : np.ndarray  Shape (N, L, 1)
    batch_size : int  Inference batch size.

    Returns
    -------
    np.ndarray  Shape (N,) — probabilities ∈ [0, 1]
    """
    probs = model.predict(X, batch_size=batch_size, verbose=0).squeeze()
    return probs


def save_keras_model(model: "keras.Model", path: str) -> None:
    """Save a Keras model in the native .keras format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    logger.info(f"Keras model saved to {path}")


def load_keras_model(path: str) -> "keras.Model":
    """Load a Keras model from disk."""
    try:
        from tensorflow import keras
    except ImportError:
        raise ImportError("TensorFlow is not installed.")
    if not Path(path).exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = keras.models.load_model(path)
    logger.info(f"Keras model loaded from {path}")
    return model


def get_intermediate_features(
    model: "keras.Model",
    X: np.ndarray,
    layer_name: str = "global_avg_pool",
) -> np.ndarray:
    """
    Extract intermediate feature representations (embeddings) from the CNN.
    Useful for transfer learning and visualisation (e.g. t-SNE).

    Parameters
    ----------
    model : trained keras.Model
    X : np.ndarray  Input light curves, shape (N, L, 1).
    layer_name : str  Name of the layer whose output to return.

    Returns
    -------
    np.ndarray  Shape (N, feature_dim)
    """
    try:
        from tensorflow import keras
    except ImportError:
        raise ImportError("TensorFlow is not installed.")

    feature_extractor = keras.Model(
        inputs=model.input,
        outputs=model.get_layer(layer_name).output,
        name="feature_extractor",
    )
    return feature_extractor.predict(X, verbose=0)
