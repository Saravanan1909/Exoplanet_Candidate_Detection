"""
src/models/anomaly.py

Autoencoder-based unsupervised anomaly detection for light curves.

Architecture:
    Encoder:
        Input(L, 1)
        → Conv1D(32, 7, relu) + MaxPool(2)
        → Conv1D(16, 5, relu) + MaxPool(2)
        → Flatten → Dense(latent_dim)

    Decoder:
        Dense(latent_dim) → Dense(L//4 * 16)
        → Reshape(L//4, 16)
        → Conv1DTranspose(16, 5, relu) + UpSampling(2)
        → Conv1DTranspose(32, 7, relu) + UpSampling(2)
        → Conv1D(1, 3, sigmoid)  [reconstruction]

Anomaly score = MSE(input, reconstruction)
High score → likely anomaly (stellar flare, eclipsing binary, artifact)
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def build_autoencoder(
    input_length: int = 2000,
    latent_dim: int = 64,
    encoder_filters: Tuple[int, int] = (32, 16),
    kernel_sizes: Tuple[int, int] = (7, 5),
    learning_rate: float = 1e-3,
) -> Tuple["keras.Model", "keras.Model"]:
    """
    Build a convolutional autoencoder for reconstruction-based anomaly detection.

    Parameters
    ----------
    input_length : int  Time steps in the flux array (default 2000).
    latent_dim : int  Size of the bottleneck embedding space.
    encoder_filters : tuple  Conv1D filters for encoder layers.
    kernel_sizes : tuple  Kernel sizes for encoder layers.
    learning_rate : float  Adam optimiser LR.

    Returns
    -------
    (autoencoder, encoder)
        autoencoder : full model (input → reconstruction)
        encoder : bottleneck model (input → latent vector)
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        raise ImportError("TensorFlow is not installed. Run: pip install tensorflow")

    # ── Encoder ────────────────────────────────────────────────────────────────
    encoder_inputs = keras.Input(shape=(input_length, 1), name="encoder_input")
    x = encoder_inputs

    for i, (f, k) in enumerate(zip(encoder_filters, kernel_sizes)):
        x = layers.Conv1D(f, k, activation="relu", padding="same", name=f"enc_conv_{i+1}")(x)
        x = layers.MaxPooling1D(pool_size=2, name=f"enc_pool_{i+1}")(x)

    # After 2 MaxPool(2), length is input_length // 4
    compressed_length = input_length // (2 ** len(encoder_filters))
    compressed_filters = encoder_filters[-1]

    x = layers.Flatten(name="flatten")(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(x)

    encoder = keras.Model(encoder_inputs, latent, name="Encoder")

    # ── Decoder ────────────────────────────────────────────────────────────────
    decoder_inputs = keras.Input(shape=(latent_dim,), name="decoder_input")
    x = layers.Dense(
        compressed_length * compressed_filters,
        activation="relu",
        name="dec_dense",
    )(decoder_inputs)
    x = layers.Reshape((compressed_length, compressed_filters), name="reshape")(x)

    # Mirror the encoder: Conv1DTranspose + UpSampling
    dec_filters = list(reversed(encoder_filters))
    dec_kernels = list(reversed(kernel_sizes))

    for i, (f, k) in enumerate(zip(dec_filters, dec_kernels)):
        x = layers.UpSampling1D(size=2, name=f"dec_upsample_{i+1}")(x)
        x = layers.Conv1D(f, k, activation="relu", padding="same", name=f"dec_conv_{i+1}")(x)

    # Final reconstruction layer
    x = layers.Conv1D(1, 3, activation="sigmoid", padding="same", name="reconstruction")(x)

    # Trim or pad to exact input_length in case of rounding
    x = layers.Lambda(
        lambda t: t[:, :input_length, :],
        name="trim_output",
    )(x)

    decoder = keras.Model(decoder_inputs, x, name="Decoder")

    # ── Full Autoencoder ───────────────────────────────────────────────────────
    ae_input = keras.Input(shape=(input_length, 1), name="ae_input")
    encoded = encoder(ae_input)
    reconstructed = decoder(encoded)

    autoencoder = keras.Model(ae_input, reconstructed, name="Autoencoder")
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )

    logger.info(
        f"Built Autoencoder — input_length={input_length}, latent_dim={latent_dim}, "
        f"params={autoencoder.count_params():,}"
    )
    return autoencoder, encoder


def train_autoencoder(
    model: "keras.Model",
    X_clean: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
    validation_split: float = 0.1,
    patience: int = 10,
    model_save_path: Optional[str] = None,
) -> "keras.callbacks.History":
    """
    Train the autoencoder on clean (non-anomalous) light curves.

    The model learns to reconstruct normal light curves well.
    High reconstruction error on unseen data = anomaly.

    Parameters
    ----------
    model : compiled autoencoder keras.Model
    X_clean : np.ndarray  Shape (N, L, 1) — only normal/clean light curves.
    epochs : int  Maximum training epochs.
    batch_size : int  Mini-batch size.
    validation_split : float  Fraction of X_clean used for validation.
    patience : int  EarlyStopping patience.
    model_save_path : str, optional  Path to save best model.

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
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    if model_save_path:
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            )
        )

    logger.info(
        f"Training Autoencoder on {len(X_clean)} clean samples, "
        f"epochs={epochs}, batch_size={batch_size}"
    )

    # Autoencoder trains input = output (self-supervised)
    history = model.fit(
        X_clean, X_clean,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1,
    )

    best_val_loss = min(history.history.get("val_loss", [float("inf")]))
    logger.info(f"Autoencoder training complete. Best val_loss = {best_val_loss:.6f}")
    return history


def compute_anomaly_scores(
    model: "keras.Model",
    X: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """
    Compute per-sample reconstruction error (MSE) as anomaly scores.

    Parameters
    ----------
    model : trained autoencoder keras.Model
    X : np.ndarray  Shape (N, L, 1) — light curves to score.
    batch_size : int  Inference batch size.

    Returns
    -------
    np.ndarray  Shape (N,) — MSE reconstruction error per sample.
                Higher = more anomalous.
    """
    X_reconstructed = model.predict(X, batch_size=batch_size, verbose=0)

    # MSE per sample (average over time steps and channels)
    scores = np.mean((X - X_reconstructed) ** 2, axis=(1, 2))
    logger.info(
        f"Anomaly scores — min={scores.min():.6f}, "
        f"max={scores.max():.6f}, mean={scores.mean():.6f}"
    )
    return scores


def flag_anomalies(
    scores: np.ndarray,
    threshold_percentile: float = 95.0,
    threshold_absolute: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Flag observations as anomalous based on reconstruction error.

    Parameters
    ----------
    scores : np.ndarray  Per-sample MSE scores.
    threshold_percentile : float  Mark as anomaly if score > this percentile.
        Default 95 = top 5% are flagged.
    threshold_absolute : float, optional  If provided, use this fixed threshold
        instead of percentile-based.

    Returns
    -------
    (anomaly_flags: np.ndarray[bool], threshold_used: float)
    """
    if threshold_absolute is not None:
        threshold = threshold_absolute
    else:
        threshold = float(np.percentile(scores, threshold_percentile))

    flags = scores > threshold
    n_anomalies = flags.sum()

    logger.info(
        f"Anomaly flagging: threshold={threshold:.6f} "
        f"({threshold_percentile}th percentile), "
        f"{n_anomalies}/{len(scores)} flagged ({100*n_anomalies/len(scores):.1f}%)"
    )
    return flags, threshold


def get_worst_reconstructions(
    X: np.ndarray,
    X_reconstructed: np.ndarray,
    scores: np.ndarray,
    n: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the N samples with the highest reconstruction error.

    Returns
    -------
    (X_worst, X_recon_worst, indices) — for visualisation in notebooks.
    """
    top_indices = np.argsort(scores)[-n:][::-1]
    return X[top_indices], X_reconstructed[top_indices], top_indices
