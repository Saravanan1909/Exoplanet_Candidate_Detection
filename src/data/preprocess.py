"""
src/data/preprocess.py

Preprocessing utilities for both tabular Kepler data and TESS light curve arrays:
  - Cleaning and imputation
  - Feature scaling (StandardScaler)
  - Stratified train/test splitting
  - Light curve normalisation, sigma-clipping, padding
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── Kepler Tabular Columns ──────────────────────────────────────────────────────
# Numeric feature columns used for ML modelling (excludes IDs and error cols)
KEPLER_NUMERIC_FEATURES = [
    "koi_period",
    "koi_time0bk",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "ra",
    "dec",
    "koi_kepmag",
]


# ── Kepler Tabular Preprocessing ───────────────────────────────────────────────

def clean_kepler(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    variance_threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Clean a raw Kepler KOI DataFrame.

    Steps:
      1. Restrict to numeric feature columns
      2. Drop columns with zero variance
      3. Remove rows where > 50% of features are NaN
      4. Impute remaining NaN with column median

    Parameters
    ----------
    df : pd.DataFrame
        Raw loaded Kepler DataFrame (from loader.load_kepler_koi).
    feature_cols : list, optional
        Numeric columns to keep. Defaults to KEPLER_NUMERIC_FEATURES.
    variance_threshold : float
        Drop columns with variance <= this value.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with only the numeric feature columns + 'label'.
    """
    if feature_cols is None:
        feature_cols = KEPLER_NUMERIC_FEATURES

    # Keep only available feature cols + label + ID columns (needed for merging)
    available = [c for c in feature_cols if c in df.columns]
    # kepid, kepoi_name, kepler_name are pass-through IDs — never drop them
    id_cols = [c for c in ["kepid", "kepoi_name", "kepler_name"]
               if c in df.columns and c not in available]
    cols_to_keep = id_cols + available + (["label"] if "label" in df.columns else [])
    df = df[cols_to_keep].copy()

    logger.info(f"Starting clean_kepler: {len(df)} rows, {len(available)} feature cols.")

    # Convert all feature cols to numeric, coerce errors to NaN
    for col in available:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop columns with zero (or near-zero) variance
    variances = df[available].var()
    low_var_cols = variances[variances <= variance_threshold].index.tolist()
    if low_var_cols:
        logger.info(f"Dropping low-variance columns: {low_var_cols}")
        df.drop(columns=low_var_cols, inplace=True)
        available = [c for c in available if c not in low_var_cols]

    # Drop rows where more than 50% of features are NaN
    nan_threshold = len(available) * 0.5
    before = len(df)
    df.dropna(thresh=int(nan_threshold), subset=available, inplace=True)
    logger.info(f"Dropped {before - len(df)} rows with >50% NaN features.")

    # Median imputation for remaining NaN
    imputer = SimpleImputer(strategy="median")
    df[available] = imputer.fit_transform(df[available])

    logger.info(f"clean_kepler done: {len(df)} rows remaining, 0 NaN values.")
    return df


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on X_train and transform both X_train and X_test.

    Parameters
    ----------
    X_train : np.ndarray  shape (n_train, n_features)
    X_test  : np.ndarray  shape (n_test, n_features)

    Returns
    -------
    X_train_scaled, X_test_scaled, fitted_scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logger.info(
        f"Scaling done. Train mean≈0: {np.abs(X_train_scaled.mean(axis=0)).max():.4f}"
    )
    return X_train_scaled, X_test_scaled, scaler


def train_test_split_stratified(
    df: pd.DataFrame,
    target: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    feature_cols: Optional[List[str]] = None,
) -> Tuple:
    """
    Stratified train / validation / test split for the Kepler dataset.

    Parameters
    ----------
    df : pd.DataFrame  Cleaned Kepler DataFrame.
    target : str  Name of the label column.
    test_size : float  Fraction of data for test set.
    val_size : float  Fraction of *training* data for validation set.
    random_state : int  Random seed.
    feature_cols : list, optional  Feature columns to use; defaults to KEPLER_NUMERIC_FEATURES.

    Returns
    -------
    (X_train, X_val, X_test, y_train, y_val, y_test)  — all numpy arrays
    """
    if feature_cols is None:
        feature_cols = [c for c in KEPLER_NUMERIC_FEATURES if c in df.columns]

    X = df[feature_cols].values
    y = df[target].values

    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size / (1 - test_size),
        stratify=y_trainval,
        random_state=random_state,
    )

    logger.info(
        f"Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Light Curve Preprocessing ──────────────────────────────────────────────────

def normalize_lightcurve(flux: np.ndarray, sigma_clip_threshold: float = 5.0) -> np.ndarray:
    """
    Normalise a raw flux array:
      1. Replace infinities with NaN
      2. Sigma-clip outliers (replace with NaN)
      3. Median-normalise (divide by median so baseline ≈ 1.0)
      4. Linear interpolate NaN values

    Parameters
    ----------
    flux : np.ndarray  Raw flux values (may contain NaN/inf).
    sigma_clip_threshold : float  Number of standard deviations for clipping.

    Returns
    -------
    np.ndarray  Normalised flux, no NaN or inf values.
    """
    flux = flux.copy().astype(np.float64)

    # Replace inf
    flux[~np.isfinite(flux)] = np.nan

    # Sigma clipping
    valid = flux[~np.isnan(flux)]
    if len(valid) > 0:
        mu, sigma = np.nanmedian(flux), np.nanstd(flux)
        outlier_mask = np.abs(flux - mu) > sigma_clip_threshold * sigma
        flux[outlier_mask] = np.nan

    # Median normalisation
    median_val = np.nanmedian(flux)
    if median_val != 0 and not np.isnan(median_val):
        flux /= median_val
    else:
        logger.warning("Median is zero or NaN — skipping normalisation.")

    # Interpolate NaN (linear)
    nan_mask = np.isnan(flux)
    if nan_mask.any():
        idx = np.arange(len(flux))
        flux[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], flux[~nan_mask])

    return flux


def pad_or_truncate(flux: np.ndarray, length: int = 2000) -> np.ndarray:
    """
    Ensure a flux array has exactly `length` time steps.
      - If shorter: pad with the array's mean value (edge-padding alternative).
      - If longer: take the centre slice of size `length`.

    Parameters
    ----------
    flux : np.ndarray  1D flux array.
    length : int  Target number of time steps (default 2000).

    Returns
    -------
    np.ndarray  Shape (length,)
    """
    current_len = len(flux)
    if current_len == length:
        return flux.copy()

    elif current_len < length:
        pad_width = length - current_len
        pad_value = np.nanmean(flux)
        flux_padded = np.pad(
            flux,
            (pad_width // 2, pad_width - pad_width // 2),
            mode="constant",
            constant_values=pad_value,
        )
        return flux_padded

    else:
        # Centre slice
        start = (current_len - length) // 2
        return flux[start : start + length].copy()


def prepare_lightcurve_dataset(
    flux_arrays: List[np.ndarray],
    labels: Optional[List[int]] = None,
    length: int = 2000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Process a list of raw flux arrays into a model-ready numpy dataset.

    Parameters
    ----------
    flux_arrays : list of np.ndarray  Raw or partially preprocessed flux arrays.
    labels : list of int, optional  Binary labels (1=transit, 0=no transit).
    length : int  Fixed sequence length for CNN/LSTM input.

    Returns
    -------
    (X, y) where X has shape (N, length, 1) for Keras Conv1D/LSTM input.
    y is None if labels not provided.
    """
    processed = []
    for i, flux in enumerate(flux_arrays):
        try:
            norm = normalize_lightcurve(flux)
            fixed = pad_or_truncate(norm, length=length)
            processed.append(fixed)
        except Exception as e:
            logger.warning(f"Skipping flux array {i}: {e}")
            processed.append(np.ones(length))  # safe fallback

    X = np.array(processed, dtype=np.float32)[..., np.newaxis]  # (N, L, 1)
    y = np.array(labels, dtype=np.int32) if labels is not None else None
    logger.info(f"Prepared dataset: X.shape={X.shape}, labels={'yes' if y is not None else 'no'}")
    return X, y
