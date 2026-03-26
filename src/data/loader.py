"""
src/data/loader.py

Handles loading of raw datasets:
  - Kepler KOI cumulative table (CSV from kagglehub)
  - NASA Exoplanet Archive (CSV from astroquery or local)
  - TESS FITS light curve files (via astropy)
  - Catalog merging for ground-truth labelling
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from astropy.io import fits

logger = logging.getLogger(__name__)

# ── Column Mapping ─────────────────────────────────────────────────────────────
# Core Kepler KOI feature columns used throughout the project
KEPLER_FEATURE_COLS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",         # Orbital period (days)
    "koi_period_err1",
    "koi_period_err2",
    "koi_time0bk",        # Transit epoch (BJD - 2454833.0)
    "koi_time0bk_err1",
    "koi_time0bk_err2",
    "koi_impact",         # Impact parameter
    "koi_duration",       # Transit duration (hours)
    "koi_duration_err1",
    "koi_duration_err2",
    "koi_depth",          # Transit depth (ppm)
    "koi_depth_err1",
    "koi_depth_err2",
    "koi_prad",           # Planet radius (Earth radii)
    "koi_prad_err1",
    "koi_prad_err2",
    "koi_teq",            # Equilibrium temperature (K)
    "koi_insol",          # Insolation flux (Earth flux)
    "koi_model_snr",      # Transit model SNR
    "koi_tce_plnt_num",   # TCE planet number
    "koi_steff",          # Stellar effective temperature (K)
    "koi_steff_err1",
    "koi_steff_err2",
    "koi_slogg",          # Stellar surface gravity log g
    "koi_slogg_err1",
    "koi_slogg_err2",
    "koi_srad",           # Stellar radius (solar radii)
    "koi_srad_err1",
    "koi_srad_err2",
    "ra",                 # Right Ascension (deg)
    "dec",                # Declination (deg)
    "koi_kepmag",         # Kepler band magnitude
]

# Binary label mapping for classification target
DISPOSITION_MAP = {
    "CONFIRMED": 1,
    "CANDIDATE": 1,
    "FALSE POSITIVE": 0,
    "FALSE_POSITIVE": 0,
}


def load_kepler_koi(
    path: str,
    label_col: str = "koi_disposition",
    drop_ambiguous: bool = True,
) -> pd.DataFrame:
    """
    Load the Kepler Cumulative KOI Table CSV.

    Parameters
    ----------
    path : str
        Path to the raw Kepler KOI CSV file.
    label_col : str
        Column containing the disposition string.
    drop_ambiguous : bool
        If True, drop rows where disposition is not in DISPOSITION_MAP
        (e.g. 'NOT DISPOSITIONED').

    Returns
    -------
    pd.DataFrame
        DataFrame with selected feature columns + binary 'label' column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Kepler KOI file not found: {path}")

    logger.info(f"Loading Kepler KOI table from {path}")
    df = pd.read_csv(path, comment="#", low_memory=False)

    # Select only known feature columns that exist in this CSV
    available_cols = [c for c in KEPLER_FEATURE_COLS if c in df.columns]
    missing_cols = set(KEPLER_FEATURE_COLS) - set(available_cols)
    if missing_cols:
        logger.warning(f"Missing columns in Kepler CSV: {missing_cols}")

    df = df[available_cols].copy()

    # Create binary label
    if label_col in df.columns:
        if drop_ambiguous:
            df = df[df[label_col].isin(DISPOSITION_MAP.keys())].copy()
        df["label"] = df[label_col].map(DISPOSITION_MAP)
    else:
        logger.warning(f"Label column '{label_col}' not found — skipping label creation.")

    logger.info(
        f"Loaded {len(df)} KOI entries. "
        f"Label distribution:\n{df['label'].value_counts().to_string() if 'label' in df.columns else 'N/A'}"
    )
    return df


def load_nasa_archive(path: str) -> pd.DataFrame:
    """
    Load the NASA Exoplanet Archive CSV for confirmed planet ground truth.

    Parameters
    ----------
    path : str
        Path to nasa_exoplanet_archive.csv

    Returns
    -------
    pd.DataFrame
        DataFrame with planet name, host star, orbital params, discovery method.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NASA Archive file not found: {path}")

    logger.info(f"Loading NASA Exoplanet Archive from {path}")
    df = pd.read_csv(path, comment="#", low_memory=False)
    logger.info(f"Loaded {len(df)} confirmed planets from NASA Archive.")
    return df


def load_fits_lightcurve(
    path: str,
    flux_column: str = "PDCSAP_FLUX",
    time_column: str = "TIME",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load time and flux arrays from a TESS or Kepler FITS light curve file.

    Parameters
    ----------
    path : str
        Path to a .fits light curve file.
    flux_column : str
        FITS binary table column name for flux (default: PDCSAP_FLUX for TESS).
    time_column : str
        FITS binary table column name for time (default: TIME).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (time, flux) arrays with NaN values preserved.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FITS file not found: {path}")

    logger.info(f"Loading FITS light curve from {path}")
    with fits.open(path) as hdul:
        # TESS and Kepler light curves store data in extension 1
        data = hdul[1].data
        cols = [c.name for c in hdul[1].columns]

        if time_column not in cols:
            raise KeyError(f"Time column '{time_column}' not found in FITS. Available: {cols}")
        if flux_column not in cols:
            # Try fallback columns
            for fallback in ["SAP_FLUX", "FLUX"]:
                if fallback in cols:
                    logger.warning(f"Column '{flux_column}' not found, using '{fallback}'.")
                    flux_column = fallback
                    break
            else:
                raise KeyError(f"Flux column '{flux_column}' not found in FITS. Available: {cols}")

        time = np.array(data[time_column], dtype=np.float64)
        flux = np.array(data[flux_column], dtype=np.float64)

    logger.info(f"Light curve loaded: {len(time)} cadences.")
    return time, flux


def merge_catalogs(
    kepler_df: pd.DataFrame,
    nasa_df: pd.DataFrame,
    kepler_key: str = "kepler_name",
    nasa_key: str = "pl_name",
    how: str = "left",
) -> pd.DataFrame:
    """
    Merge the Kepler KOI table with the NASA Exoplanet Archive on a shared key.

    The recommended join is ``kepler_name`` (Kepler CSV) ↔ ``pl_name``
    (NASA Exoplanet Archive), because the NASA archive does **not** contain
    a ``kepid`` column.  Both columns contain the canonical planet name,
    e.g. ``"Kepler-22 b"``.

    Parameters
    ----------
    kepler_df : pd.DataFrame
        Kepler KOI DataFrame (from load_kepler_koi).
    nasa_df : pd.DataFrame
        NASA Archive DataFrame (from load_nasa_archive).
    kepler_key : str
        Join key in kepler_df (default ``'kepler_name'``).
    nasa_key : str
        Join key in nasa_df (default ``'pl_name'``).
    how : str
        Merge type: ``'left'``, ``'inner'``, or ``'outer'``.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with a ``'confirmed_by_nasa'`` boolean column.

    Raises
    ------
    KeyError
        If ``kepler_key`` is not present in ``kepler_df``.
    """
    logger.info(f"Merging Kepler KOI with NASA Archive on '{kepler_key}' ↔ '{nasa_key}'.")

    kepler_df = kepler_df.copy()
    nasa_df = nasa_df.copy()

    # --- Validate kepler_key ------------------------------------------------
    if kepler_key not in kepler_df.columns:
        available = ", ".join(kepler_df.columns.tolist())
        raise KeyError(
            f"Column '{kepler_key}' not found in Kepler DataFrame.\n"
            f"Available columns: {available}\n"
            f"Tip: use kepler_key='kepler_name' (matches NASA's 'pl_name')."
        )

    # Normalise join key types
    kepler_df[kepler_key] = kepler_df[kepler_key].astype(str).str.strip()

    if nasa_key in nasa_df.columns:
        nasa_df[nasa_key] = nasa_df[nasa_key].astype(str).str.strip()
        confirmed_ids = set(nasa_df[nasa_key].unique())
        nasa_subset = nasa_df[[nasa_key]].drop_duplicates()
    else:
        logger.warning(
            f"NASA key '{nasa_key}' not found in NASA DataFrame. "
            f"Available columns (first 20): {nasa_df.columns[:20].tolist()}\n"
            f"'confirmed_by_nasa' will be all False."
        )
        confirmed_ids = set()
        nasa_subset = pd.DataFrame(columns=[nasa_key])

    merged = kepler_df.merge(
        nasa_subset,
        left_on=kepler_key,
        right_on=nasa_key,
        how=how,
        suffixes=("", "_nasa"),
    )

    merged["confirmed_by_nasa"] = merged[kepler_key].isin(confirmed_ids)

    logger.info(
        f"Merged catalog: {len(merged)} rows. "
        f"NASA-confirmed: {merged['confirmed_by_nasa'].sum()}"
    )
    return merged

