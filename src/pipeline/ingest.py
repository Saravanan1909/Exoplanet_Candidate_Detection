"""
src/pipeline/ingest.py

Data ingestion entry point for the production pipeline.
Downloads raw Kepler KOI data and TESS light curves, validates files.
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Default Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_KEPLER_DIR = PROJECT_ROOT / "data" / "raw" / "kepler"
RAW_TESS_DIR = PROJECT_ROOT / "data" / "raw" / "tess"
RAW_JWST_DIR = PROJECT_ROOT / "data" / "raw" / "jwst"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
TESS_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "tess_lightcurves"

# Minimum expected columns in a valid Kepler KOI CSV
REQUIRED_KEPLER_COLUMNS = [
    "kepid", "koi_disposition", "koi_period", "koi_depth", "koi_prad"
]


def download_kepler_koi(
    output_dir: Optional[str] = None,
    dataset_slug: str = "nasa/kepler-exoplanet-search-results",
) -> Path:
    """
    Download the Kepler Cumulative KOI Table from Kaggle via kagglehub.

    Requires Kaggle API credentials (~/.kaggle/kaggle.json).

    Parameters
    ----------
    output_dir : str, optional
        Destination directory. Defaults to data/raw/kepler/.
    dataset_slug : str
        Kaggle dataset identifier.

    Returns
    -------
    Path  Path to the downloaded CSV file.
    """
    try:
        import kagglehub
    except ImportError:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")

    out_dir = Path(output_dir) if output_dir else RAW_KEPLER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading Kepler KOI dataset from Kaggle: {dataset_slug}")
    try:
        cached_path = kagglehub.dataset_download(dataset_slug)
        cached_path = Path(cached_path)

        # Find the CSV in the downloaded folder
        csv_files = list(cached_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in downloaded path: {cached_path}")

        # Copy to project data directory
        import shutil
        target = out_dir / csv_files[0].name
        shutil.copy2(str(csv_files[0]), str(target))
        logger.info(f"Kepler KOI CSV saved to: {target}")
        return target

    except Exception as e:
        logger.error(f"Failed to download Kepler dataset: {e}")
        raise


def download_nasa_archive(
    output_dir: Optional[str] = None,
    table: str = "ps",
    select_cols: str = "*",
) -> Path:
    """
    Download the NASA Exoplanet Archive confirmed planets table via astroquery.

    Parameters
    ----------
    output_dir : str, optional
        Destination directory. Defaults to data/external/.
    table : str
        NASA Archive table name ('ps' = planetary systems).
    select_cols : str
        SQL-like column selection ('*' = all columns).

    Returns
    -------
    Path  Path to saved CSV.
    """
    try:
        from astroquery.nasa_exoplanet_archive import NasaExoplanetArchive
    except ImportError:
        raise ImportError("astroquery is not installed. Run: pip install astroquery")

    out_dir = Path(output_dir) if output_dir else EXTERNAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "nasa_exoplanet_archive.csv"

    if target.exists():
        logger.info(f"NASA archive already exists at {target}, skipping download.")
        return target

    logger.info("Querying NASA Exoplanet Archive...")
    try:
        results = NasaExoplanetArchive.query_criteria(table=table, select=select_cols)
        results.to_pandas().to_csv(str(target), index=False)
        logger.info(f"NASA Archive saved: {len(results)} confirmed planets → {target}")
        return target
    except Exception as e:
        logger.error(f"Failed to query NASA Archive: {e}")
        raise


def fetch_and_save_tess(
    tic_ids: List[int],
    output_dir: Optional[str] = None,
    **fetch_kwargs,
) -> dict:
    """
    Batch-fetch TESS light curves for given TIC IDs and save as .npy arrays.

    Parameters
    ----------
    tic_ids : list of int  TIC IDs to fetch.
    output_dir : str, optional  Defaults to data/processed/tess_lightcurves/.
    **fetch_kwargs  Passed to lightkurve_fetcher.batch_fetch().

    Returns
    -------
    dict  {tic_id: 'saved' | 'skipped' | 'failed'}
    """
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data.lightkurve_fetcher import batch_fetch

    out_dir = Path(output_dir) if output_dir else TESS_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Initiating TESS batch fetch for {len(tic_ids)} targets → {out_dir}")
    return batch_fetch(tic_ids, output_dir=str(out_dir), mission="TESS", **fetch_kwargs)


def validate_data(path: str, expected_columns: Optional[List[str]] = None) -> bool:
    """
    Validate that a raw data file exists, is non-empty, and has expected columns.

    Parameters
    ----------
    path : str  Path to the file to validate.
    expected_columns : list, optional  Column names to check (CSV only).

    Returns
    -------
    bool  True if valid.

    Raises
    ------
    FileNotFoundError  If file doesn't exist.
    ValueError  If file is empty or missing expected columns.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Data file is empty: {path}")

    if path.suffix.lower() == ".csv" and expected_columns:
        try:
            df = pd.read_csv(path, nrows=5, comment="#")
            missing = [c for c in expected_columns if c not in df.columns]
            if missing:
                raise ValueError(
                    f"Missing columns in {path.name}: {missing}\n"
                    f"Available: {list(df.columns)}"
                )
        except Exception as e:
            raise ValueError(f"Could not read CSV '{path}': {e}")

    logger.info(f"✓ Validated: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


def validate_kepler_csv(path: str) -> bool:
    """Convenience wrapper: validate a Kepler KOI CSV."""
    return validate_data(path, expected_columns=REQUIRED_KEPLER_COLUMNS)


def setup_output_dirs() -> None:
    """Create all output directories required by the pipeline."""
    dirs = [
        PROJECT_ROOT / "data" / "raw" / "kepler",
        PROJECT_ROOT / "data" / "raw" / "tess",
        PROJECT_ROOT / "data" / "raw" / "jwst",
        PROJECT_ROOT / "data" / "processed" / "tess_lightcurves",
        PROJECT_ROOT / "data" / "external",
        PROJECT_ROOT / "outputs" / "models",
        PROJECT_ROOT / "outputs" / "figures",
        PROJECT_ROOT / "outputs" / "reports",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directories created under {PROJECT_ROOT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    setup_output_dirs()
    print("Directory structure ready.")
