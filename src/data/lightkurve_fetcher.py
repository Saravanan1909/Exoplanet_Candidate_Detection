"""
src/data/lightkurve_fetcher.py

Fetches TESS (and optionally Kepler) light curves using the `lightkurve` library.
Saves processed flux arrays as .npy files for use in CNN/LSTM training.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def fetch_tess_lightcurve(
    tic_id: int,
    sector: Optional[int] = None,
    author: str = "SPOC",
    exptime: str = "short",
    flatten: bool = True,
    sigma_clip: float = 5.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fetch a TESS light curve for a given TIC ID using lightkurve.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    sector : int, optional
        Specific TESS sector. If None, uses the most complete available sector.
    author : str
        Data pipeline author: 'SPOC' (official) or 'QLP' (MIT quick-look).
    exptime : str
        Exposure time type: 'short' (2 min), 'long' (30 min), or 'fast' (20 sec).
    flatten : bool
        If True, flatten the light curve to remove long-term trends (Savitzky-Golay).
    sigma_clip : float
        Sigma threshold for outlier removal via lightkurve's built-in clipping.

    Returns
    -------
    (time, flux) numpy arrays, or (None, None) if not found.
    """
    try:
        import lightkurve as lk
    except ImportError:
        raise ImportError("lightkurve is not installed. Run: pip install lightkurve")

    search_str = f"TIC {tic_id}"
    logger.info(f"Searching TESS data for {search_str} (sector={sector}, author={author})")

    try:
        search_result = lk.search_lightcurve(
            search_str,
            mission="TESS",
            author=author,
            sector=sector,
            exptime=exptime,
        )

        if len(search_result) == 0:
            logger.warning(f"No TESS data found for TIC {tic_id}.")
            return None, None

        # Download the first (or specified) result
        lc = search_result[0].download()

        if lc is None:
            logger.warning(f"Download returned None for TIC {tic_id}.")
            return None, None

        # Remove NaN cadences
        lc = lc.remove_nans()

        # Remove outliers
        lc = lc.remove_outliers(sigma=sigma_clip)

        # Flatten (detrend) if requested
        if flatten:
            lc, _ = lc.flatten(return_trend=True)

        time_arr = np.array(lc.time.value, dtype=np.float64)
        flux_arr = np.array(lc.flux.value, dtype=np.float64)

        logger.info(f"Fetched TIC {tic_id}: {len(time_arr)} cadences.")
        return time_arr, flux_arr

    except Exception as e:
        logger.error(f"Error fetching TIC {tic_id}: {e}")
        return None, None


def fetch_kepler_lightcurve(
    kic_id: int,
    quarter: Optional[int] = None,
    flatten: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fetch a Kepler light curve for a given KIC ID using lightkurve.

    Parameters
    ----------
    kic_id : int
        Kepler Input Catalog identifier.
    quarter : int, optional
        Specific Kepler quarter. If None, downloads all available quarters stitched.
    flatten : bool
        If True, flatten to remove systematic trends.

    Returns
    -------
    (time, flux) numpy arrays, or (None, None) if not found.
    """
    try:
        import lightkurve as lk
    except ImportError:
        raise ImportError("lightkurve is not installed. Run: pip install lightkurve")

    search_str = f"KIC {kic_id}"
    logger.info(f"Searching Kepler data for {search_str} (quarter={quarter})")

    try:
        search_result = lk.search_lightcurve(
            search_str,
            mission="Kepler",
            quarter=quarter,
            author="Kepler",
        )

        if len(search_result) == 0:
            logger.warning(f"No Kepler data found for KIC {kic_id}.")
            return None, None

        if quarter is None and len(search_result) > 1:
            # Stitch all quarters together
            lc_collection = search_result.download_all()
            lc = lc_collection.stitch()
        else:
            lc = search_result[0].download()

        if lc is None:
            return None, None

        lc = lc.remove_nans().remove_outliers()

        if flatten:
            lc, _ = lc.flatten(return_trend=True)

        time_arr = np.array(lc.time.value, dtype=np.float64)
        flux_arr = np.array(lc.flux.value, dtype=np.float64)

        logger.info(f"Fetched KIC {kic_id}: {len(time_arr)} cadences.")
        return time_arr, flux_arr

    except Exception as e:
        logger.error(f"Error fetching KIC {kic_id}: {e}")
        return None, None


def batch_fetch(
    tic_ids: List[int],
    output_dir: str,
    mission: str = "TESS",
    delay_seconds: float = 1.0,
    overwrite: bool = False,
    **fetch_kwargs,
) -> Dict[int, str]:
    """
    Batch-fetch light curves for a list of TIC IDs and save as .npy arrays.

    Saves two files per star:
      - <output_dir>/<tic_id>_time.npy
      - <output_dir>/<tic_id>_flux.npy

    Parameters
    ----------
    tic_ids : list of int
        TIC IDs (TESS) or KIC IDs (Kepler).
    output_dir : str
        Directory to save .npy arrays.
    mission : str
        'TESS' or 'Kepler'.
    delay_seconds : float
        Sleep between requests to be polite to MAST servers.
    overwrite : bool
        If False, skip IDs where .npy already exists.
    **fetch_kwargs
        Passed to fetch_tess_lightcurve or fetch_kepler_lightcurve.

    Returns
    -------
    dict
        {tic_id: 'saved' | 'skipped' | 'failed'}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    total = len(tic_ids)

    for i, star_id in enumerate(tic_ids):
        flux_path = out_dir / f"{star_id}_flux.npy"
        time_path = out_dir / f"{star_id}_time.npy"

        if not overwrite and flux_path.exists() and time_path.exists():
            logger.info(f"[{i+1}/{total}] TIC {star_id}: already exists, skipping.")
            results[star_id] = "skipped"
            continue

        logger.info(f"[{i+1}/{total}] Fetching {mission} light curve for ID {star_id}...")

        if mission.upper() == "TESS":
            time_arr, flux_arr = fetch_tess_lightcurve(star_id, **fetch_kwargs)
        elif mission.upper() == "KEPLER":
            time_arr, flux_arr = fetch_kepler_lightcurve(star_id, **fetch_kwargs)
        else:
            raise ValueError(f"Unknown mission: {mission}. Use 'TESS' or 'Kepler'.")

        if time_arr is not None and flux_arr is not None:
            np.save(str(time_path), time_arr)
            np.save(str(flux_path), flux_arr)
            logger.info(f"  Saved: {flux_path.name} ({len(flux_arr)} cadences)")
            results[star_id] = "saved"
        else:
            logger.warning(f"  Failed to fetch ID {star_id}.")
            results[star_id] = "failed"

        # Polite delay between requests
        if i < total - 1:
            time.sleep(delay_seconds)

    # Summary
    saved = sum(1 for v in results.values() if v == "saved")
    failed = sum(1 for v in results.values() if v == "failed")
    skipped = sum(1 for v in results.values() if v == "skipped")
    logger.info(
        f"Batch fetch complete: {saved} saved, {skipped} skipped, {failed} failed "
        f"out of {total} total."
    )
    return results


def load_saved_lightcurves(
    npy_dir: str,
    tic_ids: Optional[List[int]] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Load previously saved .npy light curve arrays from disk.

    Parameters
    ----------
    npy_dir : str
        Directory containing <id>_time.npy and <id>_flux.npy files.
    tic_ids : list of int, optional
        Specific IDs to load. If None, loads all available pairs.

    Returns
    -------
    dict
        {star_id: (time_array, flux_array)}
    """
    npy_dir = Path(npy_dir)
    curves = {}

    if tic_ids is None:
        # Auto-discover all flux files
        tic_ids = [
            int(p.stem.replace("_flux", ""))
            for p in npy_dir.glob("*_flux.npy")
        ]

    for star_id in tic_ids:
        flux_path = npy_dir / f"{star_id}_flux.npy"
        time_path = npy_dir / f"{star_id}_time.npy"
        if flux_path.exists() and time_path.exists():
            curves[star_id] = (np.load(str(time_path)), np.load(str(flux_path)))
        else:
            logger.warning(f"Missing .npy files for ID {star_id}.")

    logger.info(f"Loaded {len(curves)} light curves from {npy_dir}.")
    return curves
