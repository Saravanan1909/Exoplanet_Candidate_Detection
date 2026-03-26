"""
src/data/__init__.py
Exposes the main data layer functions for convenient importing.
"""
from .loader import load_kepler_koi, load_nasa_archive, load_fits_lightcurve, merge_catalogs
from .preprocess import (
    clean_kepler,
    scale_features,
    train_test_split_stratified,
    normalize_lightcurve,
    pad_or_truncate,
)
from .lightkurve_fetcher import fetch_tess_lightcurve, batch_fetch

__all__ = [
    "load_kepler_koi",
    "load_nasa_archive",
    "load_fits_lightcurve",
    "merge_catalogs",
    "clean_kepler",
    "scale_features",
    "train_test_split_stratified",
    "normalize_lightcurve",
    "pad_or_truncate",
    "fetch_tess_lightcurve",
    "batch_fetch",
]
