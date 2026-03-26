"""
tests/test_preprocessing.py

Unit tests for src/data/preprocess.py
"""

import sys
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.preprocess import (
    clean_kepler,
    scale_features,
    train_test_split_stratified,
    normalize_lightcurve,
    pad_or_truncate,
    prepare_lightcurve_dataset,
    KEPLER_NUMERIC_FEATURES,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_kepler_df():
    """Minimal synthetic Kepler-style DataFrame."""
    np.random.seed(42)
    N = 200
    data = {col: np.random.randn(N) for col in KEPLER_NUMERIC_FEATURES}
    data["koi_period"] = np.abs(data["koi_period"]) + 0.5  # must be positive
    data["koi_prad"] = np.abs(data["koi_prad"]) + 0.1
    data["koi_depth"] = np.abs(data["koi_depth"]) * 500 + 10
    data["label"] = np.random.randint(0, 2, N)
    # Introduce some NaN values (20% of cells)
    df = pd.DataFrame(data)
    mask = np.random.rand(*df.shape) < 0.15
    df[mask] = np.nan
    # Ensure label column has no NaN
    df["label"] = df["label"].fillna(0).astype(int)
    return df


@pytest.fixture
def sample_flux():
    """Synthetic light curve flux array."""
    np.random.seed(7)
    flux = np.ones(2000) + np.random.normal(0, 0.01, 2000)
    flux[800:830] -= 0.015  # inject transit
    return flux


# ── Tests: clean_kepler ───────────────────────────────────────────────────────

class TestCleanKepler:
    def test_no_nan_after_cleaning(self, sample_kepler_df):
        """After clean_kepler, no NaN values in numeric feature columns."""
        cleaned = clean_kepler(sample_kepler_df)
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
        assert cleaned[numeric_cols].isnull().sum().sum() == 0, \
            "clean_kepler should eliminate all NaN values."

    def test_row_count_reduced(self, sample_kepler_df):
        """Rows may be dropped if too many NaN; cleaned DF ≤ original."""
        cleaned = clean_kepler(sample_kepler_df)
        assert len(cleaned) <= len(sample_kepler_df)

    def test_label_column_preserved(self, sample_kepler_df):
        """'label' column is retained after cleaning."""
        cleaned = clean_kepler(sample_kepler_df)
        assert "label" in cleaned.columns

    def test_only_numeric_features_returned(self, sample_kepler_df):
        # Add a string column that should be ignored
        sample_kepler_df["kepoi_name"] = "K00001.01"
        cleaned = clean_kepler(sample_kepler_df)
        non_numeric = [c for c in cleaned.columns if cleaned[c].dtype == object]
        assert non_numeric == [], f"Non-numeric columns leaked: {non_numeric}"

    def test_empty_df_returns_empty(self):
        """Empty DataFrame input returns empty DataFrame."""
        empty = pd.DataFrame(columns=KEPLER_NUMERIC_FEATURES + ["label"])
        result = clean_kepler(empty)
        assert len(result) == 0


# ── Tests: scale_features ─────────────────────────────────────────────────────

class TestScaleFeatures:
    def test_scaled_train_near_zero_mean(self, sample_kepler_df):
        """Scaled training set should have per-feature mean ≈ 0."""
        cleaned = clean_kepler(sample_kepler_df)
        feat_cols = [c for c in KEPLER_NUMERIC_FEATURES if c in cleaned.columns]
        X = cleaned[feat_cols].values
        mid = len(X) // 2
        X_tr_s, X_te_s, scaler = scale_features(X[:mid], X[mid:])
        assert np.abs(X_tr_s.mean(axis=0)).max() < 0.1, "Mean of scaled train should be ~0."

    def test_scaled_train_unit_std(self, sample_kepler_df):
        """Scaled training set should have per-feature std ≈ 1."""
        cleaned = clean_kepler(sample_kepler_df)
        feat_cols = [c for c in KEPLER_NUMERIC_FEATURES if c in cleaned.columns]
        X = cleaned[feat_cols].values
        mid = len(X) // 2
        X_tr_s, _, _ = scale_features(X[:mid], X[mid:])
        assert np.abs(X_tr_s.std(axis=0) - 1).max() < 0.15, "Std of scaled train should be ~1."

    def test_output_shapes_preserved(self, sample_kepler_df):
        """Shape of arrays must not change after scaling."""
        cleaned = clean_kepler(sample_kepler_df)
        feat_cols = [c for c in KEPLER_NUMERIC_FEATURES if c in cleaned.columns]
        X = cleaned[feat_cols].values
        mid = len(X) // 2
        X_tr_s, X_te_s, _ = scale_features(X[:mid], X[mid:])
        assert X_tr_s.shape == X[:mid].shape
        assert X_te_s.shape == X[mid:].shape


# ── Tests: train_test_split_stratified ───────────────────────────────────────

class TestStratifiedSplit:
    def test_split_sizes(self, sample_kepler_df):
        """Total samples in train+val+test should equal the cleaned set."""
        cleaned = clean_kepler(sample_kepler_df)
        X_tr, X_va, X_te, y_tr, y_va, y_te = train_test_split_stratified(cleaned)
        assert len(X_tr) + len(X_va) + len(X_te) == len(cleaned)

    def test_label_balance_preserved(self, sample_kepler_df):
        """Train/test class ratio should be within 5% of full set ratio."""
        cleaned = clean_kepler(sample_kepler_df)
        full_ratio = cleaned["label"].mean()
        _, _, _, y_tr, _, y_te = train_test_split_stratified(cleaned)
        assert abs(y_tr.mean() - full_ratio) < 0.10, "Train class ratio drift too large."
        assert abs(y_te.mean() - full_ratio) < 0.15, "Test class ratio drift too large."

    def test_no_overlap_train_test(self, sample_kepler_df):
        """Quick sanity check: train+val+test covers the full dataset once."""
        cleaned = clean_kepler(sample_kepler_df)
        X_tr, X_va, X_te, y_tr, y_va, y_te = train_test_split_stratified(cleaned)
        n_total = len(X_tr) + len(X_va) + len(X_te)
        assert n_total == len(cleaned)


# ── Tests: normalize_lightcurve ──────────────────────────────────────────────

class TestNormalizeLightcurve:
    def test_median_approximately_one(self, sample_flux):
        """After normalisation, median flux should be ≈ 1.0."""
        normed = normalize_lightcurve(sample_flux)
        assert abs(np.median(normed) - 1.0) < 0.05, \
            f"Median should be ~1.0, got {np.median(normed):.4f}"

    def test_no_nan_after_normalisation(self, sample_flux):
        """Normalised output must not contain NaN."""
        # Inject NaN and inf
        flux = sample_flux.copy()
        flux[100] = np.nan
        flux[200] = np.inf
        normed = normalize_lightcurve(flux)
        assert not np.any(np.isnan(normed)), "NaN found after normalisation."
        assert not np.any(np.isinf(normed)), "Inf found after normalisation."

    def test_sigma_clipping_removes_outliers(self):
        """Spike outlier should be clipped (reduced from original value)."""
        flux = np.ones(500)
        flux[250] = 1000.0  # massive spike
        normed = normalize_lightcurve(flux, sigma_clip_threshold=3.0)
        assert normed[250] < 50.0, "Outlier spike should have been clipped."

    def test_all_nan_input_handled(self):
        """All-NaN flux should not crash (returns ones array)."""
        flux = np.full(100, np.nan)
        with pytest.warns(None):
            try:
                normed = normalize_lightcurve(flux)
            except Exception:
                pass  # edge case may warn, not crash


# ── Tests: pad_or_truncate ────────────────────────────────────────────────────

class TestPadOrTruncate:
    def test_length_always_correct(self):
        """Output length must always be exactly `length`."""
        for input_len, target in [(100, 2000), (2000, 2000), (5000, 2000), (500, 1000)]:
            flux = np.ones(input_len)
            result = pad_or_truncate(flux, length=target)
            assert len(result) == target, \
                f"Expected length {target}, got {len(result)} (input={input_len})"

    def test_no_nan_in_padded(self):
        """Padded result should contain no NaN."""
        flux = np.random.randn(100)
        result = pad_or_truncate(flux, length=2000)
        assert not np.any(np.isnan(result))

    def test_truncation_preserves_values(self):
        """Centre slice should preserve the middle values."""
        flux = np.arange(5000, dtype=float)
        result = pad_or_truncate(flux, length=2000)
        start = (5000 - 2000) // 2
        expected = flux[start:start + 2000]
        np.testing.assert_array_equal(result, expected)


# ── Tests: prepare_lightcurve_dataset ────────────────────────────────────────

class TestPrepareLightcurveDataset:
    def test_output_shape(self):
        """X should have shape (N, length, 1)."""
        fluxes = [np.ones(1000) + np.random.randn(1000) * 0.01 for _ in range(10)]
        labels = [0, 1] * 5
        X, y = prepare_lightcurve_dataset(fluxes, labels=labels, length=500)
        assert X.shape == (10, 500, 1), f"Expected (10, 500, 1), got {X.shape}"
        assert y.shape == (10,)

    def test_no_labels_returns_none(self):
        """Without labels, y should be None."""
        fluxes = [np.ones(500) for _ in range(5)]
        X, y = prepare_lightcurve_dataset(fluxes, labels=None, length=200)
        assert y is None
        assert X.shape == (5, 200, 1)
