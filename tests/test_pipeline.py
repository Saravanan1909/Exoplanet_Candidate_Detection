"""
tests/test_pipeline.py

Unit tests for src/pipeline/ modules:
  - ingest.validate_data
  - predict.ensemble_score
  - report.generate_json_report / load_report
"""

import sys
import json
import tempfile
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.ingest import validate_data
from pipeline.predict import ensemble_score
from pipeline.report import generate_json_report, load_report


# ── Tests: validate_data ──────────────────────────────────────────────────────

class TestValidateData:
    def test_raises_for_missing_file(self, tmp_path):
        """validate_data should raise FileNotFoundError for non-existent path."""
        with pytest.raises(FileNotFoundError):
            validate_data(str(tmp_path / "nonexistent.csv"))

    def test_raises_for_empty_file(self, tmp_path):
        """validate_data should raise ValueError for an empty file."""
        empty_file = tmp_path / "empty.csv"
        empty_file.write_text("")
        with pytest.raises(ValueError, match="empty"):
            validate_data(str(empty_file))

    def test_raises_for_missing_expected_columns(self, tmp_path):
        """validate_data should raise ValueError when expected columns are absent."""
        csv_file = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        df.to_csv(str(csv_file), index=False)
        with pytest.raises(ValueError, match="Missing columns"):
            validate_data(str(csv_file), expected_columns=["missing_col"])

    def test_valid_csv_passes(self, tmp_path):
        """A valid CSV with the expected columns should return True."""
        csv_file = tmp_path / "valid.csv"
        df = pd.DataFrame({"kepid": [12345], "koi_disposition": ["CANDIDATE"]})
        df.to_csv(str(csv_file), index=False)
        result = validate_data(str(csv_file), expected_columns=["kepid", "koi_disposition"])
        assert result is True

    def test_non_csv_file_passes_size_check(self, tmp_path):
        """Non-CSV files skip column check and pass if non-empty."""
        npy_file = tmp_path / "data.npy"
        np.save(str(npy_file), np.ones(100))
        result = validate_data(str(npy_file))
        assert result is True


# ── Tests: ensemble_score ─────────────────────────────────────────────────────

class TestEnsembleScore:
    def test_equal_weights(self):
        """50/50 ensemble of 0.8 and 0.6 should give 0.7."""
        result = ensemble_score(0.8, 0.6, weights=(0.5, 0.5))
        assert abs(result - 0.7) < 1e-9

    def test_asymmetric_weights(self):
        """Asymmetric weights should produce correct weighted average."""
        result = ensemble_score(1.0, 0.0, weights=(0.8, 0.2))
        assert abs(result - 0.8) < 1e-9

    def test_nan_cnn_falls_back_to_lstm(self):
        """If CNN score is NaN, ensemble should equal LSTM score."""
        result = ensemble_score(float("nan"), 0.75, weights=(0.5, 0.5))
        assert abs(result - 0.75) < 1e-9

    def test_nan_lstm_falls_back_to_cnn(self):
        """If LSTM score is NaN, ensemble should equal CNN score."""
        result = ensemble_score(0.65, float("nan"), weights=(0.5, 0.5))
        assert abs(result - 0.65) < 1e-9

    def test_both_nan_returns_nan(self):
        """Both NaN inputs should return NaN."""
        result = ensemble_score(float("nan"), float("nan"))
        assert result != result  # NaN != NaN in IEEE 754

    def test_weight_renormalisation(self):
        """Weights should be renormalised if one score is missing."""
        # CNN has weight 0.3, LSTM NaN — effectively CNN weight becomes 1.0
        result = ensemble_score(0.9, float("nan"), weights=(0.3, 0.7))
        assert abs(result - 0.9) < 1e-9

    def test_boundary_values(self):
        """Scores at 0.0 and 1.0 should produce valid ensemble."""
        assert ensemble_score(0.0, 0.0) == 0.0
        assert ensemble_score(1.0, 1.0) == 1.0
        result = ensemble_score(0.0, 1.0, weights=(0.5, 0.5))
        assert abs(result - 0.5) < 1e-9


# ── Tests: generate_json_report ───────────────────────────────────────────────

class TestGenerateJsonReport:
    def _make_scores(self, confidence=0.85):
        return {
            "rf_score": confidence * 0.95,
            "xgb_score": confidence * 0.97,
            "tabular_ensemble": confidence * 0.96,
            "cnn_score": confidence,
            "lstm_score": confidence * 0.98,
            "lightcurve_ensemble": confidence,
            "overall_confidence": confidence,
        }

    def test_file_is_created(self, tmp_path):
        """Report file should be created in output_dir."""
        report_path = generate_json_report(
            star_id="TEST_STAR_001",
            scores=self._make_scores(),
            output_dir=str(tmp_path),
        )
        assert Path(report_path).exists(), "Report file was not created."

    def test_json_is_valid(self, tmp_path):
        """Written file must be valid JSON."""
        report_path = generate_json_report(
            star_id="TEST_STAR_002",
            scores=self._make_scores(),
            output_dir=str(tmp_path),
        )
        with open(report_path) as f:
            data = json.load(f)
        assert isinstance(data, dict)

    def test_required_keys_present(self, tmp_path):
        """Report must contain all required top-level keys."""
        report_path = generate_json_report(
            star_id="TEST_STAR_003",
            scores=self._make_scores(),
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        required_keys = [
            "report_version", "generated_at", "star_id",
            "classification", "prediction_scores", "anomaly",
        ]
        for key in required_keys:
            assert key in data, f"Missing key: '{key}'"

    def test_star_id_in_report(self, tmp_path):
        """Report should echo back the correct star_id."""
        report_path = generate_json_report(
            star_id="KIC_12345678",
            scores=self._make_scores(),
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert data["star_id"] == "KIC_12345678"

    def test_classification_logic_high_confidence(self, tmp_path):
        """Confidence ≥ 0.7 should map to HIGH_CONFIDENCE_CANDIDATE."""
        report_path = generate_json_report(
            star_id="S_HIGH",
            scores=self._make_scores(confidence=0.85),
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert data["classification"] == "HIGH_CONFIDENCE_CANDIDATE"

    def test_classification_logic_low_confidence(self, tmp_path):
        """Confidence < 0.5 should map to LIKELY_FALSE_POSITIVE."""
        report_path = generate_json_report(
            star_id="S_LOW",
            scores=self._make_scores(confidence=0.3),
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert data["classification"] == "LIKELY_FALSE_POSITIVE"

    def test_anomaly_flag_recorded(self, tmp_path):
        """Anomaly flag should be correctly stored in the report."""
        report_path = generate_json_report(
            star_id="S_ANOM",
            scores=self._make_scores(),
            anomaly_flag=True,
            anomaly_score=0.00412,
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert data["anomaly"]["flag"] is True
        assert abs(data["anomaly"]["score"] - 0.00412) < 1e-6

    def test_nan_scores_serialised_as_null(self, tmp_path):
        """NaN float values should become JSON null (not crash serialisation)."""
        scores = self._make_scores()
        scores["cnn_score"] = float("nan")
        report_path = generate_json_report(
            star_id="S_NAN",
            scores=scores,
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert data["prediction_scores"]["cnn_score"] is None

    def test_planet_params_stored(self, tmp_path):
        """Planet parameters dict should appear in report."""
        params = {"orbital_period_days": 14.2, "planet_radius_earth": 1.8}
        report_path = generate_json_report(
            star_id="S_PARAMS",
            scores=self._make_scores(),
            planet_params=params,
            output_dir=str(tmp_path),
        )
        data = load_report(str(report_path))
        assert abs(data["planet_params"]["orbital_period_days"] - 14.2) < 1e-9


# ── Tests: load_report ────────────────────────────────────────────────────────

class TestLoadReport:
    def test_raises_for_missing_file(self, tmp_path):
        """load_report should raise FileNotFoundError for a non-existent path."""
        with pytest.raises(FileNotFoundError):
            load_report(str(tmp_path / "no_report.json"))

    def test_returns_dict(self, tmp_path):
        """load_report should return a Python dict."""
        report_path = generate_json_report(
            star_id="S_LOAD", scores={"overall_confidence": 0.7}, output_dir=str(tmp_path)
        )
        data = load_report(str(report_path))
        assert isinstance(data, dict)
