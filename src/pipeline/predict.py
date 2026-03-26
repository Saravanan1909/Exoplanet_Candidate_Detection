"""
src/pipeline/predict.py

Production prediction module.
Loads trained model artifacts and runs inference on new star observations.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"


def load_artifacts(
    models_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load all trained model artifacts from the outputs/models/ directory.

    Loads:
      - scaler.pkl          : fitted StandardScaler for tabular features
      - rf_model.pkl        : Random Forest pipeline
      - xgb_model.pkl       : XGBoost pipeline
      - cnn_model.keras     : 1D CNN for light curves
      - lstm_model.keras    : LSTM for light curves
      - autoencoder.keras   : Autoencoder for anomaly scoring

    Parameters
    ----------
    models_dir : str, optional  Path to models directory. Defaults to outputs/models/.

    Returns
    -------
    dict  {artifact_name: loaded_object}  (missing files are skipped with a warning)
    """
    import joblib

    mdir = Path(models_dir) if models_dir else MODELS_DIR
    artifacts = {}

    # ── Sklearn / Joblib artifacts ─────────────────────────────────────────────
    for name, filename in [
        ("scaler", "scaler.pkl"),
        ("rf_model", "rf_model.pkl"),
        ("xgb_model", "xgb_model.pkl"),
    ]:
        path = mdir / filename
        if path.exists():
            artifacts[name] = joblib.load(str(path))
            logger.info(f"Loaded {name} from {path}")
        else:
            logger.warning(f"Artifact not found (skipped): {path}")

    # ── Keras artifacts ────────────────────────────────────────────────────────
    try:
        from tensorflow import keras

        for name, filename in [
            ("cnn_model", "cnn_model.keras"),
            ("lstm_model", "lstm_model.keras"),
            ("autoencoder", "autoencoder.keras"),
            ("cnn_transfer", "cnn_transfer.keras"),
        ]:
            path = mdir / filename
            if path.exists():
                artifacts[name] = keras.models.load_model(str(path))
                logger.info(f"Loaded Keras model '{name}' from {path}")
            else:
                logger.warning(f"Keras model not found (skipped): {path}")

    except ImportError:
        logger.warning("TensorFlow not available — skipping Keras model loading.")

    logger.info(f"Loaded {len(artifacts)} artifacts: {list(artifacts.keys())}")
    return artifacts


def predict_kepler_entry(
    row_dict: Dict[str, float],
    artifacts: Dict[str, Any],
    feature_cols: Optional[list] = None,
) -> Dict[str, float]:
    """
    Run tabular prediction on a single Kepler KOI entry.

    Parameters
    ----------
    row_dict : dict  Feature values keyed by column name.
    artifacts : dict  Loaded model artifacts from load_artifacts().
    feature_cols : list, optional  Ordered feature list for model input.

    Returns
    -------
    dict  {'rf_score': float, 'xgb_score': float, 'ensemble_score': float}
    """
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data.preprocess import KEPLER_NUMERIC_FEATURES

    if feature_cols is None:
        feature_cols = KEPLER_NUMERIC_FEATURES

    # Build input array in correct column order
    X = np.array([[row_dict.get(col, np.nan) for col in feature_cols]])

    scores = {}
    for model_key in ("rf_model", "xgb_model"):
        model = artifacts.get(model_key)
        if model is None:
            logger.warning(f"'{model_key}' not in artifacts — skipping.")
            scores[model_key.replace("_model", "_score")] = float("nan")
            continue
        try:
            prob = float(model.predict_proba(X)[0, 1])
        except Exception as e:
            logger.error(f"Prediction error for {model_key}: {e}")
            prob = float("nan")
        scores[model_key.replace("_model", "_score")] = prob

    rf = scores.get("rf_score", float("nan"))
    xgb = scores.get("xgb_score", float("nan"))

    # Ensemble: simple average of available scores
    valid = [s for s in [rf, xgb] if not np.isnan(s)]
    scores["ensemble_score"] = float(np.mean(valid)) if valid else float("nan")

    logger.info(f"Kepler prediction: {scores}")
    return scores


def predict_lightcurve(
    flux_array: np.ndarray,
    artifacts: Dict[str, Any],
    input_length: int = 2000,
    cnn_weight: float = 0.5,
    lstm_weight: float = 0.5,
) -> Dict[str, float]:
    """
    Run CNN + LSTM inference on a raw flux array.

    Preprocesses the flux (normalise → pad/truncate → reshape) then
    returns individual model scores and their weighted ensemble.

    Parameters
    ----------
    flux_array : np.ndarray  1D raw flux values.
    artifacts : dict  Loaded model artifacts.
    input_length : int  Fixed sequence length expected by the models.
    cnn_weight : float  Weight for CNN score in ensemble.
    lstm_weight : float  Weight for LSTM score in ensemble.

    Returns
    -------
    dict  {'cnn_score': float, 'lstm_score': float, 'ensemble_score': float}
    """
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data.preprocess import normalize_lightcurve, pad_or_truncate

    # Preprocess
    norm_flux = normalize_lightcurve(flux_array)
    fixed_flux = pad_or_truncate(norm_flux, length=input_length)
    X = fixed_flux.reshape(1, input_length, 1).astype(np.float32)

    scores = {}

    for model_key, score_key in [("cnn_model", "cnn_score"), ("lstm_model", "lstm_score")]:
        model = artifacts.get(model_key)
        if model is None:
            logger.warning(f"'{model_key}' not found in artifacts — skipping.")
            scores[score_key] = float("nan")
            continue
        try:
            prob = float(model.predict(X, verbose=0).squeeze())
            scores[score_key] = prob
        except Exception as e:
            logger.error(f"Error running {model_key}: {e}")
            scores[score_key] = float("nan")

    scores["ensemble_score"] = ensemble_score(
        scores.get("cnn_score", float("nan")),
        scores.get("lstm_score", float("nan")),
        weights=(cnn_weight, lstm_weight),
    )

    logger.info(f"Light curve prediction: {scores}")
    return scores


def ensemble_score(
    cnn_score: float,
    lstm_score: float,
    weights: Tuple[float, float] = (0.5, 0.5),
) -> float:
    """
    Compute a weighted average of CNN and LSTM scores, ignoring NaN values.

    Parameters
    ----------
    cnn_score : float  CNN transit probability [0, 1] or NaN.
    lstm_score : float  LSTM transit probability [0, 1] or NaN.
    weights : tuple  (cnn_weight, lstm_weight). Automatically renormalized.

    Returns
    -------
    float  Ensemble probability [0, 1] or NaN if both inputs are NaN.
    """
    pairs = [(cnn_score, weights[0]), (lstm_score, weights[1])]
    valid = [(s, w) for s, w in pairs if not np.isnan(s)]

    if not valid:
        return float("nan")

    scores_arr = np.array([s for s, w in valid])
    weights_arr = np.array([w for s, w in valid])
    weights_arr /= weights_arr.sum()  # renormalise

    return float(np.dot(scores_arr, weights_arr))


def run_full_pipeline(
    star_id: str,
    flux_array: Optional[np.ndarray],
    kepler_row: Optional[Dict[str, float]],
    artifacts: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run the complete prediction and anomaly scoring pipeline for one star.

    Parameters
    ----------
    star_id : str  TIC or KIC identifier.
    flux_array : np.ndarray or None  Raw TESS/Kepler flux.
    kepler_row : dict or None  Kepler KOI feature dict.
    artifacts : dict  All loaded model artifacts.

    Returns
    -------
    dict  Full prediction result including tabular scores, light curve
          scores, anomaly score, and anomaly flag.
    """
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from models.anomaly import compute_anomaly_scores, flag_anomalies
    from data.preprocess import normalize_lightcurve, pad_or_truncate

    result: Dict[str, Any] = {"star_id": star_id}

    # ── Tabular prediction ────────────────────────────────────────────────────
    if kepler_row is not None:
        tab_scores = predict_kepler_entry(kepler_row, artifacts)
        result.update({
            "rf_score": tab_scores.get("rf_score"),
            "xgb_score": tab_scores.get("xgb_score"),
            "tabular_ensemble": tab_scores.get("ensemble_score"),
        })

    # ── Light curve prediction ─────────────────────────────────────────────────
    if flux_array is not None:
        lc_scores = predict_lightcurve(flux_array, artifacts)
        result.update({
            "cnn_score": lc_scores.get("cnn_score"),
            "lstm_score": lc_scores.get("lstm_score"),
            "lightcurve_ensemble": lc_scores.get("ensemble_score"),
        })

        # ── Anomaly scoring ─────────────────────────────────────────────────
        ae = artifacts.get("autoencoder")
        if ae is not None:
            norm_flux = normalize_lightcurve(flux_array)
            fixed_flux = pad_or_truncate(norm_flux, length=2000)
            X_ae = fixed_flux.reshape(1, 2000, 1).astype(np.float32)
            anomaly_scores = compute_anomaly_scores(ae, X_ae)
            anomaly_flag, threshold = flag_anomalies(anomaly_scores)
            result["anomaly_score"] = float(anomaly_scores[0])
            result["anomaly_flag"] = bool(anomaly_flag[0])
            result["anomaly_threshold"] = float(threshold)

    # Combined overall confidence — average of all available scores
    all_scores = [
        result.get("tabular_ensemble"),
        result.get("lightcurve_ensemble"),
    ]
    valid_scores = [s for s in all_scores if s is not None and not np.isnan(s)]
    result["overall_confidence"] = float(np.mean(valid_scores)) if valid_scores else None

    logger.info(f"Full pipeline result for {star_id}: confidence={result.get('overall_confidence')}")
    return result
