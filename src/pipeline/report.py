"""
src/pipeline/report.py

Report generation for exoplanet candidate predictions.
Outputs both JSON (machine-readable) and PDF (human-readable) reports.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def _json_serialisable(obj: Any) -> Any:
    """Recursively make a dict JSON-serialisable (handle numpy types, NaN, etc.)."""
    if isinstance(obj, dict):
        return {k: _json_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_serialisable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def generate_json_report(
    star_id: str,
    scores: Dict[str, Any],
    anomaly_flag: bool = False,
    anomaly_score: Optional[float] = None,
    planet_params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Generate a structured JSON prediction report for a single star candidate.

    Report schema:
    {
        "report_version": "1.0",
        "generated_at": "<ISO timestamp>",
        "star_id": "<KIC/TIC>",
        "prediction_scores": { rf, xgb, cnn, lstm, ensemble, ... },
        "anomaly": { "flag": bool, "score": float },
        "planet_params": { period, prad, depth, ... },
        "metadata": { ... }
    }

    Parameters
    ----------
    star_id : str  KIC or TIC identifier.
    scores : dict  Prediction score dict (from predict.py).
    anomaly_flag : bool  True if reconstruction error exceeds threshold.
    anomaly_score : float, optional  Raw MSE reconstruction error.
    planet_params : dict, optional  Known orbital/physical parameters.
    output_dir : str, optional  Directory to save the report.
    extra_metadata : dict, optional  Any additional key-value pairs.

    Returns
    -------
    Path  Path to the saved JSON file.
    """
    out_dir = Path(output_dir) if output_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{star_id}_{timestamp}_report.json"
    file_path = out_dir / filename

    # Determine overall candidate classification
    confidence = scores.get("overall_confidence") or scores.get("ensemble_score")
    if confidence is not None and not (isinstance(confidence, float) and np.isnan(confidence)):
        if confidence >= 0.7:
            classification = "HIGH_CONFIDENCE_CANDIDATE"
        elif confidence >= 0.5:
            classification = "CANDIDATE"
        else:
            classification = "LIKELY_FALSE_POSITIVE"
    else:
        classification = "UNKNOWN"

    report = {
        "report_version": "1.0",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "star_id": str(star_id),
        "classification": classification,
        "prediction_scores": {
            "rf_score": scores.get("rf_score"),
            "xgb_score": scores.get("xgb_score"),
            "tabular_ensemble": scores.get("tabular_ensemble"),
            "cnn_score": scores.get("cnn_score"),
            "lstm_score": scores.get("lstm_score"),
            "lightcurve_ensemble": scores.get("lightcurve_ensemble"),
            "overall_confidence": confidence,
        },
        "anomaly": {
            "flag": bool(anomaly_flag),
            "score": anomaly_score,
            "description": (
                "High reconstruction error — possible stellar flare, "
                "eclipsing binary, or instrument artifact."
            ) if anomaly_flag else "No anomaly detected.",
        },
        "planet_params": planet_params or {},
        "metadata": extra_metadata or {},
    }

    # Ensure JSON-serialisable
    report = _json_serialisable(report)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"JSON report saved: {file_path}")
    return file_path


def generate_pdf_report(
    star_id: str,
    scores: Dict[str, Any],
    anomaly_flag: bool = False,
    anomaly_score: Optional[float] = None,
    planet_params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str] = None,
    lightcurve_image_path: Optional[str] = None,
    skymap_image_path: Optional[str] = None,
) -> Path:
    """
    Generate a formatted PDF candidate report using fpdf2.

    Parameters
    ----------
    star_id : str  KIC or TIC identifier.
    scores : dict  Prediction score dict.
    anomaly_flag : bool  Anomaly flag.
    anomaly_score : float, optional  Reconstruction error.
    planet_params : dict, optional  Orbital/physical parameters.
    output_dir : str, optional  Directory to save the PDF.
    lightcurve_image_path : str, optional  Embed a light curve plot.
    skymap_image_path : str, optional  Embed a sky map crop.

    Returns
    -------
    Path  Path to the saved PDF file.
    """
    try:
        from fpdf import FPDF
    except ImportError:
        raise ImportError("fpdf2 is not installed. Run: pip install fpdf2")

    out_dir = Path(output_dir) if output_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{star_id}_{timestamp}_report.pdf"
    file_path = out_dir / filename

    # ── Colours ────────────────────────────────────────────────────────────────
    PURPLE = (123, 97, 255)
    DARK_BG = (10, 10, 26)
    WHITE = (255, 255, 255)
    LIGHT_GREY = (200, 200, 220)
    RED = (255, 80, 80)
    GREEN = (0, 200, 140)

    confidence = scores.get("overall_confidence") or scores.get("ensemble_score") or 0.0
    is_candidate = confidence >= 0.5

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Header ─────────────────────────────────────────────────────────────────
    pdf.set_fill_color(*DARK_BG)
    pdf.rect(0, 0, 210, 40, "F")

    pdf.set_xy(10, 8)
    pdf.set_text_color(*PURPLE)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 10, "Exoplanet Candidate Report", ln=True)

    pdf.set_xy(10, 20)
    pdf.set_text_color(*LIGHT_GREY)
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 8, f"Star ID: {star_id}    |    Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", ln=True)

    pdf.set_y(45)
    pdf.set_text_color(0, 0, 0)

    # ── Classification Badge ──────────────────────────────────────────────────
    badge_col = GREEN if is_candidate else RED
    pdf.set_fill_color(*badge_col)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 13)
    badge_text = "CANDIDATE" if is_candidate else "LIKELY FALSE POSITIVE"
    pdf.set_xy(10, 48)
    pdf.cell(190, 10, badge_text, align="C", fill=True, ln=True)

    pdf.ln(6)
    pdf.set_text_color(0, 0, 0)

    # ── Prediction Scores ─────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*PURPLE)
    pdf.cell(0, 8, "Prediction Scores", ln=True)
    pdf.set_draw_color(*PURPLE)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    score_rows = [
        ("Random Forest", scores.get("rf_score")),
        ("XGBoost", scores.get("xgb_score")),
        ("Tabular Ensemble", scores.get("tabular_ensemble")),
        ("1D CNN (Light Curve)", scores.get("cnn_score")),
        ("LSTM (Light Curve)", scores.get("lstm_score")),
        ("Light Curve Ensemble", scores.get("lightcurve_ensemble")),
        ("Overall Confidence", confidence),
    ]

    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(0, 0, 0)
    for label, val in score_rows:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            val_str = "N/A"
        else:
            val_str = f"{val:.4f}"
        pdf.cell(95, 7, label + ":", border=0)
        pdf.cell(95, 7, val_str, border=0, ln=True)

    pdf.ln(4)

    # ── Anomaly Section ───────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*PURPLE)
    pdf.cell(0, 8, "Anomaly Detection", ln=True)
    pdf.set_draw_color(*PURPLE)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(95, 7, "Anomaly Flagged:", border=0)
    pdf.set_text_color(*(RED if anomaly_flag else GREEN))
    pdf.cell(95, 7, "YES" if anomaly_flag else "NO", border=0, ln=True)
    pdf.set_text_color(0, 0, 0)
    if anomaly_score is not None and not (isinstance(anomaly_score, float) and np.isnan(anomaly_score)):
        pdf.cell(95, 7, "Reconstruction Error (MSE):", border=0)
        pdf.cell(95, 7, f"{anomaly_score:.6f}", border=0, ln=True)

    pdf.ln(4)

    # ── Planet Parameters ─────────────────────────────────────────────────────
    if planet_params:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*PURPLE)
        pdf.cell(0, 8, "Planet Parameters", ln=True)
        pdf.set_draw_color(*PURPLE)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)
        pdf.set_font("Helvetica", size=10)
        pdf.set_text_color(0, 0, 0)
        for key, val in planet_params.items():
            pdf.cell(95, 7, str(key) + ":", border=0)
            pdf.cell(95, 7, str(val), border=0, ln=True)
        pdf.ln(4)

    # ── Embedded Images ───────────────────────────────────────────────────────
    if lightcurve_image_path and Path(lightcurve_image_path).exists():
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*PURPLE)
        pdf.cell(0, 8, "Light Curve", ln=True)
        pdf.ln(2)
        pdf.image(lightcurve_image_path, x=10, w=190)
        pdf.ln(4)

    if skymap_image_path and Path(skymap_image_path).exists():
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*PURPLE)
        pdf.cell(0, 8, "Sky Position", ln=True)
        pdf.ln(2)
        pdf.image(skymap_image_path, x=10, w=190)

    # ── Footer ────────────────────────────────────────────────────────────────
    pdf.set_y(-20)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*LIGHT_GREY)
    pdf.cell(
        0, 8,
        "Generated by Exoplanet Detection & Analysis System | NASA Kepler/TESS Pipeline",
        align="C",
    )

    pdf.output(str(file_path))
    logger.info(f"PDF report saved: {file_path}")
    return file_path


def load_report(path: str) -> Dict[str, Any]:
    """Load a previously generated JSON report."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
