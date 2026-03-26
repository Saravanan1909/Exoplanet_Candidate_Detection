"""
dashboard/components/filters.py
Reusable Streamlit filter widget components.
"""
import streamlit as st
from typing import Tuple


def confidence_filter(default: float = 0.5, key: str = "conf_filter") -> float:
    """Confidence threshold slider."""
    return st.slider("Min Confidence", 0.0, 1.0, default, 0.05, key=key)


def period_range_filter(key: str = "period_filter") -> Tuple[float, float]:
    """Orbital period range slider."""
    return st.slider("Orbital Period (days)", 0.5, 500.0, (0.5, 500.0), key=key)


def mission_selector(key: str = "mission_select") -> str:
    """Mission radio selector."""
    return st.radio("Mission", ["TESS", "Kepler"], horizontal=True, key=key)


def anomaly_toggle(key: str = "anomaly_toggle") -> bool:
    """Toggle to show anomalies only."""
    return st.checkbox("Show Anomalies Only", value=False, key=key)
