"""
src/viz/sky_map.py

Sky map visualisations for exoplanet candidates:
  - Static matplotlib RA/Dec scatter plot
  - Interactive Plotly scatter with confidence colouring and hover labels
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_sky_map(
    df: pd.DataFrame,
    ra_col: str = "ra",
    dec_col: str = "dec",
    score_col: Optional[str] = "confidence",
    label_col: Optional[str] = "kepoi_name",
    title: str = "Exoplanet Candidate Sky Map",
    save_path: Optional[str] = None,
    figsize: tuple = (14, 7),
) -> "matplotlib.figure.Figure":
    """
    Static Matplotlib scatter plot of candidates on an RA/Dec sky map.

    Parameters
    ----------
    df : pd.DataFrame  Must contain ra_col and dec_col.
    ra_col : str  Right Ascension column (degrees).
    dec_col : str  Declination column (degrees).
    score_col : str, optional  Confidence score for colormap.
    label_col : str, optional  Text labels for annotating points.
    title : str  Plot title.
    save_path : str, optional  Save figure to this path.
    figsize : tuple  Figure dimensions (width, height).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    fig, ax = plt.subplots(figsize=figsize, facecolor="#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    ra_rad = np.deg2rad(df[ra_col].values - 180)  # centre on 0h
    dec = df[dec_col].values

    # Colour by confidence score if available
    if score_col and score_col in df.columns:
        scores = df[score_col].values
        scatter = ax.scatter(
            ra_rad, dec,
            c=scores,
            cmap="plasma",
            s=15,
            alpha=0.7,
            linewidths=0,
            vmin=0.0,
            vmax=1.0,
        )
        cbar = fig.colorbar(scatter, ax=ax, pad=0.01)
        cbar.set_label("Prediction Confidence", color="white", fontsize=10)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    else:
        ax.scatter(ra_rad, dec, c="#7b61ff", s=15, alpha=0.7, linewidths=0)

    ax.set_xlabel("Right Ascension", color="white", fontsize=11)
    ax.set_ylabel("Declination (°)", color="white", fontsize=11)
    ax.set_title(title, color="white", fontsize=14, pad=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    # RA tick labels in hours
    xticks = np.deg2rad(np.arange(-180, 181, 30))
    xlabels = [f"{int(h)}h" for h in (np.arange(-180, 181, 30) + 180) / 15]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, color="white", fontsize=8)
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_yticklabels([f"{d}°" for d in np.arange(-90, 91, 30)], color="white", fontsize=8)

    ax.grid(color="#222244", linestyle="--", linewidth=0.5, alpha=0.6)

    # Annotation for top candidates
    if label_col and label_col in df.columns and score_col and score_col in df.columns:
        top = df.nlargest(10, score_col)
        for _, row in top.iterrows():
            ra_r = np.deg2rad(row[ra_col] - 180)
            ax.annotate(
                str(row[label_col]),
                (ra_r, row[dec_col]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=5,
                color="#aaffaa",
                alpha=0.8,
            )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Sky map saved to {save_path}")

    return fig


def plot_sky_map_interactive(
    df: pd.DataFrame,
    ra_col: str = "ra",
    dec_col: str = "dec",
    score_col: Optional[str] = "confidence",
    label_col: Optional[str] = "kepoi_name",
    disposition_col: Optional[str] = "koi_disposition",
    title: str = "Exoplanet Candidate Sky Map",
    min_confidence: float = 0.0,
) -> "plotly.graph_objects.Figure":
    """
    Interactive Plotly scatter sky map with hover labels and confidence filter.

    Parameters
    ----------
    df : pd.DataFrame  Candidate data.
    ra_col : str  Right Ascension column (degrees 0–360).
    dec_col : str  Declination column (degrees -90 to +90).
    score_col : str, optional  Confidence score for colouring.
    label_col : str, optional  Primary hover label.
    disposition_col : str, optional  Kepler disposition for shape mapping.
    title : str  Chart title.
    min_confidence : float  Filter to only show candidates above this score.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.express as px
    import plotly.graph_objects as go

    plot_df = df.copy()

    # Filter by confidence
    if score_col and score_col in plot_df.columns and min_confidence > 0:
        plot_df = plot_df[plot_df[score_col] >= min_confidence]

    # Build hover text
    hover_parts = []
    if label_col and label_col in plot_df.columns:
        hover_parts.append(f"<b>%{{customdata[0]}}</b>")
    hover_parts.append(f"RA: %{{x:.2f}}°  Dec: %{{y:.2f}}°")
    if score_col and score_col in plot_df.columns:
        hover_parts.append(f"Confidence: %{{marker.color:.3f}}")
    hover_template = "<br>".join(hover_parts) + "<extra></extra>"

    custom_data = (
        plot_df[[label_col]].values if label_col and label_col in plot_df.columns
        else None
    )

    color_vals = plot_df[score_col].values if score_col and score_col in plot_df.columns else None

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=plot_df[ra_col],
        y=plot_df[dec_col],
        mode="markers",
        marker=dict(
            size=6,
            color=color_vals,
            colorscale="Plasma",
            showscale=True if color_vals is not None else False,
            colorbar=dict(title="Confidence", thickness=12),
            opacity=0.75,
            line=dict(width=0),
            cmin=0.0,
            cmax=1.0,
        ),
        customdata=custom_data,
        hovertemplate=hover_template,
        name="Candidates",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="white")),
        plot_bgcolor="#0a0a1a",
        paper_bgcolor="#0d0d2b",
        xaxis=dict(
            title="Right Ascension (°)",
            range=[0, 360],
            gridcolor="#222244",
            color="white",
            tickfont=dict(color="white"),
        ),
        yaxis=dict(
            title="Declination (°)",
            range=[-90, 90],
            gridcolor="#222244",
            color="white",
            tickfont=dict(color="white"),
        ),
        font=dict(color="white"),
        hoverlabel=dict(bgcolor="#1a1a3a", font_size=12),
        margin=dict(l=60, r=20, t=60, b=60),
        height=550,
    )

    logger.info(f"Interactive sky map created with {len(plot_df)} candidates.")
    return fig
