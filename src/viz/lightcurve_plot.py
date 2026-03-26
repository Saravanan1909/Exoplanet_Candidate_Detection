"""
src/viz/lightcurve_plot.py

Light curve visualisation tools:
  - Static flux vs time plot with transit markers (matplotlib)
  - Interactive Plotly light curve viewer
  - Autoencoder reconstruction comparison plot
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def plot_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    transit_times: Optional[List[float]] = None,
    transit_duration: float = 0.1,
    title: str = "Light Curve",
    star_id: Optional[str] = None,
    confidence: Optional[float] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 4),
    interactive: bool = False,
):
    """
    Plot flux vs time for a single light curve.

    Parameters
    ----------
    time : np.ndarray  Time array (days, BJD, or cadence index).
    flux : np.ndarray  Normalised flux values.
    transit_times : list, optional  Transit midpoint times to overlay as markers.
    transit_duration : float  Duration of each transit shading band (days).
    title : str  Plot title.
    star_id : str, optional  Star identifier shown in subtitle.
    confidence : float, optional  Model confidence score shown in subtitle.
    save_path : str, optional  Save figure here if provided.
    figsize : tuple  Figure size.
    interactive : bool  If True, return Plotly figure; else Matplotlib.

    Returns
    -------
    Figure object (matplotlib or plotly depending on `interactive`).
    """
    if interactive:
        return _plot_lightcurve_plotly(
            time, flux, transit_times, transit_duration,
            title, star_id, confidence
        )
    else:
        return _plot_lightcurve_matplotlib(
            time, flux, transit_times, transit_duration,
            title, star_id, confidence, save_path, figsize
        )


def _plot_lightcurve_matplotlib(
    time, flux, transit_times, transit_duration,
    title, star_id, confidence, save_path, figsize,
):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=figsize, facecolor="#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    ax.plot(time, flux, color="#7b61ff", linewidth=0.8, alpha=0.9, label="Flux")

    # Transit shading
    if transit_times:
        for t0 in transit_times:
            ax.axvspan(
                t0 - transit_duration / 2,
                t0 + transit_duration / 2,
                color="#ff6b6b",
                alpha=0.25,
                label="Transit" if t0 == transit_times[0] else "",
            )
        ax.axvline(transit_times[0], color="#ff6b6b", linewidth=0.5, alpha=0.4)

    # Subtitle
    sub = ""
    if star_id:
        sub += str(star_id)
    if confidence is not None:
        sub += f"  |  Confidence: {confidence:.3f}"
    if sub:
        ax.set_title(f"{title}\n{sub}", color="white", fontsize=12, pad=8)
    else:
        ax.set_title(title, color="white", fontsize=12, pad=8)

    ax.set_xlabel("Time (days)", color="white", fontsize=10)
    ax.set_ylabel("Normalised Flux", color="white", fontsize=10)
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    ax.grid(color="#1a1a3a", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(facecolor="#1a1a3a", edgecolor="#333355", labelcolor="white", fontsize=8)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Light curve saved to {save_path}")

    return fig


def _plot_lightcurve_plotly(
    time, flux, transit_times, transit_duration,
    title, star_id, confidence,
):
    import plotly.graph_objects as go

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=time,
        y=flux,
        mode="lines",
        line=dict(color="#7b61ff", width=1),
        name="Flux",
        hovertemplate="Time: %{x:.4f}<br>Flux: %{y:.5f}<extra></extra>",
    ))

    shapes = []
    if transit_times:
        for t0 in transit_times:
            shapes.append(dict(
                type="rect",
                x0=t0 - transit_duration / 2,
                x1=t0 + transit_duration / 2,
                y0=0, y1=1,
                yref="paper",
                fillcolor="rgba(255,107,107,0.2)",
                line=dict(width=0),
            ))

    subtitle = ""
    if star_id:
        subtitle = f"Star ID: {star_id}"
    if confidence is not None:
        subtitle += f"  |  Confidence: {confidence:.3f}"

    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>{subtitle}</sup>" if subtitle else title,
            font=dict(size=16, color="white"),
        ),
        plot_bgcolor="#0a0a1a",
        paper_bgcolor="#0d0d2b",
        xaxis=dict(
            title="Time (days)",
            gridcolor="#222244",
            color="white",
            tickfont=dict(color="white"),
        ),
        yaxis=dict(
            title="Normalised Flux",
            gridcolor="#222244",
            color="white",
            tickfont=dict(color="white"),
        ),
        font=dict(color="white"),
        shapes=shapes,
        height=350,
        margin=dict(l=70, r=20, t=70, b=50),
        hovermode="x unified",
    )

    return fig


def plot_lightcurve_comparison(
    time: np.ndarray,
    flux_list: List[np.ndarray],
    labels: List[str],
    title: str = "Light Curve Comparison",
    save_path: Optional[str] = None,
    figsize: tuple = (14, 8),
) -> "matplotlib.figure.Figure":
    """
    Plot multiple light curves on stacked subplots for comparison.

    Parameters
    ----------
    time : np.ndarray  Shared time axis.
    flux_list : list of np.ndarray  One flux array per subplot.
    labels : list of str  Subplot labels.
    title : str  Overall figure title.
    save_path : str, optional  Export path.
    figsize : tuple  Figure dimensions.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    n = len(flux_list)
    fig, axes = plt.subplots(n, 1, figsize=figsize, facecolor="#0a0a1a", sharex=True)
    if n == 1:
        axes = [axes]

    colours = ["#7b61ff", "#ff6b6b", "#00d4aa", "#ffd166", "#ef476f"]

    for ax, flux, label, colour in zip(axes, flux_list, labels, colours * n):
        ax.set_facecolor("#0a0a1a")
        ax.plot(time, flux, color=colour, linewidth=0.8, alpha=0.9)
        ax.set_ylabel(label, color="white", fontsize=9, rotation=0, labelpad=50)
        ax.tick_params(colors="white", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(color="#1a1a3a", linestyle="--", linewidth=0.4, alpha=0.5)

    axes[-1].set_xlabel("Time (days)", color="white", fontsize=10)
    fig.suptitle(title, color="white", fontsize=13, y=1.01)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Comparison plot saved to {save_path}")

    return fig


def plot_reconstruction(
    original: np.ndarray,
    reconstructed: np.ndarray,
    anomaly_score: float,
    title: str = "Autoencoder Reconstruction",
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
) -> "matplotlib.figure.Figure":
    """
    Plot original vs autoencoder-reconstructed light curve with residuals.

    Parameters
    ----------
    original : np.ndarray  Original normalised flux (1D or shape (L,1)).
    reconstructed : np.ndarray  Reconstructed flux.
    anomaly_score : float  MSE reconstruction error.
    title : str  Plot title.
    save_path : str, optional  Export path.
    figsize : tuple

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    orig = original.squeeze()
    recon = reconstructed.squeeze()
    residual = orig - recon
    n = len(orig)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=figsize, facecolor="#0a0a1a",
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#0a0a1a")
        ax.tick_params(colors="white", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(color="#1a1a3a", linestyle="--", linewidth=0.4, alpha=0.5)

    ax1.plot(orig, color="#7b61ff", linewidth=0.8, label="Original", alpha=0.9)
    ax1.plot(recon, color="#ff6b6b", linewidth=1.0, linestyle="--", label="Reconstructed", alpha=0.9)
    ax1.set_ylabel("Normalised Flux", color="white", fontsize=9)
    ax1.legend(facecolor="#1a1a3a", edgecolor="#333355", labelcolor="white", fontsize=8)
    ax1.set_title(
        f"{title} | Anomaly Score (MSE): {anomaly_score:.6f}",
        color="white", fontsize=11, pad=8
    )

    ax2.fill_between(range(n), residual, color="#ffd166", alpha=0.6, label="Residual")
    ax2.axhline(0, color="white", linewidth=0.5, linestyle="--")
    ax2.set_ylabel("Residual", color="white", fontsize=9)
    ax2.set_xlabel("Time Step", color="white", fontsize=9)
    ax2.legend(facecolor="#1a1a3a", edgecolor="#333355", labelcolor="white", fontsize=8)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Reconstruction plot saved to {save_path}")

    return fig
