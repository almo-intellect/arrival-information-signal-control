"""Shared figure style for the manuscript. Import it first in every figure script.

    from style import apply, C, WIDTH, save

Colours follow the Okabe-Ito colour-blind-safe palette and keep one meaning in every figure.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent

# one colour = one thing, everywhere
C = {
    "compact": "#0072B2",      # node-token transformer / approach-level forecaster trained on many layouts
    "earlier": "#E69F00",      # earlier network-token model (as re-run) / single-street model
    "foundation": "#009E73",   # zero-shot foundation model
    "reference": "#7F7F7F",    # simple reference forecasts, persistence, controller without forecast
    "published": "#000000",    # values taken from other papers (hollow markers)
    "site": "#CC79A7",         # models trained or fine-tuned on the target street
    "projection": "#D55E00",   # travel-time projection of upstream counts (no training)
    "shared": "#CC79A7",       # projection with the plans shared by the upstream signal (no training)
    "truth": "#000000",        # true vehicle positions (bound)
    "standard": "#E69F00",     # standard signal control, tuned
}
RESULTS = Path(os.environ.get("TRIAL_OUT") or Path(__file__).resolve().parents[3] / "analysis" / "campaign_b" / "results")  # result files of campaign B

OUT_DIR = Path(os.environ["TRIAL_OUT"]) if os.environ.get("TRIAL_OUT") else FIG_DIR
MM = 1 / 25.4
WIDTH = {"single": 90 * MM, "medium": 140 * MM, "double": 190 * MM}  # Elsevier column widths


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "grid.linewidth": 0.4,
        "grid.color": "#D9D9D9",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name):
    """Write <name>.png (300 dpi) and <name>.pdf into the figures folder (or the trial folder)."""
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}")
    plt.close(fig)
    return OUT_DIR / f"{name}.png"
