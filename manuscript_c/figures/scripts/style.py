"""Shared figure style for the manuscript. Import it first in every figure script.

    from style import apply, C, WIDTH, save

Copied from manuscript_short/figures/scripts/style.py for the new paper (manuscript_c); same sizes and fonts.
Colours follow the Okabe-Ito colour-blind-safe palette and keep one meaning in every figure.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent  # manuscript_c/figures

# one colour = one thing, in every figure of this paper (fixed here; figure scripts must not redefine these meanings)
C = {
    "none": "#7F7F7F",         # controller without a forecast (reference)
    "compact": "#0072B2",      # the trained transformer (with or without its data link: tell variants apart by line style)
    "shared": "#CC79A7",       # travel-time projection with the plans shared by the upstream signal (no training)
    "projection": "#D55E00",   # 1-s travel-time projection of upstream counts (no training)
    "oracle": "#009E73",       # rollout oracle: exact arrivals given the plans the signals are carrying out
    "truth": "#000000",        # true vehicle positions (never called a bound)
    "cv": "#E69F00",           # connected vehicles (shares told apart by line style or marker)
    "clairvoyant": "#56B4E9",  # clairvoyant reference of the isolated signals
    "standard": "#7F7F7F",     # standard signal control (fixed-time, time-of-day, actuated): grey, told apart by marker
}
# policies are told apart by line style, never by colour: P0 dashed, P1 solid
LINESTYLE = {"P0": (0, (4, 2)), "P1": "solid", "P3": (0, (1, 1.5)), "P4": (0, (6, 2, 1, 2))}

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
