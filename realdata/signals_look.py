"""
Look at the signal: stop-line crossings of non-slip vehicles per approach over time, and stopped vehicles
at the queue head (rented machine).

    python -I signals_look.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import ssh_files  # noqa: E402
from trajectories import approach_paths, crossings  # noqa: E402

COLORS = {"E": "C0", "W": "C1", "S": "C2", "N": "C3"}


def main(root, work):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geo = json.load(open(os.path.join(work, "geometry.json")))
    files = ssh_files(root)
    fig, axes = plt.subplots(len(files), 1, figsize=(20, 3.2 * len(files)))
    for ax, f in zip(axes, files):
        name = os.path.basename(f)[9:-4]
        paths = approach_paths(f, geo)
        for i, (a, p) in enumerate(paths.items()):
            c = crossings(p[~p.slip], 0.0)
            ax.plot(c.t, np.full(len(c), i) + np.random.default_rng(0).uniform(-0.25, 0.25, len(c)), "|", color=COLORS[a], ms=8)
            head = p[(~p.slip) & (p.d >= 0) & (p.d < 8) & (p.v < 1.39)]
            ax.plot(head.t, np.full(len(head), i + 0.4), ".", color="k", ms=1)
            print(f"{name} {a}: {len(c)} stop-line crossings (non-slip); slip vehicles {p[p.slip].track.nunique()}")
        ax.set_yticks(range(4))
        ax.set_yticklabels(list(paths))
        ax.set_xlim(0, 880)
        ax.grid(axis="x", alpha=0.3)
        ax.set_xticks(np.arange(0, 880, 20), minor=True)
        ax.set_title(f"{name}: stop-line crossings (bars) and vehicles stopped within 8 m of the stop line (dots)")
    fig.savefig(os.path.join(work, "figures", "signals_look.png"), dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
