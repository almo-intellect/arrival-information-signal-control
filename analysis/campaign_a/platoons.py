"""
Why does the foundation model cost more waiting than its error suggests? Stored 12-bin forecasts of E1 (added after E4's result had been seen).
For the approaches between signals: how much of the bin-to-bin variation of the true arrivals a forecast keeps (ratio of standard deviations over the
windows) and its correlation with the truth, for bins 1 to 4 (the next 20 s, the part the controller uses).
    python platoons.py <heldout folder>  ->  results/platoons.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
for name in ("base", "long", "slow", "short", "fast", "mixed", "six", "general"):
    z = np.load(os.path.join(sys.argv[1], name + ".npz")); y = z["truth"].astype(float)
    res = {}
    for k, label in (("compact|bins", "multi-layout"), ("timestral-123M-far-mean|bins", "foundation")):
        f = z[k].astype(float)
        # within a window: does the forecast put the vehicles into the right bin? share of the window's arrivals (60 s) assigned to the wrong bin
        total, ft = y.sum(1), f.sum(1); ok = (total > 0) & (ft > 0)
        shifted = 0.5 * np.abs(y[ok] / total[ok, None] - f[ok] / ft[ok, None]).sum(1)
        res[label] = {"sd_ratio": [float(f[:, b].std() / y[:, b].std()) for b in range(4)], "correlation": [float(np.corrcoef(f[:, b], y[:, b])[0, 1]) for b in range(4)],
                      "share_in_wrong_bin": float(shifted.mean()), "total_60s_mae": float(np.abs(ft - total).mean()), "next_20s_mae": float(np.abs(f[:, :4].sum(1) - y[:, :4].sum(1)).mean())}
    out[name] = res
    print(f"{name:8}", *(f"{l}: SD ratio {np.mean(r['sd_ratio']):.2f} {np.round(r['sd_ratio'], 2)}, correlation {np.mean(r['correlation']):.2f} {np.round(r['correlation'], 2)}, wrong bin {r['share_in_wrong_bin']:.3f}, 20-s error {r['next_20s_mae']:.2f} |" for l, r in res.items()))
json.dump(out, open(os.path.join(HERE, "results", "platoons.json"), "w"), indent=1)
