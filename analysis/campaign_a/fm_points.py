"""Points of Figure 6 for the foundation model: the 15 runs with seeds 1 to 5, like every other point of the figure.
   python fm_points.py <runs.jsonl>  ->  results/fm_points.json"""
import json, os, sys
import numpy as np
import stats as s
runs, out = s.Runs(sys.argv[1]), {}
for arm in ("timestral-123M/h25/w0.5", "timestral-123M+check/h25/w0.5", "timestral-28M+check/h25/w0.5", "timestral-5M+check/h25/w0.5"):
    for c in ("base", "long", "slow"):
        r = s.compare(runs, arm, s.REF, c)
        if r:
            out.setdefault(arm, {})[c] = {"d": r["d"], "ci95": r["ci95"], "error": runs.mean_of(arm, c, lambda x: x["forecast_error"]["next_20s"]), "check_off": runs.mean_of(arm, c, lambda x: x["check_off"]) if "+check" in arm else None}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "fm_points.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
