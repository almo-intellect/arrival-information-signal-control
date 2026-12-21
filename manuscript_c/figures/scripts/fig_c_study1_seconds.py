"""Figure 6: Study 1, each forecast minus no forecast by demand level, seconds per vehicle (simulation; seven streets; P0).

Post hoc means, no intervals: for each street and level, the mean over seeds of the paired difference
(arm minus none, same street, level and seed) in after.all.delay; then the mean over the seven streets.
This is the computation of analysis/stage0/stage0a.py, run on the repeated per-run file of deviation 1:
    RD2002-exp/vast_results/rerun2/analysis/campaign_b_input_dev1/main.jsonl
Its non-truth rows equal the stored ones; its truth rows are the repeated runs (fixed code).

Before plotting, the script checks that
  (1) every non-truth row of the repeated file equals the stored row (vast_results/campaign_b/test_extended/main.jsonl);
  (2) the non-truth seconds reproduce the rows of analysis/stage0/stage0a_out.md to 2 decimals;
  (3) the stored (faulty) truth rows reproduce stage0a_out.md's truth row, so seeds and field are the same.
Seeds: every seed in the file for these arms, 201-220 (stage0a.py's pairs() used all seeds present).

    set PYTHONDONTWRITEBYTECODE=1 && python fig_c_study1_seconds.py
Writes figures/fig_c_study1_seconds.png/.pdf and figures/fig_c_study1_seconds.data.json.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import apply, C, LINESTYLE, WIDTH, save, FIG_DIR, MM  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

import os  # noqa: E402  release copy: the paths below are repository-relative or from $RUN_RESULTS (were workstation paths)
RUNS = os.environ.get("RUN_RESULTS", "vast_results")   # the authors' per-run results (not in this repository)
ROOT = Path(__file__).resolve().parents[3]
NEW_DIR = f"{RUNS}/rerun2/analysis/campaign_b_input_dev1"
OLD_DIR = f"{RUNS}/campaign_b/test_extended"
STAGE0A = str(ROOT / "analysis/stage0/stage0a_out.md")
CAMPB_DEV1 = str(ROOT / "analysis/campaign_b/results/campaign_b_dev1.json")

LEVELS = ["x40", "x55", "x70", "x85", "x100"]
PCT = [40, 55, 70, 85, 100]
SEEDS = list(range(201, 221))
# arms drawn: the forecasts of Table 8 and true positions (key in arms.json, label, colour key, marker, stage0a row name)
ARMS = [
    ("shared", "Shared plans", "shared", "s", "shared plans"),
    ("projection", "Projection", "projection", "^", "projection"),
    ("compact", "Transformer", "compact", "o", "transformer"),
    ("truth", "True positions", "truth", "D", "true positions"),
]


def load(path):
    D = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            D[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r
    return D


def delay(r):
    return r["after"]["all"]["delay"]


def by_level(D, arm, ref, streets, seeds):
    out = {}
    for lv in LEVELS:
        per_street = []
        for s in streets:
            diffs = [delay(D[(arm, s, lv, k)]) - delay(D[(ref, s, lv, k)]) for k in seeds if (arm, s, lv, k) in D]
            assert len(diffs) == len(seeds), (arm, s, lv, len(diffs))
            per_street.append(st.mean(diffs))
        out[lv] = st.mean(per_street)
    return out


def stage0a_rows():
    rows = {}
    for line in open(STAGE0A, encoding="utf-8"):
        m = re.match(r"\| ([a-z ]+) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \|", line)
        if m:
            rows[m.group(1)] = [float(m.group(i)) for i in range(2, 7)]
    return rows


def main():
    A = json.load(open(f"{NEW_DIR}/arms.json", encoding="utf-8"))
    streets = A["streets"]
    NEW = load(f"{NEW_DIR}/main.jsonl")
    OLD = load(f"{OLD_DIR}/main.jsonl")

    # check 1: non-truth rows identical; truth rows differ
    same = diff = 0
    for k, r in NEW.items():
        if json.dumps(r, sort_keys=True) == json.dumps(OLD[k], sort_keys=True):
            same += 1
        else:
            diff += 1
            assert k[0] == A["truth"], k
    assert set(NEW) == set(OLD)

    # check 2 and 3: reproduce stage0a_out.md
    ref_rows = stage0a_rows()
    check = {}
    for key, label, _, _, row in ARMS:
        D = OLD if key == "truth" else NEW  # truth: the stored (faulty) rows reproduce stage0a's truth row
        v = by_level(D, A[key], A["none"], streets, SEEDS)
        got = [round(v[lv], 2) for lv in LEVELS]
        ok = all(abs(g - e) < 0.0051 for g, e in zip(got, ref_rows[row]))
        check[label + (" (stored, faulty)" if key == "truth" else "")] = {"computed_2dp": got, "stage0a_out": ref_rows[row], "match": ok}
        assert ok, (label, got, ref_rows[row])
    # the same means on seeds 201-210 only, to show which seed set stage0a used
    seeds10 = {}
    for key, label, _, _, _ in ARMS:
        v = by_level(NEW, A[key], A["none"], streets, list(range(201, 211)))
        seeds10[label] = [round(v[lv], 3) for lv in LEVELS]

    # plotted values: repeated file, seeds 201-220
    values = {}
    for key, label, _, _, _ in ARMS:
        v = by_level(NEW, A[key], A["none"], streets, SEEDS)
        values[label] = [v[lv] for lv in LEVELS]
    none_mean = {}
    for seeds, tag in ((SEEDS, "201-220"), (list(range(201, 211)), "201-210")):
        none_mean[tag] = [st.mean(st.mean(delay(NEW[(A["none"], s, lv, k)]) for k in seeds) for s in streets) for lv in LEVELS]
    # truth before deviation 1 (stored, faulty), for the record only (not plotted)
    tb = by_level(OLD, A["truth"], A["none"], streets, SEEDS)
    truth_before = [tb[lv] for lv in LEVELS]
    t_minus_c = {lv: by_level(NEW, A["truth"], A["compact"], streets, SEEDS)[lv] for lv in LEVELS}

    # cross-check of the repeated truth rows against campaign_b_dev1.json (levels block: seeds 201-210, 350 runs)
    cb = json.load(open(CAMPB_DEV1, encoding="utf-8"))["levels"]
    cb_truth = [cb["truth/h40/w1/aydt3"]["by_load"][lv] - cb["none/h25/w1/aydt2"]["by_load"][lv] for lv in LEVELS]
    v10 = by_level(NEW, A["truth"], A["none"], streets, list(range(201, 211)))
    assert all(abs(v10[lv] - x) < 1e-6 for lv, x in zip(LEVELS, cb_truth)), "truth rows differ from campaign_b_dev1.json"

    # ------------------------------------------------------------------ plot
    apply()
    fig, ax = plt.subplots(figsize=(WIDTH["single"], 64 * MM))
    ax.axhline(0, color=C["none"], lw=0.8, zorder=1)
    ax.text(41, 0.18, "No forecast", fontsize=7, color="#404040", ha="left", va="bottom")
    for key, label, ck, mk, _ in ARMS:
        y = values[label]
        ax.plot(PCT, y, color=C[ck], ls=LINESTYLE["P0"], lw=1.3, marker=mk, ms=4,
                mec="white", mew=0.6, zorder=3, label=label)
        ax.text(102.5, y[-1], label, fontsize=7, color="#262626", ha="left", va="center")
    ax.set_xticks(PCT)
    ax.set_xticklabels([f"{p}" for p in PCT])
    ax.set_xlim(37, 102)
    ax.set_ylim(-5, 5)
    ax.set_yticks(range(-4, 5, 2))
    ax.set_xlabel("Demand (% of capacity)")
    ax.set_ylabel("Arm minus no forecast (s/veh)")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.12, right=0.80, bottom=0.17, top=0.97)  # room for the end labels inside 90 mm
    out = save(fig, "fig_c_study1_seconds")

    data = {
        "figure": "Figure 6 (fig_c_study1_seconds)",
        "what": "Study 1 (simulation, SUMO 1.24; P0 = look-ahead controller without P1's rules; 7 streets): arm minus no forecast, "
                "seconds per vehicle, by demand level. Post hoc means: mean over the 7 streets of the mean over seeds of the paired "
                "difference in after.all.delay (same street, level, seed). No intervals.",
        "streets": streets,
        "levels_pct": PCT,
        "seeds": "201-220 (20 seeds; every seed of these arms in the file; the same seeds as analysis/stage0/stage0a_out.md)",
        "runs_per_arm_per_level": len(streets) * len(SEEDS),
        "arms": {label: A[key] for key, label, _, _, _ in ARMS},
        "reference_arm": A["none"],
        "plotted_seconds": {label: [round(x, 4) for x in values[label]] for label in values},
        "line_style": "all lines dashed (P0, style.LINESTYLE['P0']); colours style.C: shared, projection, compact, truth",
        "sources": {
            "per_run": NEW_DIR + "/main.jsonl (field after.all.delay); arms from arms.json in the same folder",
            "truth_rows": "repeated runs of deviation 1 (fixed code); non-truth rows equal the stored ones",
        },
        "checks": {
            "rows_identical_to_stored": same, "rows_differing_from_stored": diff,
            "rows_differing_are_all_truth": True,
            "reproduce_stage0a_out_md_seeds_201_220": check,
            "truth_201_210_equals_campaign_b_dev1_levels_by_load": True,
        },
        "for_the_record_not_plotted": {
            "same_means_on_seeds_201_210_only": seeds10,
            "none_delay_s_by_level": {k: [round(x, 2) for x in v] for k, v in none_mean.items()},
            "truth_minus_none_before_deviation_1_stored_faulty_201_220": [round(x, 4) for x in truth_before],
            "truth_minus_transformer_201_220": [round(t_minus_c[lv], 4) for lv in LEVELS],
        },
        "script": "manuscript_c/figures/scripts/fig_c_study1_seconds.py",
    }
    (FIG_DIR / "fig_c_study1_seconds.data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("wrote", out)
    print(json.dumps({"plotted": data["plotted_seconds"], "check": check, "seeds10": seeds10,
                      "none": data["for_the_record_not_plotted"]["none_delay_s_by_level"],
                      "truth_minus_transformer": data["for_the_record_not_plotted"]["truth_minus_transformer_201_220"]}, indent=1))


if __name__ == "__main__":
    main()
