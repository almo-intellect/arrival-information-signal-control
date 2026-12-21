"""
Deviation 1 (experiments/CAMPAIGN_C_DEVIATIONS.md, 2026-12-20): the Stage-2 analysis input with the repeated runs of the arms truth and
cv<p> in place of the original ones.

    python dev1_input.py <original analysis_input> <stage2_rerun1.jsonl> <rerun job list> <output folder>

Copies the six original result files and layout_stage2.json into the output folder, replacing every row whose job is in the re-run job
list by its repeated row (same position in the file). Refuses unless: the job list has exactly the 3,600 jobs of truth and cv<p>; every
job has exactly one original and one repeated row; each repeated row has the original's route file (SHA-256) and scenario; no other row
changes. Writes MANIFEST.sha256 and a short report (dev1_input_report.json) beside the files. The output folder must not exist.
"""
import hashlib
import json
import os
import shutil
import sys

FILES = ("stage2_isolated.jsonl", "stage2_primary.jsonl", "stage2_primary_oracle.jsonl", "stage2_secondary.jsonl",
         "stage2_standard.jsonl", "stage2_tod.jsonl")


def affected(arm):
    info = arm.split("/")[0]
    return info == "truth" or (info.startswith("cv") and info[2:].isdigit())


def key(r):
    return (r["arm"], r["condition"], r["scenario"], r["seed"])


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(src, rerun, jobs_path, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    jobs = {tuple(j) for j in json.load(open(jobs_path))}
    if len(jobs) != 3600 or not all(affected(j[0]) for j in jobs):
        raise SystemExit(f"the job list has {len(jobs)} jobs or holds an arm other than truth and cv<p>")
    new = {}
    for n, line in enumerate(open(rerun, encoding="utf-8"), 1):
        if line.strip():
            r = json.loads(line)
            k = key(r)
            if k in new:
                raise SystemExit(f"{rerun}:{n}: {k} twice")
            new[k] = (line if line.endswith("\n") else line + "\n", r)
    if set(new) != jobs:
        raise SystemExit(f"repeated rows: {len(new)}; missing {len(jobs - set(new))}, not in the job list {len(set(new) - jobs)}")
    os.makedirs(out)
    replaced, kept, report = 0, 0, {"files": {}}
    seen = set()
    for name in FILES:
        lines_out, rep = [], 0
        for line in open(os.path.join(src, name), encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = key(r)
            if k in jobs:
                if k in seen:
                    raise SystemExit(f"{name}: {k} twice in the original files")
                seen.add(k)
                line2, r2 = new[k]
                if r2.get("routes") != r.get("routes") or r2["scenario"] != r["scenario"]:
                    raise SystemExit(f"{k}: the repeated run has another route file or scenario")
                if not affected(r["arm"]):
                    raise SystemExit(f"{k}: not an arm of deviation 1")
                lines_out.append(line2); rep += 1
            else:
                if affected(r["arm"]):
                    raise SystemExit(f"{name}: {k} is an arm of deviation 1 but not in the job list")
                lines_out.append(line if line.endswith("\n") else line + "\n"); kept += 1
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines_out)
        replaced += rep
        report["files"][name] = {"rows": len(lines_out), "replaced": rep}
    if seen != jobs:
        raise SystemExit(f"{len(jobs - seen)} jobs of the list have no original row")
    shutil.copy2(os.path.join(src, "layout_stage2.json"), os.path.join(out, "layout_stage2.json"))
    report.update(replaced=replaced, kept=kept, source=src, rerun=rerun, rerun_sha256=sha(rerun), jobs_sha256=sha(jobs_path))
    with open(os.path.join(out, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        for name in FILES + ("layout_stage2.json",):
            f.write(f"{sha(os.path.join(out, name))}  {name}\n")
    json.dump(report, open(os.path.join(out, "dev1_input_report.json"), "w"), indent=1)
    print(f"{replaced} rows replaced, {kept} kept; {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
