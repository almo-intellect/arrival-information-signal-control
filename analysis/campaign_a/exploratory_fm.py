"""Foundation model against the simple forecasts (not in the protocol, added after E4's main result had been seen): the 15 runs with seeds 1 to 5
that both have. python exploratory_fm.py <runs.jsonl>  ->  results/exploratory_fm.json"""
import json, os, sys
import stats as s
runs, out = s.Runs(sys.argv[1]), {}
for fm in ("timestral-123M+check/h25/w0.5", "timestral-123M/h25/w0.5"):
    if runs.waits(fm, "slow") is None:
        continue
    for other in ("projection/h25/w0.5", "recent/h25/w0.5", "ridge/h25/w0.5"):
        f = s.family(runs, [(fm, other)], ["base", "long", "slow"]); out[f"{fm} minus {other}"] = f
        for r in f["rows"]: print(f"{fm[:22]} - {other[:10]} {r['condition']:5} d {r['d']:+.2f} {[round(v, 2) for v in r['ci95']]} {r['wins']}/{r['losses']} p {r['p']:.4f} Holm {r['holm']:.4f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exploratory_fm.json"), "w"), indent=1)

# added on 2026-12-17 after the secondary results had been seen: both models without the online check, on the 30 runs they share per network
import stats_fm
out["without the check"] = []
for net in stats_fm.NETS:
    for x, y, label in (("timestral-123M/h25/w0.5", "compact/h25/w0.5", "foundation minus multi-layout, both without check"), ("timestral-123M/h25/w0.5", "none/h20", "foundation without check minus none"),
                        ("timestral-123M/h25/w0.5", "compact+check/h25/w0.5", "foundation without check minus multi-layout with check")):
        r = stats_fm.compare(runs, x, y, net, range(1, 11))
        if r:
            r.update(x=x, y=y, network=net, label=label); out["without the check"].append(r)
            print(f"{label:58} {net:5} n {r['n']} waits {r['mean_wait_x']:.3f} {r['mean_wait_y']:.3f} d {r['d']:+.2f} {[round(v, 2) for v in r['ci95']]} {r['wins']}/{r['losses']} p {r['p']:.4f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exploratory_fm.json"), "w"), indent=1, default=float)
