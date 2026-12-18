"""Independent recomputation of campaign A's key numbers; shares no code with stats.py"""
import json, itertools, sys, numpy as np
from scipy.stats import wilcoxon
W = {}
for l in open(sys.argv[1], encoding='utf-8'):  # campaign A's runs.jsonl
    r = json.loads(l); W[r['arm'], r['condition'], r['scenario'], r['seed']] = r['wait']
S = list(itertools.product(('moderate', 'heavy', 'rush'), range(1, 6)))
def vec(arm, c):
    if c in ('miss20', 'far_dead') and arm.startswith(('none', 'pressure')): c = 'base'
    return np.array([W[arm, c, sc, s] for sc, s in S])
def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (len(p) - k) * p[i])); out[i] = m
    return out
seven = ['base', 'short', 'long', 'slow', 'fast', 'mixed', 'six']; nine = seven + ['miss20', 'far_dead']; turns = ['turns20', 'turns35', 'mixed_turns', 'cross1_turns', 'wide_turns']
def table(x, y, conds):
    d = {c: 100 * (vec(x, c) - vec(y, c)) / vec('none/h20', c) for c in conds}
    p = holm(np.array([wilcoxon(v, method='exact').pvalue for v in d.values()]))
    return {c: (float(v.mean()), float(q), int((v < 0).sum())) for (c, v), q in zip(d.items(), p)}
mine = {'primary_projection_vs_compact': table('projection/h25/w0.5', 'compact/h25/w0.5', nine), 'horizon_matched_compact': table('compact/h25/w0.5', 'none/h25', seven),
        'horizon_none': table('none/h25', 'none/h20', seven), 'compact/h25/w0.5 vs none/h20': table('compact/h25/w0.5', 'none/h20', nine + turns), 'projection/h25/w0.5 vs none/h20': table('projection/h25/w0.5', 'none/h20', nine + turns)}
F = json.load(open('results/campaign_a.json'))['families']; worst = 0
for name, t in mine.items():
    for r in F[name]['rows']:
        a = t[r['condition']]; worst = max(worst, abs(a[0] - r['d']), abs(a[1] - r['holm'])); assert a[2] == r['wins']
print('largest difference between the two computations:', worst)
chg = lambda x, y, cs: {c: round(float(100 * (vec(x, c).mean() / vec(y, c).mean() - 1)), 1) for c in cs}
print('change of the mean wait, compact vs none/h20:', chg('compact/h25/w0.5', 'none/h20', nine + turns))
print('compact vs none at equal 25 s:', chg('compact/h25/w0.5', 'none/h25', seven + turns))
print('projection vs none/h20:', chg('projection/h25/w0.5', 'none/h20', nine + turns))
print('share of the compact gain reached by the projection:', {c: round(float((vec('none/h20', c).mean() - vec('projection/h25/w0.5', c).mean()) / (vec('none/h20', c).mean() - vec('compact/h25/w0.5', c).mean())), 2) for c in nine + turns})
