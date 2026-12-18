"""Second, separately written computation of E5's key numbers (scipy instead of the project's own functions). python check_independent_e5.py <runs.jsonl>"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
d = pd.DataFrame([json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()])
d = d[d.seed <= 5]  # seeds 101 to 103 belong to the tuning runs
w = d.pivot_table(index=['condition', 'scenario', 'seed'], columns='arm', values='wait', aggfunc='first')
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'e5.json'), encoding='utf-8'))
suffix = lambda m: m + '/h25/w0.5'
def base(c):  # controllers without a forecast never read the loops: the fault rows use the intact run
    return w.loc['base' if c in ('miss20', 'far_dead') else c]['none/h20']
def change(kind, c):
    stem, chk = (kind.replace('+check', ''), '+check') if kind.endswith('+check') else (kind, '')
    out = []
    for s in range(5):
        a, b = w.loc[c][suffix(f'{stem}_s{s}{chk}')], base(c)
        assert len(a.dropna()) == 15 and len(b.dropna()) == 15
        out.append(100 * (a.mean() / b.mean() - 1))
    return np.array(out)
worst = 0
for kind, rows in R['levels'].items():
    for r in rows:
        x = change(kind, r['condition']); half = stats.t.ppf(.975, 4) * x.std(ddof=1) / 5 ** .5; p = stats.ttest_1samp(x, 0).pvalue
        worst = max(worst, abs(x.mean() - r['mean']), abs(x.std(ddof=1) - r['seed_sd']), abs(x.mean() - half - r['ci95_seeds'][0]), abs(x.mean() + half - r['ci95_seeds'][1]), abs(p - r['p']))
print('levels: largest deviation', worst)
pairs = {'many_layouts_minus_one_street': ('general', 'single'), 'with_minus_without_travel_time': ('general', 'notime'), 'turning_minus_general_model': ('turns+check', 'general+check'), 'turning_model_with_minus_without_input9': ('turns+check', 'turnsnoside+check')}
worst = 0
for name, rows in R['between'].items():
    a, b = pairs[name]; ps = []
    for r in rows:
        x, y = change(a, r['condition']), change(b, r['condition']); t = stats.ttest_ind(x, y, equal_var=False); ci = t.confidence_interval(.95); ps.append(t.pvalue)
        worst = max(worst, abs(x.mean() - y.mean() - r['difference']), abs(t.pvalue - r['p']), abs(ci.low - r['ci95'][0]), abs(ci.high - r['ci95'][1]))
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for k, i in enumerate(order): run = max(run, min(1, (len(ps) - k) * ps[i])); adj[i] = run
    worst = max(worst, max(abs(adj[i] - rows[i]['holm']) for i in range(len(ps))))
print('differences: largest deviation', worst)
x, y = change('general', 'base'), change('general', 'far_dead')
print('intact loops', x.round(2), x.mean().round(2), '| dead upstream loops', y.round(2), y.mean().round(2), '| paired difference by training seed', (y - x).round(2), 'mean', (y - x).mean().round(2), 'p', stats.ttest_rel(y, x).pvalue.round(4))
x1, y1 = change('single', 'base'), change('single', 'far_dead')
print('single-street: intact', x1.mean().round(2), 'dead', y1.mean().round(2), 'difference', (y1 - x1).mean().round(2), 'p', stats.ttest_rel(y1, x1).pvalue.round(4))
z = change('general', 'miss20'); print('missing 20%:', z.mean().round(2), 'difference', (z - x).mean().round(2), 'p', stats.ttest_rel(z, x).pvalue.round(4))
