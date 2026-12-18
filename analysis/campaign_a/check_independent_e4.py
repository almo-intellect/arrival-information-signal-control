"""Second, separately written computation of E4's primary results (pandas, scipy). python check_independent_e4.py <runs.jsonl>"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
d = pd.DataFrame([{k: r[k] for k in ('arm', 'condition', 'scenario', 'seed', 'wait')} for r in map(json.loads, open(sys.argv[1], encoding='utf-8')) if r['arm'].startswith(('timestral', 'compact', 'none', 'city'))])
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'e4.json'), encoding='utf-8'))
rng, ps = np.random.default_rng(5), []
for r in R['primary']:
    n = 20 if r['network'] in ('base', 'long') else 10
    w = d[(d.condition == r['network']) & (d.seed <= n)].pivot_table(index=['scenario', 'seed'], columns='arm', values='wait')
    x = 100 * (w[r['x']] - w[r['y']]) / w['none/h20']; x = x.dropna(); p = stats.wilcoxon(x).pvalue; ps.append(p)
    groups = [g.values for _, g in x.groupby(level='scenario')]
    b = np.array([np.concatenate([rng.choice(g, len(g)) for g in groups]).mean() for _ in range(5000)]); b = b.mean() + (b - b.mean()) * np.sqrt(n / (n - 1))
    print(r['network'], len(x), f"d {x.mean():+.3f} (stored {r['d']:+.3f})", 'CI', np.percentile(b, [2.5, 97.5]).round(2), 'stored', np.round(r['ci95'], 2), f"p {p:.5f} (stored {r['p']:.5f})", f"waits {w[r['x']].mean():.4f} {w[r['y']].mean():.4f} {w['none/h20'].mean():.4f}")
o = np.argsort(ps); run, adj = 0, {}
for k, i in enumerate(o): run = max(run, min(1, (len(ps) - k) * ps[i])); adj[i] = run
print('Holm', [round(adj[i], 5) for i in range(len(ps))], 'stored', [round(r['holm'], 5) for r in R['primary']])
