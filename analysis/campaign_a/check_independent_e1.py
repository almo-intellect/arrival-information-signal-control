"""Second, separately written computation of E1's key numbers (pandas, own bootstrap). python check_independent_e1.py <heldout folder>"""
import json, os, sys
import numpy as np, pandas as pd
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'e1.json'), encoding='utf-8'))
def frame(name):
    z = np.load(os.path.join(sys.argv[1], name + '.npz')); y = z['truth'].astype(float)[:, :4].sum(1)
    return pd.DataFrame({'hour': z['hour'], 'bin': z['ends'][:, 1], 'model': abs(z['compact'][:, 1] - y), 'fm': abs(z['timestral-123M-far-mean'][:, 1] - y), 'ridge': abs(z['ridge'][:, 1] - y)})
d = frame('general'); h = d.groupby('hour')[['model', 'fm', 'ridge']].mean(); diff = h.model - h.fm
rng = np.random.default_rng(1); b = np.array([rng.choice(diff.values, len(diff)).mean() for _ in range(20000)])
p = R['primary']
print('test hours:', len(h), 'hours', round(h.model.mean(), 4), round(h.fm.mean(), 4), 'difference', round(diff.mean(), 4), 'own bootstrap', np.percentile(b, [2.5, 97.5]).round(4), '| stored', round(p['difference'], 4), np.round(p['ci95'], 4), '| hours better', int((diff < 0).sum()), p['hours_compact_better'])
w = d[d.bin >= 360].groupby('hour')[['model', 'fm']].mean(); print('30 min of history:', w.mean().round(4).to_dict(), 'stored', round(p['warm']['compact'], 4), round(p['warm']['timestral_123M'], 4))
worst = 0
for r in R['secondary']:
    s = frame(r['dataset']); g = s.groupby('hour')[['model', 'fm']].mean(); worst = max(worst, abs(g.model.mean() - r['compact']), abs(g.fm.mean() - r['timestral_123M']), abs((g.model < g.fm).sum() - r['hours_compact_better']))
print('14 conditions: largest deviation', worst)
