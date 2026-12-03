"""PAT-347 candidate A report: selection on val (mean channel-0 MSE, argmin, ties -> earlier grid point), system-level bootstrap
(2000 resamples) of the relative mean-MSE difference, Gate A as registered in pat347/pa_partial.py.
usage: .venv/bin/python pat347/pa_report.py RETR_CSV [PANDA_CSV]"""
import sys

import numpy as np
import pandas as pd

from pat347.pa_partial import G, TAU

LOCK = {'partial': {'path': 1.0, 'temp': 1.0}, 'full': {'path': 2.0, 'temp': 2.0}} if '--lock' in sys.argv else None   # val-selected (A test run)
for a in sys.argv:
    if a.startswith('--lockjson='):                                          # val-selected values of B (json file)
        import json
        LOCK = json.load(open(a.split('=', 1)[1]))
args = [a for a in sys.argv[1:] if not a.startswith('--lock')]
df = pd.read_csv(args[0])
if len(args) > 1:
    df = pd.concat([df, pd.read_csv(args[1])])
df['key'] = df.system + '/' + df.traj.astype(str) + '/' + df.t_end.astype(str)


def boot(a, b, sysn, n=2000):
    """relative difference of means a/b - 1, bootstrap over systems."""
    u, inv = np.unique(sysn, return_inverse=True)
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    idx = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    d = sa[idx].sum(1) / sb[idx].sum(1) - 1
    return float(sa.sum() / sb.sum() - 1), *np.percentile(d, [2.5, 97.5])


def f(t):
    return f'{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]'


C2 = [c for c in df.cond.unique() if c != 'partial'][0]                     # 'full' (A) or 'more' (B)
res = {}
for c in ('partial', C2):
    d = df[df.cond == c]
    piv = d.pivot_table(index='key', columns=['arm', 'value'], values='mse0')
    sysn = piv.index.str.split('/').str[0].values
    base = piv[('base', 0.0)].values
    sel = {}
    for arm, grid in (('path', G), ('temp', TAU)):
        m = [piv[(arm, float(v))].mean() for v in grid]
        sel[arm] = LOCK[c][arm] if LOCK else float(grid[int(np.argmin(m))])
        print(f'[{c}] {arm} val curve ' + ', '.join(f'{v}:{x:.4f}' for v, x in zip(grid, m)) + f' -> {sel[arm]}')
    pa, te = piv[('path', sel['path'])].values, piv[('temp', sel['temp'])].values
    r = dict(n=len(piv), systems=len(set(sysn)), base=float(base.mean()), path_vs_base=boot(pa, base, sysn), path_vs_temp=boot(pa, te, sysn),
             temp_vs_base=boot(te, base, sysn), full96_vs_base=boot(piv[('full96', 0.0)].values, base, sysn))
    print(f'[{c}] {r["n"]} windows / {r["systems"]} systems | base MSE0 {r["base"]:.4f} | path(g={sel["path"]}) vs base {f(r["path_vs_base"])} | '
          f'vs temp(tau={sel["temp"]}) {f(r["path_vs_temp"])} | temp vs base {f(r["temp_vs_base"])} | full96 vs base {f(r["full96_vs_base"])}')
    print(f'[{c}] recent-window sweep (mean MSE0): ' + ', '.join(f'w={int(w)} {piv[("recent_w", float(w))].mean():.4f}' for w in (8, 16, 32, 64, 96)))
    if ('panda', 0.0) in piv:
        pv = piv[('panda', 0.0)].dropna()
        k = pv.index
        print(f'[{c}] Panda zero-shot (ctx 512) MSE0 mean {pv.mean():.4f} median {pv.median():.4f} | base median {piv.loc[k, ("base", 0.0)].median():.4f} | frac Panda better {(pv.values < piv.loc[k, ("base", 0.0)].values).mean():.3f} | base vs Panda {f(boot(piv.loc[k, ("base", 0.0)].values, pv.values, sysn[np.isin(piv.index, k)]))}')
    r['selected'] = sel
    res[c] = r
p = res['partial']['path_vs_base']; pt = res['partial']['path_vs_temp']; fu = res[C2]['path_vs_base']
part_ok = p[0] <= -0.03 and p[2] < 0 and pt[2] < 0
full_also = fu[0] <= -0.03 and fu[2] < 0
print(f'Gate: partial criterion {part_ok}; {C2} reaches the same criterion {full_also} -> {"PASS" if part_ok and not full_also else "FAIL"}')
