"""PAT-347 candidate C report: test RMSE ratios with a moving-block bootstrap (block 512, 2000 resamples) and Gate C as registered in
pat347/sc_sysid.py. usage: python pat347/sc_report.py OUT_DIR"""
import glob
import json
import sys

import numpy as np

od = sys.argv[1]


def boot(a, b, ref, L=512, n=2000):
    ea, eb = (a - ref) ** 2, (b - ref) ** 2
    N = len(ea)
    st = np.random.default_rng(0).integers(0, N - L + 1, (n, int(np.ceil(N / L))))
    idx = (st[:, :, None] + np.arange(L)).reshape(n, -1)[:, :N]
    d = np.sqrt(ea[idx].mean(1) / eb[idx].mean(1)) - 1
    return float(np.sqrt(ea.mean() / eb.mean()) - 1), *np.percentile(d, [2.5, 97.5])


def f(t):
    return f'{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]'


out = {}
for sysn in ('boucwen', 'silverbox'):
    try:
        r = json.load(open(f'{od}/{sysn}_res.json'))
    except FileNotFoundError:
        continue
    print(f'== {sysn}: sigma_l {r["sigma_l"]:.3f} selected {r["selected"]}')
    print('  val RMSE ' + ', '.join(f'{k} {v:.3e}' for k, v in r['val'].items()))
    pooled = {k: [] for k in ('base', 'path', 'temp', 'ref')}
    out[sysn] = {}
    for fn in sorted(glob.glob(f'{od}/{sysn}_*_test.npz')):
        d = np.load(fn)
        name = fn.split(f'{sysn}_')[1].replace('_test.npz', '')
        pb, pt = boot(d['path'], d['base'], d['ref']), boot(d['path'], d['temp'], d['ref'])
        out[sysn][name] = dict(path_vs_base=pb, path_vs_temp=pt, rmse={a: float(np.sqrt(np.mean((d[a] - d['ref']) ** 2))) for a in ('base', 'path', 'temp')})
        print(f'  test {name}: RMSE base {out[sysn][name]["rmse"]["base"]:.3e} path {out[sysn][name]["rmse"]["path"]:.3e} temp {out[sysn][name]["rmse"]["temp"]:.3e} | '
              f'path vs base {f(pb)} | path vs temp {f(pt)}')
        for k in pooled:
            pooled[k].append(d[k])
    if sysn == 'silverbox' and pooled['ref']:
        P = {k: np.concatenate(v) for k, v in pooled.items()}
        out[sysn]['pooled'] = dict(path_vs_base=boot(P['path'], P['base'], P['ref']))
        print(f'  pooled path vs base {f(out[sysn]["pooled"]["path_vs_base"])}')
if 'boucwen' in out and 'silverbox' in out:
    bw = all(v['path_vs_base'][0] <= -0.03 and v['path_vs_base'][2] < 0 and v['path_vs_temp'][2] < 0 for v in out['boucwen'].values())
    sb = out['silverbox']['pooled']['path_vs_base']
    sb_reach = sb[0] <= -0.03 and sb[2] < 0
    print(f'Gate C: Bouc-Wen criterion {bw}; Silverbox reaches the same {sb_reach} -> {"PASS" if bw and not sb_reach else "FAIL"}')
json.dump(out, open(f'{od}/sc_report.json', 'w'), indent=1)
