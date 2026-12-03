"""PAT-347 candidate B: earlier path vs recent state for self-history analog retrieval on real recordings (task selection 892f2c80,
approved 2026-12-04: electronic circuit R1 + UEA EigenWorms; the double pendulum is deferred until a data source is settled).
Registered before any result. Same retrieval, arms, grids, metric scale and gate structure as candidate A (pat347/pa_partial.py:
recent-32 pool K = 100, simplex logits, path = + lam * (-d_old64), lam = sigma_l * {0,.25,.5,1,2,4}, temp tau in {1,.25,.5,.75,2,4},
H = 128, every channel standardised by the recent 512 steps, target = channel 0).
Data:
  circuit   Vera-Avila et al. 2020 (Zenodo 3521009), network R1: 303 recordings ST_{coupling}_{rep}.dat, 30000 x 28 node voltages.
            partial = node 0 only; more = all 28 nodes (each node is itself only partially observed: one voltage per oscillator).
  worms     UEA EigenWorms (TRAIN + TEST, 259 worms, 6 eigenworm amplitudes x 17984); NOT the file Panda used (Ahamed et al.,
            unavailable). partial = amplitude 1 only; more = all 6. No differencing.
Windows: per recording, seeded (seed 0, recordings in sorted order) window ends t_e ~ U[2048, T - 128]: circuit 2, worms 4 per
  recording. Windows whose recent-512 std of channel 0 is < 1e-6 are excluded (counted) -- added after candidate A, where 7 such
  windows dominated the test mean.
Recording split (seeded permutation, seed 0): 20% calibration (sigma_l), 40% val, 40% test. Val first; test only if the val gate
  passes for that dataset, with the val-selected values locked.
Gate B (per dataset, exploratory): as Gate A -- partial: path vs base mean MSE <= -3% with recording-level bootstrap CI upper < 0 and
  path vs temp CI upper < 0; and the `more` condition does NOT reach the same criterion.
usage: .venv/bin/python pat347/pb_real.py DATASET OUT_CSV [SPLIT=val]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pat347.pa_partial import LONG, PRED, pool_logits, run_window, window  # noqa: E402

RD = 'pat_data/real'
NWIN = {'circuit': 2, 'worms': 4}


def load(ds):
    if ds == 'circuit':
        fs = sorted(glob.glob(f'{RD}/circuit/ST_*.dat'))
        return [(os.path.basename(f), np.loadtxt(f, dtype=np.float32)) for f in fs]
    recs = []
    for part in ('TRAIN', 'TEST'):
        lines = open(f'{RD}/worms/EigenWorms_{part}.ts').read().split('@data')[1].strip().splitlines()
        for i, ln in enumerate(lines):
            dims = ln.split(':')[:-1]                                          # last field = class label
            recs.append((f'{part}{i:03d}', np.stack([np.array(d.split(','), dtype=np.float32) for d in dims], 1)))
    return recs


def split_of(names):
    perm = np.random.default_rng(0).permutation(len(names))
    n = len(names)
    lab = np.empty(n, dtype=object)
    lab[perm[: int(0.2 * n)]] = 'calib'; lab[perm[int(0.2 * n): int(0.6 * n)]] = 'val'; lab[perm[int(0.6 * n):]] = 'test'
    return dict(zip(names, lab))


def main():
    ds, out_csv = sys.argv[1], sys.argv[2]
    SPLIT = sys.argv[3] if len(sys.argv) > 3 else 'val'
    recs = load(ds)
    spl = split_of([n for n, _ in recs])
    rng = np.random.default_rng(0)
    wins, excl = [], 0
    for name, x in recs:
        T = len(x)
        for _ in range(NWIN[ds]):
            te = int(rng.integers(LONG, T - PRED + 1))
            if x[te - 512:te, 0].std() < 1e-6:
                excl += 1
                continue
            wins.append((name, te, x))
    print(f'{ds}: {len(recs)} recordings, shape {recs[0][1].shape}, {len(wins)} windows ({excl} excluded, flat channel 0)', flush=True)
    conds = {'partial': [0], 'more': None}
    sig = {}
    for c, obs in conds.items():
        s = []
        for name, te, x in wins:
            if spl[name] != 'calib':
                continue
            z = (x - x[te - 512:te].mean(0)) / (x[te - 512:te].std(0) + 1e-8)
            W = window(z, te, obs if obs is not None else list(range(z.shape[1])))
            s.append(np.std(pool_logits(W['rec'])[1]))
        sig[c] = float(np.median(s))
    print(f'sigma_l {sig}', flush=True)
    rows = []
    for n, (name, te, x) in enumerate(wins):
        if spl[name] != SPLIT:
            continue
        z = (x - x[te - 512:te].mean(0)) / (x[te - 512:te].std(0) + 1e-8)
        for c, obs in conds.items():
            res, sl = run_window(z, te, obs if obs is not None else list(range(z.shape[1])), sig[c])
            for (arm, v), (m0, ma) in res.items():
                rows.append((name, 0, te, c, arm, v, m0, ma, sl))
    df = pd.DataFrame(rows, columns=['system', 'traj', 't_end', 'cond', 'arm', 'value', 'mse0', 'mse_all', 'std_l'])
    df.to_csv(out_csv, index=False)
    print('saved', out_csv, len(df), flush=True)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
