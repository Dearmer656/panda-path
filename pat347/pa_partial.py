"""PAT-347 candidate A: does the earlier path help analog retrieval under PARTIAL observation (dysts, Panda held-out systems)?
Task selection 892f2c80, approved by the user 2026-12-04 (order A -> B -> C; criteria structure of 779f08ac, lambda grid of d6afcdd8).
Registered before any result (this docstring is committed before the first run).

Data / windows: Panda test_zeroshot (final_base40 + final_skew40), identical window draw to pat347/p3_farhist.py: systems sorted,
  rng seed 0, up to 16 trajectories x 2 window ends t_e ~ U[2048, T - 128], forecast H = 128.
  Scale: every channel standardised with mean / std of x[t_e-512 : t_e] (as p3_farhist); metrics on that scale.
Systems split (seeded permutation, seed 0, of the sorted system list): 20% calibration (sigma_l only), 40% val, 40% test.
  This round runs calibration + val only; test runs only if the val gate passes (separate locked run).
Observation conditions:  partial = channel 0 only (input and target);  full = all channels as input, target channel 0
  (gate metric = MSE on channel 0 over the 128 steps in both conditions; all-channel MSE also reported for full).
Retrieval from the trajectory's own past (no training): window L = 96; candidate ends s with s >= 96 and s + H <= t_e
  (candidate prefix z[s-96:s], continuation V = z[s:s+H]); distances = RMS over the observed channels of z_query - z_cand:
  d_rec (last 32 steps), d_old (older 64 steps), d_full (96).
  base: pool = K = 100 candidates with the smallest d_rec; logit l_j = -d_rec_j / max(min_j d_rec, 1e-6) (simplex-style);
        pi = softmax(l); r = sum pi_j V_j.
  path (main arm):  score = l + lam f_old, f_old = -d_old, lam = sigma_l * g, g in (0, .25, .5, 1, 2, 4)
  temp (control):   score = tau l, tau in (1, .25, .5, .75, 2, 4)
  full96 (reported): pool and logits from d_full instead of d_rec (no tuning)
  recent-window sweep (diagnostic, no tuning): pool and logits from the last w steps, w in (8, 16, 32, 64, 96).
  sigma_l per condition = median over calibration windows of the population std of l over the pool.
  Selection per condition: val mean MSE, argmin, ties -> the earlier grid point (the no-op first).
Gate A (val; exploratory): PASS iff in the PARTIAL condition the val-selected path arm lowers the mean channel-0 MSE by >= 3% vs base
  with a system-level bootstrap (2000 resamples) 95% CI upper < 0, AND beats the val-selected temp control with CI upper < 0, AND in
  the FULL condition the same comparison (path vs base) does NOT reach >= 3% with CI upper < 0 (path gain specific to partial
  observation). Panda zero-shot (pat347/pa_panda.py, ctx 512) reported alongside, not gated.
usage: .venv/bin/python pat347/pa_partial.py OUT_CSV [SPLIT=val]
Locked test run (2026-12-04, after val Gate A PASS): SPLIT=test, same code; the report evaluates only the val-selected values
  (partial: path g=1.0, temp tau=1.0; full: path g=2.0, temp tau=2.0) -- pat347/pa_report.py --lock."""
import os
import sys

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panda.utils.eval_utils import get_eval_data_dict  # noqa: E402

LONG, PRED, NTRAJ, NWIN, L, REC, K = 2048, 128, 16, 2, 96, 32, 100
G = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TAU = (1.0, 0.25, 0.5, 0.75, 2.0, 4.0)
WS = (8, 16, 32, 64, 96)


def split_of(systems):
    perm = np.random.default_rng(0).permutation(len(systems))
    n = len(systems)
    lab = np.empty(n, dtype=object)
    lab[perm[: int(0.2 * n)]] = 'calib'; lab[perm[int(0.2 * n): int(0.6 * n)]] = 'val'; lab[perm[int(0.6 * n):]] = 'test'
    return dict(zip(systems, lab))


def softmax(a):
    a = a - a.max()
    e = np.exp(a)
    return e / e.sum()


def window(z, te, obs):
    """distances and continuations of all admissible candidates; z standardised [T, D]."""
    seg = sliding_window_view(z[:te], L + PRED, axis=0)                     # [n, D, L+PRED], start a -> s = a + L
    pre, V = seg[:, :, :L], seg[:, :, L:]
    q = z[te - L:te].T                                                        # [D, L]
    dif = (pre[:, obs] - q[obs][None]) ** 2                                   # [n, |obs|, L]
    rms = lambda sl: np.sqrt(dif[:, :, sl].mean((1, 2)))
    return dict(rec=rms(slice(L - REC, L)), old=rms(slice(0, L - REC)), full=rms(slice(0, L)),
                w={w: rms(slice(L - w, L)) for w in WS}, V=V)


def pool_logits(d):
    idx = np.argsort(d, kind='stable')[:K]
    return idx, -d[idx] / max(d[idx].min(), 1e-6)


def mse0(p, y):
    return float(np.mean((p[0] - y[0]) ** 2))


def run_window(z, te, obs, sigma_l):
    W = window(z, te, obs)
    Y = z[te:te + PRED].T                                                     # [D, H]
    idx, l = pool_logits(W['rec'])
    V = W['V'][idx]                                                           # [K, D, H]
    pred = lambda w: np.tensordot(w, V, 1)
    out = {('base', 0.0): pred(softmax(l))}
    f = -W['old'][idx]
    if sigma_l is not None:
        for g in G:
            out[('path', g)] = pred(softmax(l + sigma_l * g * f))
        for t in TAU:
            out[('temp', t)] = pred(softmax(t * l))
    i2, l2 = pool_logits(W['full'])
    out[('full96', 0.0)] = np.tensordot(softmax(l2), W['V'][i2], 1)
    for w in WS:
        i3, l3 = pool_logits(W['w'][w])
        out[('recent_w', float(w))] = np.tensordot(softmax(l3), W['V'][i3], 1)
    res = {k: (mse0(v, Y), float(np.mean((v - Y) ** 2))) for k, v in out.items()}
    return res, float(np.std(l))


def main():
    out_csv = sys.argv[1]
    SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'val'
    dd = get_eval_data_dict(['data/final_base40/test_zeroshot', 'data/final_skew40/test_zeroshot'])
    systems = sorted(dd)
    spl = split_of(systems)
    rng = np.random.default_rng(0)
    wins = []
    for sysn in systems:                                                      # identical draw to p3_farhist (rng consumed the same way)
        trajs = [np.asarray(next(iter(fd))['target'], dtype=np.float32).T for fd in dd[sysn]]
        T, dim = trajs[0].shape
        ok = [k for k, t in enumerate(trajs) if t.shape == (T, dim) and np.isfinite(t).all()]
        if len(ok) < 2:
            continue
        pick = rng.choice(ok, size=min(NTRAJ, len(ok)), replace=False)
        for i in pick:
            for _ in range(NWIN):
                te = int(rng.integers(LONG, T - PRED + 1)); t0 = te - 512
                d = [np.linalg.norm(trajs[k][t0 - 1] - trajs[i][t0 - 1]) if k != i else np.inf for k in ok]
                _ = ok[int(np.argmin(d))]                                     # p3_farhist computes the replacement here (no rng use)
                wins.append((sysn, int(i), te, trajs[i]))
    ref = 'pat347/out/farhist_nope1_path.csv'                                # implementation check: same windows as p3_farhist
    if os.path.exists(ref):
        r = pd.read_csv(ref)
        assert [(a, int(b), int(c)) for a, b, c in zip(r.system, r.traj, r.t_end)] == [(a, b, c) for a, b, c, _ in wins], 'window draw differs'
        print('window draw identical to', ref, flush=True)
    print(f'{len(wins)} windows, {len(systems)} systems; split counts {pd.Series(list(spl.values())).value_counts().to_dict()}', flush=True)
    conds = {'partial': [0], 'full': None}
    sig = {}
    for c, obs in conds.items():                                              # calibration: sigma_l
        s = []
        for sysn, i, te, x in wins:
            if spl[sysn] != 'calib':
                continue
            mu, sd = x[te - 512:te].mean(0), x[te - 512:te].std(0) + 1e-8
            z = (x - mu) / sd
            W = window(z, te, obs if obs is not None else list(range(z.shape[1])))
            s.append(np.std(pool_logits(W['rec'])[1]))
        sig[c] = float(np.median(s))
    print(f'sigma_l {sig}', flush=True)
    rows = []
    for n, (sysn, i, te, x) in enumerate(wins):
        if spl[sysn] != SPLIT:
            continue
        mu, sd = x[te - 512:te].mean(0), x[te - 512:te].std(0) + 1e-8
        z = (x - mu) / sd
        for c, obs in conds.items():
            res, sl = run_window(z, te, obs if obs is not None else list(range(z.shape[1])), sig[c])
            for (arm, v), (m0, ma) in res.items():
                rows.append((sysn, i, te, c, arm, v, m0, ma, sl))
        if n % 1000 == 0:
            print(n, sysn, flush=True)
    df = pd.DataFrame(rows, columns=['system', 'traj', 't_end', 'cond', 'arm', 'value', 'mse0', 'mse_all', 'std_l'])
    df.to_csv(out_csv, index=False)
    with open(out_csv.replace('.csv', '_sigma.txt'), 'w') as fh:
        fh.write(repr(sig))
    print('saved', out_csv, len(df))


if __name__ == '__main__':
    main()
