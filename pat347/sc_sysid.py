"""PAT-347 candidate C: does the earlier INPUT path help retrieval-based (just-in-time / kNN-NARX) free-run simulation of a
hysteretic system? Task selection 892f2c80 approved 2026-12-04 (Bouc-Wen = path-dependent positive, Silverbox = negative control;
free-run with input; criteria structure of 779f08ac; lambda grid of d6afcdd8). Registered before any result.

Data (standardised with training mean / std of u and y):
  Bouc-Wen (pat347/bw_sim.py, validated against the official validation multisine: rel. RMSE 0.32%): noiseless; training = 5
    multisine realisations (seeds 0-4) generated as in BoucWen_ExampleIntegration.m (A = 50 N, 5-150 Hz, N = 8192, 6 periods,
    first period discarded); validation = 2 realisations (seeds 5-6, same design); test = the official validation multisine
    (8192) and the official sine sweep (153000), each simulated as given.
  Silverbox (nonlinear_benchmarks loader, official split): training record split in time, first 80% = retrieval bank, last 20% =
    validation; test = the three official test records.
Simulator: free run; the first 72 measured outputs of each record are given (initialisation; 72 = W + OLD so that every arm has
  the same start), afterwards y is replaced by the simulation and RMSE is computed from sample 72 on.
  Regressor at t: phi_rec = (u[t-7 .. t], y[t-8 .. t-1]) (recent window W = 8) and the earlier input path phi_old = u[t-71 .. t-8]
  (64 steps);
  bank = every t of the training record(s) with t >= 72.
  base: pool = K = 100 bank entries with the smallest RMS distance on phi_rec; logit l = -d_rec / max(min d_rec, 1e-6);
        y_hat[t] = sum softmax(l)_j y_bank[j].
  path (main): score = l + lam f_old, f_old = -RMS distance on phi_old, lam = sigma_l g, g in (0, .25, .5, 1, 2, 4)
  temp (control): tau l, tau in (1, .25, .5, .75, 2, 4)
  sigma_l per system = median over 2000 seeded validation steps (teacher-forced regressors) of the std of l over the pool.
  Selection per system: validation RMSE of the free run, argmin, ties -> earlier grid point.
Metric: RMSE of the free-run output after n_init (original units reported; relative change between arms is unit-free).
CI: moving-block bootstrap of the squared-error series (block 512 samples, 2000 resamples), ratio of RMSEs.
Gate C (exploratory): PASS iff on Bouc-Wen the val-selected path arm lowers the test RMSE by >= 3% vs base with CI upper < 0 on
  BOTH official test signals AND beats the val-selected temp control with CI upper < 0 on both, AND on Silverbox the path arm does
  NOT reach >= 3% with CI upper < 0 on the pooled test records (path gain specific to the hysteretic system).
usage: python pat347/sc_sysid.py SYSTEM(boucwen|silverbox) OUT_DIR"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pat347 import bw_sim  # noqa: E402

N_INIT, W, OLD, K = 50, 8, 64, 100
G = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TAU = (1.0, 0.25, 0.5, 0.75, 2.0, 4.0)
SD = 'pat_data/sysid'


def multisine(seed, N=8192, P=6, fmin=5, fmax=150, A=50.0):
    """BoucWen_ExampleIntegration.m excitation at the integration rate, returned at 750 Hz with y (first period discarded)."""
    rng = np.random.default_rng(seed)
    Nint = N * bw_sim.UP
    fsint = bw_sim.FS * bw_sim.UP
    U = np.zeros(Nint, dtype=complex)
    fres = fsint / Nint
    lines = np.arange(1, int(np.ceil(fmax / fres)) + 1)
    lines = lines[lines >= int(np.floor(fmin / fres))]
    U[lines] = np.exp(1j * 2 * np.pi * rng.random(len(lines)))
    u = 2 * np.real(np.fft.ifft(U))
    u = A * u / u.std()
    u = np.tile(u, P)
    y = bw_sim.integrate(u, 1.0 / fsint)
    from scipy import signal
    for q in (2, 2, 5):
        y = signal.decimate(y, q, ftype='fir')
    u = u[::bw_sim.UP]
    return u[N:], y[N:]


def load(system):
    if system == 'boucwen':
        cache = f'{SD}/boucwen_generated.npz'
        if not os.path.exists(cache):
            tr = [multisine(s) for s in range(5)]
            va = [multisine(s) for s in (5, 6)]
            np.savez(cache, tr_u=np.stack([a for a, _ in tr]), tr_y=np.stack([b for _, b in tr]),
                     va_u=np.stack([a for a, _ in va]), va_y=np.stack([b for _, b in va]))
        d = np.load(cache)
        import scipy.io as sio
        vd = f'{SD}/BoucWen/BoucWenFiles/Test signals/Validation signals'
        te = [(sio.loadmat(f'{vd}/uval_{n}.mat')[f'uval_{n}'].ravel(), sio.loadmat(f'{vd}/yval_{n}.mat')[f'yval_{n}'].ravel(), n)
              for n in ('multisine', 'sinesweep')]
        return ([(u, y) for u, y in zip(d['tr_u'], d['tr_y'])], [(u, y) for u, y in zip(d['va_u'], d['va_y'])], te)
    import nonlinear_benchmarks as nb
    tr, te = nb.Silverbox(dir_placement=SD)
    n = int(0.8 * len(tr.u))
    return [(tr.u[:n], tr.y[:n])], [(tr.u[n:], tr.y[n:])], [(t.u, t.y, f'test{i}') for i, t in enumerate(te)]


def regressors(u, y, t):
    return np.r_[u[t - W + 1:t + 1], y[t - W:t]], u[t - W - OLD + 1:t - W + 1]


def build_bank(records, mu, sd):
    R, O, Yb = [], [], []
    for u, y in records:
        u, y = (u - mu[0]) / sd[0], (y - mu[1]) / sd[1]
        for t in range(W + OLD, len(u)):
            r, o = regressors(u, y, t)
            R.append(r); O.append(o); Yb.append(y[t])
    return np.asarray(R, np.float32), np.asarray(O, np.float32), np.asarray(Yb, np.float32)


def softmax(a):
    a = a - a.max()
    e = np.exp(a)
    return e / e.sum()


def free_run(u, y, bank, mu, sd, arm, val, sigma_l):
    R, O, Yb = bank
    un, yn = (u - mu[0]) / sd[0], (y - mu[1]) / sd[1]
    ys = yn.copy()
    start = max(N_INIT, W + OLD)
    for t in range(start, len(un)):
        r, o = regressors(un, ys, t)
        dr = np.sqrt(((R - r) ** 2).mean(1))
        idx = np.argpartition(dr, K)[:K]
        l = -dr[idx] / max(dr[idx].min(), 1e-6)
        if arm == 'path':
            l = l - val * sigma_l * np.sqrt(((O[idx] - o) ** 2).mean(1))
        elif arm == 'temp':
            l = val * l
        ys[t] = softmax(l) @ Yb[idx]
    sim = ys * sd[1] + mu[1]
    return sim[start:], y[start:]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    system, od = sys.argv[1], sys.argv[2]
    os.makedirs(od, exist_ok=True)
    tr, va, te = load(system)
    uu, yy = np.concatenate([u for u, _ in tr]), np.concatenate([y for _, y in tr])
    mu, sd = (uu.mean(), yy.mean()), (uu.std(), yy.std())
    bank = build_bank(tr, mu, sd)
    print(f'{system}: bank {len(bank[0])} entries; val records {[len(u) for u, _ in va]}; test {[(n, len(u)) for u, _, n in te]}', flush=True)
    # sigma_l: teacher-forced validation steps
    rng = np.random.default_rng(0)
    s = []
    for _ in range(2000):
        u, y = va[rng.integers(len(va))]
        un, yn = (u - mu[0]) / sd[0], (y - mu[1]) / sd[1]
        t = int(rng.integers(W + OLD, len(un)))
        r, _ = regressors(un, yn, t)
        dr = np.sqrt(((bank[0] - r) ** 2).mean(1))
        idx = np.argpartition(dr, K)[:K]
        s.append(np.std(-dr[idx] / max(dr[idx].min(), 1e-6)))
    sigma_l = float(np.median(s))
    res = dict(system=system, sigma_l=sigma_l, val={}, test={})
    arms = [('base', 0.0)] + [('path', g) for g in G[1:]] + [('temp', t) for t in TAU[1:]]
    t0 = time.time()
    for arm, v in arms:
        e = [free_run(u, y, bank, mu, sd, arm, v, sigma_l) for u, y in va]
        res['val'][f'{arm}:{v}'] = rmse(np.concatenate([a for a, _ in e]), np.concatenate([b for _, b in e]))
        print(f'  val {arm} {v}: RMSE {res["val"][f"{arm}:{v}"]:.4e} ({time.time() - t0:.0f}s)', flush=True)
    sel = {}
    for arm, grid in (('path', G), ('temp', TAU)):
        keys = ['base:0.0' if (arm == 'path' and g == 0.0) or (arm == 'temp' and g == 1.0) else f'{arm}:{g}' for g in grid]
        sel[arm] = float(grid[int(np.argmin([res['val'][k] for k in keys]))])
    res['selected'] = sel
    print(f'  selected {sel}', flush=True)
    json.dump(res, open(f'{od}/{system}_val.json', 'w'), indent=1)
    # locked test: base, selected path, selected temp
    for u, y, name in te:
        out = {}
        for arm in ('base', 'path', 'temp'):
            v = 0.0 if arm == 'base' else sel[arm]
            sim, ref = free_run(u, y, bank, mu, sd, arm, v, sigma_l)
            out[arm] = sim
        np.savez(f'{od}/{system}_{name}_test.npz', ref=ref, **out)
        res['test'][name] = {a: rmse(out[a], ref) for a in out}
        print(f'  test {name}: ' + ', '.join(f'{a} {res["test"][name][a]:.4e}' for a in out), flush=True)
    json.dump(res, open(f'{od}/{system}_res.json', 'w'), indent=1)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
