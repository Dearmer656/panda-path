"""PAT-347 P3 step 2: does a model use true far history? (eval only, Panda dysts test_zeroshot base40 + skew40). Plan: Linear 2ea27f7e.
Fixed before any number was seen (2026-12-03):
  windows: every system, 16 trajectories (seed 0) x 2 window ends t_e ~ U[2048, T - 128]; forecast 128 steps.
  arms (same window, same recent 512 steps, same read-out = mean over the last 32 patches (P342_POOL_LAST=32), same normalisation
        statistics = mean / std of the recent 512 steps, applied to the whole context; metrics on the recent-512-standardised scale):
    recent   context = x[t_e-512 : t_e]
    true     context = x[t_e-2048 : t_e]
    replaced context = [z[t_e-2048 : t_e-512], x[t_e-512 : t_e]]; z = another trajectory of the same system and dimension whose state
             at t_e-513 is nearest to x's (smallest jump at the junction; jump reported).
  metrics per window: sMAPE (dysts: 200 mean |y-p|/(|y|+|p|)) and MSE over 128 steps x channels.
  decision per model: far history is used iff E_true < E_recent and E_true < E_replaced, both with the 95% CI (bootstrap over
        trajectories, 2000 resamples) of the mean per-window difference below 0, for sMAPE and MSE.
usage: .venv/bin/python pat347/p3_farhist.py CKPT_DIR NAME GPU"""
import os
import sys

import numpy as np
import torch
import transformers
from transformers.models.patchtst.modeling_patchtst import PatchTSTScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['P342_POOL_LAST'] = '32'
from pat318.exact_load import exact_load  # noqa: E402
from panda.patchtst.pipeline import PatchTSTPipeline  # noqa: E402
from panda.utils.eval_utils import get_eval_data_dict  # noqa: E402

CK, NAME, GPU = sys.argv[1], sys.argv[2], sys.argv[3]
RECENT, LONG, PRED, NTRAJ, NWIN = 512, 2048, 128, 16, 2
transformers.set_seed(99)                                                    # dynamics-embedding patch indices drawn at build (train seed)
p = PatchTSTPipeline.from_pretrained(mode='predict', pretrain_path=CK, device_map=f'cuda:{GPU}', torch_dtype=torch.float32)
exact_load(p.model, CK)
p.model.eval()
transformers.set_seed(99)
nwrap = 0
for m in p.model.modules():
    if isinstance(m, PatchTSTScaler):
        inner = m.scaler

        def fwd(data, obs, inner=inner):
            _, loc, scale = inner(data[:, -RECENT:], obs[:, -RECENT:])
            return (data - loc) / scale, loc, scale
        m.forward = fwd
        nwrap += 1
assert nwrap >= 1


def predict(ctx):
    p.model.config.context_length = ctx.shape[1]
    out = p.predict(torch.as_tensor(ctx, dtype=torch.float32), PRED, limit_prediction_length=False, verbose=False)
    return out.median(dim=1).values.cpu().numpy() if out.ndim == 4 else out.cpu().numpy()


def metrics(pred, y, mu, sd):
    pz, yz = (pred - mu) / sd, (y - mu) / sd
    sm = 200 * np.mean(np.abs(yz - pz) / (np.abs(yz) + np.abs(pz) + 1e-10), axis=(1, 2))
    return sm, np.mean((yz - pz) ** 2, axis=(1, 2))


dd = get_eval_data_dict(['data/final_base40/test_zeroshot', 'data/final_skew40/test_zeroshot'])
rng = np.random.default_rng(0)
rows = []
for si, sysn in enumerate(sorted(dd)):
    trajs = [np.asarray(next(iter(fd))['target'], dtype=np.float32).T for fd in dd[sysn]]   # [T, dim]
    T, dim = trajs[0].shape
    ok = [k for k, t in enumerate(trajs) if t.shape == (T, dim) and np.isfinite(t).all()]
    if len(ok) < 2:
        continue
    pick = rng.choice(ok, size=min(NTRAJ, len(ok)), replace=False)
    ctx = {'recent': [], 'true': [], 'replaced': []}
    Y, meta = [], []
    for i in pick:
        x = trajs[i]
        for _ in range(NWIN):
            te = int(rng.integers(LONG, T - PRED + 1)); t0 = te - RECENT
            d = [np.linalg.norm(trajs[k][t0 - 1] - x[t0 - 1]) if k != i else np.inf for k in ok]
            j = ok[int(np.argmin(d))]
            z = trajs[j]
            ctx['recent'].append(x[t0:te]); ctx['true'].append(x[te - LONG:te])
            ctx['replaced'].append(np.concatenate([z[te - LONG:t0], x[t0:te]], 0))
            Y.append(x[te:te + PRED])
            sd0 = x[t0:te].std(0) + 1e-8
            meta.append((sysn, int(i), te, int(j), float(np.linalg.norm((z[t0 - 1] - x[t0 - 1]) / sd0)),
                         float(np.linalg.norm((x[t0] - x[t0 - 1]) / sd0))))
    Y = np.stack(Y)
    rec = np.stack(ctx['recent'])
    mu, sd = rec.mean(1, keepdims=True), rec.std(1, keepdims=True) + 1e-8
    res = {}
    for a in ctx:
        res[a] = metrics(predict(np.stack(ctx[a])), Y, mu, sd)
    for w, mt in enumerate(meta):
        rows.append(mt + tuple(float(res[a][k][w]) for a in ('recent', 'true', 'replaced') for k in (0, 1)))
    if si % 50 == 0:
        print(si, sysn, {a: (float(np.median(v[0])), float(v[1].mean())) for a, v in res.items()}, flush=True)
cols = ['system', 'traj', 't_end', 'repl_traj', 'jump_repl', 'step_true'] + [f'{a}_{k}' for a in ('recent', 'true', 'replaced') for k in ('smape', 'mse')]
import pandas as pd  # noqa: E402
df = pd.DataFrame(rows, columns=cols)
df.to_csv(f'pat347/out/farhist_{NAME}.csv', index=False)
grp = (df['system'] + '/' + df['traj'].astype(str)).astype('category').cat.codes.values
G = grp.max() + 1
b = np.random.default_rng(0).integers(0, G, (2000, G))
cnt = np.bincount(grp, minlength=G)


def diff(a, c):
    d = df[a].values - df[c].values
    s = np.bincount(grp, weights=d, minlength=G)
    bs = s[b].sum(1) / cnt[b].sum(1)
    return d.mean(), np.percentile(bs, [2.5, 97.5])


print(f'\n== {NAME}: {len(df)} windows, {G} trajectories, {df.system.nunique()} systems | median jump at junction (replaced) '
      f'{df.jump_repl.median():.3f} vs true one-step change {df.step_true.median():.3f} (recent-512 std units)')
for k in ('smape', 'mse'):
    print(f'{k}: median recent {df[f"recent_{k}"].median():.3f} true {df[f"true_{k}"].median():.3f} replaced {df[f"replaced_{k}"].median():.3f} | '
          f'mean recent {df[f"recent_{k}"].mean():.4f} true {df[f"true_{k}"].mean():.4f} replaced {df[f"replaced_{k}"].mean():.4f}')
    ok = True
    for c in ('recent', 'replaced'):
        m, ci = diff(f'true_{k}', f'{c}_{k}')
        ok &= ci[1] < 0
        print(f'  true - {c}: {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]')
    print(f'  far history used ({k}): {ok}')
