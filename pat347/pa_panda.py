"""PAT-347 candidate A baseline (reported, not gated): Panda zero-shot on the same val windows as pat347/pa_partial.py.
Official checkpoint data/ckpt_panda (seed 99 for the dynamics-embedding indices, exact_load), context = x[t_e-512 : t_e],
partial = channel 0 only, full = all channels; forecast 128; MSE on channel 0 (and all channels for full) on the recent-512 scale.
usage: .venv/bin/python pat347/pa_panda.py OUT_CSV GPU"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pat318.exact_load import exact_load  # noqa: E402
from panda.patchtst.pipeline import PatchTSTPipeline  # noqa: E402
from panda.utils.eval_utils import get_eval_data_dict  # noqa: E402
from pat347.pa_partial import LONG, PRED, NTRAJ, NWIN, split_of  # noqa: E402

OUT, GPU = sys.argv[1], sys.argv[2]
SPLIT = sys.argv[3] if len(sys.argv) > 3 else 'val'
CK = 'data/ckpt_panda'
transformers.set_seed(99)
p = PatchTSTPipeline.from_pretrained(mode='predict', pretrain_path=CK, device_map=f'cuda:{GPU}', torch_dtype=torch.float32)
exact_load(p.model, CK)
p.model.eval()
p.model.config.context_length = 512


def predict(ctx):
    out = p.predict(torch.as_tensor(np.stack(ctx), dtype=torch.float32), PRED, limit_prediction_length=False, verbose=False)
    return out.median(dim=1).values.cpu().numpy() if out.ndim == 4 else out.cpu().numpy()


dd = get_eval_data_dict(['data/final_base40/test_zeroshot', 'data/final_skew40/test_zeroshot'])
systems = sorted(dd)
spl = split_of(systems)
rng = np.random.default_rng(0)
rows = []
for sysn in systems:
    trajs = [np.asarray(next(iter(fd))['target'], dtype=np.float32).T for fd in dd[sysn]]
    T, dim = trajs[0].shape
    ok = [k for k, t in enumerate(trajs) if t.shape == (T, dim) and np.isfinite(t).all()]
    if len(ok) < 2:
        continue
    pick = rng.choice(ok, size=min(NTRAJ, len(ok)), replace=False)
    ws = []
    for i in pick:
        for _ in range(NWIN):
            te = int(rng.integers(LONG, T - PRED + 1))
            ws.append((int(i), te))
    if spl[sysn] != SPLIT:
        continue
    X = [trajs[i] for i, _ in ws]
    mu = np.stack([x[te - 512:te].mean(0) for x, (_, te) in zip(X, ws)])
    sd = np.stack([x[te - 512:te].std(0) + 1e-8 for x, (_, te) in zip(X, ws)])
    Y = np.stack([x[te:te + PRED] for x, (_, te) in zip(X, ws)])
    for c in ('partial', 'full'):
        ctx = [x[te - 512:te, :1] if c == 'partial' else x[te - 512:te] for x, (_, te) in zip(X, ws)]
        P = predict(ctx)                                                      # [B, H, D_in]
        pz = (P - mu[:, None, :P.shape[2]]) / sd[:, None, :P.shape[2]]
        yz = (Y[:, :, :P.shape[2]] - mu[:, None, :P.shape[2]]) / sd[:, None, :P.shape[2]]
        for k, (i, te) in enumerate(ws):
            rows.append((sysn, i, te, c, 'panda', 0.0, float(np.mean((pz[k, :, 0] - yz[k, :, 0]) ** 2)), float(np.mean((pz[k] - yz[k]) ** 2)), np.nan))
    print(sysn, len(rows), flush=True)
pd.DataFrame(rows, columns=['system', 'traj', 't_end', 'cond', 'arm', 'value', 'mse0', 'mse_all', 'std_l']).to_csv(OUT, index=False)
print('saved', OUT)
