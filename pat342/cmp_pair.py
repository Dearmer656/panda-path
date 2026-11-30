"""PAT-342: median sMAPE / MSE of eval dir A vs dirs B at each CTX, paired bootstrap 95% CI (300 resamples, seed 0).
usage: python pat342/cmp_pair.py A B1,B2,... [CTX ...]   (names under pat318/eval without _ls99_ctx*)"""
import sys; sys.path.insert(0, '.')
import numpy as np
from pat318.agg import load
A, Bs = sys.argv[1], sys.argv[2].split(','); C = [int(c) for c in sys.argv[3:]] or [512, 1024, 2048]; E = 'pat318/eval'
for c in C:
    rng = np.random.default_rng(0)
    for m in ('smape', 'mse'):
        for L in (128, 512):
            x = load(f'{E}/{A}_ls99_ctx{c}', L, m); row = f'ctx{c} {m} L{L} A {np.median(x):.3f}'
            for b in Bs:
                y = load(f'{E}/{b}_ls99_ctx{c}', L, m); I = [rng.integers(0, len(y), len(y)) for _ in range(300)]; bs = [np.median(x[i]) - np.median(y[i]) for i in I]
                row += f' | {b} {np.median(y):.3f} {np.median(x) - np.median(y):+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]'
            print(row, flush=True)
