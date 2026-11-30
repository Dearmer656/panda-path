"""path_norm checks: (1) closed-form log-norm == brute-force explicit products (fp64, causal and anticausal);
(2) nope1_path_norm build, per-layer pos, forward / backward finite, alpha gets grad; (3) save -> reload round trip (exact_load, all equal);
(4) alpha -> 0 reproduces nope1_path scores exactly."""
import sys, json, tempfile, torch, transformers
sys.path.insert(0, '.')
from panda.patchtst.path_pos import bidir_path_lognorm
torch.manual_seed(0); B, N, E = 3, 20, 8
k = torch.randn(B, N, E, dtype=torch.float64); w = torch.nn.functional.normalize(torch.randn(B, N, E, dtype=torch.float64), dim=-1)
beta = 2 * torch.rand(B, N, dtype=torch.float64)
got = bidir_path_lognorm(k, w, beta).double()
ref = torch.zeros(B, N, N, dtype=torch.float64); I = torch.eye(E, dtype=torch.float64)
H = I - beta[..., None, None] * w[..., :, None] * w[..., None, :]
for b in range(B):
    for i in range(N):
        for j in range(N):
            v = k[b, j] / k[b, j].norm()
            steps = range(j + 1, i + 1) if j < i else range(j, i, -1)   # causal: H_{j+1..i}; anticausal: H_j ... H_{i+1} applied to k_j
            for t in steps: v = H[b, t] @ v
            ref[b, i, j] = torch.log(v.square().sum())
print('(1) max |closed - brute| =', (got - ref).abs().max().item(), 'min logn', ref.min().item())
from transformers import PatchTSTConfig
from panda.patchtst.patchtst import PatchTSTForPrediction
from pat318.exact_load import exact_load
src = 'pat318/ckpt/p339_nope1_lie_s99_st100000-0/checkpoint-10000'
cfg = json.load(open(src + '/config.json')); [cfg.pop(x, None) for x in ('architectures', 'model_type', 'transformers_version', 'torch_dtype')]
cfg['temporal_pos'] = 'nope1_path_norm'; transformers.set_seed(99); m = PatchTSTForPrediction(PatchTSTConfig(**cfg)).cuda()
L = [l.temporal_self_attn for l in m.model.encoder.layers]; print('(2) pos', [a.pos for a in L])
x = torch.randn(2, 512, 3, device='cuda'); y = m(past_values=x).prediction_outputs; y.square().mean().backward()
print('    out', tuple(y.shape), bool(torch.isfinite(y).all()), 'alpha grad', [round(a.pnorm_alpha_raw.grad.abs().sum().item(), 6) for a in L[1:]])
d = tempfile.mkdtemp(); m.save_pretrained(d, safe_serialization=True); m2 = PatchTSTForPrediction.from_pretrained(d).cuda(); exact_load(m2, d)
sd, sd2 = m.state_dict(), m2.state_dict(); print('(3) round trip all equal', all(torch.equal(sd[k_], sd2[k_]) for k_ in sd), 'n alpha keys', sum('pnorm_alpha_raw' in k_ for k_ in sd))
cfg['temporal_pos'] = 'nope1_path'; transformers.set_seed(99); mp = PatchTSTForPrediction(PatchTSTConfig(**cfg)).cuda()
sdp = {k_: v for k_, v in sd.items() if 'pnorm_alpha_raw' not in k_}; mp.load_state_dict(sdp, strict=True)
with torch.no_grad():
    for a in L[1:]: a.pnorm_alpha_raw.fill_(-1e4)
    m.eval(); mp.eval(); d0 = (m(past_values=x).prediction_outputs - mp(past_values=x).prediction_outputs).abs().max().item()
print('(4) alpha=0 vs nope1_path max diff', d0)
