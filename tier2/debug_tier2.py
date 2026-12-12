"""Diagnose the Tier 2 sampler: denoiser alone, then the streaming loop.
usage: python debug_tier2.py 1 denoiser.pt  (argv shared with run_tier2)"""
import sys
import numpy as np
import torch
from l96 import trajectories, make_pattern
from model import Denoiser, MU, STD, SIG_CAP
import run_tier2 as R

dev = R.dev
model = Denoiser().to(dev)
model.load_state_dict(torch.load(sys.argv[2], map_location=dev))
model.eval()
rng = np.random.default_rng(123)
X = (trajectories(64, 40, rng) - MU) / STD  # (64, 40, K) normalized
x = torch.tensor(X[:, 10:19], dtype=torch.float32, device=dev)  # context + 8 frames


def D(z, s):
    with torch.no_grad():
        return model(z, s)


print("== A. uniform sigma on all 8 frames, clean context (normalized RMSE of D, rows 1-8)")
for sig in [0.05, 0.3, 1.0, 3.0, 10.0, 40.0, 80.0]:
    s = torch.full_like(x, sig); s[:, 0] = 0
    z = x + s * torch.randn_like(x)
    err = ((D(z, s) - x)[:, 1:] ** 2).mean((0, 2)).sqrt().cpu().numpy()
    print(f"sigma {sig:6.2f}: per-frame {np.round(err, 3)}")

print("== B. pure-prediction: rows 1-8 at sigma >= cap (no info), clean context")
s = torch.full_like(x, SIG_CAP * 10); s[:, 0] = 0
err = ((D(torch.cat([x[:, :1], 0 * x[:, 1:]], 1), s) - x)[:, 1:] ** 2).mean((0, 2)).sqrt().cpu().numpy()
print("per-frame", np.round(err, 3), "(climatology = 1.0)")

print("== C. same, but context unknown too")
s = torch.full_like(x, SIG_CAP * 10)
err = ((D(x * 0, s) - x)[:, 1:] ** 2).mean((0, 2)).sqrt().cpu().numpy()
print("per-frame", np.round(err, 3))

print("== D. full grid descent of frame 1 only (others at no-info), clean context")
smp = R.Sampler(model, rng)
for i in range(4):
    smp.ctx = np.repeat(X[i:i + 1, 10], R.M, 0); smp.ctx_s = 0.0
    z = np.zeros((R.M, R.W, R.K)); s = np.full((R.W, R.K), np.inf)
    tgt = s.copy(); tgt[0] = 0.0
    zf, sf, calls = smp.descend(z, s, tgt)
    e_mean = np.sqrt(np.mean((zf[:, 0].mean(0) - X[i, 11]) ** 2))
    e_samp = np.sqrt(np.mean((zf[:, 0] - X[i, 11]) ** 2))
    print(f"traj {i}: calls {calls}, ens-mean rmse {e_mean:.3f}, sample rmse {e_samp:.3f}, spread {zf[:, 0].std(0).mean():.3f}")

print("== E. streaming filtering (lag 0) on P1, T=60: rmse per step (physical units)")
R.T = 60
truth = trajectories(1, 60, rng)[0]
mask = make_pattern("P1", 60, rng)
y = truth + R.R * rng.standard_normal(truth.shape)
out, lat, cost, _ = R.run(model, truth, mask, y, "lag", rng, lag=0)
e = np.sqrt(np.mean((out.mean(1) - truth) ** 2, -1))
print(np.round(e, 2))
print("cost per step", cost[:10])
