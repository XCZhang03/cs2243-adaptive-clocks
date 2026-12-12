"""Train the Lorenz-96 denoiser on noise maps that mirror inference:
i.i.d. per-cell levels, rolling frame-level clocks with sparse low-noise
sensor cells, and per-cell perturbations of frame clocks."""
import sys, time, math
import numpy as np
import torch
from l96 import trajectories
from model import Denoiser, MU, STD, SIG_CAP

W, R_N = 8, 0.1  # window length; sensor noise in normalized units
dev = "cuda" if torch.cuda.is_available() else "cpu"
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 15000

rng = np.random.default_rng(0)
data = torch.tensor((trajectories(1000, 200, rng) - MU) / STD, dtype=torch.float32)
val = torch.tensor((trajectories(100, 200, np.random.default_rng(1)) - MU) / STD, dtype=torch.float32)
np.save("val_traj.npy", val.numpy())


def batch(src, B):
    i = torch.randint(len(src), (B,))
    t0 = torch.randint(src.shape[1] - W - 1, (B,))
    idx = t0[:, None] + torch.arange(W + 1)[None]
    return src[i[:, None], idx]  # (B, W+1, K)


def logu(shape, lo=2e-3, hi=SIG_CAP * 1.2):
    return torch.exp(torch.empty(shape).uniform_(math.log(lo), math.log(hi)))


def noise_maps(B, K):
    s = torch.zeros(B, W + 1, K)
    kind = torch.rand(B)
    # (a) i.i.d. per-cell levels, 10% committed cells
    a = kind < 0.35
    s[a, 1:] = logu((int(a.sum()), W, K)) * (torch.rand(int(a.sum()), W, K) > 0.1)
    # (b) frame clocks: monotone in age (newest noisiest), oldest frames may be committed
    b = kind >= 0.35
    nb = int(b.sum())
    lv = torch.sort(logu((nb, W)), 1).values  # ascending: oldest (row 1) lowest
    ncommit = torch.randint(0, 4, (nb,))
    lv[torch.arange(W)[None] < ncommit[:, None]] = 0
    sb = lv[:, :, None].expand(nb, W, K).clone()
    # (c) half of those get per-cell multiplicative jitter (adaptive clocks)
    jit = torch.rand(nb) < 0.5
    sb[jit] = sb[jit] * torch.exp(0.8 * torch.randn(int(jit.sum()), W, K))
    # sparse sensor cells fused at about r
    dens = torch.empty(nb, 1, 1).uniform_(0.03, 0.25)
    sens = torch.rand(nb, W, K) < dens
    fused = 1 / torch.sqrt(1 / sb.clamp(min=1e-6) ** 2 + 1 / R_N**2)
    sb = torch.where(sens & (sb > 0), fused, sb)
    s[b, 1:] = sb
    return s


model = Denoiser().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
print("params", sum(p.numel() for p in model.parameters()), "device", dev, flush=True)
t0 = time.time()
for it in range(steps):
    x = batch(data, 256)
    s = noise_maps(*x.shape[::2])
    z = x + s.clamp(max=SIG_CAP * 1e3) * torch.randn_like(x)
    x, s, z = x.to(dev), s.to(dev), z.to(dev)
    d = model(z, s)
    sc = s.clamp(max=SIG_CAP)
    w = (sc**2 + 1) / (sc**2).clamp(min=1e-12)  # EDM weight with sigma_data = 1
    m = (s > 0).float()
    loss = (m * w.clamp(max=1e4) * (d - x) ** 2).sum() / m.sum()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if it % 1000 == 0 or it == steps - 1:
        with torch.no_grad():
            xv = batch(val, 512); sv = noise_maps(*xv.shape[::2])
            zv = xv + sv * torch.randn_like(xv)
            dv = model(zv.to(dev), sv.to(dev)).cpu()
            mv = (sv > 0) & (sv < 2)
            err = ((dv - xv)[mv] ** 2).mean().sqrt().item()
        print(f"it {it} loss {loss.item():.4f} val-rmse(sigma<2) {err:.4f} t {time.time()-t0:.0f}s", flush=True)
torch.save(model.state_dict(), "denoiser.pt")
print("saved denoiser.pt")
