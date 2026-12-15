"""Kolmogorov flow trajectories (2-D incompressible Navier-Stokes, vorticity form).

    d_t w + u . grad w = nu lap w - alpha w + f,   f = -k_f cos(k_f y) (curl of (sin(k_f y), 0))

on the periodic box [0, 2 pi]^2, Re = 1/nu = 1000, k_f = 4, linear drag alpha = 0.1
(the setting used by the score-based data-assimilation papers). Pseudo-spectral with
2/3 dealiasing at 256^2, ETDRK-free semi-implicit RK3 (Crank-Nicolson on the linear
part), dt = 0.0025; snapshots every 0.2 time units, coarsened to 64^2 by spectral
truncation. Runs on GPU, many trajectories at once.
Usage: python generate.py <out.npz> <n_traj> <n_frames> [seed]
"""
import sys
import time
import numpy as np
import torch

OUT = sys.argv[1]
NTRAJ, NFR = int(sys.argv[2]), int(sys.argv[3])
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
NS, NO = 256, 64                 # simulation and output resolution
NU, ALPHA, KF = 1e-3, 0.1, 4
DT, SAVE_EVERY, SPINUP = 0.0025, 80, 50.0     # 80 * 0.0025 = 0.2 time units
BATCH = 64
dev = "cuda"
torch.manual_seed(SEED)

k = torch.fft.fftfreq(NS, 1.0 / NS).to(dev)
kx, ky = torch.meshgrid(k, torch.fft.rfftfreq(NS, 1.0 / NS).to(dev), indexing="ij")
k2 = kx ** 2 + ky ** 2
k2i = torch.where(k2 > 0, 1.0 / k2, torch.zeros_like(k2))
dealias = ((kx.abs() < NS / 3) & (ky.abs() < NS / 3)).float()
y = torch.arange(NS, device=dev) * 2 * np.pi / NS
forcing = torch.fft.rfft2((-KF * torch.cos(KF * y))[None, :].expand(NS, NS))   # f(x, y) depends on y only
lin = -NU * k2 - ALPHA


def nonlinear(wh):
    psih = wh * k2i
    u = torch.fft.irfft2(1j * ky * psih, s=(NS, NS))
    v = torch.fft.irfft2(-1j * kx * psih, s=(NS, NS))
    wx = torch.fft.irfft2(1j * kx * wh, s=(NS, NS))
    wy = torch.fft.irfft2(1j * ky * wh, s=(NS, NS))
    return -torch.fft.rfft2(u * wx + v * wy) * dealias + forcing


def step(wh):
    """Low-storage RK3 (Williamson) with Crank-Nicolson on the linear part."""
    a = [0.0, -5 / 9, -153 / 128]
    b = [1 / 3, 15 / 16, 8 / 15]
    h = torch.zeros_like(wh)
    for i in range(3):
        h = a[i] * h + DT * nonlinear(wh)
        dl = b[i] * DT * lin
        wh = (wh * (1 + 0.5 * dl) + b[i] * h) / (1 - 0.5 * dl)
    return wh


def coarsen(wh):
    """Spectral truncation to NO^2 and back to grid space."""
    kxc = torch.cat([wh[:, :NO // 2], wh[:, -NO // 2:]], 1)[:, :, :NO // 2 + 1]
    return torch.fft.irfft2(kxc, s=(NO, NO)) * (NO / NS) ** 2


if __name__ == "__main__":
    out = np.zeros((NTRAJ, NFR, NO, NO), np.float32)
    t0 = time.time()
    for b0 in range(0, NTRAJ, BATCH):
        nb = min(BATCH, NTRAJ - b0)
        w0 = torch.randn(nb, NS, NS, device=dev)
        wh = torch.fft.rfft2(w0) * dealias * torch.exp(-k2 / 64.0)           # smooth random start
        w0 = torch.fft.irfft2(wh, s=(NS, NS))
        wh = torch.fft.rfft2(3.0 * w0 / w0.std((1, 2), keepdim=True))       # vorticity std 3
        for _ in range(int(SPINUP / DT)):
            wh = step(wh)
        for f in range(NFR):
            out[b0:b0 + nb, f] = coarsen(wh).cpu().numpy()
            for _ in range(SAVE_EVERY):
                wh = step(wh)
        assert np.all(np.isfinite(out[b0:b0 + nb])), "blow-up"
        print(f"{b0 + nb}/{NTRAJ} done, {time.time() - t0:.0f}s, std {out[b0:b0 + nb].std():.3f}", flush=True)
    np.savez(OUT, w=out, dt_frame=DT * SAVE_EVERY, nu=NU, alpha=ALPHA, kf=KF)
    print("wrote", OUT, out.shape)
