"""Real-data SST test bed: Gulf Stream box, daily 0.1 deg (96 x 96).

Prior: trained on MUR L4 anomalies 2003-2021 (validation 2022-2023).
Assimilated readings: real ACSPO L3S clear-sky retrievals over one year
(2024), minus 20% held out in 8 x 8-cell blocks for scoring.
Clouds are the unpredictable part of the coverage: the 'ens_expected' clock only knows a
smoothed per-cell, per-month clear-sky frequency from 2022-2023.
Training sensor masks are synthetic clouds (thresholded, spatially smooth, temporally
persistent random fields), so no test-year coverage is used for training.
Scores: RMSE (K) against held-out retrievals, and RMSE (K) against MUR on the same days.
"""
import math
import os
import numpy as np
import torch
import torch.nn.functional as Fn

DATA = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/sst/sst_gulfstream.npz"
name = "sst"
H = W = 96
L, NLIVE, NFUT = 32, 16, 8
TLOC = 2.0                       # ensemble-clock time localisation (days)
periodic = False
n_frame, n_static = 2, 3
net = dict(base=32, mults=(1, 2, 4, 8), blocks=2)
VAL_B = 16
BURN, TAIL = 10, 16
dev = "cuda"
_d = {}


def doy_feats(times):
    d = (times - np.datetime64("2000-01-01")) / np.timedelta64(1, "D")
    a = 2 * np.pi * (d % 365.2425) / 365.2425
    return np.stack([np.sin(a), np.cos(a)]).astype(np.float32)          # (2, T)


def data():
    if not _d:
        z = np.load(DATA)
        Z, te = z["Z"], int(z["train_end"])
        land = z["land"]
        yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
        held, obs_z, idx = z["held"], z["obs_z"], z["mur_idx"]
        r = float(np.sqrt(np.nanmean((obs_z[z["assim"]] - Z[idx][z["assim"]]) ** 2)))
        _d.update(z=z, Zt=torch.tensor(Z, device=dev), te=te, land=land,
                  fr=torch.tensor(doy_feats(z["mur_time"]), device=dev),
                  static=np.stack([land.astype(np.float32), yy, xx]).astype(np.float32), r=r)
    return _d


def _windows(lo, hi, B, gen=None):
    d = data()
    t0 = torch.randint(lo, hi - L + 1, (B,), device=dev, generator=gen)
    ti = t0[:, None] + torch.arange(L, device=dev)[None]
    return d["Zt"][ti], d["fr"][:, ti].permute(1, 0, 2)


def train_windows(B, rng):
    return _windows(0, data()["te"], B)


def val_windows(B):
    g = torch.Generator(device=dev).manual_seed(1)
    d = data()
    return _windows(d["te"], int(d["z"]["val_end"]), B, g)


def obs_masks(B, Lw):
    """Synthetic clouds: AR(1)-in-time smooth fields, thresholded at a random cloud fraction."""
    rho = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.3, 0.95)
    f = torch.randn(B, Lw, 8, 8, device=dev)
    for t in range(1, Lw):
        f[:, t] = rho[:, 0] * f[:, t - 1] + torch.sqrt(1 - rho[:, 0] ** 2) * f[:, t]
    f = Fn.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
    f = f + 0.3 * torch.randn_like(f)
    q = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.3, 0.97)          # cloud fraction
    thr = torch.stack([torch.quantile(f[b].reshape(-1)[::7], q[b].item()) for b in range(B)])
    clear = f > thr[:, None, None, None]
    land = torch.tensor(data()["land"], device=dev)
    return clear & ~land


def test_groups(T=60):
    d = data()
    z = d["z"]
    n = len(z["obs_time"])
    X, Y, MASK, PEXP, FR, names = [], [], [], [], [], []
    for g, s in enumerate(range(0, n - T + 1, T)):
        sl = slice(s, s + T)
        X.append(z["Z"][z["mur_idx"][sl]].astype(np.float64))
        m = z["assim"][sl]
        Y.append(np.where(m, np.nan_to_num(z["obs_z"][sl]), 0.0)); MASK.append(m); PEXP.append(z["pexp"][sl])
        t = z["obs_time"][s:s + T]
        tt = t[0] + np.arange(T + L) * np.timedelta64(1, "D")
        FR.append(doy_feats(tt)); names.append(f"l3s/{g}")
    return (np.stack(X), np.stack(Y), np.stack(MASK), np.stack(PEXP), np.stack(FR), names,
            float(np.sqrt(np.mean(z["std"][~d["land"]] ** 2))))


def extra_metrics(gname, mean_norm, ev, x):
    d = data()
    z = d["z"]
    g = int(gname.split("/")[1])
    s = g * 60
    sd, land = z["std"], d["land"]
    days = np.arange(mean_norm.shape[0])[ev]
    held = z["held"][s + days]
    oz = z["obs_z"][s + days]
    e_h = ((mean_norm[days] - oz) * sd)[held]
    e_m = ((mean_norm[days] - x[days]) * sd)[:, ~land]
    return dict(rmse_held_K=float(np.sqrt(np.mean(e_h ** 2))), n_held=int(held.sum()),
                rmse_mur_K=float(np.sqrt(np.mean(e_m ** 2))))


if os.path.exists(DATA) and not os.environ.get("ADC_LIST"):
    R_OBS = max(data()["r"], 0.05)
    static = data()["static"]
else:
    R_OBS, static = 0.2, None
