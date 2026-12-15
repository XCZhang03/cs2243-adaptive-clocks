"""SSH 2020a reference estimators scored with the official metric (adc.tasks.ssh.extra_metrics).

  oi      : Gaussian space-time optimal interpolation of the daily-binned along-track data
            around the training-period mean (sanity check of the scoring against the
            leaderboard's baseline OI)
  tweedie : one-shot posterior mean of the diffusion prior: every frame of a window holds
            its readings at the reading noise and is otherwise empty; the denoiser output at
            the target day is E[x_t | readings in the window]
Usage: python -m adc.ssh_offline oi [Lx_deg Lt_days noise]
       python -m adc.ssh_offline tweedie <ckpt> [n_past] [n_pre_empty]
"""
import sys
import numpy as np
import torch

from adc.tasks import ssh as task
from adc.core import BIG
from adc.unet import UNet

import os
mode = sys.argv[1]
D0 = int(os.environ.get("ADC_DAY0", -1))      # >= 0: score days D0..D0+ND-1 on the coarse grid instead
ND = int(os.environ.get("ADC_NDAYS", 42))       # validation: ADC_DAY0=63 ADC_NDAYS=30 (Dec 2012, before TRAIN0)
X, Y, MASK, PEXP, FRAME, names, scale = task.test_groups(T=365 if D0 >= 0 else 79)
d = task.data()
days = d["z"]["ev_days"] if D0 < 0 else np.arange(D0, D0 + ND)
dev = "cuda"


def score(est_norm, tag):
    for g, n in enumerate(names):
        if D0 >= 0:     # coarse-grid score on days D0.. (diagnostic: compare periods)
            ssh = est_norm[g][days] * d["sd"] + d["mu"]
            ref = d["x"][days] * d["sd"] + d["mu"]
            rt = 1 - np.sqrt(((ssh - ref) ** 2).mean((1, 2))) / np.sqrt((ref ** 2).mean((1, 2)))
            m = dict(score_mu=float(1 - np.sqrt(((ssh - ref) ** 2).mean()) / np.sqrt((ref ** 2).mean())), score_sigma=float(rt.std()))
            m["tag"] = f" days{D0}-{D0 + ND - 1}"
        else:
            m = task.extra_metrics(n, est_norm[g], None)
        print(f"{tag}{m.get('tag', '')} {n} mu {m['score_mu']:.4f} sigma {m['score_sigma']:.4f}", flush=True)


if mode == "oi":
    Lx, Lt, noise = (float(v) for v in (sys.argv[2:5] if len(sys.argv) > 4 else (1.0, 7.0, 0.05)))
    T = X.shape[1]
    out = np.zeros((len(names), T, 200, 200), np.float32)
    lon = torch.tensor(d["z"]["lon"], device=dev, dtype=torch.float64)
    lat = torch.tensor(d["z"]["lat"], device=dev, dtype=torch.float64)
    gy, gx = torch.meshgrid(lat, lon, indexing="ij")
    gy, gx = gy.ravel(), gx.ravel()
    var = float((X[0] ** 2).mean())            # prior variance of the standardised anomaly
    for g in range(len(names)):
        for t in days:
            lo, hi = max(0, t - int(1.5 * Lt)), min(T, t + int(1.5 * Lt) + 1)
            # readings averaged in 0.2 deg x 1 day bins (the leaderboard OI works at 0.2 deg)
            m = MASK[g, lo:hi].reshape(hi - lo, 50, 4, 50, 4).astype(np.float64)
            sy = (Y[g, lo:hi] * MASK[g, lo:hi]).reshape(hi - lo, 50, 4, 50, 4).sum((2, 4))
            n = m.sum((2, 4))
            tt, yy, xx = np.nonzero(n)
            if len(tt) > 30000:
                keep = np.random.default_rng(0).choice(len(tt), 30000, replace=False)
                tt, yy, xx = tt[keep], yy[keep], xx[keep]
            v = torch.tensor(sy[tt, yy, xx] / n[tt, yy, xx], device=dev, dtype=torch.float64)
            ot = torch.tensor(tt + lo - t, device=dev, dtype=torch.float64)
            lat4, lon4 = lat.reshape(50, 4).mean(1), lon.reshape(50, 4).mean(1)
            oy, ox = lat4[torch.tensor(yy, device=dev)], lon4[torch.tensor(xx, device=dev)]
            Coo = var * torch.exp(-((oy[:, None] - oy[None]) / Lx) ** 2 - ((ox[:, None] - ox[None]) / Lx) ** 2
                                  - ((ot[:, None] - ot[None]) / Lt) ** 2)
            Coo += noise ** 2 * var * torch.eye(len(v), device=dev, dtype=torch.float64)
            w = torch.linalg.solve(Coo, v)
            Cgo = var * torch.exp(-((gy[:, None] - oy[None]) / Lx) ** 2 - ((gx[:, None] - ox[None]) / Lx) ** 2
                                  - (ot[None] / Lt) ** 2)
            out[g, t] = (Cgo @ w).reshape(200, 200).cpu().numpy()
    score(out, f"oi Lx{Lx} Lt{Lt} n{noise}")

elif mode == "tweedie":
    sd = torch.load(sys.argv[2], map_location=dev)
    cfg = sd["cfg"]
    model = UNet(n_static=task.n_static, n_frame=task.n_frame, **cfg["net"]).to(dev)
    model.load_state_dict(sd["ema"]); model.eval()
    L, NL, NF = cfg["L"], cfg["NLIVE"], cfg["NFUT"]
    pasts = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [8, 12, 16]
    pre = int(sys.argv[4]) if len(sys.argv) > 4 else L - NL - NF      # leading empty frames, no readings
    st = torch.tensor(task.static, device=dev)
    rf = 1 / np.sqrt(1 / BIG ** 2 + 1 / task.R_OBS ** 2)
    T = X.shape[1]
    for npast in pasts:
        out = np.zeros((len(names), T, 200, 200), np.float32)
        for g in range(len(names)):
            for t in days:
                fr = np.arange(t - npast - pre, t - npast - pre + L)        # window frames
                ok = (fr >= 0) & (fr < T)
                obs_fr = ok & (np.arange(L) >= pre)
                s = np.full((L, 200, 200), BIG, np.float32)
                z = np.zeros((L, 200, 200), np.float32)
                idx = fr[obs_fr]
                s[obs_fr] = np.where(MASK[g, idx], rf, BIG)
                z[obs_fr] = np.where(MASK[g, idx], Y[g, idx], 0.0)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    D = model(torch.tensor(z, device=dev)[None], torch.tensor(s, device=dev)[None], None, st)
                out[g, t] = D[0, pre + npast].float().cpu().numpy()
        score(out, f"tweedie past{npast} pre{pre} fut{L - pre - npast - 1}")
