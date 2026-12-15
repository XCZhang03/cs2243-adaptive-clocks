"""Ensemble Kalman filter and fixed-lag smoother on the Kolmogorov test bed (reference baseline).

The forecast model is the data generator's own equations (vorticity form, Re 1000, k_f 4,
drag 0.1) at 128^2 (the truth is simulated at 256^2 and truncated to 64^2), so this is a
near-perfect-model EnKF. Analysis: stochastic EnKF with perturbed readings, Gaspari-Cohn
covariance localisation (periodic distances) and relaxation-to-prior-spread inflation
(RTPS), applied to the 64^2 truncated field; the increment is added to every member's
resolved modes. The fixed-lag smoother (EnKS) applies the same per-member innovation
weights to the stored ensembles of the previous frames, so the estimate of frame s at lag l
uses every reading up to frame s + l, exactly like the streaming schedules' wait.
Initial ensemble: random training-set frames (climatology).
Usage: python -m adc.enkf_kol <tag> [N] [loc_cells,...] [rtps,...]
Writes results_kolmogorov_<tag>.json rows (method 'enkf_N{N}_loc{c}_rtps{a}', param = lag).
"""
import json
import os
import sys
import time
import numpy as np
import torch

from adc.tasks import kolmogorov as task

dev = "cuda"
NS, NO = 128, 64
NU, ALPHA, KF = 1e-3, 0.1, 4
DT, SUB = 0.005, 40                      # 40 * 0.005 = 0.2 time units per frame
LAGS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15)

k = torch.fft.fftfreq(NS, 1.0 / NS).to(dev)
kx, ky = torch.meshgrid(k, torch.fft.rfftfreq(NS, 1.0 / NS).to(dev), indexing="ij")
k2 = kx ** 2 + ky ** 2
k2i = torch.where(k2 > 0, 1.0 / k2, torch.zeros_like(k2))
dealias = ((kx.abs() < NS / 3) & (ky.abs() < NS / 3)).float()
yy = torch.arange(NS, device=dev) * 2 * np.pi / NS
forcing = torch.fft.rfft2((-KF * torch.cos(KF * yy))[None, :].expand(NS, NS))
lin = -NU * k2 - ALPHA


def nonlinear(wh):
    psih = wh * k2i
    u = torch.fft.irfft2(1j * ky * psih, s=(NS, NS))
    v = torch.fft.irfft2(-1j * kx * psih, s=(NS, NS))
    wx = torch.fft.irfft2(1j * kx * wh, s=(NS, NS))
    wy = torch.fft.irfft2(1j * ky * wh, s=(NS, NS))
    return -torch.fft.rfft2(u * wx + v * wy) * dealias + forcing


def step(wh):
    a, b = [0.0, -5 / 9, -153 / 128], [1 / 3, 15 / 16, 8 / 15]
    h = torch.zeros_like(wh)
    for i in range(3):
        h = a[i] * h + DT * nonlinear(wh)
        dl = b[i] * DT * lin
        wh = (wh * (1 + 0.5 * dl) + b[i] * h) / (1 - 0.5 * dl)
    return wh


def coarsen(wh):
    """(..., NS, NS/2+1) spectral -> (..., NO, NO) grid (same truncation as the generator)."""
    c = torch.cat([wh[..., :NO // 2, :], wh[..., -NO // 2:, :]], -2)[..., :NO // 2 + 1]
    return torch.fft.irfft2(c, s=(NO, NO)) * (NO / NS) ** 2


def refine_add(wh, dx):
    """Add a 64^2 grid increment dx to the resolved modes of the 128^2 spectral state."""
    c = torch.fft.rfft2(dx) * (NS / NO) ** 2                     # (..., NO, NO/2+1)
    out = wh.clone()
    out[..., :NO // 2, :NO // 2 + 1] += c[..., :NO // 2, :]
    out[..., -NO // 2:, :NO // 2 + 1] += c[..., NO // 2:, :]
    return out


def gaspari_cohn(d, c):
    """Gaspari-Cohn taper with half-width c (zero beyond 2c)."""
    r = d / c
    out = torch.zeros_like(r)
    m1, m2 = r <= 1, (r > 1) & (r < 2)
    r1, r2 = r[m1], r[m2]
    out[m1] = -0.25 * r1 ** 5 + 0.5 * r1 ** 4 + 0.625 * r1 ** 3 - 5 / 3 * r1 ** 2 + 1
    out[m2] = r2 ** 5 / 12 - 0.5 * r2 ** 4 + 0.625 * r2 ** 3 + 5 / 3 * r2 ** 2 - 5 * r2 + 4 - 2 / (3 * r2)
    return out


def run(N, loc, rtps, X, Y, MASK, scale, seed=0):
    G, T = X.shape[:2]
    gen = torch.Generator(device=dev).manual_seed(seed)
    w = task.data()["np"]
    rng = np.random.default_rng(seed)
    # climatological initial ensemble: random training frames, spectrally refined to 128^2
    idx = rng.integers(0, task.N_TRAIN, (G, N)), rng.integers(0, w.shape[1], (G, N))
    x0 = torch.tensor(w[idx[0], idx[1]] * scale, device=dev, dtype=torch.float32)  # physical units
    wh = torch.zeros(G, N, NS, NS // 2 + 1, dtype=torch.complex64, device=dev)
    wh = refine_add(wh, x0)
    cy, cx = torch.meshgrid(torch.arange(NO, device=dev), torch.arange(NO, device=dev), indexing="ij")
    cy, cx = cy.reshape(-1).float(), cx.reshape(-1).float()
    est = {l: np.zeros((G, T, NO, NO), np.float32) for l in LAGS}
    hist = []                                                    # coarse ensembles of recent frames (std units)
    H = max(LAGS)
    for t in range(T):
        if t:
            for _ in range(SUB):
                wh = step(wh)
        xc = coarsen(wh) / scale                                 # (G, N, NO, NO) standardised
        xf = xc.reshape(G, N, -1)
        hist.append(xf.clone())
        if len(hist) > H + 1:
            hist.pop(0)
        mean_f = xf.mean(1, keepdim=True)
        sd_f = (xf - mean_f).std(1)
        new_hist = [h.clone() for h in hist]
        for g in range(G):
            ob = torch.tensor(np.flatnonzero(MASK[g, t]), device=dev)
            if len(ob) == 0:
                continue
            y = torch.tensor(Y[g, t].reshape(-1), device=dev, dtype=torch.float32)[ob]
            A = xf[g] - mean_f[g]                                # (N, n)
            HA = A[:, ob]                                        # (N, no)
            dy = torch.minimum((cy[ob, None] - cy[None]).abs(), NO - (cy[ob, None] - cy[None]).abs())
            dxx = torch.minimum((cx[ob, None] - cx[None]).abs(), NO - (cx[ob, None] - cx[None]).abs())
            rho_xo = gaspari_cohn(torch.sqrt(dy ** 2 + dxx ** 2), loc)          # (no, n)
            rho_oo = rho_xo[:, ob]
            S = rho_oo * (HA.T @ HA) / (N - 1) + task.R_OBS ** 2 * torch.eye(len(ob), device=dev)
            eps = task.R_OBS * torch.randn(N, len(ob), generator=gen, device=dev)
            innov = (y[None] + eps - xf[g][:, ob])                # (N, no)
            innov = innov - innov.mean(0, keepdim=True) + (y - mean_f[g, 0, ob])[None]   # centred perturbations
            d = torch.linalg.solve(S, innov.T)                    # (no, N)
            for j, hj in enumerate(hist):                         # filter (last) and lagged frames
                Aj = hj[g] - hj[g].mean(0, keepdim=True)
                Cxo = rho_xo.T * (Aj.T @ HA) / (N - 1)            # (n, no)
                new_hist[j][g] = hj[g] + (Cxo @ d).T
        # RTPS inflation on the current frame's analysis, then write it back into the model state
        xa = new_hist[-1]
        ma = xa.mean(1, keepdim=True)
        sd_a = (xa - ma).std(1).clamp(min=1e-6)
        xa = ma + (xa - ma) * (1 + rtps * (sd_f - sd_a) / sd_a)[:, None]
        new_hist[-1] = xa
        wh = refine_add(wh, ((xa - xf) * scale).reshape(G, N, NO, NO))
        hist = new_hist
        for l in LAGS:
            s = t - l
            if s >= 0 and len(hist) > l:
                est[l][:, s] = hist[-1 - l].mean(1).reshape(G, NO, NO).cpu().numpy()
        if t % 16 == 0:
            e0 = est[0][:, t] - X[:, t]
            print(f"  t {t} filter rmse {np.sqrt(np.mean(e0 ** 2)):.3f} spread {float(sd_f.mean()):.3f}", flush=True)
    for l in LAGS:                                                # frames near the end never reach lag l
        est[l][:, T - l:] = np.nan
    return est


if __name__ == "__main__":
    tag = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    locs = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [4.0, 8.0]
    rtpss = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.5, 0.9]
    X, Y, MASK, PEXP, FRAME, names, scale = task.test_groups()
    T = X.shape[1]
    BURN, TAIL = int(os.environ.get("ADC_BURN", 20)), int(os.environ.get("ADC_TAIL", 20))
    ev = slice(BURN, T - TAIL)
    out_fn = f"results_kolmogorov_{tag}.json"
    allres = json.load(open(out_fn)) if os.path.exists(out_fn) else []
    for loc in locs:
        for a in rtpss:
            name = f"enkf_N{N}_loc{loc:g}_rtps{a:g}"
            if any(r["method"] == name for r in allres):
                continue
            t0 = time.time()
            est = run(N, loc, a, X, Y, MASK, scale)
            for l in LAGS:
                by = {}
                for g, gname in enumerate(names):
                    e, x = est[l][g][ev], X[g][ev]
                    r = dict(method=name, param=l, group=gname, pattern=gname.split("/")[0],
                             rmse=float(np.sqrt(np.mean((e - x) ** 2)) * scale),
                             rmse_std_units=float(np.sqrt(np.mean((e - x) ** 2))), cell_latency=float(l))
                    allres.append(r)
                    by.setdefault(r["pattern"], []).append(r["rmse"])
                print(name, "lag", l, f"{time.time() - t0:.0f}s", " ".join(f"{p} {np.mean(v):.4f}" for p, v in by.items()),
                      flush=True)
            json.dump(allres, open(out_fn, "w"))
    print("wrote", out_fn, len(allres))
