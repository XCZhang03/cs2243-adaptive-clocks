"""Linear-Gaussian reference estimator on the streaming test beds.

wiener : optimal interpolation with the climatological space-time covariance of the
         training data, i.e. the posterior mean of a stationary Gaussian prior that has the
         same mean and second-order statistics as the diffusion prior's training set
         (the best linear estimator under stationarity). The covariance is the biased
         space-time autocovariance of zero-padded training windows, so its circulant
         embedding is positive semi-definite and exact (no wrap-around) on the padded grid;
         periodic domains are not padded in space. For frame t at lag l the estimate uses
         every reading in frames t-P .. t+l (P = NLIVE), so every cell waits exactly l steps.
         The normal equations are solved by conjugate gradients with FFT matrix-vector
         products, batched over (group, frame).
Usage: python -m adc.baselines wiener <task> <tag> [lag,lag,...]
Writes results_<task>_<tag>.json rows (method 'wiener', param = lag) in adc.run_task's format.
"""
import importlib
import json
import os
import sys
import time
import numpy as np
import torch

dev = "cuda"
DT = torch.float64 if os.environ.get("ADC_FP64", "1") == "1" else torch.float32


def climatology(task, Tw, n_win=4096, B=64):
    """Per-cell mean (H, W) and spectral density of the padded space-time autocovariance."""
    rng = np.random.default_rng(0)
    H, W = task.H, task.W
    Hp, Wp = (H, W) if task.periodic else (2 * H, 2 * W)
    xs = []
    mu = torch.zeros(H, W, device=dev, dtype=DT)
    for _ in range(n_win // B):
        x = task.train_windows(B, rng)[0][:, :Tw].to(DT)
        xs.append(x.cpu()); mu += x.mean((0, 1))
    mu /= len(xs)
    acc = torch.zeros(2 * Tw, Hp, Wp // 2 + 1, device=dev, dtype=DT)
    for x in xs:
        x = x.to(dev) - mu
        F = torch.fft.rfftn(x, s=(2 * Tw, Hp, Wp), dim=(1, 2, 3))
        acc += (F.real ** 2 + F.imag ** 2).sum(0)
    spec = acc / (n_win * Tw * H * W)
    return mu, spec, (Hp, Wp)


def wiener(task, Y, MASK, lag, P, Tw, mu, spec, pad, ev, r, chunk=16, iters=600, tol=1e-6):
    """Estimates (G, T, H, W) on frames ev for one lag (frames outside ev are left at mu)."""
    G, T, H, W = Y.shape
    Hp, Wp = pad
    est = np.broadcast_to(mu.cpu().numpy(), (G, T, H, W)).copy()
    jobs = [(g, t) for g in range(G) for t in range(ev.start, ev.stop)]
    C = lambda v: torch.fft.irfftn(spec * torch.fft.rfftn(v, s=(2 * Tw, Hp, Wp), dim=(1, 2, 3)),
                                   s=(2 * Tw, Hp, Wp), dim=(1, 2, 3))[:, :Tw, :H, :W]
    worst = 0.0
    for i in range(0, len(jobs), chunk):
        jb = jobs[i:i + chunk]
        n = len(jb)
        m = np.zeros((n, Tw, H, W), bool)
        y = np.zeros((n, Tw, H, W))
        for k, (g, t) in enumerate(jb):
            lo, hi = max(0, t - P), min(T, t + lag + 1)        # window frames lo..hi-1 at offsets 0..
            m[k, :hi - lo] = MASK[g, lo:hi]
            y[k, :hi - lo] = Y[g, lo:hi]
        m = torch.tensor(m, device=dev)
        y = torch.where(m, torch.tensor(y, device=dev, dtype=DT) - mu, torch.zeros((), device=dev, dtype=DT))
        A = lambda w: torch.where(m, C(w) + r ** 2 * w, torch.zeros((), device=dev, dtype=DT))
        # conjugate gradients on the observed entries (w is zero off the mask)
        w = torch.zeros_like(y)
        res = y.clone()
        p = res.clone()
        rr = (res ** 2).sum((1, 2, 3))
        y2 = (y ** 2).sum((1, 2, 3)).clamp(min=1e-30)
        for it in range(iters):
            Ap = A(p)
            a = rr / (p * Ap).sum((1, 2, 3)).clamp(min=1e-30)
            w = w + a[:, None, None, None] * p
            res = res - a[:, None, None, None] * Ap
            rr_new = (res ** 2).sum((1, 2, 3))
            if bool((rr_new / y2 < tol ** 2).all()):
                rr = rr_new
                break
            p = res + (rr_new / rr.clamp(min=1e-30))[:, None, None, None] * p
            rr = rr_new
        worst = max(worst, float((rr / y2).sqrt().max()))
        xh = C(w) + mu
        for k, (g, t) in enumerate(jb):
            est[g, t] = xh[k, t - max(0, t - P)].cpu().numpy()
    return est, worst


if __name__ == "__main__":
    mode, tname, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    assert mode == "wiener"
    task = importlib.import_module(f"adc.tasks.{tname}")
    X, Y, MASK, PEXP, FRAME, names, scale = task.test_groups()
    T = int(os.environ.get("ADC_TMAX", X.shape[1]))
    X, Y, MASK = X[:, :T], Y[:, :T], MASK[:, :T]
    BURN = int(os.environ.get("ADC_BURN", getattr(task, "BURN", 20)))
    TAIL = int(os.environ.get("ADC_TAIL", getattr(task, "TAIL", 20)))
    ev = slice(BURN, T - TAIL)
    P, Tw = task.NLIVE, task.L
    lags = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1, 2, 4, 8, 15]
    t0 = time.time()
    mu, spec, pad = climatology(task, Tw)
    print(f"climatology {time.time() - t0:.0f}s", flush=True)
    out_fn = f"results_{task.name}_{tag}.json"
    allres = json.load(open(out_fn)) if os.path.exists(out_fn) else []
    for lag in lags:
        assert P + lag + 1 <= Tw, "window longer than the covariance support"
        if any(r["param"] == lag for r in allres):
            continue
        est, worst = wiener(task, Y, MASK, lag, P, Tw, mu, spec, pad, ev, task.R_OBS)
        rows = []
        for g, gname in enumerate(names):
            e, x = est[g][ev], X[g][ev]
            row = dict(method="wiener", param=lag, group=gname, pattern=gname.split("/")[0],
                       rmse=float(np.sqrt(np.mean((e - x) ** 2)) * scale),
                       rmse_std_units=float(np.sqrt(np.mean((e - x) ** 2))),
                       cell_latency=float(lag), cg_relres=worst)
            if hasattr(task, "extra_metrics"):
                row.update(task.extra_metrics(gname, est[g], ev, X[g]))
            rows.append(row)
        allres += rows
        by = {}
        for rw in rows:
            by.setdefault(rw["pattern"], []).append(rw["rmse"])
        print(f"wiener lag {lag} relres {worst:.1e} {time.time() - t0:.0f}s",
              " ".join(f"{p} {np.mean(v):.4f}" for p, v in by.items()), flush=True)
        json.dump(allres, open(out_fn, "w"))
    print("wrote", out_fn, len(allres))
