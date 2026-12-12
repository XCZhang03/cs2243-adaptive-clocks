"""Tier 2 sweep: streaming sampler with the learned Lorenz-96 denoiser.

Same clock rules as Tier 1. Each denoiser call moves every cell one level
down a fixed sigma grid (never below its target), with a per-cell ancestral
step. The adaptive clock reads P^f, P^s from a 100-member lagged EnKS run on
the same observations; a 1000-member EnKS gives the reference accuracy.
Writes results.json in the current directory."""
import json
import os
import sys
import time
import numpy as np
import torch
from l96 import K, trajectories, make_pattern, LaggedEnKS, clock_from_ensemble
from model import Denoiser, MU, STD, SIG_CAP

T, BURN, TAIL, M, H, W, S = 250, 50, 10, 32, 8, 8, 16
R_N = 0.1                      # sensor noise in normalized units
R = R_N * STD                  # ... and in physical units
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CKPT = sys.argv[2] if len(sys.argv) > 2 else "denoiser.pt"
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
RUN_PATTERNS = [p for p in os.environ.get("PATTERNS", ",".join(PATTERNS)).split(",") if p]
LAGS = [0, 1, 2, 4, 7]
EPS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
BUDGETS = [2, 3, 4]  # max grid levels per cell per step (deadline-aware)
EPS_B = [0.001, 0.01, 0.1]
RUN_SET = os.environ.get("RUN_SET", "all")  # all | base | budget | wait
INF = float("inf")
dev = "cuda" if torch.cuda.is_available() else "cpu"
GRID = np.concatenate([np.geomspace(SIG_CAP, 0.01, S - 1), [0.0]])


def sigma_star(Pf, Ps, eps):
    if eps == 0:  # clocks off: nothing commits early, only the deadline moves cells
        return np.full(np.shape(Pf), INF)
    e = np.exp(2 * eps)
    return np.sqrt(np.maximum(0.0, (Pf - e * Ps) / (e - 1)))


def next_level(s, tgt):
    """One grid level below s, but not below tgt (s, tgt: arrays)."""
    lower = np.where(GRID[None, :] < s[..., None], GRID[None, :], -1.0).max(-1)
    return np.maximum(lower, tgt)


class Sampler:
    """Window of up to W live frames after one committed context frame."""

    def __init__(self, model, rng):
        self.model, self.rng = model, rng
        self.ctx = np.zeros((M, K)); self.ctx_s = INF   # unknown before first commit
        self.frames = []                                 # dicts: t, z (M,K), s (K,)

    def add(self, t, obs_idx, y_n):
        z, s = np.zeros((M, K)), np.full(K, INF)
        s[obs_idx] = R_N
        z[:, obs_idx] = y_n[None, :]                     # Rule 1 at s = infinity
        self.frames.append(dict(t=t, z=z, s=s))

    def _call(self, z, s):
        """Denoise the padded window once. z (M,W,K), s (W,K) -> D (M,W,K)."""
        zz = np.concatenate([self.ctx[:, None], z], 1)
        ss = np.concatenate([np.full((1, K), 0.0 if np.isfinite(self.ctx_s) else SIG_CAP * 10), s], 0)
        ss = np.where(np.isfinite(ss), ss, SIG_CAP * 10)
        zt = torch.tensor(zz, dtype=torch.float32, device=dev)
        st = torch.tensor(np.broadcast_to(ss, zz.shape).copy(), dtype=torch.float32, device=dev)
        with torch.no_grad():
            return self.model(zt, st)[:, 1:].cpu().numpy()

    def descend(self, z, s, tgt):
        """Walk every cell down the grid to its target. Returns z, s, calls."""
        calls = 0
        while np.any(s > tgt):
            s_new = np.where(s > tgt, next_level(s, tgt), s)
            D = self._call(z, s)
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = np.where(np.isfinite(s) & (s > 0), s_new**2 / np.where(s > 0, s, 1) ** 2, 0.0)
            frac = np.where(s_new == s, 1.0, frac)
            std = np.where(s_new == s, 0.0, np.sqrt(np.maximum(np.where(np.isfinite(s_new), s_new, 0) ** 2 * (1 - frac), 0)))
            z = frac * z + (1 - frac) * D + std * self.rng.standard_normal(z.shape)
            s, calls = s_new, calls + 1
        return z, s, calls

    def window(self):
        n = len(self.frames)
        z = np.zeros((M, W, K)); s = np.full((W, K), INF)
        for k, fr in enumerate(self.frames):
            z[:, k], s[k] = fr["z"], fr["s"]
        return z, s, n

    def store(self, z, s, n):
        for k in range(n):
            self.frames[k]["z"], self.frames[k]["s"] = z[:, k], s[k]

    def pop_committed(self, out, lat, t):
        while self.frames and np.all(self.frames[0]["s"] == 0):
            fr = self.frames.pop(0)
            out[fr["t"]] = fr["z"]; lat[fr["t"]] = t - fr["t"]
            self.ctx, self.ctx_s = fr["z"], 0.0


def run(model, truth, mask, y, rule, rng, lag=None, eps=None, clock=None, budget=None):
    smp = Sampler(model, rng)
    out = np.zeros((T, M, K)); lat = np.full(T, np.nan); cost = np.zeros(T)
    cell_lat = np.full((T, K), np.nan)  # steps until each cell reaches sigma = 0
    for t in range(T):
        o = np.where(mask[t])[0]
        smp.add(t, o, (y[t, o] - MU) / STD)
        z, s, n = smp.window()
        tgt = s.copy()
        for k in range(n):
            age = t - smp.frames[k]["t"]
            if rule == "lag":
                frac = (age + 1) / (lag + 1)
                lvl = 0.0 if frac >= 1 else GRID[min(S - 1, int(np.ceil(frac * (S - 1) - 1e-9)))]
                tgt[k] = np.minimum(s[k], lvl)
            elif rule == "adaptive":
                Pf, Ps = clock[t]
                ss = 0.0 if age >= W - 1 else sigma_star(Pf[W - 1 - age], Ps[W - 1 - age], eps)
                tgt[k] = np.minimum(s[k], ss)
                if budget is not None and age < W - 1:
                    # at most `budget` grid levels per step, and fast enough to reach
                    # sigma = 0 by the age-(W-1) deadline (same rule as Tier 1)
                    n_ge = np.sum(GRID[None, :] >= s[k][:, None], 1)
                    floor = GRID[np.minimum(n_ge + budget - 1, S - 1)]
                    cap = GRID[max(0, (S - 1) - budget * (W - 1 - age))]
                    tgt[k] = np.minimum(np.minimum(np.maximum(tgt[k], floor), cap), s[k])
        if rule == "resmooth":
            # re-sample the whole window from its readings; keep only the frame that ages out
            if smp.frames and t - smp.frames[0]["t"] >= W - 1:
                zf, sf, calls = smp.descend(z, s, np.where(np.arange(W)[:, None] < n, 0.0, s))
                smp.frames[0]["z"], smp.frames[0]["s"] = zf[:, 0], np.zeros(K)
                cost[t] = calls * n
        else:
            s0 = s.copy()
            z, s, calls = smp.descend(z, s, tgt)
            smp.store(z, s, n)
            cost[t] = calls * n
            for k in range(n):
                newly = (s[k] == 0) & (s0[k] > 0)
                cell_lat[smp.frames[k]["t"], newly] = t - smp.frames[k]["t"]
        smp.pop_committed(out, lat, t)
    if smp.frames:  # flush at the end of the run
        z, s, n = smp.window()
        z, s, _ = smp.descend(z, s, np.where(np.arange(W)[:, None] < n, 0.0, s))
        for k, fr in enumerate(smp.frames):
            out[fr["t"]] = z[:, k]; lat[fr["t"]] = T - 1 - fr["t"]
    return out * STD + MU, lat, cost, cell_lat


def crps_ens(ens, truth):
    """ens (T, M, K), truth (T, K)."""
    a = np.mean(np.abs(ens - truth[:, None]), 1)
    b = np.mean(np.abs(ens[:, :, None] - ens[:, None, :]), (1, 2))
    return float(np.mean(a - 0.5 * b))


def one(model, pattern, seed):
    rng = np.random.default_rng(1000 * seed + PATTERNS.index(pattern) + 7)
    truth = trajectories(1, T, rng)[0]
    mask = make_pattern(pattern, T, rng)
    y = truth + R * rng.standard_normal(truth.shape)
    ev = slice(BURN, T - TAIL)
    rmse = lambda est: float(np.sqrt(np.mean((est[ev] - truth[ev]) ** 2)))
    res = []

    # references (1000 members) and the clock ensemble (100 members), same readings
    t0 = time.time()
    ref = LaggedEnKS(1000, W - 1, R, rng)
    clk = LaggedEnKS(100, W - 1, R, rng)
    est = {L: np.zeros((T, K)) for L in LAGS}
    clock = []
    for t in range(T):
        if t:
            ref.forecast(); clk.forecast()
        o = np.where(mask[t])[0]
        ref.update(o, y[t, o]); clk.update(o, y[t, o])
        for L in LAGS:
            if t - L >= 0:
                est[L][t - L] = ref.E[:, W - 1 - L].mean(0)
        Pf, Ps = clock_from_ensemble(clk, mask[t + 1:t + 1 + H], R, H)
        clock.append((Pf / STD**2, Ps / STD**2))
    for L in LAGS:
        res.append(dict(method="enks", param=L, rmse=rmse(est[L]), latency=float(L)))
    t_ref = time.time() - t0

    runs = []
    if RUN_SET in ("all", "base"):
        runs += [("lag", dict(lag=L), L) for L in LAGS]
        runs += [("adaptive", dict(eps=e, clock=clock), e) for e in EPS]
        runs += [("resmooth", dict(), W - 1)]
    if RUN_SET in ("all", "budget"):
        runs += [("adaptive_b%d" % B, dict(eps=e, clock=clock, budget=B), e)
                 for B in BUDGETS for e in EPS_B]
    if RUN_SET == "wait":  # clocks-off ablation; every method gets the same sampling noise
        runs += [("lag", dict(lag=7), 7)]
        runs += [("adaptive_b%d" % B, dict(eps=e, clock=clock, budget=B), e)
                 for B in BUDGETS for e in (0.0, 0.001, 0.01)]
    for rule, kw, param in runs:
        r_run = np.random.default_rng([seed, PATTERNS.index(pattern), 7]) if RUN_SET == "wait" else rng
        out, lat, cost, clat = run(model, truth, mask, y, rule.split("_b")[0], r_run, **kw)
        res.append(dict(method=rule, param=param, rmse=rmse(out.mean(1)),
                        crps=crps_ens(out[ev], truth[ev]), latency=float(np.nanmean(lat[ev])),
                        cell_latency=float(np.nanmean(clat[ev])), cost=float(np.mean(cost[ev]))))
    for r in res:
        r.update(pattern=pattern, seed=seed)
    print(f"{pattern} seed {seed} done (refs {t_ref:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    model = Denoiser().to(dev)
    model.load_state_dict(torch.load(CKPT, map_location=dev))
    model.eval()
    allres = []
    for p in RUN_PATTERNS:
        for s in range(SEEDS):
            allres += one(model, p, s)
            json.dump(allres, open("results.json", "w"), indent=1)
    print("wrote results.json with", len(allres), "rows")
