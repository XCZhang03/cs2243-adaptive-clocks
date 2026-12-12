"""Adaptive diffusion clocks on real ERA5 weather with a simulated observing system.

Truth: held-out 2021 ERA5 2 m temperature anomalies (standardized) over Europe / N. Atlantic.
Prior: linear-Gaussian model fitted on 2019-2020 (prep.py); exact denoiser for that model.
Observations (an OSSE, the standard way weather centres test observing systems):
  stations  land weather stations (half report each 6 h), sparse ships/buoys at sea
  sat1      one sun-synchronous polar orbiter (13:30 local time), 2400 km swath, 50% clear sky
  sat3      three orbiters (13:30, 21:30, 05:30), the backbone of today's global system
  mix       stations + three orbiters
Satellite coverage is fully predictable from the orbits, but uneven in space and time.
Methods and metrics are exactly those of the floating-window Tier 1 sweep (run_float.py).
Usage: python run_era5.py [n_segments] [T] [smoke]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys as _sys
import time
from multiprocessing import Pool
import numpy as np

_sys.path.insert(0, "/n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1")
from lg import System, kalman, rts_from, clock_variances, run_sampler, crps_ens  # noqa: E402

DATA = "/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/data/era5/era5_eu.npz"
NSEG = int(_sys.argv[1]) if len(_sys.argv) > 1 else 6
T = int(_sys.argv[2]) if len(_sys.argv) > 2 else 250
SMOKE = len(_sys.argv) > 3 and _sys.argv[3] == "smoke"
EXTRA = len(_sys.argv) > 3 and _sys.argv[3] == "extra"   # fill in baseline grid only
DL4 = len(_sys.argv) > 3 and _sys.argv[3] == "dl4"       # no-clocks schedule with step limit B = 4
BURN, TAIL, M, H, WCAP, R_OBS = 50, 20, 32, 8, 16, 0.2
if SMOKE:
    BURN, TAIL = 10, 5
PATTERNS = ["stations", "sat1", "sat3", "mix"]
LAGS = [0, 1, 2, 4, 7, 10, 15]
DEADLINES = [2, 4, 7, 10, 15]
BUDGETS = [3, 4]
EPS = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
ORBIT_H = 101.0 / 60.0          # orbital period (hours)
HALF_SWATH_KM = 1200.0           # ~2400 km swath (IASI / AMSU class sounders)
CLEAR = 0.5                      # fraction of swath cells with a usable (clear-sky) retrieval


class ERA5System(System):
    def __init__(self, d, r):
        self.N, self.r = d["A"].shape[0], r
        self.A, self.Q, self.Pinf = d["A"], d["Q"], d["Pinf"]
        self._prior_cache = {}


def make_obs(name, steps, d, rng):
    """Boolean mask (T, N) for global 6-hourly indices `steps`."""
    lons, lats, land = d["lons"], d["lats"], d["land"] > 0.5
    nx, ny = len(lons), len(lats)
    lon_c, lat_c = np.repeat(lons, ny), np.tile(lats, nx)
    Tn, N = len(steps), nx * ny
    m = np.zeros((Tn, N), bool)
    if name in ("stations", "mix"):
        p = np.where(land, 0.5, 0.04)
        m |= rng.random((Tn, N)) < p[None, :]
    sats = {"sat1": [13.5], "sat3": [13.5, 21.5, 5.5], "mix": [13.5, 21.5, 5.5]}.get(name, [])
    half_deg = HALF_SWATH_KM / (111.32 * np.cos(np.deg2rad(lat_c)))
    for lt in sats:
        u0 = rng.uniform(0, ORBIT_H)
        for i, s in enumerate(steps):
            h0 = 6.0 * s - 3.0                         # analysis window [h0, h0 + 6) in absolute hours
            n0 = int(np.ceil((h0 - u0) / ORBIT_H))
            cover = np.zeros(N, bool)
            for n in range(n0, n0 + 5):
                u = u0 + n * ORBIT_H
                if u >= h0 + 6.0:
                    break
                for node in (lt, lt + 12.0):             # ascending and descending pass
                    lam = 15.0 * (node - (u % 24.0))
                    dl = np.abs((lon_c - lam + 180.0) % 360.0 - 180.0)
                    cover |= dl < half_deg
            m[i] |= cover & (rng.random(N) < CLEAR)
    return m


def one(args):
    pattern, seg = args
    d = dict(np.load(DATA))
    sysm = ERA5System(d, R_OBS)
    std = d["std"]
    test0 = int(np.searchsorted(d["idx"], d["i_test"]))
    start = test0 + seg * 240
    x = d["Z"][start:start + T]
    steps = d["idx"][start:start + T]
    rng = np.random.default_rng([seg, PATTERNS.index(pattern), 5])
    mask = make_obs(pattern, steps, d, rng)
    y = x + R_OBS * rng.standard_normal(x.shape)
    ev = slice(BURN, T - TAIL)

    def kelvin_rmse(est):
        return float(np.sqrt(np.mean(((est[ev] - x[ev]) * std) ** 2)))

    t0 = time.time()
    mp, Pp, mf, Pf = kalman(sysm, mask, y)
    sm = rts_from(sysm, mp, Pp, mf, Pf, T - 1, 0)
    res = [dict(method="rts_smoother", param=None, rmse_K=kelvin_rmse(np.array([sm[t][0] for t in range(T)]))),
           dict(method="kalman_filter", param=None, rmse_K=kelvin_rmse(mf)),
           dict(method="climatology", param=None, rmse_K=kelvin_rmse(np.zeros_like(x))),
           dict(method="obs_per_step", param=None, value=float(mask.sum(1).mean()))]
    PF, PS = clock_variances(sysm, mask, H, WCAP)
    runs = [("lag", dict(lag=L, Wmax=max(L + 1, 2)), L) for L in LAGS]
    runs += [("deadline", dict(eps=0.0, PF=PF, PS=PS, budget=3, Wmax=D + 1), D) for D in DEADLINES]
    runs += [("adaptive_b%d" % B, dict(eps=e, PF=PF, PS=PS, budget=B, Wmax=WCAP), e)
             for B in BUDGETS for e in EPS]
    if SMOKE:
        runs = [runs[4], runs[9], runs[-6]]
    if EXTRA:
        runs = [("lag", dict(lag=L, Wmax=L + 1), L) for L in (3, 5, 6)]
        runs += [("deadline", dict(eps=0.0, PF=PF, PS=PS, budget=3, Wmax=D + 1), D) for D in (3, 5, 6)]
        res = []
    if DL4:
        runs = [("deadline_b4", dict(eps=0.0, PF=PF, PS=PS, budget=4, Wmax=D + 1), D) for D in (2, 3, 4, 5, 6, 7, 10, 15)]
        res = []
    for rule, kw, param in runs:
        r2 = np.random.default_rng([seg, PATTERNS.index(pattern), 11])
        name = "adaptive" if rule.startswith("deadline") or rule.startswith("adaptive") else rule
        t1 = time.time()
        out, lat, cost, clat, ccost = run_sampler(sysm, mask, y, name, M, r2, cell_cost=True, **kw)
        mean = out.mean(-1)
        res.append(dict(method=rule, param=param, rmse_K=kelvin_rmse(mean),
                        rmse=float(np.sqrt(np.mean((mean[ev] - x[ev]) ** 2))),
                        crps_K=float(crps_ens(out[ev] * std[None, :, None], x[ev] * std[None, :])),
                        cell_latency=float(np.nanmean(clat[ev])),
                        cell_latency_max=float(np.nanmax(clat[ev])),
                        cost=float(np.mean(cost[ev])), cell_cost=float(np.mean(ccost[ev])),
                        lat_map=np.nanmean(clat[ev], 0).round(3).tolist(),
                        mse_map_K=np.mean(((mean[ev] - x[ev]) * std) ** 2, 0).round(5).tolist(),
                        seconds=round(time.time() - t1, 1)))
        print(pattern, seg, rule, param, "rmse_K %.3f lat %.2f  %.0fs" % (res[-1]["rmse_K"], res[-1]["cell_latency"], res[-1]["seconds"]), flush=True)
    obs_freq = mask[ev].mean(0).round(4).tolist()
    for r in res:
        r.update(pattern=pattern, seg=seg)
    if not (EXTRA or DL4):
        res.append(dict(method="obs_freq_map", param=None, pattern=pattern, seg=seg, value=obs_freq))
    print(pattern, seg, "done in %.0fs" % (time.time() - t0), flush=True)
    return res


if __name__ == "__main__":
    jobs = [(p, s) for s in range(NSEG) for p in PATTERNS]
    with Pool(min(len(jobs), int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))) as pool:
        allres = [r for rs in pool.map(one, jobs, chunksize=1) for r in rs]
    fn = "results_era5_smoke.json" if SMOKE else ("results_era5_extra.json" if EXTRA else ("results_era5_dl4.json" if DL4 else "results_era5.json"))
    json.dump(allres, open(fn, "w"))
    print("wrote", fn, "with", len(allres), "rows")
