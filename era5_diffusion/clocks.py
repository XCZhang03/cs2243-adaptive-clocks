"""Precompute, for every (observing system, test period): truth, readings, mask,
clock variances (oracle and expected-coverage) and exact Kalman references.
Both the linear and the diffusion samplers read this file, so they see identical
readings and schedules. CPU only."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from multiprocessing import Pool
import numpy as np
import sys, os; sys.path.insert(0, os.environ.get("ADC_CODE", os.path.dirname(os.path.abspath(__file__))))
from common import (DATA, CLOCKS, NSEG, T, BURN, TAIL, H, WCAP, PATTERNS, ERA5System, segment,
                    kalman, rts_from, clock_variances, clock_variances_expected)

LAGS_REF = list(range(16))


def one(args):
    pattern, seg = args
    d = dict(np.load(DATA))
    sysm = ERA5System(d)
    x, y, mask, pexp, steps = segment(d, pattern, seg)
    PFo, PSo = clock_variances(sysm, mask, H, WCAP)
    PFe, PSe = clock_variances_expected(sysm, mask, pexp, H, WCAP)
    mp, Pp, mf, Pf = kalman(sysm, mask, y)
    full = rts_from(sysm, mp, Pp, mf, Pf, T - 1, 0)
    lagm = np.zeros((len(LAGS_REF), T, x.shape[1]))
    for t in range(T):
        sm = rts_from(sysm, mp, Pp, mf, Pf, t, max(0, t - LAGS_REF[-1]))
        for L in LAGS_REF:
            if t - L >= 0:
                lagm[L, t - L] = sm[t - L][0]
    ev = slice(BURN, T - TAIL)
    std = d["std"]
    rk = lambda est: float(np.sqrt(np.mean(((est[ev] - x[ev]) * std) ** 2)))
    refs = dict(kalman_filter=rk(mf), rts_smoother=rk(np.array([full[t][0] for t in range(T)])),
                climatology=rk(np.zeros_like(x)), obs_per_step=float(mask.sum(1).mean()),
                kalman_lag={L: rk(lagm[L]) for L in LAGS_REF})
    print(pattern, seg, json.dumps({k: v for k, v in refs.items() if k != "kalman_lag"}), flush=True)
    return dict(x=x, y=y, mask=mask, pexp=pexp, steps=steps, PFo=PFo, PSo=PSo, PFe=PFe, PSe=PSe), refs


if __name__ == "__main__":
    jobs = [(p, s) for p in PATTERNS for s in range(NSEG)]
    with Pool(min(len(jobs), int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))) as pool:
        res = pool.map(one, jobs, chunksize=1)
    arr = {k: np.stack([r[0][k] for r in res]) for k in res[0][0]}
    for k in ("PFo", "PSo", "PFe", "PSe", "x", "y"):
        arr[k] = arr[k].astype(np.float32)
    os.makedirs(os.path.dirname(CLOCKS), exist_ok=True)
    np.savez(CLOCKS, groups=np.array([f"{p}/{s}" for p, s in jobs]), **arr)
    refs = [dict(pattern=p, seg=s, **r[1]) for (p, s), r in zip(jobs, res)]
    json.dump(refs, open(os.path.join(os.path.dirname(CLOCKS), "kalman_refs.json"), "w"), indent=1)
    print("wrote", CLOCKS)
