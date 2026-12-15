"""Baseline: the exact linear-Gaussian sampler (tier1/lg.run_sampler), refitted on the
same 1979-2018 training years, on the same readings and schedules as run_diff.py.
CPU only. Usage: python run_linear.py <tag> [main|b3]"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.environ.get("ADC_CODE", os.path.dirname(os.path.abspath(__file__))))
from common import DATA, CLOCKS, T, BURN, TAIL, M, WCAP, PATTERNS, ERA5System, configs, crps_ens  # noqa: E402
from lg import run_sampler  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "linear"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "main"
d = dict(np.load(DATA))
c = dict(np.load(CLOCKS))
groups = [str(g) for g in c["groups"]]
CFG = configs(WHICH)


def one(job):
    g, ci = job
    name, rule, kw, param = CFG[ci]
    pattern, seg = groups[g].split("/")
    seg = int(seg)
    sysm = ERA5System(d)
    x, y, mask = c["x"][g].astype(np.float64), c["y"][g].astype(np.float64), c["mask"][g]
    kw = dict(kw)
    clock = kw.pop("clock", None)
    if rule == "adaptive":
        PF, PS = (c["PFo"][g], c["PSo"][g]) if clock == "oracle" else (c["PFe"][g], c["PSe"][g])
        kw.update(PF=PF.astype(np.float64), PS=PS.astype(np.float64))
    rng = np.random.default_rng([seg, PATTERNS.index(pattern), 11])
    out, lat, cost, clat, ccost = run_sampler(sysm, mask, y, rule, M, rng, cell_cost=True, **kw)
    ev = slice(BURN, T - TAIL)
    std = d["std"]
    mean = out.mean(-1)
    return dict(method=name, param=param, pattern=pattern, seg=seg,
                rmse_K=float(np.sqrt(np.mean(((mean[ev] - x[ev]) * std) ** 2))),
                rmse=float(np.sqrt(np.mean((mean[ev] - x[ev]) ** 2))),
                crps_K=crps_ens(out[ev] * std[None, :, None], x[ev] * std[None, :]),
                spread_K=float(np.sqrt(np.mean((out[ev].std(-1) * std) ** 2))),
                cell_latency=float(np.nanmean(clat[ev])), cell_latency_max=float(np.nanmax(clat[ev])),
                cell_cost=float(np.mean(ccost[ev])),
                lat_map=np.nanmean(clat[ev], 0).round(3).tolist(),
                mse_map_K=np.mean(((mean[ev] - x[ev]) * std) ** 2, 0).round(5).tolist())


if __name__ == "__main__":
    jobs = [(g, ci) for ci in range(len(CFG)) for g in range(len(groups))]
    res = []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            res.append(r)
            if i % 24 == 23:
                print(i + 1, "of", len(jobs), flush=True)
                json.dump(res, open(f"results_{TAG}.json", "w"))
    json.dump(res, open(f"results_{TAG}.json", "w"))
    print("wrote", f"results_{TAG}.json", len(res))
