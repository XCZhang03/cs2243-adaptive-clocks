"""Streaming assimilation sweep for a task with its trained diffusion prior.
Usage: python -m adc.run_task <task> <ckpt> <tag> [name or name=param,...]
Env: ADC_M (members, 32), ADC_TMAX, ADC_BURN, ADC_TAIL, ADC_POOL, ADC_LOC, ADC_CHUNK."""
import importlib
import json
import os
import sys
import time
import numpy as np
import torch

from .core import Stream, default_configs, crps_ens
from .unet import UNet

task = importlib.import_module(f"adc.tasks.{sys.argv[1]}")
CKPT, TAG = sys.argv[2], sys.argv[3]
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
torch.backends.cudnn.benchmark = True

sd = torch.load(CKPT, map_location="cuda")
cfg = sd["cfg"]
model = UNet(n_static=task.n_static, n_frame=task.n_frame, **cfg["net"]).cuda()
model.load_state_dict(sd["ema"]); model.eval()
X, Y, MASK, PEXP, FRAME, names, scale = task.test_groups()
T = int(os.environ.get("ADC_TMAX", X.shape[1]))
X, Y, MASK, PEXP = X[:, :T], Y[:, :T], MASK[:, :T], PEXP[:, :T]
BURN = int(os.environ.get("ADC_BURN", getattr(task, "BURN", 20)))
TAIL = int(os.environ.get("ADC_TAIL", getattr(task, "TAIL", 20)))
st = Stream(model, cfg, X, Y, MASK, PEXP, FRAME, task.static, task.R_OBS, M=int(os.environ.get("ADC_M", 32)),
            chunk=int(os.environ.get("ADC_CHUNK", 64)), pool=int(os.environ.get("ADC_POOL", 1)),
            loc=float(os.environ.get("ADC_LOC", 4.0)), periodic=task.periodic, nlive=cfg["NLIVE"],
            tloc=float(os.environ.get("ADC_TLOC", getattr(task, "TLOC", 1.0))),
            look_grid=tuple(float(v) for v in os.environ.get("ADC_LOOK", "10,3,1,0.3,0.1,0").split(",")))
cfgs = getattr(task, "configs", default_configs)()

out_fn = f"results_{task.name}_{TAG}.json"
allres = json.load(open(out_fn)) if os.path.exists(out_fn) else []
done = {(r["method"], r["param"]) for r in allres}
ev = slice(BURN, T - TAIL)
for ci, (name, rule, kw, param) in enumerate(cfgs):
    if (ONLY and name not in ONLY and f"{name}={param}" not in ONLY) or (name, param) in done:
        continue
    Zs, clat, ccost, info = st.run(rule, kw, seed=1000 + ci, progress=25)
    ens = Zs.cpu().numpy()                                       # (G, M, T, H, W)
    for g, gname in enumerate(names):
        e, x = ens[g][:, ev], X[g][ev]
        mean = e.mean(0)
        allres.append(dict(method=name, param=param, group=gname, pattern=gname.split("/")[0],
                           rmse=float(np.sqrt(np.mean((mean - x) ** 2)) * scale),
                           rmse_std_units=float(np.sqrt(np.mean((mean - x) ** 2))),
                           crps=crps_ens(e * scale, x * scale, axis_m=0),
                           spread=float(np.sqrt(np.mean(e.var(0))) * scale),
                           cell_latency=float(np.nanmean(clat[g][ev])),
                           cell_latency_max=float(np.nanmax(clat[g][ev])),
                           cell_cost=float(np.mean(ccost[g][ev])), **info))
        if st.rb_on:
            rb = st.rb[g][ev]
            allres[-1].update(rmse_rb=float(np.sqrt(np.mean((rb - x) ** 2)) * scale))
        if hasattr(task, "extra_metrics"):
            allres[-1].update(task.extra_metrics(gname, ens[g].mean(0), ev, X[g]))
            if st.rb_on:
                allres[-1].update({f"{k}_rb": v for k, v in task.extra_metrics(gname, st.rb[g], ev, X[g]).items()})
    rows = [r for r in allres if r["method"] == name and r["param"] == param]
    by = {}
    for r in rows:
        by.setdefault(r["pattern"], []).append(r["rmse"])
        if "rmse_rb" in r:
            by.setdefault(r["pattern"] + "_rb", []).append(r["rmse_rb"])
    print(name, param, f"calls {info['calls']}+{info['look_calls']}+{info['rb_calls']} {info['seconds']:.0f}s",
          " ".join(f"{p} {np.mean(v):.4f}" for p, v in by.items()),
          f"lat {np.mean([r['cell_latency'] for r in rows]):.2f}", flush=True)
    json.dump(allres, open(out_fn, "w"))
    if os.environ.get("ADC_SAVE_MAPS"):
        # per-cell wait, observing mask, truth and ensemble mean/spread for the first group of
        # each observing system (for figures)
        first = {}
        for g, gname in enumerate(names):
            first.setdefault(gname.split("/")[0], g)
        np.savez_compressed(f"maps_{task.name}_{TAG}_{name}={param}.npz",
                            **{f"{p}_{k}": v for p, g in first.items() for k, v in dict(
                                lat=clat[g].astype(np.float32), mask=MASK[g], pexp=PEXP[g].astype(np.float32),
                                truth=(X[g] * scale).astype(np.float32),
                                mean=(ens[g].mean(0) * scale).astype(np.float32),
                                spread=(ens[g].std(0) * scale).astype(np.float32),
                                rb=(st.rb[g] * scale).astype(np.float32)).items()})
print("wrote", out_fn, len(allres))
