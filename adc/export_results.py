"""Compact, versionable result tables: one CSV row per (run, method, param, observing system)
with the mean over test groups of every numeric metric and the mean per-cell wait.
Usage: python -m adc.export_results <out.csv> <name>=<dir> [<name>=<dir> ...]"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict
import numpy as np

SKIP = {"param", "group", "seg", "calls", "look_calls", "rb_calls", "seconds"}
out, specs = sys.argv[1], sys.argv[2:]
agg, keys = defaultdict(list), set()
for spec in specs:
    name, d = spec.split("=", 1)
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True)):
        for r in json.load(open(f)):
            agg[(name, r["method"], str(r["param"]), r["pattern"])].append(r)
            keys |= {k for k, v in r.items() if isinstance(v, (int, float)) and k not in SKIP}
order = ["cell_latency"] + sorted(k for k in keys if k != "cell_latency")
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "method", "param", "pattern", "n_groups"] + order)
    for (name, m, p, pat), rs in sorted(agg.items()):
        vals = [np.nanmean([r[k] for r in rs if k in r]) if any(k in r for r in rs) else "" for k in order]
        w.writerow([name, m, p, pat, len(rs)] + [f"{v:.5g}" if v != "" else "" for v in vals])
print("wrote", out, len(agg), "rows")
