"""Paper figure: error vs mean per-cell wait on four test beds, from the compact CSVs in
results/. Fixed lag and wait-then-descend schedules against the gated clock (expected
coverage). Usage: python -m adc.plot_paper <out.pdf> [2x2]"""
import csv
import sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [("results/kolmogorov.csv", "sweep_rbr", "swath1", ["rmse", "rmse_rb"], 1, "frames",
           "Kolmogorov flow, one swath", "RMSE (vorticity)"),
          ("results/era5h.csv", "sweep_v2", "sat1", ["rmse"], 1, "hours",
           "ERA5 hourly, one polar orbiter", "RMSE (K)"),
          ("results/era5_6h.csv", "", "stations", ["rmse"], 6, "hours",
           "ERA5 6-hourly, stations", "RMSE (K)"),
          ("results/sst.csv", "sweep_v2", "l3s", ["rmse_held_K"], 1, "days",
           "SST, real clouds", "RMSE on held-out retrievals (K)")]
# ERA5 hourly wait-then-descend with D = 23 is invalid: D plus the descent exceeds the live window
EXCLUDE = {("results/era5h.csv", "deadline_b4", "23")}
FAM = [("lag", "Fixed lag", "#9aa3ad", "o", "--"),
       ("deadline", "Wait, then descend", "#f47230", "s", "-"),
       ("gate", "Adaptive clock (ours)", "#257de0", "D", "-")]


def family(m):
    if m == "lag":
        return "lag"
    if m.startswith("deadline"):
        return "deadline"
    if m.startswith("gate") and m.endswith("expected"):
        return "gate"
    return None


grid = len(sys.argv) > 2 and sys.argv[2] == "2x2"           # 2 x 2 layout for slides
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4)) if grid else plt.subplots(1, 4, figsize=(13.5, 3.0))
axes = axes.ravel()
for ax, (fn, run, pat, metrics, unit, ulab, title, ylab) in zip(axes, PANELS):
    pts = defaultdict(list)
    for r in csv.DictReader(open(fn)):
        f = family(r["method"])
        if f is None or r["pattern"] != pat or (run and r["run"] != run) or (fn, r["method"], r["param"]) in EXCLUDE:
            continue
        vals = [float(r[m]) for m in metrics if r.get(m)]
        pts[f].append((unit * float(r["cell_latency"]), min(vals)))
    for f, lab, col, mk, ls in FAM:
        if not pts[f]:
            continue
        x, y = zip(*sorted(pts[f]))
        ax.plot(x, y, color=col, lw=2, ls=ls, marker=mk, ms=5, mec="white", mew=1.2, label=lab,
                zorder=3 if f == "gate" else 2)
    ax.set_title(title, fontsize=10, color="#191919")
    ax.set_xlabel(f"mean wait per cell ({ulab})", fontsize=9, color="#555555")
    ax.set_ylabel(ylab, fontsize=9, color="#555555")
    ax.grid(color="#e8e8e8", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#555555", labelsize=8)
    ys = [y for f in pts for _, y in pts[f]]
    lo, hi = min(ys), np.percentile(ys, 75)
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo))
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04 if grid else 1.07))
fig.tight_layout()
fig.savefig(sys.argv[1], bbox_inches="tight")
fig.savefig(sys.argv[1].rsplit(".", 1)[0] + ".png", dpi=150, bbox_inches="tight")
print("wrote", sys.argv[1])
