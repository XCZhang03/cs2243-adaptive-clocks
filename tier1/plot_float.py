"""Plots and tables for run_float.py: RMSE vs cost and RMSE vs per-cell latency."""
import json, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rs = json.load(open("results_float.json"))
P = ["P1", "P2", "P3", "P4", "P5"]
NAMES = dict(P1="Regular", P2="Gaps", P3="Bursts", P4="Uneven", P5="Swath")
g = collections.defaultdict(list)
for r in rs:
    g[(r["pattern"], r["method"], r["param"])].append(r)
agg = {}
for k, v in g.items():
    agg[k] = {m: float(np.nanmean([r.get(m, np.nan) for r in v])) for m in ("rmse", "crps", "cell_latency", "cost", "cell_cost")}
    agg[k]["rmse_se"] = float(np.std([r["rmse"] for r in v], ddof=1) / np.sqrt(len(v)))

STY = {"lag": ("#2B6CB0", "o", "-", "Fixed lag L"),
       "deadline": ("#14213D", "s", "--", "Deadline D (clocks off)"),
       "adaptive_b2": ("#E8A87C", "^", "-", "Adaptive, B=2"),
       "adaptive_b3": ("#B4561A", "^", "-", "Adaptive, B=3"),
       "adaptive_b4": ("#7A3A10", "^", "-", "Adaptive, B=4")}
for xkey, xlabel, fname in (("cost", "compute per step (calls x open frames)", "float_rmse_vs_cost.png"),
                            ("cell_latency", "per-cell latency (steps)", "float_rmse_vs_latency.png"),
                            ("cell_cost", "per-cell compute per step (levels crossed / N)", "float_rmse_vs_cellcost.png")):
    fig, axs = plt.subplots(1, 5, figsize=(26, 5.2))
    for ax, p in zip(axs, P):
        for m, (c, mk, ls, lab) in STY.items():
            ks = sorted([k for k in agg if k[0] == p and k[1] == m], key=lambda k: k[2])
            if not ks:
                continue
            xs = [agg[k][xkey] for k in ks]; ys = [agg[k]["rmse"] for k in ks]
            ax.plot(xs, ys, ls=ls, marker=mk, color=c, label=lab, lw=2, ms=7)
        rts = agg.get((p, "rts_smoother", None))
        if rts:
            ax.axhline(rts["rmse"], color="#6B7280", lw=1, ls=":", label="Exact smoother")
        ax.set_title(f"{p} {NAMES[p]}", loc="left"); ax.set_xlabel(xlabel); ax.grid(alpha=.3)
    axs[0].set_ylabel("RMSE of ensemble mean")
    axs[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)
    print("wrote", fname)

print("\n%-4s %-12s %6s %7s %7s %6s %6s %6s" % ("pat", "method", "param", "rmse", "se", "lat", "cost", "ccost"))
for k in sorted(agg, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])):
    a = agg[k]
    print("%-4s %-12s %6s %7.3f %7.4f %6.2f %6.1f %6.2f" % (k[0], k[1], k[2], a["rmse"], a["rmse_se"], a["cell_latency"], a["cost"], a["cell_cost"]))

# Pareto check in (cost, latency, rmse): is each adaptive point beaten by some baseline
# that is no worse on cost and latency? And does it beat some baseline on all three?
print("\nadaptive points vs baselines (lag + deadline):  dominated = some baseline is <= on cost, latency and rmse")
for p in P:
    base = [agg[k] for k in agg if k[0] == p and k[1] in ("lag", "deadline")]
    for k in sorted([k for k in agg if k[0] == p and k[1].startswith("adaptive")]):
        a = agg[k]
        dom = [b for b in base if b["cost"] <= a["cost"] + 1e-9 and b["cell_latency"] <= a["cell_latency"] + 1e-9 and b["rmse"] <= a["rmse"]]
        cands = [b for b in base if b["cost"] <= a["cost"] + 1e-9 and b["cell_latency"] <= a["cell_latency"] + 1e-9]
        best = min([b["rmse"] for b in cands], default=np.nan)
        print("%s %-12s eps=%-6s rmse %.3f lat %5.2f cost %5.1f | best baseline within budget %.3f | %s"
              % (p, k[1], k[2], a["rmse"], a["cell_latency"], a["cost"], best, "dominated" if dom else "NOT dominated"))
