"""Figures from Tier 2 results: RMSE vs latency and vs compute.
usage: python plot_tier2.py results.json [budget/results.json]"""
import json
import sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#2B6CB0", "#C2621F", "#14213D", "#6B7280", "#E5E7EB"
BUDGET_COLORS = [(2, "#E9A66C"), (3, "#D4823E"), (4, "#9C4A14")]
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
NAMES = {"P1": "P1 Regular", "P2": "P2 Gaps", "P3": "P3 Bursts", "P4": "P4 Uneven", "P5": "P5 Swath"}

rows = [r for f in sys.argv[1:] for r in json.load(open(f))]
agg = defaultdict(list)
for r in rows:
    agg[(r["pattern"], r["method"], r.get("param"))].append(r)
pats = [p for p in PATTERNS if any(k[0] == p for k in agg)]


def mean(p, m, prm, key):
    v = [r[key] for r in agg[(p, m, prm)] if r.get(key) is not None]
    return float(np.nanmean(v)) if v else np.nan


def family(p, m, key):
    prms = sorted({k[2] for k in agg if k[0] == p and k[1] == m})
    return np.array([[mean(p, m, q, key), mean(p, m, q, "rmse")] for q in prms])


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def figure(xkey, xlabel, fname):
    fig, axes = plt.subplots(1, len(pats), figsize=(3.4 * len(pats), 3.9), squeeze=False)
    for ax, p in zip(axes[0], pats):
        if any(k[0] == p and k[1] == "lag" for k in agg):
            lag = family(p, "lag", xkey)
            ax.plot(lag[:, 0], lag[:, 1], "-o", color=BLUE, lw=2, ms=6, label="Fixed lag (rolling)")
        if any(k[0] == p and k[1] == "adaptive" for k in agg):
            ada = family(p, "adaptive", xkey)
            ax.plot(ada[:, 0], ada[:, 1], "-s", color=ORANGE, lw=2, ms=6, label="Adaptive (ε sweep)")
        for B, col in BUDGET_COLORS:
            if any(k[0] == p and k[1] == f"adaptive_b{B}" for k in agg):
                ab = family(p, f"adaptive_b{B}", xkey)
                ax.plot(ab[:, 0], ab[:, 1], "--^", color=col, lw=1.5, ms=5, label=f"Adaptive, ≤{B} levels/step")
        if any(k[0] == p and k[1] == "resmooth" for k in agg):
            ax.plot(mean(p, "resmooth", 7, xkey), mean(p, "resmooth", 7, "rmse"), "D", color=INK, ms=8,
                    label="Re-denoise window")
        if xkey == "latency" and any(k[0] == p and k[1] == "enks" for k in agg):
            ek = family(p, "enks", "latency")
            ax.plot(ek[:, 0], ek[:, 1], "--", color=MUTED, lw=1.5, label="EnKS, 1000 members")
        ax.set_title(NAMES[p], color=INK, fontsize=11, loc="left")
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        style(ax)
    axes[0][0].set_ylabel("RMSE of ensemble mean", color=MUTED, fontsize=9)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.995, 0.005, "Lorenz-96, learned denoiser. 32 members per run.", ha="right", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(fname, dpi=160, bbox_inches="tight", facecolor="#FCFCFB")
    print("wrote", fname)


figure("latency", "mean commit latency (steps)", "tier2_rmse_vs_latency.png")
figure("cost", "compute per step (denoiser calls × live frames)", "tier2_rmse_vs_compute.png")

print(f"{'pattern':8}{'method':14}{'param':>7}{'rmse':>8}{'crps':>8}{'lat':>7}{'cost':>8}  n")
for p in pats:
    for m in ["enks", "lag", "adaptive", "adaptive_b2", "adaptive_b3", "adaptive_b4", "resmooth"]:
        for q in sorted({k[2] for k in agg if k[0] == p and k[1] == m}):
            print(f"{p:8}{m:14}{str(q):>7}{mean(p,m,q,'rmse'):8.3f}{mean(p,m,q,'crps'):8.3f}"
                  f"{mean(p,m,q,'latency'):7.2f}{mean(p,m,q,'cost'):8.1f}  {len(agg[(p,m,q)])}")
