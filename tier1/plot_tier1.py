"""Figures from results.json: RMSE vs per-cell latency and RMSE vs compute."""
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#2B6CB0", "#C2621F", "#14213D", "#6B7280", "#E5E7EB"
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
NAMES = {"P1": "P1 Regular", "P2": "P2 Gaps", "P3": "P3 Bursts", "P4": "P4 Uneven", "P5": "P5 Swath"}

rows = json.load(open("results.json"))
agg = defaultdict(list)
for r in rows:
    agg[(r["pattern"], r["method"], r.get("param"))].append(r)


def mean(p, m, prm, key):
    v = [r[key] for r in agg[(p, m, prm)] if r.get(key) is not None]
    return float(np.nanmean(v)) if v else np.nan


def family(p, m, key):
    prms = sorted({k[2] for k in agg if k[0] == p and k[1] == m})
    return np.array([[mean(p, m, q, key), mean(p, m, q, "rmse")] for q in prms]), prms


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def figure(xkey, xlabel, fname):
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=False)
    for ax, p in zip(axes, PATTERNS):
        lag, _ = family(p, "lag", xkey)
        ada, _ = family(p, "adaptive", xkey)
        ax.plot(lag[:, 0], lag[:, 1], "-o", color=BLUE, lw=2, ms=6, label="Fixed lag (rolling)")
        ax.plot(ada[:, 0], ada[:, 1], "-s", color=ORANGE, lw=2, ms=6, label="Adaptive (ε sweep)")
        for B, col in [(2, "#E9A66C"), (3, "#D4823E"), (4, "#9C4A14")]:
            if any(k[0] == p and k[1] == f"adaptive_b{B}" for k in agg):
                ab, _ = family(p, f"adaptive_b{B}", xkey)
                ax.plot(ab[:, 0], ab[:, 1], "--^", color=col, lw=1.5, ms=5,
                        label=f"Adaptive, ≤{B} calls/step")
        rs = (mean(p, "resmooth", 7, xkey), mean(p, "resmooth", 7, "rmse"))
        ax.plot(*rs, "D", color=INK, ms=8, label="Re-denoise window")
        if xkey == "cell_latency":
            kl = np.array([[0, mean(p, "kalman_filter", None, "rmse")]] +
                          [[L, mean(p, "kalman_lag", L, "rmse")] for L in [1, 2, 4, 7]])
            ax.plot(kl[:, 0], kl[:, 1], "--", color=MUTED, lw=1.5, label="Exact fixed-lag (Kalman)")
        ax.axhline(mean(p, "rts_smoother", None, "rmse"), color=MUTED, lw=1, ls=":")
        ax.set_title(NAMES[p], color=INK, fontsize=11, loc="left")
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_ylabel("RMSE of ensemble mean", color=MUTED, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.995, 0.005, "Dotted line: exact RTS smoother (offline floor). 10 seeds, 32 members.",
             ha="right", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(fname, dpi=160, bbox_inches="tight", facecolor="#FCFCFB")
    print("wrote", fname)


figure("cell_latency", "mean per-cell commit latency (steps)", "tier1_rmse_vs_latency.png")
figure("cost", "compute per step (denoiser calls × live frames)", "tier1_rmse_vs_compute.png")

# summary table to stdout
print(f"{'pattern':8}{'method':14}{'param':>7}{'rmse':>8}{'crps':>8}{'cellLat':>8}{'cost':>8}")
for p in PATTERNS:
    for m in ["kalman_filter", "kalman_lag", "rts_smoother", "lag", "adaptive",
              "adaptive_b2", "adaptive_b3", "adaptive_b4", "resmooth"]:
        for q in sorted({k[2] for k in agg if k[0] == p and k[1] == m}, key=lambda v: -1 if v is None else v):
            print(f"{p:8}{m:14}{str(q):>7}{mean(p,m,q,'rmse'):8.3f}{mean(p,m,q,'crps'):8.3f}"
                  f"{mean(p,m,q,'cell_latency'):8.2f}{mean(p,m,q,'cost'):8.1f}")
