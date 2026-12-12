"""Figures and tables for run_era5.py (run in the output directory)."""
import json
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/data/era5/era5_eu.npz"
d = np.load(DATA)
lons, lats, land = d["lons"], d["lats"], d["land"].reshape(len(d["lons"]), len(d["lats"]))
rs = json.load(open("results_era5.json"))
import os
if os.path.exists("results_era5_extra.json"):
    rs += json.load(open("results_era5_extra.json"))   # denser lag / deadline grid
if os.path.exists("results_era5_dl4.json"):
    rs += json.load(open("results_era5_dl4.json"))     # no-clocks schedule with B = 4
P = ["stations", "sat1", "sat3", "mix"]
NAMES = dict(stations="Ground stations only", sat1="One polar satellite", sat3="Three polar satellites",
             mix="Stations + three satellites")
HRS = 6.0

runs = collections.defaultdict(dict)       # (pattern, method, param) -> seg -> row
for r in rs:
    runs[(r["pattern"], r["method"], r["param"])][r["seg"]] = r
segs = sorted({r["seg"] for r in rs})


def mean_of(key, field):
    v = [runs[key][s][field] for s in segs if s in runs[key] and field in runs[key][s]]
    return float(np.mean(v)), (float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan)


def curve(p, m, seg=None):
    ks = sorted([k for k in runs if k[0] == p and k[1] == m], key=lambda k: k[2])
    if seg is None:
        return np.array([mean_of(k, "cell_latency")[0] for k in ks]), np.array([mean_of(k, "rmse_K")[0] for k in ks]), ks
    return (np.array([runs[k][seg]["cell_latency"] for k in ks]), np.array([runs[k][seg]["rmse_K"] for k in ks]), ks)


STY = {"lag": ("#2B6CB0", "o", "-", "Fixed lag"),
       "deadline": ("#B4561A", "s", "-", "Wait, then descend, B = 3 (no clocks)"),
       "deadline_b4": ("#E39A4B", "s", "--", "Wait, then descend, B = 4 (no clocks)"),
       "adaptive_b3": ("#A78BDA", "^", "-", "With clocks, B = 3"),
       "adaptive_b4": ("#6B46C1", "^", "-", "With clocks, B = 4")}

fig, axs = plt.subplots(1, 4, figsize=(24, 5.4))
for ax, p in zip(axs, P):
    for m, (c, mk, ls, lab) in STY.items():
        xs, ys, _ = curve(p, m)
        if len(xs):
            ax.plot(xs * HRS, ys, ls=ls, marker=mk, color=c, label=lab, lw=2, ms=6)
    for m, lab, st in (("rts_smoother", "Full smoother (all future data)", ":"), ("kalman_filter", "Kalman filter (no waiting)", "--")):
        v = mean_of((p, m, None), "rmse_K")[0]
        ax.axhline(v, color="#6B7280", lw=1.2, ls=st, label=lab)
    nobs = mean_of((p, "obs_per_step", None), "value")[0]
    ax.set_title(f"{NAMES[p]}  ({nobs:.0f} obs / 6 h)", loc="left", fontsize=12)
    ax.set_xlabel("average wait until a cell is final (hours)")
    ax.grid(alpha=.3)
axs[0].set_ylabel("error of the estimate, RMSE (K)")
axs[0].legend(fontsize=9)
fig.suptitle("ERA5 2 m temperature, Europe / N. Atlantic, 2021 (held out). Lower and further left is better.", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("era5_rmse_vs_wait.png", dpi=120)
plt.close(fig)

# ---- maps: how often each cell is observed, and how long the clocks keep it open
best = ("adaptive_b4", 0.001)
fig, axs = plt.subplots(len(P), 2, figsize=(13, 3.0 * len(P)))
ext = [lons[0] - 2.8, lons[-1] + 2.8, lats[0] - 2.8, lats[-1] + 2.8]
for i, p in enumerate(P):
    of = np.mean([runs[(p, "obs_freq_map", None)][s]["value"] for s in segs], 0).reshape(len(lons), len(lats))
    lm = np.mean([runs[(p, best[0], best[1])][s]["lat_map"] for s in segs], 0).reshape(len(lons), len(lats)) * HRS
    for j, (arr, title, cmap) in enumerate(((of, "share of 6-h steps with a reading", "Greens"),
                                           (lm, "clocks: average wait before final (h)", "Purples"))):
        ax = axs[i, j]
        im = ax.imshow(arr.T, origin="lower", extent=ext, cmap=cmap, aspect="auto")
        ax.contour(lons, lats, land.T, levels=[0.5], colors="k", linewidths=1.0)
        ax.set_title(f"{NAMES[p]}: {title}", fontsize=10, loc="left")
        plt.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout()
fig.savefig("era5_maps.png", dpi=120)
plt.close(fig)

# ---- tables
print("Mean over %d test periods of 250 x 6 h (2021). RMSE in kelvin; wait in hours.\n" % len(segs))
print("%-9s %-14s %7s %7s %7s %7s %7s" % ("obs", "method", "param", "rmseK", "se", "wait_h", "maxwait"))
for p in P:
    for m in ("climatology", "kalman_filter", "rts_smoother"):
        print("%-9s %-14s %7s %7.3f" % (p, m, "", mean_of((p, m, None), "rmse_K")[0]))
    for k in sorted([k for k in runs if k[0] == p and k[1] in STY], key=lambda k: (k[1], k[2])):
        a, se = mean_of(k, "rmse_K")
        print("%-9s %-14s %7s %7.3f %7.4f %7.1f %7.0f" % (p, k[1], k[2], a, se, mean_of(k, "cell_latency")[0] * HRS,
                                                       mean_of(k, "cell_latency_max")[0] * HRS))
    print()

print("Matched-wait comparison: each clocks point vs the no-clocks schedule and fixed lag")
print("interpolated to the same average wait, per test period, then averaged (mean +- s.e.).")
for p in P:
    for m in ("adaptive_b3", "adaptive_b4"):
        for k in sorted([k for k in runs if k[0] == p and k[1] == m], key=lambda k: k[2]):
            acc = {b: [] for b in ("deadline", "deadline_b4", "lag", "best")}
            for s in segs:
                a = runs[k][s]
                vals = {}
                for base in ("deadline", "deadline_b4", "lag"):
                    xs, ys, _ = curve(p, base, s)
                    if not len(xs):
                        continue
                    o = np.argsort(xs)
                    if xs.min() <= a["cell_latency"] <= xs.max():
                        vals[base] = np.interp(a["cell_latency"], xs[o], ys[o])
                        acc[base].append(100 * (a["rmse_K"] / vals[base] - 1))
                if vals:
                    acc["best"].append(100 * (a["rmse_K"] / min(vals.values()) - 1))
            f = lambda v: ("%+5.1f%% +-%.1f" % (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)))) if len(v) > 1 else "     n/a   "
            print("%-9s %-12s eps=%-6s wait %5.1f h rmse %.3f K | vs B3 no-clocks %s | vs B4 no-clocks %s | vs lag %s | vs BEST %s" % (
                p, m, k[2], mean_of(k, "cell_latency")[0] * HRS, mean_of(k, "rmse_K")[0],
                f(acc["deadline"]), f(acc["deadline_b4"]), f(acc["lag"]), f(acc["best"])))

print("\nMatched-error comparison: hours a baseline must wait to reach the clocks' error")
print("(per test period; baseline curve made monotone, linear between its grid points).")


def wait_needed(p, base, s, target):
    xs, ys, _ = curve(p, base, s)
    o = np.argsort(xs)
    xs, ys = xs[o], np.minimum.accumulate(ys[o])
    if target < ys.min():
        return np.nan                      # baseline never gets this low
    i = np.argmax(ys <= target)            # first grid point at or below target
    if i == 0:
        return xs[0]
    return np.interp(target, [ys[i], ys[i - 1]], [xs[i], xs[i - 1]])


for p in P:
    for k in sorted([k for k in runs if k[0] == p and k[1] == "adaptive_b4"], key=lambda k: k[2]):
        own = [runs[k][s]["cell_latency"] * HRS for s in segs]
        row = []
        for base in ("deadline", "deadline_b4", "lag"):
            if not any(kk[0] == p and kk[1] == base for kk in runs):
                row.append("n/a"); continue
            w = [wait_needed(p, base, s, runs[k][s]["rmse_K"]) * HRS for s in segs]
            ok = [x for x in w if np.isfinite(x)]
            row.append("%5.1f h (%d/%d)" % (np.mean(ok), len(ok), len(w)) if ok else "never")
        print("%-9s eps=%-6s clocks %5.1f h (max %3.0f h), rmse %.3f K | B3 no-clocks needs %s | B4 no-clocks needs %s | lag needs %s" % (
            p, k[2], np.mean(own), mean_of(k, "cell_latency_max")[0] * HRS, mean_of(k, "rmse_K")[0], row[0], row[1], row[2]))
print("\nwrote era5_rmse_vs_wait.png, era5_maps.png")
