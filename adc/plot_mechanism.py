"""Where the gated clock spends its wait (Kolmogorov, moving swaths).

Row per observing system. Left: per-cell wait of the gated clock along one grid row
(time vs x) with the observed cells outlined. Middle: mean wait against the number of
frames until the cell is next observed. Right: RMSE of the final estimate in the same
bins, for the gated clock and the fixed schedules with the same nominal wait.
Usage: python -m adc.plot_mechanism <maps_dir> <out.png> [pattern:label,...] [row] [t0] [t1] [vmax] [frame unit]
"""
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

D, OUT = sys.argv[1], sys.argv[2]
METHODS = [("gate_b4_ens_expected", "gated clock", "#257de0"),
           ("deadline_b4", "wait then descend", "#f47230"),
           ("lag", "fixed lag", "#00b894")]
PATTERNS = ([tuple(a.split(":")) for a in sys.argv[3].split(",")] if len(sys.argv) > 3
            else [("swath1", "one swath"), ("swath2", "two swaths")])
ROW, T0, T1, VMAX = (int(v) for v in (sys.argv[4:8] if len(sys.argv) > 7 else (32, 40, 100, 12)))
UNIT = sys.argv[8] if len(sys.argv) > 8 else "frames"
BY = os.environ.get("ADC_BIN_BY", "mask")      # "pexp": bin by the next expected pass instead
WHAT = "expected pass" if BY == "pexp" else "observation"
BINS, BIN_LAB = (([(0, 0), (1, 2), (3, 5), (6, 10), (11, 999)], ["0", "1-2", "3-5", "6-10", ">10"]) if VMAX <= 12 else
                 ([(0, 0), (1, 4), (5, 10), (11, 20), (21, 999)], ["0", "1-4", "5-10", "11-20", ">20"]))
if BY == "pexp" and VMAX > 12:
    BINS, BIN_LAB = [(0, 0), (1, 2), (3, 5), (6, 8), (9, 11), (12, 999)], ["0", "1-2", "3-5", "6-8", "9-11", ">11"]
BLUE = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

maps = {}
for key, _, _ in METHODS:
    f = [p for p in glob.glob(f"{D}/maps_*.npz") if f"_{key}=" in p and (key != "lag" or "_lag=" in p)]
    if f:
        maps[key] = np.load(sorted(f)[0])
METHODS = [m for m in METHODS if m[0] in maps]


def frames_to_next(m):
    T = m.shape[0]
    nxt = np.full(m.shape, np.inf)
    last = np.full(m.shape[1:], np.inf)
    for t in range(T - 1, -1, -1):
        last = np.where(m[t], 0, last + 1)
        nxt[t] = last
    return nxt


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(len(PATTERNS), 3, figsize=(11, 3.3 * len(PATTERNS)),
                         gridspec_kw=dict(width_ratios=[1.5, 1, 1]), constrained_layout=True, squeeze=False)
for r, (pat, plab) in enumerate(PATTERNS):
    g = maps["gate_b4_ens_expected"]
    m = g[f"{pat}_mask"]
    T = m.shape[0]
    ev = slice(20, T - 20)
    nxt = frames_to_next(g[f"{pat}_pexp"] > 0 if BY == "pexp" else m)
    row, t0, t1 = ROW, T0, T1
    ax = axes[r, 0]
    im = ax.imshow(g[f"{pat}_lat"][t0:t1, row].T, origin="lower", aspect="auto", cmap=BLUE, vmin=0, vmax=VMAX,
                   extent=(t0 - .5, t1 - .5, -.5, m.shape[2] - .5), interpolation="nearest")
    ax.contour(np.arange(t0, t1), np.arange(m.shape[2]), m[t0:t1, row].T.astype(float), levels=[.5],
               colors=INK, linewidths=.7)
    ax.set_xlabel(UNIT[:-1] if UNIT.endswith("s") else UNIT); ax.set_ylabel("x (cell)")
    ax.set_title(f"{plab}: gated-clock wait along row y={row} (outline: observed)", loc="left", fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.01); cb.set_label(f"wait ({UNIT})", color=INK2); cb.outline.set_visible(False)
    xs = np.arange(len(BINS))
    for c, ylab in [(1, f"mean wait ({UNIT})"), (2, "RMSE of final estimate")]:
        ax = axes[r, c]
        for key, lab, col in METHODS:
            z = maps[key]
            if c == 1:
                if key != METHODS[0][0]:
                    continue
                v = z[f"{pat}_lat"][ev]
                y = [v[(nxt[ev] >= lo) & (nxt[ev] <= hi)].mean() for lo, hi in BINS]
            else:
                e2 = (z[f"{pat}_mean"] - z[f"{pat}_truth"])[ev] ** 2
                y = [np.sqrt(e2[(nxt[ev] >= lo) & (nxt[ev] <= hi)].mean()) for lo, hi in BINS]
            ax.plot(xs, y, "-o", color=col, lw=2, ms=6, mec="white", mew=1.5, label=lab)
        ax.set_xticks(xs, BIN_LAB); ax.set_xlabel(f"{UNIT} to the next {WHAT}")
        ax.set_ylabel(ylab); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
        if c == 1:
            ax.set_ylim(0, VMAX * .75)
            w = float(np.mean(maps["deadline_b4"][f"{pat}_lat"][ev]))
            ax.axhline(w, color=INK2, lw=1.2, ls="--", label=("both fixed schedules" if len(METHODS) > 2 else "fixed schedule") + f" ({w:.0f})")
        frac = [np.mean((nxt[ev] >= lo) & (nxt[ev] <= hi)) for lo, hi in BINS]
        if c == 2:
            ax.set_ylim(bottom=0)
            for x, f in zip(xs, frac):
                ax.text(x, .02, f"{100 * f:.0f}%", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=INK2)
    axes[r, 1].set_title(f"{plab}: where the wait goes", loc="left", fontsize=9, color=INK)
    axes[r, 2].set_title(f"{plab}: error by bin", loc="left", fontsize=9, color=INK)
axes[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
axes[0, 2].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, .07))
fig.savefig(OUT, dpi=170)
print("wrote", OUT)
