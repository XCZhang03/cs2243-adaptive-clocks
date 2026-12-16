"""Schematic: noise level of one cell against its age under three clock rules."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 15
grid = list(10 * (1e-3) ** (np.arange(K) / (K - 1))) + [0.0]
ZERO = 4e-3                      # where sigma = 0 is drawn on the log axis
def lv(k):                       # grid index (1-based) -> plotted level
    return grid[k - 1] if k <= K else ZERO
def fixed_lag(a, l=7):
    return min(K + 1, 1 + int(np.ceil(K * (a + 1) / (l + 1))))
def hold_then(a, start, B=4):    # hold at level 1 for ages < start, then B levels per step
    return 1 if a < start else min(K + 1, 1 + B * (a - start + 1))
ages = np.arange(0, 11)
rules = [("Fixed lag", [fixed_lag(a) for a in ages], "#8c8c8c", (0, (4, 2)), 1.3, 1.0),
         ("Wait, then descend", [hold_then(a, 4) for a in ages], "#f47230", "-", 1.6, 0.80),
         ("Clock, no pass soon", [hold_then(a, 0) for a in ages], "#7fb2ee", "-", 1.6, 1.0),
         ("Clock, pass at age 5", [hold_then(a, 6) for a in ages], "#1b64be", "-", 2.0, 1.25)]
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.3, 1.95))
for name, ks, c, ls, lw, off in rules:
    ys = [lv(k) * (off if k == 1 else 1) for k in ks]
    last = next((i for i, k in enumerate(ks) if k == K + 1), len(ks) - 1)
    ax.step(ages[:last + 1], ys[:last + 1], where="post", color=c, ls=ls, lw=lw, label=name)
    ax.plot(ages[last], ZERO, "o", color=c, ms=4.5, mec="white", mew=0.8, zorder=5)
ax.axvspan(4.6, 5.4, color="#1b64be", alpha=0.10, lw=0)
ax.text(5.0, 0.0062, "swath passes", ha="center", va="center", fontsize=6, color="#1b64be")
ax.set_yscale("log")
ax.set_ylim(ZERO * 0.6, 22)
ax.set_yticks([10, 1, 0.1, 0.01, ZERO])
ax.set_yticklabels([r"$\sigma_{\max}$", "1", "0.1", "0.01", "0"])
ax.set_xlim(-0.3, 10.3)
ax.set_xticks(range(0, 11, 2))
ax.set_xlabel("age of the cell's frame (steps)")
ax.set_ylabel("noise level of the cell")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.5)
ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
