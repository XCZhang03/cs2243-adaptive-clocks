"""Error vs mean per-cell wait, one panel per observing system, one line per schedule
family (fixed lag, wait-then-descend, clocks with known coverage, clocks with expected
coverage). Points are means over test groups. Palette: reference categorical slots 1-4.
Usage: python -m adc.plot_results <metric> <out.png> <unit_per_step> <unit_label> <title> <dir> [<dir> ...]"""
import glob
import json
import sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

metric, out, unit, ulabel, title = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
rows = []
for d in sys.argv[6:]:
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True)):
        rows += json.load(open(f))
FAM = [("lag", "Fixed lag", "#257de0", "o"),
       ("deadline", "Wait, then descend", "#f47230", "s"),
       ("ens_oracle", "Clocks (Rule 2), known coverage", "#00b894", "^"),
       ("ens_expected", "Clocks (Rule 2), expected coverage", "#f2a600", "D"),
       ("gate_oracle", "Gated clocks, known coverage", "#8e44ad", "v"),
       ("gate_expected", "Gated clocks, expected coverage", "#c0392b", "P")]


def family(m):
    if m == "lag":
        return "lag"
    if m.startswith("deadline"):
        return "deadline"
    g = "gate_" if m.startswith("gate") else "ens_"
    return g + ("expected" if m.endswith("expected") else "oracle")


agg = defaultdict(list)
for r in rows:
    if metric in r:
        agg[(r["pattern"], family(r["method"]), r["method"], r["param"])].append(r)
pats = sorted({k[0] for k in agg})
fig, axes = plt.subplots(1, len(pats), figsize=(4.2 * len(pats), 3.6), sharey=False, squeeze=False)
for ax, pat in zip(axes[0], pats):
    for key, label, col, mk in FAM:
        pts = [(unit * np.mean([r["cell_latency"] for r in rs]), np.mean([r[metric] for r in rs]))
               for (p, fam, m, prm), rs in agg.items() if p == pat and fam == key]
        if not pts:
            continue
        pts.sort()
        x, y = zip(*pts)
        ax.plot(x, y, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.5, label=label, zorder=3)
    ax.set_title(pat, fontsize=11, color="#191919")
    ax.set_xlabel(f"mean wait per cell ({ulabel})", fontsize=9, color="#666666")
    ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8)
axes[0][0].set_ylabel(metric, fontsize=9, color="#666666")
h, lab = axes[0][0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle(title, y=1.09, fontsize=12, color="#191919")
fig.tight_layout()
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out)
