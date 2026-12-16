"""Qualitative Kolmogorov figure: truth, readings, three estimates, errors, gate wait."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = sys.argv[1], sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 40
F = {"lag": "maps_kolmogorov_maps_v2_lag=7_lag=7.npz",
     "wtd": "maps_kolmogorov_maps_v2_deadline_b4=7_deadline_b4=7.npz",
     "gate": "maps_kolmogorov_maps_v2_gate_b4_ens_expected=0.1_gate_b4_ens_expected=0.1.npz"}
Z = {k: np.load(f"{D}/{v}") for k, v in F.items()}
p = "swath1"
tr = Z["gate"][p + "_truth"]
mask = Z["gate"][p + "_mask"]
x = tr[T]
vm = np.percentile(np.abs(x), 99)
obs = np.where(mask[T], x, np.nan)
# frames until next observation of each cell (0 = observed now)
nxt = np.full(x.shape, np.nan)
for k in range(0, 40):
    if T + k >= mask.shape[0]:
        break
    hit = mask[T + k] & np.isnan(nxt)
    nxt[hit] = k
wait = Z["gate"][p + "_lat"][T]
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(2, 5, figsize=(7.0, 3.05), gridspec_kw=dict(wspace=0.06, hspace=0.22))
cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#e9e9e9")
titles = ["Truth", "Readings", "Fixed lag", "Wait, then descend", "Adaptive clock"]
fields = [x, obs, Z["lag"][p + "_mean"][T], Z["wtd"][p + "_mean"][T], Z["gate"][p + "_mean"][T]]
for j, (t, f) in enumerate(zip(titles, fields)):
    im0 = ax[0, j].imshow(f, cmap=cm, vmin=-vm, vmax=vm, origin="lower")
    ax[0, j].set_title(t, fontsize=7)
errs = [np.abs(Z[k][p + "_mean"][T] - x) for k in ("lag", "wtd", "gate")]
em = max(np.percentile(e, 99) for e in errs)
for j, (k, e) in enumerate(zip(("Fixed lag", "Wait, then descend", "Adaptive clock"), errs)):
    im1 = ax[1, j + 2].imshow(e, cmap="Purples", vmin=0, vmax=em, origin="lower")
    ax[1, j + 2].set_title(f"Error, RMSE {np.sqrt((e**2).mean()):.2f}", fontsize=7)
gm = plt.get_cmap("Greens_r").copy(); gm.set_bad("#bdbdbd")
im2 = ax[1, 0].imshow(nxt, cmap=gm, vmin=0, vmax=12, origin="lower")
ax[1, 0].set_title("Frames to next reading", fontsize=7)
im3 = ax[1, 1].imshow(wait, cmap="Blues", vmin=0, vmax=12, origin="lower")
ax[1, 1].set_title("Wait of the clock", fontsize=7)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.4); s.set_color("#888")
fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
print("rmse", [float(np.sqrt((e**2).mean())) for e in errs], "mean wait", float(wait.mean()))
