"""SST test bed on real satellite data (Gulf Stream box, 0.1 deg, daily, 96 x 96).

Prior data: MUR L4 SST 2003-2025 (gap-free analysis), anomalies from a per-cell
annual-harmonic climatology fitted on 2003-2021, standardised per cell.
Observations: ACSPO L3S-LEO super-collated daily SST (reprocessed), test year 2024
(real clear-sky retrievals, quality level 5). A 0.1 deg cell is observed when at least half
of its 5 x 5 native pixels are clear; its value is their mean.
Held-out evaluation: on each day, 20% of the observed cells, chosen in 8 x 8-cell
blocks, are withheld from assimilation and used only for scoring.
Expected coverage for the clock: per-cell, per-month clear-sky frequency from L3S in
2022-2023, Gaussian-smoothed, so it carries no knowledge of the day's clouds.
"""
import glob
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

R = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/sst"
N = 96

mur, mt = [], []
for f in sorted(glob.glob(f"{R}/raw/mur_*.nc")):
    with xr.open_dataset(f) as ds:
        a = ds.analysed_sst.values[:, :N, :N]                      # (t, lat, lon), lat ascending
        mur.append(a); mt.append(ds.time.values)
        lat_m, lon_m = ds.latitude.values[:N], ds.longitude.values[:N]
mur = np.concatenate(mur).astype(np.float64)
mt = np.concatenate(mt)
if np.nanmean(mur) > 100:
    mur -= 273.15
land = ~np.isfinite(mur).all(0)
day = (mt - np.datetime64("2003-01-01")) / np.timedelta64(1, "D")
yr = 1970 + mt.astype("datetime64[Y]").astype(int)
tr = yr <= 2021
va_end = int((yr <= 2023).sum())
F = np.stack([np.ones_like(day)] + [f(2 * np.pi * k * day / 365.2425) for k in (1, 2, 3) for f in (np.cos, np.sin)]
             + [(day - day[tr].mean()) / 3652.5], 1)
X = np.where(np.isfinite(mur), mur, 0.0).reshape(len(day), -1)
coef, *_ = np.linalg.lstsq(F[tr], X[tr], rcond=None)


def clim(d):
    Fd = np.stack([np.ones_like(d)] + [f(2 * np.pi * k * d / 365.2425) for k in (1, 2, 3) for f in (np.cos, np.sin)]
                  + [(d - day[tr].mean()) / 3652.5], 1)
    return (Fd @ coef).reshape(len(d), N, N)


anom = mur - clim(day)
std = np.nanstd(anom[tr], 0)
std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
Z = np.where(land[None], 0.0, anom / std).astype(np.float32)

TEST_YEAR, CLIM_YEARS = 2024, (2022, 2023)
z = np.load(f"{R}/raw/l3s_{TEST_YEAR}.npz")
ot, cnt, sst_c = z["dates"], z["cnt"], z["sst"].astype(np.float64)
obs_mask = (cnt >= 13) & ~land[None] & z["ok"][:, None, None]
obs_c = np.where(obs_mask, sst_c, np.nan)
od = (ot - np.datetime64("2003-01-01")) / np.timedelta64(1, "D")
obs_z = (obs_c - clim(od + 0.375)) / std                              # MUR nominal time 09:00
# expected coverage: per-cell, per-month clear frequency from other years, smoothed
cm = np.zeros((12, N, N)); cn = np.zeros(12)
for y in CLIM_YEARS:
    c = np.load(f"{R}/raw/l3s_{y}.npz")
    mon = c["dates"].astype("datetime64[M]").astype(int) % 12
    for m in range(12):
        sel = (mon == m) & c["ok"]
        cm[m] += ((c["cnt"][sel] >= 13) & ~land[None]).sum(0); cn[m] += sel.sum()
pclim = np.stack([gaussian_filter(cm[m] / max(cn[m], 1), 2.0) for m in range(12)])
rng = np.random.default_rng(0)
blk = rng.random((len(ot), N // 8, N // 8)) < 0.2
held = np.repeat(np.repeat(blk, 8, 1), 8, 2) & obs_mask
assim = obs_mask & ~held
mon_t = ot.astype("datetime64[M]").astype(int) % 12
pexp = np.where(land[None], 0.0, pclim[mon_t] * 0.8).astype(np.float32)   # 20% of cells are held out
# MUR on the observation days (a gap-free reference that itself uses these retrievals)
idx = np.searchsorted(mt, (ot.astype("datetime64[D]") + np.timedelta64(9, "h")).astype(mt.dtype))
idx = np.clip(idx, 0, len(mt) - 1)
np.savez(f"{R}/sst_gulfstream.npz", Z=Z, mur_time=mt, train_end=int(tr.sum()), val_end=va_end, std=std, land=land,
         lat=lat_m, lon=lon_m, obs_time=ot, obs_z=obs_z.astype(np.float32), assim=assim, held=held, pexp=pexp,
         mur_idx=idx)
print("MUR", Z.shape, "train", int(tr.sum()), "land cells", int(land.sum()))
print("obs days", len(ot), "observed fraction", float(obs_mask[:, ~land].mean()), "held", float(held.mean()))
print("obs-vs-MUR rmse (std units)", float(np.sqrt(np.nanmean((obs_z - Z[idx]) ** 2))))
