"""ERA5 2 m temperature, hourly, 1.5 deg, North Atlantic + Europe (64 lon x 32 lat,
66W-28.5E, 22.5N-69N). Train 2000-2018, validation 2019-2020, test 2021.
Anomalies: per-cell annual x diurnal harmonics + linear trend fitted on train, then
standardised per cell."""
import json
import numpy as np
import zarr

ROOT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/era5_1h"
I0, I_VAL, I_TEST, I1 = 359400, 525960, 543504, 552264      # hours since 1959-01-01
LON_IDX = list(range(196, 240)) + list(range(0, 20))
LAT_IDX = list(range(75, 107))

S = f"{ROOT}/store"
lat = zarr.open_array(f"{S}/latitude", mode="r")[:]
lon = zarr.open_array(f"{S}/longitude", mode="r")[:]
lsm = zarr.open_array(f"{S}/land_sea_mask", mode="r")[:]
t2m = zarr.open_array(f"{S}/2m_temperature", mode="r")
raw = np.empty((I1 - I0, len(LON_IDX), len(LAT_IDX)), np.float32)
for a in range(I0, I1, 4800):
    b = min(I1, a + 4800)
    raw[a - I0:b - I0] = np.asarray(t2m[a:b])[:, LON_IDX][:, :, LAT_IDX]
raw = raw.transpose(0, 2, 1)                       # (T, lat, lon)
assert np.all(np.isfinite(raw)), "missing values"
T, NY, NX = raw.shape
X = raw.reshape(T, -1).astype(np.float64)
idx = np.arange(I0, I1)
doy = (idx / 24.0) % 365.2425 / 365.2425
hod = (idx % 24) / 24.0
ann = [np.ones(T)] + [f(2 * np.pi * k * doy) for k in (1, 2) for f in (np.cos, np.sin)]
diu = [np.ones(T)] + [f(2 * np.pi * k * hod) for k in (1, 2) for f in (np.cos, np.sin)]
F = np.concatenate([np.stack([a * d for a in ann for d in diu], 1), ((idx - I_VAL) / 87660.0)[:, None]], 1)
tr = idx < I_VAL
coef, *_ = np.linalg.lstsq(F[tr], X[tr], rcond=None)
anom = X - F @ coef
std = anom[tr].std(0)
Z = (anom / std).astype(np.float32).reshape(T, NY, NX)
lons = np.where(lon[LON_IDX] > 180, lon[LON_IDX] - 360, lon[LON_IDX])
lats = lat[LAT_IDX]
land = lsm[LON_IDX][:, LAT_IDX].T.astype(np.float32)          # (lat, lon)
p1 = lambda m: float(np.sqrt(np.mean((Z[m][1:] - Z[m][:-1]) ** 2)))
info = dict(T=int(T), ny=NY, nx=NX, mean_std_K=float(std.mean()), land=int((land > 0.5).sum()),
            persistence_1h_val=p1((idx >= I_VAL) & (idx < I_TEST)), persistence_1h_test=p1(idx >= I_TEST))
np.savez(f"{ROOT}/era5h_natl.npz", Z=Z, idx=idx, std=std.reshape(NY, NX), lons=lons, lats=lats, land=land,
         i_val=I_VAL, i_test=I_TEST)
print(json.dumps(info, indent=1))
