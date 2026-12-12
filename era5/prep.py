"""Real-data application: ERA5 2 m temperature over Europe / North Atlantic.

Loads WeatherBench2 ERA5 (64x32 equiangular, 6-hourly) for 2019-2021, cuts a
16 x 8 region (~40W-45E, 31N-70N, native 5.625 deg cells), removes a per-cell
seasonal + diurnal climatology fitted on 2019-2020, standardizes, and fits a
linear-Gaussian model x_{t+1} = A x_t + w, w ~ N(0, Q) on 2019-2020 anomalies.
2021 is held out for testing. The model is only an approximation of the real
atmosphere, so this is a realistic (misspecified-model) test of the clocks.
"""
import json
import numpy as np
import zarr
from scipy.linalg import solve_discrete_lyapunov

STORE = "/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/data/era5/store"
OUT = "/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/data/era5/era5_eu.npz"
I0 = 87660            # 2019-01-01 00Z (6-hourly index since 1959-01-01)
I_TEST = 90584        # 2021-01-01 00Z
I1 = 92044            # 2022-01-01 00Z (exclusive)
LON_IDX = list(range(57, 64)) + list(range(0, 9))   # 320.6E .. 45E, west to east
LAT_IDX = list(range(21, 29))                       # ~31N .. 70N
RIDGE = 1.0

lat = zarr.open_array(f"{STORE}/latitude", mode="r")[:]
lon = zarr.open_array(f"{STORE}/longitude", mode="r")[:]
lsm = zarr.open_array(f"{STORE}/land_sea_mask", mode="r")[:]          # (lon, lat)
t2m = zarr.open_array(f"{STORE}/2m_temperature", mode="r")
raw = np.asarray(t2m[I0:I1])[:, LON_IDX][:, :, LAT_IDX]                # (T, 16, 8) Kelvin
T, NX, NY = raw.shape
N = NX * NY
X = raw.reshape(T, N).astype(np.float64)                                # cell = (ix, iy), C order
lons = np.where(lon[LON_IDX] > 180, lon[LON_IDX] - 360, lon[LON_IDX])
lats = lat[LAT_IDX]
land = lsm[LON_IDX][:, LAT_IDX].reshape(N)
assert np.all(np.isfinite(X)), "missing values"

# --- climatology: annual (2 harmonics) x diurnal (2 harmonics), fitted on train only
idx = np.arange(I0, I1)
hours = 6.0 * idx
doy = (hours / 24.0) % 365.2425 / 365.2425
hod = (hours % 24) / 24.0
ann = [np.ones(T)] + [f(2 * np.pi * k * doy) for k in (1, 2) for f in (np.cos, np.sin)]
diu = [np.ones(T)] + [f(2 * np.pi * k * hod) for k in (1, 2) for f in (np.cos, np.sin)]
F = np.stack([a * d for a in ann for d in diu], 1)                       # (T, 25)
tr = idx < I_TEST
coef, *_ = np.linalg.lstsq(F[tr], X[tr], rcond=None)
anom = X - F @ coef
std = anom[tr].std(0)
Z = anom / std                                                          # standardized anomalies

# --- linear-Gaussian dynamics on the training years
Z0, Z1 = Z[tr][:-1], Z[tr][1:]
A = np.linalg.solve(Z0.T @ Z0 + RIDGE * np.eye(N), Z0.T @ Z1).T
rho = np.max(np.abs(np.linalg.eigvals(A)))
if rho >= 0.995:
    A *= 0.995 / rho
res = Z1 - Z0 @ A.T
Q = np.cov(res.T)
Q = 0.5 * (Q + Q.T) + 1e-6 * np.eye(N)
Pinf = solve_discrete_lyapunov(A, Q)
Pinf = 0.5 * (Pinf + Pinf.T)

# --- sanity on the held-out year: one-step forecast skill vs persistence
te = ~tr
Zt = Z[te]
f_model = Zt[:-1] @ A.T
info = dict(T_total=int(T), N=int(N), nx=NX, ny=NY, spectral_radius=float(rho),
            train_steps=int(tr.sum()), test_steps=int(te.sum()),
            mean_std_K=float(std.mean()),
            onestep_rmse_model=float(np.sqrt(np.mean((f_model - Zt[1:]) ** 2))),
            onestep_rmse_persist=float(np.sqrt(np.mean((Zt[:-1] - Zt[1:]) ** 2))),
            onestep_rmse_clim=float(np.sqrt(np.mean(Zt[1:] ** 2))),
            model_stationary_var=float(np.mean(np.diag(Pinf))),
            empirical_var_test=float(np.mean(Zt.var(0))),
            land_cells=int((land > 0.5).sum()),
            lon_range=[float(lons.min()), float(lons.max())], lat_range=[float(lats.min()), float(lats.max())])
np.savez(OUT, Z=Z, idx=idx, std=std, A=A, Q=Q, Pinf=Pinf, lons=lons, lats=lats, land=land,
         i_test=I_TEST, clim_K=(F @ coef))
print(json.dumps(info, indent=1))
