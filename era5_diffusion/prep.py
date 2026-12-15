"""ERA5 2 m temperature, same region as era5/ (Europe / N. Atlantic, 16 x 8 cells at
5.625 deg, 6-hourly), with enough history to train a diffusion prior.

Split: train 1979-2018, validation 2019-2020, test 2021 (the same test year and
periods as era5/run_era5.py). Climatology (annual x diurnal harmonics plus a linear
trend) and per-cell scale are fitted on train only. A linear-Gaussian model
x_{t+1} = A x_t + w is refitted on the same training years; it drives the Kalman
references, the exact linear sampler baseline and the clock schedule.
"""
import json
import sys
import numpy as np
import zarr
from scipy.linalg import solve_discrete_lyapunov

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks"
STORE = f"{ROOT}/data/era5/store"
OUT = f"{ROOT}/data/era5/era5_eu_long.npz"
I0 = 29220            # 1979-01-01 00Z (6-hourly index since 1959-01-01)
I_VAL = 87660         # 2019-01-01 00Z
I_TEST = 90584        # 2021-01-01 00Z
I1 = 92044            # 2022-01-01 00Z (exclusive)
LON_IDX = list(range(57, 64)) + list(range(0, 9))   # same region as era5/prep.py
LAT_IDX = list(range(21, 29))
RIDGE = 1.0

lat = zarr.open_array(f"{STORE}/latitude", mode="r")[:]
lon = zarr.open_array(f"{STORE}/longitude", mode="r")[:]
lsm = zarr.open_array(f"{STORE}/land_sea_mask", mode="r")[:]
t2m = zarr.open_array(f"{STORE}/2m_temperature", mode="r")
raw = np.asarray(t2m[I0:I1])[:, LON_IDX][:, :, LAT_IDX]
T, NX, NY = raw.shape
N = NX * NY
X = raw.reshape(T, N).astype(np.float64)
lons = np.where(lon[LON_IDX] > 180, lon[LON_IDX] - 360, lon[LON_IDX])
lats = lat[LAT_IDX]
land = lsm[LON_IDX][:, LAT_IDX].reshape(N)
assert np.all(np.isfinite(X)), "missing values"

idx = np.arange(I0, I1)
hours = 6.0 * idx
doy = (hours / 24.0) % 365.2425 / 365.2425
hod = (hours % 24) / 24.0
ann = [np.ones(T)] + [f(2 * np.pi * k * doy) for k in (1, 2) for f in (np.cos, np.sin)]
diu = [np.ones(T)] + [f(2 * np.pi * k * hod) for k in (1, 2) for f in (np.cos, np.sin)]
trend = (idx - I_VAL) / (365.2425 * 4 * 10)            # decades relative to 2019
F = np.concatenate([np.stack([a * d for a in ann for d in diu], 1), trend[:, None]], 1)
tr = idx < I_VAL
va = (idx >= I_VAL) & (idx < I_TEST)
te = idx >= I_TEST
coef, *_ = np.linalg.lstsq(F[tr], X[tr], rcond=None)
anom = X - F @ coef
std = anom[tr].std(0)
Z = anom / std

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


def onestep(mask):
    Zt = Z[mask]
    return dict(model=float(np.sqrt(np.mean((Zt[:-1] @ A.T - Zt[1:]) ** 2))),
                persist=float(np.sqrt(np.mean((Zt[:-1] - Zt[1:]) ** 2))),
                clim=float(np.sqrt(np.mean(Zt[1:] ** 2))))


info = dict(T_total=int(T), N=int(N), train_steps=int(tr.sum()), val_steps=int(va.sum()),
            test_steps=int(te.sum()), spectral_radius=float(rho), mean_std_K=float(std.mean()),
            onestep_val=onestep(va), onestep_test=onestep(te),
            model_stationary_var=float(np.mean(np.diag(Pinf))),
            empirical_var_val=float(np.mean(Z[va].var(0))), empirical_var_test=float(np.mean(Z[te].var(0))),
            land_cells=int((land > 0.5).sum()))
np.savez(OUT, Z=Z.astype(np.float32), idx=idx, std=std, A=A, Q=Q, Pinf=Pinf, lons=lons, lats=lats,
         land=land, i_val=I_VAL, i_test=I_TEST, nx=NX, ny=NY)
print(json.dumps(info, indent=1))
