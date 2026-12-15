"""SSH mapping data challenge 2020a (NATL60 OSSE, Gulf Stream, 10 x 10 deg).

Builds, for 2012-10-01 .. 2013-09-30 (365 days):
  ref_daily_600: daily mean reference SSH on the native 1/60 deg grid (600 x 600), the
                 grid the official scores use (only the evaluation days are kept)
  ssh: daily mean reference coarsened to 0.05 deg (200 x 200), all days
  obs_<sat>: daily-binned along-track observations on the 0.05 deg grid (NaN = none)
Observations use `ssh_model` (the challenge has no observation error). Every reading
inside a (day, cell) is averaged.
"""
import glob
import os
import sys
import numpy as np
import xarray as xr

ROOT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/ssh2020a"
OUT = f"{ROOT}/ssh2020a_prepped.npz"
D0 = np.datetime64("2012-10-01")
ND = 365
NG = 200
LON0, LAT0, DX = -65.0, 33.0, 0.05
EVAL0, EVAL1 = np.datetime64("2012-10-22"), np.datetime64("2012-12-02")
SATS = {"topex": "topex-poseidon_interleaved", "jason1": "jason1", "geosat2": "geosat2",
        "envisat": "envisat", "swot_nadir": "nadir_swot", "swot_karin": "karin_swot"}

files = sorted(glob.glob(f"{ROOT}/dc_ref/*.nc"))
assert len(files) == ND, len(files)
ssh = np.zeros((ND, NG, NG), np.float32)
ev_days = np.arange((EVAL0 - D0).astype(int), (EVAL1 - D0).astype(int) + 1)
ref600 = np.zeros((len(ev_days), 600, 600), np.float32)
for i, f in enumerate(files):
    with xr.open_dataset(f) as ds:
        if i == 0:
            lon600, lat600 = ds.lon.values, ds.lat.values
        a = ds.sossheig.values.mean(0)                     # (lat, lon) daily mean
    assert np.all(np.isfinite(a)), f
    ssh[i] = a.reshape(NG, 3, NG, 3).mean((1, 3))          # (lat, lon) 0.05 deg
    if i in ev_days:
        ref600[i - ev_days[0]] = a
    if i % 50 == 0:
        print("ref", i, flush=True)

obs = {}
for key, tag in SATS.items():
    with xr.open_dataset(f"{ROOT}/dc_obs/2020a_SSH_mapping_NATL60_{tag}.nc") as ds:
        t = ds.time.values
        lon, lat, v = ds.lon.values, ds.lat.values, ds.ssh_model.values
        if lon.ndim == 2:                                   # SWOT KaRIn: (nC, time)
            t = np.broadcast_to(t[None], lon.shape)
        t, lon, lat, v = (np.ravel(a) for a in (t, lon, lat, v))
    lon = np.where(lon > 180, lon - 360, lon)
    day = ((t - D0) / np.timedelta64(1, "D")).astype(np.float64)
    ok = np.isfinite(v) & np.isfinite(lon) & np.isfinite(lat) & (day >= 0) & (day < ND)
    di = np.floor(day[ok]).astype(int)
    ix = np.floor((lon[ok] - LON0) / DX).astype(int)
    iy = np.floor((lat[ok] - LAT0) / DX).astype(int)
    inb = (ix >= 0) & (ix < NG) & (iy >= 0) & (iy < NG)
    flat = (di[inb] * NG + iy[inb]) * NG + ix[inb]
    s = np.bincount(flat, weights=v[ok][inb], minlength=ND * NG * NG)
    n = np.bincount(flat, minlength=ND * NG * NG)
    o = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(ND, NG, NG).astype(np.float32)
    obs[key] = o
    print(key, "readings", int(inb.sum()), "cells/day", float(np.isfinite(o).sum((1, 2)).mean()), flush=True)

lon_c = LON0 + DX * (np.arange(NG) + 0.5)
lat_c = LAT0 + DX * (np.arange(NG) + 0.5)
np.savez(OUT, ssh=ssh, ref600=ref600, ev_days=ev_days, lon=lon_c, lat=lat_c, lon600=lon600, lat600=lat600,
         **{f"obs_{k}": v for k, v in obs.items()})
print("wrote", OUT)
