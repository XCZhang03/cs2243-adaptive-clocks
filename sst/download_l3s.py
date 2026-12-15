"""Real ACSPO L3S-LEO daily SST (reprocessed, NOAA CoastWatch HTTPS, public) for the Gulf
Stream box, read with HTTP range requests (only the needed chunks), aggregated on the fly
to 0.1 deg cells (5 x 5 native 0.02 deg pixels): number of clear pixels (quality level 5)
and their mean SST (deg C). One npz per year. Usage: python download_l3s.py <year> [...]"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import aiohttp
import fsspec
import requests
import xarray as xr

B = "https://coastwatch.noaa.gov/data/pub0012/coastwatch/sst/ran/l3s/leo/daily"
OUT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/sst/raw"
N = 96


def one(year, doy):
    cache = f"{OUT}/l3s_days/{year}_{doy:03d}.npz"
    if os.path.exists(cache):
        c = np.load(cache)
        return (c["cnt"], c["sst"]) if c["cnt"].size else None
    r = fetch(year, doy)
    np.savez(cache, cnt=r[0] if r else np.zeros(0), sst=r[1] if r else np.zeros(0))
    return r


def fetch(year, doy):
    for k in range(5):
        try:
            lst = requests.get(f"{B}/{year}/{doy:03d}/", timeout=60).text
            names = sorted(set(re.findall(r'href="([^"]+L3S[^"]+\.nc)"', lst)))
            if not names:
                return None
            fs = fsspec.filesystem("https", client_kwargs={"timeout": aiohttp.ClientTimeout(total=300, sock_read=60)})
            with fs.open(f"{B}/{year}/{doy:03d}/{names[0]}", block_size=2 ** 20) as f:
                ds = xr.open_dataset(f, engine="h5netcdf")
                s = ds.sea_surface_temperature.sel(lat=slice(42.6, 33.0), lon=slice(-65.0, -55.4)).values[0]
                q = ds.quality_level.sel(lat=slice(42.6, 33.0), lon=slice(-65.0, -55.4)).values[0]
            s, q = s[::-1][:5 * N, :5 * N], q[::-1][:5 * N, :5 * N]          # lat ascending
            if np.nanmean(s) > 100:
                s = s - 273.15
            clear = (q == 5) & np.isfinite(s)
            cnt = clear.reshape(N, 5, N, 5).sum((1, 3))
            tot = np.where(clear, s, 0).reshape(N, 5, N, 5).sum((1, 3))
            return cnt.astype(np.uint8), np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)
        except Exception as e:      # noqa: BLE001
            print("retry", year, doy, k, repr(e)[:160], flush=True)
            time.sleep(15 * (k + 1))
    print("FAILED", year, doy, flush=True)
    return None


os.makedirs(f"{OUT}/l3s_days", exist_ok=True)
for year in map(int, sys.argv[1:]):
    nd = 366 if year % 4 == 0 else 365
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        res = []
        for i, r in enumerate(ex.map(lambda d: one(year, d), range(1, nd + 1))):
            res.append(r)
            if i % 30 == 29:
                print(year, "day", i + 1, f"{time.time() - t0:.0f}s", flush=True)
    cnt = np.stack([r[0] if r else np.zeros((N, N), np.uint8) for r in res])
    sst = np.stack([r[1] if r else np.full((N, N), np.nan, np.float32) for r in res])
    ok = np.array([r is not None for r in res])
    dates = np.datetime64(f"{year}-01-01") + np.arange(nd) * np.timedelta64(1, "D")
    np.savez(f"{OUT}/l3s_{year}.npz", cnt=cnt, sst=sst, ok=ok, dates=dates)
    print(year, "days ok", int(ok.sum()), "of", nd, f"{time.time() - t0:.0f}s", flush=True)
