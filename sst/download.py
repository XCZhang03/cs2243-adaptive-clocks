"""Download SST data for the Gulf Stream box (33-42.6N, 65-55.4W) from the public
NOAA PFEG ERDDAP (no login):
  MUR L4 (jplMURSST41), daily 2003-2025, every 10th 0.01-deg pixel  -> 0.1 deg, prior training
  ACSPO L3S-LEO super-collated NRT (noaacwLEOACSPOSSTL3SnrtCDaily), daily, 0.02 deg,
    SST + quality level, the most recent year                       -> real gappy observations
  NOAA-SNPP VIIRS L3 (nesdisVHNsstDaily), daily 0.0375 deg, 2021-2024 -> clear-sky climatology
Files go to data/sst/raw/ as NetCDF, one request per month (or year for MUR)."""
import os
import sys
import time
import urllib.request

OUT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/sst/raw"
E = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
LAT, LON = "(33.0):{s}:(42.599)", "(-65.0):{s}:(-55.401)"
os.makedirs(OUT, exist_ok=True)


def get(url, fn):
    path = f"{OUT}/{fn}"
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return
    for k in range(6):
        try:
            urllib.request.urlretrieve(url.replace("[", "%5B").replace("]", "%5D"), path + ".part")
            os.rename(path + ".part", path)
            print("ok", fn, os.path.getsize(path), flush=True)
            return
        except Exception as e:      # noqa: BLE001
            print("retry", fn, k, repr(e)[:200], flush=True)
            time.sleep(20 * (k + 1))
    print("FAILED", fn, flush=True)


which = sys.argv[1:] or ["mur", "l3s", "vhn"]
if "mur" in which:
    for y in range(2003, 2026):
        get(f"{E}/jplMURSST41.nc?analysed_sst[({y}-01-01T09:00:00Z):1:({y}-12-31T09:00:00Z)]"
            f"[{LAT.format(s=10)}][{LON.format(s=10)}]", f"mur_{y}.nc")
if "l3s" in which:
    months = [(2025, 12)] + [(2026, m) for m in range(1, 13)]
    for y, m in months:
        a = f"{y}-{m:02d}-01T12:00:00Z" if (y, m) != (2025, 12) else "2025-12-07T12:00:00Z"
        ny, nm = (y + (m == 12), m % 12 + 1)
        b = f"{ny}-{nm:02d}-01T00:00:00Z" if (y, m) != (2026, 12) else "2026-12-05T12:00:00Z"
        for v in ("sea_surface_temperature", "quality_level"):
            get(f"{E}/noaacwLEOACSPOSSTL3SnrtCDaily.nc?{v}[({a}):1:({b})][(42.599):1:(33.0)][{LON.format(s=1)}]",
                f"l3s_{v}_{y}{m:02d}.nc")
if "vhn" in which:
    for y in range(2021, 2025):
        for m in range(1, 13):
            ny, nm = (y + (m == 12), m % 12 + 1)
            get(f"{E}/nesdisVHNsstDaily.nc?sea_surface_temperature[({y}-{m:02d}-01T12:00:00Z):1:({ny}-{nm:02d}-01T00:00:00Z)]"
                f"[(0.0):1:(0.0)][(42.599):1:(33.0)][{LON.format(s=1)}]", f"vhn_{y}{m:02d}.nc")
print("done")
