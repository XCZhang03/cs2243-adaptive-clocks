"""ERA5 2 m temperature, hourly, 1.5 deg, North Atlantic + Europe (32 x 64).

Same observing systems as the 6-hourly test, but each step covers one hour, so a polar
orbiter's pass is a narrow band and revisits are many frames apart:
  stations  land stations report with probability 0.5 per hour, ships/buoys 0.04
  sat1      one sun-synchronous orbiter (13:30 LT), 2400 km swath, 50% clear sky
  sat3      three orbiters (13:30, 21:30, 05:30)
  mix       stations + three orbiters
Expected coverage (for the 'ens_expected' clock): orbit geometry and reporting rates.
"""
import math
import os
import numpy as np
import torch

ROOT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/era5_1h"
DATA = f"{ROOT}/era5h_natl.npz"
name = "era5h"
H, W = 32, 64
L, NLIVE, NFUT = 48, 24, 12
TLOC = 6.0                       # ensemble-clock time localisation (hours)
R_OBS = 0.2
periodic = False
n_frame, n_static = 4, 2
net = dict(base=32, mults=(1, 2, 4, 8), blocks=2)
PATTERNS = ["stations", "sat1", "sat3", "mix"]
ORBIT_H, HALF_SWATH_KM, CLEAR = 101.0 / 60.0, 1200.0, 0.5
BURN, TAIL = 48, 24
dev = "cuda"

_d = {}


def data():
    if not _d:
        z = np.load(DATA)
        idx = z["idx"]
        _d.update(z=z, idx=idx, std=z["std"], i_val=int(np.searchsorted(idx, z["i_val"])),
                  i_test=int(np.searchsorted(idx, z["i_test"])),
                  Zt=torch.tensor(z["Z"], device=dev), hrs=torch.tensor(idx % (24 * 365.2425 * 400), device=dev,
                                                                         dtype=torch.float64))
        land, lats = z["land"], z["lats"]
        _d["static"] = np.stack([land, np.broadcast_to(lats[:, None] / 50.0, land.shape)]).astype(np.float32)
    return _d


def frame_feats(hours):
    """hours (..., L) -> (..., 4, L): day-of-year and hour-of-day phases."""
    doy = 2 * math.pi * ((hours / 24.0) % 365.2425) / 365.2425
    hod = 2 * math.pi * (hours % 24) / 24.0
    return torch.stack([doy.sin(), doy.cos(), hod.sin(), hod.cos()], -2).float()


def _windows(lo, hi, B, gen=None):
    d = data()
    t0 = torch.randint(lo, hi - L + 1, (B,), device=dev, generator=gen)
    ti = t0[:, None] + torch.arange(L, device=dev)[None]
    return d["Zt"][ti], frame_feats(d["hrs"][ti])


def train_windows(B, rng):
    return _windows(0, data()["i_val"], B)


def val_windows(B):
    g = torch.Generator(device=dev).manual_seed(1)
    d = data()
    return _windows(d["i_val"], d["i_test"], B, g)


def make_obs(name, hours, rng):
    """Masks and coverage probabilities (T, H, W) for absolute hours since 1959-01-01."""
    z = data()["z"]
    lons, lats, land = z["lons"], z["lats"], z["land"] > 0.5
    lon_c, lat_c = np.broadcast_to(lons[None], (H, W)), np.broadcast_to(lats[:, None], (H, W))
    Tn = len(hours)
    m = np.zeros((Tn, H, W), bool)
    p_miss = np.ones((Tn, H, W))
    if name in ("stations", "mix"):
        p = np.where(land, 0.5, 0.04)
        m |= rng.random((Tn, H, W)) < p[None]
        p_miss *= (1 - p)[None]
    sats = {"sat1": [13.5], "sat3": [13.5, 21.5, 5.5], "mix": [13.5, 21.5, 5.5]}.get(name, [])
    half_deg = HALF_SWATH_KM / (111.32 * np.cos(np.deg2rad(lat_c)))
    for lt in sats:
        u0 = rng.uniform(0, ORBIT_H)
        for i, h in enumerate(hours):
            h0 = float(h) - 0.5
            n0 = int(np.ceil((h0 - u0) / ORBIT_H))
            cover = np.zeros((H, W), bool)
            for n in range(n0, n0 + 2):
                u = u0 + n * ORBIT_H
                if u >= h0 + 1.0:
                    break
                for node in (lt, lt + 12.0):
                    lam = 15.0 * (node - (u % 24.0))
                    dl = np.abs((lon_c - lam + 180.0) % 360.0 - 180.0)
                    cover |= dl < half_deg
            m[i] |= cover & (rng.random((H, W)) < CLEAR)
            p_miss[i] *= np.where(cover, 1 - CLEAR, 1.0)
    return m, 1 - p_miss


def obs_masks(B, Lw):
    """Training masks: the four observing systems at random times of the training years."""
    d = data()
    rng = np.random.default_rng()
    out = np.zeros((B, Lw, H, W), bool)
    for b in range(B):
        h0 = d["idx"][rng.integers(0, d["i_val"] - Lw)]
        out[b], _ = make_obs(PATTERNS[rng.integers(4)], np.arange(h0, h0 + Lw), rng)
    return torch.tensor(out, device=dev)


def test_groups(n_per=3, T=24 * 14):
    """4 observing systems x n_per two-week periods of 2021 (starting every ~4 months)."""
    d = data()
    X, Y, MASK, PEXP, FR, names = [], [], [], [], [], []
    for pi, pat in enumerate(PATTERNS):
        for s in range(n_per):
            start = d["i_test"] + s * 24 * 120
            x = d["z"]["Z"][start:start + T].astype(np.float64)
            hours = d["idx"][start:start + T]
            rng = np.random.default_rng([s, pi, 5])
            m, p = make_obs(pat, hours, rng)
            X.append(x); MASK.append(m); PEXP.append(p)
            Y.append(x + R_OBS * rng.standard_normal(x.shape))
            hh = torch.tensor(np.arange(hours[0], hours[0] + T + L) % (24 * 365.2425 * 400), dtype=torch.float64)
            FR.append(frame_feats(hh).numpy())
            names.append(f"{pat}/{s}")
    std = float(np.sqrt(np.mean(d["std"] ** 2)))      # RMSE reported in kelvin via the mean per-cell scale
    return np.stack(X), np.stack(Y), np.stack(MASK), np.stack(PEXP), np.stack(FR), names, std


if os.path.exists(DATA) and not os.environ.get("ADC_LIST"):
    static = data()["static"]
else:
    static = None


def extra_metrics(gname, mean_norm, ev, x):
    sd = data()["std"]
    return dict(rmse_K=float(np.sqrt(np.mean(((mean_norm[ev] - x[ev]) * sd) ** 2))))


def configs():
    from adc.core import default_configs
    return default_configs(budget=4, deadlines=(2, 3, 4, 6, 8, 10, 12, 16, 23), lags=(0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 23), wmax=24)
