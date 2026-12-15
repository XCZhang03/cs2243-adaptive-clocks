"""Shared setup for the ERA5 diffusion experiment: observing systems, test periods,
clock schedules and the run configurations. The test periods, observing systems,
observation noise and random seeds match era5/run_era5.py exactly, so the masks and
readings are the same as in the linear-prior ERA5 test."""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tier1"))
from lg import System, kalman, rts_from, clock_variances, sigma_star, BIG  # noqa: E402,F401

ROOT = os.environ.get("ADC_ROOT", "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks")
DATA = f"{ROOT}/data/era5/era5_eu_long.npz"
CLOCKS = f"{ROOT}/outputs/era5_diffusion/clocks.npz"

NSEG, T, BURN, TAIL, M, H, WCAP, R_OBS = 6, 250, 50, 20, 32, 8, 16, 0.2
PATTERNS = ["stations", "sat1", "sat3", "mix"]
S_LEVELS, SIG_MAX = 16, 10.0
GRID = np.concatenate([np.geomspace(SIG_MAX, 0.01, S_LEVELS - 1), [0.0]])  # same grid as lg.run_sampler
ORBIT_H = 101.0 / 60.0
HALF_SWATH_KM = 1200.0
CLEAR = 0.5
STATION_P_LAND, STATION_P_SEA = 0.5, 0.04


class ERA5System(System):
    def __init__(self, d, r=R_OBS):
        self.N, self.r = d["A"].shape[0], r
        self.A, self.Q, self.Pinf = d["A"], d["Q"], d["Pinf"]
        self._prior_cache = {}


def make_obs(name, steps, d, rng):
    """Same draws, in the same order, as era5/run_era5.make_obs. Also returns the
    probability that each cell has a reading, given only what is predictable in
    advance (orbit geometry, which cells are land): `pexp` (T, N)."""
    lons, lats, land = d["lons"], d["lats"], d["land"] > 0.5
    nx, ny = len(lons), len(lats)
    lon_c, lat_c = np.repeat(lons, ny), np.tile(lats, nx)
    Tn, N = len(steps), nx * ny
    m = np.zeros((Tn, N), bool)
    p_miss = np.ones((Tn, N))
    if name in ("stations", "mix"):
        p = np.where(land, STATION_P_LAND, STATION_P_SEA)
        m |= rng.random((Tn, N)) < p[None, :]
        p_miss *= (1 - p)[None, :]
    sats = {"sat1": [13.5], "sat3": [13.5, 21.5, 5.5], "mix": [13.5, 21.5, 5.5]}.get(name, [])
    half_deg = HALF_SWATH_KM / (111.32 * np.cos(np.deg2rad(lat_c)))
    for lt in sats:
        u0 = rng.uniform(0, ORBIT_H)
        for i, s in enumerate(steps):
            h0 = 6.0 * s - 3.0
            n0 = int(np.ceil((h0 - u0) / ORBIT_H))
            cover = np.zeros(N, bool)
            for n in range(n0, n0 + 5):
                u = u0 + n * ORBIT_H
                if u >= h0 + 6.0:
                    break
                for node in (lt, lt + 12.0):
                    lam = 15.0 * (node - (u % 24.0))
                    dl = np.abs((lon_c - lam + 180.0) % 360.0 - 180.0)
                    cover |= dl < half_deg
            m[i] |= cover & (rng.random(N) < CLEAR)
            p_miss[i] *= np.where(cover, 1 - CLEAR, 1.0)
    return m, 1 - p_miss


def segment(d, pattern, seg):
    """Truth, readings and observing mask for one test period (as in run_era5.one)."""
    test0 = int(np.searchsorted(d["idx"], d["i_test"]))
    start = test0 + seg * 240
    x = d["Z"][start:start + T].astype(np.float64)
    steps = d["idx"][start:start + T]
    rng = np.random.default_rng([seg, PATTERNS.index(pattern), 5])
    mask, pexp = make_obs(pattern, steps, d, rng)
    y = x + R_OBS * rng.standard_normal(x.shape)
    return x, y, mask, pexp, steps


def _rts_cov(A, Pp, Pf, t_end, t_start):
    """Covariance-only RTS from t_end back to t_start. Pp, Pf: dict/array by time."""
    out = {t_end: Pf[t_end]}
    Ps = Pf[t_end]
    for t in range(t_end - 1, t_start - 1, -1):
        G = np.linalg.solve(Pp[t + 1], A @ Pf[t]).T
        Ps = Pf[t] + G @ (Ps - Pp[t + 1]) @ G.T
        out[t] = Ps
    return out


def clock_variances_expected(sysm, mask, pexp, H, Wmax):
    """Like lg.clock_variances, but the future readings (t+1..t+H) are not known
    cell by cell: every cell that may be read enters with its expected precision
    pexp / r^2 (orbit geometry is known, clear sky and station reports are not).
    Past and current readings are the realised ones."""
    T, N = mask.shape
    A, Q, r2 = sysm.A, sysm.Q, sysm.r ** 2
    _, Pp, _, Pf = kalman(sysm, mask)
    PF = np.full((T, Wmax, N), np.nan)
    PS = np.full((T, Wmax, N), np.nan)
    for t in range(T):
        lo = max(0, t - Wmax + 1)
        a = _rts_cov(A, Pp, Pf, t, lo)
        te = min(T - 1, t + H)
        Ppx, Pfx = {u: Pp[u] for u in range(lo, t + 1)}, {u: Pf[u] for u in range(lo, t + 1)}
        P = Pf[t]
        for u in range(t + 1, te + 1):
            P = A @ P @ A.T + Q
            Ppx[u] = P
            o = np.where(pexp[u] > 0)[0]
            if len(o):
                Sm = P[np.ix_(o, o)] + np.diag(r2 / pexp[u, o])
                K = np.linalg.solve(Sm, P[o, :]).T
                P = P - K @ P[o, :]
                P = 0.5 * (P + P.T)
            Pfx[u] = P
        b = _rts_cov(A, Ppx, Pfx, te, lo)
        for k in range(t - lo + 1):
            PF[t, k] = np.diag(a[t - k])
            PS[t, k] = np.diag(b[t - k])
    return PF, PS


def configs(which="main"):
    """(name, rule, kwargs, param). `clock` is 'oracle' (the realised future mask, as
    in era5/) or 'expected' (orbit geometry and reporting probabilities only)."""
    out = [("lag", "lag", dict(lag=L, Wmax=max(L + 1, 2)), L) for L in (0, 1, 2, 4, 7, 10, 15)]
    out += [("deadline_b4", "adaptive", dict(eps=0.0, budget=4, Wmax=D + 1, clock="oracle"), D)
            for D in (2, 3, 4, 5, 6, 7, 8, 10, 15)]
    out += [("adaptive_b4", "adaptive", dict(eps=e, budget=4, Wmax=WCAP, clock="oracle"), e)
            for e in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)]
    out += [("adaptive_b4_exp", "adaptive", dict(eps=e, budget=4, Wmax=WCAP, clock="expected"), e)
            for e in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)]
    if which == "b3":
        out = [("deadline_b3", "adaptive", dict(eps=0.0, budget=3, Wmax=D + 1, clock="oracle"), D)
               for D in (2, 4, 7, 10, 15)]
        out += [("adaptive_b3", "adaptive", dict(eps=e, budget=3, Wmax=WCAP, clock="oracle"), e)
                for e in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)]
    return out


def frame_targets(rule, kw, s, ages, PFt=None, PSt=None):
    """Clock-rule targets for the live frames, identical to lg.run_sampler.
    s: (..., nf, N) current levels; ages: (nf,); PFt, PSt: (..., Wmax_clock, N) at time t."""
    S = S_LEVELS
    tgt = s.copy()
    for k, age in enumerate(ages):
        sk = s[..., k, :]
        if rule == "lag":
            L = kw["lag"]
            frac = (age + 1) / (L + 1)
            i = min(S - 1, int(np.ceil(frac * (S - 1) - 1e-9)))
            lvl = 0.0 if frac >= 1 else GRID[i]
            tgt[..., k, :] = np.minimum(sk, lvl)
        else:
            Wmax, B = kw["Wmax"], kw.get("budget")
            if age >= Wmax - 1:
                ss = 0.0
            elif kw["eps"] == 0:
                ss = BIG          # clocks off: only the deadline moves cells
            elif kw.get("gate"):
                # gated clock: hold a cell at full noise while its expected information
                # gain from future readings exceeds eps, then descend (budget-limited)
                gain = 0.5 * np.log(np.maximum(PFt[..., age, :], 1e-12) / np.maximum(PSt[..., age, :], 1e-12))
                ss = np.where(gain > kw["eps"], BIG, 0.0)
            else:
                ss = sigma_star(PFt[..., age, :], PSt[..., age, :], kw["eps"])
            tk = np.minimum(sk, ss)
            if B is not None and age < Wmax - 1:
                n_ge = np.sum(GRID >= sk[..., None], -1)
                floor = GRID[np.minimum(n_ge + B - 1, S - 1)]
                cap = GRID[max(0, (S - 1) - B * (Wmax - 1 - age))]
                tk = np.minimum(np.minimum(np.maximum(tk, floor), cap), sk)
            tgt[..., k, :] = tk
    return tgt


def levels_crossed(a, b):
    return np.sum((GRID < a[..., None]) & (GRID >= b[..., None]), -1)


def crps_ens(ens, truth):
    """ens (..., M), truth (...)."""
    a = np.mean(np.abs(ens - truth[..., None]), -1)
    b = np.mean(np.abs(ens[..., :, None] - ens[..., None, :]), (-1, -2))
    return float(np.mean(a - 0.5 * b))
