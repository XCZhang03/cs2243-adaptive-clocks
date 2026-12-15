"""Kolmogorov flow (Re 1000, 64 x 64 vorticity, 0.2 time units per frame).

Observing systems (test): satellite-like swaths sweeping across the periodic domain,
which is uneven but fully predictable coverage, plus a sparse random-sensor control.
  swath1   one band, 8 cells wide, moving 5 cells per frame (one pass every ~13 frames),
           30% of band cells dropped at random (clouds / quality control)
  swath2   two such bands, opposite directions, different speeds (5 and 7 cells per frame)
  sparse   3% of cells at random every frame (control: no predictable structure)
Reading noise r = 0.1 in standardised units (as in the score-based DA papers).
"""
import numpy as np
import torch

ROOT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks"
DATA = f"{ROOT}/outputs/kolmogorov/data/kol_64_1024x128.npz"
name = "kolmogorov"
H = W = 64
L, NLIVE, NFUT = 32, 16, 8
TLOC = 3.0                       # ensemble-clock time localisation (frames)
R_OBS = 0.1
periodic = True
n_frame, n_static = 0, 0
static = None
net = dict(base=32, mults=(1, 2, 4, 8), blocks=2)
N_TRAIN, N_VAL = 896, 32
PATTERNS = ["swath1", "swath2", "sparse"]
DROP = 0.3
dev = "cuda"

_d = None


def data():
    global _d
    if _d is None:
        w = np.load(DATA)["w"]
        scale = float(w[:N_TRAIN].std())
        _d = dict(w=torch.tensor(w / scale, dtype=torch.float32, device=dev), scale=scale, np=w / scale)
    return _d


def _windows(lo, hi, B, gen=None):
    w = data()["w"]
    i = torch.randint(lo, hi, (B,), device=dev, generator=gen)
    t0 = torch.randint(0, w.shape[1] - L + 1, (B,), device=dev, generator=gen)
    x = w[i[:, None], t0[:, None] + torch.arange(L, device=dev)[None]]
    # random periodic shift (translation invariance); keeps the forcing direction
    sx = int(torch.randint(0, W, (1,), generator=gen, device=dev)) if gen is None else 0
    return torch.roll(x, sx, dims=-1), None


def train_windows(B, rng):
    return _windows(0, N_TRAIN, B)


def val_windows(B):
    g = torch.Generator(device=dev).manual_seed(1)
    return _windows(N_TRAIN, N_TRAIN + N_VAL, B, g)


def band_mask(T, speed, width, phase, rng, drop=DROP):
    """(T, H, W) bool: a vertical band of `width` columns moving `speed` columns per frame."""
    cols = (phase + speed * np.arange(T)[:, None] + np.arange(width)[None]) % W
    m = np.zeros((T, H, W), bool)
    for t in range(T):
        m[t][:, cols[t]] = True
    p = m * (1 - drop)
    m &= rng.random(m.shape) >= drop
    return m, p


def pattern(name, T, rng):
    if name == "swath1":
        return band_mask(T, 5, 8, rng.integers(W), rng)
    if name == "swath2":
        m1, p1 = band_mask(T, 5, 8, rng.integers(W), rng)
        m2, p2 = band_mask(T, -7, 8, rng.integers(W), rng)
        return m1 | m2, 1 - (1 - p1) * (1 - p2)
    if name == "sparse":
        p = np.full((T, H, W), 0.03)
        return rng.random((T, H, W)) < p, p
    raise ValueError(name)


def obs_masks(B, Lw):
    """Training masks: random mixtures of bands (random speed/width/direction) and scatter."""
    rng = np.random.default_rng()
    out = np.zeros((B, Lw, H, W), bool)
    for b in range(B):
        k = rng.random()
        if k < 0.6:
            for _ in range(rng.integers(1, 3)):
                m, _ = band_mask(Lw, rng.integers(-9, 10), rng.integers(2, 14), rng.integers(W), rng,
                                 drop=rng.uniform(0, 0.5))
                out[b] |= m
        if k > 0.4:
            out[b] |= rng.random((Lw, H, W)) < rng.uniform(0, 0.1)
    return torch.tensor(out, device=dev)


def test_groups(n_traj=6, T=128, seed=0):
    """X, Y, MASK, PEXP (G, T, H, W), FRAME None, names; G = len(PATTERNS) * n_traj."""
    d = data()
    lo = N_TRAIN + N_VAL
    X, Y, MASK, PEXP, names = [], [], [], [], []
    for pi, pat in enumerate(PATTERNS):
        for j in range(n_traj):
            rng = np.random.default_rng([seed, pi, j])
            x = d["np"][lo + j, :T].astype(np.float64)
            m, p = pattern(pat, T, rng)
            X.append(x); MASK.append(m); PEXP.append(p)
            Y.append(x + R_OBS * rng.standard_normal(x.shape))
            names.append(f"{pat}/{j}")
    return np.stack(X), np.stack(Y), np.stack(MASK), np.stack(PEXP), None, names, d["scale"]
