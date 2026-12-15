"""SSH mapping data challenge 2020a: NATL60 Gulf Stream OSSE, daily 0.05 deg maps.

Training uses only what the challenge allows: reference fields 2013-01-02 .. 2013-09-30.
Observation masks for training come from the real along-track geometry of the whole
year (positions only, no values), randomly shifted in time and cropped. Evaluation:
2012-10-22 .. 2012-12-02 (42 days) after a 21-day spin-up with observations only,
scored as in the challenge (daily-mean reference on the 1/60 deg grid; the map is
interpolated bilinearly to that grid).
Observing systems: '4nadir' (TOPEX/Poseidon interleaved, Jason-1, Geosat-2, Envisat) and
'4nadir_swot' (+ SWOT nadir and KaRIn swath). Altimeter orbits are known in advance, so
the expected coverage equals the realised one.
"""
import os
import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = "/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/ssh2020a"
DATA = f"{ROOT}/ssh2020a_prepped.npz"
name = "ssh"
CROP = int(os.environ.get("ADC_SSH_CROP", 96))
H = W = CROP                       # training crop; the sampler runs on the full 200 x 200 grid
L, NLIVE, NFUT = 32, 16, 8
TLOC = 3.0                       # ensemble-clock time localisation (days)
periodic = False
n_frame, n_static = 0, 3
net = dict(base=int(os.environ.get("ADC_SSH_BASE", 32)), mults=(1, 2, 4, 8), blocks=2)
TRAIN0 = 93                        # 2013-01-02
NADIRS = ["topex", "jason1", "geosat2", "envisat"]
SYSTEMS = {"4nadir": NADIRS, "4nadir_swot": NADIRS + ["swot_nadir", "swot_karin"]}
obs_masks_hw = True
VAL_B = 16
dev = "cuda"

_d = {}


def data():
    if not _d:
        z = np.load(DATA)
        ssh = z["ssh"].astype(np.float64)
        mu = ssh[TRAIN0:].mean(0)
        sd = float((ssh[TRAIN0:] - mu).std())
        x = (ssh - mu) / sd
        obs = {k: z[f"obs_{k}"] for k in SYSTEMS["4nadir_swot"]}
        allmask = np.zeros(ssh.shape, bool)
        for o in obs.values():
            allmask |= np.isfinite(o)
        # reading error of a daily-binned along-track value against the daily-mean field
        err = np.concatenate([((o - ssh) / sd)[TRAIN0:][np.isfinite(o[TRAIN0:])] for o in obs.values()])
        nad = np.zeros(ssh.shape, bool)
        for k in NADIRS:
            nad |= np.isfinite(obs[k])
        yy, xx = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 200), indexing="ij")
        static = np.stack([yy, xx, mu / mu.std()]).astype(np.float32)
        _d.update(x=x, mu=mu, sd=sd, obs=obs, static=static, z=z, r=max(float(err.std()), 0.02),
                  xt=torch.tensor(x, dtype=torch.float32, device=dev),
                  st=torch.tensor(static, device=dev),
                  masks=dict(all=torch.tensor(allmask, device=dev), nadir=torch.tensor(nad, device=dev)))
    return _d


R_OBS = None       # set from data on first use (see below)


def _crop(B, gen=None):
    i = torch.randint(0, 200 - CROP + 1, (B,), device=dev, generator=gen)
    j = torch.randint(0, 200 - CROP + 1, (B,), device=dev, generator=gen)
    ar = torch.arange(CROP, device=dev)
    return (i[:, None] + ar)[:, :, None], (j[:, None] + ar)[:, None, :]


def _windows(t_lo, t_hi, B, gen=None):
    d = data()
    t0 = torch.randint(t_lo, t_hi - L + 1, (B,), device=dev, generator=gen)
    ti = t0[:, None] + torch.arange(L, device=dev)[None]
    yi, xi = _crop(B, gen)
    x = d["xt"][ti[:, :, None, None], yi[:, None], xi[:, None]]               # (B, L, C, C)
    st = d["st"][:, yi, xi].permute(1, 0, 2, 3)                                # (B, 3, C, C)
    return x, None, st


HOLDOUT = int(os.environ.get("ADC_SSH_HOLDOUT", 0))   # >0: last HOLDOUT days are validation only


AUG = float(os.environ.get("ADC_SSH_AUG", 0))   # large-scale augmentation strength (standardised units)


def train_windows(B, rng):
    x, fr, st = _windows(TRAIN0, 365 - HOLDOUT, B)
    if AUG > 0:
        # the training year misses part of the seasonal (steric) cycle: add a random domain-wide
        # offset with a linear trend and a random smooth large-scale field, constant over the window
        tt = torch.linspace(-0.5, 0.5, L, device=dev)[None, :, None, None]
        off = AUG * torch.randn(B, 1, 1, 1, device=dev) + 0.3 * AUG * torch.randn(B, 1, 1, 1, device=dev) * tt
        f = torch.randn(B, 1, 3, 3, device=dev)
        f = Fn.interpolate(f, size=(CROP, CROP), mode="bicubic", align_corners=True)
        x = x + off + 0.5 * AUG * f
    return x, fr, st


def val_windows(B):
    g = torch.Generator(device=dev).manual_seed(1)
    if HOLDOUT:
        return _windows(365 - HOLDOUT, 365, B, g)    # held-out days (needs HOLDOUT >= L)
    return _windows(300, 365, B, g)          # a monitoring subset of the training period


def obs_masks(B, Lw, Hh, Ww):
    d = data()
    which = torch.rand(B, device=dev) < 0.5
    t0 = torch.randint(0, 365 - Lw + 1, (B,), device=dev)
    ti = t0[:, None] + torch.arange(Lw, device=dev)[None]
    yi, xi = _crop(B)
    full = torch.where(which[:, None, None, None], d["masks"]["all"][ti[:, :, None, None], yi[:, None], xi[:, None]],
                       d["masks"]["nadir"][ti[:, :, None, None], yi[:, None], xi[:, None]])
    return full[..., :Hh, :Ww]


def test_groups(T=79):
    d = data()
    global R_OBS
    R_OBS = d["r"]
    X, Y, MASK, names = [], [], [], []
    for sysname, sats in SYSTEMS.items():
        s = np.zeros((T, 200, 200)); n = np.zeros((T, 200, 200))
        for k in sats:
            o = d["obs"][k][:T]
            ok = np.isfinite(o)
            s[ok] += o[ok]; n[ok] += 1
        m = n > 0
        y = np.where(m, (s / np.maximum(n, 1) - d["mu"]) / d["sd"], 0.0)
        X.append(d["x"][:T]); Y.append(y); MASK.append(m); names.append(sysname)
    MASK = np.stack(MASK)
    return np.stack(X), np.stack(Y), MASK, MASK.astype(np.float32), None, names, d["sd"]


def extra_metrics(gname, mean_norm, ev, x=None):
    """Official 2020a scores on the evaluation days: mean_norm (T, 200, 200) standardised."""
    d = data()
    days = d["z"]["ev_days"]
    ref = d["z"]["ref600"].astype(np.float64)
    ssh = mean_norm[days] * d["sd"] + d["mu"]
    up = Fn.interpolate(torch.tensor(ssh)[:, None], size=(600, 600), mode="bilinear", align_corners=False)[:, 0].numpy()
    err = up - ref
    rmse_t = 1 - np.sqrt((err ** 2).mean((1, 2))) / np.sqrt((ref ** 2).mean((1, 2)))
    mu = 1 - np.sqrt((err ** 2).mean()) / np.sqrt((ref ** 2).mean())
    return dict(score_mu=float(mu), score_sigma=float(rmse_t.std()))


import os  # noqa: E402
if os.path.exists(DATA) and not os.environ.get("ADC_LIST"):
    R_OBS = data()["r"]
    static = data()["static"]          # full-grid static maps for the sampler
else:
    static = None
BURN, TAIL = 21, 16


def configs():
    """Altimeter coverage is known in advance, so only the oracle-coverage clock applies."""
    from adc.core import default_configs
    return default_configs(budget=4, clocks=("ens_oracle",))
