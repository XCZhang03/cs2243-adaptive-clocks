"""Diagnostic: compare the diffusion-ensemble clock variances with the Kalman clock
variances of the linear model along a clock run, split by land/sea and frame age.
Also evaluates variants of the ensemble estimator (temporal localisation, members).
Usage: python diag_clock.py <ckpt> <pattern-filter unused>"""
import os
import sys
import json
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("ADC_TMAX", "130")
ckpt = sys.argv[1]
sys.argv = ["run_diff.py", ckpt, "diag", "main"]
import run_diff as rd  # noqa: E402

rec = []
orig = rd.ensemble_clock


def hooked(Zs, S, t, lo, which, gen):
    Pf, Ps = orig(Zs, S, t, lo, which, gen)
    if t >= 60 and t % 10 == 0:
        out = dict(t=t, lo=lo, Pf=Pf, Ps=Ps)
        for tl in (1.0, 2.0):
            out[f"tl{tl}"] = clock_tloc(Zs, S, t, lo, gen, tl)
        out["cv"] = cv_clock(Zs, S, t, lo, gen)
        rec.append(out)
    return Pf, Ps


@torch.no_grad()
def clock_tloc(Zs, S, t, lo, gen, tl):
    """Ensemble clock with an extra Gaussian localisation in time between the future
    reading frame and the live frame (scale tl steps)."""
    G, N, M, dev = rd.G, rd.N, rd.M, rd.dev
    Hl = min(rd.H, rd.cfg["nfut"])
    fr, sw, zw, hw = rd.window(Zs, S, t, t + Hl)
    s = torch.tensor(sw, device=dev, dtype=torch.float32)
    z = zw
    for g in rd.LOOK_GRID:
        s_new = torch.where(s > g, torch.full_like(s, g), s)
        if not torch.any(s_new < s):
            continue
        D = rd.denoise(z, s, hw)
        z = rd.ancestral(z, s[:, None], s_new[:, None], D, gen)
        s = s_new
    A = (z - z.mean(1, keepdim=True)) / np.sqrt(M - 1)
    live = A[:, :, (lo - fr[0]):(t - fr[0] + 1)]
    fut = A[:, :, rd.L_WIN - Hl:]
    p = rd.MASK[:, t + 1:t + 1 + Hl].astype(np.float32)
    pp = np.zeros((G, Hl, N), np.float32); pp[:, :p.shape[1]] = p
    prec = torch.tensor(pp, device=dev) / rd.R_OBS ** 2
    Ao = (fut * prec[:, None].sqrt()).permute(0, 2, 3, 1)           # (G, Hl, N, M)
    nf = live.shape[2]
    fi = torch.arange(lo, t + 1, device=dev, dtype=torch.float32)
    ui = torch.arange(t + 1, t + 1 + Hl, device=dev, dtype=torch.float32)
    Wt = torch.exp(-0.5 * ((ui[None] - fi[:, None]) / tl) ** 2)      # (nf, Hl)
    Ps = torch.zeros(G, nf, N, device=dev)
    for f in range(nf):
        K = torch.einsum("jo,u,guom,guon->gjmn", rd.WLOC, Wt[f], Ao, Ao) + torch.eye(M, device=dev)
        al = live[:, :, f].permute(0, 2, 1)                          # (G, N, M)
        Ps[:, f] = torch.einsum("gjm,gjmn,gjn->gj", al, torch.linalg.inv(K), al)
    return Ps.double().cpu().numpy()


@torch.no_grad()
def cv_clock(Zs, S, t, lo, gen):
    rd.EST = "cv"
    try:
        return orig(Zs, S, t, lo, "ens_oracle", gen)[1]
    finally:
        rd.EST = "etkf"


rd.ensemble_clock = hooked
kw = dict(eps=0.3, budget=4, Wmax=16, clock="ens_oracle")
rd.run("adaptive", kw, seed=7)
land = rd.d["land"].reshape(-1) > 0.5
PFo, PSo = rd.CLK["oracle"]
res = {}
for gi, gname in enumerate(rd.groups):
    pat = gname.split("/")[0]
    for r in rec:
        t, lo = r["t"], r["lo"]
        ages = t - np.arange(lo, t + 1)
        for k, a in enumerate(ages):
            for nm, Pf, Ps in [("ens", r["Pf"], r["Ps"])] + [(n, r["Pf"], r[n]) for n in ("tl1.0", "tl2.0", "cv")] + \
                    [("kal", PFo[:, t, a][:, None].repeat(len(ages), 1), PSo[:, t, a][:, None].repeat(len(ages), 1))]:
                gain = 0.5 * np.log(np.maximum(Pf[gi, k], 1e-9) / np.maximum(Ps[gi, k], 1e-9))
                for part, msk in (("land", land), ("sea", ~land)):
                    res.setdefault((pat, nm, int(a), part), []).append(float(gain[msk].mean()))
pats = sorted({k[0] for k in res})
for pat in pats:
    print("==", pat, "mean info gain 0.5 log(Pf/Ps) [nats], by age 0,2,4,8,12,15")
    for nm in ("kal", "ens", "tl1.0", "tl2.0", "cv"):
        for part in ("land", "sea"):
            v = [np.mean(res.get((pat, nm, a, part), [np.nan])) for a in (0, 2, 4, 8, 12, 15)]
            print(f"  {nm:6s} {part:4s} " + " ".join(f"{x:6.3f}" for x in v))
