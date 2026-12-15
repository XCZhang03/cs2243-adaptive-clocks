"""Streaming assimilation on ERA5 with the learned per-cell-noise diffusion prior.

Same clock rules, sigma grid, cost model, observing systems, readings and test
periods as the earlier ERA5 test (floating window, up to 16 live frames). Each
denoiser call moves every cell that is above its target one grid level down with an
ancestral VE step. The model sees the newest L frames; committed frames (sigma = 0)
are context, frames before the run starts are empty.

Ensemble clock (Rule 2 from the diffusion prior itself): at every step the model
draws a quick joint sample of the live frames and H empty future frames for each of
the M members. P^f is the ensemble variance of each live cell. P^s is the variance
after a localised ensemble-space (ETKF-style) update with the future readings: their
positions are either the realised ones ('ens_oracle') or only their probabilities
from orbit geometry and station reporting rates ('ens_expected').

All 24 (observing system, period) groups and M members run as one batch.
Usage: python run_diff.py <ckpt> <tag> [main|b3] [name,name,...]
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.environ.get("ADC_CODE", os.path.dirname(os.path.abspath(__file__))))
from common import (DATA, CLOCKS, T, BURN, TAIL, M, R_OBS, GRID, H, configs, frame_targets,  # noqa: E402
                    levels_crossed, sigma_star, crps_ens)
from model import Denoiser  # noqa: E402

CKPT, TAG = sys.argv[1], sys.argv[2]
WHICH = sys.argv[3] if len(sys.argv) > 3 else "main"
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
BIG, NLIVE = 1e4, 16
M = int(os.environ.get("ADC_M", M))                        # ensemble members per run
T = int(os.environ.get("ADC_TMAX", T))          # shorter runs for smoke tests
CHUNK = int(os.environ.get("ADC_CHUNK", 768))
LOC_KM = float(os.environ.get("ADC_LOC_KM", 1500.0))       # Gaspari-Cohn half-width
TLOC = float(os.environ.get("ADC_TLOC", 0))                # Gaussian time localisation (steps); 0 = off
EST = os.environ.get("ADC_EST", "etkf")                    # 'etkf' or 'cv' (split-ensemble cross-validated)
LOOK_GRID = [10.0, 3.0, 1.0, 0.3, 0.1, 0.0]                # coarse levels for the lookahead draw
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

d = np.load(DATA)
std = d["std"]
c = np.load(CLOCKS)
groups = [str(g) for g in c["groups"]]
X, Y, MASK, STEPS, PEXP = c["x"].astype(np.float64), c["y"], c["mask"], c["steps"], c["pexp"]
CLK = dict(oracle=(c["PFo"], c["PSo"]), expected=(c["PFe"], c["PSe"]))
G, _, N = X.shape
HRS = torch.tensor((6.0 * STEPS) % (24 * 365.2425 * 400), device=dev, dtype=torch.float32)   # (G, T)
R_FUSED = 1 / np.sqrt(1 / BIG ** 2 + 1 / R_OBS ** 2)

sd = torch.load(CKPT, map_location=dev)
cfg = sd.get("cfg", dict(L=24, nfut=0, c=96, depth=12)) if isinstance(sd, dict) and "ema" in sd else dict(L=24, nfut=0, c=96, depth=12)
L_WIN = cfg["L"]
model = Denoiser(c=cfg["c"], depth=cfg["depth"], land=d["land"] > 0.5, lats=d["lats"]).to(dev)
model.load_state_dict(sd["ema"] if "ema" in sd else sd)
model.eval()

# localisation weights between cells (Gaspari-Cohn on great-circle distance)
lon_c = np.deg2rad(np.repeat(d["lons"], len(d["lats"])))
lat_c = np.deg2rad(np.tile(d["lats"], len(d["lons"])))
cosd = (np.sin(lat_c)[:, None] * np.sin(lat_c)[None] +
        np.cos(lat_c)[:, None] * np.cos(lat_c)[None] * np.cos(lon_c[:, None] - lon_c[None]))
dist = 6371.0 * np.arccos(np.clip(cosd, -1, 1))


def gaspari_cohn(r):
    r = np.abs(r)
    out = np.zeros_like(r)
    a = r <= 1
    b = (r > 1) & (r < 2)
    ra, rb = r[a], r[b]
    out[a] = -0.25 * ra ** 5 + 0.5 * ra ** 4 + 0.625 * ra ** 3 - 5 / 3 * ra ** 2 + 1
    out[b] = (rb ** 5 / 12 - 0.5 * rb ** 4 + 0.625 * rb ** 3 + 5 / 3 * rb ** 2 - 5 * rb + 4 - 2 / (3 * rb))
    return out


WLOC = torch.tensor(gaspari_cohn(dist / LOC_KM), device=dev, dtype=torch.float32)   # (N, N)


def next_level(s, tgt):
    lower = np.where(GRID < s[..., None], GRID, -1.0).max(-1)
    return np.maximum(lower, tgt)


@torch.no_grad()
def denoise(z, s, hrs):
    """z (G, M, L, N) torch; s (G, L, N) numpy or torch; hrs (G, L) torch -> D (G, M, L, N)."""
    st = torch.as_tensor(s, device=dev, dtype=torch.float32)
    st = st[:, None].expand(G, M, *st.shape[1:]).reshape(G * M, *st.shape[1:])
    ht = hrs[:, None].expand(G, M, hrs.shape[1]).reshape(G * M, -1)
    zf = z.reshape(G * M, *z.shape[2:])
    out = []
    for i in range(0, G * M, CHUNK):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(zf[i:i + CHUNK], st[i:i + CHUNK], ht[i:i + CHUNK]))
    return torch.cat(out).reshape(z.shape)


def ancestral(z, s_cur, s_new, D, gen):
    """One VE ancestral step per cell from s_cur to s_new (torch, broadcast over members)."""
    same = s_new == s_cur
    frac = torch.where(same, torch.ones_like(s_cur), s_new ** 2 / s_cur.clamp(min=1e-12) ** 2)
    sd_ = torch.where(same, torch.zeros_like(s_cur), torch.sqrt((s_new ** 2 * (1 - frac)).clamp(min=0)))
    return frac * z + (1 - frac) * D + sd_ * torch.randn(z.shape, generator=gen, device=dev)


def window(Zs, S, t, last):
    """Model input for frames last-L+1 .. last (frames > t are empty future frames)."""
    fr = np.arange(last - L_WIN + 1, last + 1)
    ok = (fr >= 0) & (fr <= t)
    sw = np.full((G, L_WIN, N), BIG)
    sw[:, ok] = S[:, fr[ok]]
    zw = torch.zeros(G, M, L_WIN, N, device=dev)
    okt = torch.tensor(ok, device=dev)
    zw[:, :, okt] = Zs[:, :, fr[ok]]
    hw = HRS[:, t:t + 1] + torch.tensor(6.0 * (fr - t), device=dev, dtype=torch.float32)[None]
    return fr, sw, zw, hw


@torch.no_grad()
def ensemble_clock(Zs, S, t, lo, which, gen):
    """P^f, P^s (G, nf, N) for live frames lo..t from a lookahead draw of the prior."""
    Hl = min(H, cfg["nfut"])
    fr, sw, zw, hw = window(Zs, S, t, t + Hl)
    s = torch.tensor(sw, device=dev, dtype=torch.float32)
    z = zw
    for g in LOOK_GRID:
        s_new = torch.where(s > g, torch.full_like(s, g), s)
        if not torch.any(s_new < s):
            continue
        D = denoise(z, s, hw)
        z = ancestral(z, s[:, None], s_new[:, None], D, gen)
        s = s_new
    A = (z - z.mean(1, keepdim=True)) / np.sqrt(M - 1)            # (G, M, L, N)
    live = A[:, :, (lo - fr[0]):(t - fr[0] + 1)]                   # (G, M, nf, N)
    fut = A[:, :, L_WIN - Hl:]                                     # (G, M, Hl, N)
    Pf = (live ** 2).sum(1)
    if which == "ens_oracle":
        p = MASK[:, t + 1:t + 1 + Hl].astype(np.float32)
    else:
        p = PEXP[:, t + 1:t + 1 + Hl].astype(np.float32)
    pp = np.zeros((G, Hl, N), np.float32)
    pp[:, :p.shape[1]] = p
    prec = torch.tensor(pp, device=dev) / R_OBS ** 2               # (G, Hl, N)
    if EST == "cv":
        return Pf.double().cpu().numpy(), cv_posterior(live, fut, prec, lo, t, Hl).double().cpu().numpy()
    if TLOC <= 0:
        Ao = (fut * prec[:, None].sqrt()).permute(0, 2, 3, 1).reshape(G, Hl * N, M)   # (G, O, M)
        W = WLOC.repeat(1, Hl)                                          # (N, O)
        # K[g, j] = I + sum_o W[j, o] a_o a_o^T
        K = torch.einsum("jo,gom,gon->gjmn", W, Ao, Ao) + torch.eye(M, device=dev)
        Kinv = torch.linalg.inv(K)                                      # (G, N, M, M)
        al = live.permute(0, 2, 3, 1)                                   # (G, nf, N, M)
        Ps = torch.einsum("gfjm,gjmn,gfjn->gfj", al, Kinv, al)
    else:
        # the reading at frame u enters the analysis of live frame f with weight
        # exp(-((u - f) / TLOC)^2 / 2) on top of the spatial taper (time localisation)
        Ao = (fut * prec[:, None].sqrt()).permute(0, 2, 3, 1)           # (G, Hl, N, M)
        fi = torch.arange(lo, t + 1, device=dev, dtype=torch.float32)
        ui = torch.arange(t + 1, t + 1 + Hl, device=dev, dtype=torch.float32)
        Wt = torch.exp(-0.5 * ((ui[None] - fi[:, None]) / TLOC) ** 2)  # (nf, Hl)
        C = torch.einsum("guom,guon->guomn", Ao, Ao)                    # (G, Hl, N, M, M)
        C = torch.einsum("jo,guomn->gujmn", WLOC, C)                    # spatially tapered, per u
        K = torch.einsum("fu,gujmn->gfjmn", Wt, C) + torch.eye(M, device=dev)
        al = live.permute(0, 2, 3, 1)                                   # (G, nf, N, M)
        Ps = torch.einsum("gfjm,gfjmn,gfjn->gfj", al, torch.linalg.inv(K), al)
    return Pf.double().cpu().numpy(), Ps.double().cpu().numpy()


def _halves(X, idx):
    """Recentred, (m-1)-normalised anomalies of the members in idx (member axis 1)."""
    Y = X[:, idx]
    return (Y - Y.mean(1, keepdim=True)) / np.sqrt(len(idx) - 1)


def cv_posterior(live, fut, prec, lo, t, Hl):
    """Cross-validated ensemble estimate of the smoothed variance P^s (G, nf, N).

    The ensemble is split in halves. The localised ensemble-space Kalman update for each
    live cell is estimated on one half and its posterior variance is measured on the other
    half (readings = that half's future values plus unit whitened noise), then the halves
    swap. Spurious sample correlations then shrink the apparent gain instead of inflating
    it, so no time localisation is needed (TLOC may still be applied on top)."""
    Gn, Mn = live.shape[:2]
    nf = live.shape[2]
    perm = torch.arange(Mn, device=dev)
    h = [perm[: Mn // 2], perm[Mn // 2:]]
    sc = np.sqrt(Mn - 1)
    Lv, Fu = live * sc, (fut * prec[:, None].sqrt()) * sc                 # undo the M-1 scaling
    fi = torch.arange(lo, t + 1, device=dev, dtype=torch.float32)
    ui = torch.arange(t + 1, t + 1 + Hl, device=dev, dtype=torch.float32)
    Wt = (torch.exp(-0.5 * ((ui[None] - fi[:, None]) / TLOC) ** 2) if TLOC > 0
          else torch.ones(nf, Hl, device=dev))                            # (nf, Hl)
    out = torch.zeros(Gn, nf, N, device=dev)
    for a, b in ((0, 1), (1, 0)):
        a1, a2 = _halves(Lv, h[a]), _halves(Lv, h[b])                     # (G, m, nf, N)
        B1, B2 = _halves(Fu, h[a]), _halves(Fu, h[b])                     # (G, m, Hl, N)
        m = a1.shape[1]
        eye = torch.eye(m, device=dev)
        for f in range(nf):
            Wf = WLOC[:, None, :] * Wt[f][None, :, None]                  # (N, Hl, N)
            K1 = torch.einsum("jun,gmun,gkun->gjmk", Wf, B1, B1) + eye    # (G, N, m, m)
            X12 = torch.einsum("jun,gmun,gkun->gjmk", Wf, B1, B2)
            Q11 = torch.einsum("jun,gmun,gkun->gjmk", Wf ** 2, B1, B1)
            v = torch.linalg.solve(K1, a1[:, :, f].permute(0, 2, 1).unsqueeze(-1)).squeeze(-1)   # (G, N, m)
            pred = torch.einsum("gjm,gjmk->gjk", v, X12)                  # (G, N, m)
            res = a2[:, :, f].permute(0, 2, 1) - pred
            out[:, f] += 0.5 * ((res ** 2).sum(-1) + torch.einsum("gjm,gjmk,gjk->gj", v, Q11, v))
    return out


def run(rule, kw, seed):
    gen = torch.Generator(device=dev).manual_seed(seed)
    Zs = torch.zeros(G, M, T, N, device=dev)
    S = np.full((G, T, N), BIG)
    cell_lat = np.full((G, T, N), np.nan)
    ccost = np.zeros((G, T))
    clock = kw.get("clock", "oracle")
    need_clock = rule == "adaptive" and kw["eps"] > 0
    calls, t_start = 0, time.time()
    for t in range(T):
        if t % 50 == 0 and t:
            print(f"  t {t} calls {calls} {time.time() - t_start:.0f}s", flush=True)
        o = MASK[:, t]
        S[:, t] = np.where(o, R_FUSED, BIG)
        Zs[:, :, t] = torch.tensor(np.where(o, Y[:, t], 0.0), device=dev, dtype=torch.float32)[:, None]
        lo = max(0, t - NLIVE + 1)
        assert np.all(S[:, :lo] == 0), "a frame outside the live window is not committed"
        ages = t - np.arange(lo, t + 1)
        s0 = S[:, lo:t + 1].copy()
        PFt = PSt = None
        if need_clock:
            if clock.startswith("ens"):
                Pf, Ps = ensemble_clock(Zs, S, t, lo, clock, gen)
                PFt = np.full((G, NLIVE, N), np.nan); PSt = np.full((G, NLIVE, N), np.nan)
                PFt[:, ages] = Pf; PSt[:, ages] = Ps
            else:
                PFt, PSt = CLK[clock][0][:, t].astype(np.float64), CLK[clock][1][:, t].astype(np.float64)
        tgt = frame_targets(rule, kw, s0, ages, PFt, PSt)
        ccost[:, t] = levels_crossed(s0, tgt).sum((1, 2)) / N
        while np.any(S[:, lo:t + 1] > tgt):
            s_cur = S[:, lo:t + 1]
            s_new = np.where(s_cur > tgt, next_level(s_cur, tgt), s_cur)
            fr, sw, zw, hw = window(Zs, S, t, t)
            D = denoise(zw, sw, hw)[:, :, (lo - fr[0]):]
            sc = torch.tensor(s_cur, device=dev, dtype=torch.float32)[:, None]
            sn = torch.tensor(s_new, device=dev, dtype=torch.float32)[:, None]
            Zs[:, :, lo:t + 1] = ancestral(Zs[:, :, lo:t + 1], sc, sn, D, gen)
            S[:, lo:t + 1] = s_new
            calls += 1
        newly = (tgt == 0) & (s0 > 0)
        for k in range(t - lo + 1):
            cell_lat[:, lo + k][newly[:, k]] = ages[k]
    return Zs.cpu().numpy(), cell_lat, ccost, calls


def diff_configs(which):
    """Lag and wait-then-descend schedules, plus clocks from the diffusion ensemble.
    'kclock': diagnostic only -- the same diffusion sampler driven by the linear Kalman
    clock variances (clocks.npz), to separate clock-estimate quality from the sampler."""
    if which == "gate":
        return [(f"gate_b4_{clk}", "adaptive", dict(eps=e, budget=4, Wmax=16, clock=clk, gate=True), e)
                for clk in ("ens_oracle", "ens_expected") for e in (0.003, 0.01, 0.03, 0.1, 0.3)]
    if which == "kclock":
        return [cf for cf in configs("main") if cf[0] in ("adaptive_b4", "adaptive_b4_exp")]
    out = [cf for cf in configs(which) if cf[0] in ("lag", "deadline_b4", "deadline_b3")]
    B = 3 if which == "b3" else 4
    eps = (0.001, 0.003, 0.01, 0.03, 0.1) if which == "tloc" else (0.01, 0.03, 0.1, 0.3, 1.0)
    for clk in ("ens_oracle", "ens_expected"):
        out += [(f"adaptive_b{B}_{clk}", "adaptive", dict(eps=e, budget=B, Wmax=16, clock=clk), e)
                for e in eps]
    return out


if __name__ == "__main__":
    ev = slice(BURN, T - TAIL)
    out_fn = f"results_diff_{TAG}.json"
    allres = json.load(open(out_fn)) if os.path.exists(out_fn) else []
    done = {(r["method"], r["param"]) for r in allres}
    for ci, (name, rule, kw, param) in enumerate(diff_configs(WHICH)):
        if (ONLY and name not in ONLY and f"{name}={param}" not in ONLY) or (name, param) in done:
            continue
        t0 = time.time()
        ens, clat, ccost, calls = run(rule, kw, seed=1000 + ci)
        sec = time.time() - t0
        for g, gname in enumerate(groups):
            pattern, seg = gname.split("/")
            e = ens[g].transpose(1, 2, 0)                       # (T, N, M)
            mean = e.mean(-1)
            x = X[g]
            allres.append(dict(method=name, param=param, pattern=pattern, seg=int(seg),
                               rmse_K=float(np.sqrt(np.mean(((mean[ev] - x[ev]) * std) ** 2))),
                               rmse=float(np.sqrt(np.mean((mean[ev] - x[ev]) ** 2))),
                               crps_K=crps_ens(e[ev] * std[None, :, None], x[ev] * std[None, :]),
                               spread_K=float(np.sqrt(np.mean((e[ev].std(-1) * std) ** 2))),
                               cell_latency=float(np.nanmean(clat[g][ev])),
                               cell_latency_max=float(np.nanmax(clat[g][ev])),
                               cell_cost=float(np.mean(ccost[g][ev])), calls=calls,
                               lat_map=np.nanmean(clat[g][ev], 0).round(3).tolist(),
                               mse_map_K=np.mean(((mean[ev] - x[ev]) * std) ** 2, 0).round(5).tolist(),
                               seconds=round(sec, 1)))
        rows = [r for r in allres if r["method"] == name and r["param"] == param]
        by = {}
        for r in rows:
            by.setdefault(r["pattern"], []).append(r["rmse_K"])
        print(name, param, "calls", calls, "%.0fs" % sec, " ".join(f"{p} {np.mean(v):.3f}" for p, v in by.items()),
              "lat %.2fh" % (6 * np.mean([r["cell_latency"] for r in rows])), flush=True)
        json.dump(allres, open(out_fn, "w"))
    print("wrote", out_fn, len(allres), "rows")
