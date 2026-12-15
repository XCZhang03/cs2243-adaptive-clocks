"""Train the per-cell-noise space-time denoiser on ERA5 anomalies (1979-2018).

Noise maps mirror what the streaming sampler produces: committed context frames
(sigma = 0), up to 16 live frames whose levels fall with age (frame clocks, with
per-cell, spatially smooth or land/sea jitter for adaptive clocks), cells already
committed early, empty newest frames (sigma = BIG), and sensor cells fused at the
reading noise r (station-like scatter or satellite-like longitude bands).
Usage: python train.py <steps> [batch]
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.environ.get("ADC_CODE", os.path.dirname(os.path.abspath(__file__))))
from common import DATA, R_OBS  # noqa: E402
from model import Denoiser, NX, NY, SIG_EMPTY  # noqa: E402

L_WIN = int(os.environ.get("ADC_LWIN", 24))     # window length (frames)
NFUT = int(os.environ.get("ADC_NFUT", 0))       # up to this many empty future frames (lookahead clock)

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 128
NL, N, BIG = 16, NX * NY, 1e4
dev = "cuda"
torch.manual_seed(0)

d = np.load(DATA)
idx = d["idx"]
Z = torch.tensor(d["Z"], device=dev)
HRS = torch.tensor(6.0 * idx, device=dev, dtype=torch.float64)
tr_end = int(np.searchsorted(idx, d["i_val"]))
va_end = int(np.searchsorted(idx, d["i_test"]))
LON = torch.arange(NX, device=dev).repeat_interleave(NY).float()      # cell -> lon index
LAND = torch.as_tensor(d["land"].reshape(-1) > 0.5, device=dev).float()
GRID_T = torch.tensor(np.concatenate([np.geomspace(10.0, 0.01, 15), [0.0]]), device=dev, dtype=torch.float32)
WAIT_MAPS = bool(int(os.environ.get("ADC_WAIT_MAPS", "0")))
INIT = os.environ.get("ADC_INIT")
LR = float(os.environ.get("ADC_LR", 3e-4))


def windows(lo, hi, B):
    t0 = torch.randint(lo, hi - L_WIN, (B,), device=dev)
    ii = t0[:, None] + torch.arange(L_WIN, device=dev)[None]
    return Z[ii], (HRS[ii] % (24 * 365.2425 * 400)).float()


def logu(shape, lo=2e-3, hi=30.0):
    return torch.exp(torch.empty(shape, device=dev).uniform_(math.log(lo), math.log(hi)))


def smooth_field(B, L, scale):
    f = torch.randn(B * L, 1, 4, 2, device=dev)
    f = Fn.interpolate(f, size=(NX, NY), mode="bilinear", align_corners=True)
    return scale[:, None, None] * f.reshape(B, L, N)


def noise_maps(B):
    L = L_WIN
    fi = torch.arange(L, device=dev)[None]
    n_fut = torch.where(torch.rand(B, device=dev) < 0.5, torch.randint(0, NFUT + 1, (B,), device=dev),
                        torch.zeros(B, dtype=torch.long, device=dev))
    n_live = torch.randint(1, NL + 1, (B,), device=dev) + n_fut
    live = fi >= (L - n_live)[:, None]                                 # (B, L)
    kind = torch.rand(B, device=dev)
    # (a) i.i.d. per-cell levels with some early commits and empty cells
    sa = logu((B, L, N))
    u = torch.rand(B, L, N, device=dev)
    sa = torch.where(u < 0.1, torch.zeros_like(sa), torch.where(u > 0.9, torch.full_like(sa, BIG), sa))
    # (b) frame clocks: older frames lower; the newest 0-2 frames may be empty
    lv = torch.sort(logu((B, L)), 1).values
    k_empty = torch.randint(0, 3, (B,), device=dev)
    lv = torch.where(fi >= (L - k_empty)[:, None], torch.full_like(lv, BIG), lv)
    jt = torch.rand(B, device=dev)
    jit = torch.ones(B, L, N, device=dev)
    iid = jt < 0.3
    jit[iid] = torch.exp(0.8 * torch.randn(int(iid.sum()), L, N, device=dev))
    sm = (jt >= 0.3) & (jt < 0.6)
    jit[sm] = torch.exp(smooth_field(int(sm.sum()), L, torch.empty(int(sm.sum()), device=dev).uniform_(0.3, 1.5)))
    ls = (jt >= 0.6) & (jt < 0.8)
    land = torch.as_tensor(d["land"] > 0.5, device=dev).float()
    jit[ls] = torch.exp(torch.randn(int(ls.sum()), 1, 1, device=dev) * 1.2 * land[None, None])
    sb = torch.where(lv[..., None] >= BIG, torch.full_like(jit, BIG), lv[..., None] * jit)
    early = (torch.rand(B, 1, 1, device=dev) < 0.3) & (sb < logu((B, 1, 1), 1e-2, 3.0))
    sb = torch.where(early, torch.zeros_like(sb), sb)
    s = torch.where((kind < 0.25)[:, None, None], sa, sb)
    if WAIT_MAPS:
        # (c) wait-then-descend / gated-clock maps: each cell holds at full noise for its own
        # number of frames w, then descends B grid levels per frame (as the sampler does)
        age = ((L - 1 - n_fut)[:, None] - fi).float()[..., None]             # (B, L, 1)
        base = torch.randint(0, NL + 1, (B, 1, 1), device=dev).float()
        spread = torch.empty(B, device=dev).uniform_(0.0, NL / 3)
        w = (base + smooth_field(B, 1, spread)).round().clamp(0, NL)          # (B, 1, N)
        lsel = torch.rand(B, device=dev) < 0.3                                # land/sea split waits
        w = torch.where(lsel[:, None, None], (base + spread[:, None, None] * (2 * LAND - 1)).round().clamp(0, NL), w)
        Bst = torch.randint(3, 6, (B, 1, 1), device=dev).float()
        k = ((age - w + 1) * Bst).clamp(min=0)
        sc = GRID_T[k.long().clamp(max=15)] * torch.exp(0.2 * torch.randn(B, L, N, device=dev))
        sc = torch.where(age < w, torch.full_like(sc, BIG), torch.where(k >= 15, torch.zeros_like(sc), sc))
        s = torch.where(((kind >= 0.25) & (kind < 0.55))[:, None, None], sc, s)
    # sensors: station-like scatter and/or satellite-like longitude bands
    dens = torch.empty(B, 1, 1, device=dev).uniform_(0.0, 0.6)
    sens = torch.rand(B, L, N, device=dev) < dens
    band = torch.rand(B, 1, 1, device=dev) < 0.5
    c = torch.empty(B, L, 1, device=dev).uniform_(-3, NX + 3)
    w = torch.empty(B, L, 1, device=dev).uniform_(1, 7)
    inb = ((LON[None, None] - c).abs() < w / 2) & (torch.rand(B, L, N, device=dev) < 0.5) & band
    sens = sens | inb
    fused = 1 / torch.sqrt(1 / s.clamp(min=1e-6) ** 2 + 1 / R_OBS ** 2)
    s = torch.where(sens & (s > 0), fused, s)
    s = torch.where(live[..., None], s, torch.zeros_like(s))            # context is committed
    # start of a run: frames before t = 0 do not exist
    pre = (torch.rand(B, device=dev) < 0.1)[:, None] & (fi < torch.randint(1, L, (B,), device=dev)[:, None]) & ~live
    s = torch.where(pre[..., None], torch.full_like(s, BIG), s)
    fut = fi >= (L - n_fut)[:, None]                                   # empty future frames
    s = torch.where(fut[..., None], torch.full_like(s, BIG), s)
    return s


def loss_fn(model, x, s, hrs):
    z = x + torch.where(s >= SIG_EMPTY, torch.zeros_like(s), s) * torch.randn_like(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        D = model(z, s, hrs)
    sc = s.clamp(max=SIG_EMPTY)
    w = torch.where(s >= SIG_EMPTY, torch.ones_like(s), (sc ** 2 + 1) / sc.clamp(min=1e-6) ** 2)
    m = (s > 0).float()
    return (m * w.clamp(max=1e4) * (D - x) ** 2).sum() / m.sum()


@torch.no_grad()
def evaluate(model):
    g = torch.Generator(device=dev).manual_seed(123)
    out = {}
    t0 = torch.arange(tr_end, va_end - L_WIN, 7, device=dev)[:512]
    ii = t0[:, None] + torch.arange(L_WIN, device=dev)[None]
    x, hrs = Z[ii], (HRS[ii] % (24 * 365.2425 * 400)).float()
    for k in (1, 2, 4):           # forecast k steps ahead from committed truth (no readings)
        s = torch.zeros_like(x); s[:, -k:] = BIG
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(x, s, hrs)
        out[f"fc{k}"] = float(((D[:, -k:] - x[:, -k:]) ** 2).mean().sqrt())
    for lvl in (0.1, 0.5, 2.0):   # denoise a whole live block at one level
        s = torch.zeros_like(x); s[:, -8:] = lvl
        z = x + s * torch.randn(x.shape, generator=g, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(z, s, hrs)
        out[f"dn{lvl}"] = float(((D[:, -8:] - x[:, -8:]) ** 2).mean().sqrt())
    return out


CFG = dict(L=L_WIN, nfut=NFUT, c=96, depth=12)

if __name__ == "__main__":
    model = Denoiser(land=d["land"] > 0.5, lats=d["lats"]).to(dev)
    ema = Denoiser(land=d["land"] > 0.5, lats=d["lats"]).to(dev)
    if INIT:
        model.load_state_dict(torch.load(INIT, map_location=dev)["model"])
        print("init from", INIT, flush=True)
    ema.load_state_dict(model.state_dict()); ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.03)
    print("params", sum(p.numel() for p in model.parameters()), "train frames", tr_end, flush=True)
    log, t0 = [], time.time()
    for it in range(STEPS):
        x, hrs = windows(0, tr_end, BATCH)
        loss = loss_fn(model, x, noise_maps(BATCH), hrs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            dec = min(0.9995, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        if it % 2000 == 0 or it == STEPS - 1:
            xv, hv = windows(tr_end, va_end, BATCH)
            with torch.no_grad():
                vl = float(loss_fn(ema, xv, noise_maps(BATCH), hv))
            ev = evaluate(ema)
            rec = dict(it=it, loss=float(loss), val_loss=vl, t=round(time.time() - t0), **ev)
            log.append(rec)
            print(json.dumps(rec), flush=True)
            torch.save(dict(ema=ema.state_dict(), model=model.state_dict(), it=it, cfg=CFG), "denoiser_ckpt.pt")
    torch.save(dict(ema=ema.state_dict(), cfg=CFG), "denoiser_ema.pt")
    json.dump(log, open("train_log.json", "w"), indent=1)
    print("saved denoiser_ema.pt", flush=True)
