"""Generic pieces shared by the gridded test beds: training noise maps, the training
loop, clock rules and the batched streaming sampler with the ensemble clock.

A task module provides (see adc/tasks/*.py):
  name, H, W, L (window), NLIVE (max live frames), NFUT (max empty future frames),
  R_OBS (reading noise, standardised units), periodic (bool), n_frame, n_static,
  unet kwargs `net`, static (n_static, H, W) array or None,
  train_windows(B, rng) -> x (B, L, H, W), frame (B, n_frame, L)   [torch, on device]
  val_windows(B)        -> same, fixed
  obs_masks(B, L) -> bool (B, L, H, W) sensor masks that look like the task's observing system
"""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as Fn

from .unet import UNet, SIG_EMPTY

BIG = 1e4
S_LEVELS, SIG_MAX = 16, 10.0
GRID = np.concatenate([np.geomspace(SIG_MAX, 0.01, S_LEVELS - 1), [0.0]])


# ----------------------------------------------------------------------------- training
def logu(shape, dev, lo=2e-3, hi=30.0):
    return torch.exp(torch.empty(shape, device=dev).uniform_(math.log(lo), math.log(hi)))


def smooth_field(B, L, H, W, dev, scale):
    f = torch.randn(B * L, 1, max(2, H // 16), max(2, W // 16), device=dev)
    f = Fn.interpolate(f, size=(H, W), mode="bilinear", align_corners=True).reshape(B, L, H, W)
    return scale[:, None, None, None] * f


WAIT_MAPS = bool(int(os.environ.get("ADC_WAIT_MAPS", "1")))


def noise_maps(task, B, dev, H=None, W=None):
    """Per-cell noise levels that mirror the streaming sampler (see era5_diffusion/train.py)."""
    L, NL = task.L, task.NLIVE
    H, W = H or task.H, W or task.W
    fi = torch.arange(L, device=dev)[None]
    n_fut = torch.where(torch.rand(B, device=dev) < 0.5, torch.randint(0, task.NFUT + 1, (B,), device=dev),
                        torch.zeros(B, dtype=torch.long, device=dev))
    n_live = torch.randint(1, NL + 1, (B,), device=dev) + n_fut
    live = fi >= (L - n_live)[:, None]
    kind = torch.rand(B, device=dev)
    sa = logu((B, L, H, W), dev)
    u = torch.rand(B, L, H, W, device=dev)
    sa = torch.where(u < 0.1, torch.zeros_like(sa), torch.where(u > 0.9, torch.full_like(sa, BIG), sa))
    lv = torch.sort(logu((B, L), dev), 1).values
    k_empty = torch.randint(0, 3, (B,), device=dev)
    lv = torch.where(fi >= (L - k_empty)[:, None], torch.full_like(lv, BIG), lv)
    jt = torch.rand(B, device=dev)
    jit = torch.ones(B, L, H, W, device=dev)
    iid = jt < 0.3
    jit[iid] = torch.exp(0.8 * torch.randn(int(iid.sum()), L, H, W, device=dev))
    sm = (jt >= 0.3) & (jt < 0.75)
    ns = int(sm.sum())
    jit[sm] = torch.exp(smooth_field(ns, L, H, W, dev, torch.empty(ns, device=dev).uniform_(0.3, 1.5)))
    sb = torch.where(lv[..., None, None] >= BIG, torch.full_like(jit, BIG), lv[..., None, None] * jit)
    early = (torch.rand(B, 1, 1, 1, device=dev) < 0.3) & (sb < logu((B, 1, 1, 1), dev, 1e-2, 3.0))
    sb = torch.where(early, torch.zeros_like(sb), sb)
    s = torch.where((kind < 0.25)[:, None, None, None], sa, sb)
    if WAIT_MAPS:
        # (c) wait-then-descend / gated-clock maps: each cell holds at full noise for its own
        # number of frames w, then descends B grid levels per frame (as the sampler does)
        live_end = (L - 1 - n_fut)[:, None, None, None]
        age = (live_end - fi[..., None, None]).float()                       # (B, L, 1, 1)
        base = torch.randint(0, NL + 1, (B, 1, 1, 1), device=dev).float()
        spread = torch.empty(B, device=dev).uniform_(0.0, NL / 3)
        w = (base + smooth_field(B, 1, H, W, dev, spread)).round().clamp(0, NL)   # (B, 1, H, W)
        Bst = torch.randint(3, 6, (B, 1, 1, 1), device=dev).float()
        k = ((age - w + 1) * Bst).clamp(min=0)
        grid = torch.tensor(GRID, device=dev, dtype=torch.float32)
        sc = grid[k.long().clamp(max=S_LEVELS - 1)] * torch.exp(0.2 * torch.randn(B, L, H, W, device=dev))
        sc = torch.where(age < w, torch.full_like(sc, BIG), torch.where(k >= S_LEVELS - 1, torch.zeros_like(sc), sc))
        s = torch.where(((kind >= 0.25) & (kind < 0.55))[:, None, None, None], sc, s)
    sens = task.obs_masks(B, L, H, W) if getattr(task, "obs_masks_hw", False) else task.obs_masks(B, L)
    fused = 1 / torch.sqrt(1 / s.clamp(min=1e-6) ** 2 + 1 / task.R_OBS ** 2)
    s = torch.where(sens & (s > 0), fused, s)
    s = torch.where(live[..., None, None], s, torch.zeros_like(s))
    pre = (torch.rand(B, device=dev) < 0.1)[:, None] & (fi < torch.randint(1, L, (B,), device=dev)[:, None]) & ~live
    s = torch.where(pre[..., None, None], torch.full_like(s, BIG), s)
    fut = fi >= (L - n_fut)[:, None]
    return torch.where(fut[..., None, None], torch.full_like(s, BIG), s)


def loss_fn(model, x, s, frame, static):
    z = x + torch.where(s >= SIG_EMPTY, torch.zeros_like(s), s) * torch.randn_like(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        D = model(z, s, frame, static)
    sc = s.clamp(max=SIG_EMPTY)
    w = torch.where(s >= SIG_EMPTY, torch.ones_like(s), (sc ** 2 + 1) / sc.clamp(min=1e-6) ** 2)
    m = (s > 0).float()
    return (m * w.clamp(max=1e4) * (D - x) ** 2).sum() / m.sum()


@torch.no_grad()
def val_metrics(task, model, static, dev):
    w = task.val_windows(getattr(task, "VAL_B", 64))
    x, frame = w[0], w[1]
    if len(w) > 2:
        static = w[2]
    out = {}
    g = torch.Generator(device=dev).manual_seed(0)
    for k in (1, 2, 4):
        s = torch.zeros_like(x); s[:, -k:] = BIG
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(x, s, frame, static)
        out[f"fc{k}"] = float(((D[:, -k:] - x[:, -k:]) ** 2).mean().sqrt())
    for lvl in (0.1, 0.5, 2.0):
        s = torch.zeros_like(x); s[:, -8:] = lvl
        z = x + s * torch.randn(x.shape, generator=g, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(z, s, frame, static)
        out[f"dn{lvl}"] = float(((D[:, -8:] - x[:, -8:]) ** 2).mean().sqrt())
    return out


def train(task, steps, batch, out_prefix, lr=3e-4, log=print, init=None):
    """init: optional checkpoint (with 'model' and 'ema') to fine-tune from."""
    dev = "cuda"
    model = UNet(n_static=task.n_static, n_frame=task.n_frame, **task.net).to(dev)
    ema = UNet(n_static=task.n_static, n_frame=task.n_frame, **task.net).to(dev)
    if init:
        sd = torch.load(init, map_location=dev)
        model.load_state_dict(sd.get("model", sd["ema"]))
        log(f"init from {init} (it {sd.get('it')})")
    ema.load_state_dict(model.state_dict()); ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    static = None if task.static is None else torch.as_tensor(task.static, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.03)
    cfg = dict(task=task.name, net=task.net, L=task.L, NLIVE=task.NLIVE, NFUT=task.NFUT)
    log(f"params {sum(p.numel() for p in model.parameters())}")
    rng = np.random.default_rng(0)
    t0, hist = time.time(), []
    for it in range(steps):
        w = task.train_windows(batch, rng)
        x, frame = w[0], w[1]
        st = w[2] if len(w) > 2 else static
        loss = loss_fn(model, x, noise_maps(task, batch, dev, x.shape[-2], x.shape[-1]), frame, st)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            dec = min(0.9995, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        if it % 2000 == 0 or it == steps - 1:
            rec = dict(it=it, loss=float(loss), t=round(time.time() - t0), **val_metrics(task, ema, static, dev))
            hist.append(rec); log(rec)
            torch.save(dict(ema=ema.state_dict(), model=model.state_dict(), it=it, cfg=cfg), f"{out_prefix}_ckpt.pt")
    torch.save(dict(ema=ema.state_dict(), cfg=cfg), f"{out_prefix}_ema.pt")
    return hist


# ----------------------------------------------------------------------------- clock rules
def sigma_star(Pf, Ps, eps):
    if eps == 0:
        return np.full(np.shape(Pf), BIG)
    e = np.exp(2 * eps)
    return np.sqrt(np.maximum(0.0, (Pf - e * Ps) / (e - 1)))


def frame_targets(rule, kw, s, ages, PFt=None, PSt=None):
    """Targets for live frames; identical to tier1/lg.run_sampler. s (G, nf, ...)."""
    S = S_LEVELS
    tgt = s.copy()
    for k, age in enumerate(ages):
        sk = s[:, k]
        if rule == "lag":
            L = kw["lag"]
            frac = (age + 1) / (L + 1)
            i = min(S - 1, int(np.ceil(frac * (S - 1) - 1e-9)))
            tgt[:, k] = np.minimum(sk, 0.0 if frac >= 1 else GRID[i])
        else:
            Wmax, B = kw["Wmax"], kw.get("budget")
            if age >= Wmax - 1:
                ss = 0.0
            elif kw["eps"] == 0:
                ss = BIG          # clocks off: only the deadline moves cells
            elif kw.get("gate"):
                # gated clock: hold a cell at full noise while its expected information
                # gain from future readings exceeds eps, then descend (budget-limited)
                gain = 0.5 * np.log(np.maximum(PFt[:, k], 1e-12) / np.maximum(PSt[:, k], 1e-12))
                ss = np.where(gain > kw["eps"], BIG, 0.0)
            else:
                ss = sigma_star(PFt[:, k], PSt[:, k], kw["eps"])
            tk = np.minimum(sk, ss)
            if B is not None and age < Wmax - 1:
                n_ge = np.sum(GRID >= sk[..., None], -1)
                floor = GRID[np.minimum(n_ge + B - 1, S - 1)]
                cap = GRID[max(0, (S - 1) - B * (Wmax - 1 - age))]
                tk = np.minimum(np.minimum(np.maximum(tk, floor), cap), sk)
            tgt[:, k] = tk
    return tgt


def levels_crossed(a, b):
    return np.sum((GRID < a[..., None]) & (GRID >= b[..., None]), -1)


def next_level(s, tgt):
    lower = np.where(GRID < s[..., None], GRID, -1.0).max(-1)
    return np.maximum(lower, tgt)


def default_configs(budget=4, deadlines=(2, 3, 4, 5, 6, 7, 8, 10, 15), lags=(0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 15),
                    eps=(0.001, 0.003, 0.01, 0.03, 0.1), clocks=("ens_oracle", "ens_expected"), wmax=16,
                    gate_eps=(0.003, 0.01, 0.03, 0.1, 0.3)):
    # budget-ablation overrides (env): ADC_BUDGET, ADC_DEADLINES="2,3,...", ADC_GATE_EPS="0.01,..."
    budget = int(os.environ.get("ADC_BUDGET", budget))
    if os.environ.get("ADC_DEADLINES"):
        deadlines = tuple(int(v) for v in os.environ["ADC_DEADLINES"].split(","))
    if os.environ.get("ADC_GATE_EPS"):
        gate_eps = tuple(float(v) for v in os.environ["ADC_GATE_EPS"].split(","))
    out = [("lag", "lag", dict(lag=L), L) for L in lags]
    out += [(f"deadline_b{budget}", "adaptive", dict(eps=0.0, budget=budget, Wmax=D + 1), D) for D in deadlines]
    for clk in clocks:
        out += [(f"adaptive_b{budget}_{clk}", "adaptive", dict(eps=e, budget=budget, Wmax=wmax, clock=clk), e)
                for e in eps]
        out += [(f"gate_b{budget}_{clk}", "adaptive", dict(eps=e, budget=budget, Wmax=wmax, clock=clk, gate=True), e)
                for e in gate_eps]
    return out


# ----------------------------------------------------------------------------- streaming sampler
class Stream:
    """Batched streaming assimilation for G independent runs (observing systems / periods)
    with M ensemble members each.

    X, Y, MASK, PEXP: (G, T, H, W) numpy; FRAME: (G, n_frame, T + horizon) numpy
    (per-frame features, including future frames); static: (n_static, H, W) or None.
    `loc` = Gaussian localisation length in coarse cells; `pool` = coarse factor for the clock.
    """

    def __init__(self, model, cfg, X, Y, MASK, PEXP, FRAME, static, r_obs, M=32, chunk=64,
                 pool=1, loc=4.0, periodic=False, look_grid=(10.0, 3.0, 1.0, 0.3, 0.1, 0.0), nlive=16,
                 tloc=None):
        self.dev = "cuda"
        self.model, self.cfg = model, cfg
        self.X, self.Y, self.MASK, self.PEXP = X, Y, MASK, PEXP
        self.G, self.T, self.H, self.W = X.shape
        self.FRAME = torch.as_tensor(FRAME, device=self.dev, dtype=torch.float32) if FRAME is not None else None
        self.static = None if static is None else torch.as_tensor(static, device=self.dev, dtype=torch.float32)
        self.r, self.M, self.chunk = r_obs, M, chunk
        self.pool, self.loc, self.periodic = pool, loc, periodic
        # Gaussian time localisation (steps) between a future reading and a live frame; 0 = off
        self.tloc = float(os.environ.get("ADC_TLOC", 1.0)) if tloc is None else tloc
        self.clock_every = int(os.environ.get("ADC_CLOCK_EVERY", 1))     # refresh the clock every k steps
        self.rb_on = bool(int(os.environ.get("ADC_RB", "1")))              # Rao-Blackwellised point estimate
        # "reset": live frames hold readings only, committed older frames stay as context;
        # "keep": committed live cells also stay; "obs": every frame of the window holds its
        # readings only (no sampled context), i.e. the one-shot posterior mean given readings
        self.rb_mode = os.environ.get("ADC_RB_MODE", "reset")
        self.rb_keep = self.rb_mode == "keep"
        self.look_grid, self.NLIVE, self.L = look_grid, nlive, cfg["L"]
        self.r_fused = 1 / np.sqrt(1 / BIG ** 2 + 1 / r_obs ** 2)
        rad = int(math.ceil(3 * loc))
        k = torch.exp(-0.5 * (torch.arange(-rad, rad + 1, device=self.dev, dtype=torch.float32) / loc) ** 2)
        self.kern = k

    @torch.no_grad()
    def denoise(self, z, s, frame):
        """z (G, M, L, H, W) torch; s (G, L, H, W); frame (G, n_frame, L) -> D (G, M, L, H, W)."""
        G, M = self.G, z.shape[1]
        st = torch.as_tensor(s, device=self.dev, dtype=torch.float32)
        st = st[:, None].expand(G, M, *st.shape[1:]).reshape(G * M, *st.shape[1:])
        fr = None if frame is None else frame[:, None].expand(G, M, *frame.shape[1:]).reshape(G * M, *frame.shape[1:])
        zf = z.reshape(G * M, *z.shape[2:])
        out = []
        for i in range(0, G * M, self.chunk):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.model(zf[i:i + self.chunk], st[i:i + self.chunk],
                                      None if fr is None else fr[i:i + self.chunk], self.static))
        return torch.cat(out).reshape(z.shape)

    def ancestral(self, z, s_cur, s_new, D, gen):
        same = s_new == s_cur
        frac = torch.where(same, torch.ones_like(s_cur), s_new ** 2 / s_cur.clamp(min=1e-12) ** 2)
        sd = torch.where(same, torch.zeros_like(s_cur), torch.sqrt((s_new ** 2 * (1 - frac)).clamp(min=0)))
        return frac * z + (1 - frac) * D + sd * torch.randn(z.shape, generator=gen, device=self.dev)

    def window(self, Zs, S, t, last):
        L = self.L
        fr = np.arange(last - L + 1, last + 1)
        ok = (fr >= 0) & (fr <= t)
        sw = np.full((self.G, L, self.H, self.W), BIG)
        sw[:, ok] = S[:, fr[ok]]
        zw = torch.zeros(self.G, self.M, L, self.H, self.W, device=self.dev)
        zw[:, :, torch.tensor(ok, device=self.dev)] = Zs[:, :, fr[ok]]
        frame = None
        if self.FRAME is not None:
            idx = np.clip(fr, 0, self.FRAME.shape[-1] - 1)
            frame = self.FRAME[:, :, idx]
        return fr, sw, zw, frame

    def _smooth(self, P):
        """Separable Gaussian localisation over the last two dims of P (..., h, w)."""
        sh = P.shape
        P = P.reshape(-1, 1, sh[-2], sh[-1])
        k, rad = self.kern, (len(self.kern) - 1) // 2
        mode = "circular" if self.periodic else "constant"
        P = Fn.conv2d(Fn.pad(P, (rad, rad, 0, 0), mode=mode), k.view(1, 1, 1, -1))
        P = Fn.conv2d(Fn.pad(P, (0, 0, rad, rad), mode=mode), k.view(1, 1, -1, 1))
        return P.reshape(sh)

    @torch.no_grad()
    def ensemble_clock(self, Zs, S, t, lo, which, gen):
        """P^f, P^s (G, nf, H, W) for live frames lo..t, from a lookahead draw of the prior."""
        G, M, p = self.G, self.M, self.pool
        Hl = self.cfg["NFUT"]
        fr, sw, zw, frame = self.window(Zs, S, t, t + Hl)
        s = torch.tensor(sw, device=self.dev, dtype=torch.float32)
        z = zw
        for g in self.look_grid:
            s_new = torch.where(s > g, torch.full_like(s, g), s)
            if not torch.any(s_new < s):
                continue
            D = self.denoise(z, s, frame)
            z = self.ancestral(z, s[:, None], s_new[:, None], D, gen)
            s = s_new
        A = (z - z.mean(1, keepdim=True)) / math.sqrt(M - 1)                 # (G, M, L, H, W)
        live = A[:, :, (lo - fr[0]):(t - fr[0] + 1)]
        fut = A[:, :, self.L - Hl:]
        Pf_fine = (live ** 2).sum(1)                                            # (G, nf, H, W)
        src = self.MASK if which == "ens_oracle" else self.PEXP
        pp = np.zeros((G, Hl, self.H, self.W), np.float32)
        pr = src[:, t + 1:t + 1 + Hl].astype(np.float32)
        pp[:, :pr.shape[1]] = pr
        prec = torch.tensor(pp, device=self.dev) / self.r ** 2                  # (G, Hl, H, W)
        if p > 1:   # coarse grid: block means of anomalies, summed precision
            pool = lambda a: Fn.avg_pool2d(a.reshape(-1, 1, self.H, self.W), p).reshape(*a.shape[:-2], self.H // p, self.W // p)
            live_c, fut_c, prec_c = pool(live), pool(fut), pool(prec) * p * p
        else:
            live_c, fut_c, prec_c = live, fut, prec
        al = live_c.permute(0, 2, 3, 4, 1)                                     # (G, nf, y, x, M)
        eye = torch.eye(M, device=self.dev)
        if self.tloc <= 0:
            # P_obs[g, m, n, y, x] = sum_h prec * a_m a_n, then localise and invert per coarse cell
            Pobs = self._smooth(torch.einsum("gmhyx,gnhyx->gmnyx", fut_c * prec_c[:, None], fut_c))
            Kinv = torch.linalg.inv(Pobs.permute(0, 3, 4, 1, 2) + eye)          # (G, y, x, M, M)
            Ps_c = torch.einsum("gfyxm,gyxmn,gfyxn->gfyx", al, Kinv, al)
        else:
            # per future frame h, spatially localised; the reading at frame u = t+1+h enters
            # the analysis of live frame f with weight exp(-((u - f) / tloc)^2 / 2)
            Ph = self._smooth(torch.einsum("gmhyx,gnhyx->ghyxmn", fut_c * prec_c[:, None], fut_c)
                              .permute(0, 1, 4, 5, 2, 3)).permute(0, 1, 4, 5, 2, 3)   # (G, Hl, y, x, M, M)
            fi = torch.arange(lo, t + 1, device=self.dev, dtype=torch.float32)
            ui = torch.arange(t + 1, t + 1 + Hl, device=self.dev, dtype=torch.float32)
            Wt = torch.exp(-0.5 * ((ui[None] - fi[:, None]) / self.tloc) ** 2)   # (nf, Hl)
            Ps_c = torch.empty(al.shape[:-1], device=self.dev)
            for f in range(al.shape[1]):
                K = torch.einsum("h,ghyxmn->gyxmn", Wt[f], Ph) + eye
                Ps_c[:, f] = torch.einsum("gyxm,gyxmn,gyxn->gyx", al[:, f], torch.linalg.inv(K), al[:, f])
        Pf_c = (al ** 2).sum(-1)
        ratio = (Ps_c / Pf_c.clamp(min=1e-12)).clamp(0, 1)
        if p > 1:
            ratio = ratio.repeat_interleave(p, -2).repeat_interleave(p, -1)
        return Pf_fine.double().cpu().numpy(), (ratio * Pf_fine).double().cpu().numpy()

    def run(self, rule, kw, seed, progress=None):
        dev, G, M, T = self.dev, self.G, self.M, self.T
        gen = torch.Generator(device=dev).manual_seed(seed)
        Zs = torch.zeros(G, M, T, self.H, self.W, device=dev)
        S = np.full((G, T, self.H, self.W), BIG)
        cell_lat = np.full((G, T, self.H, self.W), np.nan, np.float32)
        ccost = np.zeros((G, T))
        clock = kw.get("clock")
        need_clock = rule == "adaptive" and kw["eps"] > 0
        calls, look_calls, rb_calls, t0 = 0, 0, 0, time.time()
        last = None
        self.rb = np.zeros((G, T, self.H, self.W), np.float32)
        for t in range(T):
            if progress and t % progress == 0 and t:
                print(f"  t {t} calls {calls} {time.time() - t0:.0f}s", flush=True)
            o = self.MASK[:, t]
            S[:, t] = np.where(o, self.r_fused, BIG)
            Zs[:, :, t] = torch.tensor(np.where(o, self.Y[:, t], 0.0), device=dev, dtype=torch.float32)[:, None]
            lo = max(0, t - self.NLIVE + 1)
            assert np.all(S[:, :lo] == 0), "a frame outside the live window is not committed"
            ages = t - np.arange(lo, t + 1)
            s0 = S[:, lo:t + 1].copy()
            PFt = PSt = None
            if need_clock:
                if t % self.clock_every == 0 or last is None:
                    PFt, PSt = self.ensemble_clock(Zs, S, t, lo, clock, gen)
                    look_calls += len(self.look_grid)
                    last = (PFt, PSt, lo)
                else:
                    # reuse the last clock estimate for frames it covered; frames that
                    # arrived since then are held (infinite gain) until the next refresh
                    pf0, ps0, lo0 = last
                    nf = t - lo + 1
                    PFt = np.ones((G, nf, self.H, self.W)); PSt = np.full((G, nf, self.H, self.W), 1e-9)
                    for k in range(nf):
                        j = lo + k - lo0
                        if 0 <= j < pf0.shape[1]:
                            PFt[:, k], PSt[:, k] = pf0[:, j], ps0[:, j]
            tgt = frame_targets(rule, kw, s0, ages, PFt, PSt)
            ccost[:, t] = levels_crossed(s0, tgt).sum((1, 2, 3)) / (self.H * self.W)
            newly = (tgt == 0) & (s0 > 0)
            if self.rb_on and newly.any():
                # Rao-Blackwellised point estimate for the cells committed at this step: the
                # denoiser's posterior mean given each member's committed cells (kept as clean
                # context) and all readings in the live frames, with every uncommitted cell reset
                # to its reading (or empty), averaged over members
                fr, sw, zw, frame = self.window(Zs, S, t, t)
                k0 = lo - fr[0]
                mk = self.MASK[:, lo:t + 1]
                keep = (s0 == 0) if self.rb_keep else np.zeros_like(s0, bool)
                sw[:, k0:] = np.where(keep, 0.0, np.where(mk, self.r_fused, BIG))
                reset = torch.tensor(np.where(mk, self.Y[:, lo:t + 1], 0.0), device=dev, dtype=torch.float32)[:, None]
                zw[:, :, k0:] = torch.where(torch.tensor(keep, device=dev)[:, None], zw[:, :, k0:], reset)
                if self.rb_mode == "obs":
                    ok = fr >= 0
                    mw = np.zeros((G, len(fr), self.H, self.W), bool)
                    mw[:, ok] = self.MASK[:, fr[ok]]
                    yw = np.zeros(mw.shape, np.float32)
                    yw[:, ok] = self.Y[:, fr[ok]]
                    sw = np.where(mw, self.r_fused, BIG)
                    z1 = torch.tensor(np.where(mw, yw, 0.0), device=dev, dtype=torch.float32)[:, None]
                    Dm = self.denoise(z1, sw, frame)[:, 0, k0:].cpu().numpy()
                else:
                    Dm = self.denoise(zw, sw, frame)[:, :, k0:].mean(1).cpu().numpy()
                self.rb[:, lo:t + 1] = np.where(newly, Dm, self.rb[:, lo:t + 1])
                rb_calls += 1
            while np.any(S[:, lo:t + 1] > tgt):
                s_cur = S[:, lo:t + 1]
                s_new = np.where(s_cur > tgt, next_level(s_cur, tgt), s_cur)
                fr, sw, zw, frame = self.window(Zs, S, t, t)
                D = self.denoise(zw, sw, frame)[:, :, (lo - fr[0]):]
                sc = torch.tensor(s_cur, device=dev, dtype=torch.float32)[:, None]
                sn = torch.tensor(s_new, device=dev, dtype=torch.float32)[:, None]
                Zs[:, :, lo:t + 1] = self.ancestral(Zs[:, :, lo:t + 1], sc, sn, D, gen)
                S[:, lo:t + 1] = s_new
                calls += 1
            for k in range(t - lo + 1):
                cell_lat[:, lo + k][newly[:, k]] = ages[k]
        return Zs, cell_lat, ccost, dict(calls=calls, look_calls=look_calls, rb_calls=rb_calls,
                                         seconds=time.time() - t0)


def crps_ens(ens, truth, axis_m=1):
    """CRPS of an ensemble (members along axis_m) against truth; fair estimator not used."""
    e = np.moveaxis(ens, axis_m, -1)
    a = np.mean(np.abs(e - truth[..., None]), -1)
    es = np.sort(e, -1)
    m = e.shape[-1]
    w = (2 * np.arange(1, m + 1) - m - 1) / (m * m)
    b = np.sum(es * w, -1)          # = 0.5 E|X - X'|
    return float(np.mean(a - b))
