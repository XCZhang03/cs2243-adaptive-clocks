"""Tier 1: exact linear-Gaussian testbed for adaptive diffusion clocks.

State: 1D periodic grid of N cells, x_{t+1} = A x_t + w_t, w ~ N(0, Q).
Sensors read single cells: y = x_i + r * eps.

The "diffusion model" is exact: every cell carries a VE noise level sigma_i,
the noisy state is z = x + sigma * xi, and each sampler step makes one exact
joint Gaussian transition p(z' | z) to lower (per-cell) noise levels. With an
exact denoiser, accuracy depends only on *when* information reached each cell,
which isolates the effect of the clock rule.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_discrete_lyapunov

BIG = 1e4  # stands in for sigma = infinity (cell carries no information)


# ----------------------------------------------------------------------------
# System
# ----------------------------------------------------------------------------
class System:
    def __init__(self, N=64, speed=1, kappa=0.1, damp=0.97, ell=4.0, r=0.1):
        self.N, self.r = N, r
        I = np.eye(N)
        shift = np.roll(I, speed, axis=0)  # advect `speed` cells per step
        lap = np.roll(I, 1, 0) + np.roll(I, -1, 0) - 2 * I
        self.A = damp * shift @ (I + kappa * lap)
        idx = np.arange(N)
        dist = np.abs(idx[:, None] - idx[None, :])
        dist = np.minimum(dist, N - dist)
        Q = np.exp(-0.5 * (dist / ell) ** 2)
        w, V = np.linalg.eigh(Q)  # periodic SE kernel can be slightly indefinite
        Q = (V * np.maximum(w, 1e-4 * w.max())) @ V.T
        Q = 0.5 * (Q + Q.T)
        P = solve_discrete_lyapunov(self.A, Q)
        P = 0.5 * (P + P.T)
        scale = 1.0 / np.mean(np.diag(P))
        self.Q, self.Pinf = Q * scale, P * scale
        self._prior_cache = {}

    def simulate(self, T, rng):
        x = np.zeros((T, self.N))
        x[0] = rng.multivariate_normal(np.zeros(self.N), self.Pinf)
        L = np.linalg.cholesky(self.Q)
        for t in range(1, T):
            x[t] = self.A @ x[t - 1] + L @ rng.standard_normal(self.N)
        return x

    def window_prior(self, W):
        """Covariance of (x_1..x_W) given x_0 (deterministic) and the maps A^k."""
        if W in self._prior_cache:
            return self._prior_cache[W]
        N, A, Q = self.N, self.A, self.Q
        Ak = [np.eye(N)]
        for _ in range(W):
            Ak.append(A @ Ak[-1])
        # marginal covariance of x_k given x_0: S_k = sum_{l<k} A^l Q A^l^T
        S = [np.zeros((N, N))]
        for k in range(1, W + 1):
            S.append(A @ S[-1] @ A.T + Q)
        C = np.zeros((W * N, W * N))
        for j in range(1, W + 1):
            for k in range(j, W + 1):
                blk = Ak[k - j] @ S[j]  # Cov(x_k, x_j) = A^{k-j} S_j
                C[(k - 1) * N:k * N, (j - 1) * N:j * N] = blk
                C[(j - 1) * N:j * N, (k - 1) * N:k * N] = blk.T
        self._prior_cache[W] = (C, Ak[1:])
        return C, Ak[1:]


# ----------------------------------------------------------------------------
# Observation patterns (boolean masks, T x N)
# ----------------------------------------------------------------------------
def make_pattern(name, T, N, rng, base=4):
    m = np.zeros((T, N), bool)
    if name == "P1":  # regular
        for t in range(T):
            m[t, rng.choice(N, base, replace=False)] = True
    elif name.startswith("P2"):  # gaps: 4 steps on, G off
        G = int(name.split("-")[1]) if "-" in name else 4
        for t in range(T):
            if t % (4 + G) < 4:
                m[t, rng.choice(N, base, replace=False)] = True
    elif name == "P3":  # bursts: sparse, dense every 8 steps
        for t in range(T):
            k = base * 4 if t % 8 == 0 else max(1, base // 4)
            m[t, rng.choice(N, k, replace=False)] = True
    elif name == "P4":  # uneven: left half 4x denser
        p = np.where(np.arange(N) < N // 2, 1.6, 0.4) * base / N
        m = rng.random((T, N)) < p[None, :]
    elif name == "P5":  # swath: contiguous block sweeping across the domain
        off = rng.integers(N)
        for t in range(T):
            m[t, (off + 5 * t + np.arange(base)) % N] = True
    else:
        raise ValueError(name)
    return m


# ----------------------------------------------------------------------------
# Exact Kalman references (covariances depend only on the mask)
# ----------------------------------------------------------------------------
def kalman(sys, mask, y=None):
    """Forward filter. Returns predicted/filtered means and covariances."""
    T, N = mask.shape
    r2 = sys.r ** 2
    mp, Pp, mf, Pf = [], [], [], []
    m, P = np.zeros(N), sys.Pinf.copy()
    for t in range(T):
        if t > 0:
            m, P = sys.A @ m, sys.A @ P @ sys.A.T + sys.Q
        mp.append(m); Pp.append(P)
        o = np.where(mask[t])[0]
        if len(o):
            S = P[np.ix_(o, o)] + r2 * np.eye(len(o))
            K = np.linalg.solve(S, P[o, :]).T
            if y is not None:
                m = m + K @ (y[t, o] - m[o])
            P = P - K @ P[o, :]
            P = 0.5 * (P + P.T)
        mf.append(m); Pf.append(P)
    return np.array(mp), np.array(Pp), np.array(mf), np.array(Pf)


def rts_from(sys, mp, Pp, mf, Pf, t_end, t_start):
    """RTS smoothing back from t_end to t_start using data up to t_end.
    Returns dict t -> (mean, cov) for t in [t_start, t_end]."""
    out = {t_end: (mf[t_end], Pf[t_end])}
    ms, Ps = mf[t_end], Pf[t_end]
    for t in range(t_end - 1, t_start - 1, -1):
        G = np.linalg.solve(Pp[t + 1], sys.A @ Pf[t]).T
        ms = mf[t] + G @ (ms - mp[t + 1])
        Ps = Pf[t] + G @ (Ps - Pp[t + 1]) @ G.T
        out[t] = (ms, Ps)
    return out


def clock_variances(sys, mask, H, Wmax):
    """For each step t and age k < Wmax: diag Var(x_{t-k} | y_<=t) and
    diag Var(x_{t-k} | y_<=t+H). Shapes (T, Wmax, N); NaN where t-k < 0."""
    T, N = mask.shape
    mp, Pp, mf, Pf = kalman(sys, mask)
    PF = np.full((T, Wmax, N), np.nan)
    PS = np.full((T, Wmax, N), np.nan)
    for t in range(T):
        lo = max(0, t - Wmax + 1)
        a = rts_from(sys, mp, Pp, mf, Pf, t, lo)
        te = min(T - 1, t + H)
        b = rts_from(sys, mp, Pp, mf, Pf, te, lo)
        for k in range(t - lo + 1):
            PF[t, k] = np.diag(a[t - k][1])
            PS[t, k] = np.diag(b[t - k][1])
    return PF, PS


def sigma_star(Pf, Ps, eps):
    """Smallest sigma with 0.5 log((Pf+s^2)/(Ps+s^2)) <= eps."""
    if eps == 0:  # wait-then-descend: nothing commits early, only the deadline moves cells
        return np.full(np.shape(Pf), BIG)
    e = np.exp(2 * eps)
    return np.sqrt(np.maximum(0.0, (Pf - e * Ps) / (e - 1)))


# ----------------------------------------------------------------------------
# Sampler
# ----------------------------------------------------------------------------
def exact_transition(C, mu, z, s, s_new, rng):
    """Sample z' | z for nested VE noise with per-coordinate levels s >= s_new.
    z, mu: (D, M) for M ensemble members; C: prior covariance (D, D)."""
    D = len(s)
    Cz = C + np.diag(s ** 2)
    Czp = C + np.diag(s_new ** 2)  # Cov(z', z) = Cov(z') since noise is nested
    cf = cho_factor(Cz + 1e-9 * np.eye(D))
    G = cho_solve(cf, Czp).T  # Czp Cz^{-1}
    mean = mu + G @ (z - mu)
    cov = Czp - G @ Czp
    cov = 0.5 * (cov + cov.T)
    try:
        L = np.linalg.cholesky(cov + 1e-9 * np.eye(D))
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(cov)
        L = V * np.sqrt(np.clip(w, 0, None))
    return mean + L @ rng.standard_normal(z.shape)


def run_sampler(sys, mask, y, rule, M, rng, Wmax=8, S=16, sig_max=10.0,
                PF=None, PS=None, eps=None, lag=None, budget=None,
                cell_cost=False):
    """Streaming sampler. rule in {"lag", "adaptive", "resmooth"}.
    Returns committed samples (T, N, M), latency per frame, frame-evals per step,
    and per-cell commit latency (T, N)."""
    T, N = mask.shape
    r = sys.r
    grid = np.concatenate([np.geomspace(sig_max, 0.01, S - 1), [0.0]])  # S levels

    def levels_crossed(a, b):  # grid levels strictly below a and >= b
        return np.sum((grid < a[..., None]) & (grid >= b[..., None]), -1)

    out = np.zeros((T, N, M))
    latency = np.full(T, np.nan)
    cell_lat = np.full((T, N), np.nan)  # per-cell commit delay
    cost = np.zeros(T)
    ccost = np.zeros(T)  # per-cell work: grid levels crossed, summed over cells, / N
    # before the first commit, x_{-1} is unknown with the stationary prior
    x_prev = np.zeros((N, M))
    started = False

    def prior(W):
        C, Ak = sys.window_prior(W)
        mu = np.concatenate([Ak[k] @ x_prev for k in range(W)], 0)
        if not started:
            B = np.concatenate(Ak, 0)
            C = C + B @ sys.Pinf @ B.T
        return C, mu

    frames = []  # list of dicts: t, z (N, M), s (N,)

    for t in range(T):
        # new frame enters carrying no information (sigma = "infinity");
        # Rule 1 then fuses its readings at level r
        frames.append(dict(t=t, z=None, s=np.full(N, BIG)))
        W = len(frames)
        C, mu = prior(W)
        frames[-1]["z"] = mu[-N:].copy()
        o = mask[t]
        f = frames[-1]
        prec = 1 / f["s"][o] ** 2 + 1 / r ** 2
        f["z"][o] = (f["z"][o] / f["s"][o, None] ** 2 + y[t, o, None] / r ** 2) / prec[:, None]
        f["s"][o] = 1 / np.sqrt(prec)

        s = np.concatenate([fr["s"] for fr in frames])
        z = np.concatenate([fr["z"] for fr in frames], 0)

        # targets from the clock rule
        tgt = s.copy()
        for k, fr in enumerate(frames):
            age = t - fr["t"]
            sl = slice(k * N, (k + 1) * N)
            if rule == "lag":
                frac = (age + 1) / (lag + 1)
                idx = min(S - 1, int(np.ceil(frac * (S - 1) - 1e-9)))
                lvl = 0.0 if frac >= 1 else grid[idx]
                tgt[sl] = np.minimum(s[sl], lvl)
            elif rule == "adaptive":
                ss = sigma_star(PF[t, age], PS[t, age], eps) if age < Wmax - 1 else 0.0
                tgt[sl] = np.minimum(s[sl], ss)
                if budget is not None and age < Wmax - 1:
                    # at most `budget` grid levels per step, and always fast enough to reach
                    # sigma = 0 by the age-(Wmax-1) deadline: Rule 2 decides who moves when
                    n_ge = np.sum(grid[None, :] >= s[sl][:, None], 1)
                    floor = grid[np.minimum(n_ge + budget - 1, S - 1)]
                    cap = grid[max(0, (S - 1) - budget * (Wmax - 1 - age))]
                    tgt[sl] = np.minimum(np.minimum(np.maximum(tgt[sl], floor), cap), s[sl])
            elif rule == "resmooth":
                tgt[sl] = 0.0 if age >= Wmax - 1 or t == T - 1 else s[sl]

        if rule == "resmooth":
            # one full denoise of the window every step (from scratch)
            cost[t] = S * W
        else:
            calls = levels_crossed(s, tgt).max() if np.any(tgt < s) else 0
            cost[t] = calls * W
        ccost[t] = S * W if rule == "resmooth" else levels_crossed(s, tgt).sum() / N
        if np.any(tgt < s):
            z = exact_transition(C, mu, z, s, tgt, rng)
        for k, fr in enumerate(frames):
            fr["z"] = z[k * N:(k + 1) * N]
            newly = (tgt[k * N:(k + 1) * N] == 0) & (fr["s"] > 0)
            cell_lat[fr["t"], newly] = t - fr["t"]
            fr["s"] = tgt[k * N:(k + 1) * N]

        # pop committed frames from the front (keep order)
        while frames and np.all(frames[0]["s"] == 0):
            fr = frames.pop(0)
            out[fr["t"]] = fr["z"]
            latency[fr["t"]] = t - fr["t"]
            x_prev, started = fr["z"], True

    # flush: finish remaining frames at the end of the run
    if frames:
        W = len(frames)
        C, mu = prior(W)
        s = np.concatenate([fr["s"] for fr in frames])
        z = np.concatenate([fr["z"] for fr in frames], 0)
        z = exact_transition(C, mu, z, s, np.zeros_like(s), rng)
        for k, fr in enumerate(frames):
            out[fr["t"]] = z[k * N:(k + 1) * N]
            latency[fr["t"]] = T - 1 - fr["t"]
            cl = cell_lat[fr["t"]]
            cl[np.isnan(cl)] = T - 1 - fr["t"]
    if cell_cost:
        return out, latency, cost, cell_lat, ccost
    return out, latency, cost, cell_lat


def crps_ens(ens, truth):
    """ens (..., M), truth (...). Mean CRPS."""
    a = np.mean(np.abs(ens - truth[..., None]), -1)
    b = np.mean(np.abs(ens[..., :, None] - ens[..., None, :]), (-1, -2))
    return np.mean(a - 0.5 * b)
