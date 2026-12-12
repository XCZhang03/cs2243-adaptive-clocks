"""Tier 2: Lorenz-96 dynamics, data generation, observation patterns and
ensemble Kalman tools (filter + lagged smoother) used for references and for
the ensemble estimate of the Rule 2 clock."""
import os
import numpy as np

K, F, DT, SUB = 40, 8.0, 0.01, 5  # keep one state every SUB * DT = 0.05
# Model error added once per kept step (physical units, ~8% of climatological std).
# Without it the dynamics are deterministic: a committed context frame fixes the whole
# future, so no streaming sampler that conditions on it can ever correct itself.
Q_STD = 0.3
# Spatial correlation length of the model error in cells (env L96_QLEN; 0 = white).
# With white error a reading says nothing about its neighbours at the same step.
Q_LEN = float(os.environ.get("L96_QLEN", "0"))
_QL = None
if Q_LEN > 0:
    _d = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :])
    _d = np.minimum(_d, K - _d)
    _QL = np.linalg.cholesky(np.exp(-0.5 * (_d / Q_LEN) ** 2) + 1e-6 * np.eye(K))


def tendency(x):
    return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + F


def step(x, n=SUB):
    """Advance one kept step (n RK4 substeps). x: (..., K)."""
    for _ in range(n):
        k1 = tendency(x)
        k2 = tendency(x + 0.5 * DT * k1)
        k3 = tendency(x + 0.5 * DT * k2)
        k4 = tendency(x + DT * k3)
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def noisy_step(x, rng):
    """One kept step of the stochastic model: deterministic RK4 plus model error."""
    xi = rng.standard_normal(x.shape)
    if _QL is not None:
        xi = xi @ _QL.T
    return step(x) + Q_STD * xi


def trajectories(n, T, rng, spinup=200):
    x = F + rng.standard_normal((n, K))
    for _ in range(spinup):
        x = noisy_step(x, rng)
    out = np.empty((n, T, K))
    for t in range(T):
        out[:, t] = x
        x = noisy_step(x, rng)
    return out


def make_pattern(name, T, rng, base=8):
    """Same five patterns as Tier 1, on K = 40 variables (~6-8% density)."""
    N = K
    m = np.zeros((T, N), bool)
    if name == "P1":
        for t in range(T):
            m[t, rng.choice(N, base, replace=False)] = True
    elif name.startswith("P2"):
        G = int(name.split("-")[1]) if "-" in name else 4
        for t in range(T):
            if t % (4 + G) < 4:
                m[t, rng.choice(N, base, replace=False)] = True
    elif name == "P3":
        for t in range(T):
            k = base * 4 if t % 8 == 0 else max(1, base // 4)
            m[t, rng.choice(N, k, replace=False)] = True
    elif name == "P4":
        p = np.where(np.arange(N) < N // 2, 1.6, 0.4) * base / N
        m = rng.random((T, N)) < p[None, :]
    elif name == "P5":
        off = rng.integers(N)
        for t in range(T):
            m[t, (off + 5 * t + np.arange(base)) % N] = True
    return m


def gaspari_cohn(d, c):
    """Compactly supported localization weights for distances d, half-width c."""
    z = np.abs(d) / c
    w = np.zeros_like(z, dtype=float)
    a = z <= 1
    b = (z > 1) & (z < 2)
    za, zb = z[a], z[b]
    w[a] = -0.25 * za**5 + 0.5 * za**4 + 0.625 * za**3 - 5 / 3 * za**2 + 1
    w[b] = zb**5 / 12 - 0.5 * zb**4 + 0.625 * zb**3 + 5 / 3 * zb**2 - 5 * zb + 4 - 2 / (3 * zb)
    return w


def circ_dist():
    i = np.arange(K)
    d = np.abs(i[:, None] - i[None, :])
    return np.minimum(d, K - d)


class LaggedEnKS:
    """Stochastic EnKF on an augmented state holding the last `lag+1` frames,
    so every update also smooths the recent past. Localized in space."""

    def __init__(self, n_ens, lag, r, rng, loc=8.0, infl=1.02):
        self.n, self.lag, self.r, self.rng, self.infl = n_ens, lag, r, rng, infl
        self.rho = gaspari_cohn(circ_dist(), loc)  # (K, K)
        x0 = trajectories(n_ens, 1, rng)[:, 0]
        self.E = np.repeat(x0[:, None, :], lag + 1, 1)  # (n, lag+1, K): [t-lag .. t]

    def forecast(self):
        new = noisy_step(self.E[:, -1], self.rng)
        m = new.mean(0)
        new = m + self.infl * (new - m)
        self.E = np.concatenate([self.E[:, 1:], new[:, None]], 1)

    def update(self, obs_idx, y):
        if len(obs_idx) == 0:
            return
        n, Lp1 = self.n, self.lag + 1
        X = self.E.reshape(n, -1)  # (n, Lp1*K)
        A = X - X.mean(0)
        HX = self.E[:, -1, obs_idx]  # (n, p)
        HA = HX - HX.mean(0)
        Pxy = A.T @ HA / (n - 1)  # (Lp1*K, p)
        Pyy = HA.T @ HA / (n - 1)
        rho_xy = np.tile(self.rho[:, obs_idx], (Lp1, 1))
        rho_yy = self.rho[np.ix_(obs_idx, obs_idx)]
        Kg = (rho_xy * Pxy) @ np.linalg.inv(rho_yy * Pyy + self.r**2 * np.eye(len(obs_idx)))
        ypert = y[None, :] + self.r * self.rng.standard_normal((n, len(obs_idx)))
        X = X + (ypert - HX) @ Kg.T
        self.E = X.reshape(n, Lp1, K)


def clock_from_ensemble(enks, future_mask, r, H):
    """Ensemble estimate of (P^f, P^s) for every cell of the lagged window.
    Forecast the ensemble H steps with the dynamics, collect the future
    observed values, and compute the localized variance reduction
    dP = diag(Pxy (Pyy + R)^-1 Pyx) (full covariance, not the per-sensor sum)."""
    n, Lp1 = enks.n, enks.lag + 1
    X = enks.E.reshape(n, -1)
    Pf = X.var(0, ddof=1)
    cur = enks.E[:, -1]
    ys, locs, lags = [], [], []
    for h in range(1, H + 1):
        cur = noisy_step(cur, enks.rng)
        if h - 1 < len(future_mask):
            idx = np.where(future_mask[h - 1])[0]
            ys.append(cur[:, idx]); locs.append(idx); lags.append(np.full(len(idx), h))
    if not ys or sum(len(l) for l in locs) == 0:
        return Pf.reshape(Lp1, K), Pf.reshape(Lp1, K)
    Y = np.concatenate(ys, 1)
    loc = np.concatenate(locs)
    A = X - X.mean(0)
    B = Y - Y.mean(0)
    Pxy = A.T @ B / (n - 1)
    Pyy = B.T @ B / (n - 1)
    # localize in space only, widened for information that travels over time
    cells = np.tile(np.arange(K), Lp1)
    d_xy = np.abs(cells[:, None] - loc[None, :]); d_xy = np.minimum(d_xy, K - d_xy)
    d_yy = np.abs(loc[:, None] - loc[None, :]); d_yy = np.minimum(d_yy, K - d_yy)
    c = 8.0 + 1.0 * H
    Pxy = Pxy * gaspari_cohn(d_xy, c)
    Pyy = Pyy * gaspari_cohn(d_yy, c)
    G = np.linalg.solve(Pyy + r**2 * np.eye(len(loc)), Pxy.T)  # (p, D)
    dP = np.einsum("dp,pd->d", Pxy, G)
    Ps = np.maximum(Pf - dP, 1e-8)
    return Pf.reshape(Lp1, K), Ps.reshape(Lp1, K)
