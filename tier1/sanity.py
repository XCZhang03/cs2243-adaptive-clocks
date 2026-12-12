"""Sanity check: with the whole run as one window, the sampler's ensemble
should match the RTS smoother's mean and marginal variance."""
import numpy as np
from lg import System, make_pattern, kalman, rts_from, run_sampler

rng = np.random.default_rng(0)
sys = System(N=32)
T, M = 12, 4000
x = sys.simulate(T, rng)
mask = make_pattern("P1", T, sys.N, rng, base=3)
y = x + sys.r * rng.standard_normal(x.shape)

mp, Pp, mf, Pf = kalman(sys, mask, y)
sm = rts_from(sys, mp, Pp, mf, Pf, T - 1, 0)
m_rts = np.array([sm[t][0] for t in range(T)])
v_rts = np.array([np.diag(sm[t][1]) for t in range(T)])

# Wmax > T: nothing commits until the final flush, so every frame sees all data.
out, lat, cost, clat = run_sampler(sys, mask, y, "resmooth", M, rng, Wmax=T + 1)
m_s, v_s = out.mean(-1), out.var(-1)
print("max |mean diff| / rts std:", np.max(np.abs(m_s - m_rts) / np.sqrt(v_rts)))
print("var ratio sampler/rts: min %.3f max %.3f" % ((v_s / v_rts).min(), (v_s / v_rts).max()))
