# Adaptive Diffusion Clocks — Experiment Plan

Oct 23, 2026 · @Xiangcheng Zhang

We validate adaptive clocks on an exact linear-Gaussian system first, then on Lorenz-96 with a learned denoiser; 2D Kolmogorov flow is deferred until both work.

## Goal and success criteria

The claim to test: adaptive clocks reach smoothing-level accuracy at close to filtering-level compute, and one tolerance ε works across observation patterns where the best fixed lag L changes.

- **Tier 1 pass:** on irregular patterns (P2–P5), adaptive clocks sit on or below the best fixed-lag curve in error vs. NFE, and get within 10% of the exact smoother's error.
- **Tier 1 sanity:** with the whole trajectory as one window, the sampler's ensemble matches the RTS smoother's mean and variance; a single exact transition matches the analytic conditional.
- **Tier 2 pass:** the same ordering holds with a learned denoiser and the ensemble estimate of ΔP, with ensemble cost counted in NFE.
- **Honest control:** on regular sensors (P1) we expect a tie with the best fixed lag, and will report it.

## Tier 1: exact linear-Gaussian testbed

Everything is analytic here, so any gap between methods is the schedule's fault, not the model's.

| Item | Choice |
| --- | --- |
| State | 1D periodic grid, N = 64 cells |
| Dynamics | xₜ₊₁ = A xₜ + wₜ, A = semi-Lagrangian advection (speed 1 cell/step) + diffusion (κ = 0.1), mild damping 0.97 |
| Process noise | Q from a squared-exponential kernel, length scale 4 cells; scaled so stationary std = 1 |
| Sensors | direct pixel reads, noise r = 0.1 |
| Run | T = 200 steps, 100 seeds |
| Denoiser | exact Gaussian posterior mean E\[x |
| Ground truth | Kalman filter and RTS smoother |
| Lookahead | H ≤ 8 steps |

The linear-Gaussian clock depends only on where and when sensors appear, not on readings, so it can be computed offline from Riccati recursions.

## Tier 2: Lorenz-96 with a learned denoiser

Tier 2 keeps the same patterns and metrics but swaps in chaotic nonlinear dynamics and a trained model, so Rule 2 must rely on the ensemble estimate of ΔP.

| Item | Choice |
| --- | --- |
| State | K = 40 variables, F = 8 (chaotic) |
| Integration | RK4, dt = 0.01, keep every 0.05 time units |
| Data | 2,000 train / 200 val / 200 test trajectories of 200 steps after spin-up |
| Sensors | direct reads, r = 0.1 × per-variable std (\~3.6) |
| Denoiser | small 1D-conv net over windows of 8 steps, trained with independent per-variable noise levels plus sensor-like noise maps |
| Reference | ensemble Kalman smoother with \~2,000 members |
| ΔP estimate | full covariance in ensemble space with localization; summed per-sensor version as an ablation |

Tier 2 starts only after Tier 1 passes its gate.

## Observation patterns

Both tiers use the same five patterns. Base density is about 6% of cells per step (4 of 64 in Tier 1, 3 of 40 in Tier 2).

| Pattern | Description | What it tests |
| --- | --- | --- |
| P1 Regular | random sensors every step at base density | control: a fixed lag should tie |
| P2 Gaps | base density, then no readings for G ∈ {2, 4, 8} steps, repeating | commit during gaps, wait before readings resume |
| P3 Bursts | 1/4 density, with a 4× dense step every 8 steps | stay noisy ahead of a burst |
| P4 Uneven | one half of the domain 4× denser than the other | space-dependent clocks |
| P5 Swath | a contiguous block of sensors sweeping across the domain | the best lag differs by location |

## Methods, baselines and metrics

Every method is the same sampler with a different clock rule. A window holds up to 8 live frames; each cell carries its own noise level σ; readings enter by Rule 1 (fused with the current state when σ is already below r); a frame leaves the window once all its cells reach σ = 0.

| Method | Clock rule |
| --- | --- |
| Filtering | each new frame goes to σ = 0 in the step it arrives (lag 0) |
| Fixed lag L ∈ {1, 2, 4, 7} | rolling schedule: a frame of age k sits at grid level (k+1)/(L+1) of the way to 0 |
| Re-denoise smoothing | every step, re-sample the whole window from scratch; emit the frame that ages out (lag 7) |
| Adaptive, ε ∈ {0.003 … 1} | Rule 2: σᵢ ← min(σᵢ, σᵢ\*), with σᵢ\*² = max(0, (Pᶠ − e^{2ε}Pˢ)/(e^{2ε} − 1)); forced to 0 at age 7 |
| Kalman references | exact filter, exact fixed-lag smoother (lag L), exact RTS smoother: accuracy ceilings, not samplers |

**Tier 1 sampler detail.** With the exact Gaussian denoiser, each step does one exact joint transition p(z′ | z) from current to target noise levels. Accuracy then reflects only when information reached each cell, which isolates the schedule. Compute is counted as if a learned model walked a 16-level σ grid.

**Metrics** (after a 50-step burn-in, 32 ensemble members):

- RMSE of the ensemble mean against the true state, and ensemble CRPS.
- Latency: steps between a frame's arrival and its full commit.
- Compute: frame-evaluations per step = denoiser calls × live frames in the window.
- Main plots: RMSE vs. latency and RMSE vs. compute, one curve per method family, one panel per pattern.
