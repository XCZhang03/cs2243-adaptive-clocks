# Adaptive diffusion clocks: diffusion-prior experiments on four test beds

Runhan Huang (with Claude) · started 2026-12-12 · branch `runhan/era5-diffusion`

Every experiment uses a learned per-cell-noise diffusion prior. Baselines are schedules of
the same prior (fixed lag L, wait-then-descend with deadline D) plus published numbers
where a benchmark has them. Rule 2 reads its uncertainty from the diffusion ensemble
itself ("ensemble clock"): a quick lookahead draw of the live frames and H empty future
frames gives P^f; a localised ensemble-space update with the future readings gives P^s.
Two variants: `ens_oracle` (future reading positions known) and `ens_expected` (only
their probabilities: orbit geometry, reporting rates, clear-sky climatology).

## Code

- `adc/unet.py` space-time U-Net with per-cell sigma and EDM preconditioning.
- `adc/core.py` training noise maps, training loop, clock rules, batched streaming
  sampler (`Stream`) with the ensemble clock.
- `adc/tasks/*.py` one module per test bed (data, observing systems, test groups).
- `adc/train_task.py`, `adc/run_task.py`, `adc/submit_sweep.sh` (one GPU job per config),
  `adc/summarize.py`.
- `era5_diffusion/` the 6-hourly ERA5 test (small 3-D conv denoiser, same sampler logic).

## Test beds

| Test bed | State | Observing systems | Score |
|---|---|---|---|
| ERA5 6 h | t2m anomalies, 5.625 deg, Europe/N. Atlantic, 16 x 8 | stations, 1 or 3 polar orbiters, mix (simulated geometry) | RMSE (K), CRPS vs mean wait |
| ERA5 1 h | t2m anomalies, 1.5 deg, N. Atlantic/Europe, 32 x 64 | same systems at hourly steps (a pass is a narrow band; revisits span many frames) | RMSE (K), CRPS vs mean wait |
| SSH 2020a | NATL60 Gulf Stream SSH, daily, 0.05 deg, 200 x 200 | 4 nadir altimeters; 4 nadir + SWOT (real orbit geometry, challenge data) | official mu(RMSE), sigma(RMSE) vs latency; leaderboard |
| Kolmogorov | vorticity, Re 1000, 64 x 64 | one or two moving swaths with 30% dropout; sparse control | RMSE vs mean wait |
| SST (real) | Gulf Stream SST, daily, 0.1 deg, 96 x 96; prior on MUR L4 | real ACSPO L3S clear-sky retrievals (clouds) | RMSE on held-out retrievals; vs MUR |

## Next

- ERA5 1 h with real satellite footprints (NNJA-AI) instead of simulated orbits.
- SSH 2021a OSE (real altimetry) after 2020a.
- Head-to-head with SDA / FlowDAS / ForcingDAS protocols on Kolmogorov.
