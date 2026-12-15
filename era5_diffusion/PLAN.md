# Learned diffusion prior on ERA5, and next test beds

Runhan Huang (with Claude) · 2026-12-12 · branch `runhan/era5-diffusion`

## Why

The ERA5 test in `era5/` uses an exact linear-Gaussian denoiser, not a diffusion
model. This directory replaces it with a trained diffusion model and keeps everything
else fixed (region, test periods, observing systems, readings, clock rules, sigma grid,
cost model), so the two priors can be compared directly.

## Setup

- Data: WeatherBench2 ERA5 2 m temperature, 5.625 deg, 6-hourly, same 16 x 8 region.
  Train 1979-2018 (58,440 frames), validation 2019-2020, test 2021 (6 periods of 250
  steps, as in `era5/`). Climatology (annual x diurnal harmonics + linear trend) and
  scale fitted on train. `prep.py`.
- Linear baseline refitted on the same training years (6 h forecast error 0.320 vs
  0.355 for persistence on 2021), run with the exact sampler `tier1/lg.py`.
  `run_linear.py`.
- Diffusion prior: residual 3-D convolution net (time x lon x lat, 6.0 M parameters)
  over the newest 24 frames, with a separate noise level for every cell of every frame
  and EDM preconditioning per cell. Committed frames are context (sigma = 0). Trained on
  noise maps that mirror the sampler (frame clocks with per-cell, spatially smooth and
  land/sea jitter, early commits, empty new frames, sensor cells fused at r). `model.py`,
  `train.py`.
- Streaming sampler: one ancestral VE step per denoiser call, every cell moves one grid
  level towards its clock target. All 24 (observing system, period) groups and 32
  members run as one GPU batch. `run_diff.py`.
- Clocks: P^f and P^s from the linear model and the observing mask (`clocks.py`). Two
  variants:
  - `oracle`: the realised future mask, as in `era5/` (it knows in advance which cells
    will be clear sky and which stations will report);
  - `expected`: future readings enter with their expected precision only (orbit
    geometry and land/sea are known, clouds and station reports are not).

## Runs

| Config | Values |
|---|---|
| fixed lag L | 0, 1, 2, 4, 7, 10, 15 steps (0 to 90 h) |
| wait-then-descend, B = 4 | deadline 2, 3, 4, 5, 7, 10, 15 |
| clocks, B = 4, oracle | eps 0.001 ... 1 |
| clocks, B = 4, expected | eps 0.001 ... 1 |

Both priors run all configs. Kalman filter, fixed-lag smoother and full smoother are
references (`kalman_refs.json`).

## Next test beds (from the literature survey)

1. Ocean sea-surface height from altimeter ground tracks: ocean-data-challenges 2020a
   (NATL60 OSSE, simulated nadir + SWOT) and 2021a (real 2017 nadir data), also wrapped
   in OceanBench (arXiv 2309.15599). Coverage is very sparse and fully predictable from
   the repeat orbits, there is a public leaderboard (4DVarNet, MIOST, ...), and no
   diffusion entry yet. Best match to the mechanism.
2. ERA5 at 0.25 deg / 1 h over a regional crop, with real satellite footprints from
   NNJA-AI (open, CC-BY) or NCEP PrepBUFR as observation masks. At hourly steps a swath
   revisit spans many frames, which is where per-cell clocks should matter.
3. Kolmogorov flow with a moving-swath mask, for controlled ablations and a direct
   comparison with SDA (arXiv 2306.10574), FlowDAS (2501.16642) and ForcingDAS
   (2605.14285) on their own test bed.
4. SST from GHRSST L2P swaths with real cloud masks: partly predictable coverage, a
   test of clocks when the coverage forecast is wrong.

Closest prior work: ForcingDAS (per-frame noise levels and a scheduling matrix for
filtering / fixed-lag / smoothing; uniform random masks; no per-cell or
observation-driven clocks) and DAWIS (arXiv 2610.03314, per-state flow times in a
window). Rolling Diffusion, Diffusion Forcing and FIFO-Diffusion schedule by position
only. Per-pixel noise exists in image restoration (SVNR, arXiv 2306.16052).
