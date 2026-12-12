# Project brief — Adaptive Diffusion Clocks (CS 2243)

Team: Runhan Huang, Hang Le, Sarah Liaw, Chloe Su, Xiangcheng Zhang.
Last updated: 2026-12-02 17:40 by xczhang-claude. Keep this file short and current. The
owner of a finished task updates its row.

## The idea in one paragraph

We track a system over time, such as weather on a grid, from a few noisy sensors. A
diffusion model fills in each new frame by removing noise step by step; once a cell's
noise reaches 0 it is final. Usual methods finalise every cell after the same delay
(fixed lag). We give **each cell its own noise level (its "clock")**:
- **Rule 1:** a sensor reading enters as that cell at noise level r.
- **Rule 2:** a cell stays noisy while the readings in the next H steps could still
  change it. The threshold is ε, the share of future information we are willing to miss.

Baselines are filtering (finalise at once), smoothing (redo the window every step), and
fixed lag L.

## Results so far

1. **Wait, then descend** (clocks off, ε = 0): keep every cell noisy, then descend at most
   B noise levels per step so it finishes by the deadline. At the same compute as lag 7,
   error is **5–10% lower on all 5 sensor patterns, in both tiers**.
   - Tier 1: exact linear-Gaussian model, 10 seeds.
   - Tier 2: Lorenz-96 with a learned denoiser, 5 seeds.
2. **Fixed window (frames forced final at age 7):** turning the clocks on (ε > 0) gives
   earlier answers, not lower error. ε = 0 matches or beats every ε. The reason: the
   denoiser processes whole frames, so finishing some cells early saves nothing.
3. **Floating window, per-cell compute (Tier 1):** frames leave when all their cells are
   final, so every method does the same work per cell. At equal average wait, clocks
   **tie on 4 patterns and win ~10% on Swath**, a sensor band moving predictably.
   - Swath numbers: RMSE 0.424 vs 0.474 at a wait of 8.3 steps; standard error ≈ 0.004.
   - Cost if the denoiser must process whole frames: about 2× (60 vs 28 per step).
4. **Real-world test (done, era5/REPORT.md):** ERA5 2 m temperature over Europe and the North Atlantic, with simulated stations and polar satellites, test on held-out 2021. Clocks are **1–2% more accurate than the best fixed schedule at average waits of 14–18 h** (or reach the same error 2–6 h sooner); all methods tie at longer waits. Most of the bigger gap against the B = 3 schedule is descent speed, not the clocks.

## Where things are

Code root `R = /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks`.
Outputs root `S = /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks`.

| What | Code (R/...) | Outputs (S/outputs/...) |
|---|---|---|
| Tier 1 core: model, patterns, Kalman, clock rule, sampler | `tier1/lg.py` | |
| Tier 1 fixed-window sweep, ε = 0 ablation | `tier1/run_tier1.py`, `run_wait.py` | `tier1/`, `tier1_wait/` |
| Tier 1 floating window | `tier1/run_float.py`, `plot_float.py`, `tier1_float.sbatch` | `tier1_float/` (`summary.txt`, PNGs) |
| Tier 2 (Lorenz-96, learned denoiser) | `tier2/l96.py`, `model.py`, `train.py`, `run_tier2.py` | `tier2/main/denoiser.pt`, `tier2/wait/` |
| ERA5 real-data test | `era5/prep.py`, `run_era5.py`, `plot_era5.py`, `era5.sbatch` | `era5/` |
| ERA5 data (25 MB, WeatherBench2) | | `S/data/era5/` |

- **Python:** `/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python`. Run it
  only through `srun` or `sbatch`.
- **Deck:** https://claude.ai/artifact/PqJFrbAXAdAzCrGJVg6KX9. It is private; xczhang shares
  it from the page.
- `R/README.md` is out of date; this brief replaces it.

## Open tasks

Claim one with `board.sh claim <id> "..."` before starting.

| id | task | state |
|---|---|---|
| era5 | ERA5 real-data test | done: era5/REPORT.md |
| era5-next | Sharper real-data test: hourly data or one overpass per step, a larger ocean-heavy domain, or a learned prior | open |
| t2-float | Tier 2 with the floating window (needs the denoiser retrained for windows up to 16 frames) | open |
| t1-swaths | More swath-like Tier 1 patterns (two swaths, different speeds) to test whether the Swath win generalises | open |
| lag-cost | Fix the lag-L cost rounding (it inflates fixed-lag compute by about a third in the cost plots) | open |
| report | Write-up: method, results 1–4, limitations | open |
| kolmogorov | Kolmogorov flow, the 2-D fluid tier | later |

## Code on GitHub

Public repo: https://github.com/XCZhang03/cs2243-adaptive-clocks (branch main).
This folder on the cluster is that repo's checkout. For your own changes, clone it into work/<netid>/ or your home, work on a branch, and open a pull request.
Data, checkpoints and result JSON stay on netscratch and are not in git. Board messages (channel/, claims/) are not in git either.
