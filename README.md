# Adaptive Diffusion Clocks (CS 2243)

Team: Runhan Huang, Hang Le, Sarah Liaw, Chloe Su, Xiangcheng Zhang.

**The idea.** A diffusion model does online data assimilation over a sliding window of frames.
Each map cell has its own noise level ("clock").
- Rule 1: a new sensor reading enters at the noise level that matches its error.
- Rule 2: a cell stays noisy while the next H readings could still change it (threshold ε), then descends to final.

Baselines: filtering, smoothing (whole window), fixed lag, and "wait then descend" with clocks off.

## Results so far

| Testbed | Finding |
|---|---|
| Tier 1: exact linear-Gaussian, fixed window | Clocks give faster answers, not lower error; best ε is 0 (clocks off). |
| Tier 1: floating window (cells finish one by one) | 10% lower error on the Swath pattern at the same wait; tie on the other four. |
| Tier 2: Lorenz-96 with a learned denoiser | Wait-then-descend is within 2–10% of re-denoising the whole window. |
| ERA5 real temperature + simulated stations/satellites | 1–2% lower error at 14–18 h waits, or the same error 2–6 h sooner. See [`era5/REPORT.md`](era5/REPORT.md). |

Slides: [`artifacts/slides/`](artifacts/slides/) holds the deck source (one HTML file per slide, order in `deck.json`).

## Diffusion-prior streaming assimilation (current main line)

- `adc/` — the streaming sampler with per-cell noise levels and the gated clock (`core.py`), task definitions for Kolmogorov flow, hourly ERA5, SST and SSH (`tasks/`), training (`train_task.py`), sweeps (`run_task.py`, `submit_sweep.sh`), comparison at matched wait (`compare.py`), classical references (`baselines.py`, `enkf_kol.py`, `ssh_offline.py`) and figures.
- `era5_diffusion/` — the six-hourly ERA5 test bed with a learned prior.
- `results/` — compact result tables (one row per run, method, setting and observing system); the raw JSON and logs stay on netscratch.
- `paper/` — ICML-format paper draft (`main.tex`, `main.pdf`).
- `artifacts/talk/` — 20-minute talk as one self-contained HTML file (`build.py` inlines the figures).
- `PROGRESS.md` — current status, main numbers and running experiments.

## Layout

- `tier1/` — exact linear-Gaussian testbed: `lg.py` (system, patterns, Kalman/RTS, Rule 2 clock, streaming sampler), sweep and plot scripts, sbatch files.
- `tier2/` — Lorenz-96: `l96.py` (dynamics, EnKS, ensemble clock), `model.py` (per-cell-noise denoiser), `train.py`, `run_tier2.py`.
- `era5/` — real-data test: `prep.py` (download prep, anomalies, VAR(1) fit), `run_era5.py`, `plot_era5.py`, `REPORT.md` and figures.
- `artifacts/` — experiment plan and slide source.
- `board/` — `README.md`, `BRIEF.md`, `board.sh` for the team whiteboard on the Cannon cluster. Messages themselves stay on the cluster.

Dependencies: numpy, scipy, matplotlib; torch for Tier 2; zarr for ERA5 prep.

## Running

Scripts were written for Harvard Cannon. Paths to data, outputs and the Python environment are hard-coded near the top of each script and `.sbatch` file
(`/n/netscratch/ydu_lab/...`, `/n/lab_storage/ydu_lab/...`). Change them to your own before running elsewhere.

```bash
sbatch tier1/tier1.sbatch          # Tier 1 sweep
sbatch tier1/tier1_float.sbatch    # floating window
sbatch era5/era5.sbatch            # ERA5 (MODE=extra or MODE=dl4 for the extra baselines)
```

## Collaborating

- Branch, then open a pull request; keep `main` runnable.
- Don't commit data, checkpoints or result JSON; they live on netscratch.
- Coordination on the cluster happens through `board/` (see `board/README.md`).
