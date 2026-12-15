# Progress: Adaptive Diffusion Clocks

Runhan Huang · updated 2026-12-15

## Where things stand

The method, five test beds, the classical references and a full paper draft are in place.

- **Method.** One streaming sampler (`adc/core.py`) for all test beds. Every cell has its own noise level. Readings enter at their measurement noise. The gated clock holds a cell at full noise while the expected information gain from the next H frames exceeds ε, then descends B levels per step. The gain comes from a look-ahead ensemble of the diffusion prior, weighted by the expected coverage, with spatial and temporal localisation.
- **Fair comparison.** Every clock point is compared with the lower envelope of fixed-lag and wait-then-descend schedules at its own mean wait (`python -m adc.compare`). With `rmse,rmse_rb`, each schedule is scored with its better estimator: the ensemble mean, or the commitment-time posterior mean.
- **Paper draft.** `paper/` (ICML 2026 template, `main.pdf`, 10 pages with appendix).
- **Talk.** `artifacts/talk/adaptive_diffusion_clocks_talk.html` (27 slides, about 20 minutes; motivation, method, settings, results, conclusion, future work). Self-contained with KaTeX math; arrow keys navigate, `n` shows the script. The script is also in `artifacts/talk/talk_script.md`; rebuild with `python artifacts/talk/build.py`.
- **Results.** `results/*.csv` holds one row per (run, method, setting, observing system), averaged over test groups. All paper numbers come from these files and `results/ssh_offline.md`.

## Main results

Change in error of the gated clock (expected coverage) against the best fixed schedule at the same mean wait:

| Test bed | Observing system | ε = 0.03 | Range over ε |
|---|---|---|---|
| Kolmogorov | one swath | −12.0% | −13.2 … −11.8 |
| Kolmogorov | two swaths | −3.3% | −9.1 … −1.0 |
| Kolmogorov | sparse | −2.7% | −3.3 … −1.1 |
| ERA5 6 h | stations | −5.3% | −7.5 … −2.8 |
| ERA5 6 h | one / three orbiters, mix | about −1% | −1.6 … +4.9 |
| ERA5 1 h | one orbiter | −5.7% | −5.7 … −3.8 |
| ERA5 1 h | three orbiters | −2.1% | −4.3 … −2.1 |
| ERA5 1 h | stations / mix | −1.0% / +0.5% | −1.0 … +6.7 |
| SST (held-out retrievals) | real clouds | 0.0% | −6.1 … +0.2 |
| SSH (v2 prior) | 4 nadirs / + SWOT | +3.6% / −0.6% | −11.6 … +3.6 |

Classical references at long waits (RMSE):

| | OI (training covariance) | Diffusion, gated clock | EnKS (true equations, 128²) |
|---|---|---|---|
| Kolmogorov one swath / two swaths / sparse | 2.37 / 1.67 / 1.73 | 0.80 / 0.48 / 0.83 | 0.31 / 0.11 / 0.15 |
| ERA5 1 h stations / sat1 / sat3 / mix | 0.595 / 0.690 / 0.498 / 0.414 | 0.572 / 0.621 / 0.428 / 0.352 | – |
| SST held-out (K) | 0.395 | 0.420 | – |

SSH 2020a challenge, μ (one-shot posterior mean of the prior):

| | 4 nadirs | + SWOT |
|---|---|---|
| Our OI | 0.909 | 0.937 |
| Diffusion, v3 (it 6000) | 0.894 | 0.924 |
| Diffusion, fine-tuned with large-scale augmentation (chosen on Dec 2012) | 0.912 | 0.933 |
| Leaderboard: DUACS / MIOST / 4DVarNet | 0.92 / 0.93 / 0.94 | 0.92 / 0.94 / 0.95 |

## Findings worth remembering

- **Where the gate helps.** It wins where coverage comes in predictable passes with long gaps: one swath, one orbiter, a station network at 6 h. Under dense coverage it ties with the fixed schedules.
- **Holding at full noise is essential.** The earlier σ* rule, which descended partway while waiting, lost 8–24% on hourly ERA5 satellites. The gate wins 2–6% on the same cases.
- **Expected coverage is enough.** Using expected instead of realised coverage costs under one percentage point.
- **The SSH generalisation gap.** Autumn 2012 (test) has a larger domain-mean and large-scale anomaly than 2013 (train). Two fixes closed most of the gap:
  - continued training at a lower learning rate;
  - random large-scale offsets added to the training windows (`ADC_SSH_AUG`).
  - Training v3 for longer at a high learning rate overfit (μ fell to 0.870).
- **Short waits are weak for every diffusion schedule.**
  - On hourly ERA5 the diffusion schedules lose to OI below a wait of about 4 h.
  - The likely cause: committed context from fast commits is smoother than a real sample.
  - Fix under test: a readings-only commitment-time posterior mean (`ADC_RB_MODE=obs`).
- **The EnKS is an oracle.** It runs the generating equations, so it sits far below every data-driven estimate on Kolmogorov. The paper presents it as the value of a perfect model.

## Running now / next

- Readings-only commitment estimate (`ADC_RB_MODE=obs`). The smoke test is running. If it passes, rerun the sweeps on all test beds; the expectation is that it fixes short waits on ERA5 and SST.
- SSH second-round fine-tunes:
  - `ft2_aug0.2` and `ft2_aug0.4`, lr 5e-5;
  - `ft_aug0.3_24k`.
  - Select on Dec 2012 (`ADC_DAY0=63 ADC_NDAYS=30`).
- Rerun the SSH streaming comparison with the final prior; the table above uses the v2 prior.
- Fill the remaining classical references: OI on ERA5 6 h, and OI at matched short waits in the figures.

## Where things live

- **Code:** `adc/` (tasks in `adc/tasks/`).
  - Baselines: `adc/baselines.py` (OI with training covariance) and `adc/enkf_kol.py` (EnKF / EnKS).
  - SSH offline scoring: `adc/ssh_offline.py`.
  - Figures: `adc/plot_paper.py` and `adc/plot_mechanism.py`.
- **Data, checkpoints, logs and raw result JSON:** `/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/` (netscratch, group `kempner_ydu_lab`).
- **GPUs:**
  - A100 (`gpu.sbatch`).
  - RTX PRO 6000 Blackwell (`gpu_rtx.sbatch`, needs `envs/adc128`).
  - Kempner A100 40 GB (`scripts_tmp/run_sh_kempner.sbatch`).
