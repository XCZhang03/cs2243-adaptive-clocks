# Adaptive clocks on real weather: ERA5 2 m temperature over Europe

Xiangcheng Zhang (with Claude) · 2026-12-02 · code in `R/era5/`, outputs in `S/outputs/era5/`

## Question

Do per-cell diffusion clocks help when the truth is real weather and the sensors behave
like a real observing system? The Tier 1 result was a 10% gain on a predictable moving
sensor band (Swath). We test whether it carries over to real data, and how large the gain is.

## Setup

This is an observing-system simulation experiment (OSSE), the standard way weather centres
evaluate observing systems.

- **Truth.** ERA5 reanalysis 2 m temperature from the WeatherBench2 public copy.
  - Grid: 5.625°, 6-hourly.
  - Region: Europe and the eastern North Atlantic, 39°W–45°E and 31°N–70°N.
  - Size: 16 × 8 = 128 cells, of which 56 are land.
  - Preprocessing: we removed a per-cell seasonal and daily-cycle climatology, then
    standardised. The typical anomaly is 2.25 K.
- **Model.** A linear-Gaussian model, x<sub>t+1</sub> = A x<sub>t</sub> + w, fitted on
  2019–2020.
  - It is only a rough model of the atmosphere. Its 6-hour forecast error is 0.38
    (standardised units), against 0.40 for persistence and 1.18 for climatology.
  - The test year 2021 is held out. It is about 30% more variable than the model assumes.
  - So, unlike Tier 1, the model is wrong in realistic ways.
- **Denoiser.** The exact denoiser for that model: the same Tier 1 sampler, clock rule and
  baselines, unchanged.
- **Observing systems.** All have reading noise 0.2 standardised units, about 0.45 K.

  | Name | What is simulated | Readings per 6 h |
  |---|---|---|
  | stations | Land weather stations, half reporting each 6 h; ships and buoys on 4% of ocean cells | 31 |
  | sat1 | One sun-synchronous polar orbiter (13:30 local time), 2400 km swath, 50% clear sky | 37 |
  | sat3 | Three orbiters at 13:30, 21:30 and 05:30: today's backbone | 86 |
  | mix | Stations plus three orbiters | 96 |

  Satellite passes follow the orbit geometry: a 101-minute period, ascending and
  descending passes, and a swath width that varies with latitude. They are therefore
  fully predictable in advance.
- **Test.** 6 periods of 250 steps (62 days each) spread across 2021. Every period uses
  the same data and the same random seeds for every method.
- **Methods.**
  - Fixed lag L, with L from 0 to 15 steps (0 to 90 h).
  - Wait-then-descend without clocks, with B = 3 and with B = 4, deadline from 2 to 15
    steps.
  - Clocks (Rule 2), with B = 3 and B = 4, ε from 0.001 to 1, in the floating window
    (up to 16 frames). The cost model is per cell, so every method does the same work.
  - References: Kalman filter (no waiting) and the full Kalman smoother (sees all future
    data).

## Results

![error vs wait](era5_rmse_vs_wait.png)

- **Waiting pays off a lot; per-cell clocks add only a little.** Waiting about one day
  instead of zero removes most of the gap between filter and smoother. For example, with
  stations + 3 satellites the error falls from 0.540 K (lag 0) to 0.465 K by 24 h; the
  full smoother reaches 0.459 K.
- **Against the best fixed schedule at the same average wait**, clocks with B = 4 do as
  follows (mean ± standard error over the 6 periods):

  | Observing system | Wait 14–18 h | Wait 20–36 h | Same error reached… |
  |---|---|---|---|
  | stations only | **−1.8% to −2.0%** (±0.3) | tie (−0.2% to +0.2%) | ~2.5 h sooner at 18 h |
  | one satellite | **−1.2% to −1.8%** (±0.3) | tie (−0.6% to +0.1%) | 4.6 h sooner (23 vs 28 h) |
  | three satellites | −0.1% to −0.8% | tie | 2.4 h sooner (16 vs 18.5 h) |
  | stations + three satellites | −1.0% (±0.2) at 15 h | tie | 5.7 h sooner (15 vs 21 h) |

  Above 12 h, clocks are never more than 0.2% worse than the best baseline at the same wait.
  At 9–10 h, fixed lag is as good or better (up to 2%): with B = 4 the clock schedule
  cannot finish many cells that fast.
- **Most of the apparent gain was really the descent speed.** Against the B = 3 schedule
  the clocks look 5–10% better. Most of that comes from descending faster (B = 4), not
  from Rule 2: the B = 4 no-clocks schedule closes most of the gap.
- **The clocks do what they were designed to do.** The maps show it:
  - With stations only, ocean cells (the Atlantic data gap) stay open for about 80 h,
    while land cells are final after about 25 h.
  - With satellites, the cells that wait longest are the ones the orbits will cover next.

![maps](era5_maps.png)

## What this means

- **The mechanism works on real data, but the gain is small.** It is 1–2% lower error, or
  the same error a few hours sooner, and only when you want answers within about a day.
- **Why the gain is smaller than the Tier 1 Swath win:**
  1. At 6-hourly steps, polar orbiters cover this region within about a day, so coverage
     is less uneven than the Tier 1 Swath pattern.
  2. Error flattens within about 24 h for every method, which leaves little room at longer
     waits.
  3. The model is misspecified, which blurs the uncertainty estimates that Rule 2 relies
     on.
- **Caveat on latency.** The reported wait is an average. Under clocks, some ocean cells
  wait 40–90 h. A system that needs every cell by a hard deadline should cap the window.

## Next steps that would test this more sharply

- Hourly data, or a single overpass per step, so swaths stay narrow relative to the step.
- A larger domain that includes the data-poor Southern Ocean or Pacific.
- A learned diffusion prior instead of the linear model (the Tier 2 path).

## Reproduce

```bash
# Data: about 25 MB from gs://weatherbench2 (public), fetched with curl into S/data/era5/store
sbatch R/era5/era5.sbatch                                     # main run, about 51 min on 24 cores
sbatch --export=ALL,MODE=extra -t 0-01:00 R/era5/era5.sbatch  # lag/deadline at 18, 30, 36 h
sbatch --export=ALL,MODE=dl4 -t 0-01:00 R/era5/era5.sbatch    # no-clocks schedule with B = 4
python R/era5/plot_era5.py > summary.txt                      # inside S/outputs/era5, via srun
```

`prep.py` builds `S/data/era5/era5_eu.npz` (anomalies, fitted A, Q and stationary
covariance) and prints the model checks quoted above.
