# Adaptive Diffusion Clocks: speaker script

About 20 minutes, 27 slides. Generated from the notes in `talk_src.html` (press `n` in the talk to show them).

## 1. Adaptive Diffusion Clocks for Streaming Data Assimilation

This project is about streaming data assimilation with diffusion priors. The short version: a streaming diffusion sampler has to decide, for every grid cell, when its estimate becomes final. Existing samplers make that decision per frame, with one lag for everything. We give every cell its own noise level, and we let an information criterion computed from the prior itself decide how long each cell waits. I will first set up the problem formally, then go through the method, then the five test beds and the results.

## 2. Streaming data assimilation

The setting is operational data assimilation. Products such as gridded altimetry maps or SST analyses are produced continuously, and each map is released after some delay and is not revised afterwards. Classical estimators either use a stationary Gaussian covariance, as in optimal interpolation, or a dynamical model with Gaussian error statistics, as in the ensemble Kalman filter. Diffusion priors capture the non-Gaussian structure of these fields, and score-based data assimilation showed they can be conditioned on readings over a whole trajectory. To make this streaming, one slides a window forward and lets the noise level fall with frame age, so that old frames become clean and new frames stay noisy. The point of this talk is that this schedule depends only on age, so all cells of a frame commit at the same lag.

## 3. Streaming assimilation as a commitment problem

Formally: the state lives on N cells, and at every step the observing system reads a subset O_t with Gaussian error r. We assume one more piece of information that operational systems always have: the expected coverage pi, the probability that a cell is read at a given step. For a satellite it is the ground track, for a station network the reporting rate, for an infrared sensor the orbit times the clear-sky climatology. A streaming estimator commits each cell at some step c and never revises it; the wait w is c minus s. Longer waits use more readings and give lower error, so the right comparison is a trade-off curve: error as a function of mean wait. A fixed-lag smoother is the special case where every cell waits exactly ell steps.

## 4. The value of waiting differs from cell to cell

Why should waits differ? Take the linear-Gaussian case. The value of waiting H more steps for cell (s,i) is the mutual information between that cell and the upcoming readings, which is half the log ratio of the current variance to the expected variance after those readings. This quantity depends on two things: whether the upcoming frames are expected to read cells near i, and how correlated those cells are with x_{s,i}. Under a moving swath it is large just ahead of the pass and essentially zero far from it. A fixed lag ignores this. So the question is whether we can estimate this gain from the diffusion prior and use it to decide, per cell, when to commit.

## 5. Overview

The method has three parts. First, a denoiser that accepts a full noise map, one level per cell, where zero means committed context and infinity means no information; readings enter the same way, as cells at their measurement noise. Second, a streaming sampler that moves each cell toward its own target level, so the noise level acts as a per-cell clock. Third, the rule that sets these targets: an information gate that keeps a cell open while upcoming readings are expected to change it, computed from the prior's own ensemble. The gate has one knob, epsilon, which plays the role the lag plays in a fixed schedule.

## 6. A denoiser with a per-cell noise map

The prior is a denoiser over windows of L frames, but instead of one scalar noise level it takes a noise map with one level per cell. Level zero marks a committed cell that acts as clean context, and infinity marks an empty cell. By Tweedie's formula the optimal denoiser returns the posterior mean under this per-cell Gaussian corruption. We use EDM's preconditioning, applied elementwise with the data standardised to unit variance; empty cells get skip weight zero and output weight one, so the network predicts them from scratch. The loss is the usual EDM-weighted squared error, summed over every cell that is not committed. The network is a 3-D U-Net that downsamples in space and keeps the full time axis.

## 7. Readings as noise levels; training noise maps

Readings need no separate likelihood term. A reading with Gaussian error r is distributed exactly like the true value noised to level r, so it enters the window as that cell's input with sigma equal to r. If a cell already holds a sample at level sigma, the two independent Gaussian views combine by precision weighting. So the same network forecasts, filters, smooths and denoises, depending only on the noise map. For this to work, the training noise maps must cover the states the sampler produces: we mix independent per-cell levels, age-graded frame levels with per-cell perturbations, maps where each cell holds empty for its own number of frames and then descends a few levels per frame, which is exactly what the gate produces, and synthetic sensor masks shaped like swaths, stations or clouds. The masks are generated independently of the test coverage.

## 8. Streaming sampler with per-cell clocks

The sampler works on a 16-level grid, geometric from 10 down to 0.01, then zero. It keeps the newest 16 frames live inside a 32-frame model window; hourly ERA5 uses 24 of 48. When a frame arrives, its read cells enter at level r and the rest start empty. The clock rule assigns every live cell a target level, and the sampler applies the standard variance-exploding ancestral step cell by cell: each call moves every cell that is above its target down by one grid level, and leaves the other cells untouched. Cells at zero are committed and become clean context for everything that follows. We run 32 members in parallel; the cost of a step is set by the cell that has to descend furthest.

## 9. Clock rules

Three clock rules share the sampler. The fixed-lag rule maps age to a grid index linearly, so every cell commits at age ell; this is rolling diffusion. Wait-then-descend holds every cell at the top level and then descends B levels per step so that it commits at a deadline D; it lets readings accumulate before any denoising. Both give every cell the same wait. The information gate keeps the descent of wait-then-descend but replaces the common holding time with a per-cell decision: hold while the gain exceeds epsilon, then descend. There is a deadline at the end of the live window. We use a budget of four levels per step and sweep ell, D and epsilon over the listed values.

## 10. The information gate

The gain is half the log ratio of the current variance P^f to the expected variance P^s after the next H frames of readings, where each future cell counts with its expected coverage. For a linear-Gaussian model this is exactly the mutual information from slide 4. The rule is binary: hold the cell at the top noise level while the gain exceeds epsilon, otherwise release it to descend. Holding at full noise matters. Our first version descended each cell to an intermediate level, the level at which the remaining gain equals epsilon. That cell then carries a sampled value that the denoiser treats as evidence, and the later reading is partly overridden. That version lost to the fixed schedules; the hold rule wins. I will show the numbers in the ablations.

## 11. Estimating $P^f$ and $P^s$ with the prior

Both variances come from the diffusion prior. Every step, we append H empty future frames and run a short look-ahead: all uncommitted cells descend on a coarse five-step grid, which gives M joint samples of the live and future frames. From the centred and scaled anomalies, P^f is the squared norm of a cell's anomaly vector. For P^s we use the ensemble transform Kalman filter in ensemble space: each future cell is a potential reading with precision pi over r squared, and the analysis variance of the live cell is the quadratic form shown. With a finite ensemble we must localise: rho is a Gaussian spatial taper with length four cells, and kappa a Gaussian taper in time with tau of three frames, six hours on hourly ERA5 and two days on SST. Without the temporal taper, spurious correlations with far-future frames make every cell look worth waiting for. Each live cell needs one M-by-M solve, which batches well on the GPU.

## 12. One step of the sampler

Putting it together, one step of the sampler: append the new frame with its readings; run the look-ahead ensemble and compute the gain for every live cell; set targets with the gate; run ancestral steps until every cell has reached its target; and emit the cells that reached zero. The overhead of the gate is the five look-ahead calls per step, on top of the descent calls that every schedule pays.

## 13. Questions and protocol

The experiments answer four questions: does the gate beat the fixed schedules at the same mean wait, where does it spend its wait, which components matter, and how good is the diffusion prior compared with classical estimators. Two protocol choices keep the comparison fair. First, the point estimate: besides the ensemble mean we compute a commitment-time posterior mean, one denoiser call per member with the live frames reset to their readings. This helps schedules that commit after few denoising steps, and we score every schedule with whichever estimator is better for it. Second, the comparison is at matched wait: we take the lower envelope over every fixed-lag and wait-then-descend setting and interpolate it at the gate's own mean wait. Delta is the relative change in RMSE against that envelope; negative is better.

## 14. Kolmogorov flow

The first test bed is Kolmogorov flow: two-dimensional incompressible Navier-Stokes in vorticity form on the periodic box, with sinusoidal forcing at wavenumber four, linear drag, and Reynolds number one thousand. It is the benchmark from the score-based data assimilation paper. We use it because everything is controlled: we design the observing systems, and because we know the equations we can run an ensemble Kalman smoother with the true model as an upper reference. The three observing systems are a single band that sweeps across the domain, two bands moving in opposite directions, and three percent of the cells read at random.

## 15. ERA5 near-surface temperature

The second test bed is ERA5, the ECMWF reanalysis, which is itself the output of a 4D-Var assimilation system and is the standard reference for past weather. We take its 2 meter temperature over the North Atlantic and Europe as ground truth and simulate realistic observing systems on it: land stations and ships that report at their typical rates, and sun-synchronous polar orbiters with a 101-minute period and a 2400 kilometre swath, with half the swath lost to clouds. There are two resolutions: a coarse six-hourly version and a finer hourly version. The hourly version is the interesting one for latency, because a polar orbiter revisits a location roughly twice a day, so the timing of the next pass varies a lot from cell to cell.

## 16. Sea surface temperature from real satellite retrievals

The third test bed uses real data end to end. Infrared satellites measure sea surface temperature only where the sky is clear. NOAA's ACSPO L3S product puts all of these retrievals on a daily grid, so it has the real cloud gaps. Gap-free Level-4 products like MUR are produced from such data by an analysis. We do that step with our sampler, over the Gulf Stream at a tenth of a degree, on the 2024 retrievals. Since there is no true field, we withhold a fifth of the retrievals in 8-by-8 blocks and score on those. Here the expected coverage is weaker information: it is the monthly clear-sky frequency at each cell, because clouds are not predictable the way an orbit is.

## 17. Sea surface height: 2020a ocean data challenge

The fourth test bed is sea surface height, from the 2020a ocean data challenge. Altimeters measure height only along their ground tracks, which are sparse in space and repeat every ten days or more, and the challenge asks for daily maps that resolve the Gulf Stream's eddies. The truth is the NATL60 simulation, and the readings are pseudo-observations sampled along the tracks of four real altimeters, optionally with SWOT's wide swath. The score mu is one minus the normalised RMSE over the evaluation period. There is a public leaderboard, with the operational DUACS product and learned methods such as 4DVarNet, which lets us place the diffusion prior. One difficulty: we train on 2013 and test on autumn 2012, and the two periods differ in their large-scale state.

## 18. Reference estimators and implementation

Every schedule within a test bed uses the same diffusion prior, so the comparison between clocks isolates the commit rule. To place the prior itself, we use two classical references. Optimal interpolation with the full space-time covariance estimated from the training data, solved exactly with conjugate gradients; this is the best linear estimator under that covariance. And on Kolmogorov flow, an ensemble Kalman smoother that runs the true equations with 64 members; it shows what a perfect dynamical model achieves. On SSH we compare with the challenge leaderboard. All priors are 3-D U-Nets trained with AdamW; the SSH prior gets an extra round of training with large-scale augmentation, which I will come back to.

## 19. Error against mean wait

Here are the trade-off curves on four test beds: grey is fixed lag, orange wait-then-descend, blue the gate. On Kolmogorov with one swath, the blue curve lies below both fixed schedules over its whole range; for instance it reaches 0.80 at a mean wait of 9.8 frames, lower than the 0.87 the best fixed schedule reaches after 15 frames. Hourly ERA5 with one orbiter and six-hourly ERA5 with stations show the same pattern with smaller margins. On SST with real clouds the gate helps at short waits and ties at long waits. Note also that wait-then-descend is itself a strong baseline: holding cells before descending is better than descending immediately.

## 20. Change in error at equal mean wait

This table summarises the matched-wait comparison. Negative means the gate is better than the best fixed schedule at the same mean wait. The pattern is consistent with the motivation. The largest gains, five to thirteen percent, come from observing systems with predictable passes and long gaps between them: one swath, one polar orbiter on hourly data, and the station network at six-hourly resolution. When coverage becomes dense, with two swaths, three orbiters or stations plus orbiters, every cell is observed soon, the value of waiting is nearly the same everywhere, and the gate behaves like a fixed schedule. On SST and SSH the gain appears at short waits, where choosing which cells to hold matters most.

## 21. Where the clock waits: Kolmogorov flow

To see what the gate does, we bin cells by the number of frames until they are next observed, at a mean wait of about six to seven frames. Left: the wait of every committed cell along one grid row over time, with the swath outlined; you can see the wait follow the swath. Middle: the mean wait per bin. Cells observed now commit after about two frames, because they already have their reading. Cells that the swath reaches three to ten frames later wait seven to eight frames, so that the pass arrives before they commit. Cells beyond the next pass commit earlier again, since waiting buys little. Right: the error in each bin is lower than both fixed schedules, even in the bins where the gate waits less.

## 22. Where the clock waits: a real orbit

The same mechanism appears with a realistic orbit. On hourly ERA5 with one polar orbiter, binned by hours to the next expected pass, the cells one to two hours before a pass wait about fifteen hours against twelve for the fixed schedule, and the error is lower or equal in every bin. Because the gate plans with expected coverage, it waits for a pass even when clouds later remove that reading; the next slide shows this costs little.

## 23. Ablations

Four ablations. First, replacing expected coverage by the realised coverage, which no streaming system knows in advance, changes the result by a tenth of a percentage point, so the orbit geometry and reporting rates are enough. Second, holding at full noise versus descending to the intermediate level sigma-star: the intermediate rule loses eight to twenty-four percent to the fixed schedules on hourly ERA5 satellites, while the hold rule wins two to six percent on the same cases. Third, the descent budget: with eight levels per step the descent after the gate opens is shorter, and the gain on one swath grows to as much as twenty-five percent. Fourth, the point estimate: the posterior mean substantially helps fixed schedules at short lags, which is why we always score each schedule with its better estimator.

## 24. Against classical estimators

Now the prior itself. At long waits, compared with optimal interpolation using the full training covariance, the diffusion prior is two to three and a half times more accurate on Kolmogorov flow and four to fifteen percent more accurate on hourly ERA5. The gap is largest for the turbulent flow, whose vortices and filaments a Gaussian prior smooths away. The ensemble Kalman smoother with the true equations is much better still; it shows the value of a perfect dynamical model, which a purely data-driven prior trained on 32-frame windows does not have. On SST, OI is six percent better than the diffusion ensemble mean on held-out retrievals.

## 25. Sea surface height: challenge leaderboard

On the SSH challenge we score the one-shot posterior mean of the prior given a 24-day window of readings. It reaches mu of 0.912 with four nadirs, above our tuned OI and close to the operational DUACS product, below the best learned methods such as 4DVarNet. The main difficulty here was distribution shift: the challenge trains on 2013 and tests on autumn 2012, which has a larger large-scale anomaly. Continued training at a lower learning rate with random large-scale offsets in the training windows raised mu from 0.894 to 0.912. All selection was done on December 2012, a month outside both training and test.

## 26. Conclusion

To conclude. Per-cell noise levels turn the question of when to commit into the question of how fast each cell's clock runs, and readings fit into the same noise map. The gate measures the value of waiting with the prior's own ensemble and the known coverage, and keeps cells empty until the readings they wait for arrive. It helps most where coverage is predictable and sparse, and reduces to the fixed schedules when coverage is dense. And the diffusion prior is clearly better than a linear Gaussian estimator under the same training data.

## 27. Future work

Several directions follow. Short waits are the weak spot of every diffusion schedule: on hourly ERA5 they lose to OI below about four hours, because samples committed after few denoising steps make poor context; faster samplers or better commitment-time estimates should help. The gap to the perfect-model smoother suggests hybrid priors that include dynamics. The SSH results show sensitivity to the shift between training and test years. The look-ahead ensemble could be amortised by a small network. And the natural next step is to run on real observing systems end to end, and to analyse the gate formally as an optimal stopping rule. Thank you.
