# Adaptive Diffusion Clocks: talk transcript (about 23 minutes)

Matches the 26-slide Claude Slides deck. Three speakers: Speaker 1 covers motivation and method (slides 1–12, about 10 minutes), Speaker 2 the experimental design and test beds (slides 13–18, about 5 minutes), Speaker 3 the results and conclusion (slides 19–26, about 8 minutes). Timings assume about 150 words per minute (3,400 words in total).

---

## Part 1 · Motivation and method — Speaker 1 (about 10 min)

### Slide 1 · Adaptive Diffusion Clocks (0:00, 30 s)

Hi everyone. Our project is called Adaptive Diffusion Clocks. It is about streaming data assimilation with diffusion priors. A streaming sampler has to decide, for every grid cell, when its estimate becomes final. Today's samplers make that decision per frame, with one lag for everything. We give every cell its own noise level, and we let an information criterion, computed from the prior itself, decide how long each cell waits. I will cover the problem and the method; my teammates will cover the experiments and results.

### Slide 2 · Streaming data assimilation (0:30, 55 s)

The setting is operational data assimilation. We want a gridded field, say sea surface height or temperature, from a stream of sparse, noisy readings, and every map is published once, after a short delay, and never revised. Classical estimators assume Gaussian structure: optimal interpolation uses a fixed covariance, and the ensemble Kalman filter pushes Gaussian statistics through a dynamical model. But real fields have sharp fronts, vortices and filaments. Diffusion priors capture that structure, and score-based data assimilation showed they can be conditioned on readings over a whole trajectory. To make that streaming, rolling diffusion slides the window forward and lowers the noise with frame age. The gap we target is that this schedule depends only on age: every cell of a frame commits at the same lag, whether or not a reading for that cell is about to arrive.

### Slide 3 · Assimilation as a commitment problem (1:25, 55 s)

Let me make this precise. At each step the observing system reads a subset of cells with Gaussian noise r. We also assume something every operational system knows in advance: the expected coverage pi, the probability that a cell is read at a given step. For a satellite that is the ground track; for a station network, the reporting rate; for an infrared sensor, the orbit times the clear-sky climatology. A streaming estimator commits each cell at some step and never changes it. The wait of a cell is how many steps it waited. Waiting longer uses more readings and lowers the error, so the right comparison is a trade-off curve: error as a function of mean wait. A fixed-lag smoother is the special case where every cell waits exactly the same lag ell.

### Slide 4 · The value of waiting differs by cell (2:20, 50 s)

Why should waits differ? In the linear-Gaussian case, the value of waiting H more steps for a cell is the mutual information between that cell and the upcoming readings: half the log ratio of its variance now to its expected variance after those readings. That depends on two things: whether cells near it will be read soon, and how strongly those cells are correlated with it. Under a moving swath, a cell just ahead of the pass gains a lot from waiting; a cell that was just observed, or is far from the next pass, gains almost nothing. A uniform lag spends the same wait on both. So our question is: can a diffusion sampler allocate its wait cell by cell, using the prior itself to estimate this gain?

### Slide 5 · Three components (3:10, 40 s)

The method has three parts. First, a denoiser that takes a full noise map, one noise level per cell: infinity means empty, zero means committed context, and a reading enters as its cell at the measurement noise. Second, per-cell clocks: at every step a rule sets a target noise level for each cell, and the sampler moves each cell toward it. A cell commits when it reaches zero. Third, the rule itself, an information gate that holds a cell at full noise while its estimated gain from waiting is above a threshold epsilon. Epsilon takes the place of the lag: sweeping it traces out the error–wait curve.

### Slide 6 · A denoiser with a per-cell noise map (3:50, 55 s)

The prior is a denoiser over windows of L frames. Instead of one scalar noise level, the input z is the clean window plus noise whose standard deviation sigma varies cell by cell. By Tweedie's formula, the optimal denoiser is the posterior mean of the clean window given this corrupted input. We use the EDM preconditioning from Karras et al., applied elementwise. For empty cells it reduces to skip weight zero and output weight one, so the network predicts those cells from scratch. The network also sees indicators for committed and empty cells. The loss is the standard EDM-weighted squared error, summed over every cell that is not committed. The backbone is a 3-D U-Net that downsamples in space and keeps the full time axis, with static fields and calendar features as extra inputs.

### Slide 7 · Readings as noise levels (4:45, 55 s)

A nice property of this design is that readings need no separate likelihood term. A reading with Gaussian error r is distributed exactly like the true value noised to level r, so it enters the window as that cell's input with sigma equal to r. If a cell already holds a sample at some level, the two views combine by precision weighting, the formula on the left. So the noise map alone sets the task: empty future frames give a forecast, readings in the newest frame give a filter, readings in later frames give a smoother. For this to work at test time, the training noise maps must look like what the sampler produces. We mix four kinds: independent per-cell levels; levels that grow with frame age; hold-then-descend maps, where each cell stays empty for its own number of frames and then descends a few levels per frame, exactly what the gate does; and synthetic sensor masks shaped like the observing systems.

### Slide 8 · Streaming sampler with per-cell clocks (5:40, 50 s)

The sampler uses a 16-level noise grid, geometric from 10 down to 0.01, then zero. It keeps the newest 16 frames live inside a 32-frame model window; for hourly ERA5 it is 24 of 48. When frame t arrives, its read cells enter at level r and all other cells start empty. The clock rule gives every live cell a target level. Each denoiser call then lowers every cell above its target by one grid level, using the standard ancestral update elementwise, and leaves the other cells untouched. A cell that reaches zero is committed: we emit it, and it stays fixed as context. We run 32 ensemble members in parallel, and the number of calls per step is set by the cell that has to descend furthest.

### Slide 9 · Three clock rules (6:30, 50 s)

Three clock rules share this sampler. The fixed-lag rule maps a cell's age linearly onto the noise grid, so every cell reaches zero at age ell; this is rolling diffusion. Wait-then-descend holds every cell at the top level, then descends B levels per step so that it commits at a deadline D; it lets readings accumulate before any denoising. Both give every cell the same wait. The information gate, in purple, keeps the descent of wait-then-descend but makes the start time per cell: hold while the gain g is above epsilon, then descend with the same budget, with a deadline at the end of the live window. We use a budget of four levels per step and sweep the lag, the deadline and epsilon over the values in the footer.

### Slide 10 · The information gate (7:20, 50 s)

The gain g is half the log ratio of P-f, the current variance of the cell, to P-s, its expected variance after the next H frames of readings, where each future cell counts with its probability pi of being read. For a linear-Gaussian model this is exactly the mutual information from slide 4. The rule is binary: hold at the top noise level while g exceeds epsilon; otherwise descend. Why hold rather than partially descend? A cell below the top level already carries a sampled value, and the denoiser treats it as evidence, so a later reading moves it less. Our first rule descended each cell to the level sigma-star where the remaining gain equals epsilon. That rule lost to the fixed schedules; the hold rule beats them. My teammate will show the numbers.

### Slide 11 · Estimating the gain with the prior (8:10, 60 s)

Both variances come from the diffusion prior. At every step we append H empty future frames and run a short look-ahead: all uncommitted cells descend on a coarse five-level grid, five denoiser calls, which gives M joint samples of the live and future frames. From the centred anomalies, P-f of a cell is the squared norm of its anomaly vector. For P-s we use an ensemble transform Kalman filter with expected coverage: every future cell counts as a reading with precision pi over r squared, and the analysis variance of the live cell is the quadratic form shown. With only 32 members we must localise. Rho is a Gaussian taper in space with a length of four cells, and kappa a Gaussian taper in time: three frames, six hours on hourly ERA5, two days on SST. Without the time taper, spurious correlations with far-future frames make every cell look worth waiting for. Each live cell needs one 32-by-32 solve, which batches well on the GPU.

### Slide 12 · One step of the sampler (9:10, 40 s)

Putting it together, one step looks like this. Append the new frame with its readings. Run the look-ahead ensemble and compute the gain for every live cell. Set the targets: hold if the gain exceeds epsilon, otherwise descend B levels, and force zero at the deadline. Run ancestral steps until every cell has reached its target. Emit the cells that reached zero. The extra cost of the gate is the five look-ahead calls per step; the fixed schedules skip that step. With that, I will hand over to [Speaker 2] for the experimental setup.

---

## Part 2 · Experimental design and test beds — Speaker 2 (about 5 min)

### Slide 13 · Questions and protocol (9:50, 55 s)

Thanks. Our experiments answer four questions. Q1: does the gate beat the best fixed schedule at the same mean wait? Q2: where does it spend its wait? Q3: which components matter? Q4: how good is the diffusion prior itself, compared with classical estimators and the sea-surface-height leaderboard? Two protocol choices keep the comparison fair. First, the point estimate. Besides the ensemble mean, we compute a commitment-time posterior mean: one denoiser call per member, with the live frames reset to their readings. This helps schedules that commit after few denoising steps, so we score every schedule with whichever estimator is better for it. Second, we compare at matched wait. We take the lower envelope over every fixed-lag and wait-then-descend setting, interpolate it at the gate's own mean wait, and report Delta, the relative change in RMSE. Negative Delta means the gate wins. Within a test bed, every schedule shares the same prior, ensemble size, noise grid and budget.

### Slide 14 · Kolmogorov flow (10:45, 45 s)

Our first test bed is Kolmogorov flow: forced two-dimensional turbulence at Reynolds number 1000, the standard controlled benchmark from score-based data assimilation. We simulate at 256 squared and store vorticity at 64 squared. We use it because everything is under our control. We design the observing systems, and because we know the equations, we can also run an ensemble Kalman smoother with the true model. There are three observing systems: one band of eight columns sweeping across the domain with 30% of its cells dropped; two such bands moving in opposite directions; and 3% of cells read at random.

### Slide 15 · ERA5 near-surface temperature (11:30, 50 s)

The second test bed is ERA5, ECMWF's global reanalysis, which is itself produced by 4D-Var assimilation and is the standard reference for past weather. We take its 2-metre temperature over the North Atlantic and Europe as the truth, and simulate the observing systems that weather services assimilate in real time. Land stations report with probability 0.5 per hour and ships with probability 0.04. Polar orbiters are sun-synchronous, with a 101-minute period and a 2400-kilometre swath, and half the swath is lost to clouds; we use either one orbiter or three. And we combine stations and orbiters. There is a coarse six-hourly version and a finer hourly version. The hourly one matters most for latency: an orbiter passes a location roughly twice a day, so the time to the next pass varies a lot from cell to cell.

### Slide 16 · SST from real satellite retrievals (12:20, 45 s)

The third test bed is real data end to end. Infrared radiometers measure sea surface temperature only under clear sky. NOAA's ACSPO L3S product puts those retrievals on a daily grid, with real cloud gaps. Gap-free Level-4 products such as MUR fill the gaps with an analysis, and that L4 step is our task. We work over the Gulf Stream at a tenth of a degree, train on MUR from 2003 to 2021, and test on real 2024 retrievals. Since there is no true field, we withhold 20% of the retrievals in 8-by-8 blocks and score only on those. Here the expected coverage is weaker information, the monthly clear-sky frequency per cell, because clouds are much less predictable than an orbit.

### Slide 17 · Sea surface height (13:05, 45 s)

The fourth test bed is sea surface height, from the 2020a ocean data challenge. Altimeters measure height only along nadir tracks, tens to hundreds of kilometres apart, repeating every ten days or more; SWOT adds a 120-kilometre-wide swath. The truth is the NATL60 high-resolution simulation over the Gulf Stream, and the readings are pseudo-observations along four real altimeter tracks, optionally plus SWOT. The score mu is one minus the normalised RMSE, so higher is better, and there is a public leaderboard including the operational DUACS product and 4DVarNet. One difficulty: the evaluation period is autumn 2012 and our prior trains on 2013.

### Slide 18 · Reference estimators and training (13:50, 45 s)

Finally, what we compare against. Within each test bed, the fixed-lag and wait-then-descend schedules use exactly the same prior as the gate, so the comparison isolates the commit rule. To place the prior itself we use two classical references. One is optimal interpolation with the full space-time covariance of the training data, solved exactly with conjugate gradients: the best linear estimator under that covariance. The other, on Kolmogorov only, is an ensemble Kalman smoother running the true equations with 64 members, a perfect-model reference. All priors are 3-D U-Nets trained with AdamW. The SSH prior gets extra training with random large-scale offsets, which [Speaker 3] will come back to. Over to [Speaker 3] for the results.

---

## Part 3 · Results and conclusion — Speaker 3 (about 8 min)

### Slide 19 · Error against mean wait (14:35, 60 s)

Thanks. This is the main result: error against mean wait on four test beds. Grey is fixed lag, orange is wait-then-descend, blue is our gate; lower and further left is better, and each point is one setting of the lag, the deadline or epsilon. On Kolmogorov flow with one swath, the blue curve lies below both fixed schedules over its whole range. For example, the gate reaches an RMSE of 0.80 at a mean wait of 9.8 frames, while the best fixed schedule only reaches 0.87 after 15 frames: lower error with a shorter wait. Hourly ERA5 with one orbiter and six-hourly ERA5 with stations show the same pattern with smaller margins. On SST with real clouds, the gate helps at short waits and ties at long ones. Also note that orange is a strong baseline in its own right: holding cells before descending already beats descending right away.

### Slide 20 · Clocks win most where passes are predictable (15:35, 60 s)

This chart summarises Delta at epsilon 0.03 on all observing systems; bars to the left mean the gate is better. The pattern matches the motivation. The largest gains come from observing systems with predictable passes and long gaps: 12% with one swath on Kolmogorov, 5.7% with one orbiter on hourly ERA5, and 5.3% with the station network on six-hourly ERA5. When coverage is dense, with two swaths, three orbiters, or stations plus orbiters, every cell is observed soon, waiting is worth about the same everywhere, and the gate behaves like a fixed schedule: within about one to three percent. SST ties at this setting; its gain shows up at short waits, about 6% at a wait of 2.8 days. SSH with four altimeters is the one case where this setting is worse, by 3.6%; with SWOT it is slightly better.

### Slide 21 · Where the clock waits: Kolmogorov (16:35, 60 s)

So what does the gate actually do? Here we bin cells by how many frames until their next reading, at a mean wait of about six to seven frames. On the left is the wait of every cell along one grid row over time, with the observed cells outlined: you can see the wait follow the swath. In the middle, the mean wait per bin. Cells observed right now commit after about two frames, because they already have their reading. Cells that the swath reaches three to ten frames later wait seven to eight frames, long enough for the pass to arrive before they commit. Cells beyond the next pass commit earlier again, because waiting buys little. On the right, the error per bin is lower than both fixed schedules in every bin, even where the gate waits less: for cells observed now, the error drops from 0.37 to 0.27.

### Slide 22 · Where the clock waits: a real orbit (17:35, 40 s)

The same mechanism shows up with a realistic orbit. On hourly ERA5 with one polar orbiter, at a mean wait of 12 hours, we bin by hours to the next expected pass. Cells one to two hours before a pass wait longest, about 15 hours, against 12 for the fixed schedule, and the error is lower or equal in every bin. Because the gate plans with expected coverage, it also waits for passes whose readings clouds later remove. The next slide shows that this costs almost nothing.

### Slide 23 · Ablations (18:15, 60 s)

Four ablations. First, if we give the gate the realised coverage, which no streaming system knows in advance, instead of the expected coverage, Delta changes from minus 11.8 to minus 11.9 percent. So orbit geometry and reporting rates are enough. Second, hold versus partial descent: on hourly ERA5 with one or three orbiters, the hold rule wins 2 to 6 percent, while the sigma-star rule loses 8 to 24 percent. Holding at full noise is the key design choice. Third, the descent budget: with a larger budget, more of each wait is spent holding, and the gain on one swath grows from 7 to 12 percent at B equals 2 to as much as 25 percent at B equals 8. Fourth, the point estimate: at lag zero the posterior mean cuts the error of the fixed schedule from 2.66 to 1.71, which is why we always score each schedule with its better estimator.

### Slide 24 · The prior beats classical mapping (19:15, 70 s)

Now Q4: how good is the prior itself? On the left, error after a long wait. Against optimal interpolation with the full training covariance, the diffusion prior is two to three and a half times more accurate on Kolmogorov flow, for example 0.80 against 2.37 with one swath, and 4 to 15 percent more accurate on hourly ERA5. The gap is largest on the turbulent flow, whose vortices and filaments a Gaussian prior smooths away. The perfect-model smoother is better still, since it integrates the exact equations; it marks a ceiling. On SST, OI is 6% better on held-out retrievals. On the right is the SSH challenge. Our posterior mean reaches mu of 0.912 with four altimeters and 0.933 with SWOT: above the challenge's OI baseline, level with our tuned OI, and close to the operational DUACS product, though below 4DVarNet. Getting there required fixing the shift between the 2013 training year and the 2012 test period: continued training with random large-scale offsets raised mu from 0.894 to 0.912, with the checkpoint chosen on December 2012, outside both training and test.

### Slide 25 · What we found (20:25, 50 s)

To conclude. A per-cell noise level turns the question of when to commit into a clock per cell, and readings enter the same noise map at their measurement noise, so one denoiser forecasts, filters and smooths. The information gate measures the value of waiting with the prior's own look-ahead ensemble and the known coverage, and holds each cell at full noise until the readings it waits for arrive. At equal mean wait it gains 12 to 13 percent under one swath, 4 to 6 percent with one orbiter on hourly ERA5, and 3 to 7.5 percent for a six-hourly station network, and ties when coverage is dense. And the diffusion prior is clearly stronger than linear estimation on the same training data.

### Slide 26 · Next steps (21:15, 55 s)

Several directions follow. First, short waits: below about four hours on hourly ERA5, every diffusion schedule is behind OI, because samples committed after few denoising steps make poor context; faster or distilled samplers and better commitment-time estimators should help. Second, the gap to the perfect-model smoother on Kolmogorov suggests hybrid priors that include a dynamical model or a learned emulator. Third, the SSH results show sensitivity to the shift between training and test years, which calls for more data and shift-aware augmentation. Fourth, the five look-ahead calls could be amortised by a small network that predicts the gain. And finally, we want to run on real station records and real along-track altimetry, and to treat the gate formally as an optimal stopping rule. Thank you, and we are happy to take questions.

(End at about 22:10; the remaining time is buffer for transitions.)
