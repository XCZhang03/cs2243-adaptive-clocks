# SSH 2020a: one-shot scores (python -m adc.ssh_offline)

Challenge metric mu (higher is better). "eval" = official period 2012-10-22..12-02 on the
challenge grid; "val" = 2012-12-03..2013-01-01 on the 0.05 deg grid (ADC_DAY0=63 ADC_NDAYS=30).
pastN = number of past days in the 32-frame window (8 leading empty frames, the rest future).

| estimator | eval 4nadir | eval +SWOT | val 4nadir | val +SWOT |
|---|---|---|---|---|
| OI, Gaussian 1 deg / 7 d | 0.9088 | 0.9367 | 0.9044 | 0.9359 |
| OI, Gaussian 0.5 deg / 5 d | 0.8657 | 0.8995 | | |
| v1 tweedie past16 | 0.8097 | 0.9011 | | |
| v2 tweedie past12 | 0.8764 | 0.9085 | | |
| v3 it6000 tweedie past12 | 0.8921 | 0.9245 | 0.9156 | 0.9401 |
| v3 it6000 tweedie past16 | 0.8941 | 0.9239 | 0.9181 | 0.9396 |
| v3 final (30k, high lr) past12 | 0.8704 | 0.9064 | | |
| ft_aug0 past12 | 0.9109 | 0.9318 | 0.9252 | 0.9433 |
| ft_aug0 past16 | 0.9082 | 0.9288 | 0.9247 | 0.9408 |
| ft_aug0.2 past12 | 0.9135 | 0.9326 | 0.9269 | **0.9440** |
| ft_aug0.2 past16 | 0.9123 | 0.9323 | **0.9276** | 0.9424 |
| ft_aug0.4 past12 | 0.9161 | 0.9360 | 0.9259 | 0.9435 |
| ft_aug0.4 past16 | 0.9141 | 0.9349 | 0.9273 | 0.9417 |

Selected on val: ft_aug0.2 (past16 for 4nadir, past12 for +SWOT) -> eval 0.912 / 0.933.
