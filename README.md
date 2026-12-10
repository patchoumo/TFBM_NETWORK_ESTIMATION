#Feature-based neural estimation for tempered fractional Brownian motion

This project estimates the Hurst parameter \(H\) and the tempering parameter \(\lambda\) from a single regularly sampled trajectory of TFBM-I or TFBM-II. Separate residual neural networks use the same 52 multiscale features and estimate \(H\) and \(\log\lambda\). The simulation study compares the neural estimator (NN) with exact Gaussian maximum likelihood (MLE) and debiased Whittle estimation (dWhittle).

## Project files

| File or directory | Contents |
| --- | --- |
| TFBM_Results_Package.zip | Common-path estimates, summary CSVs, and run archives for the comparisons reported in the manuscript. |
| tfbm_estimation_v2.py | NN training, prediction, and Monte Carlo evaluation source. |
| benchmarks.zip | Benchmark runners, supporting routines, and the source CRLB table. |
| tfbm.zip | TFBM-I and TFBM-II simulator package, version 2.0-oct2026. Extract its contents into a directory named tfbm beside the estimator script. |

The SHA-256 hashes of all five source files in tfbm(4).zip match the hashes recorded in both reported training runs.

### Run archives

| Uploaded archive | Role |
| --- | --- |
| tfbm_type1_seed1234_20261130_202638_424510.zip | Type I NN checkpoint, calibration, training history, and Monte Carlo output |
| tfbm_type2_seed1234_20261201_093129_536317.zip | Type II NN checkpoint, calibration, training history, and Monte Carlo output |
| paired_tfbm1.zip | Completed Type I paired MLE and dWhittle results |
| paired_tfbm2_mle.zip | Completed Type II paired MLE results |
| paired_tfbm2_dwhittle.zip | Completed Type II paired dWhittle results |

paired_tfbm2.zip contains run metadata. The completed Type II estimates, paired summaries, and timing files are in the separate MLE and dWhittle archives listed above.

# Simulation design

Each trajectory has 4,096 observations and 4,095 unit-spaced increments. The four true Hurst values are 0.15, 0.35, 0.65, and 0.85. The shared tempering grid is 0.001, 0.01, 0.1, and 1.0. Type I also includes 0.3 and 0.6, yielding 24 Type I cells and 16 Type II cells.

All three methods use 5,000 common paths per Type I cell and 1,000 common paths per Type II cell. Type II uses replications 0–999 of the archived 5,000 NN predictions per cell. The paired benchmark manifests tie the benchmark results to the archived NN predictions. The archived path checks compare raw trajectory fingerprints before preprocessing.

# Reported training runs

| Experiment | Batch size | Calibration paths | Validation paths | Epochs completed | Selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| TFBM-I, November 30–December 1 | 64 | 8,192 | 13,107 | 36 | 26 |
| TFBM-II, December 1–3 | 16 | 8,192 | 3,277 | 50 | 40 |

Both runs used master seed 1234 and the baseline log-uniform tempering distribution on [0.001, 1.5]. The SHA-256 of tfbm_estimation_v2(6).py matches the Type II training provenance. The Type I sampling distribution is confirmed by the author.

## Exact TFBM-I Cramér–Rao lower bounds

The exact bounds used in manuscript Table 6 are in **tfbm1_exact_crlb.csv** at the root of **TFBM_Results_Package.zip**. In **benchmarks.zip**, the source is **.ipynb_checkpoints/crlb_tfbm1_n4095-checkpoint.csv**. The leading dot means the folder may be hidden after extraction.

Use **sd_H_exact**, **sd_lam_exact**, and **sd_loglam_exact** for the square-root variance bounds. The file covers the 16 original Type I cells, with 4,095 increments per path. The archived Type I paired and benchmark summaries include approximate Whittle bounds in `crlb_sd_*`. Their `crlb_exact_*` fields are empty.

# Results files

Extract TFBM_Results_Package.zip. The manuscript comparisons can be checked directly from the saved estimates, without retraining or regenerating simulated paths.

- **tfbm1_common_path_estimates.csv** and **tfbm2_common_path_estimates.csv** contain the aligned predictions. Match the methods on cell and zero-based replication index and check the true parameters.
- **cell_errors.csv** contains means, sample standard deviations, signed biases, RMSEs, and delta-method Monte Carlo standard errors for \(H\), \(\lambda\), and \(\log\lambda\).
- **grouped_mean_cell_rmse.csv** averages cell RMSEs with equal weight inside the stated tempering group. The moderate subset is also included in the broader group with \(\lambda\leq0.1\).
- **paired_rmse_differences.csv** records RMSE of method A minus RMSE of method B, with paired standard errors and pointwise approximate Monte Carlo intervals.
- **path_verification.csv** contains the archived fingerprint checks.
- **serial_timing_raw.csv** and **serial_timing_summary.csv** contain elapsed seconds per path. Type II timing sessions are retained separately.
- **tfbm1_exact_crlb.csv** contains the exact Gaussian Fisher-information references on the original Type I grid. The manuscript presents their square-root variance bounds for unbiased estimators.
- **original_runs/** contains the neural checkpoints, calibration values, training histories, raw Monte Carlo outputs, and completed benchmark runs.

## Main results

For TFBM-I at \(\lambda=0.01\) and \(0.1\), the NN is close to exact MLE in mean cell RMSE for \(H\) and original-scale \(\lambda\). Relative to dWhittle, it gives similar Hurst RMSE and lower tempering RMSE on both scales in that regime. Exact MLE has the lowest mean RMSE on all three scales at the added TFBM-I values of 0.3 and 0.6.

Across the Type I timing grid, mean elapsed time per path on one CPU thread was 3.30 ms for NN, 0.712 s for dWhittle, and 1.443 s for exact MLE. The NN timing includes preprocessing, feature extraction, standardization with saved calibration moments, and prediction. Training and path generation are outside that measurement.

For TFBM-II at \(\lambda=1\), the NN shows downward tempering bias, strongest at the tested \(H\) values closest to \(1/2\). At \(H=1/2\), TFBM-II reduces to Brownian motion for every \(\lambda\).
