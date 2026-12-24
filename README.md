# Feature-based neural estimation for tempered fractional Brownian motion

Estimate the Hurst parameter $H$ and tempering parameter $\lambda$ from a single regularly sampled path of tempered fractional Brownian motion (TFBM). Choose the process type before estimation. TFBM-I and TFBM-II each have a separately trained residual neural network.

Both networks use 52 multiscale features to predict $H$ and $\log\lambda$. The study compares the neural network (NN), exact Gaussian maximum likelihood (MLE), and debiased Whittle (dWhittle) estimators on the same simulated paths.

## How the code works

### Neural estimation

`tfbm_estimation_v2.py` runs four steps.

1. **Simulate paths.** Sample parameter pairs and generate trajectories for the selected process.
2. **Extract features.** Compute 11 increment autocorrelations, 10 log detrending moving-average statistics, 11 log time-averaged mean squared displacement statistics, 16 log $p$-variation statistics, and four measures of slope and changes in slope across scales.
3. **Calibrate and train.** Estimate feature means and standard deviations on a separate calibration sample. Train on fresh simulations with a bounded output for $H$ and a linear output for $\log\lambda$. Select the checkpoint using validation performance.
4. **Predict and evaluate.** Apply the saved preprocessing and normalization to new paths. Exponentiate the predicted log tempering parameter to recover $\lambda$. Evaluate all three targets on the Monte Carlo grid.

Each run saves its configuration, provenance, training history, checkpoint, calibration statistics, and Monte Carlo results. Use `predict_paths()` with the saved model and calibration statistics to estimate parameters from raw paths.

### Simulation package

`tfbm.zip` contains simulator version `2.0-oct2026`.

| File in `tfbm/` | Purpose |
|---|---|
| `TFBM.py` | Validates parameters, constructs the covariance matrix, and generates paths or increments. |
| `TFBM1.py` | Defines the Type I process and its covariance. |
| `TFBM2.py` | Defines the Type II process and uses `mpmath` for selected covariance evaluations. |
| `approx.py` | Computes Wood–Chan circulant embedding eigenvalues and samples Gaussian increments by FFT. |
| `__init__.py` | Exposes the simulator classes. |

### Likelihood benchmarks and paired comparisons

`benchmarks.zip` contains the estimation and comparison modules. The manuscript uses `mle` and `dwhittle`. Standard `whittle` is also available for diagnostics.

| File in `benchmarks/` | Purpose |
|---|---|
| `tfbm1_benchmarks.py` | Computes Type I increment covariances, spectra, and Fisher information and fits Gaussian MLE and Whittle estimators. |
| `tfbm2_benchmarks.py` | Implements the same calculations for Type II increments. |
| `run_tfbm1_benchmarks.py` | Runs Type I comparisons. |
| `run_tfbm2_benchmarks.py` | Runs Type II comparisons. |
| `mc_benchmark_runner.py` | Regenerates and verifies paths against a saved NN run, compares estimates, and optionally times serial execution. |
| `mc_comparison.py` | Defines the shared grid, hashes raw paths, aligns estimates, and computes Monte Carlo standard errors and paired RMSE differences. The NN pipeline also imports this module. |
| `validate_tfbm1_benchmarks.py` | Checks Type I estimators on simulated data and tabulates Cramér–Rao variance bounds. |
| `validate_tfbm2_benchmarks.py` | Checks Type II estimators and tabulates bounds, with an option for exact Gaussian bounds. |

## Getting started

The study used Python 3.10 with NumPy, SciPy, mpmath, pandas, PyTorch, and threadpoolctl. Numba accelerates exact Gaussian likelihood calculations.

From the repository root, extract the archives if the two directories are absent.

```bash
unzip tfbm.zip -d tfbm
unzip benchmarks.zip -d benchmarks
```

Make `mc_comparison.py` importable in the current shell.

```bash
export PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
```

### Train and evaluate the neural estimators

Run the command for the desired process type. Add `--smoke` for a quick pipeline check.

```bash
python tfbm_estimation_v2.py --type 1 --results-root ./submission_runs
python tfbm_estimation_v2.py --type 2 --results-root ./submission_runs
```

### Run the likelihood comparisons

Replace each `path/to/...` placeholder with the actual run directory created under `submission_runs/`.

```bash
python benchmarks/run_tfbm1_benchmarks.py \
  --pipeline-dir . --nn-run path/to/type1_run \
  --methods mle,dwhittle --n-mc 5000 --out-dir paired_tfbm1
python benchmarks/run_tfbm2_benchmarks.py \
  --pipeline-dir . --nn-run path/to/type2_run \
  --methods mle,dwhittle --n-mc 1000 --out-dir paired_tfbm2
```

`--pipeline-dir .` points to the repository root. Each `--nn-run` supplies the reference paths and predictions. The value of `--n-mc` sets the number of paths per parameter setting. Add `--nn-timing-paths 10` to time ten NN predictions per setting.

Outputs include raw estimates, summaries by setting, paired differences, and path verification results. Timing runs also save per-path times and summaries.

## Simulation design

Each path contains 4,096 observations and 4,095 unit-spaced increments. Both processes use $H$ values of 0.15, 0.35, 0.65, and 0.85.

| Process | Tempering values | Settings | Paired paths per setting |
|---|---|---:|---:|
| TFBM-I | 0.001, 0.01, 0.1, 0.3, 0.6, 1.0 | 24 | 5,000 |
| TFBM-II | 0.001, 0.01, 0.1, 1.0 | 16 | 1,000 |

All three methods use identical paths within each setting. Raw path fingerprints verify the pairing before preprocessing. For Type II, use only the first 1,000 of the 5,000 NN predictions per setting (replicates 0–999).

The study reports bias and root mean squared error (RMSE) for $H$, $\lambda$, and $\log\lambda$. Mean RMSE gives each setting equal weight. Monte Carlo standard errors for RMSE differences account for the pairing.

## Reported training runs

Both primary runs used master seed `1234` and sampled $\log\lambda$ uniformly between $\log(0.001)$ and $\log(1.5)$.

| Process | Batch size | Calibration paths | Validation paths | Epochs completed | Selected epoch |
|---|---:|---:|---:|---:|---:|
| TFBM-I | 64 | 8,192 | 13,107 | 36 | 26 |
| TFBM-II | 16 | 8,192 | 3,277 | 50 | 40 |

## Main findings

### TFBM-I estimation accuracy

Across the eight settings with $\lambda=0.01$ or $0.1$, mean RMSE for $H$ was **0.01254 for the NN and 0.01233 for exact MLE**. The two methods also had similar RMSE for $\lambda$. Compared with dWhittle, the NN had similar Hurst RMSE and lower tempering RMSE on both the original and log scales.

Across the eight settings with $\lambda=0.3$ or $0.6$, exact MLE had the lowest mean RMSE for all three targets. For the original 16 Type I settings, the manuscript also reports square roots of exact Gaussian Cramér–Rao variance bounds as standard deviation benchmarks for unbiased estimators.

### TFBM-I computation time

| Method | Mean time per path on one CPU thread |
|---|---:|
| Trained NN | 3.30 ms |
| Debiased Whittle | 0.712 s |
| Exact Gaussian MLE | 1.443 s |

NN timing includes preprocessing, feature extraction, normalization with saved calibration statistics, and inference. It excludes offline training and path generation.

### TFBM-II tempering bias

At $\lambda=1.0$, the NN tended to underestimate tempering, especially at $H=0.35$ and $H=0.65$, the tested values closest to one-half. At exactly $H=1/2$, TFBM-II reduces to Brownian motion for every $\lambda$. The path distribution therefore cannot identify $\lambda$ at that point.

## Private review copy

Private review copy for the December 18, 2026 manuscript. Keep private pending coauthor review. Review.md uses printed page numbers. The original logs contain host names and local paths. Review these before publication.

### Rebuild the tables

Run from this directory in a fresh Python environment. The audit used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. No GPU is needed for table generation.

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3
    OPENBLAS_NUM_THREADS=3 python table4.py
    python results.py
    python supplement.py

| Table | Script and output | Inputs |
|---|---|---|
| 1 | supplement.py → table1.csv | Feature constants in tfbm_estimation_v2.py |
| 2 | results.py → table2.csv | Arithmetic means of cell RMSEs from raw estimates |
| 3 | results.py → table3.csv | Paired influence values, independent cells, unrounded differences |
| 4 | table4.py → table4.csv | benchmarks/tfbm1_benchmarks.py, exact 4095-increment Gaussian Fisher with nuisance log variance. Multiply log-scale SD by λ. No saved inputs required. |
| 5 | results.py → table5.csv | Three paired folders, serial_timing_raw.csv. Compare NN within session. |
| 6–8 | results.py → appendixB.csv | Type I, H, lam, loglam in that order |
| 9–11 | results.py → appendixB.csv | Type II, same order, rep 0 through 999 only |

The main estimates come from I and II (mc_grid_raw.csv) and paired_tfbm* (benchmarks_*_raw.csv). Do not substitute the full 5000-path Type II NN summary. supplement.py checks source hashes and recomputes seed_means.csv. The root also includes the three-seed and seed-1234 statistics CSVs and the additional CRLB CSV. Their identity with specific email attachments is unconfirmed.

For optional PDF comparison run pdftotext -layout Updated_PreSubmission.pdf paper.txt and python check.py paper.txt. comparison.csv records the printed and computed values. The parser assumes this edition and table order. Page indices start at 1. Both halves of Table 4 are checked.

### Original experiments

Use the archived provenance.json and run_config.json for each run. The training environment used Python 3.10.2, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, mpmath 1.3.0 and PyTorch 2.5.1 with CUDA 12.1. Use an A100 for comparable training. Install numba for accelerated likelihoods. Run in a separate output directory. Load only trusted checkpoints.

    export PYTHONPATH="$PWD:$PWD/benchmarks"
    python seeds/tfbm_estimation_v2.py --type 1 --seed 1234 --workers 12 --results-root new/I
    python tfbm_estimation_v2.py --type 2 --seed 1234 --workers 12 --results-root new/II
    python seeds/replay.py 2021 --results-root new/extra
    python seeds/replay.py 2027 --results-root new/extra
    python benchmarks/run_tfbm1_benchmarks.py --pipeline-dir . --nn-run I --n-mc 5000 --nn-timing-paths 10 --out-dir new/pairedI
    python benchmarks/run_tfbm2_benchmarks.py --pipeline-dir . --nn-run II --n-mc 1000 --methods mle --nn-timing-paths 10 --out-dir new/pairedII_mle
    python benchmarks/run_tfbm2_benchmarks.py --pipeline-dir . --nn-run II --n-mc 1000 --methods dwhittle --nn-timing-paths 10 --out-dir new/pairedII_dw

tfbm/ implements simulation. Both training sources contain preprocessing, features, network, training and evaluation. Only Type II defaults and comments differ. I and II contain original weights and calibration. independent_seed_runs holds both extra checkpoints. seeds/original_paths.csv.gz holds path fingerprints. seeds/run_paired_seed.py and historical_notes.md are earlier templates for different seeds. replay.py is a reconstructed launcher for the recorded seeds and training hash, not the original Nova launcher. It has not been GPU-tested. Run the benchmark commands against the archived runs as shown or point --nn-run to a new matching run. New wall times depend on hardware. The table scripts read archived paths by default.

### Updated manuscript and supplementary plot
The editable Overleaf project is not included. Review.md gives the review for this edition. The PDF has no numbered figures. To recreate the additional PDF and PNG plots, install matplotlib and run python plot_results.py after results.py. Each column holds H fixed and each row shows errors for one target. Horizontal positions are equally spaced categories.

For an integrity check, run sha256sum -c SHA256SUMS before regenerating outputs. Small floating-point or formatting differences may change file hashes after regeneration.

## Maintainers

Contact Prosper Aimé Tchoumo or Farzad Sabzikar about the code or simulation design. For questions about the results, open a GitHub issue in the repository.
