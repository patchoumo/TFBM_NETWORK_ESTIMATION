# TFBM-I likelihood benchmarks

Three estimators for TFBM-I (Meerschaert & Sabzikar 2013): the exact Gaussian MLE, the
standard Whittle estimator (`whittle`) and the debiased Whittle estimator (`dwhittle`,
Sykulski et al. 2019). The module also computes Cramér–Rao bounds. The estimators are meant
to be compared with the neural estimator on the same Monte Carlo paths.

**Use `mle` and `dwhittle` as the benchmarks.** The standard Whittle estimator is badly
biased for TFBM-I. The increment spectral density satisfies f(0) = 0, with f ∝ w² for
w ≪ λ, so periodogram leakage swamps the low frequencies: at λ = 1, I/f ≈ 70 at j = 1. In
validation at H = 0.85, λ = 1, standard Whittle gave a mean H_hat of 0.67, with an sd 2.2×
the CRLB. It is kept only to document this failure.

## Files
| file | purpose |
|---|---|
| `tfbm1_benchmarks.py` | library: `tfgn_acov`, `tfgn_spectral_density_{fft,alias}`, `durbin_levinson`, `profile_loglik`, `mle_tfbm1`, `whittle_tfbm1`, `fisher_exact`, `fisher_whittle`, `crlb_tfbm1`, `simulate_tfbm1_increments` |
| `run_tfbm1_benchmarks.py` | driver: regenerates the pipeline's MC paths and runs MLE and Whittle on them |
| `validate_tfbm1_benchmarks.py` | validation: checks estimator sd against the CRLB on simulated paths, and writes the CRLB table |
| `crlb_tfbm1_n4095.csv` | CRLB sds for the 16-cell grid (n = 4095, sigma2 a nuisance) |
| `validation_tfbm1.csv` | raw output of the validation run |

## Model and parametrisation
Increments X_k = B(k+1) − B(k), for k = 0..4094, with r(k) = sigma2 · ½ Δ²V(k). Both estimators
profile out sigma2 and optimise over (H, log λ) in the box H ∈ [0.01, 0.99] and
λ ∈ [1e-3, 1.5]. Hitting either bound is reported (`H_at_bound`, `lam_at_bound`).
Small values of λ (1e-3) are often only weakly identified at n = 4095, because λ·n ≈ 4.
In that case the MLE often sits on the lower bound for λ. Report bias and rmse together with
the boundary frequency.

## Usage
```bash
# all 16 cells, 5000 paths per cell, both methods
python benchmarks/run_tfbm1_benchmarks.py --n-mc 5000 --workers 32 --out-dir results_bench
# subset of cells, resumable
python benchmarks/run_tfbm1_benchmarks.py --cells 1,6,11,16 --n-mc 1000 --resume
# self-test without the pipeline (exact circulant simulator)
python benchmarks/run_tfbm1_benchmarks.py --internal-sim --n-mc 4 --cells 6 --workers 2
```
Options: `--methods mle,whittle,dwhittle` (default: all three), `--mle-start whittle|grid` (the default `whittle` uses the
Whittle estimate plus a 4×3 likelihood grid as starts; `grid` uses a 7×6 grid
independently of Whittle, which is about 1.5–2× slower and gives the same optima in tests), and
`--whittle-spectral alias|fft`.

The driver imports `tfbm_estimation_v2` from the parent folder. It requires
`CFG.TFBM_TYPE == 1`. For cell i (H outer loop, λ inner loop) it calls
`generate_paths(H, lam, n_MC, seed=derived_seed(60, i))`, which is the same as `mc_eval_cell`. It
uses `np.diff` on the raw paths. Worker processes are started with `spawn` and never import torch.

## Runtime per path (n = 4095, one core)
Measured on a slow 2-vCPU container. A modern workstation core is about 2–3× faster.
* Debiased Whittle: about 0.8–1.8 s.
* Standard Whittle (`alias`): about 0.6–1 s (120–170 spectral evaluations of about 4 ms each).
  The `fft` variant gives the same estimates but is about 8× slower.
* Exact MLE: about 3–6 s (45–90 likelihood evaluations of about 50 ms each, using O(n²)
  Durbin–Levinson with numba). The numpy fallback is about 1.5× slower.
* Full grid (16 cells × 5000 paths): MLE needs about 60–100 core-hours and Whittle about
  12 core-hours. Consider `--n-mc 1000` for the MLE.

## Outputs
`benchmarks_tfbm1_raw.csv` has the columns cell, rep, H_true, lam_true, method, H_hat,
lam_hat, sigma2_hat, converged, H_at_bound, lam_at_bound, n_evals and seconds. Rows are
appended after each cell.

`benchmarks_tfbm1_summary.csv` has one row per (cell, method) with:
* the mean, sd, bias and rmse of H and λ;
* the bias, sd and rmse of log λ;
* the fractions of paths that converged or hit a bound;
* `crlb_sd_H`, `crlb_sd_loglam` and `crlb_sd_lam_delta`, from the Whittle-approximate Fisher
  information with sigma2 as a nuisance;
* `crlb_exact_*`, from the exact Fisher information. These are read from
  `crlb_tfbm1_n4095.csv`, and **should be preferred**. For H the exact and Whittle values
  agree to within 1%. For log λ the Whittle value understates the sd by 0.3–5% when λ ≥ 0.01,
  but by 21–34% when λ = 0.001.

## Numerical notes
* V(t) cancels catastrophically for small λt. For λt ≤ 1 the code uses the analytic
  small-argument series, with the constant cancelled exactly, and differences it term by
  term to get r(k). For λ(k−1) > 1 it uses Δ²[z^H K_H(z)] directly. Against mpmath (50
  digits), V has a relative error ≤ 3e-14. The error in r(k) is ≤ 1e-12 except at lags
  k > 1/λ when λ ≤ 1e-3, where it is up to about 1e-8 relative (and below 1e-11·r(0)).
* The FFT spectral density uses K = max(8n, 40/λ) lags. Increasing K by 4× changes f by
  ≤ 4e-10. Using K/8 instead gives errors up to 3e-3 when λ = 1e-3, so K must scale like
  1/λ. The FFT and alias results agree to ≤ 1.2e-7 relative over the whole box.
* f(0) = 0 for TFBM-I increments: the process B is the difference of a stationary process.
  So f(w) ∝ w² for w ≪ λ. Whittle uses the frequencies j ≥ 1 only.
* When λ = 1e-3, sd(log λ) is between 0.67 and 1.65 under the CRLB, while the box only
  allows log λ ≥ log 1e-3. The bound is therefore not attainable there. Expect many hits on
  the lower bound and a non-Gaussian, truncated distribution for log λ_hat.
* When λ = 1, H is weakly identified: sd(H) ≈ 0.09 and corr(H, log λ) ≈ 0.96. Estimates of
  H near 0.85 are therefore truncated at 0.99, which can push the empirical sd below the
  CRLB.
