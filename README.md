# Feature-based neural estimation for tempered fractional Brownian motion

This repository has code for the TFBM Neural Network Estimation, which is about figuring out the Hurst parameter $H$ and the tempering parameter $\lambda$. It does this using a single regularly sampled path from tempered fractional Brownian motion, either Type I (TFBM-I) or Type II (TFBM-II). The code helps estimate these parameters from this data.

We train a residual neural network for each type of process. These networks look at the same 52 features from different scales and try to predict two important parameters: $H$ and $\log \lambda$. In a simulation study, we compare how well this neural network (NN) works against two other methods: exact Gaussian maximum likelihood (MLE) and debiased Whittle estimation (dWhittle), using the same simulated data for all three.

## How the code works

### Neural estimation

`tfbm_estimation_v2.py` runs the neural estimation pipeline:

- **Simulate trajectories.** We need to pick some parameter values, create some simulated paths, and get them ready for the next step where we pull out the important features.

- **Extract key details from the data.** We need to calculate 11 increment autocorrelations, 10 log detrending moving-average statistics, 11 log time-averaged mean squared displacement statistics, 16 log $p$-variation statistics, and four statistics that look at slopes and changes in slope at different scales.

- **Get it just right and teach the system.** First, look at some separate data to figure out the average and spread of each feature. Then, use fresh simulated data to teach the residual network. The network uses a bounded output for $H$ and a linear output for $\log \lambda$. Pick the best version of the system based on how well it does on the validation test.

- **Predict and evaluate.** Take the new paths and get them ready like you did before. Then, use the model to make a prediction and convert the predicted $\log \lambda$ back to $\lambda$. After that, check how well the model did by looking at $H$, $\lambda$, and $\log \lambda$ on the Monte Carlo grid.

The script stores the setup for a run, what led to the results, the history of training, the trained model, how features are adjusted, and the outcomes from Monte Carlo tests. The `predict_paths()` function uses a model that's already been set up and its adjustment values to work with raw data from paths.

### Simulation package

`tfbm.zip` has version `2.0-oct2026` of the simulator package. You need to extract this into a folder called tfbm.

| File | What it does |
| --- | --- |
| `TFBM.py` | This script sets up a shared interface for the simulator. It checks parameters are correct, builds a covariance matrix, and generates paths or increments. |
| `TFBM1.py` | This script defines the Type I process and also does some covariance calculations. |
| `TFBM2.py` | This script defines what's called a Type II process. It also does some covariance calculations. These calculations even use mpmath for certain evaluations. |
| `approx.py` | This script uses the Wood–Chan method to create a special kind of embedding. It then calculates the eigenvalues of this embedding and uses them to generate random Gaussian increments, which it does quickly using a technique called FFT-based sampling. |
| `__init__.py` | This file lets you use the simulator classes when you import from the tfbm package. |

### Likelihood benchmarks and paired comparisons

`benchmarks.zip` has all the code for calculating likelihood, running Monte Carlo tests, and checking results.

| File | What it does |
| --- | --- |
| `tfbm1_benchmarks.py` | This script does a few key things: it calculates the covariance and spectrum of Type I increments, fits the model using exact Gaussian MLE and Whittle estimators, and calculates Fisher information. |
| `tfbm2_benchmarks.py` | This script does the same calculations for Type II using the Type II increment model. |
| `run_tfbm1_benchmarks.py` | This script runs the benchmark pipeline that everyone uses for Type I. |
| `run_tfbm2_benchmarks.py` | This script runs the shared benchmark pipeline for Type II. |
| `mc_benchmark_runner.py` | This script handles the simulation and makes sure the results match up. It takes a directory from a previous run, checks the new paths against the old ones, and compares the estimates on those shared paths. It can also measure how long things take to run one after the other. |
| `mc_comparison.py` | This script sets up a grid to compare things, makes sure paths are correct by hashing the raw data, lines up estimates based on shared paths, and calculates Monte Carlo standard errors and paired RMSE differences. The NN script also uses this module. |
| `validate_tfbm1_benchmarks.py` | This script checks how the Type I estimator works with simulated data and creates a table of Cramér–Rao lower bounds for the variances of unbiased estimators. |
| `validate_tfbm2_benchmarks.py` | This script checks how the Type II estimator works and creates a table to show the Cramér–Rao lower bound. It also gives you the option to find the exact Gaussian bounds. |

The manuscript uses two main methods to compare things: mle and dwhittle. We also have some benchmark modules that use the standard whittle method to help us check how things are working.

## Getting started

The study used Python 3.10 along with some other tools like NumPy, SciPy, mpmath, pandas, PyTorch, and threadpoolctl. It also used Numba to speed up the exact Gaussian likelihood calculations.

Start in the main repository folder and extract the two code archives into their own separate folders.

```bash
unzip tfbm.zip -d tfbm
unzip benchmarks.zip -d benchmarks
```

To get the estimator to work, you need to add the benchmark directory to Python's list of places it looks for modules. This way, it can find and import the `mc_comparison.py` file. You can do this by running a command in Bash:

```bash
export PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
```

### Train and evaluate the neural estimators

To get started, you need to run a command that matches the type of process you're interested in learning more about.

```bash
python tfbm_estimation_v2.py --type 1 --results-root ./submission_runs
python tfbm_estimation_v2.py --type 2 --results-root ./submission_runs
```

`--type` is used to choose the process, and `--results-root` is where you set the main folder for the output. If you want to do a quick test of the training and evaluation, just add `--smoke`.

### Run the likelihood comparisons

When you're done with the NN runs, go back and swap out each `path/to/...` argument with the actual run directory that was created in the `submission_runs/` folder.

```bash
python benchmarks/run_tfbm1_benchmarks.py \
  --pipeline-dir . --nn-run path/to/type1_run \
  --methods mle,dwhittle --n-mc 5000 --out-dir paired_tfbm1
python benchmarks/run_tfbm2_benchmarks.py \
  --pipeline-dir . --nn-run path/to/type2_run \
  --methods mle,dwhittle --n-mc 1000 --out-dir paired_tfbm2
```

`--pipeline-dir .` tells us where to find the main project files, and `--nn-run` is used to pick the run we want to compare predictions and paths for. We use `--n-mc` to decide how many paths we want to try for each setting. If we want to see how long things take, we can add `--nn-timing-paths 10` to get the timing for 10 paths in each setting.

The benchmark scripts create basic estimates and summaries for each cell, as well as comparisons of differences and checks to verify the paths. They also keep track of how long each path takes and give a summary of the timings when the timing feature is turned on.

##Simulation design

Each path has 4,096 data points with 4,095 unit-spaced increments. There are two types, and both use certain values for H - these are 0.15, 0.35, 0.65, and 0.85 - and for lambda - these are 0.001, 0.01, 0.1, and 1.0. Type I is a bit different, it also uses lambda values of 0.3 and 0.6, which means there are 24 different setups for Type I and 16 for Type II.

The three estimators use the same paths in each setup. They use 5,000 paths per setting for Type I and 1,000 paths per setting for Type II. For Type II, they compare pairs using the first 1,000 of the 5,000 original neural network predictions per setting. To verify the paths, they check the fingerprints of the original paths before making any changes.

The study looks at how accurate the results are for $H$, $\lambda$, and $\log \lambda$, and it checks for any bias. It also calculates the root mean squared error (RMSE) for each setting. When it averages the RMSEs across settings, it gives each setting the same importance. To understand how reliable the results are, the study uses something called Monte Carlo standard errors. When comparing the errors, the study makes sure to consider that the methods use the same paths, which is taken into account in the paired RMSE comparisons.

## Reported training runs

We used the same master seed, 1234, for both runs, and we picked $\log \lambda$ uniformly between $\log(0.001)$ and $\log(1.5)$.

| Process | Batch size | Paths for calibration | Validation paths | Number of epochs done | Chosen epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| TFBM-I | 64 | 8,192 | 13,107 | 36 | 26 |
| TFBM-II | 16 | 8,192 | 3,277 | 50 | 40 |

## Main findings

### TFBM-I estimation accuracy

When we look at the results for $\lambda=0.01$ and $\lambda=0.1$, we can see that the mean Hurst RMSE across the eight settings was pretty similar for the two methods: 0.01254 for the neural network and 0.01233 for exact MLE. This was also the case when we looked at the original scale for $\lambda$. Compared to dWhittle, the neural network did a good job, with similar Hurst RMSE and even lower tempering RMSE - on both the original and log scales - in these settings.

When we look at the results for $\lambda=0.3$ and $\lambda=0.6$, we can see that the exact MLE method gave us the smallest mean RMSE for $H$, $\lambda$, and $\log \lambda$. This was the case for all three.

The manuscript also gives the square roots of the exact Gaussian Cramér–Rao variance bounds for the original 16 Type I settings. This helps us know what to expect for the standard deviations of estimators that are not biased.

### TFBM-I computation time

| Method | Average time taken per path on a single CPU thread |
| --- | ---: |
| Trained neural network | 3.30 ms |
| Debiased Whittle | 0.712 s |
| Exact Gaussian MLE | 1.443 s |

The time it takes for a neural network to work includes getting the path ready, pulling out important details, making sure everything is on the same scale using saved settings, and making a guess. The per-path timing excludes offline training and path generation.

### TFBM-II tempering bias

At $\lambda=1.0$, the neural network had a habit of underestimating tempering. This was especially true when we looked at the tested Hurst values closest to $1/2$. When $H$ was exactly $1/2$, something interesting happened: TFBM-II became the same as Brownian motion, no matter what $\lambda$ was, which means the trajectory distribution stayed the same no matter how much tempering was done.

## Maintainer

If you have any questions about the code or how the simulation was set up, contact Prosper Aimé Tchoumo or Farzad Sabzikar. You can also open a GitHub issue to ask about the results they found.
