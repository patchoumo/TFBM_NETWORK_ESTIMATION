# Neural Network Estimation for Tempered Fractional Brownian Motions

Private review copy for the December 18, 2026 manuscript. Keep private pending coauthor review. Review.md uses printed page numbers. The original logs contain host names and local paths. Review these before publication.

## Rebuild the tables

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

## Original experiments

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

## Updated manuscript and supplementary plot
The editable Overleaf project is not included. Review.md gives the review for this edition. The PDF has no numbered figures. To recreate the additional PDF and PNG plots, install matplotlib and run python plot_results.py after results.py. Each column holds H fixed and each row shows errors for one target. Horizontal positions are equally spaced categories.

For an integrity check, run sha256sum -c SHA256SUMS before regenerating outputs. Small floating-point or formatting differences may change file hashes after regeneration.
