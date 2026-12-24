# TFBM-I independent-seed runs on Nova

This bundle contains the byte-for-byte training source used for the reported seed-1234 TFBM-I network, its resolved configuration and provenance, and the expected path fingerprints for the 24 paired Monte Carlo cells. The two additional training seeds are 1235 and 1236.

Unpack the bundle on Nova. In each of two A100 80GB PCIe jobs, activate the same Python environment as the original run. Use the same simulator package and the original mc_comparison.py. If those modules are in the original project directory, add that directory to PYTHONPATH. Request the same CPU allocation as the original job so the resolved configuration uses 12 simulation workers.

From the extracted directory, run one command per allocation.

```bash
export PYTHONPATH="/path/to/original/project${PYTHONPATH:+:$PYTHONPATH}"
python -u run_paired_seed.py 1235 --results-root ./independent_seed_runs
python -u run_paired_seed.py 1236 --results-root ./independent_seed_runs
```

The entry point checks the training source checksum, simulator checksums, software versions, GPU and resolved training settings. It times calibration separately from training. Training time includes online simulation, feature generation, fixed validation and optimization. The provenance file also retains timestamps for the full run.

Evaluation alone uses seed 1234 for path generation. Each evaluated path must match the archived SHA-256 fingerprint for its cell and replication. Each network uses its own calibration and checkpoint. The job writes cell_statistics.csv after all 120,000 paths have been verified. It also saves per-path predictions and training_time.json. No likelihood benchmarking is part of these commands.

The bias MCSE is the sample standard deviation divided by the square root of the number of paths. The RMSE MCSE applies the delta method to the sample mean of the squared errors. These MCSEs are conditional on the trained network.
