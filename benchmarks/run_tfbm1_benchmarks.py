#!/usr/bin/env python3
"""Run the TFBM-1 likelihood benchmarks."""
from mc_benchmark_runner import main as run_benchmarks
from mc_benchmark_runner import summarize as summarize


def main(argv=None):
    run_benchmarks(1, argv)


if __name__ == "__main__":
    main()
