#!/usr/bin/env python3
"""Run the TFBM-2 likelihood benchmarks."""
from mc_benchmark_runner import main as run_benchmarks
from mc_benchmark_runner import summarize as summarize


def main(argv=None):
    run_benchmarks(2, argv)


if __name__ == "__main__":
    main()
