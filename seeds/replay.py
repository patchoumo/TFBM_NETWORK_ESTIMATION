"""Train a fresh network and evaluate on the archived seed-1234 paths."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

import sys, os
os.environ["TFBM_TYPE"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tfbm_estimation_v2 as pipeline
from cell_statistics import summarize

HERE = Path(__file__).resolve().parent
SCRIPT_HASH = '7770bed7e1294ae29a93ca7f332efd84bcb3455ed0c53ba8b32bc3ba2c427104'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=[2021, 2027])
    parser.add_argument('--results-root', required=True)
    args = parser.parse_args()

    if hashlib.sha256(Path(pipeline.__file__).read_bytes()).hexdigest() != SCRIPT_HASH:
        raise RuntimeError('Training script differs from the original TFBM-I source.')
    gpu = pipeline.torch.cuda.get_device_name() if pipeline.torch.cuda.is_available() else ''
    if not gpu:
        raise RuntimeError(f'CUDA GPU required. Detected {gpu or "no CUDA GPU"}.')

    original = json.loads((HERE / 'original_config.json').read_text())
    settings = vars(pipeline.CFG)
    settings["NUM_WORKERS"] = original["NUM_WORKERS"]
    if json.loads(json.dumps(settings | {'RESULTS_ROOT': original['RESULTS_ROOT']})) != original:
        raise RuntimeError('Resolved settings differ from the archived TFBM-I configuration.')
    provenance = pipeline.collect_provenance()
    expected = json.loads((HERE / 'original_provenance.json').read_text())
    for key in ('cuda_version', 'numpy', 'pandas', 'scipy', 'mpmath',
                'torch', 'tfbm_package_version', 'tfbm_sha256'):
        if provenance[key] != expected[key]:
            raise RuntimeError(f'{key} differs from the archived environment.')

    keys = ['cell', 'rep', 'H_true', 'Lambda_true', 'path_sha256']
    reference = pd.read_csv(HERE / 'original_paths.csv.gz', float_precision='round_trip')
    cells = pipeline.cell_grid(pipeline.CFG.MC_H_GRID, pipeline.CFG.MC_LAMBDA_GRID, 1)
    if len(cells) != 24 or reference.groupby('cell').size().tolist() != [5000] * 24:
        raise RuntimeError('Expected 24 evaluation cells with 5,000 paths each.')
    settings.update(MASTER_SEED=args.seed, RESULTS_ROOT=args.results_root)
    train = pipeline.train_model
    calibration = pipeline.run_calibration
    make_directory = pipeline.create_run_directory
    timings = {}
    run_dir = None

    def create_run_directory():
        nonlocal run_dir
        run_dir = make_directory()
        return run_dir

    def timed_calibration():
        start = time.perf_counter()
        result = calibration()
        timings['calibration_wall_seconds'] = time.perf_counter() - start
        return result

    def timed_training(calibration_data):
        pipeline.torch.cuda.synchronize()
        start = time.perf_counter()
        result = train(calibration_data)
        pipeline.torch.cuda.synchronize()
        timings['training_wall_seconds'] = time.perf_counter() - start
        timings['gpu'] = gpu
        timings['master_seed'] = args.seed
        (run_dir / 'training_time.json').write_text(json.dumps(timings, indent=2) + '\n')
        return result

    def paired_grid(model, calibration_data):
        summaries, all_raw = [], []
        settings['MASTER_SEED'] = original['MASTER_SEED']
        try:
            for cell, H, lam in cells:
                raw, summary = pipeline.mc_eval_cell(
                    model, calibration_data, H, lam, cell_index=cell)
                expected_paths = reference.loc[reference.cell == cell, keys].reset_index(drop=True)
                pd.testing.assert_frame_equal(raw[keys], expected_paths)
                print(f'Cell {cell} verified against all archived path hashes.', flush=True)
                summaries.append(summary)
                all_raw.append(raw)
        finally:
            settings['MASTER_SEED'] = args.seed
        raw = pd.concat(all_raw, ignore_index=True)
        summarize(raw, args.seed).to_csv(run_dir / 'cell_statistics.csv', index=False)
        return pd.DataFrame(summaries), raw

    pipeline.create_run_directory = create_run_directory
    pipeline.run_calibration = timed_calibration
    pipeline.train_model = timed_training
    pipeline.run_full_mc_grid = paired_grid
    pipeline.main()


if __name__ == '__main__':
    main()
