#!/usr/bin/env python3
"""Likelihood benchmarks and paired Monte Carlo comparisons for TFBM-I and TFBM-II."""
from __future__ import annotations

import argparse
import importlib
import math
import json
import platform
import socket
from dataclasses import fields
from pathlib import Path

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

RAW_COLS = ["cell", "rep", "H_true", "lam_true", "method", "H_hat", "lam_hat",
            "sigma2_hat", "converged", "H_at_bound", "lam_at_bound", "n_evals",
            "seconds"]

DEFAULT_H_GRID = (0.15, 0.35, 0.65, 0.85)
DEFAULT_LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0)


# ----------------------------------------------------------------------------
# worker side (only imports the likelihood benchmark module; never the pipeline / torch)
# ----------------------------------------------------------------------------
_MLE = None
_WHITTLE = None
_OPTS = None


def _init_worker(opts):
    global _MLE, _WHITTLE, _OPTS
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, HERE)
    kind = opts["tfbm_type"]
    tb = importlib.import_module(f"tfbm{kind}_benchmarks")
    _MLE = getattr(tb, f"mle_tfbm{kind}")
    _WHITTLE = getattr(tb, f"whittle_tfbm{kind}")
    _OPTS = opts


def _fit_one(task):
    cell, rep, H, lam, method, x = task
    import numpy as np
    t0 = time.perf_counter()
    try:
        if method == "mle":
            Hh, lh, s2, ok, nev, info = _MLE(
                x, return_info=True, start=_OPTS["mle_start"])
        elif method == "whittle":
            Hh, lh, s2, ok, nev, info = _WHITTLE(
                x, return_info=True, spectral=_OPTS["whittle_spectral"])
        elif method == "dwhittle":
            Hh, lh, s2, ok, nev, info = _WHITTLE(
                x, return_info=True, spectral="debiased")
        else:
            raise ValueError(method)
        hb, lb = info.H_at_bound, info.lam_at_bound
    except Exception as exc:  # never crash the run
        sys.stderr.write(f"[cell {cell} rep {rep} {method}] failed: {exc}\n")
        Hh = lh = s2 = np.nan
        ok, nev, hb, lb = False, 0, False, False
    return dict(cell=cell, rep=rep, H_true=H, lam_true=lam, method=method,
                H_hat=Hh, lam_hat=lh, sigma2_hat=s2, converged=bool(ok),
                H_at_bound=bool(hb), lam_at_bound=bool(lb), n_evals=int(nev),
                seconds=time.perf_counter() - t0)


# ----------------------------------------------------------------------------
# driver side
# ----------------------------------------------------------------------------
def _load_pipeline(pipeline_dir: str, module: str):
    sys.path.insert(0, os.path.abspath(pipeline_dir))
    return importlib.import_module(module)


def summarize(raw, crlb_cache):
    from mc_comparison import rmse_se
    import numpy as np
    import pandas as pd
    rows = []
    for (cell, method), g in raw.groupby(["cell", "method"], sort=True):
        H, lam = float(g.H_true.iloc[0]), float(g.lam_true.iloc[0])
        Hh = g.H_hat.to_numpy(float)
        lh = g.lam_hat.to_numpy(float)
        ok = np.isfinite(Hh) & np.isfinite(lh) & (lh > 0)
        Hh, lh = Hh[ok], lh[ok]
        llh = np.log(lh)
        cr = crlb_cache[(H, lam)]
        rows.append(dict(
            cell=cell, method=method, H_true=H, lam_true=lam,
            n=len(g), n_valid=int(ok.sum()),
            frac_converged=float(g.converged.mean()),
            frac_H_at_bound=float(g.H_at_bound.mean()),
            frac_lam_at_bound=float(g.lam_at_bound.mean()),
            H_mean=Hh.mean(), H_sd=Hh.std(ddof=1), H_bias=Hh.mean() - H,
            H_rmse=math.sqrt(np.mean((Hh - H) ** 2)),
            H_rmse_mcse=rmse_se(Hh - H),
            lam_mean=lh.mean(), lam_sd=lh.std(ddof=1), lam_bias=lh.mean() - lam,
            lam_rmse=math.sqrt(np.mean((lh - lam) ** 2)),
            lam_rmse_mcse=rmse_se(lh - lam),
            loglam_bias=llh.mean() - math.log(lam), loglam_sd=llh.std(ddof=1),
            loglam_rmse=math.sqrt(np.mean((llh - math.log(lam)) ** 2)),
            loglam_rmse_mcse=rmse_se(llh - math.log(lam)),
            crlb_sd_H=cr["sd_H"], crlb_sd_loglam=cr["sd_loglam"],
            crlb_sd_lam_delta=cr["sd_lam"],
            crlb_exact_sd_H=cr.get("sd_H_exact", np.nan),
            crlb_exact_sd_loglam=cr.get("sd_loglam_exact", np.nan),
            crlb_exact_sd_lam_delta=lam * cr.get("sd_loglam_exact", np.nan),
            sec_per_path=float(g.seconds.mean()),
        ))
    return pd.DataFrame(rows)


def main(kind, argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-mc", type=int, default=5000 if kind == 1 else 1000)
    ap.add_argument("--cells", type=str, default=None,
                    help="comma-separated cell indices (1-based), default all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--methods", type=str, default="mle,dwhittle",
                    help="subset of mle (exact), whittle (standard), dwhittle (debiased)")
    ap.add_argument("--out-dir", type=str, default=os.path.join(os.getcwd(), "benchmarks_out"))
    ap.add_argument("--pipeline-dir", type=str, default=HERE,
                    help="folder containing the pipeline module (default: code_v2)")
    ap.add_argument("--pipeline-module", type=str, default="tfbm_estimation_v2")
    ap.add_argument("--mle-start", choices=("whittle", "grid"), default="whittle")
    ap.add_argument("--whittle-spectral", choices=("alias", "fft"), default="alias")
    ap.add_argument("--chunksize", type=int, default=2)
    ap.add_argument("--resume", action="store_true",
                    help="skip (cell, method) pairs already complete in the raw CSV")
    ap.add_argument("--internal-sim", action="store_true",
                    help="self-test: simulate with the likelihood benchmark module")
    ap.add_argument("--seed", type=int, default=12345, help="only for --internal-sim")
    if kind == 2:
        ap.add_argument("--n", type=int, default=4095, help="increment count for internal simulation")
    else:
        ap.set_defaults(n=4095)
    ap.add_argument("--nn-run", type=Path, help="training run directory for a paired comparison")
    ap.add_argument("--verify-only", action="store_true", help="verify selected cells without fitting")
    ap.add_argument("--nn-timing-paths", type=int, default=0,
                    help="serial CPU timings of NN and likelihood fits per cell (requires --nn-run)")
    ap.add_argument("--crlb-table", type=Path, help="CSV of exact CRLBs for this increment count")
    args = ap.parse_args(argv)

    if args.n_mc < 1 or args.workers < 1 or args.chunksize < 1:
        ap.error("replications, workers, and chunksize must be positive")
    if args.nn_timing_paths < 0 or args.nn_timing_paths > args.n_mc:
        ap.error("--nn-timing-paths must be between zero and --n-mc")
    if args.nn_run and args.internal_sim:
        ap.error("--nn-run requires the training pipeline simulator")
    if (args.verify_only or args.nn_timing_paths) and not args.nn_run:
        ap.error("--verify-only and --nn-timing-paths require --nn-run")
    if args.verify_only and args.nn_timing_paths:
        ap.error("choose verification alone or timing with benchmark fits")

    from mc_comparison import cell_grid, paired_differences, path_digest, restrict_to_common_paths, file_digest

    import numpy as np
    import pandas as pd
    import multiprocessing as mp
    sys.path.insert(0, HERE)
    tb = importlib.import_module(f"tfbm{kind}_benchmarks")
    crlb = getattr(tb, f"crlb_tfbm{kind}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in ("mle", "whittle", "dwhittle"):
            ap.error(f"unknown method {m}")

    nn_raw = None
    nn_model = None
    if args.internal_sim:
        pipe = None
        H_grid, lam_grid = DEFAULT_H_GRID, DEFAULT_LAMBDA_GRID
        sample_n = args.n
    else:
        pipe = _load_pipeline(args.pipeline_dir, args.pipeline_module)
        config = {"TFBM_TYPE": kind}
        if args.nn_run:
            config = json.loads((args.nn_run / "run_config.json").read_text())
            if config["TFBM_TYPE"] != kind:
                ap.error("NN run has the wrong TFBM type")
            nn_raw = pd.read_csv(args.nn_run / "mc_grid_raw.csv", float_precision="round_trip")
            if nn_raw.duplicated(["cell", "rep"]).any():
                ap.error("NN run contains duplicate cell/rep IDs")
        config_fields = {f.name for f in fields(pipe.Config) if f.init}
        pipe.CFG = pipe.Config(**{k: v for k, v in config.items() if k in config_fields})
        H_grid, lam_grid = pipe.CFG.MC_H_GRID, pipe.CFG.MC_LAMBDA_GRID
        sample_n = pipe.CFG.N
        if args.nn_timing_paths:
            import torch

            torch.set_num_threads(1)
            pipe.DEVICE = torch.device("cpu")
            checkpoint_path = args.nn_run / "tfbm_52features_boundedH_linearLogLambda_single_model.pt"
            # The checkpoint includes NumPy calibration arrays. Load only trusted local runs.
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            nn_model = pipe.build_model()
            nn_model.load_state_dict(checkpoint["model_state_dict"])
            calibration = pipe.Calibration(checkpoint["feature_mean"], checkpoint["feature_sd"])

    cells = cell_grid(H_grid, lam_grid, kind)
    if args.cells:
        keep = {int(c) for c in args.cells.split(",")}
        cells = [c for c in cells if c[0] in keep]

    if not cells or not methods or len(set(methods)) != len(methods):
        ap.error("select at least one cell and one method without duplicate methods")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / f"benchmarks_tfbm{kind}_raw.csv"
    sum_path = out / f"benchmarks_tfbm{kind}_summary.csv"
    verification = []
    timings = []
    nn_rows = []
    prior = None
    done = set()

    if not args.verify_only:
        manifest_path = out / f"benchmark_run_tfbm{kind}.json"
        manifest = dict(host=socket.gethostname(), platform=platform.platform(),
                        methods=methods, cells=[list(cell) for cell in cells],
                        n_mc=args.n_mc, sample_n=sample_n, workers=args.workers,
                        mle_start=args.mle_start, whittle_spectral=args.whittle_spectral,
                        nn_run=str(args.nn_run.resolve()) if args.nn_run else None,
                        benchmark_code_sha256=file_digest(Path(__file__)),
                        estimator_code_sha256=file_digest(Path(tb.__file__)),
                        pipeline=pipe.collect_provenance() if pipe else None,
                        config=vars(pipe.CFG) if pipe else None, seed=args.seed)
        if pipe:
            manifest["pipeline"].pop("start_time")
        if args.nn_run:
            manifest["nn_raw_sha256"] = pipe._sha256(args.nn_run / "mc_grid_raw.csv")
        manifest = json.loads(json.dumps(manifest, default=str))
        if args.resume and raw_path.exists():
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                ap.error("resume settings differ from the existing run; use a new output directory")
            prior = pd.read_csv(raw_path, float_precision="round_trip")
            for key, group in prior.groupby(["cell", "method"]):
                if sorted(group.rep.tolist()) == list(range(args.n_mc)):
                    done.add(key)
        elif raw_path.exists():
            ap.error("output exists; specify --resume or use a new output directory")
        manifest_path.write_text(json.dumps(manifest, indent=2))

    opts = dict(tfbm_type=kind, mle_start=args.mle_start, whittle_spectral=args.whittle_spectral)
    if nn_model is not None:
        from threadpoolctl import threadpool_limits

        _init_worker(opts)
    ctx = mp.get_context("spawn")      # workers never import torch/the pipeline
    print(f"cells={[c[0] for c in cells]} n_mc={args.n_mc} methods={methods} "
          f"workers={args.workers}", flush=True)
    from contextlib import nullcontext

    pool_context = (nullcontext() if args.verify_only else
                    ctx.Pool(args.workers, initializer=_init_worker, initargs=(opts,)))
    with pool_context as pool:
        for idx, H, lam in cells:
            todo = [m for m in methods if (idx, m) not in done]
            if nn_raw is not None:
                reference = nn_raw.loc[nn_raw.cell.eq(idx)].sort_values("rep")
                draw_count = pipe.CFG.n_MC
                if (len(reference) != draw_count or
                        reference.rep.tolist() != list(range(draw_count)) or
                        not reference.H_true.eq(H).all() or not reference.Lambda_true.eq(lam).all() or
                        args.n_mc > draw_count):
                    raise RuntimeError(f"NN output does not match cell {idx} or replication count")
                reference = reference.iloc[:args.n_mc]
            else:
                draw_count = args.n_mc

            if pipe is None:
                rng = np.random.default_rng([args.seed, idx])
                simulate = getattr(tb, f"simulate_tfbm{kind}_increments")
                incs = simulate(H, lam, sample_n, rng, nrep=args.n_mc)
            else:
                paths = pipe.generate_paths(H, lam, draw_count, seed=pipe.derived_seed(60, idx))
                paths = paths[:args.n_mc]
                incs = np.diff(paths, axis=1)

            if nn_raw is not None:
                digests = [path_digest(path) for path in paths]
                if digests != reference.path_sha256.tolist():
                    raise RuntimeError(f"Raw path fingerprints differ in cell {idx}")
                verification.append(dict(cell=idx, H_true=H, lam_true=lam,
                                         paths_checked=len(digests), identical=True))
                nn_rows.append(reference.rename(columns={"Lambda_true": "lam_true",
                                                        "Lambda_hat": "lam_hat"})
                               .assign(method="nn", seconds=np.nan, converged=np.nan,
                                       H_at_bound=np.nan, lam_at_bound=np.nan))
                if nn_model is not None:
                    with threadpool_limits(limits=1):
                        pipe.predict_paths(nn_model, calibration, paths[:1])
                        for method in methods:
                            _fit_one((idx, 0, H, lam, method, incs[0]))  # warm-up
                        for rep in range(args.nn_timing_paths):
                            for method in ("nn", *methods):
                                start = time.perf_counter()
                                if method == "nn":
                                    pipe.predict_paths(nn_model, calibration, paths[rep:rep+1])
                                    success = True
                                else:
                                    fit = _fit_one((idx, rep, H, lam, method, np.diff(paths[rep])))
                                    success = bool(fit["converged"])
                                timings.append(dict(cell=idx, rep=rep, H_true=H, lam_true=lam,
                                                    method=method, seconds=time.perf_counter() - start,
                                                    converged=success, host=socket.gethostname(),
                                                    device="cpu", threads=1))

            if not args.verify_only and todo:
                tasks = [(idx, r, H, lam, m, np.ascontiguousarray(incs[r]))
                         for r in range(args.n_mc) for m in todo]
                rows = list(pool.imap_unordered(_fit_one, tasks, chunksize=args.chunksize))
                df = pd.DataFrame(rows, columns=RAW_COLS).sort_values(["method", "rep"])
                if prior is not None:
                    prior = prior.loc[~(prior.cell.eq(idx) & prior.method.isin(todo))]
                    df = pd.concat([prior, df], ignore_index=True)
                temp_path = raw_path.with_suffix(".tmp")
                df.to_csv(temp_path, index=False)
                temp_path.replace(raw_path)
                prior = df
            print(f"cell {idx:02d} H={H} lambda={lam:g} complete", flush=True)

    if verification:
        pd.DataFrame(verification).to_csv(out / "path_verification.csv", index=False)
    if args.verify_only:
        return
    if timings:
        timing = pd.DataFrame(timings)
        timing.to_csv(out / "serial_timing_raw.csv", index=False)
        timing.groupby(["cell", "method"]).seconds.agg(["size", "mean", "median"]).to_csv(
            out / "serial_timing_summary.csv")

    raw = pd.read_csv(raw_path, float_precision="round_trip")
    # Whittle-approximate CRLB always; exact CRLB from the precomputed table
    # from a matching precomputed finite-sample Fisher table when available.
    exact_tab = {}
    tab_path = args.crlb_table or Path(HERE) / f"crlb_tfbm{kind}_n{sample_n}.csv"
    if args.crlb_table and not tab_path.is_file():
        ap.error(f"CRLB table does not exist: {tab_path}")
    if tab_path.is_file():
        tab = pd.read_csv(tab_path)
        if not tab.n.eq(sample_n).all():
            ap.error("CRLB table increment count differs from the simulation")
        for row in tab.itertuples(index=False):
            if np.isfinite(getattr(row, "sd_H_exact", np.nan)):
                exact_tab[(round(row.H, 6), round(row.lam, 9))] = (
                    row.sd_H_exact, row.sd_loglam_exact)
    crlb_cache = {}
    for H, lam in raw[["H_true", "lam_true"]].drop_duplicates().itertuples(index=False):
        H, lam = float(H), float(lam)
        cr = crlb(H, lam, sample_n, "whittle")
        ex = exact_tab.get((round(H, 6), round(lam, 9)))
        if ex is not None:
            cr["sd_H_exact"], cr["sd_loglam_exact"] = ex
        crlb_cache[(H, lam)] = cr
    summ = summarize(raw, crlb_cache)
    summ.to_csv(sum_path, index=False)
    if nn_rows:
        available = pd.concat([raw, *nn_rows], ignore_index=True)
        common = restrict_to_common_paths(available, [*methods, "nn"])
        missing = set(available.cell) - set(common.cell)
        if missing:
            raise RuntimeError(f"No common finite estimates in cells {sorted(missing)}")
        paired = summarize(common, crlb_cache).rename(columns={"n": "n_common"})
        paired["n_requested"] = args.n_mc
        paired.to_csv(out / "paired_summary.csv", index=False)
        pd.DataFrame(paired_differences(common)).to_csv(out / "paired_rmse_differences.csv", index=False)
        paired["lambda_group"] = np.select(
            [paired.lam_true.le(0.1), paired.lam_true.eq(1)], ["at_most_0.1", "equal_to_1"],
            default="additional_TFBM_I")
        groups = paired.groupby(["lambda_group", "method"])
        grouped = groups[["H_rmse", "lam_rmse", "loglam_rmse"]].mean()
        grouped["n_cells"] = groups.size()
        for parameter in ("H", "lam", "loglam"):
            col = f"{parameter}_rmse_mcse"
            grouped[col] = groups[col].agg(
                lambda errors: np.sqrt(np.sum(errors.to_numpy() ** 2)) / len(errors))
        grouped.to_csv(out / "grouped_mean_cell_rmse.csv")
    print(f"wrote {raw_path}\nwrote {sum_path}")

