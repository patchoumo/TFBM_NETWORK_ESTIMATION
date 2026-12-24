"""Validation of tfbm1_benchmarks: estimator accuracy vs CRLB, timing, CRLB table.

    python validate_tfbm1_benchmarks.py [--nrep 30] [--workers 2]

Writes crlb_tfbm1_n4095.csv and validation_tfbm1.csv next to this file.
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mc_comparison import cell_grid
import tfbm1_benchmarks as tb  # noqa: E402

N = 4095


def _fit(args):
    method, x = args
    t0 = time.perf_counter()
    if method == "mle":
        H, lam, s2, ok, nev, info = tb.mle_tfbm1(x, return_info=True)
    elif method == "whittle":
        H, lam, s2, ok, nev, info = tb.whittle_tfbm1(x, return_info=True)
    else:
        H, lam, s2, ok, nev, info = tb.whittle_tfbm1(x, return_info=True,
                                                     spectral="debiased")
    return dict(method=method, H_hat=H, lam_hat=lam, sigma2_hat=s2, converged=ok,
                n_evals=nev, H_bound=info.H_at_bound, lam_bound=info.lam_at_bound,
                sec=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--crlb-only", action="store_true")
    args = ap.parse_args()
    import multiprocessing as mp

    if not args.crlb_only:
        # ---- 1. estimator accuracy vs CRLB -------------------------------------
        cells = [(0.35, 0.01), (0.65, 0.1), (0.85, 1.0)]
        rows = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            for ci, (H, lam) in enumerate(cells):
                rng = np.random.default_rng([args.seed, ci])
                X = tb.simulate_tfbm1_increments(H, lam, N, rng, nrep=args.nrep, sigma2=2.0)
                meths = ("mle", "whittle", "dwhittle")
                tasks = [(m, X[i]) for i in range(args.nrep) for m in meths]
                res = pool.map(_fit, tasks, chunksize=1)
                for k, r in enumerate(res):
                    r.update(H_true=H, lam_true=lam, rep=k // len(meths))
                    rows.append(r)
                print(f"cell H={H} lam={lam} done", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(HERE, "validation_tfbm1.csv"), index=False)
        print("\nEstimator validation (n=4095, nrep=%d, sigma2_true=2)" % args.nrep)
        for (H, lam), g in df.groupby(["H_true", "lam_true"]):
            cr = tb.crlb_tfbm1(H, lam, N, "whittle")
            print(f"\nH={H}, lam={lam}: CRLB sd(H)={cr['sd_H']:.4f}  sd(log lam)={cr['sd_loglam']:.4f}")
            for m, gm in g.groupby("method"):
                ll = np.log(gm.lam_hat)
                print(f"  {m:7s} H mean={gm.H_hat.mean():.4f} sd={gm.H_hat.std(ddof=1):.4f} | "
                      f"loglam mean={ll.mean():.3f} (true {math.log(lam):.3f}) sd={ll.std(ddof=1):.3f} | "
                      f"s2 mean={gm.sigma2_hat.mean():.3f} | conv={gm.converged.mean():.2f} "
                      f"Hbd={gm.H_bound.mean():.2f} lbd={gm.lam_bound.mean():.2f} | "
                      f"sec/path={gm.sec.mean():.2f} evals={gm.n_evals.mean():.0f}")

    # ---- 2. CRLB table ------------------------------------------------------
    cells = cell_grid((0.15, 0.35, 0.65, 0.85), (0.001, 0.01, 0.1, 1.0), 1)
    out = [tb.crlb_tfbm1(H, lam, N, "whittle") for _, H, lam in cells]
    crlb = pd.DataFrame(out)
    # exact Fisher at all 24 grid points: the Whittle approximation
    # understates sd(log lam) by up to ~35% when lam*n is O(1) (lam = 1e-3)
    exact_pts = list(zip(crlb.H, crlb.lam))
    crlb["sd_H_exact"] = np.nan
    crlb["sd_loglam_exact"] = np.nan
    for H, lam in exact_pts:
        ce = tb.crlb_tfbm1(H, lam, N, "exact")
        msk = (crlb.H == H) & (crlb.lam == lam)
        crlb.loc[msk, "sd_H_exact"] = ce["sd_H"]
        crlb.loc[msk, "sd_loglam_exact"] = ce["sd_loglam"]
    crlb.to_csv(os.path.join(HERE, "crlb_tfbm1_n4095.csv"), index=False)
    print("\nCRLB table (n=4095, sigma2 nuisance):")
    print(crlb[["H", "lam", "sd_H", "sd_loglam", "sd_lam", "sd_H_exact", "sd_loglam_exact"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
