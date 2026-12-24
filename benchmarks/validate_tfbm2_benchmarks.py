"""Validation of tfbm2_benchmarks: estimator accuracy vs CRLB, timing, CRLB table.

    python validate_tfbm2_benchmarks.py [--nrep 30] [--workers 2]

Writes crlb_tfbm2_n4095.csv and validation_tfbm2.csv next to this file.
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
import tfbm2_benchmarks as tb  # noqa: E402

N = 4095


def _fit(args):
    method, x = args
    t0 = time.perf_counter()
    if method == "mle":
        H, lam, s2, ok, nev, info = tb.mle_tfbm2(x, return_info=True)
    elif method == "whittle":
        H, lam, s2, ok, nev, info = tb.whittle_tfbm2(x, return_info=True)
    else:
        H, lam, s2, ok, nev, info = tb.whittle_tfbm2(x, return_info=True,
                                                     spectral="debiased")
    return dict(method=method, H_hat=H, lam_hat=lam, sigma2_hat=s2, converged=ok,
                n_evals=nev, H_bound=info.H_at_bound, lam_bound=info.lam_at_bound,
                sec=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=4095)
    ap.add_argument("--exact-crlb", action="store_true", help="also compute dense exact Fisher (expensive)")
    args = ap.parse_args()
    global N
    N = args.n
    import multiprocessing as mp

    # ---- 1. estimator accuracy vs CRLB -------------------------------------
    cells = [(0.35, 0.01), (0.65, 0.1), (0.85, 1.0)]
    rows = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for ci, (H, lam) in enumerate(cells):
            rng = np.random.default_rng([args.seed, ci])
            X = tb.simulate_tfbm2_increments(H, lam, N, rng, nrep=args.nrep, sigma2=2.0)
            meths = ("mle", "whittle", "dwhittle")
            tasks = [(m, X[i]) for i in range(args.nrep) for m in meths]
            res = pool.map(_fit, tasks, chunksize=1)
            for k, r in enumerate(res):
                r.update(H_true=H, lam_true=lam, rep=k // len(meths))
                rows.append(r)
            print(f"cell H={H} lam={lam} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "validation_tfbm2.csv"), index=False)
    print(f"\nEstimator validation (n={N}, nrep={args.nrep}, sigma2_true=2)")
    for (H, lam), g in df.groupby(["H_true", "lam_true"]):
        cr = tb.crlb_tfbm2(H, lam, N, "whittle")
        print(f"\nH={H}, lam={lam}: CRLB sd(H)={cr['sd_H']:.4f}  sd(log lam)={cr['sd_loglam']:.4f}")
        for m, gm in g.groupby("method"):
            ll = np.log(gm.lam_hat)
            print(f"  {m:7s} H mean={gm.H_hat.mean():.4f} sd={gm.H_hat.std(ddof=1):.4f} | "
                  f"loglam mean={ll.mean():.3f} (true {math.log(lam):.3f}) sd={ll.std(ddof=1):.3f} | "
                  f"s2 mean={gm.sigma2_hat.mean():.3f} | conv={gm.converged.mean():.2f} "
                  f"Hbd={gm.H_bound.mean():.2f} lbd={gm.lam_bound.mean():.2f} | "
                  f"sec/path={gm.sec.mean():.2f} evals={gm.n_evals.mean():.0f}")

    # ---- 2. CRLB table ------------------------------------------------------
    out = []
    for H in (0.15, 0.35, 0.65, 0.85):
        for lam in (0.001, 0.01, 0.1, 1.0):
            out.append(tb.crlb_tfbm2(H, lam, N, "whittle"))
    crlb = pd.DataFrame(out)
    # Optional dense Fisher calculations; runtime grows cubically with N.
    exact_pts = list(zip(crlb.H, crlb.lam)) if args.exact_crlb else []
    crlb["sd_H_exact"] = np.nan
    crlb["sd_loglam_exact"] = np.nan
    for H, lam in exact_pts:
        ce = tb.crlb_tfbm2(H, lam, N, "exact")
        msk = (crlb.H == H) & (crlb.lam == lam)
        crlb.loc[msk, "sd_H_exact"] = ce["sd_H"]
        crlb.loc[msk, "sd_loglam_exact"] = ce["sd_loglam"]
    crlb.to_csv(os.path.join(HERE, f"crlb_tfbm2_n{N}.csv"), index=False)
    print(f"\nCRLB table (n={N}, sigma2 nuisance):")
    print(crlb[["H", "lam", "sd_H", "sd_loglam", "sd_lam", "sd_H_exact", "sd_loglam_exact"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
