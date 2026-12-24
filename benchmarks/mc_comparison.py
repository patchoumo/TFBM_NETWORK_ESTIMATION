"""Shared cell IDs, path fingerprints, and Monte Carlo comparisons."""
import hashlib
from itertools import combinations

import numpy as np


def cell_grid(h_grid, lambda_grid, kind):
    points = [(h, lam) for h in h_grid for lam in lambda_grid]
    if kind == 1:
        # Append new cells so the original 16 cell seeds remain unchanged.
        points.extend((h, lam) for h in h_grid for lam in (0.3, 0.6)
                      if (h, lam) not in points)
    return [(i, h, lam) for i, (h, lam) in enumerate(points, 1)]


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def path_digest(path):
    return hashlib.sha256(np.ascontiguousarray(path, dtype="<f8")).hexdigest()


def rmse_se(error):
    squared = np.asarray(error) ** 2
    if squared.size < 2:
        return np.nan
    rmse = np.sqrt(np.mean(squared))
    return np.std(squared, ddof=1) / (2 * rmse * np.sqrt(squared.size)) if rmse else 0.0


def restrict_to_common_paths(raw, methods):
    """Use a common finite-estimate subset within each cell."""
    valid = raw[np.isfinite(raw.H_hat) & np.isfinite(raw.lam_hat) & (raw.lam_hat > 0)]
    counts = valid.groupby(["cell", "rep"]).method.nunique()
    keys = counts[counts == len(methods)].index
    return valid.set_index(["cell", "rep"]).loc[keys].reset_index()


def paired_differences(raw):
    """Delta-method SE of an RMSE difference, retaining within-path covariance."""
    for cell, group in raw.groupby("cell"):
        h, lam = group[["H_true", "lam_true"]].iloc[0]
        h_hat = group.pivot(index="rep", columns="method", values="H_hat")
        lam_hat = group.pivot(index="rep", columns="method", values="lam_hat")
        errors = {"H": h_hat - h, "lambda": lam_hat - lam,
                  "log_lambda": np.log(lam_hat) - np.log(lam)}
        for parameter, error in errors.items():
            squared = error ** 2
            rmse = np.sqrt(squared.mean())
            for a, b in combinations(squared.columns, 2):
                influence = squared.sub(squared.mean()).div(2 * rmse.replace(0, np.inf))
                se = (influence[a] - influence[b]).std(ddof=1) / np.sqrt(len(squared))
                yield dict(cell=cell, H_true=h, lam_true=lam, parameter=parameter,
                           method_a=a, method_b=b, n=len(squared),
                           rmse_difference=rmse[a] - rmse[b], mcse=se)
