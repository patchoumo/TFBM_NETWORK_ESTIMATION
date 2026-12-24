"""Summarize Monte Carlo error separately for each trained network."""
import numpy as np
import pandas as pd


def summarize(raw, seed):
    rows = []
    for (cell, H, lam), paths in raw.groupby(['cell', 'H_true', 'Lambda_true']):
        n = len(paths)
        for parameter, estimates, truth in (
            ('H', paths.H_hat, H),
            ('lambda', paths.Lambda_hat, lam),
            ('log_lambda', np.log(paths.Lambda_hat), np.log(lam)),
        ):
            error = np.asarray(estimates) - truth
            squared_error = error**2
            rmse = np.sqrt(squared_error.mean())
            sd = error.std(ddof=1)
            rows.append(dict(seed=seed, cell=cell, H_true=H, lambda_true=lam,
                             n=n, parameter=parameter, bias=error.mean(),
                             rmse=rmse, estimate_sd=sd, bias_mcse=sd/np.sqrt(n),
                             rmse_mcse=squared_error.std(ddof=1)/(2*rmse*np.sqrt(n))
                             if rmse else 0.0))
    return pd.DataFrame(rows)
