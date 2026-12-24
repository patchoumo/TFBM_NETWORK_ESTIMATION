#!/usr/bin/env python3
"""
Non-wavelet neural estimator for tempered fractional Brownian motion (tfBM).

Pipeline design and current settings
------------------------------------
* T_len = 4096, N = T_len - 1, and T = N, so Delta t = 1 exactly.
* MASTER_SEED is the only user-set seed; reproducible child RNG streams are
  derived from it for the estimator workflow.
* Path preprocessing (version 2): every path is centered and divided by its
  sample SD (ddof=1), for both types, so that the 2 estimators are
  invariant to the amplitude of the path. (Version 1 standardized TFBM-I only;
  the TFBM-II estimators then assumed a known unit scale.)
  Linear detrending is disabled so the path is not altered by an additional
  trend-removal step before feature extraction.
* The estimator uses 52 NON-WAVELET features:
  11 increment ACF + 10 log-DMA + 11 log-TAMSD + 16 log-p-variation
  + 4 multiscale slope/bending summaries.
* Feature calibration estimates a mean and sample SD once from an independent
  calibration set. Those statistics are then frozen and reused for training,
  and Monte Carlo evaluation.
* Training is streaming/amortized: fresh independently simulated parameter/path
  rows are generated in chunks throughout every epoch, so no fixed training
  cache is reused across epochs.
* Validation is generated once, independently of the training stream, and kept
  fixed for the whole run (validation_refresh_epochs = 0), so that validation
  scores of different epochs are comparable. Model selection uses the dimensionless validation
  score defined in eval_metrics().
* Residual PyTorch network: 52 → 256 → two 256-unit residual blocks → 128 → 64.
  Hidden activations are Swish/SiLU; there is no LayerNorm or BatchNorm.
* H is bounded during training and inference by a scaled-sigmoid head.
* log(lambda) uses a linear regression head during training and is clipped to
  the configured physical interval only at inference before exponentiation.
* The multitask loss uses learned homoscedastic uncertainty weighting rather
  than fixed hand-tuned task weights.
* Optimization uses AdamW, weight decay, gradient clipping, and the configurable
  multiplicative learning-rate profile implemented in paper_learning_rate().
  With the current defaults, training epoch 1 starts at 1e-6; the base LR is
  multiplied by 5 for training epochs 2--5 and by 0.975 from epoch 6 onward.
  After 4 consecutive non-improving validation epochs, an additional factor of
  0.4 is applied; early stopping occurs after 10 consecutive non-improving
  validation epochs.
* A single neural network is trained on the streaming synthetic data, and
  inference uses the checkpoint with the best stored validation score.
* The full Monte Carlo grid is available for both tfBM types (default
  5,000 independent realizations per cell).

Scientific basis of the non-wavelet feature families
-----------------------------------------------------
1. Increment autocorrelation (ACF):
   Meerschaert & Sabzikar (2013), "Tempered fractional Brownian motion",
   Statistics & Probability Letters 83, 2269-2275.
   DOI: 10.1016/j.spl.2013.06.016.

2. Detrending moving average (DMA):
   Arianos & Carbone (2007), "Detrending moving average algorithm:
   A closed-form approximation of the scaling law", Physica A 382, 9-15.
   DOI: 10.1016/j.physa.2007.02.074.

3. Time-averaged mean-squared displacement (TAMSD):
   Sikora, Burnecki & Wylomanska (2017), "Mean-squared-displacement
   statistical test for fractional Brownian motion", Physical Review E 95,
   032110. DOI: 10.1103/PhysRevE.95.032110.

4. Power / p-variation:
   empirical generalized-variation statistics are retained directly at several
   resolutions; they are not converted into a separate hand-crafted estimator.

Synthetic tfBM simulation
-------------------------
Synthetic paths are generated through the local tfBM package public API:
    obj.generate_samples(num_of_samples=..., get_increments=False)
with N=T_len-1, T=N, the configured type/method, a safe lambda floor, and
allow_approximation=True by default. A narrow Wood-Chan exponent/eigenvalue
compatibility repair is applied when the package returns inconsistent embedding
metadata in its approximation branch.

Training, calibration, and validation use a single full-range log-uniform
distribution for lambda, on [0.001, 1.5] at the default path length.

Dependencies
------------
pip install numpy pandas torch
Install the bundled version-2 tfbm simulator from the original training
project (imports tfbm.TFBM1, tfbm.TFBM2, and tfbm.approx).

Version 2 (October 2026) -- changes relative to the September 2026 runs
-----------------------------------------------------------------------
* Bundled simulator ./tfbm (version 2.0): exact circulant-embedding size,
  trace-preserving approximation, high-precision TFBM-II covariance.
* All paths standardized (see above).
* Fixed validation set; type-specific defaults chosen from TFBM_TYPE; command
  line options; separated RNG streams; provenance file; logging of how often the
  circulant-embedding approximation is used; log-scale Monte Carlo summaries.

Run
---
    python tfbm_estimation_v2.py --type 1          # TFBM-I
    python tfbm_estimation_v2.py --type 2          # TFBM-II
   
    python tfbm_estimation_v2.py --type 1 --smoke  # few-minute end-to-end test
Run from this folder so that the bundled ./tfbm package is imported.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
import random
import warnings
from datetime import datetime
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from mc_comparison import cell_grid, path_digest, rmse_se
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tfbm.TFBM1 import TFBM1
from tfbm.TFBM2 import TFBM2



# =============================================================================
# tfBM PACKAGE COMPATIBILITY PATCH
# =============================================================================
# Some versions of tfbm/approx.py contain an off-by-one bug in the
# Wood-Chan approximation branch.  If the search reaches max_embedding_exp
# without finding a fully nonnegative embedding, find_optimal_eigenvals()
# increments embed_exp once more before returning, but keeps the eigenvalues
# computed at the previous exponent.  The package then allocates a Gaussian
# vector of length 2**embed_exp, causing for example
#
#     eigenvalues: 16384 values
#     Gaussian vector: 32768 values
#
# and NumPy raises a broadcasting ValueError.
#
# We keep the package's public generate_samples(...) simulation API and its
# own approximation calculation.  This wrapper changes ONLY the inconsistent
# returned exponent when the eigenvalue vector itself proves which embedding
# size was actually computed.  Exact Wood-Chan results are untouched.
_TFBM_BASE_MODULE = importlib.import_module("tfbm.TFBM")
_TFBM_APPROX_MODULE = importlib.import_module("tfbm.approx")
_ORIGINAL_FIND_OPTIMAL_EIGENVALS = _TFBM_BASE_MODULE.find_optimal_eigenvals


def _find_optimal_eigenvals_compat(
    cov_fun,
    max_embedding_exp: int,
    sample_size: int,
    approximate: bool,
):
    embed_exp, eigen_vals = _ORIGINAL_FIND_OPTIMAL_EIGENVALS(
        cov_fun,
        max_embedding_exp,
        sample_size,
        approximate,
    )

    eigen_vals = np.asarray(eigen_vals, dtype=np.float64)
    if eigen_vals.ndim != 1 or eigen_vals.size < 2:
        raise RuntimeError(
            "tfBM Wood-Chan returned an invalid eigenvalue vector with "
            f"shape {eigen_vals.shape}."
        )

    returned_exp = int(embed_exp)
    expected_size = 2 ** returned_exp

    if eigen_vals.size != expected_size:
        # The known upstream bug occurs only in the approximation branch: the
        # exponent is max_embedding_exp + 1 while eigen_vals still has length
        # 2**max_embedding_exp.  Infer the only exponent consistent with the
        # actual eigenvalue vector instead of changing any eigenvalues.
        if not approximate:
            raise RuntimeError(
                "tfBM Wood-Chan returned inconsistent embedding dimensions: "
                f"embed_exp={returned_exp} implies {expected_size} values, "
                f"but eigen_vals has length {eigen_vals.size}."
            )

        corrected_exp = int(round(math.log2(eigen_vals.size)))
        if 2 ** corrected_exp != eigen_vals.size:
            raise RuntimeError(
                "tfBM Wood-Chan approximation returned an eigenvalue vector "
                f"whose length {eigen_vals.size} is not a power of two."
            )
        if corrected_exp > int(max_embedding_exp):
            raise RuntimeError(
                "tfBM Wood-Chan approximation returned an eigenvalue vector "
                "larger than the configured maximum embedding."
            )

        returned_exp = corrected_exp

    return returned_exp, eigen_vals


# Patch both the symbol imported into tfbm.TFBM and the source module.  This is
# executed in every worker process too, so ProcessPoolExecutor simulations use
# the same corrected package behavior.
_TFBM_BASE_MODULE.find_optimal_eigenvals = _find_optimal_eigenvals_compat
_TFBM_APPROX_MODULE.find_optimal_eigenvals = _find_optimal_eigenvals_compat


# =============================================================================
# CONFIG
# =============================================================================

# Type-specific defaults (version 2). These reproduce the settings of the

TYPE_DEFAULTS = {
    1: dict(batch_size=64, calib_size=8192, validation_size=13107, epochs=80),
    2: dict(batch_size=14, calib_size=8192, validation_size=2458, epochs=80),
}


@dataclass
class Config:
    T_len: int = 2**12
    MASTER_SEED: int = 1234

    # -------------------------------------------------------------------------
    # Streaming/amortized training
    # -------------------------------------------------------------------------
    # Minibatch size used for each optimizer update. This default is 16; any
    # type-specific alternative (for example 16 for TFBM-II) must be set manually.
    batch_size: Optional[int] = None   # None -> TYPE_DEFAULTS[TFBM_TYPE]

    # Streaming training controls: epochs is the maximum number of training
    # epochs and steps_per_epoch is the number of optimizer updates per epoch.
    # Fresh synthetic paths are generated throughout training; there is no fixed
    # training-set size implied by these values.
    epochs: Optional[int] = None       # None -> TYPE_DEFAULTS[TFBM_TYPE]
    steps_per_epoch: int = 2048
    stream_chunk_batches: int = 64

    # Number of independent paths used to estimate feature-calibration mean/SD.
    # The statistics are computed once and then frozen for the full run. Any
    # type-specific size change must be made manually in this configuration.
    calib_size: Optional[int] = None   # None -> TYPE_DEFAULTS[TFBM_TYPE]

    # Validation is independent of the training stream and is regenerated every
    # validation_refresh_epochs. Plateau and early-stopping logic use the current
    # dimensionless score returned by eval_metrics(); no EMA is used.
    validation_size: Optional[int] = None  # None -> TYPE_DEFAULTS[TFBM_TYPE]
    # 0 = generate the validation set once and keep it fixed (version 2 default).
    validation_refresh_epochs: int = 0

    # Configurable multiplicative learning-rate profile. The helper function
    # uses zero-based epoch index e:
    #   lr(0) = paper_lr_initial
    #   lr(e) = paper_lr_warmup_multiplier * lr(e-1)
    #           for 1 <= e <= paper_lr_warmup_last_epoch
    #   lr(e) = paper_lr_decay_factor * lr(e-1)
    #           for e > paper_lr_warmup_last_epoch
    # Plateau reduction and early stopping are controlled independently by the
    # patience/factor settings below.
    paper_lr_initial: float = 1e-6
    paper_lr_warmup_multiplier: float = 5.0
    paper_lr_warmup_last_epoch: int = 4
    paper_lr_decay_factor: float = 0.975
    plateau_patience: int = 4
    plateau_factor: float = 0.4
    patience_early_stopping: int = 10

    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    huber_delta_lambda: float = 0.5

    RESULTS_ROOT: str = "./FINAL_VERSION_TFBM_RESULTS"

    # -------------------------------------------------------------------------
    # Native tfBM package simulator
    # -------------------------------------------------------------------------
    TFBM_TYPE: int = int(os.environ.get("TFBM_TYPE", "2"))
    TFBM_METHOD: str = "wood-chan"
    allow_approximation: bool = True
    T: Optional[float] = None
    SIM_LAMBDA_FLOOR: float = 1e-3
    SILENCE_TFBM_OUTPUT: bool = True

    # TFBM-I/II lambda upper bound. 
    lambda_max: float = 1.5


    # -------------------------------------------------------------------------
    # Monte Carlo evaluation
    # -------------------------------------------------------------------------
    n_MC: int = 5000
    MC_H_GRID: Optional[Tuple[float, ...]] = None
    MC_LAMBDA_GRID: Optional[Tuple[float, ...]] = None
    SAVE_MC_RAW: bool = True

    # Parallel path generation. Set to 1 for easiest debugging.
    NUM_WORKERS: int = max(1, min(12, (os.cpu_count() or 2) - 1))
    WORKER_BLOCK_SIZE: int = 16

    def __post_init__(self):
        if self.TFBM_TYPE not in (1, 2):
            raise ValueError("TFBM_TYPE must be 1, or 2")
        for key, value in TYPE_DEFAULTS[self.TFBM_TYPE].items():
            if getattr(self, key) is None:
                setattr(self, key, value)
        if self.T_len < 32:
            raise ValueError("T_len must be >= 32.")
        if self.TFBM_TYPE not in (1, 2):
            raise ValueError("TFBM_TYPE must be 1, or 2.")
        if self.TFBM_METHOD not in ("wood-chan", "davies-harte", "cholesky"):
            raise ValueError(
                "TFBM_METHOD must be 'wood-chan', 'davies-harte', or 'cholesky'."
            )
        if self.SIM_LAMBDA_FLOOR <= 0.0:
            raise ValueError("SIM_LAMBDA_FLOOR must be positive.")
        if self.batch_size < 1 or self.steps_per_epoch < 1:
            raise ValueError("batch_size and steps_per_epoch must be positive.")
        if self.stream_chunk_batches < 1:
            raise ValueError("stream_chunk_batches must be positive.")
        if self.calib_size < 100 or self.validation_size < 100:
            raise ValueError("Calibration/validation sets are unexpectedly small.")
        if self.paper_lr_initial <= 0.0:
            raise ValueError("paper_lr_initial must be positive.")
        if self.paper_lr_warmup_multiplier <= 0.0:
            raise ValueError("paper_lr_warmup_multiplier must be positive.")
        if self.paper_lr_warmup_last_epoch < 0:
            raise ValueError("paper_lr_warmup_last_epoch must be nonnegative.")
        if not (0.0 < self.paper_lr_decay_factor <= 1.0):
            raise ValueError("paper_lr_decay_factor must lie in (0,1].")
        if self.plateau_patience < 1:
            raise ValueError("plateau_patience must be positive.")
        if not (0.0 < self.plateau_factor < 1.0):
            raise ValueError("plateau_factor must lie in (0,1).")
        if self.patience_early_stopping < 1:
            raise ValueError("patience_early_stopping must be positive.")

        # Retain exactly T_len values with dt=1.
        self.N = self.T_len - 1
        target_T = float(self.N)
        if self.T is not None and not math.isclose(
            float(self.T), target_T, rel_tol=0.0, abs_tol=0.0
        ):
            raise ValueError(
                "This pipeline requires dt=1, hence T must equal N=T_len-1. "
                f"Leave T=None or set T={self.N}."
            )
        self.T = target_T
        self.dt = self.T / self.N
      
        self.H_min = 0.01
        self.H_max = 0.99
        self.lambda_min = max(2.0 / self.T_len, self.SIM_LAMBDA_FLOOR)
        
        if self.MC_H_GRID is None:
            self.MC_H_GRID = (0.15, 0.35, 0.65, 0.85)
        if self.MC_LAMBDA_GRID is None:
            self.MC_LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0)

        if not (0.0 < self.lambda_min < self.lambda_max):
            raise ValueError(
                f"Invalid lambda interval [{self.lambda_min}, {self.lambda_max}]."
            )

        self.log_min = math.log(self.lambda_min)
        self.log_max = math.log(self.lambda_max)
        self.MC_H_GRID = tuple(float(v) for v in self.MC_H_GRID)
        self.MC_LAMBDA_GRID = tuple(float(v) for v in self.MC_LAMBDA_GRID)


def _cli_overrides() -> dict:
    """Parse command-line options when run as a script (version 2)."""
    if __name__ != "__main__":
        return {}
    import argparse
    parser = argparse.ArgumentParser(description="Neural estimator for TFBM-I/II.")
    parser.add_argument("--type", type=int, choices=(1, 2), default=1)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--calib-size", type=int)
    parser.add_argument("--validation-size", type=int)
    parser.add_argument("--n-mc", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--results-root", type=str)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end test run (minutes); results are meaningless")
    args = parser.parse_args()
    out = {"TFBM_TYPE": args.type}
    if args.smoke:
        out.update(epochs=2, steps_per_epoch=4, stream_chunk_batches=2, batch_size=8,
                   calib_size=200, validation_size=200, n_MC=20)
    for key, attr in (("epochs", "epochs"), ("batch_size", "batch_size"),
                      ("calib_size", "calib_size"), ("validation_size", "validation_size"),
                      ("n_mc", "n_MC"), ("seed", "MASTER_SEED"),
                      ("workers", "NUM_WORKERS"), ("results_root", "RESULTS_ROOT")):
        value = getattr(args, key)
        if value is not None:
            out[attr] = value
    return out


CFG = Config(**_cli_overrides())

@dataclass(frozen=True)
class SimulationSettings:
    """Immutable simulator/preprocessing settings passed explicitly to workers."""

    T_len: int
    N: int
    T: float
    TFBM_TYPE: int
    TFBM_METHOD: str
    allow_approximation: bool
    SIM_LAMBDA_FLOOR: float
    SILENCE_TFBM_OUTPUT: bool


def simulation_settings_from_cfg() -> SimulationSettings:
    """Snapshot the resolved simulation settings from the current parent CFG."""
    return SimulationSettings(
        T_len=int(CFG.T_len),
        N=int(CFG.N),
        T=float(CFG.T),
        TFBM_TYPE=int(CFG.TFBM_TYPE),
        TFBM_METHOD=str(CFG.TFBM_METHOD),
        allow_approximation=bool(CFG.allow_approximation),
        SIM_LAMBDA_FLOOR=float(CFG.SIM_LAMBDA_FLOOR),
        SILENCE_TFBM_OUTPUT=bool(CFG.SILENCE_TFBM_OUTPUT),
    )


# CFG is intentionally the single parent-process configuration object. If this
# module is imported by a driver, prefer replacing CFG with a freshly constructed
# Config(...) rather than mutating individual derived fields after construction.
# Parallel workers do not inherit CFG implicitly: _parallel_feature_rows() sends
# them the explicit SimulationSettings snapshot defined above.


# =============================================================================
# REPRODUCIBILITY / DEVICE
# =============================================================================

def set_global_seed(seed: int) -> None:
    """Seed every RNG controlled by this estimator from one master seed."""
    seed = int(seed)

    # PYTHONHASHSEED is recorded here for child processes and run metadata. For
    # bit-for-bit hash randomization across fresh interpreter launches, it is best
    # to start Python with the same PYTHONHASHSEED environment value as well.
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required by deterministic CUDA matrix operations when supported. Set this
    # before the first CUDA computation.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if getattr(torch.backends, "cudnn", None) is not None:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # warn_only avoids crashing if the local PyTorch/tfBM stack contains an
    # operation for which no deterministic implementation exists.
    torch.use_deterministic_algorithms(True, warn_only=True)


def derived_seed(stream: int, index: int = 0) -> int:
    """
    Deterministically derive an internal RNG stream from MASTER_SEED.

    MASTER_SEED is the only seed the user sets. Deterministic child streams are
    derived from it so independent trajectories, validation data, minibatch
    shuffles, and Monte Carlo cells do not reuse identical random numbers.
    """
    sequence = np.random.SeedSequence(
        [int(CFG.MASTER_SEED), int(stream), int(index)]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


set_global_seed(CFG.MASTER_SEED)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else (
        "mps"
        if getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
        else "cpu"
    )
)


# =============================================================================
# NATIVE tfBM SAFE SIMULATION
# =============================================================================

def selected_tfbm_class(tfbm_type: Optional[int] = None):
    """Return the requested tfBM class; default to the parent CFG type."""
    kind = CFG.TFBM_TYPE if tfbm_type is None else int(tfbm_type)
    return {1: TFBM1, 2: TFBM2}[kind]


def effective_simulation_lambda(
    lam: float,
    settings: Optional[SimulationSettings] = None,
) -> float:
    """Apply the configured safe lower floor to lambda."""
    lam = float(lam)
    if not np.isfinite(lam):
        raise ValueError("lambda must be finite.")
    floor = (
        float(CFG.SIM_LAMBDA_FLOOR)
        if settings is None
        else float(settings.SIM_LAMBDA_FLOOR)
    )
    return max(lam, floor)


def _seed_numpy_for_simulation(seed: Optional[int]) -> None:
    """Seed the legacy NumPy/Python RNGs used internally by the tfBM package."""
    if seed is None:
        return
    # np.random.seed accepts the full unsigned-32-bit range [0, 2**32 - 1].
    # Modulo 2**32 preserves that range and avoids the former off-by-one mapping
    # that collapsed seed 2**32 - 1 onto zero.
    normalized_seed = int(seed) % (2**32)
    random.seed(normalized_seed)
    np.random.seed(normalized_seed)


@contextmanager
def _quiet_tfbm_generator(silence: Optional[bool] = None):
    """
    Suppress verbose messages emitted by the native tfBM package.

    This hides diagnostic output such as embedding-search messages, eigenvalue
    dumps, and fallback announcements while preserving exceptions.  Set
    CFG.SILENCE_TFBM_OUTPUT=False temporarily when simulator diagnostics are
    needed for debugging.
    """
    should_silence = CFG.SILENCE_TFBM_OUTPUT if silence is None else bool(silence)
    if not should_silence:
        yield
        return

    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                yield


def create_tfbm_generator(
    H: float,
    lam: float,
    *,
    tfbm_type: Optional[int] = None,
    settings: Optional[SimulationSettings] = None,
):
    """
    Construct the selected tfBM object through the package's public constructor.

    The resolved SimulationSettings provide T, N, method, approximation policy,
    and the safe lambda floor. Synthetic trajectories are subsequently obtained
    through generator.generate_samples(...).
    """
    sim = simulation_settings_from_cfg() if settings is None else settings
    kind = sim.TFBM_TYPE if tfbm_type is None else int(tfbm_type)
    cls = selected_tfbm_class(kind)
    lam_eff = effective_simulation_lambda(lam, settings=sim)

    try:
        return cls(
            H=float(H),
            T=float(sim.T),
            N=int(sim.N),
            lambd=float(lam_eff),
            method=sim.TFBM_METHOD,
            allow_approximation=sim.allow_approximation,
        )
    except TypeError as exc:
        raise TypeError(
            f"Installed {cls.__module__}.{cls.__name__} is not compatible with "
            "the required README-style public constructor "
            "(H=..., T=..., N=..., lambd=..., method=..., allow_approximation=...). "
            f"Original error: {exc}"
        ) from exc


def _as_path_matrix(
    trajectories,
    num_samples: int,
    *,
    T_len: Optional[int] = None,
) -> np.ndarray:
    target_len = int(CFG.T_len if T_len is None else T_len)
    paths = np.asarray(trajectories, dtype=np.float64)
    paths = np.squeeze(paths)

    if paths.ndim == 1:
        if num_samples != 1:
            raise ValueError(
                "Generator returned one path although multiple were requested."
            )
        paths = paths.reshape(1, -1)
    elif paths.ndim == 2:
        if paths.shape[0] == num_samples:
            pass
        elif paths.shape[1] == num_samples:
            paths = paths.T
        else:
            raise ValueError(
                f"Unexpected generated shape {paths.shape}; one axis must equal "
                f"num_samples={num_samples}."
            )
    else:
        matching = [
            axis for axis, length in enumerate(paths.shape)
            if length == num_samples
        ]
        if not matching:
            raise ValueError(f"Unexpected package output shape {paths.shape}.")
        paths = np.moveaxis(paths, matching[0], 0).reshape(num_samples, -1)

    if paths.shape[1] < target_len:
        raise ValueError(
            f"Generated path length {paths.shape[1]} < T_len={target_len}."
        )
    paths = paths[:, :target_len]

    if not np.all(np.isfinite(paths)):
        raise FloatingPointError("NaN or infinity in tfBM simulation.")
    return np.ascontiguousarray(paths, dtype=np.float64)


def simulate_tfbm_path(
    T_len: int,
    H: float,
    lam: float,
    *,
    seed: Optional[int] = None,
    tfbm_type: Optional[int] = None,
    settings: Optional[SimulationSettings] = None,
) -> np.ndarray:
    """
    Generate one tfBM path through the package's public simulation API.

    The function constructs one tfBM object, calls generate_samples() with
    num_of_samples=1 and get_increments=False, validates the returned shape, and
    returns the first retained path. It is used by calibration and streaming
    training feature generation.
    """
    sim = simulation_settings_from_cfg() if settings is None else settings
    if int(T_len) != int(sim.T_len):
        raise ValueError(
            f"This simulator is configured for T_len={sim.T_len}, received {T_len}."
        )

    _seed_numpy_for_simulation(seed)

    # The native package can be extremely verbose (embedding exponents,
    # eigenvalues, and fallback messages). Silence only that simulator call;
    # exceptions still propagate normally.
    with _quiet_tfbm_generator(sim.SILENCE_TFBM_OUTPUT):
        obj = create_tfbm_generator(
            H,
            lam,
            tfbm_type=tfbm_type,
            settings=sim,
        )
        trajectories = obj.generate_samples(
            num_of_samples=1,
            get_increments=False,
        )

    return _as_path_matrix(trajectories, 1, T_len=sim.T_len)[0]


def generate_paths(
    H: float,
    lam: float,
    num_samples: int,
    *,
    seed: Optional[int] = None,
    settings: Optional[SimulationSettings] = None,
) -> np.ndarray:
    """
    Generate independent paths with ONE package generator for a fixed (H, lambda).

    This follows the README usage directly:

        generator.generate_samples(
            num_of_samples=num_samples,
            get_increments=False,
        )

    Therefore:
      * training/calibration calls use num_samples=1 because each row has its own
        independently sampled (H, lambda);
      * a Monte Carlo cell can request all n_MC independent realizations at once
        because the whole cell shares the same fixed (H, lambda).

    The tfBM package reuses the covariance / embedding work within that call.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")

    sim = simulation_settings_from_cfg() if settings is None else settings
    _seed_numpy_for_simulation(seed)

    with _quiet_tfbm_generator(sim.SILENCE_TFBM_OUTPUT):
        obj = create_tfbm_generator(H, lam, settings=sim)
        trajectories = obj.generate_samples(
            num_of_samples=int(num_samples),
            get_increments=False,
        )

    return _as_path_matrix(
        trajectories,
        int(num_samples),
        T_len=sim.T_len,
    )


# =============================================================================
# TYPE-SPECIFIC PATH PREPROCESSING
# =============================================================================

def scale_series(x: np.ndarray) -> np.ndarray:
    """
    Exact Python analogue of R:
        s <- sd(x)
        (x - mean(x)) / s

    R sd() is the sample standard deviation, hence ddof=1.
    """
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x, ddof=1))
    if not np.isfinite(s) or s < 1e-8:
        s = 1.0
    return (x - float(np.mean(x))) / s


def center_series(x: np.ndarray) -> np.ndarray:
    """Center a path without changing its pathwise amplitude."""
    x = np.asarray(x, dtype=np.float64)
    return x - float(np.mean(x))


def preprocess_series(
    x: np.ndarray,
    *,
    tfbm_type: Optional[int] = None,
    T_len: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Path-preprocessing phase applied before feature extraction in training,
    and Monte Carlo evaluation:

        TFBM-I and TFBM-II:
            finite values -> first T_len -> center -> sample-SD standardize


    The second preprocessing phase is unchanged for every type: after the 52
    features are computed, they are z-scored with calibration-set mean/SD.

    Linear detrending is intentionally NOT applied.
    """
    kind = int(CFG.TFBM_TYPE if tfbm_type is None else tfbm_type)
    target_len = int(CFG.T_len if T_len is None else T_len)

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x_clean = x[np.isfinite(x)]

    if x_clean.size < target_len:
        return None

    x_target = x_clean[:target_len]

    # Version 2: every type is centered and divided by its sample SD, so the
    # estimators do not depend on the (unknown) amplitude of the path.
    return scale_series(x_target)


def path_preprocessing_description() -> str:
    return "center -> sample-SD standardize (all types)"


# =============================================================================
# NON-WAVELET MULTISCALE FEATURE EXTRACTION
# =============================================================================

# The fixed scale grids are dyadic and are chosen for the default T_len=4096.
# Feature functions include guards for scales that are invalid for shorter input.
# Direct multiscale statistics are retained rather than replacing them with ratios.
ACF_LAGS = np.asarray(
    [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
    dtype=np.int64,
)
DMA_WINDOWS = np.asarray(
    [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048],
    dtype=np.int64,
)
TAMSD_LAGS = np.asarray(
    [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
    dtype=np.int64,
)
PVAR_POWERS = (1.0, 2.0, 3.0, 4.0)
PVAR_STRIDES = (1, 2, 8, 32)

_EPS = 1e-15


def _safe_log_positive(value: float) -> float:
    """Natural log of a positive statistic with only numerical protection."""
    return float(math.log(max(float(value), _EPS)))


def _increment_acf(increments: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """
    Sample autocorrelation of the stationary increment sequence, obtained by
    normalizing the paper-style lag-k sample autocovariance by its lag-zero
    value.

    For centered increments u_t, define

        gamma_hat(k) =
            1/(N-k) * sum_{t=1}^{N-k} u_t u_{t+k},

    while at lag zero

        gamma_hat(0) =
            1/N * sum_{t=1}^{N} u_t^2.

    Therefore the lag-k autocorrelation feature is

        rho_hat(k)
          = gamma_hat(k) / gamma_hat(0)
          = [N/(N-k)]
            * sum_{t=1}^{N-k} u_t u_{t+k}
            / sum_{t=1}^{N} u_t^2.

    The finite-sample factor N/(N-k) is required because the lag-k
    autocovariance averages over N-k products whereas the lag-zero variance
    averages over N products.

    Scientific motivation:
    TFGN is the stationary increment process of tfBM, and its correlation
    changes from fractional-like behavior at moderate lags to a tempered,
    faster decay at large lags (Meerschaert & Sabzikar, 2013).
    """
    z = np.asarray(increments, dtype=np.float64)
    z = z - float(np.mean(z))
    denom = float(np.dot(z, z))

    if not np.isfinite(denom) or denom <= _EPS:
        return np.zeros(len(lags), dtype=np.float64)

    out = np.empty(len(lags), dtype=np.float64)
    n = z.size
    for j, lag in enumerate(lags):
        k = int(lag)
        if k <= 0 or k >= n:
            out[j] = 0.0
        else:
            finite_sample_factor = float(n) / float(n - k)
            out[j] = float(
                finite_sample_factor * np.dot(z[:-k], z[k:]) / denom
            )
    return out


def _dma_variance(path: np.ndarray, window: int) -> float:
    r"""
    Backward detrending-moving-average generalized variance.

    For window n,

        \tilde X_n(i) = (1/n) sum_{k=0}^{n-1} X_{i-k},

        DMA(n) = mean_i [X_i - \tilde X_n(i)]^2.

    This is the direct moving-average detrending statistic whose fractional
    scaling is analyzed by Arianos & Carbone (2007).
    """
    x = np.asarray(path, dtype=np.float64)
    n = int(window)
    if n < 2 or n > x.size:
        return _EPS

    kernel = np.ones(n, dtype=np.float64) / float(n)
    moving = np.convolve(x, kernel, mode="valid")
    aligned = x[n - 1:]
    residual = aligned - moving
    return float(np.mean(residual * residual))


def _tamsd(path: np.ndarray, lag: int) -> float:
    r"""
    Time-averaged mean-squared displacement at lag k:

        TAMSD(k) = 1/(N-k) sum_{t=1}^{N-k} (X_{t+k} - X_t)^2.

    TAMSD is a standard fBm roughness/scaling statistic and is directly
    sensitive to H (Sikora, Burnecki & Wylomanska, 2017).
    """
    x = np.asarray(path, dtype=np.float64)
    k = int(lag)
    if k < 1 or k >= x.size:
        return _EPS
    d = x[k:] - x[:-k]
    return float(np.mean(d * d))


def _empirical_pvariation(path: np.ndarray, p: float, stride: int) -> float:
    r"""
    Empirical p-variation statistic at resolution r:

        V_p(r) = mean_j |X_{j+r} - X_j|^p,

    evaluated on the regular stride-r subgrid.  We retain the statistic itself
    (in log space), rather than turning it into a separate H estimate.
    """
    x = np.asarray(path, dtype=np.float64)
    r = int(stride)
    sampled = x[::r]
    if sampled.size < 2:
        return _EPS
    d = np.abs(np.diff(sampled))
    return float(np.mean(d ** float(p)))


def _loglog_slope(values: np.ndarray, scales: np.ndarray) -> float:
    """Least-squares slope of log(values) against log(scales)."""
    y = np.log(np.maximum(np.asarray(values, dtype=np.float64), _EPS))
    x = np.log(np.asarray(scales, dtype=np.float64))
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    if denom <= _EPS:
        return 0.0
    return float(np.dot(xc, y - np.mean(y)) / denom)


def _coarse_minus_fine_slope(
    values: np.ndarray,
    scales: np.ndarray,
    block_size: int = 5,
) -> float:
    """Difference between coarse- and fine-scale log-log slopes."""
    values = np.asarray(values, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    b = int(block_size)
    if values.size < 2 * b:
        return 0.0
    fine = _loglog_slope(values[:b], scales[:b])
    coarse = _loglog_slope(values[-b:], scales[-b:])
    return float(coarse - fine)


def extract_features(x: np.ndarray) -> np.ndarray:
    """
    Extract 52 non-wavelet multiscale features.

    11 increment ACF + 10 log-DMA + 11 log-TAMSD + 16 log p-variation
    + 4 DMA/TAMSD slope/bending summaries = 52.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = x.reshape(-1)

    increments = np.diff(x)
    acf_values = _increment_acf(increments, ACF_LAGS)

    dma_raw = np.asarray([_dma_variance(x, int(w)) for w in DMA_WINDOWS], dtype=np.float64)
    dma_values = np.log(np.maximum(dma_raw, _EPS))

    tamsd_raw = np.asarray([_tamsd(x, int(k)) for k in TAMSD_LAGS], dtype=np.float64)
    tamsd_values = np.log(np.maximum(tamsd_raw, _EPS))

    pvar_values = np.asarray(
        [_safe_log_positive(_empirical_pvariation(x, p, stride))
         for p in PVAR_POWERS for stride in PVAR_STRIDES],
        dtype=np.float64,
    )

    summaries = np.asarray([
        _loglog_slope(dma_raw, DMA_WINDOWS),
        _loglog_slope(tamsd_raw, TAMSD_LAGS),
        _coarse_minus_fine_slope(dma_raw, DMA_WINDOWS, block_size=5),
        _coarse_minus_fine_slope(tamsd_raw, TAMSD_LAGS, block_size=5),
    ], dtype=np.float64)

    feats = np.concatenate((acf_values, dma_values, tamsd_values, pvar_values, summaries))
    feats[~np.isfinite(feats)] = 0.0
    return feats.astype(np.float64, copy=False)


FEATURE_DIM = int(
    extract_features(
        np.random.default_rng(derived_seed(10)).normal(size=CFG.T_len)
    ).size
)
if FEATURE_DIM != 52:
    raise RuntimeError(
        f"Expected 52 non-wavelet features, received {FEATURE_DIM}."
    )


# =============================================================================
# CALIBRATION + STREAMING DATASET GENERATION
# =============================================================================

@dataclass
class Calibration:
    mu: np.ndarray
    sd: np.ndarray


def normalize_features(X: np.ndarray, calibration: Calibration) -> np.ndarray:
    """Apply the frozen calibration-set mean/sample-SD z-score."""
    X = np.asarray(X, dtype=np.float64)
    X = (X - calibration.mu) / calibration.sd
    X[~np.isfinite(X)] = 0.0
    return X


_WORKER_SIMULATION_SETTINGS: Optional[SimulationSettings] = None

# Version 2: number of simulated calibration/training/validation paths and how
# many of them used the circulant-embedding approximation (parent process).
SIM_APPROX = {"paths": 0, "approximated": 0}


def _initialize_feature_worker(settings: SimulationSettings) -> None:
    """Install the parent process's resolved settings in one worker process."""
    global _WORKER_SIMULATION_SETTINGS
    _WORKER_SIMULATION_SETTINGS = settings


def _simulate_feature_row(task: Tuple[float, float, int]) -> np.ndarray:
    """Simulate and featurize one independent path."""
    H, lam, seed = task
    sim = (
        simulation_settings_from_cfg()
        if _WORKER_SIMULATION_SETTINGS is None
        else _WORKER_SIMULATION_SETTINGS
    )

    _TFBM_APPROX_MODULE.LAST_INFO.clear()
    path = simulate_tfbm_path(
        sim.T_len,
        H,
        lam,
        seed=int(seed),
        settings=sim,
    )
    x = preprocess_series(
        path,
        tfbm_type=sim.TFBM_TYPE,
        T_len=sim.T_len,
    )
    if x is None:
        raise RuntimeError("Generated path unexpectedly failed preprocessing.")
    approximated = float(bool(_TFBM_APPROX_MODULE.LAST_INFO.get("approximated", False)))
    return np.append(extract_features(x), approximated)


def _parallel_feature_rows(
    H_values: np.ndarray,
    lambda_values: np.ndarray,
    seeds: np.ndarray,
) -> np.ndarray:
    """Generate one feature row per independently simulated path, spawn-safely."""
    tasks = [
        (float(H), float(lam), int(seed))
        for H, lam, seed in zip(H_values, lambda_values, seeds)
    ]
    sim = simulation_settings_from_cfg()

    if CFG.NUM_WORKERS <= 1:
        rows = [_simulate_feature_row(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=CFG.NUM_WORKERS,
            initializer=_initialize_feature_worker,
            initargs=(sim,),
        ) as executor:
            rows = list(
                executor.map(
                    _simulate_feature_row,
                    tasks,
                    chunksize=max(1, CFG.WORKER_BLOCK_SIZE),
                )
            )
    rows = np.asarray(rows, dtype=np.float64)
    SIM_APPROX["paths"] += int(rows.shape[0])
    SIM_APPROX["approximated"] += int(rows[:, -1].sum())
    return rows[:, :-1]


def draw_parameters(
    size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = rng.uniform(CFG.H_min, CFG.H_max, size=size)
    log_lam = rng.uniform(CFG.log_min, CFG.log_max, size=size)
    seeds = rng.integers(1, 2**32 - 1, size=size, dtype=np.uint64)

    return H, np.exp(log_lam), seeds


def run_calibration() -> Calibration:
    H, lam, seeds = draw_parameters(CFG.calib_size, derived_seed(20))
    X = _parallel_feature_rows(H, lam, seeds)

    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0

    return Calibration(
        mu=np.asarray(mu, dtype=np.float64),
        sd=np.asarray(sd, dtype=np.float64),
    )


def generate_dataset_chunk(
    chunk_size: int,
    calibration: Calibration,
    seed: int,
) -> TensorDataset:
    """Generate a fresh independent synthetic feature/label chunk."""
    H, lam, seeds = draw_parameters(
        chunk_size,
        seed,
    )
    X_raw = _parallel_feature_rows(H, lam, seeds)
    X = normalize_features(X_raw, calibration)
    Y = np.column_stack((H, np.log(lam)))

    return TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(Y, dtype=torch.float32),
    )

# =============================================================================
# RESIDUAL NETWORK + BOUNDED H HEAD / LINEAR LOG-LAMBDA HEAD
# =============================================================================

class ResidualBlock(nn.Module):
    """Residual MLP block with Swish/SiLU and no hidden-layer normalization."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.fc1(x))
        out = self.drop(self.fc2(out))
        return self.act(out + residual)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(FEATURE_DIM, 256),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(256)
        self.res2 = ResidualBlock(256)
        self.trunk = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.H_head = nn.Linear(64, 1)
        self.log_lambda_head = nn.Linear(64, 1)

        # Learned homoscedastic task uncertainties (Kendall-style weighting).
        self.log_var_H = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.log_var_lambda = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.register_buffer("H_min_buf", torch.tensor(float(CFG.H_min)))
        self.register_buffer("H_range_buf", torch.tensor(float(CFG.H_max - CFG.H_min)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.res1(x)
        x = self.res2(x)
        h = self.trunk(x)

        # H remains physically bounded during both training and inference.
        H_out = self.H_min_buf + self.H_range_buf * torch.sigmoid(self.H_head(h))

        # Keep log(lambda) linear during training.  This avoids the vanishing
        # sigmoid gradient near the upper end of the lambda interval.  Physical
        # clipping is applied only by predict_model() at inference.
        log_lambda_out = self.log_lambda_head(h)
        return torch.cat((H_out, log_lambda_out), dim=1)


def build_model() -> Net:
    """Build the single deterministically initialized estimator network."""
    seed = derived_seed(200)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return Net().to(DEVICE)


def multitask_loss(
    net: Net,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """H-MSE + log-lambda Huber with learned homoscedastic weighting."""
    loss_H = torch.mean((pred[:, 0] - target[:, 0]) ** 2)
    loss_L = nn.functional.huber_loss(
        pred[:, 1],
        target[:, 1],
        delta=CFG.huber_delta_lambda,
        reduction="mean",
    )

    # Clamp only in the loss expression for numerical safety; the parameters
    # themselves remain trainable and are saved with each model.
    sH = torch.clamp(net.log_var_H, -8.0, 8.0)
    sL = torch.clamp(net.log_var_lambda, -8.0, 8.0)
    total = torch.exp(-sH) * loss_H + sH + torch.exp(-sL) * loss_L + sL
    return total, loss_H, loss_L


@torch.no_grad()
def eval_metrics(net: Net, loader: DataLoader) -> Dict[str, float]:
    """Fixed-scale validation metrics independent of learned task weights."""
    net.eval()
    n = 0
    sum_h_sq = 0.0
    sum_l_sq = 0.0
    sum_huber_l = 0.0
    for X_b, Y_b in loader:
        X_b = X_b.to(DEVICE)
        Y_b = Y_b.to(DEVICE)
        pred = net(X_b)
        dh = pred[:, 0] - Y_b[:, 0]
        dl = pred[:, 1] - Y_b[:, 1]
        bs = int(X_b.shape[0])
        n += bs
        sum_h_sq += float(torch.sum(dh * dh).item())
        sum_l_sq += float(torch.sum(dl * dl).item())
        sum_huber_l += float(
            nn.functional.huber_loss(
                pred[:, 1],
                Y_b[:, 1],
                delta=CFG.huber_delta_lambda,
                reduction="sum",
            ).item()
        )

    n = max(1, n)
    h_mse = sum_h_sq / n
    log_l_mse = sum_l_sq / n
    log_l_huber = sum_huber_l / n
    # Dimensionless, fixed validation score used for model selection.
    score = (
        h_mse / max((CFG.H_max - CFG.H_min) ** 2, 1e-12)
        + log_l_mse / max((CFG.log_max - CFG.log_min) ** 2, 1e-12)
    )
    return {
        "score": float(score),
        "H_mse": float(h_mse),
        "log_lambda_mse": float(log_l_mse),
        "log_lambda_huber": float(log_l_huber),
    }


def paper_learning_rate(epoch_zero_based: int) -> float:
    """Return the configurable zero-based multiplicative base learning rate.

    Training epoch 1 passes epoch_zero_based=0. Warmup multiplication is applied
    through CFG.paper_lr_warmup_last_epoch; geometric decay is applied afterward.
    Plateau reductions are tracked separately in train_model() as a persistent
    multiplicative factor on top of this base profile.
    """
    ep = int(epoch_zero_based)
    if ep < 0:
        raise ValueError("epoch_zero_based must be nonnegative.")

    if ep == 0:
        return float(CFG.paper_lr_initial)

    warmup_last = int(CFG.paper_lr_warmup_last_epoch)
    if ep <= warmup_last:
        return float(
            CFG.paper_lr_initial
            * (CFG.paper_lr_warmup_multiplier ** ep)
        )

    warmup_peak = (
        CFG.paper_lr_initial
        * (CFG.paper_lr_warmup_multiplier ** warmup_last)
    )
    return float(
        warmup_peak
        * (CFG.paper_lr_decay_factor ** (ep - warmup_last))
    )


# =============================================================================
# STREAMING SINGLE-MODEL TRAINING
# =============================================================================

def train_model(
    calibration: Calibration,
) -> Tuple[Net, pd.DataFrame]:
    """Train one network on fresh synthetic chunks generated every epoch."""
    model = build_model()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.paper_lr_initial,
        weight_decay=CFG.weight_decay,
    )

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    # Two independent stagnation counters are maintained: one controls plateau
    # LR reduction and the other controls early stopping. Their thresholds come
    # directly from CFG.plateau_patience and CFG.patience_early_stopping.
    plateau_bad_epochs = 0
    early_bad_epochs = 0
    plateau_multiplier = 1.0
    plateau_reductions = 0
    history_rows: List[Dict[str, float]] = []

    val_dataset: Optional[TensorDataset] = None
    val_refresh_index = 0

    for ep in range(1, CFG.epochs + 1):
        # paper_learning_rate() uses zero-based indexing; script epoch 1 maps to 0.
        scheduled_lr = paper_learning_rate(ep - 1)
        lr = float(scheduled_lr * plateau_multiplier)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if (
            val_dataset is None
            or (CFG.validation_refresh_epochs > 0
                and (ep - 1) % CFG.validation_refresh_epochs == 0)
        ):
            val_refresh_index += 1
            print(
                f"   -> Refreshing independent validation set "
                f"#{val_refresh_index} ({CFG.validation_size:,} paths)..."
            )
            val_dataset = generate_dataset_chunk(
                CFG.validation_size,
                calibration,
                derived_seed(30, val_refresh_index),
            )

        train_total = 0.0
        train_h = 0.0
        train_l = 0.0
        train_steps = 0

        completed_steps = 0
        chunk_index = 0
        while completed_steps < CFG.steps_per_epoch:
            chunk_index += 1
            chunk_steps = min(
                CFG.stream_chunk_batches,
                CFG.steps_per_epoch - completed_steps,
            )
            chunk_size = chunk_steps * CFG.batch_size

            train_dataset = generate_dataset_chunk(
                chunk_size,
                calibration,
                derived_seed(1000 + ep, chunk_index),  # v2: no overlap with streams 50/60/200
            )

            shuffle_gen = torch.Generator()
            shuffle_gen.manual_seed(derived_seed(50, ep * 10000 + chunk_index))
            loader = DataLoader(
                train_dataset,
                batch_size=CFG.batch_size,
                shuffle=True,
                drop_last=True,
                generator=shuffle_gen,
            )

            model.train()
            for local_step, (X_b, Y_b) in enumerate(loader):
                if local_step >= chunk_steps:
                    break
                X_b = X_b.to(DEVICE)
                Y_b = Y_b.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)
                pred = model(X_b)
                loss, loss_H, loss_L = multitask_loss(model, pred, Y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
                optimizer.step()

                train_total += float(loss.item())
                train_h += float(loss_H.item())
                train_l += float(loss_L.item())
                train_steps += 1

            completed_steps += chunk_steps

        val_loader = DataLoader(
            val_dataset,
            batch_size=max(CFG.batch_size, 512),
            shuffle=False,
        )
        metrics = eval_metrics(model, val_loader)
        current = float(metrics["score"])

        # Compare the current dimensionless validation score with the best score
        # stored so far. Any strict improvement resets both stagnation counters
        # and updates the checkpoint.
        improved = current < best_score
        lr_reduced_this_epoch = False

        if improved:
            best_score = current
            best_state = copy.deepcopy(model.state_dict())
            plateau_bad_epochs = 0
            early_bad_epochs = 0
        else:
            plateau_bad_epochs += 1
            early_bad_epochs += 1

            # When the plateau counter reaches its configured patience, apply the
            # configured multiplicative LR reduction and reset only that counter.
            # The independent early-stopping counter continues accumulating.
            if plateau_bad_epochs >= CFG.plateau_patience:
                plateau_multiplier *= CFG.plateau_factor
                plateau_bad_epochs = 0
                plateau_reductions += 1
                lr_reduced_this_epoch = True

        denom = max(1, train_steps)
        history_rows.append(
            {
                "epoch": int(ep),
                "scheduled_learning_rate": float(scheduled_lr),
                "learning_rate": float(lr),
                "plateau_multiplier": float(plateau_multiplier),
                "plateau_reductions": int(plateau_reductions),
                "plateau_bad_epochs": int(plateau_bad_epochs),
                "early_bad_epochs": int(early_bad_epochs),
                "train_loss": float(train_total / denom),
                "train_H_mse": float(train_h / denom),
                "train_log_lambda_huber": float(train_l / denom),
                "validation_score": float(current),
                "validation_H_mse": float(metrics["H_mse"]),
                "validation_log_lambda_mse": float(metrics["log_lambda_mse"]),
                "log_var_H": float(model.log_var_H.detach().cpu().item()),
                "log_var_lambda": float(model.log_var_lambda.detach().cpu().item()),
            }
        )

        print(
            f"Epoch {ep:02d}/{CFG.epochs:02d} | LR={lr:.3e} | "
            f"train={train_total/denom:.6f} | val={current:.6f} | "
            f"bad(plateau/early)={plateau_bad_epochs}/{early_bad_epochs} | "
            f"sH={model.log_var_H.item():+.3f} | "
            f"sL={model.log_var_lambda.item():+.3f}"
        )

        if lr_reduced_this_epoch:
            next_ep = ep + 1
            if next_ep <= CFG.epochs:
                next_base_lr = paper_learning_rate(next_ep - 1)
                next_lr = next_base_lr * plateau_multiplier
                print(
                    f"   [LR plateau] {CFG.plateau_patience} stagnant epochs: "
                    f"multiply LR by {CFG.plateau_factor:g}; "
                    f"next-epoch LR={next_lr:.3e}."
                )

        if early_bad_epochs >= CFG.patience_early_stopping:
            print(
                f"   [Early stopping] {CFG.patience_early_stopping} "
                "consecutive validation epochs without improvement."
            )
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history_rows)


# =============================================================================
# SINGLE-MODEL PREDICTION
# =============================================================================

@torch.no_grad()
def predict_model(
    model: Net,
    X: np.ndarray,
    *,
    inference_batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict bounded H and physical lambda; clip linear log(lambda) at inference."""
    X = np.asarray(X, dtype=np.float32)
    H_parts: List[np.ndarray] = []
    L_parts: List[np.ndarray] = []
    model.eval()

    for first in range(0, X.shape[0], inference_batch_size):
        X_t = torch.tensor(
            X[first:first + inference_batch_size],
            dtype=torch.float32,
            device=DEVICE,
        )
        pred = model(X_t)
        H_parts.append(pred[:, 0].cpu().numpy())

        # The log-lambda head is intentionally linear during training.  Enforce
        # the physical parameter interval only for reported/inference estimates.
        log_lambda = torch.clamp(pred[:, 1], min=CFG.log_min, max=CFG.log_max)
        L_parts.append(torch.exp(log_lambda).cpu().numpy())

    H_hat = np.concatenate(H_parts).astype(np.float64, copy=False)
    lambda_hat = np.concatenate(L_parts).astype(np.float64, copy=False)
    return H_hat, lambda_hat

# =============================================================================
# FULL CONFIGURABLE-REPLICATION MONTE CARLO GRID
# =============================================================================

def predict_paths(model: Net, calibration: Calibration, raw_paths: np.ndarray):
    """Preprocess raw paths, extract and normalize features, and predict."""
    feature_rows = np.empty((len(raw_paths), FEATURE_DIM), dtype=np.float64)
    for i, path in enumerate(raw_paths):
        x = preprocess_series(path)
        if x is None:
            raise RuntimeError("MC path unexpectedly failed preprocessing.")
        feature_rows[i] = extract_features(x)
    return predict_model(model, normalize_features(feature_rows, calibration))


def _summarize_mc_parameter(estimates: np.ndarray, truth: float) -> dict:
    estimates = np.asarray(estimates, dtype=np.float64)
    error = estimates - float(truth)
    return {
        "mean": float(np.mean(estimates)),
        "sd": float(np.std(estimates, ddof=1)),
        "bias": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
    }


def mc_eval_cell(
    model: Net,
    calibration: Calibration,
    H: float,
    lam: float,
    n_MC: Optional[int] = None,
    cell_index: int = 0,
) -> Tuple[pd.DataFrame, dict]:
    """Evaluate one fixed (H, lambda) Monte Carlo cell."""
    n_MC = CFG.n_MC if n_MC is None else int(n_MC)

    _TFBM_APPROX_MODULE.LAST_INFO.clear()
    raw_paths = generate_paths(
        H,
        lam,
        n_MC,
        seed=derived_seed(60, int(cell_index)),
    )

    _approx_flag = bool(_TFBM_APPROX_MODULE.LAST_INFO.get("approximated", False))
    H_hat, lambda_hat = predict_paths(model, calibration, raw_paths)
    H_stats = _summarize_mc_parameter(H_hat, H)
    L_stats = _summarize_mc_parameter(lambda_hat, lam)

    summary = {
        "H_true": float(H),
        "Lambda_true": float(lam),
        "n_MC": int(n_MC),
        "H_mean": H_stats["mean"],
        "H_sd": H_stats["sd"],
        "H_bias": H_stats["bias"],
        "H_rmse": H_stats["rmse"],
        "H_rmse_mcse": rmse_se(H_hat - H),
        "Lambda_mean": L_stats["mean"],
        "Lambda_sd": L_stats["sd"],
        "Lambda_bias": L_stats["bias"],
        "Lambda_rmse": L_stats["rmse"],
        "Lambda_rmse_mcse": rmse_se(lambda_hat - lam),
        "logLambda_rmse_mcse": rmse_se(np.log(lambda_hat) - np.log(lam)),
        "logLambda_bias": float(np.mean(np.log(lambda_hat) - np.log(lam))),
        "logLambda_sd": float(np.std(np.log(lambda_hat), ddof=1)),
        "logLambda_rmse": float(np.sqrt(np.mean((np.log(lambda_hat) - np.log(lam)) ** 2))),
        "lambda_hat_at_lower_bound": float(np.mean(lambda_hat <= math.exp(CFG.log_min) * (1 + 1e-9))),
        "lambda_hat_at_upper_bound": float(np.mean(lambda_hat >= math.exp(CFG.log_max) * (1 - 1e-9))),
        "simulation_approximated": bool(_approx_flag),
    }

    raw = pd.DataFrame(
        {
            "cell": cell_index,
            "rep": np.arange(n_MC),
            "path_sha256": [path_digest(path) for path in raw_paths],
            "H_true": float(H),
            "Lambda_true": float(lam),
            "H_hat": H_hat,
            "Lambda_hat": lambda_hat,
        }
    )
    return raw, summary


def run_full_mc_grid(
    model: Net,
    calibration: Calibration,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full type-specific Monte Carlo grid."""
    summary_rows = []
    raw_frames = []
    cells = cell_grid(CFG.MC_H_GRID, CFG.MC_LAMBDA_GRID, CFG.TFBM_TYPE)
    for cell_index, H, lam in cells:
        print(f"MC cell {cell_index:02d}/{len(cells):02d}: H={H:.2f}, lambda={lam:g}")
        raw, summary = mc_eval_cell(model, calibration, H, lam, cell_index=cell_index)
        summary_rows.append(summary)
        if CFG.SAVE_MC_RAW:
            raw_frames.append(raw)

    summary_df = pd.DataFrame(summary_rows)
    raw_df = (
        pd.concat(raw_frames, ignore_index=True)
        if raw_frames
        else pd.DataFrame(
            columns=["H_true", "Lambda_true", "H_hat", "Lambda_hat"]
        )
    )

    print("\n--- Monte Carlo Summary Table ---")
    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 180,
    ):
        print(summary_df.to_string(index=False))

    return summary_df, raw_df

def create_run_directory() -> Path:
    """Create one run folder so outputs from different executions never mix."""
    root = Path(CFG.RESULTS_ROOT).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / (
        f"tfbm_type{CFG.TFBM_TYPE}_seed{CFG.MASTER_SEED}_{stamp}"
    )
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect_provenance() -> dict:
    """Software, hardware and code-identity information for this run (version 2)."""
    import platform
    import socket
    import subprocess
    import sys
    import scipy
    import mpmath
    import tfbm as _tfbm_pkg
    here = Path(__file__).resolve().parent
    info = {
        "start_time": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "hostname": socket.gethostname(),
        "numpy": np.__version__, "scipy": scipy.__version__, "mpmath": mpmath.__version__,
        "pandas": pd.__version__, "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device": str(DEVICE),
        "device_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "num_workers": int(CFG.NUM_WORKERS),
        "tfbm_package_file": str(Path(_tfbm_pkg.__file__).resolve()),
        "tfbm_package_version": getattr(_tfbm_pkg, "__version__", "unknown"),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "tfbm_sha256": {p.name: _sha256(p) for p in sorted(Path(_tfbm_pkg.__file__).resolve().parent.glob("*.py"))},
    }
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here,
                                            capture_output=True, text=True, timeout=10).stdout.strip() or None
        info["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=here,
                                                capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        info["git_commit"] = None
    return info


def save_provenance(run_dir: Path, info: dict) -> Path:
    path = run_dir / "provenance.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    return path


def save_run_configuration(run_dir: Path) -> Path:
    """Save the resolved Config values used for this run."""
    path = run_dir / "run_config.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(vars(CFG), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def main() -> None:
    set_global_seed(CFG.MASTER_SEED)
    run_dir = create_run_directory()
    config_path = save_run_configuration(run_dir)
    provenance = collect_provenance()
    save_provenance(run_dir, provenance)

    print("=" * 78)
    print("STREAMING NON-WAVELET tfBM NEURAL ESTIMATOR")
    print("=" * 78)
    print(f"Run directory          : {run_dir}")
    print(f"Master seed            : {CFG.MASTER_SEED} (only estimator seed to set)")
    print(f"Computing device       : {DEVICE}")
    print(f"tfBM type              : {CFG.TFBM_TYPE}")
    print(f"Generation method      : {CFG.TFBM_METHOD}")
    print(f"Allow approximation    : {CFG.allow_approximation}")
    print("Wood-Chan compat fix   : ENABLED")
    print(f"Trajectory values      : {CFG.T_len}")
    print(f"Increments             : {CFG.N}")
    print(f"Time horizon           : {CFG.T}")
    print(f"Delta t                : {CFG.dt}")
    print("Simulation API          : native generate_samples(..., get_increments=False)")
    print(f"Safe lambda floor       : {CFG.SIM_LAMBDA_FLOOR:g}")
    print(f"Batch size              : {CFG.batch_size}")
    print(f"Epochs                  : {CFG.epochs}")
    print(f"Steps per epoch         : {CFG.steps_per_epoch}")
    print(f"Streaming chunk batches : {CFG.stream_chunk_batches}")
    print("Training generation     : FRESH synthetic chunks throughout every epoch")
    print(f"Calibration size        : {CFG.calib_size:,}")
    print("Feature calibration     : mean/sample-SD z-score")
    print(f"Validation size         : {CFG.validation_size:,}")
    print(
        "Validation refresh      : "
        + ("never (fixed validation set)" if CFG.validation_refresh_epochs <= 0
           else f"every {CFG.validation_refresh_epochs} epoch(s)")
    )
    print(f"Optimizer               : AdamW (weight_decay={CFG.weight_decay:g})")
    print(
        "LR schedule             : 1e-6 in epoch 1; x"
        f"{CFG.paper_lr_warmup_multiplier:g} per epoch through epoch "
        f"{CFG.paper_lr_warmup_last_epoch + 1}; x{CFG.paper_lr_decay_factor:g} per epoch thereafter")
    print(
        f"Plateau LR reduction    : {CFG.plateau_patience} stagnant validation epochs "
        f"-> x{CFG.plateau_factor:g}"
    )
    print(
        f"Early stopping          : {CFG.patience_early_stopping} consecutive "
        "validation epochs without improvement"
    )
    print("Task weighting          : learned task-balancing parameters (Kendall-type)")
    print("Parameter heads         : bounded sigmoid H + linear log(lambda); inference clip")
    print(f"Parallel workers        : {CFG.NUM_WORKERS}")
    print(f"H interval              : [{CFG.H_min}, {CFG.H_max}]")
    print(
        f"Lambda interval         : [{CFG.lambda_min:.12g}, {CFG.lambda_max}]"
    )
    print("Training lambda sampling: full-range log-uniform")
    evaluation_lambdas = sorted({
        lam for _, _, lam in cell_grid(CFG.MC_H_GRID, CFG.MC_LAMBDA_GRID, CFG.TFBM_TYPE)
    })
    print(f"MC lambda grid          : {tuple(evaluation_lambdas)}")
    print(f"Path preprocessing      : {path_preprocessing_description()}")
    print(
        "Features                : 11 ACF + 10 log-DMA + 11 log-TAMSD + "
        "16 log-p-variation + 4 slope/bending = 52 (NO WAVELETS)"
    )
    print("=" * 78)

    print(
        f"1. Running feature calibration "
        f"({CFG.calib_size:,} paths, feature dimension={FEATURE_DIM})..."
    )
    calibration = run_calibration()

    print(
        "2. Training single network (bounded H, linear log-lambda) with streaming synthetic data..."
    )
    model, training_history = train_model(calibration)
    training_history_path = run_dir / "training_history.csv"
    best_epoch = int(training_history.loc[training_history.validation_score.idxmin(), "epoch"])
    training_history["selected_checkpoint"] = training_history.epoch.eq(best_epoch)
    training_history.to_csv(training_history_path, index=False)
    provenance["epochs_completed"] = int(len(training_history))
    provenance["selected_epoch"] = best_epoch
    save_provenance(run_dir, provenance)
    print(f"Saved training history to '{training_history_path}'")

    model_path = run_dir / "tfbm_52features_boundedH_linearLogLambda_single_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_mean": calibration.mu,
            "feature_sd": calibration.sd,
            "config": vars(CFG),
            "master_seed": int(CFG.MASTER_SEED),
        },
        model_path,
    )

    calibration_path = run_dir / "feature_calibration.npz"
    np.savez_compressed(
        calibration_path,
        feature_mean=np.asarray(calibration.mu, dtype=np.float64),
        feature_sd=np.asarray(calibration.sd, dtype=np.float64),
    )

    print(f"Saved model/calibration to '{model_path}'")
    print(f"Saved feature calibration to '{calibration_path}'")
    print(f"Saved resolved run configuration to '{config_path}'")
    print(f"3. Running full {CFG.n_MC:,}-replication Monte Carlo grid...")
    mc_summary, mc_raw = run_full_mc_grid(model, calibration)
    mc_summary_path = run_dir / "mc_grid_summary.csv"
    mc_summary.to_csv(mc_summary_path, index=False)
    print(f"Saved Monte Carlo summary to '{mc_summary_path}'")

    if CFG.SAVE_MC_RAW:
        mc_raw_path = run_dir / "mc_grid_raw.csv"
        mc_raw.to_csv(mc_raw_path, index=False)
        print(f"Saved raw Monte Carlo estimates to '{mc_raw_path}'")

    print(f"All run results are under: {run_dir}")
    provenance["end_time"] = datetime.now().isoformat(timespec="seconds")
    provenance["simulated_training_paths"] = int(SIM_APPROX["paths"])
    provenance["training_paths_using_embedding_approximation"] = int(SIM_APPROX["approximated"])
    save_provenance(run_dir, provenance)
    print(
        f"Embedding approximation used for {SIM_APPROX['approximated']:,} of "
        f"{SIM_APPROX['paths']:,} calibration/training/validation paths."
    )
    print("DONE")

if __name__ == "__main__":
    # Required for safe multiprocessing on Windows/macOS and recommended on HPC.
    main()
