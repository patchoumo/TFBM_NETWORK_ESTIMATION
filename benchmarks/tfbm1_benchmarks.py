"""
Likelihood benchmarks for tempered fractional Brownian motion of the first kind
(TFBM-I, Meerschaert & Sabzikar 2013).

Observed path  Y_k = B(k), k = 0..N  (unit sampling); increments
X_k = Y_{k+1} - Y_k are stationary Gaussian with autocovariance

    r(k) = sigma2 * 0.5 * (V(|k+1|) - 2 V(|k|) + V(|k-1|)),
    V(t) = 2 Gamma(2H) / (2 lam)^(2H)
           - 2 Gamma(H+1/2)/sqrt(pi) * (|t|/(2 lam))^H * K_H(lam |t|),   V(0) = 0.

Contents
--------
tfbm1_variance(t, H, lam)            robust V(t) (series for lam*t <= 1)
tfgn_acov(H, lam, n, sigma2=1)       increment autocovariance r(0..n-1)
tfgn_spectral_density(...)           f(w) by FFT of a long acov ('fft') or by the
                                     exact aliased continuous-time spectrum ('alias')
durbin_levinson(r, x)                exact quadratic form + log-determinant, O(n^2)
profile_loglik(x, H, lam)            exact Gaussian log-lik with sigma2 profiled out
mle_tfbm1(x, ...)                    exact MLE of (H, lam, sigma2)
whittle_tfbm1(x, ...)                profiled Whittle estimator
fisher_exact / fisher_whittle        Fisher information for (H, log lam, log sigma2)
crlb_tfbm1(H, lam, n, method)        CRLB standard deviations
simulate_tfbm1_increments(...)       exact circulant-embedding simulator (validation only)

Numba is used for the Durbin-Levinson recursion when available; otherwise a
numpy fallback is used (about 10x slower).
"""
from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.special import gammaln, gamma, kve, zeta

try:  # optional acceleration
    import numba as _nb

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _nb = None
    HAVE_NUMBA = False

LOG_LAM_BOUNDS = (math.log(1e-3), math.log(1.5))
H_BOUNDS = (0.01, 0.99)
_Z_SERIES = 1.0          # use the power series for z = lam*t <= _Z_SERIES
_N_SERIES = 30           # number of series terms (ample for z <= 1)


# =============================================================================
# Variance function V(t) and increment autocovariance
# =============================================================================

def _consts(H: float):
    A = 2.0 * math.exp(math.lgamma(2 * H)) * 2.0 ** (-2 * H)           # g(inf)
    c = 2.0 * math.exp(math.lgamma(H + 0.5)) / math.sqrt(math.pi) * 2.0 ** (-H)
    return A, c


def _g_scaled(z: np.ndarray, H: float) -> np.ndarray:
    """g(z) with V(t) = lam^(-2H) g(lam t);  g(z) = A - c z^H K_H(z).

    For z <= 1 the constant A cancels analytically against the k=0 term of the
    small-argument expansion of z^H K_H(z); the remaining series is evaluated
    directly, so there is no catastrophic cancellation for small lam*t.
    """
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    A, c = _consts(H)
    small = (z > 0) & (z <= _Z_SERIES)
    big = z > _Z_SERIES
    if np.any(big):
        zb = z[big]
        out[big] = A - c * np.exp(H * np.log(zb) - zb) * kve(H, zb)
    if np.any(small):
        zs = z[small]
        q = (zs / 2.0) ** 2
        k = np.arange(_N_SERIES, dtype=float)
        # coefficients 1/(k! Gamma(k+H+1)) and 1/(k! Gamma(k-H+1)), k>=1
        logk_fact = gammaln(k + 1)
        a2 = np.exp(-logk_fact - gammaln(k + H + 1))
        a1 = np.exp(-logk_fact[1:] - gammaln(k[1:] - H + 1))
        qp = q[:, None] ** k[None, :]
        S2 = qp @ a2
        S1p = qp[:, 1:] @ a1
        pref = c * math.pi / (2.0 * math.sin(math.pi * H))
        out[small] = pref * (2.0 ** (-H) * zs ** (2 * H) * S2 - 2.0 ** H * S1p)
    return out


def tfbm1_variance(t, H: float, lam: float) -> np.ndarray:
    """V(t) = Var B_{H,lam}(t) for TFBM-I (sigma2 = 1)."""
    t = np.abs(np.asarray(t, dtype=float))
    return lam ** (-2 * H) * _g_scaled(lam * t, H)


def _h_tail(z: np.ndarray, H: float) -> np.ndarray:
    """z^H K_H(z), for z > 0 (direct)."""
    return np.exp(H * np.log(z) - z) * kve(H, z)


def _rel_second_diff(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """[(t+1)^p - 2 t^p + (t-1)^p] / t^p for t >= 2, without cancellation."""
    u = 1.0 / t
    return np.expm1(p * np.log1p(u)) + np.expm1(p * np.log1p(-u))


def _acov_series(H: float, lam: float, t: np.ndarray) -> np.ndarray:
    """0.5*Delta^2 V(t) for integer t >= 2 with lam*(t+1) <= 1, differencing
    the power series term by term (relative accuracy ~1e-13)."""
    _, c = _consts(H)
    pref = c * math.pi / (2.0 * math.sin(math.pi * H))
    kk = np.arange(_N_SERIES, dtype=float)
    lkf = gammaln(kk + 1)
    a2 = np.exp(-lkf - gammaln(kk + H + 1))
    a1 = np.exp(-lkf[1:] - gammaln(kk[1:] - H + 1))
    T = t[:, None]
    q = (lam * T / 2.0) ** 2
    S2 = np.sum(a2[None, :] * q ** kk[None, :]
                * _rel_second_diff(2 * H + 2 * kk[None, :], T), axis=1)
    S1 = np.sum(a1[None, :] * q ** kk[None, 1:]
                * _rel_second_diff(2 * kk[None, 1:], T), axis=1)
    g2 = pref * (2.0 ** (-H) * (lam * t) ** (2 * H) * S2 - 2.0 ** H * S1)
    return 0.5 * lam ** (-2 * H) * g2


def tfgn_acov(H: float, lam: float, n: int, sigma2: float = 1.0) -> np.ndarray:
    """Autocovariance r(0..n-1) of the TFBM-I increments (unit sampling).

    Three regimes (all relative accuracy ~1e-12 or better):
      * lags 0, 1 (and the 1-2 lags straddling lam*t = 1): second differences
        of the accurately computed V;
      * lam*(k+1) <= 1, k >= 2: the small-argument series is differenced
        term by term (avoids the eps*k^2 loss of naive second differences);
      * lam*(k-1) > 1: the constant term of V cancels exactly, so
        r(k) = -(c/2) lam^(-2H) Delta^2 [z^H K_H(z)], whose rounding error
        decays with r itself (no absolute noise floor at large lags).
    """
    n = int(n)
    k = np.arange(n, dtype=float)
    r = np.empty(n)
    Vp = tfbm1_variance(k + 1.0, H, lam)
    V0 = tfbm1_variance(k, H, lam)
    Vm = tfbm1_variance(np.abs(k - 1.0), H, lam)
    r[:] = 0.5 * (Vp - 2.0 * V0 + Vm)
    ser = (k >= 2) & (lam * (k + 1.0) <= _Z_SERIES)
    if np.any(ser):
        ks = k[ser]
        out = np.empty(ks.size)
        for s in range(0, ks.size, 8192):       # bound memory
            out[s:s + 8192] = _acov_series(H, lam, ks[s:s + 8192])
        r[ser] = out
    tail = lam * (k - 1.0) > _Z_SERIES
    if np.any(tail):
        kt = k[tail]
        _, c = _consts(H)
        h = _h_tail
        r[tail] = -0.5 * c * lam ** (-2 * H) * (
            h(lam * (kt + 1), H) - 2 * h(lam * kt, H) + h(lam * (kt - 1), H)
        )
    return sigma2 * r


# =============================================================================
# Spectral density of the increments
# =============================================================================

def _fft_lag_count(lam: float, n: int, zmax: float = 40.0) -> int:
    """Lag range K so that r(K)/r(0) is negligible (~exp(-zmax))."""
    return int(max(8 * n, math.ceil(zmax / lam)))


def tfgn_spectral_density_fft(H: float, lam: float, n: int, K: Optional[int] = None,
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """f(w_j) at Fourier frequencies w_j = 2 pi j / n, j = 1..floor((n-1)/2),
    via f(w) = (1/2pi) sum_{|k|<K} r(k) e^{-ikw} computed with one FFT of
    length M = n*L >= 2K (so the Fourier frequencies are on the FFT grid)."""
    if K is None:
        K = _fft_lag_count(lam, n)
    L = int(math.ceil(2 * K / n))
    M = n * L
    half = M // 2
    r = tfgn_acov(H, lam, half + 1)
    c = np.zeros(M)
    c[: half + 1] = r
    kk = np.arange(1, M - half)          # c[M-k] = r(k), symmetric wrap
    c[M - kk] = r[kk]
    F = sfft.rfft(c).real / (2 * math.pi)
    m = (n - 1) // 2
    j = np.arange(1, m + 1)
    return 2 * math.pi * j / n, F[j * L]


def tfgn_spectral_density_alias(w: np.ndarray, H: float, lam: float, J: int = 20
                                ) -> np.ndarray:
    """Exact spectral density of the increments from the continuous-time
    spectrum |phi(x)|^2 = Gamma(H+1/2)^2/(2 pi) (lam^2 + x^2)^-(H+1/2):

        f(w) = 2 (1 - cos w) sum_j |phi(w + 2 pi j)|^2 ,

    sum over |j| < J explicitly plus a Hurwitz-zeta tail expansion in
    (lam/(2 pi j))^2 (3 terms, relative error < 1e-11 for lam <= 1.5).
    Valid for w in (0, pi]."""
    w = np.asarray(w, dtype=float)
    a = H + 0.5
    j = np.arange(-J + 1, J)
    x = w[:, None] + 2 * math.pi * j[None, :]
    s = np.sum((lam ** 2 + x ** 2) ** (-a), axis=1)
    b = (lam / (2 * math.pi)) ** 2
    tail = 0.0
    for sgn in (1.0, -1.0):          # j >= J and j <= -J
        u = J + sgn * w / (2 * math.pi)
        tail = tail + (2 * math.pi) ** (-2 * a) * (
            zeta(2 * a, u) - a * b * zeta(2 * a + 2, u)
            + 0.5 * a * (a + 1) * b ** 2 * zeta(2 * a + 4, u)
        )
    s = s + tail
    return 2 * (1 - np.cos(w)) * math.exp(2 * math.lgamma(a)) / (2 * math.pi) * s


# =============================================================================
# Durbin-Levinson exact likelihood
# =============================================================================

def _dl_numpy(r: np.ndarray, x: np.ndarray) -> Tuple[float, float, bool]:
    n = x.shape[0]
    phi = np.zeros(n)
    v = r[0]
    if not v > 0:
        return np.nan, np.nan, False
    logdet = math.log(v)
    quad = x[0] * x[0] / v
    for k in range(1, n):
        a = (r[k] - phi[: k - 1] @ r[k - 1:0:-1]) / v
        if k > 1:
            phi[: k - 1] = phi[: k - 1] - a * phi[k - 2::-1]
        phi[k - 1] = a
        v = v * (1.0 - a * a)
        if not v > 0:
            return np.nan, np.nan, False
        e = x[k] - phi[:k] @ x[k - 1::-1]
        logdet += math.log(v)
        quad += e * e / v
    return quad, logdet, True


if HAVE_NUMBA:
    @_nb.njit(cache=True, fastmath=True)
    def _dl_numba(r, x):  # pragma: no cover - compiled
        n = x.shape[0]
        rr = r[::-1].copy()          # reversed copies -> forward inner loops
        xr = x[::-1].copy()
        phi = np.zeros(n)
        v = r[0]
        if not v > 0:
            return np.nan, np.nan, False
        logdet = math.log(v)
        quad = x[0] * x[0] / v
        for k in range(1, n):
            off = n - k
            acc = 0.0
            for j in range(k - 1):               # sum_j phi_j r(k-1-j)
                acc += phi[j] * rr[off + j]
            a = (r[k] - acc) / v
            km2 = k - 2
            for j in range((k - 1) // 2):        # in-place symmetric update
                p1 = phi[j]
                p2 = phi[km2 - j]
                phi[j] = p1 - a * p2
                phi[km2 - j] = p2 - a * p1
            if (k - 1) % 2 == 1:
                mid = (k - 1) // 2
                phi[mid] = phi[mid] * (1.0 - a)
            phi[k - 1] = a
            v = v * (1.0 - a * a)
            if not v > 0:
                return np.nan, np.nan, False
            pred = 0.0
            for j in range(k):                   # sum_j phi_j x(k-1-j)
                pred += phi[j] * xr[off + j]
            e = x[k] - pred
            logdet += math.log(v)
            quad += e * e / v
        return quad, logdet, True


def durbin_levinson(r: np.ndarray, x: np.ndarray, use_numba: Optional[bool] = None
                    ) -> Tuple[float, float, bool]:
    """Return (x' S^-1 x, log det S, ok) for S = toeplitz(r)."""
    r = np.ascontiguousarray(r, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    if use_numba is None:
        use_numba = HAVE_NUMBA
    if use_numba and HAVE_NUMBA:
        q, ld, ok = _dl_numba(r, x)
        return float(q), float(ld), bool(ok)
    return _dl_numpy(r, x)


def profile_loglik(x: np.ndarray, H: float, lam: float, use_numba=None
                   ) -> Tuple[float, float]:
    """Exact Gaussian log-likelihood with sigma2 profiled out.
    Returns (loglik at sigma2_hat, sigma2_hat); (-inf, nan) on failure."""
    n = x.shape[0]
    try:
        r = tfgn_acov(H, lam, n)
        if not np.all(np.isfinite(r)):
            return -np.inf, np.nan
        q, ld, ok = durbin_levinson(r, x, use_numba)
    except Exception:
        return -np.inf, np.nan
    if not ok or not np.isfinite(q) or q <= 0:
        return -np.inf, np.nan
    s2 = q / n
    ll = -0.5 * (n * math.log(2 * math.pi) + n * math.log(s2) + ld + n)
    return ll, s2


# =============================================================================
# Generic bounded 2-D optimiser (grid + L-BFGS-B refinement)
# =============================================================================

class EstInfo(NamedTuple):
    objective: float
    H_at_bound: bool
    lam_at_bound: bool
    message: str


def _optimize_2d(obj, H_bounds, loglam_bounds, n_grid_H=7, n_grid_L=6, n_refine=2,
                 extra_starts=()):
    """Coarse grid over (H, log lam) (interior H points, full log-lam range),
    then L-BFGS-B from the n_refine best grid points and from extra_starts.
    Objective failures/NaNs are mapped to a large finite value (never raises)."""
    n_evals = [0]
    BIG = 1e10

    def f(p):
        n_evals[0] += 1
        try:
            v = obj(float(p[0]), float(p[1]))
        except Exception:
            return BIG
        return float(v) if np.isfinite(v) else BIG

    hl, hu = H_bounds
    ll, lu = loglam_bounds
    vals = []
    if n_grid_H > 0 and n_grid_L > 0:
        Hg = np.linspace(hl, hu, n_grid_H + 2)[1:-1]
        Lg = np.linspace(ll, lu, n_grid_L)
        for Hv in Hg:
            for Lv in Lg:
                vals.append((f((Hv, Lv)), Hv, Lv))
        vals.sort(key=lambda t: t[0])
    starts = []
    for h0, l0 in extra_starts:                # extra starts are always refined
        h0 = min(max(h0, hl), hu)
        l0 = min(max(l0, ll), lu)
        starts.append((f((h0, l0)), h0, l0, True))
    # grid starts: always refined if there are no extra starts, otherwise only
    # if the grid point already beats the best optimum found so far
    starts += [(v, h, l, not extra_starts) for v, h, l in vals[:n_refine]]
    best = None
    for v0, H0, L0, force in starts:
        if not force and best is not None and v0 >= best[0]:
            continue
        try:
            res = optimize.minimize(
                f, x0=np.array([H0, L0]), method="L-BFGS-B",
                bounds=[(hl, hu), (ll, lu)],
                options=dict(maxiter=200, ftol=1e-10, gtol=1e-6, eps=1e-6),
            )
            cand = (float(res.fun), res.x.copy(), bool(res.success), str(res.message))
            if cand[0] > v0:          # never return worse than the start point
                cand = (v0, np.array([H0, L0]), False, "start better than optimum")
        except Exception as exc:
            cand = (v0, np.array([H0, L0]), False, f"exception: {exc}")
        if best is None or cand[0] < best[0] - 1e-12:
            best = cand
    if best is None:
        raise ValueError("no starting points")
    fun, p, success, msg = best
    if fun >= BIG:
        success = False
    tolH = 1e-4 * (hu - hl)
    tolL = 1e-4 * (lu - ll)
    info = EstInfo(
        objective=fun,
        H_at_bound=bool(p[0] - hl < tolH or hu - p[0] < tolH),
        lam_at_bound=bool(p[1] - ll < tolL or lu - p[1] < tolL),
        message=msg,
    )
    return p, success, n_evals[0], info


# =============================================================================
# Exact MLE
# =============================================================================

def mle_tfbm1(x, H_bounds=H_BOUNDS, loglam_bounds=LOG_LAM_BOUNDS,
              return_info: bool = False, use_numba=None, start: str = "whittle"):
    """Exact Gaussian MLE for TFBM-I increments x (sigma2 profiled out).

    start='whittle' (default): L-BFGS-B from the debiased-Whittle estimate and from the
        best point of a 4x3 grid of the exact likelihood (about 50-70
        likelihood evaluations, plus one cheap Whittle fit);
    start='grid': 7x6 grid of the exact likelihood, L-BFGS-B from the two
        best grid points (about 100-130 evaluations; slower, fully independent
        of Whittle).
    Returns (H_hat, lam_hat, sigma2_hat, converged, n_evals) [, EstInfo];
    n_evals counts exact-likelihood evaluations only."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]

    def obj(H, L):
        ll, _ = profile_loglik(x, H, math.exp(L), use_numba)
        return -ll / n

    if start == "whittle":
        Hw, lw, _, _, _ = whittle_tfbm1(x, H_bounds, loglam_bounds,
                                        spectral="debiased")
        p, ok, nev, info = _optimize_2d(obj, H_bounds, loglam_bounds,
                                        n_grid_H=4, n_grid_L=3, n_refine=1,
                                        extra_starts=[(Hw, math.log(lw))])
    elif start == "grid":
        p, ok, nev, info = _optimize_2d(obj, H_bounds, loglam_bounds)
    else:
        raise ValueError("start must be 'whittle' or 'grid'")
    H_hat, lam_hat = float(p[0]), float(math.exp(p[1]))
    _, s2 = profile_loglik(x, H_hat, lam_hat, use_numba)
    out = (H_hat, lam_hat, float(s2), bool(ok and np.isfinite(s2)), int(nev))
    return out + (info,) if return_info else out


# =============================================================================
# Whittle estimator
# =============================================================================

def periodogram(x: np.ndarray) -> np.ndarray:
    """I(w_j) = |sum_t x_t e^{-i t w_j}|^2 / (2 pi n), j = 1..floor((n-1)/2)."""
    n = x.shape[0]
    m = (n - 1) // 2
    d = sfft.fft(x)
    return (np.abs(d[1: m + 1]) ** 2) / (2 * math.pi * n)


def whittle_contrast(I: np.ndarray, g: np.ndarray) -> Tuple[float, float]:
    """Profiled Whittle contrast (per frequency) and sigma2_hat."""
    s2 = float(np.mean(I / g))
    return math.log(s2) + float(np.mean(np.log(g))), s2


def expected_periodogram(H: float, lam: float, n: int) -> np.ndarray:
    """E I(w_j) = (1/2pi) sum_{|k|<n} (1-|k|/n) r(k) e^{-ikw_j}, j=1..floor((n-1)/2)
    (Fejer-smoothed spectrum; exact, no truncation; Sykulski et al. 2019)."""
    r = tfgn_acov(H, lam, n)
    k = np.arange(n)
    b = (1.0 - k / n) * r
    a = b.copy()
    a[1:] += b[1:][::-1]                  # wrap negative lags: k -> k - n
    F = sfft.rfft(a).real / (2 * math.pi)
    m = (n - 1) // 2
    return F[1: m + 1]


def _spec_at_fourier(H, lam, n, spectral):
    if spectral == "debiased":
        return expected_periodogram(H, lam, n)
    if spectral == "fft":
        _, g = tfgn_spectral_density_fft(H, lam, n)
    elif spectral == "alias":
        m = (n - 1) // 2
        w = 2 * math.pi * np.arange(1, m + 1) / n
        g = tfgn_spectral_density_alias(w, H, lam)
    else:
        raise ValueError("spectral must be 'fft', 'alias' or 'debiased'")
    return g


def whittle_tfbm1(x, H_bounds=H_BOUNDS, loglam_bounds=LOG_LAM_BOUNDS,
                  return_info: bool = False, spectral: str = "alias"):
    """Profiled Whittle estimator over Fourier frequencies j = 1..floor((n-1)/2).

    spectral='fft' computes f(w) = (1/2pi) sum_{|k|<K} r(k) e^{-ikw} by one FFT
    of the autocovariance over K = max(8n, ceil(40/lam)) lags (truncation error
    < 1e-11 relative); spectral='alias' (default) uses the exact aliased
    continuous-time spectrum. The two agree to <= 1e-7 relative everywhere
    on the parameter box (typically 1e-10) and give the same estimates; 'alias'
    is 10-20x faster (~4 ms vs 45-80 ms per evaluation at n=4095).
    spectral='debiased' replaces f by the expected periodogram (debiased
    Whittle, Sykulski et al. 2019, Biometrika). RECOMMENDED for TFBM-I: the
    increment spectrum vanishes like w^2 for w << lam (f(0)=0), and periodogram
    leakage makes the standard Whittle estimator strongly biased when lam*n is
    large (e.g. H=0.85, lam=1: mean H_hat ~0.67, sd ~2x CRLB).
    Returns (H_hat, lam_hat, sigma2_hat, converged, n_evals) [, EstInfo]."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    I = periodogram(x)

    def obj(H, L):
        g = _spec_at_fourier(H, math.exp(L), n, spectral)
        if not np.all(np.isfinite(g)) or np.any(g <= 0):
            return np.inf
        return whittle_contrast(I, g)[0]

    p, ok, nev, info = _optimize_2d(obj, H_bounds, loglam_bounds)
    H_hat, lam_hat = float(p[0]), float(math.exp(p[1]))
    g = _spec_at_fourier(H_hat, lam_hat, n, spectral)
    _, s2 = whittle_contrast(I, g)
    out = (H_hat, lam_hat, float(s2), bool(ok and np.isfinite(s2)), int(nev))
    return out + (info,) if return_info else out


# =============================================================================
# Fisher information and Cramer-Rao bounds, theta = (H, log lam, log sigma2)
# =============================================================================

def _dacov(H, lam, n, hH=1e-4, hL=1e-4):
    r = tfgn_acov(H, lam, n)
    dH = (tfgn_acov(H + hH, lam, n) - tfgn_acov(H - hH, lam, n)) / (2 * hH)
    dL = (tfgn_acov(H, lam * math.exp(hL), n)
          - tfgn_acov(H, lam * math.exp(-hL), n)) / (2 * hL)
    return r, dH, dL


def fisher_exact(H: float, lam: float, n: int = 4095) -> np.ndarray:
    """I_ij = 0.5 tr(S^-1 dS_i S^-1 dS_j), dense Cholesky (O(n^3))."""
    r, dH, dL = _dacov(H, lam, n)
    S = toeplitz(r)
    cf = cho_factor(S, lower=True, check_finite=False)
    AH = cho_solve(cf, toeplitz(dH), check_finite=False)
    AL = cho_solve(cf, toeplitz(dL), check_finite=False)
    I = np.empty((3, 3))
    I[0, 0] = 0.5 * np.sum(AH * AH.T)
    I[1, 1] = 0.5 * np.sum(AL * AL.T)
    I[0, 1] = I[1, 0] = 0.5 * np.sum(AH * AL.T)
    I[0, 2] = I[2, 0] = 0.5 * np.trace(AH)
    I[1, 2] = I[2, 1] = 0.5 * np.trace(AL)
    I[2, 2] = 0.5 * n
    return I


def fisher_whittle(H: float, lam: float, n: int = 4095, n_grid: int = 20000,
                   h: float = 1e-5) -> np.ndarray:
    """I_ij ~ (n/(4 pi)) int_{-pi}^{pi} d_i log f d_j log f dw (midpoint rule,
    exact aliased spectrum)."""
    w = (np.arange(n_grid) + 0.5) * math.pi / n_grid
    lf = lambda Hv, lv: np.log(tfgn_spectral_density_alias(w, Hv, lv))
    dH = (lf(H + h, lam) - lf(H - h, lam)) / (2 * h)
    dL = (lf(H, lam * math.exp(h)) - lf(H, lam * math.exp(-h))) / (2 * h)
    D = np.vstack([dH, dL, np.ones_like(w)])
    # n/(4pi) * 2 * int_0^pi = n/(2pi) * int_0^pi
    return (n / (2 * math.pi)) * (D @ D.T) * (math.pi / n_grid)


def crlb_tfbm1(H: float, lam: float, n: int = 4095, method: str = "whittle") -> dict:
    """CRLB sds for H, log lam (sigma2 nuisance: from the full 3x3 inverse) and
    the delta-method sd of lam."""
    I = fisher_exact(H, lam, n) if method == "exact" else fisher_whittle(H, lam, n)
    C = np.linalg.inv(I)
    sdH = math.sqrt(C[0, 0])
    sdL = math.sqrt(C[1, 1])
    return dict(H=H, lam=lam, n=n, method=method, sd_H=sdH, sd_loglam=sdL,
                sd_lam=lam * sdL, sd_logsigma2=math.sqrt(C[2, 2]),
                corr_H_loglam=C[0, 1] / (sdH * sdL))


# =============================================================================
# Exact simulator (validation only)
# =============================================================================

def simulate_tfbm1_increments(H: float, lam: float, n: int, rng: np.random.Generator,
                              nrep: int = 1, sigma2: float = 1.0,
                              max_doublings: int = 8) -> np.ndarray:
    """Exact Gaussian TFBM-I increments (nrep x n) by circulant embedding."""
    m = 1
    while m < 2 * (n - 1):
        m *= 2
    for _ in range(max_doublings + 1):
        half = m // 2
        r = tfgn_acov(H, lam, half + 1, sigma2)
        c = np.concatenate([r, r[1:half][::-1]])
        ev = sfft.fft(c).real
        if ev.min() >= -1e-10 * ev.max():
            break
        m *= 2
    else:
        raise RuntimeError("circulant embedding: no nonnegative embedding found")
    sq = np.sqrt(np.clip(ev, 0, None) / m)
    out = np.empty((nrep, n))
    i = 0
    while i < nrep:
        Z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        Y = sfft.fft(sq * Z)
        out[i] = Y.real[:n]
        i += 1
        if i < nrep:
            out[i] = Y.imag[:n]
            i += 1
    return out
