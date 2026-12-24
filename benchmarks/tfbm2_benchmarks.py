"""TFBM-II benchmarks: exact Gaussian MLE, standard and debiased Whittle.

Matches the normalized variance convention of the supplied TFBM2.py.
Unit sampling; raw, zero-mean Gaussian increments; sigma2 is profiled out.
Numerical covariance uses high-precision variance at the first two lags and
Bessel-kernel quadrature thereafter. No TFBM1 benchmark module is required.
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

# Normalization matches the supplied TFBM2 class (no Gamma(H+1/2)^2).
import mpmath as mp
from scipy.special import kv, gammasgn
from numpy.polynomial.legendre import leggauss
_GX, _GW = leggauss(48)

def tfbm2_variance(t, H: float, lam: float):
    """Normalized second-kind variance, evaluated at 60-digit precision."""
    if not (0 < H < 1 and lam > 0):
        raise ValueError("requires 0 < H < 1 and lambda > 0")
    tt = np.abs(np.asarray(t, dtype=float))
    if H == 0.5:
        return tt.copy()
    out = np.empty_like(tt)
    with mp.workdps(60):
        h, l = mp.mpf(H), mp.mpf(lam)
        c1 = (1-2*h)*mp.gamma(h)/(mp.sqrt(mp.pi)*mp.gamma(h+mp.mpf('.5')))*l**(-2*h)
        c2 = mp.gamma(1-h)/(mp.sqrt(mp.pi)*h*2**(2*h)*mp.gamma(h+mp.mpf('.5')))
        for ix in np.ndindex(tt.shape):
            v = mp.mpf(float(tt[ix])); z=(l*v)**2/4
            if not v:
                out[ix]=0
            elif l*v > 35:
                v0=mp.mpf(35)/l; z0=mp.mpf(35)**2/4
                intercept=c1*(1-mp.hyper([1,-mp.mpf('.5')],[1-h,mp.mpf('.5'),1],z0))+c2*v0**(2*h)*mp.hyper([1,h-mp.mpf('.5')],[1,h+1,h+mp.mpf('.5')],z0)-l**(1-2*h)*v0
                out[ix]=float(l**(1-2*h)*v+intercept)
            else:
                out[ix]=float(c1*(1-mp.hyper([1,-mp.mpf('.5')],[1-h,mp.mpf('.5'),1],z))+c2*v**(2*h)*mp.hyper([1,h-mp.mpf('.5')],[1,h+1,h+mp.mpf('.5')],z))
    return out


def tfgn_acov(H: float, lam: float, n: int, sigma2: float = 1.0):
    """Second-kind increment covariance at unit spacing.

    Lags 0 and 1 use high precision variance differences. For k >= 2,
    integrate the off-origin covariance kernel against (1-|u|), -1<u<1.
    Splitting at zero gives smooth Gauss-Legendre integrands and avoids
    differencing a variance that grows linearly at large lags.
    """
    if not (0 < H < 1 and lam > 0 and n >= 1 and sigma2 > 0):
        raise ValueError("invalid covariance parameters")
    n=int(n); r=np.zeros(n)
    if H == 0.5:
        r[0]=sigma2
        return r
    v=tfbm2_variance(np.array([1.,2.]),H,lam)
    r[0]=v[0]
    if n>1: r[1]=0.5*v[1]-v[0]
    # K(t) = (2 lambda)^(1-H) t^(H-1) K_(H-1)(lambda t)
    #        / (sqrt(pi) Gamma(H-1/2)), for t > 0.
    c=gammasgn(H-.5)*math.exp((1-H)*math.log(2*lam)-.5*math.log(math.pi)-gammaln(H-.5))
    u=(_GX+1)/2; w=_GW/2
    for start in range(2,n,2048):
        k=np.arange(start,min(n,start+2048))[:,None]
        r[start:start+len(k)]=c*np.sum(w*(1-u)*((k+u)**(H-1)*kv(H-1,lam*(k+u))+(k-u)**(H-1)*kv(H-1,lam*(k-u))),axis=1)
    return sigma2*r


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


def tfgn_spectral_density_alias(w, H: float, lam: float, J: int = 20):
    """Aliased normalized second-kind increment spectrum, w in [0, pi].

    f(w) = 4 sin(w/2)^2/(2 pi) sum_j
           (lambda^2+(w+2 pi j)^2)^(1/2-H)/(w+2 pi j)^2.
    Hurwitz-zeta tail with three correction terms; the zero-frequency
    limit is lambda^(1-2H)/(2 pi).
    """
    w=np.asarray(w,dtype=float)
    beta=.5-H; power=1+2*H
    j=np.arange(-J+1,J)
    x=w[...,None]+2*math.pi*j
    with np.errstate(divide='ignore',invalid='ignore'):
        s=np.sum((lam*lam+x*x)**beta/(x*x),axis=-1)
        b=(lam/(2*math.pi))**2
        for sign in (-1,1):
            u=J+sign*w/(2*math.pi)
            s += (2*math.pi)**(-power)*(zeta(power,u)+beta*b*zeta(power+2,u)+beta*(beta-1)/2*b*b*zeta(power+4,u)+beta*(beta-1)*(beta-2)/6*b**3*zeta(power+6,u))
        f=4*np.sin(w/2)**2*s/(2*math.pi)
    return np.where(w==0,lam**(1-2*H)/(2*math.pi),f)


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

def mle_tfbm2(x, H_bounds=H_BOUNDS, loglam_bounds=LOG_LAM_BOUNDS,
              return_info: bool = False, use_numba=None, start: str = "whittle"):
    """Exact Gaussian MLE for TFBM-II increments x (sigma2 profiled out).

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
        Hw, lw, _, _, _ = whittle_tfbm2(x, H_bounds, loglam_bounds,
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


def whittle_tfbm2(x, H_bounds=H_BOUNDS, loglam_bounds=LOG_LAM_BOUNDS,
                  return_info: bool = False, spectral: str = "alias"):
    """Profiled second-kind Whittle estimator.

    spectral='alias': stationary aliased spectrum; 'fft': covariance FFT;
    'debiased': finite-sample expected periodogram. Estimates sigma2 too.
    """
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


def crlb_tfbm2(H: float, lam: float, n: int = 4095, method: str = "whittle") -> dict:
    """CRLB sds for H, log lam (sigma2 nuisance: from the full 3x3 inverse) and
    the delta-method sd of lam."""
    I = fisher_exact(H, lam, n) if method == "exact" else fisher_whittle(H, lam, n)
    if np.linalg.cond(I) > 1e14:
        return dict(H=H, lam=lam, n=n, method=method, sd_H=np.nan,
                    sd_loglam=np.inf, sd_lam=np.inf, sd_logsigma2=np.nan,
                    corr_H_loglam=np.nan)
    C = np.linalg.inv(I)
    sdH = math.sqrt(C[0, 0])
    sdL = math.sqrt(C[1, 1])
    return dict(H=H, lam=lam, n=n, method=method, sd_H=sdH, sd_loglam=sdL,
                sd_lam=lam * sdL, sd_logsigma2=math.sqrt(C[2, 2]),
                corr_H_loglam=C[0, 1] / (sdH * sdL))


# =============================================================================
# Exact simulator (validation only)
# =============================================================================

def simulate_tfbm2_increments(H: float, lam: float, n: int, rng: np.random.Generator,
                              nrep: int = 1, sigma2: float = 1.0,
                              max_doublings: int = 8) -> np.ndarray:
    """Exact Gaussian TFBM-II increments (nrep x n) by circulant embedding."""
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
