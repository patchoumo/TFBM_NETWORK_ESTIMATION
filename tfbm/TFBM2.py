import warnings
from functools import lru_cache

import numpy as np
import scipy.integrate as si
from scipy.integrate import IntegrationWarning
from scipy.special import gamma
from mpmath import hyper
import mpmath as mp

from .TFBM import TFBM


# ============================================================================
# NUMERICAL CONSTANTS
# ============================================================================

_EPSILON = 1e-10
_HALF_TOL = 1e-12
_LIMIT_FOR_FORMULA = 35.0
# Working precision (significant digits) for the closed form; exp(25) ~ 7e10,
# so 50 digits leave a large margin over the cancellation.
_MP_DPS = 60

# Fast dimensionless quadrature uses only the first four full oscillations
# explicitly (x in [0, 8*pi]); the remaining infinite tail is handled by
# QUADPACK's cosine-weighted Fourier integrator.
_FAST_X0 = 8.0 * np.pi
_STRICT_X0 = 32.0 * np.pi


class TFBM2(TFBM):
    r"""
    Tempered Fractional Brownian Motion of the second kind (TFBM-II).

    Reference
    ---------
    Sabzikar & Surgailis (2018),
    "Tempered fractional Brownian and stable motions of second kind",
    Statistics & Probability Letters 132, 17--27.
    doi:10.1016/j.spl.2017.08.015

    Mathematical convention
    -----------------------
    For t >= 0,

        C_t^2 = Var(B^{II}_{H,lambda}(t))

              = (1/pi) * integral_0^inf
                    [2 sin(omega t / 2) / omega]^2
                    (lambda^2 + omega^2)^(1/2-H) d omega.

    IMPORTANT NORMALIZATION
    -----------------------
    There is exactly ONE factor 1/pi.

    The spectral integrand implemented below contains NO 1/pi.
    The division by pi is applied once, after integration.

    Numerical design
    ----------------
    1. H = 1/2 is evaluated exactly: C_t^2 = |t|.
    2. For lambda*|t| <= 25, use the paper's closed-form generalized
       hypergeometric expression.
    3. If that formula is non-finite or materially negative, fall back to the
       exact spectral integral.
    4. For lambda*|t| > 25, use a dimensionless x = omega*t integral.
       This avoids the catastrophic large-lag oscillatory failure that can occur
       when directly integrating in omega-space.
    5. The infinite tail is split as

           sinc(x/(2*pi))^2
           = 2(1-cos x)/x^2,

       and QUADPACK's cosine-weighted integrator is used for the oscillatory
       component.
    6. C_t^2 values are cached.
    7. Materially negative or non-finite variances are rejected; they are never
       silently clipped into the Wood--Chan covariance.
    8. ``strategy`` is retained for API compatibility:
         * "fast"     : fast stable quadrature settings.
         * "flexible" : fast settings with an automatic stricter retry.
         * "strict"   : stricter quadrature settings from the outset.

    Notes
    -----
    This class intentionally does not precompute covariance values all the way
    to 2**max_embed_exponent.  The embedding exponent is a search ceiling, not
    a request to evaluate every possible lag in advance.
    """

    _VALID_STRATEGIES = {"fast", "flexible", "strict"}

    def __init__(
        self,
        T: float,
        N: int,
        H: float,
        lambd: float,
        method: str = "davies-harte",
        save_cov_matrix: bool = True,
        allow_approximation: bool = False,
        max_embed_exponent: int = None,
        strategy: str = "flexible",
    ):
        super().__init__(
            T,
            N,
            H,
            lambd,
            method,
            save_cov_matrix,
            allow_approximation,
            max_embed_exponent,
        )

        self.cov_matrices_dir = "cov_matrices_tfbm2"

        if not (0.0 < float(self.H) < 1.0):
            raise ValueError(
                f"TFBM2 requires 0 < H < 1, got H={self.H!r}"
            )

        if not np.isfinite(float(self.lambd)) or float(self.lambd) <= 0.0:
            raise ValueError(
                f"TFBM2 requires finite lambda > 0, got lambda={self.lambd!r}"
            )

        strategy = str(strategy).strip().lower()
        if strategy not in self._VALID_STRATEGIES:
            raise ValueError(
                "strategy must be one of {'fast', 'flexible', 'strict'}, "
                f"got {strategy!r}"
            )
        self.strategy = strategy

        self._H = float(self.H)
        self._lambda = float(self.lambd)
        self._lambd_squared = self._lambda * self._lambda
        self._is_half = abs(self._H - 0.5) <= _HALF_TOL

        if self._is_half:
            # Avoid removable singularities in gamma(H-1/2).
            self._ct2_first_multiplicative = None
            self._ct2_second_multiplicative = None
        else:
            sqrt_pi = np.sqrt(np.pi)

            self._ct2_first_multiplicative = (
                -2.0
                * gamma(self._H)
                * self._lambda ** (-2.0 * self._H)
                / (sqrt_pi * gamma(self._H - 0.5))
            )

            self._ct2_second_multiplicative = (
                gamma(1.0 - self._H)
                / (
                    sqrt_pi
                    * self._H
                    * (2.0 ** (2.0 * self._H))
                    * gamma(self._H + 0.5)
                )
            )

    # =========================================================================
    # ORIGINAL OMEGA-SPACE SPECTRAL INTEGRAND
    # =========================================================================

    @staticmethod
    def _integrand(
        omega,
        H,
        lambd_squared,
        t,
    ):
        r"""
        Return the NON-normalized spectral integrand

            [2 sin(omega*t/2)/omega]^2
            (lambda^2 + omega^2)^(1/2-H).

        There is deliberately NO division by pi in this function.
        """
        omega = float(omega)
        t = float(t)

        # np.sinc(z) = sin(pi*z)/(pi*z), so
        #
        #   t*sinc(omega*t/(2*pi))
        #     = 2 sin(omega*t/2)/omega,
        #
        # including the omega -> 0 limit.
        s = np.sinc(omega * t / (2.0 * np.pi))

        return float(
            t
            * t
            * s
            * s
            * (lambd_squared + omega * omega) ** (0.5 - H)
        )

    # =========================================================================
    # DIMENSIONLESS EXACT SPECTRAL INTEGRAL
    # =========================================================================

    @staticmethod
    def _dimensionless_integrand(x, H, a):
        r"""
        Dimensionless nonnegative integrand after x = omega*t:

            sinc(x/(2*pi))^2 * (a^2 + x^2)^(1/2-H),

        where a = lambda*t.

        Then

            C_t^2
              = t^(2H)/pi * integral_0^inf (...) dx.
        """
        return (
            np.sinc(x / (2.0 * np.pi)) ** 2
            * (a * a + x * x) ** (0.5 - H)
        )

    @staticmethod
    def _tail_amplitude(x, H, a):
        r"""
        Tail amplitude g(x) satisfying

            sinc(x/(2*pi))^2 * (a^2+x^2)^(1/2-H)
              = g(x) * (1 - cos x),

        with

            g(x) = 2 (a^2+x^2)^(1/2-H) / x^2.
        """
        return (
            2.0
            * (a * a + x * x) ** (0.5 - H)
            / (x * x)
        )

    def _dimensionless_quadrature_once(
        self,
        t,
        *,
        x0,
        epsabs,
        epsrel,
        limit,
    ):
        """
        One stable evaluation of the exact dimensionless spectral integral.
        """
        t = abs(float(t))

        if t <= _EPSILON:
            return 0.0

        if self._is_half:
            return t

        H = self._H
        a = self._lambda * t
        x0 = float(x0)

        def low_integrand(x):
            return self._dimensionless_integrand(x, H, a)

        def tail_amplitude(x):
            return self._tail_amplitude(x, H, a)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)

            # Nonoscillatory finite part.
            low, _ = si.quad(
                low_integrand,
                0.0,
                x0,
                epsabs=epsabs,
                epsrel=epsrel,
                limit=limit,
            )

            # Integral g(x) dx from x0 to infinity.
            tail_plain, _ = si.quad(
                tail_amplitude,
                x0,
                np.inf,
                epsabs=epsabs,
                epsrel=epsrel,
                limit=limit,
            )

            # Integral g(x) cos(x) dx from x0 to infinity.
            # The "cos" weight is specifically designed for this type of
            # oscillatory Fourier tail and is much more stable at very large t
            # than direct omega-space integration.
            tail_cos, _ = si.quad(
                tail_amplitude,
                x0,
                np.inf,
                weight="cos",
                wvar=1.0,
                epsabs=epsabs,
                epsrel=epsrel,
                limit=limit,
            )

        pieces = np.asarray(
            [low, tail_plain, tail_cos],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(pieces)):
            raise FloatingPointError(
                "TFBM2 dimensionless spectral integration produced a "
                "non-finite component: "
                f"H={self._H}, lambda={self._lambda}, t={t}, "
                f"low={low}, tail_plain={tail_plain}, tail_cos={tail_cos}"
            )

        dimensionless_integral = float(
            low + tail_plain - tail_cos
        )

        # The exact integrand is nonnegative.  Permit only roundoff-scale
        # negativity in the assembled split expression.
        tolerance = 128.0 * np.finfo(np.float64).eps * max(
            1.0,
            abs(low),
            abs(tail_plain),
            abs(tail_cos),
        )

        if dimensionless_integral < -tolerance:
            raise FloatingPointError(
                "TFBM2 dimensionless spectral integral became materially "
                "negative: "
                f"H={self._H}, lambda={self._lambda}, t={t}, "
                f"J={dimensionless_integral}"
            )

        if dimensionless_integral < 0.0:
            dimensionless_integral = 0.0

        # EXACTLY ONE 1/pi FACTOR IN THE ENTIRE NUMERICAL-INTEGRAL PATH.
        value = (
            t ** (2.0 * H)
            * dimensionless_integral
            / np.pi
        )

        if not np.isfinite(value):
            raise FloatingPointError(
                "TFBM2 spectral integral produced a non-finite C_t^2 value: "
                f"H={self._H}, lambda={self._lambda}, t={t}, value={value}"
            )

        return float(value)

    def _ct2_integral_dimensionless(self, t):
        """
        Stable exact spectral evaluator used whenever the hypergeometric formula
        is unsafe or rejected.
        """
        t = abs(float(t))

        if t <= _EPSILON:
            return 0.0

        if self._is_half:
            return t

        if self.strategy == "strict":
            return self._dimensionless_quadrature_once(
                t,
                x0=_STRICT_X0,
                epsabs=1e-11,
                epsrel=1e-11,
                limit=800,
            )

        # Fast first pass.  x0=8*pi was selected because the remaining
        # infinite oscillatory tail is handled analytically as a weighted
        # Fourier integral rather than by brute-force oscillation tracking.
        try:
            value = self._dimensionless_quadrature_once(
                t,
                x0=_FAST_X0,
                epsabs=1e-9,
                epsrel=1e-9,
                limit=400,
            )
        except Exception:
            if self.strategy == "fast":
                raise

            # Flexible mode: retry with stricter settings.
            return self._dimensionless_quadrature_once(
                t,
                x0=_STRICT_X0,
                epsabs=1e-11,
                epsrel=1e-11,
                limit=800,
            )

        return value

    def _ct2_integral(self, t):
        """
        Compatibility wrapper expected by the surrounding pipeline.
        """
        return self._ct2_integral_dimensionless(t)

    # =========================================================================
    # CLOSED-FORM HYPERGEOMETRIC REPRESENTATION
    # =========================================================================

    @lru_cache(maxsize=None)
    def _ct2_formula_cached(self, t):
        """
        Evaluate the closed-form C_t^2 expression of Sabzikar & Surgailis
        (2018, eq. 2.20) for the normalized TFBM-II.

        Version 2 (October 2026): the two terms grow like exp(lambda*t) and
        cancel, so the whole expression, including the Gamma-function
        coefficients, is evaluated in mpmath at _MP_DPS significant digits and
        converted to float only at the end. The previous version used float64
        coefficients and default mpmath precision, which produced oscillating
        increment covariances near lambda*t = 25 (e.g. H = 0.85, lambda = 1).
        """
        t = abs(float(t))

        if t <= _EPSILON:
            return 0.0

        if self._is_half:
            return t

        with mp.workdps(_MP_DPS):
            H = mp.mpf(self._H)
            lam = mp.mpf(self._lambda)
            tt = mp.mpf(t)
            z = (lam * tt) ** 2 / 4
            c1 = (1 - 2 * H) * mp.gamma(H) / (mp.sqrt(mp.pi) * mp.gamma(H + mp.mpf(1) / 2)) * lam ** (-2 * H)
            c2 = mp.gamma(1 - H) / (mp.sqrt(mp.pi) * H * mp.power(2, 2 * H) * mp.gamma(H + mp.mpf(1) / 2))
            term1 = c1 * (1 - mp.hyper([1, -mp.mpf(1) / 2], [1 - H, mp.mpf(1) / 2, 1], z))
            term2 = c2 * tt ** (2 * H) * mp.hyper([1, H - mp.mpf(1) / 2], [1, H + 1, H + mp.mpf(1) / 2], z)
            return float(term1 + term2)

    # =========================================================================
    # VALIDATION
    # =========================================================================

    def _ct2_roundoff_tolerance(self, t):
        """
        Scale-aware tolerance used only to distinguish floating-point roundoff
        from a materially impossible negative variance.
        """
        return (
            256.0
            * np.finfo(np.float64).eps
            * max(
                1.0,
                abs(float(t)) ** (2.0 * self._H),
            )
        )

    def _validate_ct2(self, value, t, source):
        value = float(value)
        t = abs(float(t))

        if not np.isfinite(value):
            raise FloatingPointError(
                "TFBM2 C_t^2 is non-finite: "
                f"source={source}, H={self._H}, lambda={self._lambda}, "
                f"t={t}, value={value}"
            )

        if value >= 0.0:
            return value

        tolerance = self._ct2_roundoff_tolerance(t)

        if value >= -tolerance:
            return 0.0

        raise FloatingPointError(
            "TFBM2 C_t^2 is materially negative: "
            f"source={source}, H={self._H}, lambda={self._lambda}, "
            f"t={t}, value={value}"
        )

    # =========================================================================
    # MAIN CACHED EVALUATOR
    # =========================================================================

    @lru_cache(maxsize=None)
    def _ct2_cached(self, t):
        t = abs(float(t))

        if t <= _EPSILON:
            return 0.0

        if self._is_half:
            # Exact Brownian special case:
            #
            #   C_t^2 = |t|.
            return t

        lambda_t = self._lambda * t

        # Version 2 (October 2026). For lambda*t <= _LIMIT_FOR_FORMULA the
        # closed form is evaluated at high precision. Beyond that point,
        #     V(t) = lambda^(1-2H) t + c_H,lambda + O(exp(-lambda t)),
        # because the spectral density (lambda^2 + w^2)^(1/2-H) is analytic in
        # the strip |Im w| < lambda. The remainder is below exp(-35) ~ 6e-16 in
        # relative terms, so V is continued linearly from t0 = _LIMIT/lambda.
        # The previous version switched to numerical quadrature here; its
        # ~1e-9 relative error produced spurious increment covariances and
        # forced the eigenvalue-clipping approximation (e.g. H = 0.85, lambda = 1).
        if lambda_t <= _LIMIT_FOR_FORMULA:
            try:
                value = self._ct2_formula_cached(t)
                if np.isfinite(value):
                    if value >= 0.0:
                        return float(value)
                    tolerance = self._ct2_roundoff_tolerance(t)
                    if value >= -tolerance:
                        return 0.0
            except Exception:
                pass
            value = self._ct2_integral(t)
            return self._validate_ct2(value, t, "dimensionless spectral integral")

        slope, intercept = self._linear_tail()
        return self._validate_ct2(intercept + slope * t, t, "linear continuation")

    def _linear_tail(self):
        """Slope lambda^(1-2H) and intercept of the large-t linear regime of V."""
        cached = getattr(self, "_tail_coefficients", None)
        if cached is not None:
            return cached
        t0 = _LIMIT_FOR_FORMULA / self._lambda
        slope = self._lambda ** (1.0 - 2.0 * self._H)
        intercept = self._ct2_formula_cached(t0) - slope * t0
        self._tail_coefficients = (slope, intercept)
        return self._tail_coefficients

    # =========================================================================
    # PUBLIC COVARIANCE HELPER
    # =========================================================================

    def _ct_2(self, t):
        """
        Return C_t^2 = Var(B^{II}_{H,lambda}(t)).
        """
        t = round(abs(float(t)), 12)

        value = self._ct2_cached(t)

        if not np.isfinite(value):
            raise FloatingPointError(
                "TFBM2._ct_2 produced a non-finite value before covariance "
                "construction: "
                f"H={self._H}, lambda={self._lambda}, t={t}, value={value}"
            )

        if value < 0.0:
            raise FloatingPointError(
                "TFBM2._ct_2 produced a negative variance before covariance "
                "construction: "
                f"H={self._H}, lambda={self._lambda}, t={t}, value={value}"
            )

        return float(value)
