"""Wood--Chan circulant embedding for stationary Gaussian increments.

Version 2 (October 2026). Changes relative to the version used for the
September 2026 runs:

1. Embedding size. The search now starts at the smallest power of two m with
   m >= 2(n - 1), the minimal size for an exact circulant embedding of an
   n x n Toeplitz covariance (Wood and Chan, 1994). The previous version
   started at 2^ceil(log2(n - 1)) (= 4096 for n = 4095), which wraps the
   covariance around at lags above m/2 and is not an exact embedding.
2. Approximation branch. When no embedding up to 2^max_embedding_exp is
   nonnegative definite, negative eigenvalues are set to zero and the remaining
   eigenvalues are multiplied by sum(eig)/sum(eig_+), which preserves the trace
   (hence the marginal variance r(0)). The previous version multiplied the
   eigenvalues by the square root of this ratio. The returned exponent is now
   the exponent actually used (the previous version returned max + 1, which
   the estimation script had to patch).
3. Bookkeeping. Every call records its outcome in LAST_INFO and accumulates
   counts in STATS, so that the frequency of the approximation can be reported.
4. Eigenvalues within a round-off tolerance of zero are treated as zero rather
   than as a failure of positive definiteness.
5. No printing (the previous version printed full eigenvalue vectors).
"""
import numpy as np

# Relative tolerance below which a negative eigenvalue is treated as round-off.
ROUNDOFF_TOL = 1e-10

LAST_INFO = {}
STATS = {"calls": 0, "approximated": 0, "max_negative_mass": 0.0}


def reset_stats():
    STATS.update({"calls": 0, "approximated": 0, "max_negative_mass": 0.0})


def _genereate_circulant_row(cov_fun, embed_exp: int, sample_size: int):
    # First row of the circulant matrix, Wood--Chan (1994), eqs. (2.2)-(2.3).
    m = 2 ** int(embed_exp)
    times = np.concatenate([np.arange(start=0, stop=m // 2),
                            np.arange(start=m // 2, stop=0, step=-1)]) / sample_size
    return np.array([cov_fun(t) for t in times])


def _calculate_eigen_vals(cov_fun, embed_exp: int, sample_size: int):
    return np.fft.fft(_genereate_circulant_row(cov_fun, embed_exp, sample_size)).real


def wood_chan_increments(m, sample_size, eigenvals):
    U = np.random.normal(0, 1, (m // 2) - 1)
    V = np.random.normal(0, 1, (m // 2) - 1)
    a = np.zeros(m, dtype=complex)
    a[1:(m // 2)] = (U + 1j * V) / np.sqrt(2)
    a[1 + m // 2:] = np.conj(a[1:(m // 2)][::-1])
    a[0] = np.random.normal(0, 1)
    a[m // 2] = np.random.normal(0, 1)
    a = np.sqrt(eigenvals) * a
    X = np.real(np.fft.fft(a) / np.sqrt(m))[:sample_size]
    return X


def minimal_embedding_exponent(sample_size: int) -> int:
    """Smallest e with 2^e >= 2(n - 1)."""
    return int(np.ceil(np.log2(max(2 * (int(sample_size) - 1), 2))))


def find_optimal_eigenvals(cov_fun, max_embedding_exp: int, sample_size: int, approximate: bool):
    embed_exp = minimal_embedding_exponent(sample_size)
    max_embedding_exp = max(int(max_embedding_exp), embed_exp)
    eigen_vals = None
    approximated = False
    negative_mass = 0.0
    while embed_exp <= max_embedding_exp:
        eigen_vals = _calculate_eigen_vals(cov_fun, embed_exp, sample_size)
        tol = ROUNDOFF_TOL * max(float(np.max(np.abs(eigen_vals))), 1e-300)
        if np.all(eigen_vals >= -tol):
            eigen_vals = np.maximum(eigen_vals, 0.0)
            break
        embed_exp += 1

    if embed_exp > max_embedding_exp:
        embed_exp = max_embedding_exp            # eigen_vals were computed at this size
        if not approximate:
            raise ValueError("Wood-Chan: circulant matrix is not nonnegative definite "
                             "at the maximal embedding size")
        positive = np.maximum(eigen_vals, 0.0)
        negative_mass = float(-np.sum(np.minimum(eigen_vals, 0.0)) / np.sum(np.abs(eigen_vals)))
        eigen_vals = positive * (np.sum(eigen_vals) / np.sum(positive))   # trace-preserving
        approximated = True

    LAST_INFO.clear()
    LAST_INFO.update({"embed_exp": int(embed_exp), "approximated": approximated,
                      "negative_mass": negative_mass})
    STATS["calls"] += 1
    STATS["approximated"] += int(approximated)
    STATS["max_negative_mass"] = max(STATS["max_negative_mass"], negative_mass)
    return int(embed_exp), eigen_vals


def wood_chan(cov_fun, max_embedding_exp: int, sample_size: int, approximate: bool):
    embed_exp, eigen_vals = find_optimal_eigenvals(cov_fun, max_embedding_exp, sample_size, approximate)
    m = 2 ** embed_exp
    increments = wood_chan_increments(m, sample_size, eigen_vals)
    return np.cumsum(increments), increments
