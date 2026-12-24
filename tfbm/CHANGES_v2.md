# tfbm package — version 2.0 (October 2026)

This is the locally modified copy of https://github.com/Malinon/tfbm used for Paper 1. It replaces the copy used for the September 2026 runs; the old copy is kept, unchanged, in `../_orig_tfbm/` for reference.

Every change was checked numerically. The checks are in `tests/` next to the estimation script.

## approx.py: Wood–Chan circulant embedding
| Change | Before | After | Check |
|---|---|---|---|
| Starting embedding size | 2^⌈log₂(n−1)⌉ = 4096 for n = 4095. This is not an exact embedding: covariances at lags above 2048 wrap around, and the simulated Var B(4095) was 1.50 when the theory gives 40.14 (TFBM-I, H = 0.35, λ = 0.01). | Smallest 2^e ≥ 2(n−1), i.e. 8192. | Simulated Var B(4095) is 40.40 against the theoretical 40.14 (3000 paths). |
| Approximation rescaling | Eigenvalues multiplied by √(Σλ/Σλ₊), which does not preserve r(0). | Multiplied by Σλ/Σλ₊ (trace-preserving). | — |
| Returned exponent in the approximation branch | max+1 (the main script had to patch this). | The exponent actually used. | — |
| Round-off negatives | Treated as indefiniteness. | Values ≥ −1e-10·max are set to 0. | — |
| Logging | Printed the full eigenvalue vectors. | `LAST_INFO` and `STATS` record whether the approximation was used; nothing is printed. | No approximation was needed at any of 50 tested parameter points across TFBM-I and TFBM-II (25 per type). |

## TFBM2.py: covariance of the second kind
- **Closed form.** Sabzikar & Surgailis (2018), eq. 2.20, is now evaluated entirely in mpmath at 60 digits, including the Gamma coefficients. Before, the coefficients were float64, so the cancellation of terms of size e^{λt} gave covariances that oscillated in sign. The new closed form agrees with the spectral integral to ≤ 5e-12 relative error.
- **Large λt.** For λt > 35, V(t) is continued as λ^{1−2H} t + c, with c taken from the closed form at λt = 35. This is exact up to O(e^{−35}) because the spectral density is analytic in |Im ω| < λ. It agrees with the integral to ≤ 2e-10. The old numerical quadrature had ~1e-9 relative noise, which forced the eigenvalue-clipping approximation at, for example, H = 0.85, λ = 1 (7–15% negative mass). With the fix, no approximation is needed anywhere on the prior.
- **Simulated variance.** Var B(4095) divided by the theoretical value is 0.96–1.03 at 8 test points (standard error 0.045).

## Consequence
**All TFBM-I and TFBM-II results must be regenerated with this version.** Earlier checks suggest the TFBM-I numbers will change little, but this has to be confirmed by the rerun.
