# Changelog

## 0.2.0 — 2026-12-14

Maintenance release of `jmcm`, based on the PyPI 0.1.5 sources. The public
API is unchanged: `JointModel`, `ModelFit`, `ReadData` and `BaseFunc` keep
their signatures and their attribute names (`_bta`, `_lmd`, `_gma`,
`max_log_lik`, `bic`, ...).

### Fixed — statistical correctness

- **`BaseFunc._info_mat`: `i_22` was multiplied by `n_i`.**
  `Z_i' Z_i` already sums over the `n_i` rows of `Z_i`, so the extra factor
  inflated the block by exactly `n_i` (measured ratio: 96.0 for `n_i = 96`).
  Standard errors of `lambda` came out `sqrt(n_i)` ≈ 9.8× too small and every
  Wald p-value for the innovation-variance parameters collapsed to 0, i.e.
  `wald_test()` always reported them as significant. The model's expression
  is `(1/2) sum_i z z'`.
- **`ModelFit._get_bic`: the penalty used `log(m)` and the whole expression
  was divided by `m` (number of subjects) instead of `N = sum(n_i)` (number
  of observations).** This scales the likelihood term relative to the penalty
  by roughly `(N/m) / (log N / log m)` — about 2.3× for `m = 60, n_i = 96` —
  so `model_select()` preferred models that were too complex.
- **`JointModel.boot_curve`: columns other than the time polynomials were
  filled with powers of `t`.** With a formula that adds covariates
  (`y|id|t~x1|x2`) the covariate columns were silently replaced by
  `t**(p+1)`, ... and a wrong curve was drawn. Affected panels are now
  skipped and reported.

### Fixed — crashes and global state

- **`BaseFunc._get_step` called `warnings.filterwarnings("error")` globally
  and never restored it.** After the first line search, every warning raised
  anywhere in the caller's process became an exception. The filter is now
  scoped to the call by `warnings.catch_warnings()`. The
  `except linesearch.LineSearchWarning` handler was also unreachable: the
  name `linesearch` was never imported, and in SciPy ≥ 1.14 the submodule
  attribute no longer exists.
- **`ModelFit._auto_initial`: `np.log(fit_r ** 2)` returned `-inf` on a zero
  residual**, which poisoned the first BFGS step of the `lambda` update. Only
  the non-finite entries are floored now, so ordinary data follows exactly
  the original path.
- **`BaseFunc._linear_fit` inverted `X'X` directly.** With `t` on `1..n` and
  a cubic trend the condition number is ≈ 4e6, losing about six significant
  digits, and a rank-deficient design (which the model-selection loop can
  produce) raised `LinAlgError`. It now uses an SVD least-squares solve: the
  same OLS estimate when `X` has full rank, the minimum-norm solution
  otherwise.

### Performance — results unchanged

Measured on the same panel (`m = 20` subjects, `n_i = 96`, `poly_orders =
(3, 2, 3)`, SciPy 1.14 / NumPy 2.2):

| operation | 0.1.5 | 0.2.0 | speed-up |
|---|---|---|---|
| `JointModel(...)` fit | 51.0 s | 5.9 s | 8.6× |
| `_info_mat()` (used by `wald_test()`) | 14.8 s | 0.49 s | 30× |

- `ReadData._build_mat_W` appended one row at a time with `np.vstack`
  (O(n²) copies, ~0.8 s for a single subject with `n_i = 96`).
- `BaseFunc.get_T(inverse=True)` used a general O(n³) inverse on a unit lower
  triangular matrix; now a forward substitution.
- `BaseFunc._get_G` performed one small matvec per row (~4560 per subject at
  `n_i = 96`); now one product followed by `reduceat`.
- `BaseFunc._get_e` grew its output with `np.concatenate` inside the loop.
- `BaseFunc._info_mat` built `i_33` with a four-level Python loop
  (~2.9e5 rank-1 updates per subject at `n_i = 96`, ~1.8 s each).
- `JointModel._bootstrap_data` re-copied the whole accumulator for every
  resampled subject.

### Compatibility

- `python_requires >= 3.8`; dependencies are no longer pinned to the 2019
  versions (`numpy>=1.20`, `pandas>=1.2`, `scipy>=1.6`, `patsy>=0.5`,
  `tabulate>=0.8`, `matplotlib>=3.3`). The package imports cleanly on
  SciPy 1.14 and NumPy 2.x.
- `poly_orders=()` still means "run the model-selection routine"; only the
  BIC used to rank the candidates changed.

### Tests

`tests/test_4_fixes.py` compares each vectorised kernel against a literal
copy of the 0.1.5 loop (agreement to ~1e-14) and pins down the two
intentional changes (`i_22`, BIC). On identical data the estimator output
differs from 0.1.5 by at most 3e-7 in relative terms, with `loglik` agreeing
to 1e-12 — the residual difference comes from the summation order in
`reduceat`.
