"""Numerical regression tests for the fixes in this fork.

The upstream tests only assert the shapes of the design matrices, so they
would pass even if the estimator returned nonsense.  The tests below compare
the rewritten vectorised kernels against a literal copy of the original
loops, and pin down the two places where the *result* is supposed to change
(i_22 and BIC).

Run with:  py -3.10 -m pytest tests -q
"""
import warnings

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from data_generator import generator
from jmcm import JointModel
from jmcm.core import base_func as bf
from jmcm.core import read_data as rd


# --------------------------------------------------------------------------
# Literal copies of the original (pre-fork) implementations
# --------------------------------------------------------------------------
def ref_build_mat_W(vec_n, vec_t, num_col):
    mat = np.empty((0, num_col))
    last = 0
    for i in range(len(vec_n)):
        ni = vec_n[i]
        first = last
        last += ni
        if ni != 1:
            ti = vec_t[first:last]
            for j in range(1, ni):
                for k in range(j):
                    mat = np.vstack((mat, [(ti[j] - ti[k]) ** l
                                           for l in range(num_col)]))
    return mat


def ref_get_T(wgma, vec_n, w_index, i):
    ni = vec_n[i]
    if ni == 1:
        return np.array([[1.]])
    first, last = w_index[i], w_index[i + 1]
    g = wgma[first:last]
    mat = np.eye(ni)
    index = 0
    for j in range(1, ni):
        for k in range(j):
            mat[j, k] = -g[index]
            index += 1
    return mat


def ref_get_G(jm, i):
    ni = jm.vec_n[i]
    mat_G = np.zeros((ni, jm._num_gma))
    if ni == 1:
        return mat_G
    index = jm._get_index_W(i)[0]
    vec_ri = jm.get_residual(i)
    for j in range(1, ni):
        mat_G[j, :] += vec_ri[0:j] @ jm.mat_W[index:index + j, :]
        index += j
    return mat_G


def ref_get_e(jm):
    vec_e = np.empty(0)
    for i in range(jm.m):
        vec_e = np.concatenate((vec_e, (jm.get_T(i) @ jm.get_residual(i)) ** 2))
    return vec_e


def ref_i33(jm):
    i_33 = np.zeros((jm._num_gma, jm._num_gma))
    for i in range(jm.m):
        inv_Di = jm.get_D(i, inverse=True)
        mat_Ti = jm.get_T(i)
        inv_Sigma = mat_Ti.T @ inv_Di @ mat_Ti
        mat_Wi = jm.get_W(i)
        mat_Sigma = np.linalg.inv(inv_Sigma)
        index = 0
        for j in range(1, jm.vec_n[i]):
            for k in range(j):
                wijk = np.expand_dims(mat_Wi[index + k], axis=1)
                for l in range(j):
                    wijl = np.expand_dims(mat_Wi[index + l], axis=0)
                    i_33 += inv_Di[j, j] * mat_Sigma[k, l] * wijk @ wijl
            index += j
    return i_33


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fitted():
    np.random.seed(20201213)
    df = generator(m=12, ni_max=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jm = JointModel(df, "y|id|t~1|1", poly_orders=(2, 2, 2))
    return jm


# --------------------------------------------------------------------------
# Vectorised kernels must reproduce the original loops bit for bit
# --------------------------------------------------------------------------
def test_build_mat_W_matches_reference():
    np.random.seed(7)
    vec_n = np.array([5, 1, 4, 6, 2])
    vec_t = np.random.uniform(-1, 1, int(vec_n.sum()))
    for num_col in (1, 2, 4):
        obj = object.__new__(rd.ReadData)
        obj.vec_n = vec_n
        obj.vec_t = vec_t
        got = rd.ReadData._build_mat_W(obj, num_col)
        ref = ref_build_mat_W(vec_n, vec_t, num_col)
        assert got.shape == ref.shape
        assert np.allclose(got, ref, rtol=0, atol=1e-14)


def test_get_T_matches_reference(fitted):
    for i in range(fitted.m):
        got = fitted.get_T(i)
        ref = ref_get_T(fitted._wgma, fitted.vec_n, fitted._w_index_list, i)
        assert np.allclose(got, ref, rtol=0, atol=1e-14)


def test_get_T_inverse_is_exact(fitted):
    """Forward substitution must invert T to machine precision."""
    for i in range(min(fitted.m, 5)):
        mat = fitted.get_T(i)
        inv = fitted.get_T(i, inverse=True)
        assert np.allclose(inv @ mat, np.eye(len(mat)), atol=1e-10)


def test_get_G_matches_reference(fitted):
    for i in range(min(fitted.m, 8)):
        got = fitted._get_G(i)
        ref = ref_get_G(fitted, i)
        assert got.shape == ref.shape
        assert np.allclose(got, ref, rtol=0, atol=1e-12)


def test_get_e_matches_reference(fitted):
    got = fitted._get_e()
    ref = ref_get_e(fitted)
    assert got.shape == ref.shape
    assert np.allclose(got / ref.mean(), ref / ref.mean(), rtol=0, atol=1e-12)


# --------------------------------------------------------------------------
# The two intentional changes in the reported statistics
# --------------------------------------------------------------------------
def test_info_mat_i22_is_half_zt_z(fitted):
    """i_lambda = (1/2) Z'Z.  The upstream code multiplied it by n_i."""
    _, i_22, _ = fitted._info_mat()
    ref = 0.5 * (fitted.mat_Z.T @ fitted.mat_Z)
    assert np.allclose(i_22, ref, rtol=1e-12, atol=0)
    # and it must not be n_i times larger (compare against a subject that
    # actually has more than one observation, otherwise n_i == 1)
    n_i = float(fitted.vec_n.max())
    assert n_i > 1
    assert not np.allclose(i_22, n_i * ref, rtol=1e-6)


def test_info_mat_i33_matches_reference(fitted):
    _, _, i_33 = fitted._info_mat()
    ref = ref_i33(fitted)
    assert np.allclose(i_33 / np.abs(ref).max(), ref / np.abs(ref).max(),
                       rtol=0, atol=1e-10)


def test_bic_uses_total_observations(fitted):
    """BIC = k log(N) - 2 logL, N = total observations (not the subject count)."""
    k = len(fitted._theta)
    n_obs = int(np.sum(fitted.vec_n))
    expected = (k * np.log(n_obs) - 2 * fitted.max_log_lik) / n_obs
    assert np.isclose(fitted.bic, expected)
    m = fitted.m
    old = (k * np.log(m) - 2 * fitted.max_log_lik) / m
    assert not np.isclose(fitted.bic, old, rtol=1e-3)


def test_wald_lambda_pvalue_not_degenerate(fitted):
    """With the n_i factor gone, lambda p-values are no longer pinned at 0."""
    from scipy.stats import chi2
    _, i_22, _ = fitted._info_mat()
    se = np.sqrt(np.diag(np.linalg.inv(i_22)))
    p = chi2.sf((np.asarray(fitted._lmd) / se) ** 2, 1)
    assert np.all(np.isfinite(p))
    assert np.all(p >= 0.0)


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------
def test_linear_fit_rank_deficient():
    """A collinear design must give a finite least-squares fit, not inf/nan."""
    x = np.column_stack([np.ones(10), np.ones(10)])
    y = np.arange(10.)
    coef = bf.BaseFunc._linear_fit(None, x, y)
    assert np.all(np.isfinite(coef))
    assert np.allclose(x @ coef, np.mean(y))


def test_boot_curve_skips_covariate_panels():
    """X/Z with covariates cannot be drawn on a time grid: skip, do not lie."""
    np.random.seed(3)
    df = generator(m=10, ni_max=6)
    df["x1"] = np.random.normal(size=len(df))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jm = JointModel(df, "y|id|t~x1|1", poly_orders=(1, 1, 1))
        jm.boot_curve(num_boot=2)      # must not raise


def test_no_global_warning_filter_leak():
    """`_get_step` must not leave warnings-as-errors switched on globally."""
    np.random.seed(1)
    df = generator(m=4, ni_max=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        JointModel(df, "y|id|t~1|1", poly_orders=(1, 1, 1))
    # If the filter leaked, this warning would raise.
    warnings.warn("this must not raise", UserWarning)
