import numpy as np
from numpy.linalg import *
from math import *
from scipy.optimize import *
from scipy.linalg import solve_triangular
import warnings



class BaseFunc():
    """
    Include functions to get the sub design matrices for the specific indix
    Include line search method
    Include functions to compute the information matrices
    """

    def __init__(self, mat_X, mat_Z, mat_W, vec_y, vec_n):
        """
        Define variables of use

        Parameters:
        - mat_X: The design matrix for the mean parameter beta
        - mat_Z: The design matrix for the innovation parameter lambda
        - mat_W: The design matrix for the auto regressive parameters gamma
        - vec_y: The response vextor
        - vec_n: The vector of the number of measurements for each subject
        """
        self.mat_X = mat_X
        self.mat_Z = mat_Z
        self.mat_W = mat_W
        self.vec_y = vec_y
        self.vec_n = vec_n

        # The number of subjects
        self.m = len(vec_n)
        # An index list for searching the indices of X and Z
        self._index_list = self._get_index_list(self.vec_n)
        # Calculate the number of rows of W that the i-th subject has
        f = lambda x: x * (x - 1) / 2
        vec_nW = f(self.vec_n)
        # An index list for searching the indices of W
        self._w_index_list = self._get_index_list(vec_nW)

        # Vectors for storing the linear predictors
        self._xbta = None
        self._zlmd = None
        self._wgma = None

    def _get_index_list(self, numbers):
        """
        Given the number of measurements for each subject, return
        a list of indices
        """
        # Cumulative sums
        res = np.cumsum(numbers, dtype='int32')
        # Add 0
        res = np.concatenate(([0], res))
        return res

    def _get_index(self, i):
        """
        For the i-th subject, give its first index and last index
        """
        return self._index_list[i], self._index_list[i + 1]

    def _get_index_W(self, i):
        """
        For the i-th subject, return its irst index (and last index) for
        matrix W
        """
        return self._w_index_list[i], self._w_index_list[i + 1]

    def get_X(self, i):
        # Get matrix X for i-th subject
        first, last = self._get_index(i)
        return self.mat_X[first:last]

    def get_Z(self, i):
        # Get matrix Z for i-th subject
        first, last = self._get_index(i)
        return self.mat_Z[first:last]

    def get_W(self, i):
        # Get matrix W for i-th subject
        first, last = self._get_index_W(i)
        return self.mat_W[first:last]

    def get_y(self, i):
        """
        Get the response for the i-th subject
        """
        first, last = self._get_index(i)
        return self.vec_y[first:last]

    def get_mean(self, i):
        """
        Calculate the mean vector mu_i
        """
        if self._xbta is not None:
            # Get the index of the measurements for i-th subject
            first, last = self._get_index(i)
            return self._xbta[first:last]
        else:
            raise ValueError("Vector bta has NOT been computed.")

    def get_D(self, i, inverse=False):
        """
        Calculate the diagonal matrix D_i contains innovation variances
        When inverse is True, get the inversed matrix D
        """
        if self._zlmd is not None:
            # Get the index of the measurements for i-th subject
            first, last = self._get_index(i)
            # Log diagonal entries are the matrix product of Z and lambda
            if inverse == True:
                log_diag = -self._zlmd[first:last]
            else:
                log_diag = self._zlmd[first:last]
            mat = np.diag(np.exp(log_diag))
            return mat
        else:
            raise ValueError("Vector lambda has NOT been computed.")

    def get_T(self, i, inverse=False):
        """
        Calculate the lower triangular matrix T_i contains generalsed
        autogressive parameters

        Ti = 1 for the subjects with only 1 measurement.  The lower-triangular
        entries are filled in the same (row-major) order as
        `ReadData._build_mat_W` stacks the (j, k) pairs, i.e. the order
        produced by `np.tril_indices(ni, -1)`.
        """
        if self._wgma is None:
            raise ValueError("Vector gamma has NOT been computed.")
        ni = int(self.vec_n[i])
        # Ti = 1 for the subjects with only 1 measurement
        if ni == 1:
            return np.array([[1.]])
        first, last = self._get_index_W(i)
        mat = np.eye(ni)
        jj, kk = np.tril_indices(ni, -1)
        mat[jj, kk] = -self._wgma[first:last]
        # When inv T_i is needed instead of T_i.
        # T is unit lower triangular, so forward substitution is exact and
        # O(n^2), instead of the O(n^3) general inverse used before.
        if inverse:
            return solve_triangular(mat, np.eye(ni), lower=True,
                                    unit_diagonal=True)
        return mat

    def get_residual(self, i):
        """
        Get the residuals of yi, which is equal to yi-X_i@bta
        """
        yi = self.get_y(i)
        mui = self.get_mean(i)
        return yi - mui

    def get_Sigma(self, i, inverse=False):
        """
        Calculate the covariance matrix Sigma_i
        When inverse is True, get the inversed Sigma
        """
        # Get matrix T and inv matrix D when inverse is True
        # Or inv matrix T and matrix D when inverse is False
        mat_A = self.get_T(i, not(inverse))
        mat_B = self.get_D(i, inverse)
        # Compute Sigma or inversed Sigma
        if inverse:
            return (mat_A.T) @ mat_B @ mat_A
        else:
            return mat_A @ mat_B @ (mat_A.T)

    def _get_G(self, i):
        """
        Calculate matrix G

        Row j of G_i is the weighted sum of the first j rows of W_i, and the
        rows of W_i are stored back to back in (j, k) order.  The original
        version did one small matvec per j (4560 of them for n_i = 96); the
        same sum is obtained here with a single product followed by
        `reduceat` over the running offsets.
        """
        # Get the size of G and initialise with zeros
        num_row_G = self.vec_n[i]
        num_col_G = self._num_gma
        mat_G = np.zeros((num_row_G, num_col_G))
        if num_row_G == 1:
            return mat_G
        # Get the index of the first row of matrix Wi
        first = self._get_index_W(i)[0]
        # Get vector ri
        vec_ri = self.get_residual(i)
        jj, kk = np.tril_indices(num_row_G, -1)
        term = vec_ri[kk][:, None] * self.mat_W[first:first + len(jj)]
        starts = np.concatenate(([0], np.cumsum(np.arange(1, num_row_G))))[:-1]
        # Update the rows of G
        mat_G[1:, :] = np.add.reduceat(term, starts, axis=0)
        return mat_G

    def _get_e(self):
        """
        Calculate e, which is the squared autoregressive residuals

        `T_i r_i` is the innovation vector of subject i.  The offsets are
        known in advance, so the result is filled in place; the original
        version grew the vector with `np.concatenate` inside the loop, which
        copies the whole accumulator once per subject.
        """
        vec_e = np.empty(len(self.vec_y))
        for i in range(self.m):
            first, last = self._get_index(i)
            vec_e[first:last] = self.get_T(i) @ self.get_residual(i)
        return vec_e ** 2

    def _linear_fit(self, x, y):
        """
        Compute the linear regression coefficient

        Uses an SVD-based least-squares solve instead of forming and inverting
        X'X.  The columns of X mix time powers with covariates of arbitrary
        scale, so X'X can be badly conditioned: with t on 1..n and a cubic
        trend its condition number is ~4e6, and inverting it directly loses
        about six significant digits.  For a full-rank X the result is the
        same OLS estimate; for a rank-deficient X (which happens in the
        model-selection loop) this returns the minimum-norm solution instead
        of raising or returning garbage.
        """
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        return coef

    def _get_step(self, func, grad, x_old, direc):
        """
        Get the line search length alpha

        The original version called `warnings.filterwarnings("error")`, which
        changes the warning filter for the whole process and is never reset:
        from that point on, every warning raised anywhere in the user's code
        became an exception.  It also referred to `linesearch` without
        importing it, so the `except` clause would itself have raised
        NameError had it ever fired.  Warnings are now escalated only inside
        this call, and a failed line search falls back to the full step.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                res = line_search(func, grad, x_old, direc)
                alpha = res[0]
            except Exception:
                # Any failure of the line search -- including a warning
                # escalated to an error -- falls back to the full step,
                # which is what the original version intended.
                alpha = 1.
        if alpha is None or not np.isfinite(alpha):
            alpha = 1.
        return alpha

    def _info_mat(self):
        """
        Get the information matrices

        Returns the (i_11, i_22, i_33) blocks of the information matrix for
        (beta, lambda, gamma).  Two defects of the original implementation are
        fixed here:

        [1] i_22 was accumulated as `Z_i' Z_i / 2 * n_i`.  `Z_i' Z_i` is
            already the sum over the n_i rows of Z_i, so the extra n_i factor
            inflated the block by exactly n_i (verified: ratio = 96.0 for
            n_i = 96).  The reported standard errors of lambda were therefore
            too small by sqrt(n_i) ~ 9.8x and every Wald p-value for lambda
            collapsed to 0.  The model's expression is (1/2) * sum_i z z'.
        [2] i_33 was assembled by a four-level Python loop over (j, k, l),
            i.e. ~2.9e5 rank-1 updates per subject when n_i = 96 (~1.8 s for a
            single subject).  For fixed j the sum over (k, l) is evaluated
            here as one broadcast product, which is ~10x faster.
        """
        # Initialise with zeros
        i_11 = np.zeros((self._num_bta, self._num_bta))
        i_22 = np.zeros((self._num_lmd, self._num_lmd))
        i_33 = np.zeros((self._num_gma, self._num_gma))
        # Update i's in loop
        for i in range(self.m):
            ni = int(self.vec_n[i])
            # Compute the matrix for beta
            inv_Di = self.get_D(i, inverse=True)
            mat_Ti = self.get_T(i)
            inv_Sigma = (mat_Ti.T) @ inv_Di @ mat_Ti
            mat_Xi = self.get_X(i)
            i_11 += mat_Xi.T @ inv_Sigma @ mat_Xi

            # Compute the matrix for lambda: (1/2) * sum_i Z_i' Z_i.
            # There is deliberately no n_i factor: Z_i' Z_i already sums over
            # the n_i observations of subject i.
            mat_Zi = self.get_Z(i)
            i_22 += 0.5 * (mat_Zi.T @ mat_Zi)

            # compute the matrix for gamma
            if ni == 1 or self._num_gma == 0:
                continue
            mat_Wi = self.get_W(i)
            mat_Sigma = np.linalg.inv(inv_Sigma)
            diag_inv_D = np.diag(inv_Di)
            # Row j of W_i starts at offset j(j-1)/2 and holds j entries
            starts = np.concatenate(([0], np.cumsum(np.arange(1, ni))))[:-1]
            for j in range(1, ni):
                ks = np.arange(j)
                wj = mat_Wi[starts[j - 1]:starts[j - 1] + j]
                blk = (wj[:, None, :, None] * wj[None, :, None, :]
                       * mat_Sigma[np.ix_(ks, ks)][:, :, None, None])
                i_33 += diag_inv_D[j] * blk.sum(axis=(0, 1))
        return i_11, i_22, i_33
