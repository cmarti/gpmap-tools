from copy import copy
from itertools import combinations, product

import numpy as np
from numpy.linalg import matrix_power
from scipy.linalg import (
    lu_factor,
    lu_solve,
    orth,
    solve_triangular,
)
from scipy.sparse.linalg import aslinearoperator, cg, eigsh, minres
from scipy.special import comb, factorial
from tqdm import tqdm

try:
    from scipy.sparse.linalg.interface import _CustomLinearOperator
except ImportError:
    from scipy.sparse.linalg._interface import _CustomLinearOperator

from gpmap.matrix import is_lower_triangular, kron, tensordot
from gpmap.transform import ConnectednessToVUTransform
from gpmap.utils import check_error


class ExtendedLinearOperator(_CustomLinearOperator):
    def _init_dtype(self):
        v = np.random.normal(size=2)
        self.dtype = v.dtype

    def get_column(self, i):
        vec = np.zeros(self.shape[1])
        vec[i] = 1
        return self.dot(vec)

    def get_diag(self):
        return np.array([self.get_column(i)[i] for i in range(self.shape[0])])

    def submatrix(self, row_idx=None, col_idx=None):
        return SubMatrixOperator(self, row_idx, col_idx)

    def todense(self):
        return self @ np.eye(self.shape[1])

    def rowsum(self):
        v = np.ones(self.shape[0])
        return self.dot(v)

    def _matmat(self, B):
        x = []
        for i in range(B.shape[1]):
            x.append(self._matvec(B[:, i]))
        return np.array(x).T


class TriangularInverseOperator(ExtendedLinearOperator):
    def __init__(self, tri):
        self.tri = tri
        self.shape = tri.shape
        self.dtype = tri.dtype
        self.lower = is_lower_triangular(tri)

    def _matvec(self, b):
        return solve_triangular(self.tri, b, lower=self.lower)

    def _matmat(self, B):
        return solve_triangular(self.tri, B, lower=self.lower)


class LowRankPerturbationOperator(ExtendedLinearOperator):
    def __init__(self, A, rank):
        self.A = A
        self.shape = A.shape
        self.dtype = A.dtype
        self.rank = min(rank, A.shape[0] - 1)
        lda, Q = eigsh(A, k=rank, v0=np.ones(A.shape[1]))

        self.Lambda = DiagonalOperator(lda)
        self.Q = aslinearoperator(Q)
        if hasattr(A, "get_diag"):
            diag = A.get_diag()
        else:
            diag = np.ones(A.shape[1])
        self.D = DiagonalOperator(diag)

    def _matvec(self, v):
        return (self.D + self.Q @ self.Lambda @ self.Q.T) @ v

    def inv(self):
        D_inv = self.D.inv()
        lda_inv = np.diag(1.0 / self.Lambda.diag)
        H = lda_inv + self.Q.transpose() @ D_inv @ self.Q.A
        H_inv = InverseOperator(H, method="direct")
        M = D_inv - D_inv @ self.Q @ H_inv @ self.Q.T @ D_inv
        return M


class InverseOperator(ExtendedLinearOperator):
    def __init__(
        self,
        linop,
        method="cg",
        atol=0.0,
        rtol=1e-5,
        maxiter=10000,
        preconditioner_size=0,
        regularizer=None,
        **kwargs,
    ):
        self.linop = linop
        if regularizer is not None:
            self.linop = linop + regularizer * IdentityOperator(linop.shape[0])
        self.shape = linop.shape
        self.dtype = linop.dtype
        self.atol = atol
        self.rtol = rtol
        self.maxiter = maxiter
        self.kwargs = kwargs

        if method not in ["minres", "cg", "direct", "exact"]:
            msg = f"Method {method} not allowed"
            raise ValueError(msg)
        if method == "exact":
            if not hasattr(self.linop, "inv"):
                msg = "Linop must have 'inv' method for exact inversion"
                raise ValueError(msg)
            self.linop_inv = self.linop.inv()
        self.method = method

        if preconditioner_size > 0 and method in ["minres", "cg"]:
            preconditioner_size = min(linop.shape[0], preconditioner_size)
            A = LowRankPerturbationOperator(self.linop, preconditioner_size)
            self.preconditioner = A.inv()
        else:
            self.preconditioner = None

    def _cg(self, v):
        x0 = np.zeros(self.linop.shape[1])

        class cb:
            def __init__(self):
                self.niter = 0

            def __call__(self, xk):
                self.niter += 1

        counter = cb()
        try:
            res = cg(
                self.linop,
                v,
                x0=x0,
                M=self.preconditioner,
                atol=self.atol,
                tol=self.rtol,
                maxiter=self.maxiter,
                callback=counter,
                **self.kwargs,
            )
        except TypeError:  # Captures error from newer scipy versions
            res = cg(
                self.linop,
                v,
                x0=x0,
                M=self.preconditioner,
                atol=self.atol,
                rtol=self.rtol,
                maxiter=self.maxiter,
                callback=counter,
                **self.kwargs,
            )

        self.cg_n_iter = counter.niter

        # Recompute error
        x = res[0]
        residual = v - self.linop @ x
        r = np.linalg.norm(residual) / np.linalg.norm(v)

        if res[1] != 0:
            msg = f"Conjugate gradient did not converge\n(n={counter.niter}; rel_error={r}>{self.rtol})"
            raise ValueError(msg)
        res = res[0]
        return res

    def _matvec(self, v):
        if self.method == "exact":
            res = self.linop_inv @ v

        elif self.method == "minres":
            res = minres(self.linop, v, M=self.preconditioner, **self.kwargs)
            if res[1] != 0:
                msg = "Minres did not converge"
                raise ValueError(msg)
            res = res[0]

        elif self.method == "cg":
            res = self._cg(v)

        elif self.method == "direct":
            res = np.linalg.solve(self.linop, v)

        return res

    def quad(self, v):
        u = self._matvec(v)
        return np.sum(v * u)


class SymmetricOperator(ExtendedLinearOperator):
    symmetric = True

    def _rmatvec(self, v):
        return self._matvec(v)

    def _rmatmat(self, B):
        return self._matmat(B)

    def transpose(self):
        return self


class DiagonalOperator(SymmetricOperator):
    def __init__(self, diag):
        self.diag = diag
        self.shape = (diag.shape[0], diag.shape[0])
        self._init_dtype()
        self.A = np.expand_dims(self.diag, 1)

    def _matvec(self, v):
        if len(v.shape) == 1:
            return self.diag * v
        else:
            return self._matmat(v)

    def _matmat(self, B):
        return self.A * B

    def logdet(self):
        msg = "All diagonal entries must be larger than 0 to compute logdet"
        check_error(np.all(self.diag > 0), msg=msg)
        return np.sum(np.log(self.diag))

    def det(self):
        return np.prod(self.diag)

    def inv(self):
        return DiagonalOperator(1.0 / self.diag)


class IdentityOperator(DiagonalOperator):
    def __init__(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        self.shape = (n, n)
        self._init_dtype()

    def _matvec(self, v):
        return v

    def _matmat(self, B):
        return B

    def inv(self):
        return self


class PconOperator(SymmetricOperator):
    def __init__(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        self.shape = (n, n)
        self._init_dtype()

    def _matvec(self, v):
        return np.full_like(v, np.mean(v))

    def _matmat(self, B):
        return np.tile(np.mean(B, axis=0), (B.shape[0], 1))


class PonesOperator(SymmetricOperator):
    def __init__(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        self.shape = (n, n)
        self._init_dtype()

    def _matvec(self, v):
        return np.full_like(v, np.sum(v))

    def _matmat(self, B):
        return np.tile(np.sum(B, axis=0), (B.shape[0], 1))


class PaddOperator(SymmetricOperator):
    def __init__(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        self.shape = (n, n)
        self._init_dtype()

    def _matvec(self, v):
        return v - np.full_like(v, np.mean(v))

    def _matmat(self, B):
        return B - np.tile(np.mean(B, axis=0), (B.shape[0], 1))


class PconPaddWeightedSumOperator(SymmetricOperator):
    def __init__(self, n, lda0, lda1):
        self.shape = (n, n)
        self.lda0 = lda0
        self.lda1 = lda1
        self._init_dtype()

    def _matvec(self, v):
        return self.lda1 * v + v.mean() * (self.lda0 - self.lda1)

    def _matmat(self, B):
        return self.lda1 * B + B.mean(axis=0, keepdims=True) * (
            self.lda0 - self.lda1
        )


class SiteLaplacianOperator(SymmetricOperator):
    def __init__(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        self.n = n
        self.shape = (n, n)
        self._init_dtype()

    def _matvec(self, v):
        return self.n * v - np.full_like(v, np.sum(v))

    def _matmat(self, B):
        return self.n * B - np.tile(np.sum(B, axis=0), (B.shape[0], 1))


class SiteAlleleLaplacianOperator(SymmetricOperator):
    def __init__(self, n, alleles):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        for c in alleles:
            if not isinstance(c, int):
                raise TypeError("c must be an integer")
            if c < 0 or c >= n:
                raise ValueError("c must be between 0 and n-1")

        self.alpha = n
        self.shape = (n, n)
        self.alleles = alleles

        self._init_dtype()
        self.m = np.zeros((self.alpha, self.alpha))
        n = len(alleles)
        for allele in self.alleles:
            self.m[allele, allele] = 1 * n
        v = np.zeros((self.alpha, 1))
        v[alleles, :] = 1
        self.m -= v @ v.T

    def _matvec(self, v):
        return self.m @ v
        # u = np.zeros_like(v)
        # d = v[self.c1] - v[self.c2]
        # u[self.c1] = d
        # u[self.c2] = -d
        # return u

    def _matmat(self, v):
        return self.m @ v
        # u = np.zeros_like(v)
        # d = v[self.c1] - v[self.c2]
        # u[self.c1] = d
        # u[self.c2] = -d
        # return u


class StackedOperator(ExtendedLinearOperator):
    def __init__(self, linops, axis):
        self.linops = linops
        self.axis = axis
        self._init_dtype()
        ncols = [linop.shape[1] for linop in linops]
        nrows = [linop.shape[0] for linop in linops]

        if axis == 0:
            ncol = np.unique(ncols)
            msg = f"Missmatch in number of columns: {ncols}"
            check_error(ncol.shape[0] == 1, msg=msg)
            self.shape = (np.sum(nrows), ncol[0])

        elif axis == 1:
            nrow = np.unique(nrows)
            msg = f"Missmatch in number of rows: {nrows}"
            check_error(nrow.shape[0] == 1, msg=msg)
            self.shape = (nrow[0], np.sum(ncols))
        else:
            raise ValueError("Axis can only take values [0, 1]")

    def hstack_dot(self, As, v):
        u = 0
        start = 0
        for A in As:
            end = start + A.shape[1]
            u += A @ v[start:end]
            start = end
        return u

    def vstack_dot(self, As, v):
        u = np.zeros(self.shape[0])
        start = 0
        for A in As:
            end = start + A.shape[0]
            u[start:end] += A @ v
            start = end
        return u

    def _matvec(self, v):
        if self.axis == 1:
            return self.hstack_dot(self.linops, v)
        elif self.axis == 0:
            return self.vstack_dot(self.linops, v)

    def _rmatvec(self, v):
        if self.axis == 1:
            return self.vstack_dot([A.transpose() for A in self.linops], v)
        elif self.axis == 0:
            return self.hstack_dot([A.transpose() for A in self.linops], v)

    def transpose(self):
        return StackedOperator(
            [A.transpose() for A in self.linops], axis=1 - self.axis
        )


class SubMatrixOperator(ExtendedLinearOperator):
    def __init__(self, linop, row_idx=None, col_idx=None):
        self.linop = linop
        self.dtype = linop.dtype
        shape = [i for i in linop.shape]
        self.row_idx = row_idx
        self.col_idx = col_idx

        if row_idx is not None:
            shape[0] = row_idx.shape[0]
        if col_idx is not None:
            shape[1] = col_idx.shape[0]
        self.shape = tuple(shape)

    def _matvec(self, v):
        u = v.copy()
        if self.col_idx is not None:
            u = np.zeros(self.linop.shape[0])
            u[self.col_idx] = v

        u = self.linop @ u

        if self.row_idx is not None:
            u = u[self.row_idx]
        return u

    def _matmat(self, v):
        u = v.copy()

        if self.col_idx is not None:
            u = np.zeros((self.linop.shape[0], v.shape[1]))
            u[self.col_idx, :] = v

        u = self.linop @ u

        if self.row_idx is not None:
            u = u[self.row_idx, :]
        return u

    def _rmatmat(self, v):
        u = v.copy()

        if self.row_idx is not None:
            u = np.zeros((self.linop.shape[1], v.shape[1]))
            u[self.row_idx, :] = v

        u = self.linop.transpose() @ u

        if self.col_idx is not None:
            u = u[self.col_idx, :]
        return u

    def transpose(self):
        return SubMatrixOperator(
            self.linop.transpose(), row_idx=self.col_idx, col_idx=self.row_idx
        )


class ExpandIdxOperator(ExtendedLinearOperator):
    def __init__(self, n, idx):
        self.n = n
        self.idx = idx
        self.shape = (n, self.idx.shape[0])
        self._init_dtype()

    def _matvec(self, v):
        u = np.zeros(self.n)
        u[self.idx] = v
        return u

    def _rmatvec(self, v):
        return v[self.idx]

    def transpose(self):
        return SelIdxOperator(self.n, self.idx)


class SelIdxOperator(ExtendedLinearOperator):
    def __init__(self, n, idx):
        self.n = n
        self.idx = idx
        self.shape = (self.idx.shape[0], n)
        self._init_dtype()

    def _matvec(self, v):
        return v[self.idx]

    def _rmatvec(self, v):
        u = np.zeros(self.n)
        u[self.idx] = v
        return u

    def transpose(self):
        return ExpandIdxOperator(self.n, self.idx)


class KronOperator(ExtendedLinearOperator):
    def __init__(self, matrices):
        self.matrices = matrices
        self.n_matrices = len(matrices)
        self.v_shape = [m_i.shape[1] for m_i in self.matrices]
        self.shape = (
            np.prod([m_i.shape[0] for m_i in self.matrices]),
            np.prod(self.v_shape),
        )
        self.dtype = self.matrices[0].dtype

    def _matvec(self, v):
        check_error(
            v.shape[0] == self.shape[1],
            msg="Incorrect dimensions of matrices and `v`",
        )
        u_tensor = v.reshape(self.v_shape)
        for i, m in enumerate(self.matrices):
            u_tensor = tensordot(m, u_tensor, i)
        u = u_tensor.transpose().flatten()
        return u

    def _get_dense_matrix(self, m):
        if isinstance(m, np.ndarray):
            return m
        else:
            return m @ np.eye(m.shape[1])

    def todense(self):
        return kron([self._get_dense_matrix(m) for m in self.matrices])

    def transpose(self):
        return KronOperator([m.T for m in self.matrices])

    def cholesky(self):
        if self.shape[0] != self.shape[1]:
            raise ValueError("Cannot compute cholesky of non-square matrix")
        return KronSquareTriangularOperator(
            [np.linalg.cholesky(m @ np.eye(m.shape[1])) for m in self.matrices]
        )

    def inv(self):
        if self.shape[0] != self.shape[1]:
            raise ValueError("Cannot invert a non-square matrix")
        return KronOperator([np.linalg.inv(m) for m in self.matrices])


class KronSquareTriangularOperator(KronOperator):
    def logdet(self):
        # TODO: needs to be updated to allow arbitrary linops instead of
        # matrices alone
        logdet = 0
        n = self.shape[0]
        for matrix in self.matrices:
            is_lower_triangular(matrix)
            k = n / matrix.shape[0]
            logdet += np.log(np.diag(matrix)).sum() * k
        return logdet


class KronTriangularInverseOperator(KronOperator):
    def __init__(self, kron_linop):
        self.kron_linop = kron_linop
        self.shape = kron_linop.shape
        self.dtype = kron_linop.dtype
        matrices = [TriangularInverseOperator(m) for m in kron_linop.matrices]
        KronOperator.__init__(self, matrices)


class KhatriRaoProductOperator(KronOperator):
    """Khatri-Rao product operator as a linear operator.

    The Khatri-Rao product is the column-wise Kronecker product of the input matrices.
    This operator allows efficient matrix-vector multiplication without forming the full dense matrix.

    Parameters
    ----------
    matrices : list of ndarray
        List of 2D arrays to form the Khatri-Rao product.
    batch_size : int, optional
        Number of columns to process at a time for efficient computation, by default 32.
    """

    def __init__(self, matrices, batch_size=32):
        self.matrices = [np.asarray(m) for m in matrices]
        self.n_matrices = len(self.matrices)
        check_error(self.n_matrices > 0, "Provide at least one matrix")
        check_error(
            all(m.ndim == 2 and min(m.shape) > 0 for m in self.matrices),
            "Expected nonempty two-dimensional matrices",
        )
        n = self.matrices[0].shape[1]
        check_error(
            all(m.shape[1] == n for m in self.matrices),
            "All matrices must have the same number of columns",
        )
        check_error(
            isinstance(batch_size, (int, np.integer))
            and not isinstance(batch_size, bool)
            and batch_size > 0,
            "batch_size must be a positive integer",
        )
        self.batch_size = int(batch_size)
        self.v_shape = [m.shape[0] for m in self.matrices]
        self.shape = (np.prod(self.v_shape), n)
        self.dtype = np.result_type(*(m.dtype for m in self.matrices))
        self._transposed = False

    def _batches(self):
        n = self.matrices[0].shape[1]
        for i in range(0, n, self.batch_size):
            yield slice(i, i + self.batch_size)

    def _matvec(self, v):
        v = np.asarray(v).reshape(-1)
        if self._transposed:
            return self._transpose_matvec(v)

        first = self.matrices[0]
        out = np.zeros(
            (first.shape[0], np.prod(self.v_shape[1:])),
            dtype=np.result_type(self.dtype, v.dtype),
        )
        for cols in self._batches():
            # Expand one site at a time, then sum over the common columns.
            t = v[cols, None].astype(out.dtype, copy=False)
            for m in self.matrices[:0:-1]:
                t = (m[:, cols].T[:, :, None] * t[:, None, :]).reshape(
                    len(t), -1
                )
            out += first[:, cols] @ t
            del t
        return out.ravel()

    def _transpose_matvec(self, v):
        first = self.matrices[0]
        x = v.reshape(first.shape[0], -1)
        out = np.empty(
            first.shape[1], dtype=np.result_type(self.dtype, v.dtype)
        )
        for cols in self._batches():
            # Keep a separate partial contraction for each background.
            t = first[:, cols].T.astype(out.dtype, copy=False) @ x
            for m in self.matrices[1:]:
                t = np.einsum(
                    "ij,ijk->ik",
                    m[:, cols].T,
                    t.reshape(len(t), m.shape[0], -1),
                )
            out[cols] = t.ravel()
            del t
        return out

    def _transpose(self):
        op = copy(self)
        op.shape = self.shape[::-1]
        op._transposed = not self._transposed
        return op

    def _adjoint(self):
        op = self._transpose()
        if self.dtype.kind == "c":
            op.matrices = [m.conj() for m in self.matrices]
        return op

    def _rmatvec(self, v):
        # SciPy defines rmatvec as the Hermitian adjoint.
        return self.T._matvec(v.conj()).conj()

    def _rmatmat(self, B):
        return self.H._matmat(B)

    def rowsum(self):
        return self @ np.ones(self.shape[1], dtype=self.dtype)

    def todense(self):
        x = self.matrices[0].astype(self.dtype, copy=False)
        for m in self.matrices[1:]:
            x = (x[:, None, :] * m[None, :, :]).reshape(-1, x.shape[1])
        return x.T if self._transposed else x


class PolynomialOperator(ExtendedLinearOperator):
    def __init__(self, linop, coeffs):
        self.linop = linop
        self.shape = linop.shape
        self.set_coeffs(coeffs)
        self._init_dtype()

    def set_coeffs(self, coeffs):
        self.coeffs = np.array(coeffs)
        self.degree = self.coeffs.shape[0]

    def _matvec(self, v):
        power = v
        u = self.coeffs[0] * v
        for c in self.coeffs[1:]:
            power = self.linop.dot(power)
            u += c * power
        return u

    def calc_trace_hutchinson(self, n_vectors):
        trace = []
        for _ in range(n_vectors):
            v = 0.5 - (np.random.uniform(size=self.shape[1]) > 0.5).astype(
                float
            )
            power = v
            trace_i = 0
            for c in self.coeffs[1:]:
                if c == 0:
                    continue
                power = self.linop.dot(power)
                trace_i += c * np.sum(v * power)
            trace.append(trace_i)
        return np.array(trace)


class SeqOperator(ExtendedLinearOperator):
    def __init__(self, n_alleles, seq_length):
        self.alpha = n_alleles
        self.seq_length = seq_length
        self.lp1 = seq_length + 1
        self.n = self.alpha**seq_length
        self.shape = (self.n, self.n)
        self._init_dtype()
        self.shape_contracted = tuple([self.alpha] * self.seq_length)
        self.positions = np.arange(self.seq_length)

    def contract_v(self, v):
        return v.reshape(self.shape_contracted)

    def expand_v(self, v):
        return v.reshape(self.n)


class ConstantDiagSeqOperator(SeqOperator):
    def get_diag(self):
        return np.full(self.n, self.d)

    def _calc_trace(self):
        return self.n * self.d


class LaplacianOperator(ConstantDiagSeqOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length):
        super().__init__(n_alleles=n_alleles, seq_length=seq_length)
        self.d = (self.alpha - 1) * self.seq_length
        self.lambdas = np.arange(self.seq_length + 1, dtype=float) * self.alpha
        self.lambdas_multiplicity = [
            comb(self.seq_length, k) * (self.alpha - 1) ** k
            for k in range(self.lp1)
        ]

    def _matvec(self, v):
        v = self.contract_v(v)
        u = self.seq_length * self.alpha * v
        for i in range(self.seq_length):
            u -= np.add.reduce(v, axis=i, keepdims=True)
        return self.expand_v(u)


class DeltaOperator(ConstantDiagSeqOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length, P):
        super().__init__(n_alleles=n_alleles, seq_length=seq_length)
        self.set_P(P)
        self.calc_kernel_dimension()
        self.calc_n_p_faces()
        self.calc_n_p_faces_genotype()

    def set_P(self, P):
        self.P = P
        if self.P == (self.lp1):
            msg = '"P" = l+1, the optimal density is equal '
            msg += "to the empirical frequency."
            raise ValueError(msg)
        elif not 1 <= self.P <= self.seq_length:
            msg = '"P" not in the right range.'
            raise ValueError(msg)
        self.Pfactorial = factorial(self.P)
        self.d = comb(self.seq_length, self.P) * (self.alpha - 1) ** self.P

    def calc_kernel_dimension(self):
        self.kernel_dimension = np.sum(
            [
                comb(self.seq_length, k) * (self.alpha - 1) ** k
                for k in range(self.P)
            ]
        )
        self.rank = self.n - self.kernel_dimension

    def calc_n_p_faces_genotype(self):
        n_mut = self.seq_length * (self.alpha - 1)
        self.n_p_faces_genotype = float(comb(n_mut, self.P))

    def calc_n_p_faces(self):
        n_p_sites = comb(self.seq_length, self.P)
        n_p_faces_per_sites = comb(self.alpha, 2) ** self.P
        allelic_comb_remaining_sites = self.alpha ** (self.seq_length - self.P)
        self.n_p_faces = (
            n_p_sites * n_p_faces_per_sites * allelic_comb_remaining_sites
        )

    def calc_kernel_basis(self):
        return DeltaKernelBasisOperator(self.alpha, self.seq_length, self.P)


class DeltaPOperator(DeltaOperator):
    def __init__(self, n_alleles, seq_length, P):
        super().__init__(n_alleles=n_alleles, seq_length=seq_length, P=P)
        self.L = LaplacianOperator(n_alleles=n_alleles, seq_length=seq_length)
        self.dtype = self.L.dtype
        self.m_k = self.L.lambdas_multiplicity
        self.calc_lambdas()

    def calc_lambdas(self):
        lambdas = []
        for L_lambda_k in self.L.lambdas:
            lambda_k = 1
            for p in range(self.P):
                lambda_k *= L_lambda_k - p * self.alpha
            lambdas.append(lambda_k / self.Pfactorial)
        self.lambdas = np.array(lambdas)

    def _L_minus_p_a_dot(self, v, p=0):
        return self.L.dot(v) - p * self.alpha * v

    def _matvec(self, v):
        dotv = v.copy()
        for p in range(self.P):
            dotv = self._L_minus_p_a_dot(dotv, p)
        return dotv / self.Pfactorial

    def calc_log_det(self):
        return self.m_k[self.P :] * np.log(self.lambdas[self.P :])


class DeltaUOperator(SeqOperator, KronOperator):
    """
    Linear operator that computes the Delta operator for a given set of sites U and a set of sites D with fixed alleles. The operator is defined as the Kronecker product of site Laplacian operators for the sites in U and identity operators for the sites not in U or D, and diagonal operators for the sites in D with fixed alleles.

    Parameters
    ----------
    n_alleles : int
        The number of alleles at each site.
    seq_length : int
         The length of the sequence.
    U : list of int
        The indices of the sites in U.
    D : list of int, optional
        The indices of the sites in D.
    D_alleles : list of list of int, optional
        The alleles for the sites in D.
    """

    symmetric = True

    def __init__(
        self, n_alleles, seq_length, U, U_alleles=None, D=None, D_alleles=None
    ):
        self.U = U
        self.P = len(U)

        # Set up U_alleles
        if U_alleles is None:
            U_alleles = [list(range(n_alleles)) for _ in range(len(U))]
        else:
            check_error(
                len(U) == len(U_alleles),
                msg="U and U_alleles must have the same length",
            )
            for alleles in U_alleles:
                check_error(
                    all(0 <= allele < n_alleles for allele in alleles),
                    msg="Allele indices must be between 0 and n_alleles - 1",
                )
        self.U_alleles = U_alleles

        # Set up D
        if D is None:
            D = []
            D_alleles = []
        else:
            if set(U).intersection(set(D)):
                msg = "U and D must be disjoint sets"
                raise ValueError(msg)

            if D_alleles is None:
                D_alleles = [list(range(n_alleles)) for _ in range(len(D))]
            else:
                check_error(
                    len(D) == len(D_alleles),
                    msg="D and D_alleles must have the same length",
                )
                for alleles in D_alleles:
                    check_error(
                        all(0 <= allele < n_alleles for allele in alleles),
                        msg="Allele indices must be between 0 and n_alleles - 1",
                    )

        self.D = D
        self.D_alleles = D_alleles
        if D_alleles:
            self.D_n_bc = np.prod([len(alleles) for alleles in D_alleles])
        else:
            self.D_n_bc = 1.0
        self.n_D = len(D)

        SeqOperator.__init__(self, n_alleles=n_alleles, seq_length=seq_length)
        KronOperator.__init__(self, self.get_matrices())

        self.n_backgrounds = (
            self.alpha ** (self.seq_length - self.P - self.n_D) * self.D_n_bc
        )
        self.n_mut_combs = np.prod([comb(len(a), 2) for a in self.U_alleles])
        self.n_U_faces = self.n_mut_combs * self.n_backgrounds

    def get_matrices(self):
        C0 = IdentityOperator(self.alpha)
        matrices = []
        for i in range(self.seq_length):
            if i in self.U:
                U_site_idx = self.U.index(i)
                alleles = self.U_alleles[U_site_idx]
                C1 = SiteAlleleLaplacianOperator(self.alpha, alleles)
                matrices.append(C1)
            elif i in self.D:
                D_site_idx = self.D.index(i)
                allele_idxs = self.D_alleles[D_site_idx]
                v = np.zeros(self.alpha)
                v[allele_idxs] = 1
                C2 = DiagonalOperator(v)
                matrices.append(C2)
            else:
                matrices.append(C0)
        return matrices


class DeltaUWeighedSumOperator(DeltaOperator, SymmetricOperator):
    def __init__(self, n_alleles, seq_length, P, a):
        self.ncombs = comb(seq_length, P)
        check_error(a.shape[0] == self.ncombs, msg="Incorrect size of a")
        self.a = a
        DeltaOperator.__init__(
            self, n_alleles=n_alleles, seq_length=seq_length, P=P
        )
        self.Deltap = [
            DeltaUOperator(n_alleles, seq_length, [i])
            for i in range(seq_length)
        ]

    def take_product(self, U, v, temp_products):
        if not U:
            return v
        elif U in temp_products:
            return temp_products[U]
        else:
            prev_u = self.take_product(U[:-1], v, temp_products)
            temp_products[U[:-1]] = prev_u
            u = self.Deltap[U[-1]] @ prev_u
            return u

    def _matvec(self, v):
        u = np.zeros_like(v)
        temp_products = {}
        for a_U, U in zip(self.a, combinations(self.positions, self.P)):
            u += a_U * self.take_product(U, v, temp_products)
        return u


class KrawtchoukOperator(SeqOperator, PolynomialOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length, **params):
        SeqOperator.__init__(self, n_alleles=n_alleles, seq_length=seq_length)
        L = LaplacianOperator(n_alleles=n_alleles, seq_length=seq_length)
        self.L_lambdas = L.lambdas
        self.m_k = L.lambdas_multiplicity
        self.calc_eig_vandermonde_matrix_inverse(numeric=False)
        self.calc_polynomial_coefficients(**params)
        PolynomialOperator.__init__(self, L, self.coeffs)

    def calc_eig_vandermonde_matrix(self):
        self.V = np.vstack([self.L_lambdas**i for i in range(self.lp1)]).T
        self.V_LU = lu_factor(self.V)
        return self.V

    def calc_eig_vandermonde_matrix_inverse(self, numeric=False):
        r"""
        Calculates the coefficients of the polynomial in L that represent
        projection matrices into each of the kth eigenspaces.

        Returns
        -------
        B : array-like of shape (seq_length + 1, seq_length + 1)
            Matrix containing the b_i,k coefficients for power i on rows
            and order k on columns. One can obtain the coefficients for any
            combination of $\\lambda_k$ values by scaling the coefficients
            for each eigenspace by its eigenvalue and adding them up across
            different powers
        """
        if numeric:
            self.calc_eig_vandermonde_matrix()
            self.V_inv = np.linalg.inv(self.V)

        else:
            V_inv = np.zeros((self.lp1, self.lp1))
            idx = np.arange(self.lp1)

            for k in idx:
                k_idx = idx != k
                k_lambdas = self.L_lambdas[k_idx]
                norm_factor = 1 / np.prod(k_lambdas - self.L_lambdas[k])

                for power in idx:
                    p = np.sum(
                        [
                            np.prod(v)
                            for v in combinations(
                                k_lambdas, self.seq_length - power
                            )
                        ]
                    )
                    V_inv[power, k] = norm_factor * (-1) ** (power) * p

            self.V_inv = V_inv

        return self.V_inv

    def calc_w(self, k, d):
        """return value of the Krawtchouk polynomial for k, d"""
        sl, a = self.seq_length, self.alpha
        s = 0
        for q in range(k + 1):
            s += (
                (-1) ** q
                * (a - 1) ** (k - q)
                * comb(d, q)
                * comb(sl - d, k - q)
            )
        return 1 / a**sl * s

    def calc_W_kd_matrix(self):
        """return full matrix l+1 by l+1 Krawtchouk matrix"""
        self.W_kd = np.zeros([self.lp1, self.lp1])
        for k in range(self.lp1):
            for d in range(self.lp1):
                self.W_kd[k, d] = self.calc_w(k, d)


class ProjectionOperator(ConstantDiagSeqOperator, KrawtchoukOperator):
    def __init__(self, n_alleles, seq_length, k=None, lambdas=None):
        KrawtchoukOperator.__init__(
            self,
            n_alleles=n_alleles,
            seq_length=seq_length,
            k=k,
            lambdas=lambdas,
        )
        self._init_dtype()

    def calc_polynomial_coefficients(self, k=None, lambdas=None):
        self.lambdas = self.get_lambdas(lambdas=lambdas, k=k)
        self.coeffs = self.lambdas_to_coeffs(self.lambdas)

    def get_lambdas(self, lambdas=None, k=None):
        msg = 'Only one "k" or "lambdas" can and must be provided'
        check_error((lambdas is None) ^ (k is None), msg=msg)

        if lambdas is None:
            lambdas = np.zeros(self.lp1)
            lambdas[k] = 1.0

        return lambdas

    def lambdas_to_coeffs(self, lambdas, use_lu=False):
        if use_lu:
            coeffs = lu_solve(self.V_LU, lambdas)
        else:
            coeffs = self.V_inv.dot(lambdas)
        return coeffs

    @property
    def d(self):
        if not hasattr(self, "_d"):
            self._d = self.calc_covariance_distance()[0]
        return self._d

    def calc_covariance_distance(self):
        self.calc_W_kd_matrix()
        return self.W_kd.T.dot(self.lambdas)

    def inv(self):
        lambda_inv = np.zeros_like(self.lambdas)
        lambda_inv[self.lambdas != 0] = 1.0 / self.lambdas[self.lambdas != 0]
        return ProjectionOperator(
            self.alpha, self.seq_length, lambdas=lambda_inv
        )

    def calc_log_det(self):
        if np.any(self.lambdas == 0.0):
            return -np.inf
        return np.sum(np.log(self.lambdas) * self.m_k)

    def power(self, b):
        return ProjectionOperator(
            self.alpha, self.seq_length, lambdas=self.lambdas**b
        )

    def matrix_sqrt(self):
        return ProjectionOperator(
            self.alpha, self.seq_length, lambdas=np.sqrt(self.lambdas)
        )

    def transpose(self):
        return self


class ExtendedDeltaPOperator(ProjectionOperator):
    def __init__(self, n_alleles, seq_length, P, lambdas0, **params):
        msg = "Ensure that lambdas0 has size P"
        check_error(lambdas0.shape[0] == P, msg=msg)
        DP = DeltaPOperator(n_alleles, seq_length, P)
        DP.calc_lambdas()
        lambdas = DP.lambdas
        lambdas[:P] = 1 / lambdas0
        super().__init__(
            n_alleles=n_alleles,
            seq_length=seq_length,
            lambdas=lambdas,
            **params,
        )


class CovarianceDistanceOperator(SeqOperator, PolynomialOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length, distance):
        SeqOperator.__init__(self, n_alleles=n_alleles, seq_length=seq_length)
        L = LaplacianOperator(n_alleles=n_alleles, seq_length=seq_length)
        coeffs = self.calc_polynomial_coefficients(distance=distance)
        PolynomialOperator.__init__(self, L, coeffs)

    def calc_L_powers_distance_matrix_inverse(self):
        """Construct entries of powers of L.
        Column: powers of L.
        Row: Hamming distance"""

        sl, a, s = self.seq_length, self.alpha, self.lp1

        # Auxiliary matrices
        C = np.zeros([s, s])
        for i in range(s):
            for j in range(s):
                if i == j:
                    C[i, j] = i * (a - 2)
                if i == j + 1:
                    C[i, j] = i
                if i == j - 1:
                    C[i, j] = (sl - j + 1) * (a - 1)
        D = np.array(np.diag(sl * (a - 1) * np.ones(s), 0))
        B = D - C
        u = np.zeros(s)
        u[0], u[1] = sl * (a - 1), -1

        # Construct L_powers_d column by column
        L_powers_d = np.zeros([s, s])
        L_powers_d[0, 0] = 1
        for j in range(1, s):
            L_powers_d[:, j] = matrix_power(B, j - 1).dot(u)

        self.L_powers_d_inv = np.linalg.inv(L_powers_d)

    def calc_polynomial_coefficients(self, distance):
        self.calc_L_powers_distance_matrix_inverse()
        return self.L_powers_d_inv[:, distance]


class CovarianceSitesOperator(SeqOperator, KronOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length, sites):
        self.sites = sites
        SeqOperator.__init__(self, n_alleles, seq_length)
        KronOperator.__init__(self, self.get_matrices())

    def get_matrices(self):
        C0 = IdentityOperator(self.alpha)
        C1 = np.ones((self.alpha, self.alpha)) - np.eye(self.alpha)
        return [C1 if i in self.sites else C0 for i in range(self.seq_length)]


class DeltaUDOperator(SeqOperator, KronOperator):
    def __init__(
        self,
        n_alleles,
        seq_length,
        U,
        D,
        U_alleles=None,
        D_alleles=None,
    ):
        self.U = U
        self.D = D
        self.k, self.d = len(U), len(D)
        sites = list(range(seq_length))

        if len(set(U).intersection(set(D))) > 0:
            msg = "U and D must be disjoint sets"
            raise ValueError(msg)

        if (
            len(set(sites).intersection(set(D))) > seq_length
            or self.d > seq_length
        ):
            msg = "D must be a subset of the sites"
            raise ValueError(msg)

        if (
            len(set(sites).intersection(set(U))) > seq_length
            or self.k > seq_length
        ):
            msg = "U must be a subset of the sites"
            raise ValueError(msg)

        if U_alleles is not None:
            if len(U_alleles) != self.k:
                msg = "U_alleles must have the same length as U"
                raise ValueError(msg)
            if any(len(a) != 2 for a in U_alleles):
                msg = "Each element of U_alleles must have length 2"
                raise ValueError(msg)

        if D_alleles is not None:
            if len(D_alleles) != self.d:
                msg = "D_alleles must have the same length as D"
                raise ValueError(msg)
            if any(len(a) != 2 for a in D_alleles):
                msg = "Each element of D_alleles must have length 2"
                raise ValueError(msg)

        SeqOperator.__init__(self, n_alleles, seq_length)

        self.U_alleles = U_alleles
        self.D_alleles = D_alleles

        self.n_backgrounds = self.alpha ** (self.seq_length - self.k - self.d)
        self.n_epistatic_coeffs = (
            comb(self.alpha, 2) ** self.k if self.U_alleles is None else 1.0
        )
        if self.D_alleles is None:
            self.n_D = (self.alpha * (self.alpha - 1)) ** self.d
        else:
            self.n_D = 1.0

        self.n_coeffs = self.n_backgrounds * self.n_epistatic_coeffs * self.n_D

        KronOperator.__init__(self, self.get_matrices())

    def get_matrices(self):
        matrices = []
        for site in range(self.seq_length):
            if site in self.U:
                if self.U_alleles is None:
                    m = self.alpha * PaddOperator(self.alpha)
                else:
                    site_idx = self.U.index(site)
                    a1, a2 = self.U_alleles[site_idx]
                    m = np.zeros((self.alpha, self.alpha))
                    m[a1, a1] = 1.0
                    m[a2, a2] = 1.0
                    m[a1, a2] = -1.0
                    m[a2, a1] = -1.0

            elif site in self.D:
                if self.D_alleles is None or not self.D_alleles:
                    m = PonesOperator(self.alpha) - IdentityOperator(self.alpha)
                else:
                    site_idx = self.D.index(site)
                    a1, a2 = self.D_alleles[site_idx]
                    m = np.zeros((self.alpha, self.alpha))
                    m[a1, a2] = 1.0

            else:
                m = IdentityOperator(self.alpha)
            matrices.append(m)
        return matrices


class BackgroundAverageEpistaticCoeffOperator(KronOperator):
    def __init__(
        self, n_alleles, seq_length, U, U_alleles, D=None, D_alleles=None
    ):
        self.U = U
        self.no_U = tuple([i for i in range(seq_length) if i not in self.U])
        self.P = len(U)
        self.U_alleles = U_alleles

        if len(U_alleles) != self.P:
            msg = "U_alleles must have the same length as U"
            raise ValueError(msg)
        for alleles in U_alleles:
            if len(alleles) != 2:
                msg = "Each element of U_alleles must have length 2"
                raise ValueError(msg)

        if (D is None) != (D_alleles is None):
            msg = "D and D_alleles must be provided together or not at all"
            raise ValueError(msg)
        if D is None:
            self.D = []
            self.D_alleles = []
            self.n_D_bc = 1.0
        else:
            D, D_alleles = list(D), list(D_alleles)
            if len(D_alleles) != len(D):
                msg = "D_alleles must have the same length as D"
                raise ValueError(msg)
            if len(set(D).intersection(set(U))) > 0:
                msg = "U and D must be disjoint sets"
                raise ValueError(msg)

            self.D = D
            self.D_alleles = D_alleles
            self.n_D_bc = np.prod([len(alleles) for alleles in self.D_alleles])

        self.alpha = n_alleles
        self.seq_length = seq_length
        KronOperator.__init__(self, self.get_matrices())

    def get_matrices(self):
        matrices = []
        for site in range(self.seq_length):
            if site in self.U:
                idx = self.U.index(site)
                c1, c2 = self.U_alleles[idx]
                m = np.zeros((1, self.alpha))
                m[0, c1] = -1.0
                m[0, c2] = 1.0
            elif site in self.D:
                idx = self.D.index(site)
                alleles = self.D_alleles[idx]
                m = np.zeros((1, self.alpha))
                m[0, alleles] = 1.0 / len(alleles)
            else:
                m = np.ones((1, self.alpha)) / self.alpha
            matrices.append(m)
        return matrices


class VUMutationOperator(KronOperator):
    def __init__(
        self, n_alleles, seq_length, U, U_alleles=None, D=None, D_alleles=None
    ):
        self.U = U
        self.no_U = tuple([i for i in range(seq_length) if i not in self.U])
        self.P = len(U)

        if U_alleles is None:
            U_alleles = [list(range(n_alleles)) for _ in range(self.P)]
        self.U_alleles = U_alleles

        if len(U_alleles) != self.P:
            msg = "U_alleles must have the same length as U"
            raise ValueError(msg)

        if (D is None) != (D_alleles is None):
            msg = "D and D_alleles must be provided together or not at all"
            raise ValueError(msg)

        if D is None:
            self.D = []
            self.D_alleles = []
            self.n_D_bc = 1.0
        else:
            D, D_alleles = list(D), list(D_alleles)
            if len(D_alleles) != len(D):
                msg = "D_alleles must have the same length as D"
                raise ValueError(msg)
            if len(set(D).intersection(set(U))) > 0:
                msg = "U and D must be disjoint sets"
                raise ValueError(msg)

            self.D = D
            self.D_alleles = D_alleles
            self.n_D_bc = np.prod([len(alleles) for alleles in self.D_alleles])
        d = len(self.D)

        self.alpha = n_alleles
        self.seq_length = seq_length
        KronOperator.__init__(self, self.get_matrices())
        self.n_backgrounds = (
            self.alpha ** (seq_length - self.P - d) * self.n_D_bc
        )
        self.n_coeffs_per_bc = np.prod(
            [comb(len(a), 2) for a in self.U_alleles]
        )
        self.n_coeffs = self.n_backgrounds * self.n_coeffs_per_bc

    def get_matrices(self):
        matrices = []
        for site in range(self.seq_length):
            if site in self.U:
                idx = self.U.index(site)
                alleles = self.U_alleles[idx]
                m = SiteAlleleLaplacianOperator(self.alpha, alleles)
            elif site in self.D:
                idx = self.D.index(site)
                alleles = self.D_alleles[idx]
                v = np.zeros((self.alpha, 1))
                v[alleles, 0] = 1.0
                m = v @ v.T / len(alleles)
            else:
                m = PconOperator(self.alpha)
            matrices.append(m)
        return matrices


class VUOperator(ConstantDiagSeqOperator, KronOperator):
    def __init__(self, n_alleles, seq_length, j):
        self.j = j
        self.no_U = tuple([i for i in range(seq_length) if i not in self.j])
        self.k = len(j)

        ConstantDiagSeqOperator.__init__(
            self, n_alleles=n_alleles, seq_length=seq_length
        )
        self.repeats = self.alpha ** (self.seq_length - self.k)

        KronOperator.__init__(self, self.get_matrices(j))


class VUBasisOperator(VUOperator):
    def get_matrices(self, j):
        site_L = self.alpha * np.eye(self.alpha) - np.ones(
            (self.alpha, self.alpha)
        )
        b = [np.full((self.alpha, 1), 1 / np.sqrt(self.alpha)), orth(site_L)]
        return [b[int(i in j)] for i in range(self.seq_length)]


class VUProjectionOperator(VUOperator):
    symmetric = True

    def get_matrices(self, j):
        self.W0 = PconOperator(self.alpha)
        self.W1 = PaddOperator(self.alpha)
        W = [self.W0, self.W1]
        return [W[int(i in j)] for i in range(self.seq_length)]

    def dot_square_norm(self, v):
        axis = tuple([p for p in range(self.seq_length) if p not in self.j])
        u = self.contract_v(v)
        if axis:
            u = u.mean(axis=axis)

        if self.k == 0:
            sqnorm = self.repeats * u**2
        else:
            A = KronOperator([self.W1] * self.k)
            sqnorm = self.repeats * np.sum((A @ u.flatten()) ** 2)
        return sqnorm

    def _matvec(self, v):
        t = self.contract_v(v)
        u = np.zeros_like(t)
        t = np.mean(t, axis=self.no_U, keepdims=True)
        for i in self.j:
            t -= np.mean(t, axis=i, keepdims=True)
        u += t
        return self.expand_v(u)


class VUProjectionWeightedSumOperator(SeqOperator, SymmetricOperator):
    def __init__(self, n_alleles, seq_length, lambdas=None):
        super().__init__(n_alleles=n_alleles, seq_length=seq_length)
        self.n_V_U = 2**seq_length
        self.Us = np.array(list(product([False, True], repeat=self.seq_length)))
        self.m_U = self.Us.sum(axis=1)
        self.set_lambdas(lambdas)
        self.W0 = PconOperator(self.alpha)
        self.W1 = PaddOperator(self.alpha)
        self.v_shape = [n_alleles] * seq_length

    def set_lambdas(self, lambdas):
        if lambdas is not None:
            check_error(
                lambdas.shape[0] == self.n_V_U, msg="Incorrect size of lambdas"
            )
            check_error(
                np.all(lambdas >= 0),
                msg=f"lambdas must be non-negative: {lambdas}",
            )
            self.lambdas = lambdas

    def calc_V_U_product(self, v, sites, sites_included):
        if not sites:
            return v
        elif np.all([self.cached_U[s] == sites_included[s] for s in sites]):
            return self.cached_matvecs[sites[-1]]
        else:
            site = sites[-1]
            site_included = sites_included[-1]
            v_prev = self.calc_V_U_product(v, sites[:-1], sites_included[:-1])

            if self.cached_means[site] is None:
                mean = np.mean(v_prev, axis=site, keepdims=True)
                self.cached_means[site] = mean
            else:
                mean = self.cached_means[site]

            if site_included:
                u = v_prev - mean
            else:
                u = mean
            u = np.moveaxis(u, site, 0)
            self.n_products += 1

            self.cached_matvecs[site] = u
            self.cached_U[site] = site_included
            for i in range(site + 1, self.seq_length):
                self.cached_U[i] = None
                self.cached_matvecs[i] = None
                self.cached_means[i] = None

            return u

    def _matvec(self, v):
        if self.lambdas is None:
            msg = "lambdas must be defined for computing matrix-vector products"
            raise ValueError(msg)

        self.cached_matvecs = [None] * self.seq_length
        self.cached_U = [None] * self.seq_length
        self.cached_means = [None] * self.seq_length
        self.n_products = 0
        check_error(
            v.shape[0] == self.shape[1],
            msg="Incorrect dimensions of matrices and `v`",
        )
        v = v.reshape(self.v_shape)
        sites = list(range(self.seq_length))
        u = np.zeros_like(v)
        for U, lambda_U in zip(self.Us, self.lambdas):
            v_U = self.calc_V_U_product(v, sites, U)
            u += lambda_U * v_U
        return u.transpose().flatten()

    def inv(self):
        return VUProjectionWeightedSumOperator(
            self.alpha, self.seq_length, lambdas=1.0 / self.lambdas
        )

    def matrix_sqrt(self):
        lambdas = np.sqrt(self.lambdas)
        return VUProjectionWeightedSumOperator(
            self.alpha, self.seq_length, lambdas=lambdas
        )


class ConnectednessProjectionOperator(ConstantDiagSeqOperator, KronOperator):
    symmetric = True

    def __init__(self, n_alleles, seq_length, mu):
        ConstantDiagSeqOperator.__init__(
            self, n_alleles=n_alleles, seq_length=seq_length
        )
        self.log_mu_to_log_lambda_U = ConnectednessToVUTransform(
            n_alleles, seq_length
        )
        self.set_mu(mu)
        KronOperator.__init__(self, self.get_matrices())

    def get_matrices(self):
        return [
            PconPaddWeightedSumOperator(self.alpha, self.mu[0], mu_i)
            for mu_i in self.mu[1:]
        ]

    def get_mu(self):
        return self.mu

    def get_decay_factors(self):
        decay_factors = []
        for m in self.matrices:
            m = m @ np.eye(self.alpha)
            decay_factors.append(1 - m[0, 1] / m[0, 0])
        return np.array(decay_factors)

    def check_mu(self, mu, ignore_bound=False):
        msg = "mu vector size must be equal to sequence length + 1"
        check_error(mu.shape[0] == self.seq_length + 1, msg=msg)

        checked = mu >= 0
        msg = "mu must be non-negative"
        if not ignore_bound:
            checked = checked & (mu < 1)
            msg = "mu must be between 0 and 1"
        check_error(np.all(checked), msg=msg)

    def set_mu(self, mu, ignore_bound=True):
        self.mu = (
            np.full(self.seq_length, mu)
            if isinstance(mu, float)
            else np.array(mu)
        )
        self.check_mu(self.mu, ignore_bound=ignore_bound)
        self.d = np.prod([1 + (self.alpha - 1) * r for r in self.mu]) / self.n
        self.lambdas = np.exp(
            self.log_mu_to_log_lambda_U(np.log(self.mu), return_grad=False)
        )

    def inv(self):
        return ConnectednessProjectionOperator(
            self.alpha, self.seq_length, mu=1.0 / self.mu
        )

    def matrix_sqrt(self):
        return ConnectednessProjectionOperator(
            self.alpha, self.seq_length, mu=np.sqrt(self.mu)
        )


class EigenBasisOperator(StackedOperator):
    def __init__(self, n_alleles, seq_length, k):
        positions = np.arange(seq_length)
        self.k = k
        self.n_alleles = n_alleles
        self.seq_length = seq_length
        As = [
            VUBasisOperator(n_alleles, seq_length, j)
            for j in combinations(positions, k)
        ]
        super().__init__(linops=As, axis=1)


class DeltaKernelBasisOperator(StackedOperator):
    def __init__(self, n_alleles, seq_length, P):
        self.P = P
        self.n_alleles = n_alleles
        self.seq_length = seq_length
        As = [EigenBasisOperator(n_alleles, seq_length, k) for k in range(P)]
        self.m_k = [A.shape[1] for A in As]
        self.rank = np.sum(self.m_k)
        super().__init__(linops=As, axis=1)


class DeltaKernelRegularizerOperator(ExtendedLinearOperator):
    def __init__(self, basis, lambdas_inv):
        s = basis.shape[0]
        msg = (
            "Basis size ({}) is different from number of provided lambdas ({})"
        )
        msg = msg.format(basis.P, lambdas_inv.shape[0])
        check_error(basis.P == lambdas_inv.shape[0], msg)
        self.shape = (s, s)
        self.B = basis
        self.D = self.set_regularizer(lambdas_inv)

    def set_regularizer(self, lambdas_inv):
        reg = []
        for k, lda in enumerate(lambdas_inv):
            reg += [lda] * int(self.B.m_k[k])
        return DiagonalOperator(np.array(reg))

    def _matvec(self, v):
        return self.B @ self.D @ self.B.transpose() @ v

    def calc_loss_grad_hess_b(self, b):
        Wb = self.D @ b
        loss = np.dot(b, Wb)
        grad = 2 * Wb
        hess = self.D
        return (loss, grad, hess)

    def calc_loss_grad_hess_phi(self, phi):
        D = self.B @ self.D @ self.B.transpose()
        Wb = D @ phi
        loss = np.dot(phi, Wb)
        grad = 2 * Wb
        hess = D
        return (loss, grad, hess)


class KernelOperator(SubMatrixOperator):
    symmetric = True

    def __init__(self, linop, x1=None, x2=None):
        super().__init__(linop, x1, x2)
        self._init_dtype()

    def _get_diag(self):
        msg = "mu need to be set to get diagonal"
        check_error(hasattr(self, "mu"), msg=msg)
        if hasattr(self, "n_obs"):
            return self.P.d + self.y_var
        else:
            return np.full(self.P.d, self.n)

    def _calc_trace(self):
        msg = "mu need to be set to calculate trace"
        check_error(hasattr(self.P, "mu"), msg=msg)
        if hasattr(self, "n_obs"):
            return self.n_obs * self.P.d + np.sum(self.y_var)
        else:
            return self.n * self.P.d


class Kernel:
    def compute(self, x1=None, x2=None, D=None):
        K = KernelOperator(self, x1, x2)
        if D is not None:
            K = K + D
        return K


class VarianceComponentKernel(ProjectionOperator, Kernel):
    def set_params(self, params):
        self.set_lambdas(lambdas=np.exp(params))

    def get_params(self):
        return np.log(self.get_lambdas())


class VUKernel(VUProjectionWeightedSumOperator, Kernel):
    def set_params(self, params):
        self.set_lambdas(lambdas=np.exp(params))

    def get_params(self):
        return np.log(self.get_lambdas())


class ConnectednessKernel(ConnectednessProjectionOperator, Kernel):
    symmetric = True

    def set_params(self, params):
        self.set_mu(np.exp(params))

    def get_params(self):
        return np.log(self.get_mu())


class MultivariateGaussian:
    def __init__(self, mu, Sigma):
        msg = "The size of the mean should match the covariance matrix"
        check_error(mu.shape[0] == Sigma.shape[0], msg=msg)
        self.mu = mu
        self.Sigma = Sigma
        self.n = mu.shape[0]

    def get_cholesky(self):
        if not hasattr(self, "L"):
            self.L = self.Sigma.cholesky()
        return self.L

    def logp(self, x):
        # This implementation only works when Sigma is a KronOperator
        n = x.shape[0]
        logp = -0.5 * n * np.log(2 * np.pi)

        if hasattr(self.Sigma, "cholesky"):
            L = self.get_cholesky()
            L_inv = KronTriangularInverseOperator(L)
            z = L_inv @ (x - self.mu)
            logp -= 0.5 * np.sum(np.square(z)) + L.logdet()
        else:
            msg = "Only covariance matrices with cholesky method are available"
            raise NotImplementedError(msg)
        return logp

    def sample(self, n_samples):
        L = self.get_cholesky()
        x = L @ np.random.normal(size=(self.n, n_samples))
        return x


def get_diag(A, progress=False):
    s = min(A.shape)
    d = []

    idxs = range(s)
    if progress:
        idxs = tqdm(idxs)

    for i in idxs:
        v = np.zeros(s)
        v[i] = 1.0
        d.append(np.dot(v, A @ v))
    return np.array(d)
