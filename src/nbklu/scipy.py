"""Optional SciPy-compatible API for KLU solvers.

This module provides wrappers that mirror common ``scipy.sparse.linalg`` entry
points (`spsolve`, `factorized`, `splu`) while dispatching to ``nbklu.KLUSolver``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import warnings

import numpy as np
from numpy.typing import NDArray

from .solver import KLUSolver


def _require_scipy_sparse() -> Any:
    try:
        import scipy.sparse as sps
    except ImportError as exc:
        raise ImportError(
            "SciPy support is optional. Install with `pip install nbklu[scipy]` "
            "or `pip install scipy`."
        ) from exc
    return sps


def _to_csc(A: Any, *, copy: bool = False) -> Any:
    sps = _require_scipy_sparse()
    if not sps.issparse(A):
        raise TypeError("A must be a scipy.sparse matrix/array")
    csc = A.tocsc(copy=copy)
    if csc.shape[0] != csc.shape[1]:
        raise ValueError("A must be square")
    return csc


def _infer_index_bits(csc: Any) -> int:
    if csc.indices.dtype == np.int64 or csc.indptr.dtype == np.int64:
        return 64
    return 32


def _choose_solver(csc: Any, b: Any, *, index_bits: int | None, singular_as_error: bool):
    bits = _infer_index_bits(csc) if index_bits is None else index_bits
    complex_values = np.iscomplexobj(csc.data) or np.iscomplexobj(b)
    return KLUSolver(
        index_bits=bits,
        complex_values=complex_values,
        singular_as_error=singular_as_error,
    )


def _solve_like_scipy(solver: Any, b: NDArray[Any], *, trans: str = "N") -> NDArray[Any]:
    rhs = np.asarray(b)
    if rhs.ndim == 1:
        if trans == "N":
            return solver.solve(rhs)
        if trans == "T":
            return solver.tsolve(rhs, conj_solve=0)
        if trans == "H":
            return solver.tsolve(rhs, conj_solve=1)
        raise ValueError("trans must be one of 'N', 'T', 'H'")

    if rhs.ndim != 2:
        raise ValueError("b must be 1D or 2D")

    # scipy.sparse.linalg uses (n, nrhs); internal solver uses (nrhs, n)
    rhs_internal = np.ascontiguousarray(rhs.T)
    if trans == "N":
        out = solver.solve(rhs_internal)
    elif trans == "T":
        out = solver.tsolve(rhs_internal, conj_solve=0)
    elif trans == "H":
        out = solver.tsolve(rhs_internal, conj_solve=1)
    else:
        raise ValueError("trans must be one of 'N', 'T', 'H'")
    return np.ascontiguousarray(out.T)


@dataclass
class KLUFactorization:
    """Reusable KLU factorization returned by :func:`splu`."""

    solver: Any
    shape: tuple[int, int]
    nnz: int
    dtype: np.dtype[Any]

    def solve(self, b: NDArray[Any], trans: str = "N") -> NDArray[Any]:
        """Solve with cached factors.

        Parameters
        ----------
        b
            Right-hand side, shape ``(n,)`` or ``(n, nrhs)``.
        trans
            ``"N"`` for ``A x = b``, ``"T"`` for ``A.T x = b``, ``"H"`` for
            ``A.H x = b`` (complex only).
        """
        return _solve_like_scipy(self.solver, b, trans=trans)

    def __call__(self, b: NDArray[Any]) -> NDArray[Any]:
        return self.solve(b)


# scipy.sparse.linalg-compatible convenience

def splu(
    A: Any,
    permc_spec: str | None = None,
    diag_pivot_thresh: float | None = None,
    options: dict[str, Any] | None = None,
    *,
    index_bits: int | None = None,
    singular_as_error: bool = False,
) -> KLUFactorization:
    """Factor a sparse square matrix and return a reusable solver object.

    Parameters follow SciPy's ``splu`` shape where practical. Compatibility-only
    arguments (`permc_spec`, `diag_pivot_thresh`, `options`) are currently
    accepted but not applied directly; use ``solver.common`` options on the
    returned object for KLU-specific tuning.
    """
    if permc_spec is not None:
        warnings.warn(
            "permc_spec is accepted for compatibility but currently ignored; "
            "ordering is controlled via solver.common.ordering."
        )
    if diag_pivot_thresh is not None:
        warnings.warn(
            "diag_pivot_thresh is accepted for compatibility but currently ignored; "
            "pivoting is controlled by solver.common.tol."
        )
    if options:
        warnings.warn("options is accepted for compatibility but currently ignored.")

    csc = _to_csc(A, copy=False)
    solver = _choose_solver(
        csc, csc.data, index_bits=index_bits, singular_as_error=singular_as_error
    )
    solver.analyze(csc.shape[0], csc.indptr, csc.indices)
    solver.factor(csc.data)
    return KLUFactorization(
        solver=solver, shape=csc.shape, nnz=int(csc.nnz), dtype=np.dtype(csc.dtype)
    )


def factorized(
    A: Any,
    *,
    index_bits: int | None = None,
    singular_as_error: bool = False,
) -> Callable[[NDArray[Any]], NDArray[Any]]:
    """Return a callable that solves with a cached KLU factorization."""
    fac = splu(
        A,
        index_bits=index_bits,
        singular_as_error=singular_as_error,
    )
    return fac.__call__


def spsolve(
    A: Any,
    b: NDArray[Any],
    permc_spec: str | None = None,
    use_umfpack: bool | None = None,
    *,
    index_bits: int | None = None,
    singular_as_error: bool = False,
) -> NDArray[Any]:
    """Solve a sparse linear system ``A x = b`` with KLU.

    Accepts SciPy sparse matrices/arrays and RHS vectors/matrices compatible
    with ``scipy.sparse.linalg.spsolve`` conventions.
    """
    if use_umfpack is not None:
        warnings.warn("use_umfpack is accepted for compatibility but ignored.")
    fac = splu(
        A,
        permc_spec=permc_spec,
        index_bits=index_bits,
        singular_as_error=singular_as_error,
    )
    return fac.solve(b, trans="N")


def analyze_factor(
    A: Any,
    *,
    index_bits: int | None = None,
    singular_as_error: bool = False,
) -> KLUFactorization:
    """Alias for :func:`splu`."""
    return splu(A, index_bits=index_bits, singular_as_error=singular_as_error)


__all__ = [
    "KLUFactorization",
    "splu",
    "factorized",
    "spsolve",
    "analyze_factor",
]
