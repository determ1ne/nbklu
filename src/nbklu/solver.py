"""Python interface for KLU sparse direct solves.

This module wraps the low-level ``nbklu._ext`` bindings with a stateful solver API.
It follows the KLU workflow from the SuiteSparse KLU user guide:

1. ``analyze`` or ``analyze_given`` (symbolic analysis of sparsity pattern)
2. ``factor`` (numeric LU factorization)
3. ``solve`` / ``tsolve`` (solve one or many right-hand sides)
4. Optional diagnostics: ``flops``, ``rgrowth``, ``condest``, ``rcond``
5. Optional ``refactor`` for repeated solves with the same pattern
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
from numpy.typing import NDArray

from . import _ext as raw


class KLUException(Exception):
    """Base exception for KLU solver API errors."""

    pass


class KLUSingularException(KLUException):
    """Raised when KLU reports a singular matrix and strict mode is enabled."""

    def __init__(self) -> None:
        super().__init__("Matrix is singular")


class KLUOutOfMemoryException(KLUException):
    """Raised when KLU reports allocation failure."""

    def __init__(self) -> None:
        super().__init__("Out of memory")


class KLUInvalidOperationException(KLUException):
    """Raised when inputs or solver state are invalid for an operation."""

    def __init__(self) -> None:
        super().__init__("Invalid operation")


class KLUTooLargeException(KLUException):
    """Raised when KLU reports integer overflow / size overflow."""

    def __init__(self) -> None:
        super().__init__("Overflow error")


class KLUUnknownException(KLUException):
    """Raised for unknown status codes returned by KLU."""

    pass


@dataclass(frozen=True)
class _Fns:
    analyze: Any
    analyze_given: Any
    factor: Any
    refactor: Any
    solve: Any
    tsolve: Any
    sort: Any
    flops: Any
    rgrowth: Any
    condest: Any
    rcond: Any
    scale: Any


class _SolverBase:
    common: Any
    symbolic: Any | None
    numeric: Any | None

    def __init__(self, singular_as_error: bool = False) -> None:
        """Create a solver instance and initialize KLU defaults."""
        self.common = self._common_ctor()
        self.common.defaults()
        self.symbolic = None
        self.numeric = None
        self.singular_as_error = singular_as_error
        self.n = -1
        self.Ap = None
        self.Ai = None

    def _raise_if_error(self) -> None:
        status = self.common.status
        if status == raw.KLU_OK:
            return

        if status == raw.KLU_SINGULAR:
            if self.singular_as_error:
                raise KLUSingularException()
            warnings.warn("KLU: Matrix is singular")
            return
        if status == raw.KLU_OUT_OF_MEMORY:
            raise KLUOutOfMemoryException()
        if status == raw.KLU_INVALID:
            raise KLUInvalidOperationException()
        if status == raw.KLU_TOO_LARGE:
            raise KLUTooLargeException()
        raise KLUUnknownException(f"Unknown KLU status {status}")

    def _coerce_index(self, x: NDArray[Any]) -> NDArray[Any]:
        arr = np.asarray(x, dtype=self._index_dtype)
        if arr.ndim != 1:
            raise KLUException("Index arrays must be 1-dimensional")
        return np.ascontiguousarray(arr)

    def _coerce_values(self, x: NDArray[Any]) -> NDArray[Any]:
        arr = np.asarray(x)
        if self._complex:
            if arr.dtype == np.complex128:
                return np.ascontiguousarray(arr)
            if arr.dtype != np.float64:
                arr = arr.astype(np.float64, copy=False)
            return np.ascontiguousarray(arr)
        arr = np.asarray(arr, dtype=np.float64)
        return np.ascontiguousarray(arr)

    def _coerce_rhs(self, b: NDArray[Any]) -> tuple[NDArray[Any], int, int]:
        arr = self._coerce_values(b)
        if arr.ndim == 1:
            nrhs = 1
            n = arr.shape[0]
            return arr, n, nrhs
        if arr.ndim == 2:
            nrhs, n = arr.shape
            return arr, n, nrhs
        raise KLUException("B must be 1D or 2D")

    def _free_numeric(self) -> None:
        if self.numeric is not None:
            self.numeric.free(self.common)
            self.numeric = None

    def _free_symbolic(self) -> None:
        if self.symbolic is not None:
            self.symbolic.free(self.common)
            self.symbolic = None

    def analyze(self, n: int, Ap: NDArray[Any], Ai: NDArray[Any]) -> None:
        """Run symbolic analysis on a CSC pattern.

        Parameters
        ----------
        n
            Matrix dimension for an ``n x n`` system.
        Ap, Ai
            CSC column pointer and row index arrays.

        Notes
        -----
        Ordering behavior is controlled by ``self.common.ordering``:
        ``0`` AMD, ``1`` COLAMD, ``2`` natural/user permutations, ``3`` user callback.
        """
        self._free_numeric()
        self._free_symbolic()
        self.n = int(n)
        self.Ap = self._coerce_index(Ap)
        self.Ai = self._coerce_index(Ai)
        self.symbolic = self._fns.analyze(self.n, self.Ap, self.Ai, self.common)
        self._raise_if_error()

    def analyze_given(
        self,
        n: int,
        Ap: NDArray[Any],
        Ai: NDArray[Any],
        Puser: NDArray[Any] | None = None,
        Quser: NDArray[Any] | None = None,
    ) -> None:
        """Run symbolic analysis using user-provided permutations.

        ``Puser`` and ``Quser`` are optional length-``n`` permutations.
        ``None`` uses natural ordering for that side.
        """
        self._free_numeric()
        self._free_symbolic()
        self.n = int(n)
        self.Ap = self._coerce_index(Ap)
        self.Ai = self._coerce_index(Ai)
        p = None if Puser is None else self._coerce_index(Puser)
        q = None if Quser is None else self._coerce_index(Quser)
        self.symbolic = self._fns.analyze_given(
            self.n, self.Ap, self.Ai, p, q, self.common
        )
        self._raise_if_error()

    def factor(self, Ax: NDArray[Any]) -> None:
        """Compute numeric LU factors for current pattern.

        ``Ax`` must match the nonzero pattern passed to ``analyze``.
        """
        if self.symbolic is None or self.Ap is None or self.Ai is None:
            raise KLUException("Symbolic factorization not performed")
        self._free_numeric()
        ax = self._coerce_values(Ax)
        self.numeric = self._fns.factor(self.Ap, self.Ai, ax, self.symbolic, self.common)
        self._raise_if_error()

    def refactor(self, Ax: NDArray[Any]) -> None:
        """Refactor with the same sparsity pattern and pivot order.

        This is typically faster than ``factor`` and avoids new allocations,
        but can be less numerically robust than a fresh factorization.
        """
        if self.symbolic is None or self.numeric is None:
            raise KLUException("Numeric factorization not performed")
        if self.Ap is None or self.Ai is None:
            raise KLUException("Pattern is not initialized")
        ax = self._coerce_values(Ax)
        self._fns.refactor(self.Ap, self.Ai, ax, self.symbolic, self.numeric, self.common)
        self._raise_if_error()

    def solve_(self, B: NDArray[Any]) -> NDArray[Any]:
        """In-place solve of ``A x = b`` using existing factors.

        ``B`` can be shape ``(n,)`` or ``(nrhs, n)`` (row-major RHS batch).
        """
        if self.symbolic is None or self.numeric is None:
            raise KLUException("Numeric factorization not performed")
        rhs, n, nrhs = self._coerce_rhs(B)
        if n != self.n:
            raise KLUException("Matrix dimension mismatch")
        self._fns.solve(self.symbolic, self.numeric, self.n, nrhs, rhs, self.common)
        self._raise_if_error()
        return rhs

    def solve(self, B: NDArray[Any]) -> NDArray[Any]:
        """Solve ``A x = b`` and return a copied result."""
        return self.solve_(np.array(B, copy=True))

    def tsolve_(self, B: NDArray[Any], conj_solve: int = 0) -> NDArray[Any]:
        """In-place solve of ``A.T x = b`` or ``A.H x = b``.

        For complex solvers:
        - ``conj_solve=0`` solves transpose system ``A.T x = b``
        - nonzero ``conj_solve`` solves conjugate-transpose system ``A.H x = b``
        """
        if self.symbolic is None or self.numeric is None:
            raise KLUException("Numeric factorization not performed")
        rhs, n, nrhs = self._coerce_rhs(B)
        if n != self.n:
            raise KLUException("Matrix dimension mismatch")
        if self._complex:
            self._fns.tsolve(
                self.symbolic,
                self.numeric,
                self.n,
                nrhs,
                rhs,
                int(conj_solve),
                self.common,
            )
        else:
            self._fns.tsolve(self.symbolic, self.numeric, self.n, nrhs, rhs, self.common)
        self._raise_if_error()
        return rhs

    def tsolve(self, B: NDArray[Any], conj_solve: int = 0) -> NDArray[Any]:
        """Transpose/conjugate-transpose solve on a copied RHS."""
        return self.tsolve_(np.array(B, copy=True), conj_solve=conj_solve)

    def sort(self) -> int:
        """Sort row indices inside extracted L/U columns.

        Mostly useful before ``extract`` or for slightly faster repeated solves.
        """
        ret = self._fns.sort(self.symbolic, self.numeric, self.common)
        self._raise_if_error()
        return int(ret)

    def flops(self) -> float:
        """Return factorization flop count from ``common.flops``."""
        self._fns.flops(self.symbolic, self.numeric, self.common)
        self._raise_if_error()
        return float(self.common.flops)

    def rgrowth(self, Ax: NDArray[Any]) -> float:
        """Return reciprocal pivot growth estimate for current factors."""
        if self.Ap is None or self.Ai is None:
            raise KLUException("Pattern is not initialized")
        ax = self._coerce_values(Ax)
        self._fns.rgrowth(self.Ap, self.Ai, ax, self.symbolic, self.numeric, self.common)
        self._raise_if_error()
        return float(self.common.rgrowth)

    def condest(self, Ax: NDArray[Any]) -> float:
        """Estimate 1-norm condition number using KLU's ``condest`` routine."""
        if self.Ap is None:
            raise KLUException("Pattern is not initialized")
        ax = self._coerce_values(Ax)
        self._fns.condest(self.Ap, ax, self.symbolic, self.numeric, self.common)
        self._raise_if_error()
        return float(self.common.condest)

    def rcond(self) -> float:
        """Return cheap reciprocal condition estimate from U diagonal ratios."""
        self._fns.rcond(self.symbolic, self.numeric, self.common)
        self._raise_if_error()
        return float(self.common.rcond)

    def scale(
        self,
        scale: int,
        Ax: NDArray[Any],
        Rs: NDArray[np.float64] | None = None,
        W: NDArray[Any] | None = None,
    ) -> NDArray[np.float64]:
        """Compute row scaling factors and optionally validate sparse structure.

        Parameters
        ----------
        scale
            ``<0`` skip checks/scaling logic, ``0`` no scaling, ``1`` row-abs-sum,
            ``2`` row-abs-max.
        Ax
            CSC nonzero values for current pattern.
        Rs
            Optional output array (length ``n``) for row scaling factors.
        W
            Optional integer workspace (length ``n``); if omitted, duplicate-entry
            checks are skipped.
        """
        if self.Ap is None or self.Ai is None:
            raise KLUException("Pattern is not initialized")
        ax = self._coerce_values(Ax)
        rs = np.zeros(self.n, dtype=np.float64) if Rs is None else np.asarray(Rs, np.float64)
        rs = np.ascontiguousarray(rs)
        w = None if W is None else np.ascontiguousarray(np.asarray(W, self._index_dtype))
        self._fns.scale(scale, self.n, self.Ap, self.Ai, ax, rs, w, self.common)
        self._raise_if_error()
        return rs

    def extract(self) -> dict[str, NDArray[Any]]:
        """Extract ``L``, ``U``, off-diagonal ``F``, permutations and scaling.

        Returns arrays analogous to KLU's ``klu_extract`` / ``klu_z_extract``.
        """
        if self.symbolic is None or self.numeric is None:
            raise KLUException("Numeric factorization not performed")
        n = int(self.n)
        lnz = int(self.numeric.lnz)
        unz = int(self.numeric.unz)
        nzoff = int(self.numeric.nzoff)

        idx = self._index_dtype
        Lp = np.empty(n + 1, dtype=idx)
        Li = np.empty(lnz, dtype=idx)
        Up = np.empty(n + 1, dtype=idx)
        Ui = np.empty(unz, dtype=idx)
        Fp = np.empty(n + 1, dtype=idx)
        Fi = np.empty(nzoff, dtype=idx)
        P = np.empty(n, dtype=idx)
        Q = np.empty(n, dtype=idx)
        R = np.empty(int(self.symbolic.nblocks) + 1, dtype=idx)
        Rs = np.empty(n, dtype=np.float64)

        if self._complex:
            Lx = np.empty(lnz, dtype=np.float64)
            Lz = np.empty(lnz, dtype=np.float64)
            Ux = np.empty(unz, dtype=np.float64)
            Uz = np.empty(unz, dtype=np.float64)
            Fx = np.empty(nzoff, dtype=np.float64)
            Fz = np.empty(nzoff, dtype=np.float64)
            self._extract_fn(
                self.numeric,
                self.symbolic,
                Lp,
                Li,
                Lx,
                Lz,
                Up,
                Ui,
                Ux,
                Uz,
                Fp,
                Fi,
                Fx,
                Fz,
                P,
                Q,
                Rs,
                R,
                self.common,
            )
            self._raise_if_error()
            return {
                "Lp": Lp,
                "Li": Li,
                "Lx": Lx + 1j * Lz,
                "Up": Up,
                "Ui": Ui,
                "Ux": Ux + 1j * Uz,
                "Fp": Fp,
                "Fi": Fi,
                "Fx": Fx + 1j * Fz,
                "P": P,
                "Q": Q,
                "Rs": Rs,
                "R": R,
            }

        Lx = np.empty(lnz, dtype=np.float64)
        Ux = np.empty(unz, dtype=np.float64)
        Fx = np.empty(nzoff, dtype=np.float64)
        self._extract_fn(
            self.numeric,
            self.symbolic,
            Lp,
            Li,
            Lx,
            Up,
            Ui,
            Ux,
            Fp,
            Fi,
            Fx,
            P,
            Q,
            Rs,
            R,
            self.common,
        )
        self._raise_if_error()
        return {
            "Lp": Lp,
            "Li": Li,
            "Lx": Lx,
            "Up": Up,
            "Ui": Ui,
            "Ux": Ux,
            "Fp": Fp,
            "Fi": Fi,
            "Fx": Fx,
            "P": P,
            "Q": Q,
            "Rs": Rs,
            "R": R,
        }

    def close(self) -> None:
        """Free numeric and symbolic objects held by this solver."""
        self._free_numeric()
        self._free_symbolic()

    def __enter__(self) -> "_SolverBase":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class KLUSolver32Real(_SolverBase):
    """KLU solver for real-valued systems with 32-bit CSC indices."""
    _index_dtype = np.int32
    _complex = False
    _common_ctor = raw.Common
    _fns = _Fns(
        analyze=raw.analyze,
        analyze_given=raw.analyze_given,
        factor=raw.factor,
        refactor=raw.refactor,
        solve=raw.solve,
        tsolve=raw.tsolve,
        sort=raw.sort,
        flops=raw.flops,
        rgrowth=raw.rgrowth,
        condest=raw.condest,
        rcond=raw.rcond,
        scale=raw.scale,
    )
    _extract_fn = staticmethod(raw.extract)


class KLUSolver32Complex(_SolverBase):
    """KLU solver for complex-valued systems with 32-bit CSC indices."""
    _index_dtype = np.int32
    _complex = True
    _common_ctor = raw.Common
    _fns = _Fns(
        analyze=raw.analyze,
        analyze_given=raw.analyze_given,
        factor=raw.z_factor,
        refactor=raw.z_refactor,
        solve=raw.z_solve,
        tsolve=raw.z_tsolve,
        sort=raw.z_sort,
        flops=raw.z_flops,
        rgrowth=raw.z_rgrowth,
        condest=raw.z_condest,
        rcond=raw.z_rcond,
        scale=raw.z_scale,
    )
    _extract_fn = staticmethod(raw.z_extract)


class KLUSolver64Real(_SolverBase):
    """KLU solver for real-valued systems with 64-bit CSC indices."""
    _index_dtype = np.int64
    _complex = False
    _common_ctor = raw.LCommon
    _fns = _Fns(
        analyze=raw.l_analyze,
        analyze_given=raw.l_analyze_given,
        factor=raw.l_factor,
        refactor=raw.l_refactor,
        solve=raw.l_solve,
        tsolve=raw.l_tsolve,
        sort=raw.l_sort,
        flops=raw.l_flops,
        rgrowth=raw.l_rgrowth,
        condest=raw.l_condest,
        rcond=raw.l_rcond,
        scale=raw.l_scale,
    )
    _extract_fn = staticmethod(raw.l_extract)


class KLUSolver64Complex(_SolverBase):
    """KLU solver for complex-valued systems with 64-bit CSC indices."""
    _index_dtype = np.int64
    _complex = True
    _common_ctor = raw.LCommon
    _fns = _Fns(
        analyze=raw.l_analyze,
        analyze_given=raw.l_analyze_given,
        factor=raw.zl_factor,
        refactor=raw.zl_refactor,
        solve=raw.zl_solve,
        tsolve=raw.zl_tsolve,
        sort=raw.zl_sort,
        flops=raw.zl_flops,
        rgrowth=raw.zl_rgrowth,
        condest=raw.zl_condest,
        rcond=raw.zl_rcond,
        scale=raw.zl_scale,
    )
    _extract_fn = staticmethod(raw.zl_extract)


def KLUSolver(
    *,
    index_bits: int = 32,
    complex_values: bool = False,
    singular_as_error: bool = False,
) -> _SolverBase:
    """Factory for KLU solver variants.

    Parameters
    ----------
    index_bits
        ``32`` for ``int32`` CSC indices, ``64`` for ``int64`` CSC indices.
    complex_values
        Select real or complex KLU function family.
    singular_as_error
        If true, raise ``KLUSingularException`` on singular systems. Otherwise
        singular status emits a warning.
    """
    if index_bits not in (32, 64):
        raise KLUException("index_bits must be 32 or 64")
    if index_bits == 32 and not complex_values:
        return KLUSolver32Real(singular_as_error=singular_as_error)
    if index_bits == 32 and complex_values:
        return KLUSolver32Complex(singular_as_error=singular_as_error)
    if index_bits == 64 and not complex_values:
        return KLUSolver64Real(singular_as_error=singular_as_error)
    return KLUSolver64Complex(singular_as_error=singular_as_error)
