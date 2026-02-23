from typing import overload

import numpy
from numpy.typing import NDArray


class Common:
    def __init__(self) -> None: ...
    def defaults(self) -> int: ...
    tol: float
    memgrow: float
    initmem_amd: float
    initmem: float
    maxwork: float
    btf: int
    ordering: int
    scale: int
    halt_if_singular: int
    status: int
    nrealloc: int
    structural_rank: int
    numerical_rank: int
    singular_col: int
    noffdiag: int
    flops: float
    rcond: float
    condest: float
    rgrowth: float
    work: float
    memusage: int
    mempeak: int


class LCommon:
    def __init__(self) -> None: ...
    def defaults(self) -> int: ...
    tol: float
    memgrow: float
    initmem_amd: float
    initmem: float
    maxwork: float
    btf: int
    ordering: int
    scale: int
    halt_if_singular: int
    status: int
    nrealloc: int
    structural_rank: int
    numerical_rank: int
    singular_col: int
    noffdiag: int
    flops: float
    rcond: float
    condest: float
    rgrowth: float
    work: float
    memusage: int
    mempeak: int


class Symbolic:
    def free(self, common: Common, /) -> int: ...
    symmetry: float
    est_flops: float
    lnz: float
    unz: float
    n: int
    nz: int
    nzoff: int
    nblocks: int
    maxblock: int
    ordering: int
    do_btf: int
    structural_rank: int


class LSymbolic:
    def free(self, common: LCommon, /) -> int: ...
    symmetry: float
    est_flops: float
    lnz: float
    unz: float
    n: int
    nz: int
    nzoff: int
    nblocks: int
    maxblock: int
    ordering: int
    do_btf: int
    structural_rank: int


class Numeric:
    def free(self, common: Common, /) -> int: ...
    n: int
    nblocks: int
    lnz: int
    unz: int
    max_lnz_block: int
    max_unz_block: int
    nzoff: int


class LNumeric:
    def free(self, common: LCommon, /) -> int: ...
    n: int
    nblocks: int
    lnz: int
    unz: int
    max_lnz_block: int
    max_unz_block: int
    nzoff: int


KLU_OK: int
KLU_SINGULAR: int
KLU_OUT_OF_MEMORY: int
KLU_INVALID: int
KLU_TOO_LARGE: int


def analyze(n: int, Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], common: Common) -> Symbolic: ...
def l_analyze(n: int, Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], common: LCommon) -> LSymbolic: ...
def analyze_given(
    n: int,
    Ap: NDArray[numpy.int32],
    Ai: NDArray[numpy.int32],
    Puser: NDArray[numpy.int32] | None,
    Quser: NDArray[numpy.int32] | None,
    common: Common,
) -> Symbolic: ...
def l_analyze_given(
    n: int,
    Ap: NDArray[numpy.int64],
    Ai: NDArray[numpy.int64],
    Puser: NDArray[numpy.int64] | None,
    Quser: NDArray[numpy.int64] | None,
    common: LCommon,
) -> LSymbolic: ...

def factor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, common: Common
) -> Numeric: ...
@overload
def z_factor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, common: Common
) -> Numeric: ...
@overload
def z_factor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.complex128], symbolic: Symbolic, common: Common
) -> Numeric: ...
def l_factor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, common: LCommon
) -> LNumeric: ...
@overload
def zl_factor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, common: LCommon
) -> LNumeric: ...
@overload
def zl_factor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.complex128], symbolic: LSymbolic, common: LCommon
) -> LNumeric: ...

def solve(symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: Common) -> int: ...
@overload
def z_solve(symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: Common) -> int: ...
@overload
def z_solve(symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.complex128], common: Common) -> int: ...
def l_solve(symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: LCommon) -> int: ...
@overload
def zl_solve(symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: LCommon) -> int: ...
@overload
def zl_solve(symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.complex128], common: LCommon) -> int: ...

def tsolve(symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: Common) -> int: ...
@overload
def z_tsolve(
    symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], conj_solve: int, common: Common
) -> int: ...
@overload
def z_tsolve(
    symbolic: Symbolic, numeric: Numeric, ldim: int, nrhs: int, B: NDArray[numpy.complex128], conj_solve: int, common: Common
) -> int: ...
def l_tsolve(symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], common: LCommon) -> int: ...
@overload
def zl_tsolve(
    symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.float64], conj_solve: int, common: LCommon
) -> int: ...
@overload
def zl_tsolve(
    symbolic: LSymbolic, numeric: LNumeric, ldim: int, nrhs: int, B: NDArray[numpy.complex128], conj_solve: int, common: LCommon
) -> int: ...

def refactor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_refactor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_refactor(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.complex128], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
def l_refactor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_refactor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_refactor(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.complex128], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...

def free_symbolic(symbolic: Symbolic, common: Common) -> int: ...
def l_free_symbolic(symbolic: LSymbolic, common: LCommon) -> int: ...
def free_numeric(numeric: Numeric, common: Common) -> int: ...
def z_free_numeric(numeric: Numeric, common: Common) -> int: ...
def l_free_numeric(numeric: LNumeric, common: LCommon) -> int: ...
def zl_free_numeric(numeric: LNumeric, common: LCommon) -> int: ...

def sort(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def z_sort(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def l_sort(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...
def zl_sort(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...

def flops(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def z_flops(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def l_flops(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...
def zl_flops(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...

@overload
def rgrowth(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_rgrowth(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_rgrowth(
    Ap: NDArray[numpy.int32], Ai: NDArray[numpy.int32], Ax: NDArray[numpy.complex128], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def l_rgrowth(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_rgrowth(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_rgrowth(
    Ap: NDArray[numpy.int64], Ai: NDArray[numpy.int64], Ax: NDArray[numpy.complex128], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...

@overload
def condest(
    Ap: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_condest(
    Ap: NDArray[numpy.int32], Ax: NDArray[numpy.float64], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def z_condest(
    Ap: NDArray[numpy.int32], Ax: NDArray[numpy.complex128], symbolic: Symbolic, numeric: Numeric, common: Common
) -> int: ...
@overload
def l_condest(
    Ap: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_condest(
    Ap: NDArray[numpy.int64], Ax: NDArray[numpy.float64], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...
@overload
def zl_condest(
    Ap: NDArray[numpy.int64], Ax: NDArray[numpy.complex128], symbolic: LSymbolic, numeric: LNumeric, common: LCommon
) -> int: ...

def rcond(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def z_rcond(symbolic: Symbolic, numeric: Numeric, common: Common) -> int: ...
def l_rcond(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...
def zl_rcond(symbolic: LSymbolic, numeric: LNumeric, common: LCommon) -> int: ...

def scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int32],
    Ai: NDArray[numpy.int32],
    Ax: NDArray[numpy.float64],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int32] | None,
    common: Common,
) -> int: ...
@overload
def z_scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int32],
    Ai: NDArray[numpy.int32],
    Ax: NDArray[numpy.float64],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int32] | None,
    common: Common,
) -> int: ...
@overload
def z_scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int32],
    Ai: NDArray[numpy.int32],
    Ax: NDArray[numpy.complex128],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int32] | None,
    common: Common,
) -> int: ...

def l_scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int64],
    Ai: NDArray[numpy.int64],
    Ax: NDArray[numpy.float64],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int64] | None,
    common: LCommon,
) -> int: ...
@overload
def zl_scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int64],
    Ai: NDArray[numpy.int64],
    Ax: NDArray[numpy.float64],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int64] | None,
    common: LCommon,
) -> int: ...
@overload
def zl_scale(
    scale: int,
    n: int,
    Ap: NDArray[numpy.int64],
    Ai: NDArray[numpy.int64],
    Ax: NDArray[numpy.complex128],
    Rs: NDArray[numpy.float64],
    W: NDArray[numpy.int64] | None,
    common: LCommon,
) -> int: ...

def extract(
    numeric: Numeric,
    symbolic: Symbolic,
    Lp: NDArray[numpy.int32],
    Li: NDArray[numpy.int32],
    Lx: NDArray[numpy.float64],
    Up: NDArray[numpy.int32],
    Ui: NDArray[numpy.int32],
    Ux: NDArray[numpy.float64],
    Fp: NDArray[numpy.int32],
    Fi: NDArray[numpy.int32],
    Fx: NDArray[numpy.float64],
    P: NDArray[numpy.int32],
    Q: NDArray[numpy.int32],
    Rs: NDArray[numpy.float64],
    R: NDArray[numpy.int32],
    common: Common,
) -> int: ...

def z_extract(
    numeric: Numeric,
    symbolic: Symbolic,
    Lp: NDArray[numpy.int32],
    Li: NDArray[numpy.int32],
    Lx: NDArray[numpy.float64],
    Lz: NDArray[numpy.float64],
    Up: NDArray[numpy.int32],
    Ui: NDArray[numpy.int32],
    Ux: NDArray[numpy.float64],
    Uz: NDArray[numpy.float64],
    Fp: NDArray[numpy.int32],
    Fi: NDArray[numpy.int32],
    Fx: NDArray[numpy.float64],
    Fz: NDArray[numpy.float64],
    P: NDArray[numpy.int32],
    Q: NDArray[numpy.int32],
    Rs: NDArray[numpy.float64],
    R: NDArray[numpy.int32],
    common: Common,
) -> int: ...

def l_extract(
    numeric: LNumeric,
    symbolic: LSymbolic,
    Lp: NDArray[numpy.int64],
    Li: NDArray[numpy.int64],
    Lx: NDArray[numpy.float64],
    Up: NDArray[numpy.int64],
    Ui: NDArray[numpy.int64],
    Ux: NDArray[numpy.float64],
    Fp: NDArray[numpy.int64],
    Fi: NDArray[numpy.int64],
    Fx: NDArray[numpy.float64],
    P: NDArray[numpy.int64],
    Q: NDArray[numpy.int64],
    Rs: NDArray[numpy.float64],
    R: NDArray[numpy.int64],
    common: LCommon,
) -> int: ...

def zl_extract(
    numeric: LNumeric,
    symbolic: LSymbolic,
    Lp: NDArray[numpy.int64],
    Li: NDArray[numpy.int64],
    Lx: NDArray[numpy.float64],
    Lz: NDArray[numpy.float64],
    Up: NDArray[numpy.int64],
    Ui: NDArray[numpy.int64],
    Ux: NDArray[numpy.float64],
    Uz: NDArray[numpy.float64],
    Fp: NDArray[numpy.int64],
    Fi: NDArray[numpy.int64],
    Fx: NDArray[numpy.float64],
    Fz: NDArray[numpy.float64],
    P: NDArray[numpy.int64],
    Q: NDArray[numpy.int64],
    Rs: NDArray[numpy.float64],
    R: NDArray[numpy.int64],
    common: LCommon,
) -> int: ...

def version() -> tuple[int, int, int]: ...
