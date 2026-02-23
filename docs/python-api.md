# Python API Guide

`nbklu` exposes two Python-facing interfaces:

- `nbklu.KLUSolver*`: default solver classes over NumPy arrays
- `nbklu.scipy`: optional SciPy-compatible convenience API

This page documents behavior and parameter semantics used by the Python API.
Semantics follow SuiteSparse KLU as described in `tmp/KLU_UserGuide.tex`.

## Default Solver API (`nbklu.solver`)

### Solver selection

- `KLUSolver(index_bits=32|64, complex_values=False|True, singular_as_error=False)`
- Typed classes:
  - `KLUSolver32Real`
  - `KLUSolver32Complex`
  - `KLUSolver64Real`
  - `KLUSolver64Complex`

Choose `index_bits` to match CSC index arrays (`Ap`, `Ai`) and `complex_values`
to match `Ax`/`B` value type.

### Workflow

1. `analyze(n, Ap, Ai)` or `analyze_given(n, Ap, Ai, Puser=None, Quser=None)`
2. `factor(Ax)` for numeric LU
3. `solve(B)` or `tsolve(B, conj_solve=...)`
4. Optionally `refactor(Ax_new)` for same sparsity pattern
5. Optionally diagnostics/extraction methods

### Matrix and RHS conventions

- Matrix input is CSC split arrays:
  - `Ap`: column pointers, length `n + 1`
  - `Ai`: row indices, length `Ap[n]`
  - `Ax`: values, length `Ap[n]`
- `solve`/`tsolve`:
  - vector RHS: shape `(n,)`
  - multi-RHS: shape `(nrhs, n)` (row-major batch)

### Configuration via `solver.common`

Important KLU controls from the user guide:

- `tol`: partial pivoting tolerance (default `0.001`)
- `ordering`: `0=AMD`, `1=COLAMD`, `2=user permutations/natural`, `3=user function`
- `scale`: `<0` skip checks, `0` no scaling, `1` row absolute-sum, `2` row absolute-max
- `btf`: enable block triangular form preprocessing
- `maxwork`: BTF work limit scaling factor

Common status/diagnostics are also reported on `solver.common`, including
`status`, `flops`, `rcond`, `condest`, and `rgrowth`.

### Methods and meaning

- `factor(Ax)`: LU factorization for current symbolic pattern
- `refactor(Ax)`: faster factor update with same pattern/pivot order
- `solve(B)`: solve `A x = b`
- `tsolve(B, conj_solve=0|1)`: solve `A.T x = b` or `A.H x = b`
- `sort()`: sort row indices in factors (often useful before `extract`)
- `flops()`: populate and return factorization flop count
- `rgrowth(Ax)`: reciprocal pivot growth estimate
- `condest(Ax)`: 1-norm condition estimate (Hager/Higham-Tisseur style)
- `rcond()`: cheap reciprocal condition estimate
- `scale(scale, Ax, Rs=None, W=None)`: compute row scaling/check validity
- `extract()`: return `L/U/F`, permutations, and scaling arrays

## Optional SciPy API (`nbklu.scipy`)

Install optional dependency:

```bash
pip install "nbklu[scipy]"
```

Exposed functions:

- `spsolve(A, b, ...)`
- `factorized(A, ...)`
- `splu(A, ...)`
- `analyze_factor(A, ...)` (alias to `splu`)

Behavior:

- Accepts SciPy sparse matrix/array inputs and converts to CSC
- Infers `index_bits` from SciPy index dtype unless explicitly provided
- Infers complex mode from matrix or RHS dtype
- Supports `trans="N"|"T"|"H"` on `KLUFactorization.solve`
- For matrix RHS, accepts SciPy convention `(n, nrhs)` and maps internally

Compatibility notes:

- `permc_spec`, `diag_pivot_thresh`, `options`, and `use_umfpack` are accepted
  for SciPy API compatibility; unsupported knobs are currently ignored with
  warnings.
