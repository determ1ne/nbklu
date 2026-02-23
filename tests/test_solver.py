import numpy as np

import nbklu
import nbklu._ext as raw


def _sample_csc_i32() -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    n = 5
    Ap = np.array([0, 2, 5, 9, 10, 12], dtype=np.int32)
    Ai = np.array([0, 1, 0, 2, 4, 1, 2, 3, 4, 2, 1, 4], dtype=np.int32)
    Ax = np.array([2.0, 3.0, 3.0, -1.0, 4.0, 4.0, -3.0, 1.0, 2.0, 2.0, 6.0, 1.0], dtype=np.float64)
    return n, Ap, Ai, Ax


def _csc_to_dense(n: int, Ap: np.ndarray, Ai: np.ndarray, Ax: np.ndarray) -> np.ndarray:
    a = np.zeros((n, n), dtype=Ax.dtype)
    for j in range(n):
        start = Ap[j]
        end = Ap[j + 1]
        rows = Ai[start:end]
        a[rows, j] = Ax[start:end]
    return a


def test_version_and_status_constants() -> None:
    version = raw.version()
    assert isinstance(version, tuple)
    assert len(version) == 3
    assert raw.KLU_OK == 0


def test_solver32_real_matches_numpy() -> None:
    n, Ap, Ai, Ax = _sample_csc_i32()
    b = np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.float64)

    solver = nbklu.KLUSolver32Real()
    solver.analyze(n, Ap, Ai)
    solver.factor(Ax)
    x = solver.solve(b)

    a = _csc_to_dense(n, Ap, Ai, Ax)
    expected = np.linalg.solve(a, b)
    assert np.allclose(x, expected)


def test_solver64_complex_matches_numpy() -> None:
    n, Ap32, Ai32, Ax64 = _sample_csc_i32()
    Ap = Ap32.astype(np.int64)
    Ai = Ai32.astype(np.int64)
    Ax = Ax64.astype(np.complex128) * (1 + 0.1j)
    b = np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.complex128)

    solver = nbklu.KLUSolver64Complex()
    solver.analyze(n, Ap, Ai)
    solver.factor(Ax)
    x = solver.solve(b)

    a = _csc_to_dense(n, Ap, Ai, Ax)
    expected = np.linalg.solve(a, b)
    assert np.allclose(x, expected)


def test_factory_returns_expected_variants() -> None:
    assert isinstance(nbklu.KLUSolver(index_bits=32, complex_values=False), nbklu.KLUSolver32Real)
    assert isinstance(nbklu.KLUSolver(index_bits=32, complex_values=True), nbklu.KLUSolver32Complex)
    assert isinstance(nbklu.KLUSolver(index_bits=64, complex_values=False), nbklu.KLUSolver64Real)
    assert isinstance(nbklu.KLUSolver(index_bits=64, complex_values=True), nbklu.KLUSolver64Complex)
