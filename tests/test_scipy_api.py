import numpy as np
import pytest

sps = pytest.importorskip("scipy.sparse")

from nbklu.scipy import factorized, splu, spsolve


def _sample_matrix():
    n = 5
    Ap = np.array([0, 2, 5, 9, 10, 12], dtype=np.int32)
    Ai = np.array([0, 1, 0, 2, 4, 1, 2, 3, 4, 2, 1, 4], dtype=np.int32)
    Ax = np.array([2.0, 3.0, 3.0, -1.0, 4.0, 4.0, -3.0, 1.0, 2.0, 2.0, 6.0, 1.0], dtype=np.float64)
    A = sps.csc_matrix((Ax, Ai, Ap), shape=(n, n))
    return A


def test_spsolve_matches_numpy_vector():
    A = _sample_matrix()
    b = np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.float64)
    x = spsolve(A, b)
    expected = np.linalg.solve(A.toarray(), b)
    assert np.allclose(x, expected)


def test_spsolve_matches_numpy_matrix_rhs():
    A = _sample_matrix()
    b = np.stack([
        np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.float64),
        np.array([16.0, 90.0, -6.0, 6.0, 38.0], dtype=np.float64),
    ], axis=1)
    x = spsolve(A, b)
    expected = np.linalg.solve(A.toarray(), b)
    assert np.allclose(x, expected)


def test_factorized_callable():
    A = _sample_matrix()
    solve = factorized(A)
    b = np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.float64)
    x = solve(b)
    expected = np.linalg.solve(A.toarray(), b)
    assert np.allclose(x, expected)


def test_splu_transpose_solve():
    A = _sample_matrix()
    lu = splu(A)
    b = np.array([8.0, 45.0, -3.0, 3.0, 19.0], dtype=np.float64)
    x_t = lu.solve(b, trans="T")
    expected = np.linalg.solve(A.toarray().T, b)
    assert np.allclose(x_t, expected)
