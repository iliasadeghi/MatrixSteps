"""Eigenvalue / eigenvector tests, checked against SymPy's eigenvals(), eigenvects(),
charpoly() and is_diagonalizable()."""

import random

import numpy as np
import pytest
import sympy as sp
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.solvers.eigen import LAM, solve_eigen
from matrixsteps.solvers.row_reduction import row_reduce
from matrixsteps.steps import SolverError

R = sp.Rational

MATRICES = {
    "1x1": [[5]],
    "2x2 distinct": [[2, 1], [1, 2]],
    "2x2 irrational": [[1, 2], [3, 4]],
    "2x2 complex": [[1, -2], [1, 3]],
    "2x2 rotation": [[0, -1], [1, 0]],
    "2x2 defective": [[1, 1], [0, 1]],
    "2x2 zero": [[0, 0], [0, 0]],
    "2x2 identity": [[1, 0], [0, 1]],
    "2x2 singular": [[1, 2], [2, 4]],
    "2x2 fractions": [[R(1, 2), R(1, 3)], [R(1, 4), 1]],
    "3x3 repeated diagonalizable": [[4, -1, 6], [2, 1, 6], [2, -1, 8]],
    "3x3 triangular defective": [[2, 0, 0], [1, 2, 0], [0, 0, 3]],
    "3x3 distinct": [[2, 0, 0], [1, 3, 0], [4, 5, 6]],
    "3x3 cyclic (complex)": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    "3x3 symmetric": [[2, -1, 0], [-1, 2, -1], [0, -1, 2]],
    "3x3 all ones plus 2I": [[3, 1, 1], [1, 3, 1], [1, 1, 3]],
    "3x3 singular irrational": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    "4x4 block": [[2, 1, 0, 0], [1, 2, 0, 0], [0, 0, 3, 1], [0, 0, 0, 3]],
    "4x4 diagonal": [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]],
    "5x5": [[1, 2, 3, 4, 5], [0, 1, 0, 0, 1], [1, 0, 1, 0, 0], [0, 0, 0, 1, 1], [2, 0, 0, 0, 1]],
}


def eig_data(name):
    A = sp.Matrix(MATRICES[name])
    return A, solve_eigen(A)


def parse(s):
    return sp.sympify(s)


@pytest.mark.parametrize("name", MATRICES)
def test_eigenvalues_match_sympy(name):
    A, res = eig_data(name)
    ours = {}
    for e in res.result.data["eigenvalues"]:
        ours[sp.nsimplify(parse(e["value"]))] = e["algebraic_multiplicity"]
    theirs = A.eigenvals()
    assert len(ours) == len(theirs)
    for v, m in theirs.items():
        match = [w for w in ours if sp.simplify(w - v) == 0]
        assert len(match) == 1, (v, ours)
        assert ours[match[0]] == m


@pytest.mark.parametrize("name", MATRICES)
def test_eigenvectors_satisfy_Av_eq_lambda_v(name):
    A, res = eig_data(name)
    for e in res.result.data["eigenvalues"]:
        lam = parse(e["value"])
        for v in e["eigenvectors"]:
            v = sp.Matrix([parse(x) for x in v])
            assert v != sp.zeros(A.rows, 1)
            assert sp.simplify(A * v - lam * v) == sp.zeros(A.rows, 1)


@pytest.mark.parametrize("name", MATRICES)
def test_eigenspace_dimension_matches_sympy(name):
    A, res = eig_data(name)
    theirs = A.eigenvects()
    for e in res.result.data["eigenvalues"]:
        lam = parse(e["value"])
        (dim,) = [len(vs) for v, _, vs in theirs if sp.simplify(v - lam) == 0]
        assert e["geometric_multiplicity"] == dim
        vecs = sp.Matrix.hstack(*[sp.Matrix([parse(x) for x in v]) for v in e["eigenvectors"]])
        assert vecs.rank(simplify=True) == dim  # the basis vectors are independent


@pytest.mark.parametrize("name", MATRICES)
def test_diagonalizable_matches_sympy(name):
    A, res = eig_data(name)
    assert res.result.data["diagonalizable"] == A.is_diagonalizable()


@pytest.mark.parametrize("name", MATRICES)
def test_characteristic_polynomial(name):
    A, res = eig_data(name)
    # The polynomial is stored with λ; map it to the solver's symbol.
    p = sp.sympify(res.result.data["characteristic_polynomial"], locals={"λ": LAM})
    # det(A − λI) = (−1)^n · charpoly(λ), where SymPy's charpoly is det(λI − A).
    expected = (-1) ** A.rows * A.charpoly(LAM).as_expr()
    assert sp.expand(p - expected) == 0


def test_exact_cases_are_exact():
    for name in MATRICES:
        _, res = eig_data(name)
        assert not any(e["approximate"] for e in res.result.data["eigenvalues"]), name


# Characteristic polynomials with an irreducible cubic/quintic factor: decimal eigenvalues.
# Checked numerically against NumPy (SymPy's exact cubic-formula answers are too slow to use).
APPROX = {
    "3x3 irreducible cubic": [[1, 2, 3], [4, 5, 6], [7, 8, 10]],
    "3x3 cubic, one real root": [[0, 0, 2], [1, 0, 0], [0, 1, 0]],
    "4x4 cubic factor": [[2, 0, 0, 0], [0, 1, 2, 3], [0, 4, 5, 6], [0, 7, 8, 10]],
    "5x5 quintic": [[1, 2, 3, 4, 5], [2, 3, 4, 5, 1], [3, 4, 5, 1, 2], [0, 1, 0, 1, 0], [1, 0, 0, 0, 7]],
}


@pytest.mark.parametrize("name", APPROX)
def test_decimal_eigenvalues_against_numpy(name):
    A = sp.Matrix(APPROX[name])
    res = solve_eigen(A)
    data = res.result.data["eigenvalues"]
    assert any(e["approximate"] for e in data)
    ours = [complex(sp.N(parse(e["value"]))) for e in data for _ in range(e["algebraic_multiplicity"])]
    key = lambda z: (round(z.real, 6), round(z.imag, 6))  # noqa: E731
    theirs = np.linalg.eigvals(np.array(A.tolist(), dtype=float))
    assert np.allclose(sorted(ours, key=key), sorted(theirs, key=key), atol=1e-8)
    An = np.array(A.tolist(), dtype=float)
    for e in data:
        lam = complex(sp.N(parse(e["value"])))
        for v in e["eigenvectors"]:
            v = np.array([complex(sp.N(parse(x))) for x in v])
            assert np.linalg.norm(An @ v - lam * v) < 1e-3 * max(1, abs(lam)) * np.linalg.norm(v)
    assert "≈" in res.result.summary


def test_complex_flag_and_conjugates():
    _, res = eig_data("2x2 complex")
    data = res.result.data
    assert data["complex"] is True
    assert sorted(e["value"] for e in data["eigenvalues"]) == ["2 + I", "2 - I"]
    quad = [s for s in res.steps if s.title == "Solve the quadratic factor"]
    assert quad and "negative" in quad[0].description


def test_irrational_uses_quadratic_formula():
    _, res = eig_data("2x2 irrational")
    assert any(s.title == "Solve the quadratic factor" for s in res.steps)
    assert any("√(33)" in s.title for s in res.steps)


def test_2x2_shortcut_mentioned():
    _, res = eig_data("2x2 distinct")
    assert "trace A = 4 and det A = 3" in res.steps[2].description
    assert res.steps[2].latex.endswith(r"= \lambda^{2} - 4 \lambda + 3")


def test_3x3_uses_cofactor_expansion():
    _, res = eig_data("3x3 symmetric")
    assert any(s.title.startswith("Choose to expand along") for s in res.steps)
    assert any(s.title.startswith("Cofactor C") for s in res.steps)


def test_triangular_shortcut():
    _, res = eig_data("3x3 distinct")
    assert res.steps[2].title == "A − λI is triangular"


def test_simple_eigenvectors_are_nice():
    """Integer eigenvectors, as a student would write them (README example)."""
    _, res = eig_data("2x2 distinct")
    vecs = {e["value"]: e["eigenvectors"] for e in res.result.data["eigenvalues"]}
    assert vecs == {"1": [["-1", "1"]], "3": [["1", "1"]]}


def test_fractions_cleared_in_eigenvectors():
    _, res = eig_data("3x3 symmetric")
    for e in res.result.data["eigenvalues"]:
        for v in e["eigenvectors"]:
            assert all("/" not in x or "sqrt" in x for x in v)


def test_defective_explained():
    _, res = eig_data("2x2 defective")
    assert not res.result.data["diagonalizable"]
    assert any("not diagonalizable" in s.description for s in res.steps)


def test_every_reduction_step_keeps_the_eigenspace():
    """Each row operation on A − λI keeps the same null space (same RREF)."""
    for name in ("2x2 irrational", "2x2 complex", "3x3 repeated diagonalizable"):
        A, res = eig_data(name)
        for k, e in enumerate(res.result.data["eigenvalues"]):
            lam = parse(e["value"])
            target = (A - lam * sp.eye(A.rows)).rref(simplify=True)[0].applyfunc(sp.simplify)
            mats = [s.matrix for s in res.steps if s.title.startswith(f"λ{k + 1} = ") and s.matrix]
            assert mats, "expected the row reduction of A − λI to be shown"
            for m in mats:
                M = sp.Matrix([[parse(x) for x in row] for row in m])
                assert M.rref(simplify=True)[0].applyfunc(sp.simplify) == target


def test_random_integer_matrices_against_numpy():
    rng = random.Random(2)
    for _ in range(15):
        n = rng.randint(2, 3)
        A = sp.Matrix(n, n, lambda i, j: rng.randint(-4, 4))
        res = solve_eigen(A)
        ours = [complex(sp.N(parse(e["value"]))) for e in res.result.data["eigenvalues"]
                for _ in range(e["algebraic_multiplicity"])]
        ours = sorted(ours, key=lambda z: (round(z.real, 6), round(z.imag, 6)))
        theirs = sorted(np.linalg.eigvals(np.array(A.tolist(), dtype=float)),
                        key=lambda z: (round(z.real, 6), round(z.imag, 6)))
        assert np.allclose(ours, theirs, atol=1e-6)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (1, 2)])
def test_non_square_rejected(shape):
    with pytest.raises(SolverError, match="only defined for square matrices"):
        solve_eigen(sp.zeros(*shape))


def test_row_reduction_still_handles_radicals():
    """The shared row reducer must recognise exact zeros in radical entries."""
    s = sp.sqrt(3)
    M = sp.Matrix([[1 + s, 2], [1, 1 - s]]) * 1  # det = (1+√3)(1−√3) − 2 = −4
    assert row_reduce(M, "rref").result.data["rank"] == 2
    N = sp.Matrix([[1 + s, 2], [1, (s - 1) / 1]])  # rows proportional: det = 3 − 1 − 2 = 0
    assert row_reduce(N, "rref").result.data["rank"] == 1


client = TestClient(app)


def test_api_eigen():
    r = client.post("/api/solve", json={"operation": "eigen", "matrix": [["0", "-1"], ["1", "0"]]})
    assert r.status_code == 200
    data = r.json()
    assert data["result"]["kind"] == "eigen"
    assert data["result"]["data"]["complex"] is True


def test_api_eigen_non_square():
    r = client.post("/api/solve", json={"operation": "eigen", "matrix": [["1", "2"]]})
    assert r.status_code == 400
    assert "square" in r.json()["error"]
