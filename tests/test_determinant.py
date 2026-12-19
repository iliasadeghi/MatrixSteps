"""Determinant tests. Every answer is checked against SymPy's Matrix.det()."""

import random

import numpy as np
import pytest
import sympy as sp
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.solvers.determinant import solve_determinant
from matrixsteps.steps import SolverError

R = sp.Rational

MATRICES = {
    "1x1": [[7]],
    "1x1 zero": [[0]],
    "2x2": [[3, 8], [4, 6]],
    "2x2 negative entries": [[-2, 3], [-5, -4]],
    "2x2 singular": [[2, 4], [1, 2]],
    "2x2 fractions": [[R(1, 2), R(1, 3)], [R(1, 4), R(1, 5)]],
    "3x3 no zeros": [[2, -1, 3], [1, 4, 5], [6, 2, 1]],
    "3x3 zeros in a column": [[1, 0, 2], [3, 0, 4], [5, 6, 7]],
    "3x3 zeros in a row": [[1, 5, 0], [2, 4, -1], [0, -2, 0]],
    "3x3 singular": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    "3x3 zero row": [[1, 2, 3], [0, 0, 0], [4, 5, 6]],
    "3x3 identity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "3x3 fractions": [[R(1, 2), 1, 0], [R(2, 3), R(-1, 4), 2], [1, 1, 1]],
    "4x4 needs swap": [[0, 1, 2, -1], [1, 0, 3, 2], [2, -1, 0, 1], [1, 1, 1, 1]],
    "4x4 singular": [[1, 2, 3, 4], [2, 4, 6, 8], [0, 1, 0, 1], [3, 1, 4, 1]],
    "4x4 zero column": [[0, 1, 2, 3], [0, 4, 5, 6], [0, 7, 8, 9], [0, 1, 1, 1]],
    "4x4 triangular": [[2, 1, 1, 1], [0, 3, 1, 1], [0, 0, -1, 1], [0, 0, 0, 5]],
    "5x5": [[2, -1, 0, 3, 1], [1, 4, -2, 0, 5], [3, 3, -2, 3, 6], [0, 1, 1, 1, 1], [7, -2, 5, 0, 2]],
    "5x5 two swaps": [[0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 2, 0], [0, 0, 0, 0, 3]],
}


@pytest.mark.parametrize("name", MATRICES)
def test_matches_sympy(name):
    M = sp.Matrix(MATRICES[name])
    res = solve_determinant(M)
    assert sp.Rational(res.result.data["determinant"]) == M.det()
    assert res.result.data["singular"] == (M.det() == 0)
    assert res.result.kind == ("singular" if M.det() == 0 else "value")


@pytest.mark.parametrize("n, method", [(1, "single entry"), (2, "2×2 formula"),
                                       (3, "cofactor expansion"), (4, "row reduction"),
                                       (5, "row reduction")])
def test_method_by_size(n, method):
    res = solve_determinant(sp.eye(n))
    assert res.result.data["method"] == method


def test_random_matrices_against_sympy_and_numpy():
    rng = random.Random(1)
    for _ in range(60):
        n = rng.randint(1, 5)
        M = sp.Matrix(n, n, lambda i, j: rng.choice([0, 0, rng.randint(-6, 6)]))
        res = solve_determinant(M)
        ours = sp.Rational(res.result.data["determinant"])
        assert ours == M.det()
        assert np.isclose(float(ours), np.linalg.det(np.array(M.tolist(), dtype=float)))


def test_2x2_shows_ad_minus_bc():
    res = solve_determinant(sp.Matrix([[3, 8], [4, 6]]))
    work = res.steps[1].latex
    assert r"\left(3\right)\left(6\right) - \left(8\right)\left(4\right)" in work
    assert work.endswith("= 18 - 32 = -14")


def test_2x2_negative_product_gets_parentheses():
    # 1*1 - (2)(-3) = 1 - (-6) = 7
    res = solve_determinant(sp.Matrix([[1, 2], [-3, 1]]))
    assert res.steps[1].latex.endswith(r"= 1 - \left(-6\right) = 7")


def test_3x3_expands_along_line_with_most_zeros():
    res = solve_determinant(sp.Matrix(MATRICES["3x3 zeros in a column"]))
    assert res.steps[1].title == "Choose to expand along column 2"
    cofactor_steps = [s for s in res.steps if s.title.startswith("Cofactor C")]
    assert [s.title for s in cofactor_steps] == ["Cofactor C32"]  # only the nonzero entry


def test_3x3_no_zeros_uses_row_1_and_three_cofactors():
    res = solve_determinant(sp.Matrix(MATRICES["3x3 no zeros"]))
    assert res.steps[1].title == "Choose to expand along row 1"
    assert [s.title for s in res.steps if s.title.startswith("Cofactor")] == \
        ["Cofactor C11", "Cofactor C12", "Cofactor C13"]


def test_3x3_cofactor_values_are_correct():
    M = sp.Matrix(MATRICES["3x3 no zeros"])
    res = solve_determinant(M)
    for s in res.steps:
        if s.title.startswith("Cofactor C"):
            i, j = int(s.title[-2]) - 1, int(s.title[-1]) - 1
            assert s.latex.endswith(f"= {sp.latex(M.cofactor(i, j))}" + r"\end{gathered}")


def test_3x3_zero_row_gives_zero():
    res = solve_determinant(sp.Matrix(MATRICES["3x3 zero row"]))
    assert res.steps[1].title == "Choose to expand along row 2"
    assert res.result.data["determinant"] == "0"


def test_row_reduction_tracks_swaps():
    res = solve_determinant(sp.Matrix(MATRICES["4x4 needs swap"]))
    swap_steps = [s for s in res.steps if s.operation_latex and "leftrightarrow" in s.operation_latex]
    assert swap_steps, "expected a row swap"
    assert "changes the sign" in swap_steps[0].description
    assert "-" in res.steps[-1].latex.split("=")[1]  # the (-1) factor is written out


def test_row_reduction_steps_keep_the_determinant():
    """After each recorded step, ±det(step matrix) must equal det(A)."""
    M = sp.Matrix(MATRICES["5x5"])
    res = solve_determinant(M)
    sign = 1
    for s in res.steps[1:]:
        if s.operation_latex and "leftrightarrow" in s.operation_latex:
            sign = -sign
        if s.matrix and s.operation_latex:
            assert sign * sp.Matrix([[sp.Rational(v) for v in r] for r in s.matrix]).det() == M.det()


def test_singular_explanation():
    res = solve_determinant(sp.Matrix(MATRICES["4x4 zero column"]))
    assert res.result.data["determinant"] == "0"
    assert any("singular" in s.description for s in res.steps)
    assert "no inverse" in res.result.summary


@pytest.mark.parametrize("shape", [(2, 3), (3, 1), (1, 4)])
def test_non_square_is_rejected(shape):
    with pytest.raises(SolverError, match="only defined for square matrices"):
        solve_determinant(sp.zeros(*shape))


def test_entries_stay_exact():
    res = solve_determinant(sp.Matrix([[3, 1, 1, 1], [1, 3, 1, 1], [1, 1, 3, 1], [1, 1, 1, 3]]))
    assert res.result.data["determinant"] == "48"
    for s in res.steps:
        for row in s.matrix or []:
            assert all("." not in v for v in row)


client = TestClient(app)


def test_api_det():
    r = client.post("/api/solve", json={"operation": "det", "matrix": [["1/2", "1"], ["3", "4"]]})
    assert r.status_code == 200
    assert r.json()["result"]["data"]["determinant"] == "-1"


def test_api_det_ignores_augmented_flag():
    r = client.post("/api/solve", json={"operation": "det", "matrix": [["1", "2"], ["3", "4"]],
                                         "augmented": True})
    assert r.status_code == 200
    assert r.json()["result"]["data"]["determinant"] == "-2"


def test_api_det_non_square():
    r = client.post("/api/solve", json={"operation": "det", "matrix": [["1", "2", "3"], ["4", "5", "6"]]})
    assert r.status_code == 400
    assert "2×3" in r.json()["error"]
