"""Row reduction tests. Every final answer is checked against SymPy's built-ins."""

import random

import numpy as np
import pytest
import sympy as sp
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.solvers.row_reduction import row_reduce
from matrixsteps.steps import SolverError

R = sp.Rational


def as_matrix(strings):
    return sp.Matrix([[sp.Rational(v) for v in row] for row in strings])


def is_echelon(M):
    """Each row's leading entry is strictly right of the one above; zero rows at the bottom."""
    last = -1
    seen_zero = False
    for i in range(M.rows):
        nz = [j for j in range(M.cols) if M[i, j] != 0]
        if not nz:
            seen_zero = True
            continue
        if seen_zero or nz[0] <= last:
            return False
        last = nz[0]
    return True


MATRICES = {
    "2x2": [[1, 2], [3, 4]],
    "3x3 needs swap": [[0, 2, 1], [1, 1, 1], [2, 0, 3]],
    "3x3 singular": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    "wide 2x4": [[2, 4, -2, 6], [1, 3, 0, 1]],
    "tall 4x2": [[1, 2], [2, 4], [0, 1], [3, 5]],
    "zero row": [[1, 2, 3], [0, 0, 0], [2, 4, 7]],
    "all zero": [[0, 0], [0, 0]],
    "1x1": [[5]],
    "1x1 zero": [[0]],
    "fractions": [[R(1, 2), R(1, 3), 1], [R(1, 4), R(1, 5), R(1, 6)], [2, R(-3, 7), 0]],
    "first column zero": [[0, 1, 2], [0, 3, 4]],
    "5x5": [[2, -1, 0, 3, 1], [1, 4, -2, 0, 5], [3, 3, -2, 3, 6], [0, 1, 1, 1, 1], [7, -2, 5, 0, 2]],
}


@pytest.mark.parametrize("name", MATRICES)
def test_rref_matches_sympy(name):
    M = sp.Matrix(MATRICES[name])
    res = row_reduce(M, "rref")
    expected, pivots = M.rref()
    assert as_matrix(res.result.data["matrix"]) == expected
    assert res.result.data["pivot_columns"] == [p + 1 for p in pivots]
    assert res.result.data["rank"] == M.rank()


@pytest.mark.parametrize("name", MATRICES)
def test_ref_is_echelon_and_row_equivalent(name):
    M = sp.Matrix(MATRICES[name])
    res = row_reduce(M, "ref")
    E = as_matrix(res.result.data["matrix"])
    assert is_echelon(E)
    assert E.rref()[0] == M.rref()[0]  # same RREF <=> row equivalent


@pytest.mark.parametrize("name", MATRICES)
@pytest.mark.parametrize("mode", ["ref", "rref"])
def test_every_step_is_row_equivalent(name, mode):
    """No step may change the solution set: every intermediate matrix has the same RREF."""
    M = sp.Matrix(MATRICES[name])
    target = M.rref()[0]
    for step in row_reduce(M, mode).steps:
        if step.matrix is not None:
            assert as_matrix(step.matrix).rref()[0] == target, step.title


def test_input_matrix_not_modified():
    M = sp.Matrix([[0, 1], [1, 0]])
    row_reduce(M, "rref")
    assert M == sp.Matrix([[0, 1], [1, 0]])


def test_step_operations_are_written():
    res = row_reduce(sp.Matrix([[1, 2], [3, 4]]), "rref")
    ops = [s.operation_latex for s in res.steps if s.operation_latex]
    assert ops[0] == r"R_2 \to R_2 - 3R_1"
    assert r"R_2 \to - \frac{1}{2}R_2" in ops
    assert r"R_1 \to R_1 - 2R_2" in ops


def test_swap_step_when_pivot_is_zero():
    res = row_reduce(sp.Matrix([[0, 1], [2, 3]]), "ref")
    assert res.steps[1].operation_latex == r"R_1 \leftrightarrow R_2"


def test_no_pivot_column_is_explained():
    res = row_reduce(sp.Matrix([[0, 1], [0, 2]]), "rref")
    assert any(s.title == "Column 1 has no pivot" for s in res.steps)


def test_zero_rows_are_mentioned():
    res = row_reduce(sp.Matrix(MATRICES["zero row"]), "ref")
    echelon_step = next(s for s in res.steps if s.title == "Row echelon form reached")
    assert "all zeros" in echelon_step.description


def test_entries_stay_exact():
    res = row_reduce(sp.Matrix([[3, 1], [1, 3]]), "rref")
    for s in res.steps:
        for row in s.matrix or []:
            for v in row:
                assert "." not in v  # no floats like 0.333


# ------------------------------------------------------------------ augmented systems


def check_against_linsolve(aug_rows, res):
    A = sp.Matrix(aug_rows)
    n = A.cols - 1
    xs = sp.symbols(f"x1:{n + 1}")
    expected = sp.linsolve((A[:, :n], A[:, n]), *xs)
    if expected == sp.EmptySet:
        assert res.result.kind == "none"
        return
    (sol,) = expected
    free = [x for x in xs if any(e.has(x) for e in sol)]
    if not free:
        assert res.result.kind == "unique"
        assert [sp.Rational(v) for v in res.result.data["solution"]] == list(sol)
    else:
        assert res.result.kind == "infinite"
        assert res.result.data["free_variables"] == [str(x) for x in free]
        general = [sp.sympify(res.result.data["general"][str(x)], locals={str(x): x for x in xs})
                   for x in xs]
        assert [sp.simplify(g - e) for g, e in zip(general, sol)] == [0] * n
        # The vector form x = p + sum t_i v_i must solve Ax = b for any parameters.
        p = sp.Matrix([sp.Rational(v) for v in res.result.data["particular"]])
        assert A[:, :n] * p == A[:, n]
        for d in res.result.data["directions"]:
            assert A[:, :n] * sp.Matrix([sp.Rational(v) for v in d]) == sp.zeros(A.rows, 1)


SYSTEMS = {
    "unique 2x2": ([[1, 2, 5], [3, 4, 6]], "unique"),
    "unique 3x3": ([[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]], "unique"),
    "unique needs swap": ([[0, 1, 2], [1, 1, 3]], "unique"),
    "infinite one free": ([[1, 2, -1, 3], [2, 5, 1, 8], [3, 7, 0, 11]], "infinite"),
    "infinite two free": ([[1, 2, 3, 4, 5], [2, 4, 6, 8, 10]], "infinite"),
    "infinite free in middle": ([[1, 3, 0, 2], [0, 0, 1, 5]], "infinite"),
    "none": ([[1, 1, 2], [2, 2, 5]], "none"),
    "none 3x3": ([[1, 2, 3, 1], [4, 5, 6, 2], [7, 8, 9, 4]], "none"),
    "tall consistent": ([[1, 1, 2], [1, -1, 0], [2, 0, 2]], "unique"),
    "tall inconsistent": ([[1, 1, 2], [1, -1, 0], [2, 0, 3]], "none"),
    "homogeneous": ([[1, 2, 0], [2, 4, 0]], "infinite"),
    "one equation one unknown": ([[4, 2]], "unique"),
    "zero equation": ([[0, 0, 0]], "infinite"),
    "zero equals one": ([[0, 0, 1]], "none"),
    "fractions": ([[R(1, 2), R(1, 3), 1], [R(1, 4), -1, R(5, 6)]], "unique"),
}


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("mode", ["ref", "rref"])
def test_systems_against_linsolve(name, mode):
    rows, kind = SYSTEMS[name]
    res = row_reduce(sp.Matrix(rows), mode, augmented=True)
    assert res.result.kind == kind
    check_against_linsolve(rows, res)


def test_unique_solution_values():
    res = row_reduce(sp.Matrix([[1, 2, 5], [3, 4, 6]]), "rref", augmented=True)
    assert res.result.data["solution"] == ["-4", "9/2"]


def test_augmented_bar_position():
    res = row_reduce(sp.Matrix([[1, 2, 5], [3, 4, 6]]), "rref", augmented=True)
    assert all(s.aug_col == 2 for s in res.steps if s.matrix)
    assert r"\begin{array}{cc|c}" in res.input_latex


def test_augmented_needs_two_columns():
    with pytest.raises(SolverError, match="at least 2 columns"):
        row_reduce(sp.Matrix([[1], [2]]), "rref", augmented=True)


def test_random_systems_against_numpy():
    """Random integer systems: the unique solutions agree with NumPy's numeric solver."""
    rng = random.Random(0)
    checked = 0
    for _ in range(40):
        n = rng.randint(2, 5)
        A = sp.Matrix(n, n, lambda i, j: rng.randint(-5, 5))
        b = sp.Matrix(n, 1, lambda i, j: rng.randint(-5, 5))
        res = row_reduce(A.row_join(b), "rref", augmented=True)
        if A.det() == 0:
            assert res.result.kind in ("none", "infinite")
            continue
        assert res.result.kind == "unique"
        ours = np.array([float(sp.Rational(v)) for v in res.result.data["solution"]])
        theirs = np.linalg.solve(np.array(A.tolist(), dtype=float), np.array(b.tolist(), dtype=float)).ravel()
        assert np.allclose(ours, theirs)
        checked += 1
    assert checked > 20


# ------------------------------------------------------------------ API

client = TestClient(app)


def test_api_solves():
    r = client.post("/api/solve", json={"operation": "rref", "matrix": [["1", "2", "5"], ["3", "4", "6"]],
                                         "augmented": True})
    assert r.status_code == 200
    data = r.json()
    assert data["result"]["kind"] == "unique"
    assert data["steps"][0]["title"] == "Start"
    assert set(data["steps"][1]) >= {"title", "description", "latex", "matrix", "operation_latex", "aug_col"}


@pytest.mark.parametrize("body, fragment", [
    ({"operation": "rref", "matrix": [["1", "abc"]]}, "Row 1, column 2"),
    ({"operation": "rref", "matrix": [["1/0"]]}, "divides by zero"),
    ({"operation": "nope", "matrix": [["1"]]}, "Unknown operation"),
    ({"operation": "rref", "matrix": [["1"] * 6]}, "at most 5x5"),
    ({"operation": "rref"}, "expected format"),
    ({"operation": "rref", "matrix": [["1"]], "augmented": True}, "at least 2 columns"),
])
def test_api_errors_are_friendly(body, fragment):
    r = client.post("/api/solve", json=body)
    assert r.status_code == 400
    assert fragment in r.json()["error"]


def test_frontend_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "MatrixSteps" in r.text
