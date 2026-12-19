"""Inverse, rank and null space tests, checked against SymPy's inv(), rank(),
nullspace(), columnspace() and rowspace()."""

import random

import pytest
import sympy as sp
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.solvers.inverse import solve_inverse
from matrixsteps.solvers.rank_nullspace import solve_nullspace, solve_rank
from matrixsteps.steps import SolverError

R = sp.Rational


def mat(rows):
    return sp.Matrix([[sp.Rational(x) for x in r] for r in rows])


def vec(v):
    return sp.Matrix([sp.Rational(x) for x in v])


SQUARE = {
    "1x1": [[4]],
    "1x1 zero": [[0]],
    "2x2": [[2, 1], [5, 3]],
    "2x2 swap": [[0, 1], [1, 0]],
    "2x2 fractions": [[R(1, 2), R(1, 3)], [R(1, 4), 1]],
    "2x2 singular": [[1, 2], [2, 4]],
    "3x3 integer inverse": [[1, 2, 3], [0, 1, 4], [5, 6, 0]],
    "3x3 swap needed": [[0, 1, 2], [1, 0, 3], [4, -3, 8]],
    "3x3 singular": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    "3x3 zero column": [[1, 0, 2], [3, 0, 4], [5, 0, 6]],
    "3x3 identity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "4x4": [[2, 0, 1, 0], [1, 1, 0, 0], [0, 3, 1, 1], [1, 0, 0, 2]],
    "5x5": [[2, -1, 0, 3, 1], [1, 4, -2, 0, 5], [3, 3, -2, 3, 6], [0, 1, 1, 1, 1], [7, -2, 5, 0, 2]],
    "5x5 singular": [[1, 2, 3, 4, 5], [2, 4, 6, 8, 10], [0, 1, 0, 1, 0], [1, 0, 0, 0, 1], [3, 1, 4, 1, 5]],
}

ANY = dict(SQUARE, **{
    "wide": [[1, 2, 0, 1], [2, 4, 1, 4], [3, 6, 1, 5]],
    "tall": [[1, 0], [0, 1], [1, 1]],
    "tall dependent": [[1, 2], [2, 4], [3, 6]],
    "row": [[2, 3]],
    "column": [[1], [2], [3]],
    "zero 2x3": [[0, 0, 0], [0, 0, 0]],
    "zero row in middle": [[1, 2, 3], [0, 0, 0], [2, 4, 7]],
})


# ------------------------------------------------------------------ inverse


@pytest.mark.parametrize("name", SQUARE)
def test_inverse_matches_sympy(name):
    A = sp.Matrix(SQUARE[name])
    res = solve_inverse(A)
    if A.det() == 0:
        assert res.result.kind == "singular"
        assert res.result.data["invertible"] is False
        assert res.result.data["rank"] == A.rank()
    else:
        inv = mat(res.result.data["inverse"])
        assert inv == A.inv()
        assert A * inv == sp.eye(A.rows)


@pytest.mark.parametrize("name", SQUARE)
def test_inverse_steps_are_row_equivalent(name):
    """Every [A | I] step has the same RREF as the starting [A | I]."""
    A = sp.Matrix(SQUARE[name])
    target = A.row_join(sp.eye(A.rows)).rref()[0]
    res = solve_inverse(A)
    for s in res.steps:
        if s.matrix and s.aug_col == A.rows:
            assert mat(s.matrix).rref()[0] == target, s.title


def test_inverse_shows_bar_and_checks():
    res = solve_inverse(sp.Matrix([[2, 1], [5, 3]]))
    assert r"\begin{array}{cc|cc}" in res.steps[0].latex
    titles = [s.title for s in res.steps]
    assert "Check with the 2×2 formula" in titles
    assert titles[-1] == "Check: A A⁻¹ = I"
    assert res.result.data["inverse"] == [["3", "-1"], ["-5", "2"]]


def test_singular_inverse_explains_and_stops():
    res = solve_inverse(sp.Matrix([[1, 2], [2, 4]]))
    last = res.steps[-1]
    assert last.title == "A is not invertible"
    assert "row of zeros" in last.description
    assert "1 pivot for" in res.result.summary
    # never pivots inside the identity half
    assert not any("column 3" in s.title or "column 4" in s.title for s in res.steps)


def test_random_inverses():
    rng = random.Random(3)
    for _ in range(40):
        n = rng.randint(1, 5)
        A = sp.Matrix(n, n, lambda i, j: rng.randint(-4, 4))
        res = solve_inverse(A)
        if A.det() == 0:
            assert res.result.data["invertible"] is False
        else:
            assert mat(res.result.data["inverse"]) == A.inv()


@pytest.mark.parametrize("shape", [(2, 3), (3, 1)])
def test_inverse_non_square(shape):
    with pytest.raises(SolverError, match="Only square matrices"):
        solve_inverse(sp.ones(*shape))


# ------------------------------------------------------------------ rank


@pytest.mark.parametrize("name", ANY)
def test_rank_matches_sympy(name):
    A = sp.Matrix(ANY[name])
    data = solve_rank(A).result.data
    assert data["rank"] == A.rank()
    assert data["nullity"] == A.cols - A.rank()
    # Column space basis: pivot columns of the original A, same as SymPy's columnspace()
    cols = [vec(v) for v in data["column_space_basis"]]
    assert cols == A.columnspace()
    for c, v in zip(data["pivot_columns"], cols):
        assert v == A[:, c - 1]
    # Row space basis spans the same space as A's rows
    rows = [sp.Matrix([sp.Rational(x) for x in v]).T for v in data["row_space_basis"]]
    assert len(rows) == A.rank()
    if rows:
        assert sp.Matrix.vstack(*rows).rref()[0][:A.rank(), :] == A.rref()[0][:A.rank(), :]


def test_rank_explains_col_space_warning():
    res = solve_rank(sp.Matrix(ANY["wide"]))
    step = next(s for s in res.steps if s.title.startswith("Bases"))
    assert "original A" in step.description


# ------------------------------------------------------------------ null space


@pytest.mark.parametrize("name", ANY)
def test_nullspace_matches_sympy(name):
    A = sp.Matrix(ANY[name])
    data = solve_nullspace(A).result.data
    theirs = A.nullspace()
    ours = [vec(v) for v in data["basis"]]
    assert data["nullity"] == len(theirs)
    for v in ours:
        assert v != sp.zeros(A.cols, 1)
        assert A * v == sp.zeros(A.rows, 1)
    if ours:
        # same span: stacking both bases does not increase the rank
        both = sp.Matrix.hstack(*ours, *theirs)
        assert both.rank() == len(theirs) == sp.Matrix.hstack(*ours).rank()


def test_nullspace_example_vectors():
    data = solve_nullspace(sp.Matrix(ANY["wide"])).result.data
    assert data["basis"] == [["-2", "1", "0", "0"], ["-1", "0", "-2", "1"]]
    assert data["free_variables"] == ["x2", "x4"]


def test_nullspace_fractions_are_cleared():
    data = solve_nullspace(sp.Matrix([[2, 3]])).result.data
    assert data["basis"] == [["-3", "2"]]


def test_trivial_nullspace():
    res = solve_nullspace(sp.eye(3))
    assert res.result.data["nullity"] == 0
    assert "linearly independent" in res.result.summary
    assert r"\{\mathbf{0}\}" in res.result.latex


def test_rank_nullity_step():
    res = solve_nullspace(sp.Matrix(ANY["wide"]))
    assert res.steps[-1].latex == "2 + 2 = 4"


# ------------------------------------------------------------------ API

client = TestClient(app)


@pytest.mark.parametrize("op", ["inverse", "rank", "nullspace"])
def test_api_ok(op):
    r = client.post("/api/solve", json={"operation": op, "matrix": [["1", "2"], ["3", "4"]]})
    assert r.status_code == 200
    assert r.json()["steps"]


def test_api_inverse_non_square():
    r = client.post("/api/solve", json={"operation": "inverse", "matrix": [["1", "2", "3"]]})
    assert r.status_code == 400
    assert "square" in r.json()["error"]
