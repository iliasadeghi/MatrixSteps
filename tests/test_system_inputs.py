"""Shape limits apply to the coefficients, independently of the right side."""

import pytest
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.parsing import MAX_ENTRY_LENGTH

client = TestClient(app)


def solve(operation, matrix, augmented=True):
    return client.post("/api/solve", json={
        "operation": operation, "matrix": matrix, "augmented": augmented,
    })


@pytest.mark.parametrize("operation", ["ref", "rref"])
def test_five_unknowns(operation):
    rows = [[int(i == j) for j in range(5)] + [i + 1] for i in range(5)]
    rows[0][4] = "1/2"
    response = solve(operation, rows)
    assert response.status_code == 200
    data = response.json()
    assert data["result"]["data"]["solution"] == ["-3/2", "2", "3", "4", "5"]
    assert data["steps"][0]["aug_col"] == 5


@pytest.mark.parametrize("operation", ["rank", "nullspace", "det", "inverse", "eigen"])
def test_augmented_flag_does_not_relax_other_operations(operation):
    response = solve(operation, [[0] * 6])
    assert response.status_code == 400
    assert "at most 5x5" in response.json()["error"]


@pytest.mark.parametrize("rows,cols", [(6, 6), (5, 7)])
def test_augmented_shape_limits(rows, cols):
    response = solve("rref", [[0] * cols] * rows)
    assert response.status_code == 400
    assert "at most 5x6" in response.json()["error"]


@pytest.mark.parametrize("constant,kind", [(0, "infinite"), (1, "none")])
def test_five_variables_with_missing_pivots(constant, kind):
    result = solve("rref", [[0] * 5 + [constant]]).json()["result"]
    assert result["kind"] == kind
    if kind == "infinite":
        assert len(result["data"]["free_variables"]) == 5
    else:
        assert result["data"]["pivot_columns"] == [6]


@pytest.mark.parametrize("entry", ["9" * (MAX_ENTRY_LENGTH + 1), 10 ** MAX_ENTRY_LENGTH])
def test_long_entries_identify_the_cell(entry):
    response = solve("ref", [[1, entry]])
    assert response.status_code == 400
    assert "Row 1, column 2: Use at most" in response.json()["error"]


def test_pasted_math_minus():
    result = solve("rref", [["−2", "1/2"]]).json()["result"]
    assert result["data"]["solution"] == ["-1/4"]
