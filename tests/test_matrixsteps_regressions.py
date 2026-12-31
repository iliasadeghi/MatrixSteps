"""API checks for numeric precision and augmented row reduction."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from matrixsteps.api import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("scale", [100, 10000])
def test_returned_real_eigenvector_keeps_small_components(client, scale):
    matrix = [[0, scale, 0], [0, 0, scale], ["0.001", 0, 0]]
    response = client.post("/api/solve", json={"operation": "eigen", "matrix": matrix})
    assert response.status_code == 200
    pairs = response.json()["result"]["data"]["eigenvalues"]
    # The only real root is the cube root of scale squared times 0.001.
    expected = float(np.cbrt(scale * scale * 0.001))
    real = next(pair for pair in pairs if "I" not in pair["value"])
    lam = float(real["value"])
    assert lam == pytest.approx(expected)
    v = np.array(real["eigenvectors"][0], dtype=float)
    assert np.linalg.norm(v) > 0
    residual = np.linalg.norm(np.array(matrix, dtype=float) @ v - lam * v)
    # Same tolerance used in tests/test_eigen.py.
    assert residual < 1e-3 * max(1, abs(lam)) * np.linalg.norm(v)


@pytest.mark.parametrize("entry", [0.00001, "0.00001"])
def test_small_decimal_as_number_or_text(client, entry):
    response = client.post("/api/solve", json={"operation": "det", "matrix": [[entry]]})
    assert response.status_code == 200, response.text
    assert response.json()["result"]["data"]["determinant"] == "1/100000"


def test_augmented_inconsistent_system_marks_last_pivot(client):
    response = client.post("/api/solve", json={
        "operation": "rref", "matrix": [[1, 1, 2], [2, 2, 5]], "augmented": True
    })
    assert response.status_code == 200
    data = response.json()
    assert data["result"]["kind"] == "none"
    assert data["result"]["data"]["pivot_columns"] == [1, 3]
    assert [1, 2] in data["steps"][-1]["highlight"]["pivots"]
