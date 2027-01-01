from typing import get_args

import pytest
from fastapi.testclient import TestClient

from matrixsteps.api import app
from matrixsteps.practice import CheckRequest, Level, Topic, _matrix, check


@pytest.mark.parametrize("topic", get_args(Topic))
@pytest.mark.parametrize("level", get_args(Level))
def test_grading_against_sympy(topic, level):
    for seed in (14, 32, 93):
        q = CheckRequest(topic=topic, level=level, seed=seed)
        m = _matrix(q)
        expected = {
            "rank": lambda: [m.rank()],
            "nullity": lambda: [len(m.nullspace())],
            "inverse": lambda: list(m.inv()),
            "eigen": lambda: sorted(m.eigenvals(), reverse=True),
            "rref": lambda: list(m.rref()[0]),
            "system": lambda: list(m[:, :-1].inv() * m[:, -1]),
            "det": lambda: [m.det()],
        }[topic]()
        q.answer = list(map(str, expected))
        result = check(q)
        assert result["correct"] and result["solution"]["steps"]
        q.answer[0] = str(expected[0] + 1)
        result = check(q)
        assert not result["correct"] and "solution" not in result
        q.reveal = True
        assert check(q)["solution"]["steps"]


def test_practice_round_contract():
    with TestClient(app) as client:
        for topic in ("mixed", "rank"):
            data = client.post("/api/practice/round", json={"topic": topic, "level": "easy"}).json()
            questions = data["questions"]
            assert len(questions) == len({q["latex"] for q in questions}) == 5
            assert len({q["topic"] for q in questions}) == (5 if topic == "mixed" else 1)
            assert all(len(q["hints"]) == 2 and "solution" not in q for q in questions)
        question = {"topic": "det", "level": "easy", "seed": 2}
        url = "/api/practice/check"
        assert client.post(url, json=question).status_code == 400
        assert client.post(url, json={**question, "seed": -1}).status_code == 400
        assert client.post(url, json={**question, "answer": ["1/0"]}).json()["invalid"] == 0
        solved = client.post(url, json={**question, "reveal": True}).json()
        value = int(solved["solution"]["result"]["data"]["determinant"])
        for answer in (f"{value * 2}/2", f"{value}.0"):
            assert client.post(url, json={**question, "answer": [answer]}).json()["correct"]


def test_matrix_feedback_and_hints():
    from matrixsteps.practice import _hints

    q = CheckRequest(topic="rref", level="easy", seed=31)
    m = _matrix(q)
    q.answer = list(map(str, m.rref()[0]))
    steps = check(q)["solution"]["steps"]
    first_move = next(s for s in steps if s["operation_latex"])
    assert _hints("rref", m)[1] == first_move["description"]
    q.answer[1] = "7"
    assert check(q) == {"correct": False, "wrong": [1]}
    q.answer[1] = "1/0"
    assert check(q)["invalid"] == 1
