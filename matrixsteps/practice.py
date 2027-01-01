"""Short practice rounds. A seed reproduces each question without server sessions."""

from random import Random, SystemRandom
from typing import Literal, get_args

import sympy as sp
from pydantic import BaseModel, Field

from .parsing import parse_entry
from .solvers import SOLVERS
from .steps import SolverError, matrix_latex

Topic = Literal["det", "system", "rank", "nullity", "rref", "inverse", "eigen"]
Level = Literal["easy", "medium", "hard"]
ROUND_SIZE = 5
OPERATIONS = {"system": "rref", "nullity": "nullspace"}


class RoundRequest(BaseModel):
    topic: Topic | Literal["mixed"]
    level: Level


class Question(BaseModel):
    topic: Topic
    level: Level
    seed: int = Field(ge=0, lt=2**32)


class CheckRequest(Question):
    # Only an explicit request to review can skip answering.
    answer: list[str] = Field(default_factory=list, max_length=12)
    reveal: bool = False


def _matrix(q: Question) -> sp.Matrix:
    rng = Random(q.seed)
    level = get_args(Level).index(q.level)
    limit = (3, 5, 7)[level]

    def draw():
        return rng.randint(-limit, limit)

    def block(rows, cols):
        return sp.Matrix(rows, cols, lambda i, j: draw())

    n = 3 if level == 2 else 2
    if q.topic == "det":
        size = (2, 3, 4)[level]
        m = block(size, size)
        if level == 1:
            m[0, rng.randrange(size)] = 0
        return m
    if q.topic == "eigen":
        # Similarity preserves the distinct integer roots, including for dense A.
        diagonal = sp.diag(*rng.sample(range(-limit, limit + 1), n))
        if level == 0:
            diagonal[0, 1] = draw()
            return diagonal
        basis = sp.eye(n)
        for i in range(n):
            basis[i, :] += rng.choice([-1, 1]) * basis[(i + 1) % n, :]
        return basis * diagonal * basis.inv()
    if q.topic in ("rank", "nullity"):
        rows = 2 + level
        cols = rows + (level == 1)
        # Include dependent rows often enough that counting rows won't work.
        rank = rng.randint(max(1, rows - 2), rows)
        left, right = sp.eye(rows, rank), sp.eye(rank, cols)
        for i in range(rank, rows):
            left[i, :] = block(1, rank)
        for j in range(rank, cols):
            right[:, j] = block(rank, 1)
        for i in range(1, rank):
            left[i, i - 1] = rng.choice([-1, 1])
            right[i - 1, i] = draw()
        m = left * right
        m.row_swap(0, rng.randrange(rows))
        return m
    if q.topic == "rref":
        m = block(n, n + 1)
        if level == 0:
            m[0, 0], m[1, 0], m[1, 1] = 1, 0, 1
            m[0, 1] = rng.choice([-2, -1, 1, 2])
        return m

    # Inverses always exist and each system has one exact solution.
    if level == 0:
        a, b = draw(), rng.choice([-1, 1])
        m = sp.Matrix([[1, a], [b, 1 + a * b]])
    else:
        m = block(n, n)
        while m.det() == 0:
            m = block(n, n)
    return m.row_join(m * block(n, 1)) if q.topic == "system" else m


def _hints(topic: Topic, m: sp.Matrix) -> list[str]:
    if topic == "det":
        if m.rows == 2:
            return ["Multiply the entries on each diagonal.",
                    f"Subtract the other product from ({m[0, 0]}) × ({m[1, 1]})."]
        if m.rows == 3:
            return ["Expand along the top row. Skip its zero entries.",
                    "Use signs +, −, +. For each entry, delete its row and column and find the remaining 2×2 determinant."]
        return ["Use row additions to make the entries below the diagonal zero.",
                "Multiply the diagonal entries, reversing the sign for every row swap. Avoid scaling rows."]
    if topic == "eigen":
        return ["Look for a triangular matrix first. Otherwise solve det(A − λI) = 0.",
                f"The eigenvalues add up to {m.trace()} and multiply to {m.det()}."]
    strategy = {
        "inverse": "Place I on the right of A. Apply each operation to both halves until the left half is I.",
        "system": "The last column contains the constants. Eliminate the first variable from the lower rows.",
        "nullity": f"There are {m.cols} columns. Subtract the number of pivots from {m.cols}.",
        "rank": "Reduce to echelon form, then count the nonzero rows.",
        "rref": "Make every pivot 1, clear the entries above and below it, and put zero rows last.",
    }[topic]
    # Give one concrete move from the same steps the student can review later.
    solution = _solve(topic, m)
    first_move = next((s.description for s in solution.steps if s.operation_latex),
                      "Check the pivot positions. This matrix already has the form you need.")
    return [strategy, first_move]


def _solve(topic: Topic, m: sp.Matrix):
    solver = SOLVERS[OPERATIONS.get(topic, topic)]
    return solver(m, augmented=True) if topic == "system" else solver(m)


def make_round(req: RoundRequest) -> list[dict]:
    rng = SystemRandom()
    topics = (rng.sample(get_args(Topic), ROUND_SIZE) if req.topic == "mixed"
              else [req.topic] * ROUND_SIZE)
    questions = []
    seen = set()
    for topic in topics:
        while True:
            q = Question(topic=topic, level=req.level, seed=rng.getrandbits(32))
            m = _matrix(q)
            latex = matrix_latex(m, m.rows if topic == "system" else None)
            if latex not in seen:
                break
        seen.add(latex)
        questions.append({"topic": topic, "level": q.level, "seed": q.seed,
                          "rows": m.rows, "cols": m.cols, "latex": latex,
                          "hints": _hints(topic, m)})
    return questions


def _expected(topic, data):
    if topic in ("inverse", "rref"):
        return [value for row in data[topic] for value in row]
    if topic == "system":
        return data["solution"]
    if topic == "eigen":
        return [item["value"] for item in data["eigenvalues"]]
    return [data["determinant" if topic == "det" else topic]]


def check(req: CheckRequest) -> dict:
    m = _matrix(req)
    solution = _solve(req.topic, m)
    if req.reveal:
        return {"correct": False, "solution": solution.to_dict()}

    expected = _expected(req.topic, solution.result.data)
    if len(req.answer) != len(expected):
        raise SolverError(f"Enter all {len(expected)} values.")
    values = []
    for i, text in enumerate(req.answer):
        try:
            values.append(parse_entry(text))
        except SolverError as exc:
            return {"invalid": i, "message": str(exc)}
    target = [parse_entry(x) for x in expected]
    if req.topic == "eigen":
        values.sort()
        target.sort()
    if values != target:
        wrong = [i for i, (v, t) in enumerate(zip(values, target)) if v != t]
        return {"correct": False, "wrong": [] if req.topic == "eigen" else wrong}
    return {"correct": True, "solution": solution.to_dict()}
