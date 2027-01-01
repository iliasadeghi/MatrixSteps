"""FastAPI app: one JSON endpoint plus the static frontend.

Run with:  .venv\\Scripts\\python -m uvicorn matrixsteps.api:app --reload
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import practice
from .parsing import parse_matrix
from .solvers import SOLVERS, SUPPORTS_AUGMENTED
from .steps import SolverError

log = logging.getLogger("matrixsteps")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="MatrixSteps")


class SolveRequest(BaseModel):
    operation: str
    matrix: list[list[Any]]
    augmented: bool = False


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    return _error("The request was not in the expected format (operation + matrix).")


@app.post("/api/solve")
def solve(req: SolveRequest) -> JSONResponse:
    solver = SOLVERS.get(req.operation)
    if solver is None:
        return _error(f"Unknown operation '{req.operation}'. "
                      f"Available: {', '.join(sorted(SOLVERS))}.")
    try:
        supports_systems = req.operation in SUPPORTS_AUGMENTED
        M = parse_matrix(req.matrix, augmented=supports_systems and req.augmented)
        kwargs = {"augmented": req.augmented} if supports_systems else {}
        result = solver(M, **kwargs)
    except SolverError as e:
        return _error(str(e))
    except Exception:  # never show a stack trace to the user
        log.exception("Solver crashed")
        return _error("Something went wrong while solving this matrix. "
                      "Please check the entries and try again.", 500)
    return JSONResponse(result.to_dict())


@app.get("/api/operations")
def operations() -> dict:
    return {"operations": sorted(SOLVERS), "augmented": sorted(SUPPORTS_AUGMENTED)}


@app.post("/api/practice/round")
def practice_round(req: practice.RoundRequest) -> dict:
    return {"questions": practice.make_round(req)}


@app.post("/api/practice/check")
def practice_check(req: practice.CheckRequest) -> dict:
    try:
        return practice.check(req)
    except SolverError as exc:
        return _error(str(exc))


# Mounted last so /api/* routes win.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
