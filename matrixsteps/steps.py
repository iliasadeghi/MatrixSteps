"""The step-data format shared by every solver, plus LaTeX helpers.

Every solver returns a SolveResult: a list of Step objects (what the tutor
writes on the board, one operation at a time) and a final result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sympy as sp


class SolverError(ValueError):
    """A problem with the user's input. The message is shown in the UI as-is."""


# ---------------------------------------------------------------- formatting

def simp(x: Any) -> Any:
    """Canonical form for exact numbers/expressions so that zero really looks like 0.

    Fractions are returned untouched (fast path). Radicals and complex numbers are
    expanded with denominators rationalised: (1+i)/(1-i) -> i, (sqrt(3)-1)(sqrt(3)+1) -> 2.
    """
    if isinstance(x, sp.Rational) or not isinstance(x, sp.Basic):
        return x
    return sp.expand(sp.radsimp(sp.expand(x)))


def plain(x: Any) -> str:
    """Readable plain-text form for explanations: 1/2, √(3), 2 - 3i, λ."""
    if not isinstance(x, sp.Rational):
        x = simp(x)
    s = str(x)
    s = re.sub(r"\*?\bI\b", "i", s)
    s = s.replace("sqrt", "√").replace("**", "^").replace("*", "·").replace("lambda", "λ")
    return s


def looks_negative(k: Any) -> bool:
    """Should this coefficient be written with a minus sign? (works for complex too)"""
    k = simp(k)
    if getattr(k, "is_extended_real", None) is True:
        try:
            return bool(k < 0)
        except TypeError:
            pass
    return str(k).lstrip().startswith("-")


def exact_str(x: Any) -> str:
    """Exact text form of an entry: 3, -1/2, sqrt(2). Never a float."""
    return str(sp.nsimplify(x) if isinstance(x, float) else x)


def tex(x: Any) -> str:
    """LaTeX form of a single number or expression."""
    return sp.latex(x)


def _cell_latex(M: sp.Matrix) -> list[list[str]]:
    return [[tex(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def matrix_latex(M: sp.Matrix, aug_col: int | None = None) -> str:
    """LaTeX for a matrix in square brackets.

    aug_col is the index of the first column after the vertical bar,
    e.g. 2 for [a b | c]. None means no bar.
    """
    return _bracketed(_cell_latex(M), aug_col)


def _bracketed(cells: list[list[str]], aug_col: int | None) -> str:
    cols = len(cells[0]) if cells else 0
    if aug_col is not None and 0 < aug_col < cols:
        spec = "c" * aug_col + "|" + "c" * (cols - aug_col)
    else:
        spec = "c" * cols
    rows = [" & ".join(row) for row in cells]
    body = r" \\ ".join(rows)
    return r"\left[\begin{array}{" + spec + "} " + body + r" \end{array}\right]"


def det_latex(M: sp.Matrix) -> str:
    """LaTeX for det(M) written with vertical bars: |a b; c d|."""
    spec = "c" * M.cols
    rows = [" & ".join(tex(M[i, j]) for j in range(M.cols)) for i in range(M.rows)]
    return r"\left|\begin{array}{" + spec + "} " + r" \\ ".join(rows) + r" \end{array}\right|"


def paren(x: Any) -> str:
    """A factor in a product, always in parentheses: (3), (-2), (\\frac{1}{2})."""
    return r"\left(" + tex(x) + r"\right)"


def signed_sum(values: list[Any]) -> str:
    """LaTeX for v1 + v2 - v3 ... written with proper signs (no '+ -3')."""
    out = ""
    for k, v in enumerate(values):
        if k == 0:
            out = tex(v)
        elif not (getattr(v, "is_number", True) and getattr(v, "is_extended_real", True)):
            out += " + " + paren(v)  # polynomial in λ or complex: keep it in brackets
        elif v < 0:
            out += " - " + tex(-v)
        else:
            out += " + " + tex(v)
    return out or "0"


def matrix_strings(M: sp.Matrix) -> list[list[str]]:
    return [[exact_str(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


# ---------------------------------------------------------------- data types

@dataclass
class Step:
    title: str
    description: str
    latex: str | None = None              # the matrix (or expression) after this step
    operation_latex: str | None = None    # e.g. R_2 \to R_2 - 3R_1
    matrix: list[list[str]] | None = None  # exact entries as strings
    aug_col: int | None = None
    highlight: dict | None = None         # {"rows": [...], "pivot": [r, c]}
    cell_latex: list[list[str]] | None = None  # individually renderable entries

    @classmethod
    def with_matrix(cls, title: str, description: str, M: sp.Matrix,
                    aug_col: int | None = None, operation_latex: str | None = None,
                    highlight: dict | None = None) -> "Step":
        cells = _cell_latex(M)
        return cls(title=title, description=description, cell_latex=cells,
                   latex=_bracketed(cells, aug_col), operation_latex=operation_latex,
                   matrix=matrix_strings(M), aug_col=aug_col, highlight=highlight)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "description": self.description,
            "operation_latex": self.operation_latex,
            "latex": self.latex,
            "matrix": self.matrix,
            "aug_col": self.aug_col,
            "highlight": self.highlight,
            "cell_latex": self.cell_latex,
        }


@dataclass
class Result:
    summary: str
    latex: str | None = None
    kind: str = "value"
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"summary": self.summary, "latex": self.latex,
                "kind": self.kind, "data": self.data}


@dataclass
class SolveResult:
    operation: str
    input_latex: str
    steps: list[Step]
    result: Result

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "input_latex": self.input_latex,
            "steps": [s.to_dict() for s in self.steps],
            "result": self.result.to_dict(),
        }
