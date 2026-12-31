"""Turn what the user typed into an exact SymPy matrix.

Accepted entries: integers (-3), fractions (1/2, -7/3) and decimals (0.25, .5).
Decimals become exact fractions: 0.25 -> 1/4. Nothing is ever a float.
"""

from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp

from .steps import SolverError

MAX_SIZE = 5
MAX_ENTRY_LENGTH = 64

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_ENTRY = re.compile(rf"^\s*({_NUMBER})\s*(?:/\s*({_NUMBER})\s*)?$")


def parse_entry(text: Any, row: int | None = None, col: int | None = None) -> sp.Rational:
    """Parse one cell. row/col (0-based) are only used in error messages."""
    where = f"Row {row + 1}, column {col + 1}: " if row is not None and col is not None else ""
    if isinstance(text, bool):
        raise SolverError(f"{where}'{text}' is not a number.")
    if isinstance(text, int):
        if abs(text) >= 10 ** MAX_ENTRY_LENGTH:
            raise SolverError(f"{where}Use at most {MAX_ENTRY_LENGTH} digits.")
        return sp.Integer(text)
    if isinstance(text, float):
        if not math.isfinite(text):
            raise SolverError(f"{where}Please enter a finite number.")
        # JSON decimals can arrive as floats whose repr uses scientific notation.
        # Preserve the decimal representation, including a possible exponent.
        return sp.Rational(repr(text))
    if not isinstance(text, str):
        raise SolverError(f"{where}'{text}' is not a number.")
    text = text.strip().replace("−", "-")
    if len(text) > MAX_ENTRY_LENGTH:
        raise SolverError(f"{where}Use at most {MAX_ENTRY_LENGTH} characters per cell.")
    if text == "":
        raise SolverError(f"{where}this cell is empty. Type a number (use 0 for zero).")
    m = _ENTRY.match(text)
    if not m:
        raise SolverError(
            f"{where}'{text.strip()}' is not a number. "
            "Use an integer (3), a fraction (1/2) or a decimal (0.25)."
        )
    num = sp.Rational(m.group(1))
    if m.group(2) is None:
        return num
    den = sp.Rational(m.group(2))
    if den == 0:
        raise SolverError(f"{where}'{text.strip()}' divides by zero.")
    return num / den


def parse_matrix(rows: Any, *, augmented: bool = False) -> sp.Matrix:
    """Parse a list of rows (list of lists of strings/numbers) into a sympy Matrix."""
    if not isinstance(rows, list) or not rows or not all(isinstance(r, list) for r in rows):
        raise SolverError("Please enter a matrix with at least one row.")
    n_rows, n_cols = len(rows), len(rows[0])
    if n_cols == 0:
        raise SolverError("Please enter a matrix with at least one column.")
    if any(len(r) != n_cols for r in rows):
        raise SolverError("Every row must have the same number of entries.")
    max_cols = MAX_SIZE + int(augmented)
    if n_rows > MAX_SIZE or n_cols > max_cols:
        raise SolverError(
            f"Matrices can be at most {MAX_SIZE}x{max_cols} (you entered {n_rows}x{n_cols})."
        )
    return sp.Matrix([[parse_entry(v, i, j) for j, v in enumerate(r)]
                      for i, r in enumerate(rows)])
