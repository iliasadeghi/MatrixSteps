"""Rank and null space, both by row reduction.

- rank A = number of pivots in an echelon form of A.
- Col A has basis: the pivot columns of the ORIGINAL A (not of the echelon form!).
- Row A has basis: the nonzero rows of the echelon form.
- Nul A = all solutions of Ax = 0: row reduce to RREF, one basis vector per free variable.
- Rank-Nullity Theorem: rank A + dim Nul A = number of columns of A.
"""

from __future__ import annotations

import sympy as sp

from ..steps import Result, SolveResult, Step, exact_str, matrix_latex, tex
from .row_reduction import _backward, _forward, clear_fractions, read_nullspace


def _span(vectors: list[sp.Matrix]) -> str:
    if not vectors:
        return r"\{\mathbf{0}\}"
    return r"\operatorname{span}\left\{" + r",\; ".join(tex(v) for v in vectors) + r"\right\}"


def _cols(nums: list[int]) -> str:
    return ", ".join(str(c + 1) for c in nums) or "none"


def solve_rank(A: sp.Matrix) -> SolveResult:
    m, n = A.shape
    steps: list[Step] = [Step.with_matrix(
        "Start",
        "The rank of A is the number of pivots in an echelon form of A. Row reduce to REF "
        "and count them.",
        A,
    )]
    E = A.copy()
    pivots = _forward(E, None, steps)
    pivot_cols = [c for _, c in pivots]
    r = len(pivots)
    steps.append(Step.with_matrix(
        "Count the pivots",
        f"This is an echelon form. It has {r} pivot{'s' if r != 1 else ''} "
        f"(in column{'s' if r != 1 else ''} {_cols(pivot_cols)}), so rank A = {r}."
        + (" A has no pivots at all: it is the zero matrix." if r == 0 else ""),
        E, highlight={"rows": [], "pivots": [list(p) for p in pivots]},
    ))

    col_basis = [A[:, c] for c in pivot_cols]
    row_basis = [E[i, :] for i in range(r)]
    steps.append(Step(
        "Bases for the column space and row space",
        f"The pivot columns of the original A (columns {_cols(pivot_cols)}) form a basis for "
        "Col A. Careful: use the columns of A itself, not of the echelon form, because row "
        "operations change the column space. The nonzero rows of the echelon form are a basis "
        f"for Row A. Both have dimension {r} = rank A.",
        latex=(r"\begin{gathered}\operatorname{Col} A = " + _span(col_basis) + r" \\[6pt] "
               + r"\operatorname{Row} A = " + _span(row_basis) + r"\end{gathered}"),
    ))
    steps.append(Step(
        "Rank-Nullity Theorem",
        f"A has {n} columns. Each column is either a pivot column or a free-variable column, so "
        f"rank A + dim Nul A = {n}. That gives dim Nul A = {n} − {r} = {n - r}.",
        latex=rf"\operatorname{{rank}} A + \dim \operatorname{{Nul}} A = {n} "
              rf"\;\Rightarrow\; \dim \operatorname{{Nul}} A = {n - r}",
    ))

    notes = []
    if m == n:
        notes.append("A is invertible (full rank)." if r == n else
                     f"A is not invertible (rank {r} < {n}).")
    if r == n:
        notes.append("The columns are linearly independent.")
    if r == m:
        notes.append(f"The columns span all of R^{m}: Ax = b has a solution for every b.")
    return SolveResult(
        operation="rank", input_latex=matrix_latex(A), steps=steps,
        result=Result(
            summary=f"rank A = {r}, so dim Nul A = {n - r}. " + " ".join(notes),
            latex=rf"\operatorname{{rank}} A = {r}",
            kind="value",
            data={
                "rank": r,
                "nullity": n - r,
                "pivot_columns": [c + 1 for c in pivot_cols],
                "column_space_basis": [[exact_str(x) for x in v] for v in col_basis],
                "row_space_basis": [[exact_str(x) for x in v] for v in row_basis],
            },
        ),
    )


def solve_nullspace(A: sp.Matrix) -> SolveResult:
    m, n = A.shape
    steps: list[Step] = [Step.with_matrix(
        "Start",
        "The null space Nul A is the set of all solutions of Ax = 0. Row reduce A to RREF. "
        "(The augmented column of zeros stays zero under every row operation, so we leave it out.)",
        A,
    )]
    R = A.copy()
    pivots = _forward(R, None, steps)
    _backward(R, pivots, None, steps)
    steps.append(Step.with_matrix(
        "Reduced row echelon form reached",
        f"Pivot columns: {_cols([c for _, c in pivots])}. The other columns are free variables.",
        R, highlight={"rows": [], "pivots": [list(p) for p in pivots]},
    ))

    free, basis, working = read_nullspace(R, pivots)
    nice, scaled_any = [], False
    for v in basis:
        w, scaled = clear_fractions(v)
        nice.append(w)
        scaled_any |= scaled
    r = len(pivots)

    if free:
        free_txt = ", ".join(f"x{f + 1}" for f in free)
        desc = (f"Write each pivot variable in terms of the free variable"
                f"{'s' if len(free) > 1 else ''} {free_txt}. Then split x into one vector per free "
                "variable: those vectors are a basis for Nul A.")
        if scaled_any:
            desc += (" We multiplied basis vectors to clear fractions; a nonzero multiple of a "
                     "basis vector still works.")
    else:
        desc = ("Every column has a pivot, so there are no free variables: the only solution is "
                "x = 0 (the trivial solution). The columns of A are linearly independent.")
    steps.append(Step(
        "Solve Ax = 0",
        desc,
        latex=r"\begin{gathered}" + working + r" \\[6pt] \operatorname{Nul} A = " + _span(nice)
              + r"\end{gathered}",
    ))
    steps.append(Step(
        "Check with the Rank-Nullity Theorem",
        f"rank A = {r} (pivots) and dim Nul A = {len(free)} (free variables); they add up to "
        f"{n}, the number of columns.",
        latex=rf"{r} + {len(free)} = {n}",
    ))
    return SolveResult(
        operation="nullspace", input_latex=matrix_latex(A), steps=steps,
        result=Result(
            summary=(f"dim Nul A = {len(free)}. " + (
                "Nul A contains only the zero vector, so the columns of A are linearly independent."
                if not free else
                f"A basis has {len(free)} vector{'s' if len(free) > 1 else ''}, one per free variable.")),
            latex=r"\operatorname{Nul} A = " + _span(nice),
            kind="value",
            data={
                "nullity": len(free),
                "rank": r,
                "free_variables": [f"x{f + 1}" for f in free],
                "basis": [[exact_str(x) for x in v] for v in nice],
            },
        ),
    )
