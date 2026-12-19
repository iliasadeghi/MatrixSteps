"""Row reduction: Gaussian elimination (REF) and Gauss-Jordan (RREF).

Every elementary row operation is recorded as a Step. With an augmented
matrix [A | b] the solver also says whether the system has one solution,
infinitely many, or none.

The rule used to classify a system (a theorem from every first course):
    the system is consistent  <=>  the last column (b) is NOT a pivot column.
If it is consistent: no free variables -> one solution; otherwise infinitely many.
"""

from __future__ import annotations

from math import lcm

import sympy as sp

from ..steps import (Result, SolveResult, SolverError, Step, exact_str,
                     looks_negative, matrix_latex, plain, simp, tex)

# Entries are usually fractions, but the eigenvalue solver also row reduces
# matrices with entries like 2 - sqrt(3) or 1 + 2i. simp() keeps those in a
# canonical form so that "is this entry zero?" is answered correctly.

# ---------------------------------------------------------------- wording helpers


def _R(i: int) -> str:
    return f"R_{i + 1}"


def _neg(k) -> bool:
    return looks_negative(k)


def _times(k, what: str) -> str:
    """LaTeX for k*what, written the way people write it (no '1 R_1')."""
    if k == 1:
        return what
    if k == -1:
        return "-" + what
    if isinstance(k, sp.Add):  # e.g. (1 + i)R_1
        return r"\left(" + tex(k) + r"\right)" + what
    return tex(k) + what


def _plain_times(k) -> str:
    if k == 1:
        return ""
    return f"({plain(k)}) times " if isinstance(k, sp.Add) else f"{plain(k)} times "


def _swap(M: sp.Matrix, i: int, j: int) -> None:
    M.row_swap(i, j)


def _add_multiple(M: sp.Matrix, target: int, source: int, k) -> None:
    """R_target -> R_target + k * R_source"""
    M[target, :] = (M[target, :] + k * M[source, :]).applyfunc(simp)


def _scale(M: sp.Matrix, i: int, k) -> None:
    M[i, :] = (k * M[i, :]).applyfunc(simp)


# ---------------------------------------------------------------- the two phases


def _forward(M: sp.Matrix, aug: int | None, steps: list[Step] | None,
             search_cols: int | None = None, system: bool = True) -> list[tuple[int, int]]:
    """Gaussian elimination in place. Returns the pivot positions (row, col).

    Pass steps=None to run silently (used to finish the job internally).
    search_cols: only look for pivots in the first search_cols columns (for [A | I]:
    the columns of A). system: aug is the b column of a linear system (affects wording).
    """
    rows, cols = M.shape
    last = search_cols or cols
    is_system = aug is not None and system
    pivots: list[tuple[int, int]] = []
    r = 0
    for c in range(last):
        if r >= rows:
            break
        nonzero = [i for i in range(r, rows) if M[i, c] != 0]
        if not nonzero:
            if steps is not None and not (is_system and c == cols - 1):
                where = f"row {r + 1}" if r == rows - 1 else f"rows {r + 1} to {rows}"
                if is_system and c + 1 == cols - 1:
                    nxt = "That was the last variable column (the next one is b)."
                elif c + 1 < last:
                    nxt = f"Move on to column {c + 2}."
                else:
                    nxt = "That was the last column." if last == cols else \
                        "That was the last column of A."
                extra = (f" If the system turns out to be consistent, x{c + 1} will be a "
                         "free variable." if is_system else "")
                steps.append(Step(
                    title=f"Column {c + 1} has no pivot",
                    description=(f"Every entry of column {c + 1} in {where} is 0, so there is "
                                 f"no pivot here.{extra} {nxt}"),
                ))
            continue

        # Choose the pivot row: a row with a 1 here keeps fractions away; else the first nonzero.
        p = next((i for i in nonzero if M[i, c] == 1), nonzero[0])
        if p != r:
            _swap(M, r, p)
            if steps is not None:
                # After the swap, M[p, c] holds what row r used to have.
                reason = (f"row {r + 1} has a 0 in column {c + 1}, so it cannot be the pivot row"
                          if M[p, c] == 0 else
                          "it has a 1 there, which keeps the arithmetic simple")
                steps.append(Step.with_matrix(
                    f"Swap rows to get a pivot in column {c + 1}",
                    f"Swap row {r + 1} and row {p + 1}: row {p + 1} becomes the pivot row because {reason}.",
                    M, aug, rf"{_R(r)} \leftrightarrow {_R(p)}",
                    {"rows": [r, p], "pivot": [r, c]},
                ))

        pivot = M[r, c]
        for i in range(r + 1, rows):
            if M[i, c] == 0:
                continue
            k = simp(M[i, c] / pivot)
            _add_multiple(M, i, r, -k)
            if steps is not None:
                op = (rf"{_R(i)} \to {_R(i)} - {_times(k, _R(r))}" if not _neg(k) else
                      rf"{_R(i)} \to {_R(i)} + {_times(-k, _R(r))}")
                verb = (f"subtract {_plain_times(k)}row {r + 1} from row {i + 1}" if not _neg(k) else
                        f"add {_plain_times(-k)}row {r + 1} to row {i + 1}")
                why = ("" if pivot == 1 else
                       f" (Multiplier = entry ÷ pivot = {plain(k * pivot)} ÷ "
                       f"{plain(pivot)} = {plain(k)}.)")
                steps.append(Step.with_matrix(
                    f"Eliminate below the pivot in column {c + 1}",
                    f"The pivot is {plain(pivot)} (row {r + 1}). To make the entry in row "
                    f"{i + 1} zero, {verb}.{why}",
                    M, aug, op, {"rows": [i], "pivot": [r, c]},
                ))
        pivots.append((r, c))
        r += 1
    return pivots


def _backward(M: sp.Matrix, pivots: list[tuple[int, int]], aug: int | None,
              steps: list[Step] | None) -> None:
    """Gauss-Jordan backward phase in place: pivots become 1, zeros above them.

    Works from the bottom pivot up, which avoids extra fraction work.
    """
    for r, c in reversed(pivots):
        pivot = M[r, c]
        if pivot != 1:
            k = simp(1 / pivot)
            _scale(M, r, k)
            if steps is not None:
                steps.append(Step.with_matrix(
                    f"Make the pivot in column {c + 1} equal to 1",
                    f"Divide row {r + 1} by {plain(pivot)} (that is, multiply it by {plain(k)}) "
                    "so the pivot becomes 1.",
                    M, aug, rf"{_R(r)} \to {_times(k, _R(r))}", {"rows": [r], "pivot": [r, c]},
                ))
        for i in range(r):
            if M[i, c] == 0:
                continue
            k = M[i, c]
            _add_multiple(M, i, r, -k)
            if steps is not None:
                op = (rf"{_R(i)} \to {_R(i)} - {_times(k, _R(r))}" if not _neg(k) else
                      rf"{_R(i)} \to {_R(i)} + {_times(-k, _R(r))}")
                verb = (f"subtract {_plain_times(k)}row {r + 1} from row {i + 1}" if not _neg(k) else
                        f"add {_plain_times(-k)}row {r + 1} to row {i + 1}")
                steps.append(Step.with_matrix(
                    f"Eliminate above the pivot in column {c + 1}",
                    f"To make the entry in row {i + 1} above this pivot zero, {verb}.",
                    M, aug, op, {"rows": [i], "pivot": [r, c]},
                ))


# ---------------------------------------------------------------- null spaces


def clear_fractions(v: sp.Matrix) -> tuple[sp.Matrix, bool]:
    """Scale a rational vector to clear fractions: (1/2, 1/3) -> (3, 2). Returns (v, scaled?)."""
    if not all(isinstance(x, sp.Rational) for x in v):
        return v, False
    m = lcm(*[int(x.q) for x in v])
    return (v * m, True) if m != 1 else (v, False)


def read_nullspace(R: sp.Matrix, pivots: list[tuple[int, int]]) -> tuple[list[int], list[sp.Matrix], str]:
    """Solve Rx = 0 for a matrix R in RREF.

    Returns (free columns, basis vectors (one per free variable), LaTeX of the working:
    the equations for the basic variables, then x written as a combination of vectors).
    """
    n = R.cols
    pivot_cols = [c for _, c in pivots]
    free = [j for j in range(n) if j not in pivot_cols]
    xs = [sp.Symbol(f"x_{{{j + 1}}}") for j in range(n)]
    basis = []
    for f in free:
        v = sp.zeros(n, 1)
        v[f] = 1
        for r, c in pivots:
            v[c] = simp(-R[r, f])
        basis.append(v)
    eqs = [f"{tex(xs[c])} = {tex(simp(sum(-R[r, f] * xs[f] for f in free)))}" for r, c in pivots]
    eqs += [rf"{tex(xs[f])} \text{{ is free}}" for f in free]
    if free:
        vec = r"\mathbf{x} = " + " + ".join(tex(xs[f]) + tex(v) for f, v in zip(free, basis))
        working = r",\quad ".join(eqs) + r" \\[4pt] " + vec
    else:
        working = r",\quad ".join(eqs) + r" \\[4pt] \mathbf{x} = \mathbf{0}"
    return free, basis, working


# ---------------------------------------------------------------- systems of equations


def _x(j: int) -> str:
    return f"x_{{{j + 1}}}"


def classify_system(R: sp.Matrix, pivots: list[tuple[int, int]],
                    shown: sp.Matrix | None = None) -> Result:
    """Read the answer off an RREF augmented matrix [A | b].

    `shown` is the last matrix the user saw (REF or RREF); it is only used to
    quote the impossible equation "0 = c" exactly as it appears on screen.
    """
    n_vars = R.cols - 1
    pivot_cols = [c for _, c in pivots]

    if n_vars in pivot_cols:
        row = next(r for r, c in pivots if c == n_vars)
        c_val = (shown if shown is not None else R)[row, n_vars]
        lhs = (" + ".join(f"0{_x(j)}" for j in range(n_vars)) if n_vars <= 4
               else r"0x_1 + \dots + 0x_{%d}" % n_vars)
        return Result(
            summary=(f"The system has no solution (it is inconsistent). Row {row + 1} says "
                     f"0 = {exact_str(c_val)}, which is impossible: the last column "
                     "is a pivot column."),
            latex=rf"{lhs} = {tex(c_val)} \;\Rightarrow\; \text{{no solution}}",
            kind="none",
            data={"pivot_columns": [c + 1 for c in pivot_cols]},
        )

    xs = sp.symbols(f"x1:{n_vars + 1}")
    free = [j for j in range(n_vars) if j not in pivot_cols]

    # Express each basic variable in terms of the free ones.
    values: list[sp.Expr] = list(xs)
    for r, c in pivots:
        values[c] = R[r, n_vars] - sum(R[r, f] * xs[f] for f in free)

    if not free:
        sol = [exact_str(v) for v in values]
        return Result(
            summary="The system has exactly one solution (every variable column has a pivot).",
            latex=r",\quad ".join(f"{_x(j)} = {tex(values[j])}" for j in range(n_vars)),
            kind="unique",
            data={"solution": sol},
        )

    # Infinitely many: equations + vector (parametric) form.
    names = {xs[j]: sp.Symbol(_x(j)) for j in range(n_vars)}
    eqs = [f"{_x(c)} = {sp.latex(values[c].subs(names))}" for _, c in pivots]
    eqs += [rf"{_x(f)} \text{{ is free}}" for f in free]

    particular = sp.Matrix([v.subs({xs[f]: 0 for f in free}) for v in values])
    directions = []
    for f in free:
        directions.append(sp.Matrix([sp.diff(v, xs[f]) for v in values]))
    vec = r"\mathbf{x} = " + sp.latex(particular)
    for f, d in zip(free, directions):
        vec += " + " + _x(f) + sp.latex(d)

    free_names = ", ".join(f"x{f + 1}" for f in free)
    return Result(
        summary=(f"The system has infinitely many solutions. Free variable"
                 f"{'s' if len(free) > 1 else ''}: {free_names} (columns without a pivot)."),
        latex=r"\begin{gathered}" + r",\quad ".join(eqs) + r" \\[6pt] " + vec + r"\end{gathered}",
        kind="infinite",
        data={
            "free_variables": [f"x{f + 1}" for f in free],
            "general": {f"x{j + 1}": str(values[j]) for j in range(n_vars)},
            "particular": [exact_str(v) for v in particular],
            "directions": [[exact_str(v) for v in d] for d in directions],
        },
    )


# ---------------------------------------------------------------- public API


def row_reduce(M: sp.Matrix, mode: str = "rref", augmented: bool = False) -> SolveResult:
    if mode not in ("ref", "rref"):
        raise SolverError(f"Unknown row reduction mode '{mode}'.")
    if augmented and M.cols < 2:
        raise SolverError("An augmented matrix [A | b] needs at least 2 columns "
                          "(at least one for A and one for b).")

    M = M.copy()
    aug = M.cols - 1 if augmented else None
    steps: list[Step] = []
    name = "row echelon form (REF)" if mode == "ref" else "reduced row echelon form (RREF)"
    steps.append(Step.with_matrix(
        "Start",
        (f"This is the augmented matrix [A | b] of a system with {M.cols - 1} unknown"
         f"{'s' if M.cols > 2 else ''}. " if augmented else "This is the starting matrix. ")
        + f"Goal: reach {name} using elementary row operations, working column by column "
          "from left to right.",
        M, aug,
    ))

    pivots = _forward(M, aug, steps)
    ref = M.copy()

    zero_rows = [i for i in range(M.rows) if all(v == 0 for v in M.row(i))]
    pivot_desc = ", ".join(str(c + 1) for _, c in pivots) or "none"
    note = (f" Row{'s' if len(zero_rows) > 1 else ''} "
            f"{', '.join(str(i + 1) for i in zero_rows)} "
            f"{'are' if len(zero_rows) > 1 else 'is'} all zeros: "
            f"{'they give' if len(zero_rows) > 1 else 'it gives'} no information (0 = 0)."
            if zero_rows else "")
    steps.append(Step.with_matrix(
        "Row echelon form reached",
        "Every pivot is to the right of the pivot above it and everything below the pivots "
        f"is zero, so this is an echelon form. Pivot columns: {pivot_desc}.{note}",
        M, aug, highlight={"rows": [], "pivots": [list(p) for p in pivots]},
    ))

    if mode == "rref":
        if not pivots:
            steps.append(Step(
                "Nothing more to do",
                "There are no pivots, so this matrix is already in reduced row echelon form.",
            ))
        else:
            _backward(M, pivots, aug, steps)
            steps.append(Step.with_matrix(
                "Reduced row echelon form reached",
                "Each pivot is 1 and it is the only nonzero entry in its column. "
                "This RREF is unique: any sequence of valid row operations ends here.",
                M, aug, highlight={"rows": [], "pivots": [list(p) for p in pivots]},
            ))
        rref = M
    else:
        rref = ref.copy()
        _backward(rref, pivots, aug, None)  # silently, to read off the solution

    if augmented:
        result = classify_system(rref, pivots, M)
        if mode == "ref" and result.kind != "none":
            result.summary += " (Choose RREF to see the back-substitution steps.)"
    else:
        final = M
        result = Result(
            summary=(f"{'REF' if mode == 'ref' else 'RREF'} found. Rank = {len(pivots)} "
                     f"(the number of pivots). Pivot columns: {pivot_desc}."),
            latex=matrix_latex(final),
            kind="matrix",
            data={"rank": len(pivots), "pivot_columns": [c + 1 for _, c in pivots],
                  "matrix": [[exact_str(v) for v in final.row(i)] for i in range(final.rows)]},
        )
    result.data.setdefault("ref", [[exact_str(v) for v in ref.row(i)] for i in range(ref.rows)])
    result.data.setdefault("rref", [[exact_str(v) for v in rref.row(i)] for i in range(rref.rows)])

    return SolveResult(operation=mode, input_latex=steps[0].latex or "", steps=steps,
                       result=result)


def solve_ref(M: sp.Matrix, augmented: bool = False) -> SolveResult:
    return row_reduce(M, "ref", augmented)


def solve_rref(M: sp.Matrix, augmented: bool = False) -> SolveResult:
    return row_reduce(M, "rref", augmented)
