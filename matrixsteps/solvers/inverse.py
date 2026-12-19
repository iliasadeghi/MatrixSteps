"""Matrix inverse by row reducing [A | I].

Why it works: each row operation is multiplication by an elementary matrix E.
If E_k ... E_1 A = I, then E_k ... E_1 = A^{-1}, and applying the same operations
to I produces exactly E_k ... E_1 I = A^{-1}. So [A | I] ~ [I | A^{-1}].
If A cannot be reduced to I (a column without a pivot), A is not invertible.
"""

from __future__ import annotations

import sympy as sp

from ..steps import Result, SolveResult, SolverError, Step, exact_str, matrix_latex, plain, tex
from .row_reduction import _backward, _forward


def solve_inverse(A: sp.Matrix) -> SolveResult:
    if A.rows != A.cols:
        raise SolverError(
            f"Only square matrices can have an inverse (you entered {A.rows}×{A.cols}). "
            "Make the number of rows and columns equal."
        )
    n = A.rows
    M = A.row_join(sp.eye(n))
    steps: list[Step] = [Step.with_matrix(
        "Start: write [A | I]",
        f"Put the {n}×{n} identity matrix next to A. Row reduce the left half to I; the same "
        "row operations turn the right half into A⁻¹. (Each row operation is multiplying by an "
        "elementary matrix, and the product of all of them is A⁻¹.)",
        M, n,
    )]

    pivots = _forward(M, n, steps, search_cols=n, system=False)

    if len(pivots) < n:
        missing = [c + 1 for c in range(n) if c not in [pc for _, pc in pivots]]
        steps.append(Step.with_matrix(
            "A is not invertible",
            f"Column{'s' if len(missing) > 1 else ''} {', '.join(map(str, missing))} of A "
            f"{'have' if len(missing) > 1 else 'has'} no pivot, so the left half has a row of "
            f"zeros and can never become I. Only {len(pivots)} of {n} columns have pivots "
            f"(rank {len(pivots)} < {n}). So A is singular: det A = 0 and A⁻¹ does not exist.",
            M, n, highlight={"rows": list(range(len(pivots), n)), "pivots": [list(p) for p in pivots]},
        ))
        return SolveResult(
            operation="inverse", input_latex=matrix_latex(A), steps=steps,
            result=Result(
                summary=(f"A is not invertible (singular): row reduction gives only {len(pivots)} "
                         f"pivot{'s' if len(pivots) != 1 else ''} for a {n}×{n} matrix, "
                         "so det A = 0."),
                latex=r"A^{-1} \text{ does not exist} \quad (\det A = 0)",
                kind="singular",
                data={"invertible": False, "rank": len(pivots)},
            ),
        )

    steps.append(Step.with_matrix(
        "Every column of A has a pivot",
        f"All {n} columns of A have a pivot, so A is invertible. Now clear above the pivots and "
        "make them 1 (Gauss-Jordan).",
        M, n, highlight={"rows": [], "pivots": [list(p) for p in pivots]},
    ))
    _backward(M, pivots, n, steps)

    inv = M[:, n:]
    steps.append(Step.with_matrix(
        "Read off the inverse",
        "The left half is now I, so the right half is A⁻¹.",
        M, n, highlight={"rows": [], "cols": list(range(n, 2 * n))},
    ))
    if n == 2:
        a, b, c, d = A
        det = a * d - b * c
        steps.append(Step(
            "Check with the 2×2 formula",
            f"For a 2×2 matrix there is a shortcut: A⁻¹ = (1/det A)·[d −b; −c a], with "
            f"det A = {plain(det)}. It gives the same answer.",
            latex=(r"A^{-1} = \frac{1}{" + tex(det) + r"}" + matrix_latex(sp.Matrix([[d, -b], [-c, a]]))
                   + " = " + matrix_latex(inv)),
        ))
    steps.append(Step(
        "Check: A A⁻¹ = I",
        "Multiplying A by the answer gives the identity, so the inverse is correct.",
        latex=matrix_latex(A) + matrix_latex(inv) + " = " + matrix_latex(A * inv),
    ))
    return SolveResult(
        operation="inverse", input_latex=matrix_latex(A), steps=steps,
        result=Result(
            summary=f"A is invertible. Its inverse is shown below (det A = {plain(A.det())}).",
            latex=r"A^{-1} = " + matrix_latex(inv),
            kind="matrix",
            data={"invertible": True,
                  "inverse": [[exact_str(v) for v in inv.row(i)] for i in range(n)]},
        ),
    )
