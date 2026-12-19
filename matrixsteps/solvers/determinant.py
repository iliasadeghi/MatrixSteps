"""Determinant, step by step.

- 1x1: det [a] = a.
- 2x2: the formula ad - bc.
- 3x3: cofactor (Laplace) expansion along the row or column with the most zeros.
- 4x4 and 5x5: row reduction to an upper triangular matrix, keeping track of
  how each row operation changes the determinant, then multiply the diagonal.
  (Cofactor expansion of a 5x5 needs up to 60 2x2 determinants: too long to read.)

The row-operation rules used:
    swap two rows                     -> determinant changes sign
    add a multiple of one row to another -> determinant unchanged
    (scaling a row by k multiplies the determinant by k; we never need it)
"""

from __future__ import annotations

import sympy as sp

from ..steps import (Result, SolveResult, SolverError, Step, det_latex, exact_str,
                     matrix_latex, paren, signed_sum, tex)
from .row_reduction import _forward  # shared Gaussian elimination (records the steps)


# ---------------------------------------------------------------- 2x2


def _two_by_two(M: sp.Matrix) -> tuple[sp.Expr, str]:
    """Return (value, LaTeX of the working '(a)(d) - (b)(c) = ... = value')."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    # expand() matters when entries contain λ: (1-λ)(4-λ) -> λ² - 5λ + 4.
    p1, p2 = sp.expand(a * d), sp.expand(b * c)
    is_nonneg_number = p2.is_number and p2.is_extended_real and p2 >= 0
    second = tex(p2) if is_nonneg_number else paren(p2)
    value = sp.expand(p1 - p2)
    work = rf"{paren(a)}{paren(d)} - {paren(b)}{paren(c)} = {tex(p1)} - {second} = {tex(value)}"
    return value, work


def _solve_2x2(M: sp.Matrix, steps: list[Step], name: str = r"\det A") -> sp.Expr:
    value, work = _two_by_two(M)
    steps.append(Step(
        "Use the 2×2 formula",
        "For a 2×2 matrix [a b; c d], the determinant is ad − bc: multiply the main "
        "diagonal (top-left to bottom-right), then subtract the product of the other diagonal.",
        latex=name + " = " + det_latex(M) + " = " + work,
    ))
    return value


# ---------------------------------------------------------------- 3x3 cofactor expansion


def _best_line(M: sp.Matrix) -> tuple[str, int]:
    """The row or column with the most zeros (ties: rows first, then lower index)."""
    best = ("row", 0)
    best_zeros = -1
    for kind in ("row", "col"):
        for k in range(M.rows):
            line = M.row(k) if kind == "row" else M.col(k)
            zeros = sum(1 for v in line if v == 0)
            if zeros > best_zeros:
                best, best_zeros = (kind, k), zeros
    return best


def _solve_cofactor(M: sp.Matrix, steps: list[Step], name: str = r"\det A",
                    name_txt: str = "det A") -> sp.Expr:
    n = M.rows
    kind, k = _best_line(M)
    positions = [(k, j) for j in range(n)] if kind == "row" else [(i, k) for i in range(n)]
    line_name = f"row {k + 1}" if kind == "row" else f"column {k + 1}"
    zeros = sum(1 for i, j in positions if M[i, j] == 0)

    why = (f"{line_name.capitalize()} has the most zeros ({zeros}), and every zero entry "
           "means one less 2×2 determinant to compute."
           if zeros else
           "No row or column has a zero, so we expand along row 1 (any row or column "
           "gives the same answer).")
    signs = r"\begin{bmatrix} + & - & + \\ - & + & - \\ + & - & + \end{bmatrix}"
    steps.append(Step(
        f"Choose to expand along {line_name}",
        f"Cofactor expansion: {name_txt} = Σ (entry) × (its cofactor), along any one row or column. "
        f"{why} The cofactor of entry (i, j) is C_ij = (−1)^(i+j) · M_ij, where the minor "
        "M_ij is the determinant left after deleting row i and column j. "
        "The signs (−1)^(i+j) follow a checkerboard:",
        latex=signs,
        highlight={"rows": [k]} if kind == "row" else {"cols": [k]},
    ))

    general = " + ".join(f"a_{{{i + 1}{j + 1}}}C_{{{i + 1}{j + 1}}}" for i, j in positions)
    concrete = " + ".join(f"{paren(M[i, j])}C_{{{i + 1}{j + 1}}}" for i, j in positions)
    skip = (" Entries equal to 0 contribute nothing, so their cofactors are not needed."
            if zeros else "")
    steps.append(Step(
        "Write the expansion",
        f"Multiply each entry of {line_name} by its cofactor and add.{skip}",
        latex=r"\begin{aligned} " + name + r" &= " + general + r" \\ &= " + concrete + r"\end{aligned}",
    ))

    products = []
    for i, j in positions:
        a = M[i, j]
        if a == 0:
            continue
        minor = M.copy()
        minor.row_del(i)
        minor.col_del(j)
        m_val, work = _two_by_two(minor)
        sign = (-1) ** (i + j)
        cof = sp.expand(sign * m_val)
        sign_text = "+" if sign == 1 else "−"
        idx = f"{i + 1}{j + 1}"
        cof_work = (rf"C_{{{idx}}} = (-1)^{{{i + 1}+{j + 1}}} M_{{{idx}}} = "
                    + (tex(m_val) if sign == 1 else rf"-{paren(m_val)}")
                    + f" = {tex(cof)}")
        steps.append(Step(
            f"Cofactor C{idx}",
            f"Delete row {i + 1} and column {j + 1} to get the minor M{idx}, a 2×2 determinant. "
            f"Position ({i + 1}, {j + 1}) has sign {sign_text}, so C{idx} = {sign_text}M{idx}.",
            latex=(r"\begin{gathered}" + rf"M_{{{idx}}} = " + det_latex(minor) + " = " + work
                   + r" \\ " + cof_work + r"\end{gathered}"),
        ))
        products.append((a, cof, idx))

    if not products:  # the whole line is zero
        steps.append(Step(
            "Add up the terms",
            f"Every entry of {line_name} is 0, so every term is 0.",
            latex=name + " = 0",
        ))
        return sp.Integer(0)

    terms = [sp.expand(a * c) for a, c, _ in products]
    total = sp.expand(sum(terms))
    written = " + ".join(f"{paren(a)}{paren(c)}" for a, c, _ in products)
    latex = name + " = " + written
    if len(terms) > 1:
        latex += " = " + signed_sum(terms)
    latex += " = " + tex(total)
    steps.append(Step(
        "Add up the terms",
        "Multiply each nonzero entry by its cofactor and add the results.",
        latex=latex,
    ))
    return total


# ---------------------------------------------------------------- 4x4+ row reduction


def _solve_row_reduction(M: sp.Matrix, steps: list[Step]) -> sp.Expr:
    steps.append(Step(
        "Plan: row reduce to a triangular matrix",
        f"Cofactor expansion of a {M.rows}×{M.rows} matrix would take many 2×2 determinants, "
        "so we row reduce instead. The rules: swapping two rows changes the sign of the "
        "determinant; adding a multiple of one row to another does not change it. Once the "
        "matrix is upper triangular, its determinant is the product of the diagonal entries.",
    ))

    work = M.copy()
    first_new = len(steps)
    _forward(work, None, steps)

    # Add the determinant bookkeeping to each recorded row operation.
    swaps = 0
    for s in steps[first_new:]:
        op = s.operation_latex or ""
        if r"\leftrightarrow" in op:
            swaps += 1
            sign = "−" if swaps % 2 else ""
            s.description += (" Swapping two rows changes the sign of the determinant, "
                              f"so now det A = {sign}det(this matrix).")
        elif op:
            s.description += " This kind of row operation does not change the determinant."
        else:  # "column has no pivot"
            s.description += (" That leaves a 0 on the diagonal, so the determinant will be 0: "
                              "the matrix is singular.")

    diag = [work[i, i] for i in range(work.rows)]
    product = sp.Mul(*diag)
    value = (-1) ** swaps * product
    sign_tex = "" if swaps == 0 else (rf"(-1)^{{{swaps}}} \cdot " if swaps > 1 else "-")
    factors = "".join(paren(d) for d in diag)
    latex = r"\det A = " + sign_tex + factors
    if swaps > 1:
        latex += " = " + sign_tex + paren(product)
    elif swaps == 1 and len(diag) > 1:
        latex += " = -" + paren(product)
    latex += " = " + tex(value)
    swap_text = ("no row swaps were made, so the sign stays the same" if swaps == 0 else
                 f"there {'was 1 row swap' if swaps == 1 else f'were {swaps} row swaps'}, so "
                 f"multiply by (−1)^{swaps} = {(-1) ** swaps}")
    steps.append(Step.with_matrix(
        "Multiply the diagonal entries",
        "The matrix is now upper triangular (all zeros below the diagonal). Its determinant is "
        f"the product of the diagonal entries, and {swap_text}.",
        work, highlight={"rows": [], "pivots": [[i, i] for i in range(work.rows)]},
    ))
    steps.append(Step("Result", "Putting it together:", latex=latex))
    return value


# ---------------------------------------------------------------- public API


def solve_determinant(M: sp.Matrix) -> SolveResult:
    if M.rows != M.cols:
        raise SolverError(
            f"The determinant is only defined for square matrices (you entered "
            f"{M.rows}×{M.cols}). Make the number of rows and columns equal."
        )
    n = M.rows
    steps: list[Step] = [Step(
        "Start",
        f"We want the determinant of this {n}×{n} matrix, written det A or with vertical bars.",
        latex=r"\det A = " + det_latex(M),
        matrix=[[exact_str(v) for v in M.row(i)] for i in range(n)],
    )]

    if n == 1:
        value = M[0, 0]
        steps.append(Step("1×1 matrix", "The determinant of a 1×1 matrix is its only entry.",
                          latex=rf"\det A = {tex(value)}"))
        method = "single entry"
    elif n == 2:
        value = _solve_2x2(M, steps)
        method = "2×2 formula"
    elif n == 3:
        value = _solve_cofactor(M, steps)
        method = "cofactor expansion"
    else:
        value = _solve_row_reduction(M, steps)
        method = "row reduction"

    value = sp.nsimplify(value)
    singular = value == 0
    summary = (f"det A = {exact_str(value)}. "
               + ("Since the determinant is 0, A is singular: it has no inverse, its columns "
                  "are linearly dependent, and Ax = b does not have a unique solution."
                  if singular else
                  "Since the determinant is not 0, A is invertible and Ax = b has exactly "
                  "one solution for every b."))
    return SolveResult(
        operation="det",
        input_latex=matrix_latex(M),
        steps=steps,
        result=Result(
            summary=summary,
            latex=rf"\det A = {tex(value)}",
            kind="singular" if singular else "value",
            data={"determinant": exact_str(value), "singular": bool(singular), "method": method},
        ),
    )
