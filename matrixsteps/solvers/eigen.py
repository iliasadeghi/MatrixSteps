"""Eigenvalues and eigenvectors, step by step.

The method a first course teaches:
1. Av = λv with v ≠ 0  <=>  (A − λI)v = 0 has a nonzero solution  <=>  det(A − λI) = 0.
2. Expand det(A − λI): the characteristic polynomial p(λ).
3. Its roots are the eigenvalues (they may be irrational or complex).
4. For each eigenvalue, row reduce A − λI: the null space is the eigenspace,
   and a basis of it gives the eigenvectors.
"""

from __future__ import annotations

import numpy as np

import sympy as sp

from ..steps import (Result, SolveResult, SolverError, Step, exact_str, matrix_latex,
                     plain, simp, tex)
from .determinant import _solve_2x2, _solve_cofactor
from .row_reduction import _backward, _forward, clear_fractions, read_nullspace

LAM = sp.Symbol("lambda")
NAME = r"\det(A - \lambda I)"
NAME_TXT = "det(A − λI)"


# ---------------------------------------------------------------- characteristic polynomial


def _is_triangular(M: sp.Matrix) -> bool:
    return M.is_upper or M.is_lower


def _char_poly(A: sp.Matrix, B: sp.Matrix, steps: list[Step]) -> sp.Expr:
    """Expand det(B), B = A − λI, recording the work. Returns p(λ) expanded."""
    n = A.rows
    if _is_triangular(A) and n > 1:
        diag = [B[i, i] for i in range(n)]
        p = sp.expand(sp.Mul(*diag))
        steps.append(Step(
            "A − λI is triangular",
            "A − λI is triangular, so its determinant is just the product of the diagonal "
            "entries. (So the eigenvalues of a triangular matrix are its diagonal entries.)",
            latex=NAME + " = " + "".join(r"\left(" + tex(d) + r"\right)" for d in diag)
                  + " = " + tex(p),
        ))
        return p
    if n == 1:
        p = B[0, 0]
        steps.append(Step("1×1 determinant", "A 1×1 determinant is its only entry.",
                          latex=NAME + " = " + tex(p)))
        return p
    if n == 2:
        p = _solve_2x2(B, steps, NAME)
        tr, det = A.trace(), A.det()
        steps[-1].description += (
            f" Shortcut you can use to check a 2×2: p(λ) = λ² − (trace A)λ + det A, "
            f"with trace A = {plain(tr)} and det A = {plain(det)}."
        )
        return sp.expand(p)
    if n == 3:
        return sp.expand(_solve_cofactor(B, steps, NAME, NAME_TXT))

    p = sp.expand(B.det(method="berkowitz"))
    steps.append(Step(
        f"Expand the {n}×{n} determinant",
        f"Expanding a {n}×{n} determinant by cofactors needs {n} determinants of size "
        f"{n - 1}×{n - 1}, each with their own cofactors: too long to show every term, so "
        "here is the result. Two quick checks you can do by hand: the constant term is "
        f"p(0) = det A = {plain(A.det())}, and the coefficient of λ^{n - 1} is "
        f"(−1)^{n - 1} · trace A = {plain((-1) ** (n - 1) * A.trace())}.",
        latex=NAME + " = " + tex(p),
    ))
    return p


# ---------------------------------------------------------------- roots


def _sort_key(v: sp.Expr):
    c = complex(sp.N(v))
    return (abs(c.imag) > 1e-12, c.real, c.imag)


def _quadratic_steps(p: sp.Expr, steps: list[Step]) -> None:
    """Show the quadratic formula for each degree-2 factor that has no rational roots."""
    _, factors = sp.factor_list(p, LAM)
    for fac, _mult in factors:
        poly = sp.Poly(fac, LAM)
        if poly.degree() != 2:
            continue
        a, b, c = poly.all_coeffs()
        D = b ** 2 - 4 * a * c
        roots = [simp((-b + s * sp.sqrt(D)) / (2 * a)) for s in (1, -1)]
        if D < 0:
            why = (f"The discriminant b² − 4ac = {plain(D)} is negative, so the roots are "
                   f"complex: √({plain(D)}) = {plain(sp.sqrt(D))}. A real matrix can have "
                   "complex eigenvalues; they come in conjugate pairs a ± bi.")
        else:
            why = (f"The discriminant b² − 4ac = {plain(D)} is not a perfect square, so "
                   "the roots are irrational.")
        steps.append(Step(
            "Solve the quadratic factor",
            f"This factor does not split into nice linear factors, so use the quadratic "
            f"formula with a = {plain(a)}, b = {plain(b)}, c = {plain(c)}. {why}",
            latex=(tex(fac) + r" = 0 \;\Rightarrow\; \lambda = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}"
                   + r" = \frac{" + tex(-b) + r" \pm \sqrt{" + tex(D) + r"}}{" + tex(2 * a) + "}"
                   + " = " + r",\; ".join(tex(r) for r in roots)),
        ))


# ---------------------------------------------------------------- eigenvectors


def _eigenspace(A: sp.Matrix, lam: sp.Expr, label: str, steps: list[Step]) -> list[sp.Matrix]:
    n = A.rows
    B = (A - lam * sp.eye(n)).applyfunc(simp)
    steps.append(Step.with_matrix(
        f"{label}: form A − ({plain(lam)})I",
        f"Put λ = {plain(lam)} into A − λI. The eigenvectors for this eigenvalue are the "
        "nonzero solutions of (A − λI)x = 0, so we row reduce this matrix. (The right-hand "
        "side is all zeros and stays zero, so we leave it out.)",
        B,
    ))
    work = B.copy()
    first = len(steps)
    pivots = _forward(work, None, steps)
    _backward(work, pivots, None, steps)
    for s in steps[first:]:
        s.title = f"{label}: {s.title}"

    free, basis, working = read_nullspace(work, pivots)
    if not free:  # only if exact zero-testing failed on a very messy number
        basis = [v.applyfunc(simp) for v in (A - lam * sp.eye(n)).nullspace(simplify=True)]
        note = " (computed directly: the entries were too messy to reduce by hand.)"
        eq_latex = ""
    else:
        note = ""
        eq_latex = working + r" \\[4pt] "

    scaled_any = False
    nice_basis = []
    for v in basis:
        w, scaled = clear_fractions(v)
        nice_basis.append(w)
        scaled_any |= scaled

    free_txt = ", ".join(f"x{f + 1}" for f in free)
    desc = ((f"Read the solution off the RREF: {free_txt} "
             f"{'is a free variable' if len(free) == 1 else 'are free variables'}, and each "
             "free variable gives one basis vector of the eigenspace." if free else "") + note)
    if scaled_any:
        desc += (" Any nonzero multiple of an eigenvector is also an eigenvector, so we "
                 "multiplied to clear the fractions.")
    basis_tex = r",\; ".join(tex(v) for v in nice_basis)
    steps.append(Step(
        f"{label}: eigenvectors",
        desc,
        latex=(r"\begin{gathered}" + eq_latex + r"E_{" + tex(lam) + r"} = \operatorname{span}\left\{"
               + basis_tex + r"\right\}\end{gathered}"),
    ))
    return nice_basis


# ---------------------------------------------------------------- public API


def solve_eigen(A: sp.Matrix) -> SolveResult:
    if A.rows != A.cols:
        raise SolverError(
            f"Eigenvalues are only defined for square matrices (you entered "
            f"{A.rows}×{A.cols}): Av and λv must have the same size. Make the number of rows "
            "and columns equal."
        )
    n = A.rows
    steps: list[Step] = [Step.with_matrix(
        "Start",
        "We want numbers λ (eigenvalues) and nonzero vectors v (eigenvectors) with Av = λv. "
        "Rewrite it as (A − λI)v = 0. A nonzero solution v exists exactly when A − λI is "
        "not invertible, that is, when det(A − λI) = 0.",
        A,
    )]

    B = A - LAM * sp.eye(n)
    steps.append(Step(
        "Form A − λI",
        "Subtract λ from every diagonal entry of A (λI has λ on the diagonal and 0 elsewhere).",
        latex=r"A - \lambda I = " + matrix_latex(B),
    ))

    p = _char_poly(A, B, steps)
    factored = sp.factor(p)
    fact_tex = "" if factored == p else " = " + tex(factored)
    steps.append(Step(
        "The characteristic polynomial",
        "p(λ) = det(A − λI) is the characteristic polynomial. The eigenvalues are the "
        "solutions of p(λ) = 0. Factoring makes them easy to read off. (By hand: try the "
        "integer divisors of the constant term as roots, which is the Rational Root Theorem, "
        "then divide them out.)",
        latex=r"p(\lambda) = " + tex(p) + fact_tex,
    ))

    roots, approx = _find_roots(p, steps)
    eigenvalues = sorted(roots, key=_sort_key)
    is_complex = any(not v.is_real for v in eigenvalues)

    def show(v):  # what the student sees: 6 significant digits for decimals
        return sp.N(v, 6) if v in approx else v

    def eq(v):
        return r"\approx" if v in approx else "="

    lines = [rf"\lambda_{{{k + 1}}} {eq(v)} {tex(show(v))}"
             + (rf" \quad \text{{(multiplicity {roots[v]})}}" if roots[v] > 1 else "")
             for k, v in enumerate(eigenvalues)]
    steps.append(Step(
        "The eigenvalues",
        "Each root of p(λ) is an eigenvalue. The algebraic multiplicity of an eigenvalue is how "
        "many times it is a root. "
        f"The multiplicities add up to {n}, the size of A. Check: the eigenvalues add up to trace A = "
        f"{plain(A.trace())} and multiply to det A = {plain(A.det())}.",
        latex=r"\begin{gathered}" + r" \\ ".join(lines) + r"\end{gathered}",
    ))

    info = []
    for k, lam in enumerate(eigenvalues):
        if lam in approx:
            label = f"λ{k + 1} ≈ {plain(show(lam))}"
            basis = _numeric_eigenspace(A, lam, label, steps)
        else:
            label = f"λ{k + 1} = {plain(lam)}"
            basis = _eigenspace(A, lam, label, steps)
        alg, geo = roots[lam], len(basis)
        if alg > 1 or geo < alg:
            steps[-1].description += (
                f" Algebraic multiplicity {alg}, geometric multiplicity {geo} "
                "(the number of independent eigenvectors)."
                + (" Fewer eigenvectors than the multiplicity: A is not diagonalizable."
                   if geo < alg else "")
            )
        if not lam.is_real and all(x.is_real for x in A):
            steps[-1].description += (
                " For a real matrix, the eigenvector of the conjugate eigenvalue is the "
                "conjugate of this vector.")
        info.append({
            "value": exact_str(lam),
            "latex": tex(show(lam)),
            "approximate": lam in approx,
            "algebraic_multiplicity": alg,
            "geometric_multiplicity": geo,
            "eigenvectors": [[exact_str(x) for x in v] for v in basis],
        })

    diagonalizable = all(e["geometric_multiplicity"] == e["algebraic_multiplicity"] for e in info)
    values_txt = ", ".join(("≈ " if v in approx else "") + plain(show(v))
                           + (f" (×{roots[v]})" if roots[v] > 1 else "") for v in eigenvalues)
    summary = f"Eigenvalues: {values_txt}. "
    if diagonalizable:
        summary += ("A has enough independent eigenvectors to be diagonalizable"
                    + (" (over the complex numbers)." if is_complex else "."))
    else:
        summary += ("A is not diagonalizable: some eigenvalue has fewer independent "
                    "eigenvectors than its multiplicity.")
    if approx:
        summary += " Values marked ≈ are decimal approximations."
    result_lines = []
    for k, (lam, vecs) in enumerate(zip(eigenvalues, info)):
        vectors = [sp.Matrix([sp.sympify(x) for x in v]) for v in vecs["eigenvectors"]]
        vec_tex = r",\; ".join(tex(v.evalf(6) if lam in approx else v) for v in vectors)
        result_lines.append(rf"\lambda_{{{k + 1}}} {eq(lam)} {tex(show(lam))}: & \quad " + vec_tex)
    return SolveResult(
        operation="eigen",
        input_latex=matrix_latex(A),
        steps=steps,
        result=Result(
            summary=summary,
            latex=r"\begin{aligned}" + r" \\[6pt] ".join(result_lines) + r"\end{aligned}",
            kind="eigen",
            data={
                "characteristic_polynomial": str(p).replace("lambda", "λ"),
                "characteristic_polynomial_latex": tex(p),
                "eigenvalues": info,
                "diagonalizable": diagonalizable,
                "complex": is_complex,
            },
        ),
    )


# ---------------------------------------------------------------- roots of p(λ)


def _find_roots(p: sp.Expr, steps: list[Step]) -> tuple[dict, set]:
    """Roots of p with multiplicities, factor by factor.

    Linear and quadratic factors give exact roots (shown with the quadratic formula).
    An irreducible factor of degree 3 or more has no rational roots, and its exact roots
    (cubic formula) are unreadable, so those roots are given as decimals.
    Returns (roots: value -> multiplicity, approx: the set of decimal roots).
    """
    _quadratic_steps(p, steps)
    _, factors = sp.factor_list(p, LAM)
    roots: dict = {}
    approx: set = set()
    for fac, mult in factors:
        poly = sp.Poly(fac, LAM)
        if poly.degree() <= 2:
            for r, m in sp.roots(poly).items():
                r = simp(r)
                roots[r] = roots.get(r, 0) + m * mult
            continue
        decimals = poly.nroots(n=15)
        for r in decimals:
            roots[r] = mult
            approx.add(r)
        exact = {3: "Its exact roots come from the cubic formula, but they are far too messy to use",
                 4: "Its exact roots come from the quartic formula, but they are far too messy to use"
                 }.get(poly.degree(), "For degree 5 there is no general formula for the roots at all")
        steps.append(Step(
            f"Roots of the degree-{poly.degree()} factor",
            "This factor has no rational roots (none of the candidates from the Rational Root "
            f"Theorem work), so it cannot be factored further with nice numbers. {exact}, so we "
            "find the roots numerically and round them.",
            latex=tex(fac) + r" = 0 \;\Rightarrow\; \lambda \approx "
                  + r",\; ".join(tex(sp.N(r, 6)) for r in decimals),
        ))
    return roots, approx


def _numeric_eigenspace(A: sp.Matrix, lam: sp.Expr, label: str, steps: list[Step]) -> list[sp.Matrix]:
    """Eigenvectors for a decimal eigenvalue, computed numerically with NumPy (SVD)."""
    n = A.rows
    M = np.array(A.tolist(), dtype=complex) - complex(lam) * np.eye(n)
    _, s, vh = np.linalg.svd(M)
    tol = 1e-8 * max(1.0, s[0])
    dim = max(1, int(np.sum(s <= tol)))
    basis = []
    for row in vh[n - dim:]:
        v = row.conj()
        v = v / v[np.argmax(np.abs(v))]  # largest entry becomes 1
        entries = []
        for z in v:
            # Keep precision in result.data. Rounding small entries to zero here
            # can make the returned vector fail the Av = lambda v check.
            real = sp.Float(float(z.real), 16) if z.real else sp.S.Zero
            imag = sp.Float(float(z.imag), 16) if z.imag else sp.S.Zero
            entries.append(real + sp.I * imag)
        basis.append(sp.Matrix(entries))
    lam6 = sp.N(lam, 6)
    steps.append(Step(
        f"{label}: eigenvector (approximate)",
        "This eigenvalue is only known as a rounded decimal, so exact row reduction does not "
        "work: rounding errors hide the zero row that should appear. Instead the null space of "
        "A − λI was computed numerically. The vector is scaled so its largest entry is 1, and "
        "shown to 6 significant digits. You can check it: Av ≈ λv.",
        latex=(r"E_{" + tex(lam6) + r"} \approx \operatorname{span}\left\{"
               + r",\; ".join(tex(v.evalf(6)) for v in basis) + r"\right\}"),
    ))
    return basis
