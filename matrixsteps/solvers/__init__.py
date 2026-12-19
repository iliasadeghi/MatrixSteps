"""Registry: operation name -> solver function.

Each solver takes an exact sympy Matrix (plus options) and returns a SolveResult.
"""

from .determinant import solve_determinant
from .eigen import solve_eigen
from .inverse import solve_inverse
from .rank_nullspace import solve_nullspace, solve_rank
from .row_reduction import solve_ref, solve_rref

SOLVERS = {
    "ref": solve_ref,
    "rref": solve_rref,
    "det": solve_determinant,
    "eigen": solve_eigen,
    "inverse": solve_inverse,
    "rank": solve_rank,
    "nullspace": solve_nullspace,
}

# Operations where the last column can be b in [A | b].
SUPPORTS_AUGMENTED = {"ref", "rref"}
