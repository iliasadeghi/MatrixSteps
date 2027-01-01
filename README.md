# MatrixSteps

[Try MatrixSteps online](https://matrixsteps.vercel.app/) · [Windows downloads](https://github.com/iliasadeghi/MatrixSteps/releases)

A step-by-step linear algebra solver for first-year students. Enter a matrix,
pick an operation, and see every step with a short explanation, the way a
tutor would write it on a whiteboard. Rational calculations use **exact fractions**. For some
eigenvalues and eigenvectors, the solver labels numerical approximations and
rounds only the displayed results.

**Available now:**
- Row reduction to REF (Gaussian elimination) and RREF (Gauss-Jordan),
  including augmented systems `[A | b]` with one solution, infinitely many
  solutions or no solution.
- Determinant: the ad − bc formula for 2×2, cofactor expansion for 3×3
  (along the row or column with the most zeros), and row reduction to
  triangular form for 4×4 and 5×5 (tracking the sign change of each row swap).
- Eigenvalues and eigenvectors: A − λI, det(A − λI) expanded step by step
  (2×2 and 3×3), the characteristic polynomial and its factored form, the
  quadratic formula for irrational or complex roots, then the row reduction of
  A − λI for each eigenvalue and a basis of its eigenspace. It also says
  whether A is diagonalizable.
- Inverse: row reduce `[A | I]` to `[I | A⁻¹]`, or stop and explain why A is
  singular. Checked with A·A⁻¹ = I (and with the 2×2 shortcut formula).
- Rank: count the pivots of an echelon form, with bases for Col A (pivot
  columns of the original A) and Row A, and the Rank-Nullity Theorem.
- Null space: RREF of A, the free variables, and a basis of Nul A.

## Practice mode

Open **Practice** in the calculator and choose Easy, Medium or Hard.
Each round gives you five random questions. Focus on determinants, linear
systems, rank, nullity, RREF, inverses or eigenvalues. **Mixed round**
chooses five different topics.

- Try two hints per question for free. You can retry as often as you like.
- Enter exact answers. For example, `0.5` and `2/4` are both accepted for
  `1/2`. Eigenvalues can go in any order. Matrix feedback marks the entries
  to revisit.
- Earn 10 points on the first try or 5 after a retry. A blank box or a
  formatting mistake costs no points. **Show answer** lets you review a
  worked solution for 0 points and resets your streak.
- At the end, review your score, first-try accuracy and longest streak.
  Scores stay in the current page and reset on reload. No account is needed.

## Exploring a solution

Choose an example or solve your own matrix. Use **Next** and **Previous**
to follow one step at a time. The left and right arrow keys also work when
a viewer button has focus. For row operations, compare the two matrices.
Teal marks pivots and yellow marks changed entries. **Show all steps**
opens the full solution. Switch back to continue from the same step.

## Working with the grid

Enter up to five rows and five coefficient columns. For REF or RREF, check
**Augmented** and count the right side in **Columns**. Choose 6 for a system
with five unknowns. A one-column matrix cannot be augmented. You can type up
to 64 characters in a cell, including fractions and a pasted minus sign (−).
Blank cells in the grid mean zero.

Edits hide the previous answer and cancel any pending result. Resizing keeps
hidden cells available if you expand the grid again. **Clear** or a new example
resets the entire grid, including hidden cells.

## Run the Windows .exe (no Python needed)

Download `MatrixSteps.exe` from the repository's **Releases** page and
double-click it. A console window opens and your browser shows the app
(on http://127.0.0.1:8000, or another free port if 8000 is busy). Close the
console window to stop it. Older releases can differ from this branch.

To build the .exe yourself:

```powershell
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python -m PyInstaller MatrixSteps.spec --noconfirm
```

The result is `dist\MatrixSteps.exe`.

## Setup for development (Windows, Python 3.11+)

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.venv\Scripts\python -m matrixsteps
```

This starts the server and opens your browser. (Or run the server alone with
`.venv\Scripts\python -m uvicorn matrixsteps.api:app --port 8000`.)

The local app and Windows builds from this branch work offline after setup.
KaTeX, its math fonts, Rubik and Roboto are [bundled locally](static/vendor/README.md).
The hosted demo still needs a connection to its solver.

Add `--reload --reload-dir matrixsteps` to restart the server automatically when you edit the code.
On Windows the reload sometimes hangs; if the page stops responding,
stop the server (Ctrl+C) and start it again.

## Tests

Run the solver and API tests from the project root.

```powershell
.venv\Scripts\python -m pytest -q --ignore=tests/browser
```

The tests check every final answer against SymPy's own functions
(`Matrix.rref()`, `linsolve`), check that each intermediate matrix is
row-equivalent to the input, and cross-check random systems with NumPy.

For the optional browser suite, install Playwright and its test browser once.
The tests serve the app in memory and reject external requests.

```powershell
.venv\Scripts\python -m pip install -r tests/browser/requirements.txt
.venv\Scripts\python -m playwright install chromium
.venv\Scripts\python -m pytest -q tests/browser
```

GitHub Actions runs the solver and API suites on Python 3.11 and 3.14 and
checks the interface in Chromium on Python 3.14.

## Example inputs

Entries can be integers (`-3`), fractions (`1/2`) or decimals (`0.25`, read as
exactly 1/4). Tick **Augmented [A | b]** to treat the last column as `b`.

| What it shows | Matrix (rows separated by `;`) | Augmented | Expected answer |
|---|---|---|---|
| One solution | `2 1 -1 8; -3 -1 2 -11; -2 1 2 -3` | yes | x1 = 2, x2 = 3, x3 = -1 |
| Infinitely many | `1 2 -1 3; 2 5 1 8; 3 7 0 11` | yes | x3 free; x1 = 7x3 - 1, x2 = 2 - 3x3 |
| No solution | `1 1 2; 2 2 5` | yes | row 2 becomes 0 = 1 |
| Row swap needed | `0 2 1; 1 1 1; 2 0 3` | no | RREF = identity, rank 3 |
| Fractions and decimals | `1/2 0.25 3; 4 -1 0; 2 1 6` | no | RREF with exact fractions |

Determinant examples (choose **Determinant**):

| What it shows | Matrix | Expected answer |
|---|---|---|
| 2×2 formula | `3 8; 4 6` | det = −14 |
| 3×3, expands along the row with zeros | `1 5 0; 2 4 -1; 0 -2 0` | det = −2 |
| Singular 3×3 | `1 2 3; 4 5 6; 7 8 9` | det = 0 |
| 4×4 with a row swap | `0 1 2 -1; 1 0 3 2; 2 -1 0 1; 1 1 1 1` | det = 16 |
| Not square | any 2×3 | error: determinant needs a square matrix |

Eigenvalue examples (choose **Eigenvalues and eigenvectors**):

| What it shows | Matrix | Expected answer |
|---|---|---|
| Simple 2×2 | `2 1; 1 2` | λ = 1 with v = (−1, 1); λ = 3 with v = (1, 1) |
| Repeated eigenvalue, still diagonalizable | `4 -1 6; 2 1 6; 2 -1 8` | λ = 2 (twice, two eigenvectors), λ = 9 |
| Complex eigenvalues | `1 -2; 1 3` | λ = 2 ± i |
| Irrational eigenvalues | `1 2; 3 4` | λ = (5 ± √33)/2 |
| Not diagonalizable | `2 0 0; 1 2 0; 0 0 3` | λ = 2 twice but only one eigenvector |

For 4×4 and 5×5 matrices the characteristic polynomial is shown directly
(expanding it term by term would take dozens of lines), with two checks you
can do by hand; the eigenvector steps are shown in full.

If the characteristic polynomial has a factor of degree 3 or more with no
rational roots (try `1 2 3; 4 5 6; 7 8 10`), those eigenvalues are shown as
decimals (≈) and their eigenvectors are computed numerically with NumPy,
because the exact cubic-formula answers are unreadable.

Inverse, rank and null space examples:

| Operation | Matrix | Expected answer |
|---|---|---|
| Inverse | `2 1; 5 3` | A⁻¹ = `3 -1; -5 2` |
| Inverse | `1 2 3; 0 1 4; 5 6 0` | A⁻¹ = `-24 18 5; 20 -15 -4; -5 4 1` |
| Inverse of a singular matrix | `1 2; 2 4` | not invertible (only 1 pivot) |
| Rank | `1 2 3; 2 4 6; 1 0 1` | rank 2, dim Nul A = 1 |
| Null space | `1 2 0 1; 2 4 1 4; 3 6 1 5` | basis (−2, 1, 0, 0), (−1, 0, −2, 1) |
| Null space (trivial) | `1 1; 1 -1` | Nul A = {0} |

The cards under **Try an example** load and solve a ready-made matrix for the chosen
operation.

## How it is organised

```
matrixsteps/
  api.py            FastAPI app serving the solver, practice and static files
  practice.py       question generation, hints and exact answer checks
  parsing.py        text entries -> exact SymPy numbers, friendly errors
  steps.py          the Step / SolveResult format every solver returns
  solvers/          one file per operation (row reduction, determinant, eigen,
                    inverse, rank_nullspace)
static/             calculator, practice page and shared KaTeX step viewer
tests/              pytest suite
```

### Practice API

Send `{"topic":"system","level":"easy"}` to `POST /api/practice/round`.
Each question includes a seed, dimensions, formatted matrix and two hints.
Send its `topic`, `level`, `seed` and an `answer` array of strings to
`POST /api/practice/check`. List matrix entries in row order. The server
regenerates the question and checks it with the same solver as the calculator.
It returns the full solution on a correct answer or an explicit
`"reveal": true` request. This is a self-study tool. The score is computed
in the browser and isn't intended for graded exams.

### The step format

Every solver returns JSON like this; the frontend only displays it:

```json
{
  "operation": "rref",
  "input_latex": "...",
  "steps": [
    {
      "title": "Eliminate below the pivot in column 1",
      "description": "The pivot is 1 (row 1). To make the entry in row 2 zero, subtract 3 times row 1 from row 2.",
      "operation_latex": "R_2 \\to R_2 - 3R_1",
      "latex": "\\left[\\begin{array}{cc|c} ... \\end{array}\\right]",
      "matrix": [["1", "2", "5"], ["0", "-2", "-9"]],
      "aug_col": 2,
      "highlight": {"rows": [1], "pivot": [0, 0]}
    }
  ],
  "result": {"summary": "...", "latex": "...", "kind": "unique", "data": {}}
}
```

Errors come back as HTTP 400 with `{"error": "Row 2, column 3: '1/0' divides by zero."}`.
