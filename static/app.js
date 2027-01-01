// MatrixSteps frontend: builds the input grid, calls /api/solve, renders steps with KaTeX.
"use strict";

const MAX = 5;
const $ = (id) => document.getElementById(id);

const rowsSel = $("rows");
const colsSel = $("cols");
const augBox = $("augmented");
const grid = $("grid");
const errorBox = $("error");
const solveBtn = $("solve");

// ------------------------------------------------------------------ operations

// 3x3 dot pictures for the two echelon forms: filled dots can be nonzero.
const dots = (filled) => "<svg viewBox='0 0 20 20' aria-hidden='true'>" + [0, 1, 2].map((r) =>
  [0, 1, 2].map((c) => `<circle cx="${3 + 7 * c}" cy="${3 + 7 * r}" r="2.4"${filled(r, c) ? "" : " class='off'"}/>`).join("")
).join("") + "</svg>";

const OPERATIONS = {
  rref: { label: "RREF", icon: dots((r, c) => r === c), title: "Reduce to RREF",
          about: "Gauss-Jordan elimination, one row operation at a time. Solves systems too." },
  ref: { label: "REF", icon: dots((r, c) => c >= r), title: "Reduce to REF",
         about: "Gaussian elimination down to row echelon form. Solves systems too." },
  det: { label: "Determinant", icon: "<span>|<em>A</em>|</span>", title: "Determinant", square: true,
         about: "Cofactor expansion for small matrices, row reduction for larger ones." },
  eigen: { label: "Eigenvalues", icon: "<em>λ</em>", title: "Eigenvalues and eigenvectors", square: true,
           about: "From det(A − λI) to the roots, then a basis for each eigenspace." },
  inverse: { label: "Inverse", icon: "<span><em>A</em><sup>−1</sup></span>", title: "Inverse matrix", square: true,
             about: "Row reduce [A | I] until the left half becomes I." },
  rank: { label: "Rank", icon: "<em>r</em>", title: "Rank",
          about: "Count the pivots, with bases for the column space and row space." },
  nullspace: { label: "Null space", icon: "<span><em>Ax</em>=0</span>", title: "Null space",
               about: "Every solution of Ax = 0, written as a span of basis vectors." },
};

for (const [value, op] of Object.entries(OPERATIONS)) {
  const label = document.createElement("label");
  label.innerHTML = `<input type="radio" name="operation" value="${value}"><span><i aria-hidden="true">${op.icon}</i>${op.label}</span>`;
  $("operations").appendChild(label);
}
const currentOp = () => document.querySelector("input[name=operation]:checked").value;

function setOperation(value) {
  document.querySelector(`input[name=operation][value=${value}]`).checked = true;
  $("op-title").textContent = OPERATIONS[value].title;
  $("op-about").textContent = OPERATIONS[value].about;
}
setOperation("rref");

// ------------------------------------------------------------------ grid

for (let n = 1; n <= MAX; n++) {
  rowsSel.add(new Option(n, n));
  colsSel.add(new Option(n, n));
}
const extraColumn = new Option(MAX + 1, MAX + 1);
colsSel.add(extraColumn);
rowsSel.value = 3;
colsSel.value = 4;
augBox.checked = true;

function currentValues() {
  return [...grid.querySelectorAll("input")].reduce((acc, inp) => {
    acc[`${inp.dataset.r},${inp.dataset.c}`] = inp.value;
    return acc;
  }, {});
}

// Operations where the last column can be b in [A | b]; matches SUPPORTS_AUGMENTED in the API.
const AUGMENTED_OPS = new Set(["ref", "rref"]);
const augAllowed = () => AUGMENTED_OPS.has(currentOp());
let draft = {};
let activeRequest = null;

// Discard old results immediately. A response may finish parsing after abort().
function invalidateSolution() {
  activeRequest?.abort();
  activeRequest = null;
  solveBtn.disabled = false;
  $("output").hidden = true;
  errorBox.hidden = true;
  grid.querySelectorAll("input.bad").forEach((i) => {
    i.classList.remove("bad");
    i.removeAttribute("aria-invalid");
  });
}

function buildGrid(replacement) {
  invalidateSolution();
  // Resizing or hiding the sixth column keeps its values until Clear or a new example.
  draft = replacement ?? Object.assign(draft, currentValues());
  const rows = +rowsSel.value;
  augBox.disabled = !augAllowed() || +colsSel.value < 2;
  if (augBox.disabled) augBox.checked = false;
  $("augmented-label").classList.toggle("disabled", augBox.disabled);
  const aug = augBox.checked;
  $("system-hint").hidden = !aug;
  if (!aug && +colsSel.value > MAX) colsSel.value = MAX;
  extraColumn.disabled = extraColumn.hidden = !aug;
  const cols = +colsSel.value;
  grid.innerHTML = "";
  // In augmented mode an extra thin column holds the vertical bar.
  const template = Array(cols).fill("minmax(48px, 72px)");
  if (aug) {
    template.splice(cols - 1, 0, "2px");
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.gridArea = `1 / ${cols} / span ${rows}`;
    grid.appendChild(bar);
  }
  grid.style.gridTemplateColumns = template.join(" ");

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const inp = document.createElement("input");
      inp.type = "text";
      // Decimal-only mobile keyboards may hide the minus and fraction keys.
      inp.spellcheck = false;
      inp.autocomplete = "off";
      inp.dataset.r = r;
      inp.dataset.c = c;
      inp.value = draft[`${r},${c}`] ?? "";
      inp.placeholder = "0";
      inp.setAttribute("aria-label", `Row ${r + 1}, column ${c + 1}`);
      inp.style.gridArea = `${r + 1} / ${c + 1 + (aug && c === cols - 1 ? 1 : 0)}`;
      grid.appendChild(inp);
    }
  }
}

function readMatrix() {
  const rows = +rowsSel.value;
  const cols = +colsSel.value;
  const m = [];
  for (let r = 0; r < rows; r++) {
    const row = [];
    for (let c = 0; c < cols; c++) {
      const v = grid.querySelector(`input[data-r="${r}"][data-c="${c}"]`).value.trim();
      row.push(v === "" ? "0" : v); // empty cells count as 0 (shown as the placeholder)
    }
    m.push(row);
  }
  return m;
}

function loadMatrix(m, augmented, op) {
  if (op) setOperation(op);
  rowsSel.value = m.length;
  colsSel.value = m[0].length;
  augBox.checked = augmented;
  const values = {};
  m.forEach((row, r) => row.forEach((v, c) => { values[`${r},${c}`] = String(v); }));
  buildGrid(values);
}

// Examples for each operation, shown as cards under "Try an example".
const SYSTEM_EXAMPLES = [
  { m: [["1", "2", "-1", "3"], ["2", "5", "1", "8"], ["3", "7", "0", "11"]], aug: true, caption: "Infinitely many solutions" },
  { m: [["2", "1", "-1", "8"], ["-3", "-1", "2", "-11"], ["-2", "1", "2", "-3"]], aug: true, caption: "One solution" },
  { m: [["1", "1", "2"], ["2", "2", "5"]], aug: true, caption: "No solution" },
  { m: [["1/2", "0.25", "3"], ["4", "-1", "0"], ["2", "1", "6"]], aug: false, caption: "Fractions and decimals" },
];
const EXAMPLES = {
  ref: SYSTEM_EXAMPLES,
  rref: SYSTEM_EXAMPLES,
  det: [
    { m: [["3", "8"], ["4", "6"]], aug: false, caption: "The ad − bc formula" },
    { m: [["1", "5", "0"], ["2", "4", "-1"], ["0", "-2", "0"]], aug: false, caption: "Row with two zeros" },
    { m: [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]], aug: false, caption: "Determinant is 0" },
    { m: [["0", "1", "2", "-1"], ["1", "0", "3", "2"], ["2", "-1", "0", "1"], ["1", "1", "1", "1"]], aug: false, caption: "4×4 with a row swap" },
  ],
  eigen: [
    { m: [["2", "1"], ["1", "2"]], aug: false, caption: "Two real eigenvalues" },
    { m: [["4", "-1", "6"], ["2", "1", "6"], ["2", "-1", "8"]], aug: false, caption: "Repeated eigenvalue" },
    { m: [["1", "-2"], ["1", "3"]], aug: false, caption: "Complex eigenvalues" },
    { m: [["1", "2"], ["3", "4"]], aug: false, caption: "Irrational eigenvalues" },
    { m: [["2", "0", "0"], ["1", "2", "0"], ["0", "0", "3"]], aug: false, caption: "Not diagonalizable" },
  ],
  inverse: [
    { m: [["2", "1"], ["5", "3"]], aug: false, caption: "2×2 inverse" },
    { m: [["1", "2", "3"], ["0", "1", "4"], ["5", "6", "0"]], aug: false, caption: "3×3 inverse" },
    { m: [["0", "1", "2"], ["1", "0", "3"], ["4", "-3", "8"]], aug: false, caption: "Needs a row swap" },
    { m: [["1", "2"], ["2", "4"]], aug: false, caption: "No inverse exists" },
  ],
  rank: [
    { m: [["1", "2", "3"], ["2", "4", "6"], ["1", "0", "1"]], aug: false, caption: "Dependent rows" },
    { m: [["1", "2", "0", "1"], ["2", "4", "1", "4"], ["3", "6", "1", "5"]], aug: false, caption: "Wide matrix" },
    { m: [["1", "0"], ["0", "1"], ["1", "1"]], aug: false, caption: "Independent columns" },
  ],
  nullspace: [
    { m: [["1", "2", "0", "1"], ["2", "4", "1", "4"], ["3", "6", "1", "5"]], aug: false, caption: "Two free variables" },
    { m: [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]], aug: false, caption: "One free variable" },
    { m: [["1", "1"], ["1", "-1"]], aug: false, caption: "Only the zero vector" },
  ],
};

function matrixLatex(m, aug) {
  const n = m[0].length;
  const spec = aug ? "c".repeat(n - 1) + "|c" : "c".repeat(n);
  const cell = (v) => v.replace(/^(-?)(\d+)\/(\d+)$/, "$1\\tfrac{$2}{$3}");
  const body = m.map((row) => row.map(cell).join(" & ")).join(" \\\\ ");
  return `\\left[\\begin{array}{${spec}} ${body} \\end{array}\\right]`;
}

function renderExamples() {
  const box = $("examples");
  box.innerHTML = "";
  for (const ex of EXAMPLES[currentOp()]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "example";
    const tile = document.createElement("span");
    tile.className = "tile";
    renderMath(tile, matrixLatex(ex.m, ex.aug), false);
    const caption = document.createElement("span");
    caption.className = "caption";
    caption.textContent = ex.caption;
    btn.append(tile, caption);
    btn.addEventListener("click", () => { loadMatrix(ex.m, ex.aug); solve(); });
    box.appendChild(btn);
  }
}

// ------------------------------------------------------------------ rendering

function renderMath(el, latex, displayMode = true) {
  try {
    katex.render(latex, el, { displayMode, throwOnError: false });
  } catch {
    el.textContent = latex;
  }
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = false;
  // Highlight the cell named in messages like "Row 2, column 3: ..."
  const m = /^Row (\d+), column (\d+)/.exec(msg);
  if (m) {
    const inp = grid.querySelector(`input[data-r="${m[1] - 1}"][data-c="${m[2] - 1}"]`);
    if (inp) {
      inp.classList.add("bad");
      inp.setAttribute("aria-invalid", "true");
      inp.focus();
    }
  }
}

// Short verdict shown next to "Answer"; other result kinds need none.
const VERDICTS = { unique: "One solution", infinite: "Infinitely many solutions", none: "No solution", singular: "Singular" };

function addText(parent, tag, text, className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  parent.appendChild(el);
  return el;
}

function addMath(parent, latex) {
  const math = document.createElement("div");
  math.className = "math";
  renderMath(math, latex);
  parent.appendChild(math);
}

function renderResult({ result }) {
  const box = $("result");
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "answer-head";
  addText(head, "h2", "Answer");
  if (VERDICTS[result.kind]) addText(head, "span", VERDICTS[result.kind], `verdict ${result.kind}`);
  box.appendChild(head);
  addText(box, "p", result.summary);
  if (result.latex) addMath(box, result.latex);
}

// Preserve the solver's exact notation, even for radicals and complex entries.
function addMatrix(parent, step, label, before = null) {
  const figure = addText(parent, "figure", "", "matrix-panel");
  addText(figure, "figcaption", label);
  const wrap = addText(figure, "div", "", "matrix-scroll");
  const table = document.createElement("table");
  table.setAttribute("aria-label", label);
  wrap.appendChild(table);
  const { pivot, pivots = [], rows = [], cols = [] } = step.highlight || {};
  const markers = pivot ? [pivot] : pivots;
  const key = new Map();
  step.cell_latex.forEach((row, r) => {
    const tr = table.insertRow();
    row.forEach((latex, c) => {
      const td = tr.insertCell();
      if (c === step.aug_col) td.classList.add("divider");
      function mark(style, name) {
        td.classList.add(style);
        key.set(style, name);
        addText(td, "span", name + " ", "sr-only");
      }
      if (markers.some(([i, j]) => i === r && j === c)) {
        mark("pivot", "Pivot");
      } else if (cols.includes(c) || (!before && rows.includes(r))) {
        mark("selected", "Selected");
      }
      if (before && before.matrix[r][c] !== step.matrix[r][c]) mark("changed", "Changed");
      renderMath(addText(td, "span", ""), latex, false);
    });
  });
  const legend = addText(figure, "div", "", "legend");
  for (const [style, name] of key) addText(legend, "span", name, style);
}

function addStep(list, step, previous) {
  const li = addText(list, "li", "");
  const text = addText(li, "div", "", "step-text");
  addText(text, "h3", step.title);
  addText(text, "p", step.description);
  if (step.operation_latex) {
    renderMath(addText(text, "div", "", "op math"), step.operation_latex, false);
  }
  if (step.cell_latex && step.highlight) {
    const compare = step.operation_latex && previous?.matrix &&
      previous.matrix.length === step.matrix.length &&
      previous.matrix[0].length === step.matrix[0].length;
    const panels = addText(li, "div", "", "matrix-panels");
    if (compare) {
      const before = addText(panels, "figure", "", "matrix-panel");
      addText(before, "figcaption", "Before");
      addMath(before, previous.latex);
    }
    addMatrix(panels, step, compare ? "After" : "Matrix", compare ? previous : null);
  } else if (step.latex) {
    addMath(li, step.latex);
  }
}

function renderSteps(steps) {
  const list = $("steps");
  const prev = $("previous"), next = $("next"), toggle = $("toggle-steps");
  let index = 0;
  let all = false;
  $("viewer").hidden = steps.length === 0;
  if (!steps.length) return;

  // Some explanations between row operations have no matrix of their own.
  let last = null;
  const previous = steps.map(step => {
    const before = last;
    if (step.matrix) last = step;
    return before;
  });

  function display() {
    list.replaceChildren();
    list.classList.toggle("single", !all);
    $("step-nav").hidden = all;
    toggle.textContent = all ? "One step at a time" : "Show all steps";
    if (all) {
      steps.forEach((s, i) => addStep(list, s, previous[i]));
      return;
    }
    $("step-count").textContent = `Step ${index + 1} of ${steps.length}`;
    $("progress").max = steps.length;
    $("progress").value = index + 1;
    prev.disabled = index === 0;
    next.disabled = index === steps.length - 1;
    addStep(list, steps[index], previous[index]);
  }

  function move(delta) {
    if (all || !steps[index + delta]) return;
    const focused = document.activeElement;
    index += delta;
    display();
    if (focused === next && next.disabled) prev.focus({ preventScroll: true });
    if (focused === prev && prev.disabled) next.focus({ preventScroll: true });
  }
  prev.onclick = () => move(-1);
  next.onclick = () => move(1);
  toggle.onclick = () => { all = !all; display(); };
  $("viewer").onkeydown = event => {
    if (all || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        event.target.tagName !== "BUTTON") return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      move(event.key === "ArrowLeft" ? -1 : 1);
    }
  };
  display();
}

// ------------------------------------------------------------------ solving

async function solve() {
  invalidateSolution();
  if (typeof katex === "undefined") {
    showError("The math renderer did not load. Reload the page or check your local installation.");
    return;
  }
  const body = {
    operation: currentOp(),
    matrix: readMatrix(),
    augmented: augBox.checked,
  };
  const request = new AbortController();
  activeRequest = request;
  solveBtn.disabled = true;
  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      signal: request.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let data;
    try { data = await res.json(); } catch { data = { error: `Server error (${res.status}).` }; }
    if (activeRequest !== request) return;
    if (!res.ok || data.error) {
      showError(data.error || `Server error (${res.status}).`);
      return;
    }
    renderResult(data);
    renderSteps(data.steps);
    $("output").hidden = false;
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("result").scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
  } catch {
    if (activeRequest === request) showError("Could not reach the MatrixSteps server. Is it still running?");
  } finally {
    if (activeRequest === request) {
      activeRequest = null;
      solveBtn.disabled = false;
    }
  }
}

// ------------------------------------------------------------------ wiring

grid.addEventListener("input", invalidateSolution);
rowsSel.addEventListener("change", () => buildGrid());
colsSel.addEventListener("change", () => buildGrid());
augBox.addEventListener("change", () => buildGrid());
$("operations").addEventListener("change", () => {
  const op = currentOp();
  setOperation(op);
  // Nothing typed yet: start from a shape that suits the operation.
  if (Object.values(currentValues()).every((v) => v.trim() === "")) {
    colsSel.value = +rowsSel.value + (augAllowed() && augBox.checked ? 1 : 0);
  }
  buildGrid();
  renderExamples();
});
$("entry").addEventListener("submit", (e) => { e.preventDefault(); solve(); }); // Solve button or Enter
$("clear").addEventListener("click", () => buildGrid({}));

buildGrid({});
// KaTeX is loaded with "defer", so it is ready once the document has been parsed.
document.addEventListener("DOMContentLoaded", renderExamples);
