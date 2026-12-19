// MatrixSteps frontend: builds the input grid, calls /api/solve, renders steps with KaTeX.
"use strict";

const MAX = 5;
const $ = (id) => document.getElementById(id);

const rowsSel = $("rows");
const colsSel = $("cols");
const opSel = $("operation");
const augBox = $("augmented");
const grid = $("grid");
const errorBox = $("error");
const solveBtn = $("solve");

// ------------------------------------------------------------------ grid

for (let n = 1; n <= MAX; n++) {
  rowsSel.add(new Option(n, n));
  colsSel.add(new Option(n, n));
}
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
const augAllowed = () => AUGMENTED_OPS.has(opSel.value);

function buildGrid(values = currentValues()) {
  const rows = +rowsSel.value;
  const cols = +colsSel.value;
  augBox.disabled = !augAllowed();
  $("augmented-label").classList.toggle("disabled", !augAllowed());
  const aug = augAllowed() && augBox.checked && cols >= 2;
  grid.innerHTML = "";
  // In augmented mode an extra thin column holds the vertical bar.
  const template = [];
  for (let c = 0; c < cols; c++) {
    if (aug && c === cols - 1) template.push("2px");
    template.push("auto");
  }
  grid.style.gridTemplateColumns = template.join(" ");

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (aug && c === cols - 1) {
        const bar = document.createElement("div");
        bar.className = "bar";
        grid.appendChild(bar);
      }
      const inp = document.createElement("input");
      inp.type = "text";
      inp.inputMode = "decimal";
      inp.autocomplete = "off";
      inp.dataset.r = r;
      inp.dataset.c = c;
      inp.value = values[`${r},${c}`] ?? "";
      inp.placeholder = "0";
      inp.setAttribute("aria-label", `Row ${r + 1}, column ${c + 1}`);
      if (aug && c === cols - 1) inp.classList.add("b-col");
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") solve(); });
      inp.addEventListener("input", () => inp.classList.remove("bad"));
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
  if (op) opSel.value = op;
  rowsSel.value = m.length;
  colsSel.value = m[0].length;
  augBox.checked = augmented;
  const values = {};
  m.forEach((row, r) => row.forEach((v, c) => { values[`${r},${c}`] = String(v); }));
  buildGrid(values);
}

// Examples for each operation; "Load an example" cycles through the ones for the chosen operation.
const SYSTEM_EXAMPLES = [
  { m: [["1", "2", "-1", "3"], ["2", "5", "1", "8"], ["3", "7", "0", "11"]], aug: true },   // infinitely many
  { m: [["2", "1", "-1", "8"], ["-3", "-1", "2", "-11"], ["-2", "1", "2", "-3"]], aug: true }, // unique
  { m: [["1", "1", "2"], ["2", "2", "5"]], aug: true },                                        // none
  { m: [["1/2", "0.25", "3"], ["4", "-1", "0"], ["2", "1", "6"]], aug: false },               // fractions + decimals
];
const EXAMPLES = {
  ref: SYSTEM_EXAMPLES,
  rref: SYSTEM_EXAMPLES,
  det: [
    { m: [["3", "8"], ["4", "6"]], aug: false },                                     // 2x2: -14
    { m: [["1", "5", "0"], ["2", "4", "-1"], ["0", "-2", "0"]], aug: false },        // 3x3, zeros: -2
    { m: [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]], aug: false },          // singular: 0
    { m: [["0", "1", "2", "-1"], ["1", "0", "3", "2"], ["2", "-1", "0", "1"], ["1", "1", "1", "1"]], aug: false }, // 4x4 with swap
  ],
  eigen: [
    { m: [["2", "1"], ["1", "2"]], aug: false },                                     // 1 and 3
    { m: [["4", "-1", "6"], ["2", "1", "6"], ["2", "-1", "8"]], aug: false },        // 2 (twice) and 9
    { m: [["1", "-2"], ["1", "3"]], aug: false },                                    // complex: 2 ± i
    { m: [["1", "2"], ["3", "4"]], aug: false },                                     // irrational
    { m: [["2", "0", "0"], ["1", "2", "0"], ["0", "0", "3"]], aug: false },          // not diagonalizable
  ],
  inverse: [
    { m: [["2", "1"], ["5", "3"]], aug: false },                                     // [[3,-1],[-5,2]]
    { m: [["1", "2", "3"], ["0", "1", "4"], ["5", "6", "0"]], aug: false },          // integer inverse
    { m: [["0", "1", "2"], ["1", "0", "3"], ["4", "-3", "8"]], aug: false },         // needs a swap, fractions
    { m: [["1", "2"], ["2", "4"]], aug: false },                                     // singular
  ],
  rank: [
    { m: [["1", "2", "3"], ["2", "4", "6"], ["1", "0", "1"]], aug: false },          // rank 2
    { m: [["1", "2", "0", "1"], ["2", "4", "1", "4"], ["3", "6", "1", "5"]], aug: false }, // rank 2, wide
    { m: [["1", "0"], ["0", "1"], ["1", "1"]], aug: false },                         // full column rank
  ],
  nullspace: [
    { m: [["1", "2", "0", "1"], ["2", "4", "1", "4"], ["3", "6", "1", "5"]], aug: false }, // 2 free variables
    { m: [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]], aug: false },          // 1 free variable
    { m: [["1", "1"], ["1", "-1"]], aug: false },                                    // only 0
  ],
};
const exampleIndex = {};

// ------------------------------------------------------------------ rendering

function renderMath(el, latex) {
  try {
    katex.render(latex, el, { displayMode: true, throwOnError: false });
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
    if (inp) { inp.classList.add("bad"); inp.focus(); }
  }
}

function renderResult(data) {
  const box = $("result");
  box.className = `panel result ${data.result.kind}`;
  box.innerHTML = "";
  const h = document.createElement("h2");
  h.textContent = "Answer";
  const p = document.createElement("p");
  p.textContent = data.result.summary;
  box.append(h, p);
  if (data.result.latex) {
    const math = document.createElement("div");
    math.className = "math";
    renderMath(math, data.result.latex);
    box.appendChild(math);
  }
}

function renderSteps(steps) {
  const list = $("steps");
  list.innerHTML = "";
  for (const s of steps) {
    const li = document.createElement("li");
    const h = document.createElement("h3");
    h.textContent = s.title;
    const p = document.createElement("p");
    p.textContent = s.description;
    li.append(h, p);
    if (s.operation_latex) {
      const op = document.createElement("div");
      op.className = "op";
      katex.render(s.operation_latex, op, { throwOnError: false });
      li.appendChild(op);
    }
    if (s.latex) {
      const math = document.createElement("div");
      math.className = "math";
      renderMath(math, s.latex);
      li.appendChild(math);
    }
    list.appendChild(li);
  }
}

// ------------------------------------------------------------------ solving

async function solve() {
  errorBox.hidden = true;
  grid.querySelectorAll("input.bad").forEach((i) => i.classList.remove("bad"));
  if (typeof katex === "undefined") {
    showError("The math renderer (KaTeX) did not load. Check your internet connection and reload the page.");
    return;
  }
  const body = {
    operation: opSel.value,
    matrix: readMatrix(),
    augmented: augAllowed() && augBox.checked && +colsSel.value >= 2,
  };
  solveBtn.disabled = true;
  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let data;
    try { data = await res.json(); } catch { data = { error: `Server error (${res.status}).` }; }
    if (!res.ok || data.error) {
      $("output").hidden = true;
      showError(data.error || `Server error (${res.status}).`);
      return;
    }
    renderResult(data);
    renderSteps(data.steps);
    $("output").hidden = false;
    $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch {
    showError("Could not reach the MatrixSteps server. Is it still running?");
  } finally {
    solveBtn.disabled = false;
  }
}

// ------------------------------------------------------------------ wiring

rowsSel.addEventListener("change", () => buildGrid());
colsSel.addEventListener("change", () => buildGrid());
augBox.addEventListener("change", () => buildGrid());
opSel.addEventListener("change", () => { buildGrid(); $("output").hidden = true; errorBox.hidden = true; });
solveBtn.addEventListener("click", solve);
$("clear").addEventListener("click", () => {
  buildGrid({});
  $("output").hidden = true;
  errorBox.hidden = true;
});
$("example").addEventListener("click", () => {
  const op = opSel.value;
  const list = EXAMPLES[op] || SYSTEM_EXAMPLES;
  const i = exampleIndex[op] ?? 0;
  exampleIndex[op] = i + 1;
  const ex = list[i % list.length];
  loadMatrix(ex.m, ex.aug);
});

buildGrid({});
