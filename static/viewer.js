// Shared KaTeX rendering and solution viewer for the calculator and practice rounds.
"use strict";

const $ = (id) => document.getElementById(id);

$("output").innerHTML = `
      <div class="answer" id="result" aria-live="polite"></div>
      <section id="viewer" aria-labelledby="steps-title">
        <div class="viewer-heading">
          <h2 id="steps-title">Solution steps</h2>
          <button type="button" id="toggle-steps" aria-controls="steps">Show all steps</button>
        </div>
        <div id="step-nav">
          <button type="button" id="previous" aria-controls="steps" aria-keyshortcuts="ArrowLeft">Previous</button>
          <div class="position">
            <span id="step-count" role="status"></span>
            <progress id="progress" aria-label="Solution progress"></progress>
          </div>
          <button type="button" id="next" aria-controls="steps" aria-keyshortcuts="ArrowRight">Next</button>
        </div>
        <ol id="steps" class="steps"></ol>
      </section>`;

function renderMath(el, latex, displayMode = true) {
  try {
    katex.render(latex, el, { displayMode, throwOnError: false });
  } catch {
    el.textContent = latex;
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
