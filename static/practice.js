"use strict";

const topics = {
  mixed: ["Mixed round", "↝"],
  det: ["Determinant", "|A|", "Find the determinant of A."],
  system: ["Linear systems", "x,y", "Solve the augmented system for each variable."],
  rank: ["Rank", "r", "What is the rank of A?"],
  nullity: ["Nullity", "N", "How many free variables does Ax = 0 have?"],
  rref: ["RREF", "R", "Reduce A to reduced row echelon form."],
  inverse: ["Inverse", "A⁻¹", "Find the inverse of A."],
  eigen: ["Eigenvalues", "λ", "Find all the eigenvalues of A."],
};
const levels = {
  easy: "Start with small 2×2 matrices or two equations.",
  medium: "Try larger entries, fractions and extra columns.",
  hard: "Work through longer calculations with up to four rows.",
};
const setup = $("setup");
const form = $("response");
let questions = [], results = [], attempts = 0, streak = 0, points = 0;
let current, busy = false, done = false;

for (const [value, [name, symbol]] of Object.entries(topics)) {
  const label = addText($("topics"), "label", "");
  const input = document.createElement("input");
  input.type = "radio";
  input.name = "topic";
  input.value = value;
  input.checked = value === "mixed";
  label.appendChild(input);
  const tile = addText(label, "span", "");
  addText(tile, "i", symbol).setAttribute("aria-hidden", "true");
  tile.append(name);
}
function levelDetail() {
  $("level-detail").textContent = levels[setup.elements.level.value];
}
setup.addEventListener("change", levelDetail);
levelDetail();

function showPanel(id, focus) {
  for (const panel of [setup, $("round"), $("finish")]) panel.hidden = panel.id !== id;
  $(focus).focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

async function post(action, payload) {
  const response = await fetch("/api/practice/" + action, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload), signal: AbortSignal.timeout(20000),
  });
  if (!response.ok) throw new Error("Practice request failed");
  return response.json();
}

async function startRound() {
  if (busy) return;
  busy = true;
  $("setup-error").hidden = true;
  $("start").textContent = "Getting ready…";
  const selection = Object.fromEntries(new FormData(setup));
  for (const control of setup.querySelectorAll("button, input")) control.disabled = true;
  $("again").disabled = $("choose").disabled = true;
  try {
    const data = await post("round", selection);
    questions = data.questions;
    results = [];
    points = streak = 0;
    nextQuestion();
  } catch {
    showPanel("setup", "practice-title");
    $("setup-error").textContent = "Couldn’t load a new round. Check your connection and try again.";
    $("setup-error").hidden = false;
  } finally {
    busy = false;
    for (const control of setup.querySelectorAll("button, input")) control.disabled = false;
    $("again").disabled = $("choose").disabled = false;
    $("start").textContent = "Start round →";
  }
}

function drawProgress() {
  $("points").textContent = points + " pts";
  $("streak").textContent = "Streak " + streak;
  $("track").replaceChildren();
  questions.forEach((_, i) => {
    const status = results[i] ? results[i].status : !done && i === results.length ? "current" : "";
    addText($("track"), "span", "", status);
  });
}

function fields() { return [...$("fields").querySelectorAll("input")]; }

function drawInputs({ topic, rows, cols }) {
  const box = $("fields");
  box.replaceChildren();
  const matrix = topic === "inverse" || topic === "rref";
  const vector = topic === "system" || topic === "eigen";
  box.className = matrix ? "grid" : vector ? "vector" : "scalar";
  box.style.gridTemplateColumns = matrix ? `repeat(${cols}, minmax(0, 1fr))` : "";
  const count = matrix ? rows * cols : vector ? rows : 1;
  const prefix = topic === "system" ? "x" : "λ";
  for (let i = 0; i < count; i++) {
    const input = document.createElement("input");
    input.maxLength = 64;
    input.autocomplete = "off";
    input.spellcheck = false;
    input.setAttribute("aria-describedby", "format");
    if (vector) {
      addText(box, "label", prefix + (i + 1) + " = ").append(input);
    } else {
      input.setAttribute("aria-label", matrix ?
        `Answer row ${Math.floor(i / cols) + 1}, column ${i % cols + 1}` : "Your answer");
      box.appendChild(input);
    }
  }
  $("format").textContent = topic === "eigen" ? "Enter one value per box, in any order." :
    ["rank", "nullity", "det"].includes(topic) ? "Enter a whole number." :
    "Use exact values, such as −2, 1/3 or 0.5.";
}

function nextQuestion() {
  if (results.length === questions.length) return finish();
  current = questions[results.length];
  attempts = 0;
  done = false;
  for (const id of ["feedback", "hints", "confirm-end", "confirm-reveal", "advance", "review"]) {
    $(id).hidden = true;
  }
  $("review").open = false;
  $("hints").replaceChildren();
  $("hint").textContent = "Get a hint";
  $("hint").hidden = $("check").hidden = $("reveal").hidden = false;
  $("round-label").textContent = `Question ${results.length + 1} of ${questions.length}`;
  $("level-label").textContent = current.level;
  $("topic-label").textContent = topics[current.topic][0];
  $("task").textContent = topics[current.topic][2];
  renderMath($("given"), current.latex);
  drawInputs(current);
  drawProgress();
  showPanel("round", "task");
}

function feedback(text, style) {
  $("feedback").className = style;
  $("feedback").textContent = text;
  $("feedback").hidden = false;
}

function markWrong(indices, message) {
  const inputs = fields();
  for (const i of indices) inputs[i].setAttribute("aria-invalid", "true");
  feedback(message, "retry");
  const first = inputs[indices[0] ?? 0];
  first.focus();
  first.select();
}

function complete(data) {
  done = true;
  const earned = !data.correct ? 0 : attempts === 0 ? 10 : 5;
  points += earned;
  streak = data.correct ? streak + 1 : 0;
  const status = earned === 10 ? "first" : earned ? "retried" : "reviewed";
  results.push({ status, earned, streak, topic: current.topic });
  drawProgress();
  if (data.correct) {
    const praise = attempts ? "You got it on a retry!" : streak >= 2 ? `${streak} solved in a row!` : "Correct!";
    feedback(`${praise} +${earned} points`, "success");
  } else {
    feedback("The worked solution is open below. Compare each step with your own work.", "reviewed");
  }
  $("check").hidden = $("hint").hidden = $("reveal").hidden = true;
  $("advance").textContent = results.length === questions.length ? "See results →" : "Next question →";
  $("advance").hidden = false;
  renderResult(data.solution);
  renderSteps(data.solution.steps);
  $("review").hidden = false;
  $("review").open = !data.correct;
  $("advance").focus({ preventScroll: true });
}

async function submitAnswer(reveal) {
  if (busy || done) return;
  $("confirm-reveal").hidden = $("confirm-end").hidden = true;
  const inputs = fields();
  const answer = inputs.map(input => input.value.trim());
  const blank = answer.indexOf("");
  if (!reveal && blank !== -1) return markWrong([blank], "Fill in every box. Use 0 for zero.");
  busy = true;
  for (const input of inputs) {
    input.removeAttribute("aria-invalid");
    input.readOnly = true;
  }
  $("check").disabled = $("reveal").disabled = $("leave").disabled = true;
  feedback("Checking…", "reviewed");
  const { topic, level, seed } = current;
  try {
    const data = await post("check", { topic, level, seed, answer, reveal });
    if (data.solution) return complete(data);
    for (const input of inputs) input.readOnly = false;
    if (data.invalid !== undefined) return markWrong([data.invalid], data.message);
    attempts++;
    const message = data.wrong.length && data.wrong.length < inputs.length ?
      "Check the marked entries. The others are correct." :
      $("hint").hidden ? "Not quite. Try again or review the solution." : "Not quite. Try again or use a hint.";
    markWrong(data.wrong, message);
  } catch {
    feedback("Couldn’t check this answer. Your work is saved here. Try again.", "retry");
  } finally {
    for (const input of inputs) input.readOnly = done;
    $("check").disabled = $("reveal").disabled = $("leave").disabled = false;
    busy = false;
  }
}

function finish() {
  const total = results.length;
  const solved = results.filter(r => r.earned).length;
  const first = results.filter(r => r.status === "first").length;
  $("outcome").textContent = first === total ? "Perfect round!" : solved === total ? "You solved them all!" : "Round complete";
  $("summary").textContent = `You solved ${solved} of ${total} questions and earned ${points} of ${total * 10} points.`;
  $("stats").replaceChildren();
  for (const [value, label] of [[points, "Points"], [Math.round(100 * first / total) + "%", "First try"],
    [Math.max(...results.map(r => r.streak)), "Best streak"]]) {
    const stat = addText($("stats"), "div", "");
    addText(stat, "strong", value);
    addText(stat, "span", label);
  }
  $("recap").replaceChildren();
  const labels = { first: "First try", retried: "Solved on retry", reviewed: "Reviewed" };
  results.forEach(({ topic, status, earned }, i) => {
    const row = addText($("recap"), "li", "");
    addText(row, "span", (i + 1) + ". " + topics[topic][0]);
    addText(row, "span", labels[status], status);
    addText(row, "strong", "+" + earned);
  });
  showPanel("finish", "outcome");
}

setup.onsubmit = event => { event.preventDefault(); startRound(); };
form.onsubmit = event => { event.preventDefault(); submitAnswer(false); };
form.oninput = event => {
  event.target.removeAttribute("aria-invalid");
  $("feedback").hidden = $("confirm-reveal").hidden = true;
};
$("hint").onclick = () => {
  const list = $("hints");
  addText(list, "li", current.hints[list.children.length]);
  list.hidden = false;
  $("hint").textContent = "Another hint";
  $("hint").hidden = list.children.length === current.hints.length;
  if ($("hint").hidden) fields()[0].focus();
};
function confirmAction(id, focus) {
  for (const panel of ["confirm-end", "confirm-reveal"]) $(panel).hidden = panel !== id;
  $(focus).focus();
}
$("reveal").onclick = () => confirmAction("confirm-reveal", "keep");
$("keep").onclick = () => confirmAction(null, "reveal");
$("skip").onclick = () => submitAnswer(true);
$("leave").onclick = () => confirmAction("confirm-end", "continue");
$("continue").onclick = () => confirmAction(null, "leave");
$("reset").onclick = $("choose").onclick = () => showPanel("setup", "practice-title");
$("advance").onclick = nextQuestion;
$("again").onclick = startRound;
