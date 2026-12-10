const initial = JSON.parse(document.getElementById("initial-simulation").textContent);
const board = document.getElementById("maze-board");
const statusElement = document.getElementById("status");
const play = document.getElementById("play");
const playLabel = document.getElementById("play-label");
const playIcon = play.firstElementChild;
const timeline = document.getElementById("timeline");
const stepNumber = document.getElementById("step-number");
const stepTotal = document.getElementById("step-total");
const seekButtons = [...document.querySelectorAll("[data-seek]")];
const speed = document.getElementById("speed");
const speedValue = document.getElementById("speed-value");
const speedPresets = [...document.querySelectorAll("[data-speed]")];
const exploredCount = document.getElementById("explored");
const metricsFields = {
  moves: document.getElementById("moves"),
  shortest: document.getElementById("shortest-moves"),
  efficiency: document.getElementById("efficiency"),
  time: document.getElementById("compute-time"),
};
const actionScores = document.getElementById("action-scores");
const actionScoresLabel = document.getElementById("action-scores-label");
const actionValues = [...actionScores.querySelectorAll("[data-action]")];
const neuronActivity = document.getElementById("neuron-activity");
const activityList = neuronActivity.querySelector("dl");
let activityLabels;
let activityValues = [];
const sizeEditor = document.getElementById("size-editor");
const sizeField = document.getElementById("size");
const sizeSlider = document.getElementById("size-slider");
const seedEditor = document.getElementById("seed-editor");
const seedField = document.getElementById("seed");
const editors = [sizeEditor, seedEditor];

let result = initial.result;
let settings = result.settings;
let cursor = 0;
let timer = null;
let pending = null;
let failed = false;
let cells = [];

function lastStep() {
  return result.trace.steps.length - 1;
}

function closeEditor(editor) {
  editor.open = false;
  editor.firstElementChild.focus();
}

function syncSizeControls(size) {
  const nearest = initial.sizes.reduce((closest, preset, index) =>
    Math.abs(preset - size) < Math.abs(initial.sizes[closest] - size) ? index : closest, 0);
  const preset = initial.sizes[nearest];
  sizeField.value = size;
  sizeSlider.value = nearest;
  sizeSlider.setAttribute("aria-valuetext", `${preset} by ${preset}`);
}

function renderBoard() {
  const { maze } = result;
  board.style.setProperty("--size", maze.size);
  const exitRow = Math.floor(maze.goal / maze.size) + 1;
  const exitColumn = maze.goal % maze.size + 1;
  board.setAttribute("aria-label", `${maze.size} by ${maze.size} maze with the start at top left and the exit at row ${exitRow}, column ${exitColumn}`);
  document.getElementById("maze-size").textContent = `${maze.size} × ${maze.size}`;
  document.getElementById("maze-seed").textContent = result.settings.seed;

  const fragment = document.createDocumentFragment();
  cells = maze.open.map(() => fragment.appendChild(document.createElement("span")));
  board.replaceChildren(fragment);
}

function renderPlayback() {
  const { maze, trace, metrics } = result;
  const explored = new Set(trace.steps.slice(0, cursor + 1));
  const current = trace.steps[cursor];
  const atEnd = cursor === lastStep();
  const playing = timer !== null;
  const complete = !pending && !failed && atEnd;
  const path = new Set(complete ? trace.path : []);

  cells.forEach((cell, index) => {
    let state = maze.open[index] ? "passage" : "wall";
    if (explored.has(index)) state = "explored";
    if (path.has(index)) state = "path";
    if (index === maze.start) state = "start";
    if (index === maze.goal) state = "goal";
    const className = `cell ${state}${index === current ? " current" : ""}`;
    if (cell.className !== className) cell.className = className;
  });

  let statusLabel = "Ready";
  let buttonLabel = "Run agent";
  if (pending) {
    statusLabel = "Loading simulation…";
  } else if (failed) {
    statusLabel = "Could not load simulation";
    buttonLabel = "Retry";
  } else if (complete) {
    statusLabel = metrics.success ? "Exit reached" : "Exit not reached";
    buttonLabel = "Replay";
  } else if (playing) {
    statusLabel = "Running";
    buttonLabel = "Pause";
  } else if (cursor > 0) {
    statusLabel = "Paused";
    buttonLabel = "Resume";
  }

  if (statusElement.textContent !== statusLabel) statusElement.textContent = statusLabel;
  statusElement.dataset.complete = String(complete);
  playLabel.textContent = buttonLabel;
  playIcon.className = playing ? "pause-icon" : "play-icon";
  exploredCount.textContent = explored.size;
  metricsFields.moves.textContent = cursor;
  metricsFields.shortest.textContent = complete ? (metrics.shortest_moves ?? "—") : "—";
  metricsFields.efficiency.textContent = complete ? metrics.efficiency.toFixed(3) : "—";
  metricsFields.time.textContent = complete ? `${metrics.test_ms.toFixed(2)} ms` : "—";

  actionScores.hidden = !trace.decisions || Boolean(pending) || failed;
  const decision = trace.decisions?.[cursor - 1];
  if (!actionScores.hidden) {
    if (decision?.markers) {
      actionScoresLabel.textContent = decision.explored
        ? "Last move scores · favored a less-visited square"
        : "Last move scores and destination visits";
    } else {
      actionScoresLabel.textContent = decision?.explored ? "Last move scores · tried a less-used direction" : "Last move scores";
    }
    actionValues.forEach((element, action) => {
      const value = decision?.values[action];
      const visits = decision?.markers?.[action];
      const mark = visits == null ? "" : ` · ${visits} ${visits === 1 ? "visit" : "visits"}`;
      const selected = decision?.action === action;
      element.textContent = value == null ? "—" : `${value.toFixed(3)}${mark}${selected ? " ✓" : ""}`;
      element.dataset.selected = String(selected);
    });
  }
  neuronActivity.hidden = !trace.activity_labels || Boolean(pending) || failed;
  if (!neuronActivity.hidden) {
    if (activityLabels !== trace.activity_labels) {
      activityLabels = trace.activity_labels;
      activityValues = activityLabels.map((label) => {
        const item = document.createElement("div");
        const term = document.createElement("dt");
        const value = document.createElement("dd");
        term.textContent = label;
        item.append(term, value);
        return value;
      });
      activityList.replaceChildren(...activityValues.map((value) => value.parentElement));
    }
    activityValues.forEach((element, index) => {
      element.textContent = decision?.activity?.[index]?.toFixed(3) ?? "—";
    });
  }
  play.disabled = Boolean(pending);
  const seekDisabled = Boolean(pending) || failed;
  const total = lastStep() + 1;
  timeline.disabled = seekDisabled;
  timeline.max = total;
  timeline.value = cursor + 1;
  timeline.setAttribute("aria-valuetext", `Step ${cursor + 1} of ${total}`);
  stepNumber.disabled = seekDisabled;
  stepNumber.max = total;
  stepNumber.value = cursor + 1;
  if (stepTotal.textContent !== String(total)) stepTotal.textContent = total;
  seekButtons.forEach((button) => {
    const direction = button.dataset.seek;
    const backwards = direction === "start" || Number(direction) < 0;
    button.disabled = seekDisabled || (backwards ? cursor === 0 : atEnd);
  });
}

function stopPlayback() {
  window.clearInterval(timer);
  timer = null;
}

function advance() {
  cursor = Math.min(cursor + 1, lastStep());
  if (cursor === lastStep()) stopPlayback();
  renderPlayback();
}

function startPlayback() {
  timer = window.setInterval(advance, 24 / Number(speed.value));
}

function seekTo(step) {
  stopPlayback();
  cursor = Math.max(0, Math.min(step, lastStep()));
  renderPlayback();
}

function setSpeed(rate) {
  speed.value = rate;
  speedValue.value = `${rate}×`;
  speed.setAttribute("aria-valuetext", speedValue.value);
  speedPresets.forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.speed === rate));
  });
  if (timer !== null) {
    stopPlayback();
    startPlayback();
  }
}

async function loadSimulation(changes) {
  settings = { ...settings, ...changes };
  pending?.abort();
  const request = new AbortController();
  pending = request;
  failed = false;
  stopPlayback();
  cursor = 0;
  renderPlayback();

  try {
    const query = new URLSearchParams(settings);
    const response = await fetch(`${initial.url}?${query}`, { signal: request.signal });
    if (!response.ok) throw new Error("Simulation request failed");
    const nextResult = await response.json();
    if (pending === request) {
      result = nextResult;
      renderBoard();
    }
  } catch {
    if (pending === request) failed = true;
  } finally {
    if (pending === request) {
      pending = null;
      renderPlayback();
    }
  }
}

document.addEventListener("click", (event) => {
  editors.forEach((editor) => {
    if (!editor.contains(event.target)) editor.open = false;
  });
});

editors.forEach((editor) => {
  editor.addEventListener("keydown", (event) => {
    if (editor.open && event.key === "Escape") {
      event.preventDefault();
      closeEditor(editor);
    }
  });
});

sizeEditor.addEventListener("toggle", () => {
  if (sizeEditor.open) syncSizeControls(settings.size);
});

seedEditor.addEventListener("toggle", () => {
  if (!seedEditor.open) return;
  seedField.value = settings.seed;
  seedField.focus();
  seedField.select();
});

document.getElementById("new-maze").addEventListener("click", () => {
  let seed = window.crypto.getRandomValues(new Uint32Array(1))[0];
  if (seed === settings.seed) seed = (seed + 1) >>> 0;
  seedField.value = seed;
  loadSimulation({ seed });
});

document.getElementById("seed-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const seed = seedField.valueAsNumber;
  closeEditor(seedEditor);
  if (seed !== settings.seed || failed) loadSimulation({ seed });
});

sizeSlider.addEventListener("input", () => {
  const size = initial.sizes[sizeSlider.valueAsNumber];
  syncSizeControls(size);
  if (size !== settings.size || failed) loadSimulation({ size });
});

document.getElementById("size-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const size = sizeField.valueAsNumber;
  syncSizeControls(size);
  closeEditor(sizeEditor);
  if (size !== settings.size || failed) loadSimulation({ size });
});

document.getElementById("loops").addEventListener("change", (event) => {
  loadSimulation({ loops: event.target.checked });
});

document.getElementById("algorithms").addEventListener("change", (event) => {
  loadSimulation({ algorithm: event.target.value });
});

play.addEventListener("click", () => {
  if (failed) {
    loadSimulation({});
    return;
  }
  if (timer !== null) {
    stopPlayback();
  } else {
    if (cursor === lastStep()) cursor = 0;
    startPlayback();
  }
  renderPlayback();
});

seekButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const direction = button.dataset.seek;
    if (direction === "start") seekTo(0);
    else if (direction === "end") seekTo(lastStep());
    else seekTo(cursor + Number(direction));
  });
});

timeline.addEventListener("input", () => {
  seekTo(timeline.valueAsNumber - 1);
});

stepNumber.addEventListener("focus", () => {
  if (timer !== null) seekTo(cursor);
  stepNumber.select();
});

stepNumber.addEventListener("blur", () => {
  stepNumber.value = cursor + 1;
});

stepNumber.addEventListener("keydown", (event) => {
  if (event.key === "Escape") stepNumber.blur();
});

document.getElementById("step-form").addEventListener("submit", (event) => {
  event.preventDefault();
  seekTo(stepNumber.valueAsNumber - 1);
  stepNumber.select();
});

speed.addEventListener("input", () => setSpeed(speed.value));
speedPresets.forEach((button) => {
  button.addEventListener("click", () => setSpeed(button.dataset.speed));
});

syncSizeControls(settings.size);
renderBoard();
renderPlayback();
