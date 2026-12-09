const initial = JSON.parse(document.getElementById("initial-simulation").textContent);
const board = document.getElementById("maze-board");
const statusElement = document.getElementById("status");
const description = document.getElementById("algorithm-description");
const play = document.getElementById("play");
const playLabel = document.getElementById("play-label");
const playIcon = play.firstElementChild;
const step = document.getElementById("step");
const reset = document.getElementById("reset");
const speed = document.getElementById("speed");
const exploredCount = document.getElementById("explored");
const metricsFields = {
  moves: document.getElementById("moves"),
  shortest: document.getElementById("shortest-moves"),
  efficiency: document.getElementById("efficiency"),
  stretch: document.getElementById("path-stretch"),
  expansions: document.getElementById("expansions"),
  time: document.getElementById("compute-time"),
};
const actionScores = document.getElementById("action-scores");
const actionScoresLabel = document.getElementById("action-scores-label");
const actionValues = [...actionScores.querySelectorAll("[data-action]")];
const neuronActivity = document.getElementById("neuron-activity");
const activityValues = [...neuronActivity.querySelectorAll("[data-cell-type]")];
const seedField = document.getElementById("seed");

let result = initial.result;
let settings = result.settings;
let cursor = 0;
let timer = null;
let pending = null;
let failed = false;
let cells = [];

function frameCount() {
  const { trace } = result;
  return trace.steps.length + (trace.trajectory ? 0 : trace.path.length);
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
  const explored = new Set(trace.steps.slice(0, cursor));
  const current = trace.steps[cursor - 1];
  const atEnd = cursor === frameCount();
  const playing = timer !== null;
  const complete = !pending && !failed && atEnd;
  const pathFrames = trace.trajectory ? (complete ? trace.path.length : 0) : cursor - trace.steps.length;
  const path = new Set(trace.path.slice(0, Math.max(0, pathFrames)));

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
  let buttonLabel = trace.trajectory ? "Run policy" : "Run search";
  if (pending) {
    statusLabel = "Loading simulation…";
  } else if (failed) {
    statusLabel = "Could not load simulation";
    buttonLabel = "Retry";
  } else if (complete) {
    statusLabel = metrics.success ? "Path found" : (trace.trajectory ? "Goal not reached" : "No path found");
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
  metricsFields.moves.textContent = trace.trajectory ? Math.max(0, cursor - 1) : (complete ? metrics.moves : "—");
  metricsFields.shortest.textContent = complete ? (metrics.shortest_moves ?? "—") : "—";
  metricsFields.efficiency.textContent = complete ? metrics.efficiency.toFixed(3) : "—";
  metricsFields.stretch.textContent = complete && metrics.path_stretch !== null ? `${metrics.path_stretch.toFixed(2)}×` : "—";
  metricsFields.expansions.textContent = complete ? (metrics.search_expansions ?? "—") : "—";
  metricsFields.time.textContent = complete ? `${metrics.test_ms.toFixed(2)} ms` : "—";

  actionScores.hidden = !trace.decisions || Boolean(pending) || failed;
  const decision = trace.decisions?.[cursor - 2];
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
    activityValues.forEach((element, index) => {
      element.textContent = decision?.activity[index]?.toFixed(3) ?? "—";
    });
  }
  play.disabled = Boolean(pending);
  step.disabled = Boolean(pending) || failed || atEnd || playing;
  reset.disabled = Boolean(pending) || failed || (!playing && cursor === 0);
}

function stopPlayback() {
  window.clearInterval(timer);
  timer = null;
}

function advance() {
  cursor = Math.min(cursor + 1, frameCount());
  if (cursor === frameCount()) stopPlayback();
  renderPlayback();
}

function startPlayback() {
  timer = window.setInterval(advance, 48 / Number(speed.value));
}

async function loadSimulation(changes) {
  settings = { ...settings, ...changes };
  pending?.abort();
  const request = new AbortController();
  pending = request;
  failed = false;
  stopPlayback();
  cursor = 0;
  description.textContent = initial.algorithms[settings.algorithm][1];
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

document.getElementById("new-maze").addEventListener("click", () => {
  let seed = window.crypto.getRandomValues(new Uint32Array(1))[0];
  if (seed === settings.seed) seed = (seed + 1) >>> 0;
  seedField.value = seed;
  loadSimulation({ seed });
});

document.getElementById("seed-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const seed = seedField.valueAsNumber;
  seedField.value = seed;
  loadSimulation({ seed });
});

document.getElementById("size").addEventListener("change", (event) => {
  loadSimulation({ size: Number(event.target.value) });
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
    if (cursor === frameCount()) cursor = 0;
    startPlayback();
  }
  renderPlayback();
});

step.addEventListener("click", advance);
reset.addEventListener("click", () => {
  stopPlayback();
  cursor = 0;
  renderPlayback();
});
speed.addEventListener("change", () => {
  if (timer !== null) {
    stopPlayback();
    startPlayback();
  }
});

renderBoard();
renderPlayback();
