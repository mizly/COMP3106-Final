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
const pathLength = document.getElementById("path-length");
const seedField = document.getElementById("seed");

let result = initial.result;
let settings = result.settings;
let cursor = 0;
let timer = null;
let pending = null;
let failed = false;
let cells = [];

function frameCount() {
  return result.trace.steps.length + result.trace.path.length;
}

function renderBoard() {
  const { maze } = result;
  board.style.setProperty("--size", maze.size);
  board.setAttribute("aria-label", `${maze.size} by ${maze.size} maze with the start at top left and the goal at bottom right`);
  document.getElementById("maze-size").textContent = `${maze.size} × ${maze.size}`;
  document.getElementById("maze-seed").textContent = result.settings.seed;

  const fragment = document.createDocumentFragment();
  cells = maze.open.map(() => fragment.appendChild(document.createElement("span")));
  board.replaceChildren(fragment);
}

function renderPlayback() {
  const { maze, trace } = result;
  const explored = new Set(trace.steps.slice(0, cursor));
  const path = new Set(trace.path.slice(0, Math.max(0, cursor - trace.steps.length)));
  const current = trace.steps[cursor - 1];
  const atEnd = cursor === frameCount();
  const playing = timer !== null;
  const complete = !pending && !failed && atEnd;

  cells.forEach((cell, index) => {
    let state = maze.open[index] ? "passage" : "wall";
    if (explored.has(index)) state = "explored";
    if (path.has(index)) state = "path";
    if (index === maze.start) state = "start";
    if (index === maze.goal) state = "goal";
    cell.className = `cell ${state}${index === current ? " current" : ""}`;
  });

  let statusLabel = "Ready";
  let buttonLabel = "Run search";
  if (pending) {
    statusLabel = "Loading simulation…";
  } else if (failed) {
    statusLabel = "Could not load simulation";
    buttonLabel = "Retry";
  } else if (complete) {
    statusLabel = trace.path.length ? "Path found" : "No path found";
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
  pathLength.textContent = complete && trace.path.length ? `${trace.path.length - 1} moves` : "—";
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
