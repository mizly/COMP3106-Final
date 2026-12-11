# FlyMaze

FlyMaze generates 2D mazes and compares walking agents with learned policies.
The browser renders the maze and replays the steps returned by Flask. The
seeded exit is sampled from all open squares except the start. Learned policies
see adjacent walls, their previous move and neighboring visit counts. They
discover the exit by stepping onto it. The DFS walker builds its search tree
from adjacent open squares as it moves and physically backtracks along tree
edges. For a successful run, route efficiency is `1 / (1 + ln(moves / shortest_moves))`.
Moves include revisits and backtracks, and an unsuccessful run scores zero.
The size slider has presets for 11×11 and 15×15, plus 21×21 through 101×101 in steps of 10.
Enter any whole-number size from 11 to 101 to use a custom square maze.
The simulator offers DFS walker, ADP + explore, Q-learning + explore, greedy
baselines for Q-learning and Monte Carlo, and the
original and rewired fly with markers on or off.

## Run locally

Use Python 3.9 or later. In PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m flask --app app run --debug
```

On macOS or Linux, use `.venv/bin/python` in the last two commands.
Open [FlyMaze](http://127.0.0.1:5000).

## Develop simulations

Each strategy lives in its own file in [algorithms](algorithms). To add one,
define `LABEL`, `DESCRIPTION`, and `run(maze)` in a new module, then register
the module in `STRATEGIES` in [algorithms/__init__.py](algorithms/__init__.py).
The simulation calls the registered strategy's `run(maze)` directly.

Original fly and Rewired fly replay the validation-selected checkpoints in
[fly_models.npz](fly_models.npz). Q-learning + explore and Monte Carlo have
their own checkpoints in [baseline_models.json](baseline_models.json).
The two fly policies and Q-learning + explore train and act with a quadratic
destination cost `c * n^2`, where `n` counts earlier arrivals.
The fly uses `c = 0.025` and learned scores bounded by `±0.075`. Q-learning
uses `c = 0.005`. Each legal move competes using its learned score minus the cost.
Playback shows the learned and adjusted scores as well as the destination
counts. The fly also shows neuron activity by cell type. Markers off replays
the same fly checkpoint using its raw scores and capped visit inputs.

Monte Carlo learns from completed episodes with a fixed extra reward penalty
for revisits. Playback chooses the legal move with the highest learned score.

ADP + explore acts on a map of transitions observed during the current episode.
It uses the course's optimistic exploration rule to plan toward untried
state-action pairs.

The maze uses zero-based cell indices in row-major order. A trace contains
`steps` in playback order and a `path` from the start to the exit. The path
is empty if the algorithm runs out of moves before reaching the exit.

The browser calls `GET /api/simulation` with the maze settings and algorithm.
For example, request `/api/simulation?size=21&seed=3106&loops=true&algorithm=fly`.

## Train and benchmark

### Quadratic visit-cost benchmark

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe benchmark.py --quadratic --circuit steering --maze-seed 73111 --seed-count 6 --workers 6 --budget 500000 --interval 100000 --fly-score-limit 0.075 --q-visit-cost 0.005 --output reports/quadratic-visit-benchmark.json.gz --web-models baseline_models.json --fly-models fly_models.npz
```

The run trains FlyWire, its degree-preserving rewire, Q-learning, and Monte
Carlo with six training seeds each on 11×11, 15×15, 21×21, and 31×31 mazes. It evaluates
their initial and validation-selected checkpoints alongside ADP + explore and
DFS on 200 held-out mazes. The compressed results include
each episode's efficiency and revisit rate. For FlyWire and Q-learning,
they also count decisions in which learned scores overcame the visit preference. Restart Flask after replacing
the models. With Matplotlib installed, regenerate the training diagram, maze
replay, and efficiency plot with `python -m reports.plot_quadratic_visit`.
Regenerate the greedy baseline loop diagram with `python -m reports.plot_exploration_loops`.
Build the report with `latexmk -pdf report.tex`.
