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
The simulator offers DFS walker, Q-learning, Q-learning + explore, Monte Carlo,
Scent only, and both the original and rewired fly with markers on or off.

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
[fly_models.npz](fly_models.npz). These checkpoints use the 260-neuron steering
circuit and its matched rewired control from the joint-size experiment. Each fly
episode starts with a fresh recurrent state and visit counts. With markers on,
the policy ranks moves to the least-visited neighbors and playback shows visit
counts for all legal destinations. With markers off, the simulator reuses the
same checkpoint and ranks all legal moves. The network still observes capped
neighbor visit counts.
Both variants show action scores and neuron activity by cell type. Scent only
uses the least-visited rule with seeded random tie-breaking and no fly network.

The maze uses zero-based cell indices in row-major order. A trace contains
`steps` in playback order and a `path` from the start to the exit. The path
is empty if the algorithm runs out of moves before reaching the exit.

The browser calls `GET /api/simulation` with the maze settings and algorithm.
For example, request `/api/simulation?size=21&seed=3106&loops=true&algorithm=fly`.

## Train and benchmark

To reproduce the early hidden-exit benchmark with the 151-neuron circuit, run:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe benchmark.py --circuit compass --maze-seed 73107 --training-seeds 0 1 2 3 4 5 --budget 250000 --interval 25000
```

Restart Flask after replacing the checkpoint archive. The benchmark reads the
FlyWire CSV files in [flyData](flyData), selects checkpoints on 30 validation
mazes of size 11×11 and 15×15, and records per-maze results in
`benchmark-results.json`. Training uses only those two sizes. Each larger
size has a separate held-out set of 50 mazes.
Add `--fly-only` to skip the other methods or use
`--budget 4000 --interval 1000 --training-seeds 0` for a quick check.
`--web-models baseline_models.json` refreshes the linear checkpoints.

To reproduce the report's comparison across larger maze sizes:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe benchmark.py --circuit compass --scaling-only --maze-seed 73107 --seed-count 6 --workers 6 --mazes-per-size 250 --budget 250000 --interval 25000 --output maze-scaling-results.json
```

This run trains six matched pairs of marker-guided fly policies and reuses
those checkpoints on 2,250 held-out mazes across the nine larger sizes, with
250 per size. It also evaluates the DFS walker and the scent-only control.
Add `--min-test-size 61` to reproduce the follow-up on the five newest sizes
and measure the change in the per-seed efficiency gap from 61×61 to 101×101.

The FlyWire extraction and leaky recurrent cell are in [algorithms/fly.py](algorithms/fly.py).
Both fly variants evolve a linear readout using a terminal exit reward and
step and revisit costs. They choose among
the least-visited legal neighbors using the learned action scores. The benchmark
also trains each wiring condition with the explicit marker preference disabled.
For each training seed, the original circuit is paired with an independently
rewired circuit on the same validation and test mazes. A benchmark-only scent
control selects randomly among equally marked squares.
[fly-gym recurrent cell](https://github.com/ben-gitdev/fly-gym/blob/main/models/connectome_rnn_model.py)

### Compare circuit selections

The benchmark accepts `--circuit compass` (151 compass neurons), `--circuit pfl3`
(compass plus PFL3), or `--circuit steering` (compass plus PFL3 and the
FC2A, FC2B and FC2C populations). Each selection gets its own matched rewired
control. The benchmark defaults to `steering`.

To reproduce the expansion comparison, run this command once per circuit
name, changing the output filename accordingly.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe benchmark.py --scaling-only --max-test-size 41 --maze-seed 73108 --seed-count 6 --workers 2 --budget 100000 --interval 20000 --circuit pfl3 --output circuit-pfl3.json
```

The expansion pilot preceded the joint-size training used by the app.

### Train the steering circuit on every size

The joint-size benchmark trains one original and one rewired steering policy
per seed. Every candidate in an evolutionary generation sees the same batch,
with one layout from each supported size. Checkpoint selection uses separate
validation layouts at all sizes, and test results treat 21×21 like every other
size.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe benchmark.py --all-sizes --scaling-only --circuit steering --maze-seed 73109 --seed-count 6 --workers 6 --budget 1500000 --interval 250000 --output steering-all-sizes.json --fly-models fly_models.npz
```

### Test the fixed-edge-count random control

Add `--random-wiring-only` and use a separate output filename to train the
random-graph control on the same all-size splits and seeds. Omit `--fly-models`.
This control samples directed pairs without replacement, excludes
self-connections and shuffles the original weight values before the same
normalization. Each graph has 260 neurons and 4,976 connections, with degrees
free to vary.
