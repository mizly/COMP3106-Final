# FlyMaze

FlyMaze generates mazes and runs search strategies in Python.
The browser renders the maze and replays the steps returned by Flask.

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

Fly currently uses A*. Its entry point is in [algorithms/fly.py](algorithms/fly.py).

The maze uses zero-based cell indices in row-major order. A trace contains
`steps` in playback order and a `path` from start to goal, or an empty path
when the goal is unreachable.

The browser calls `GET /api/simulation` with the maze settings and algorithm.
For example, request `/api/simulation?size=21&seed=3106&loops=true&algorithm=fly`.
