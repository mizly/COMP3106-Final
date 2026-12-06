# FlyMaze

FlyMaze runs maze generation, BFS, DFS, A*, and a fly simulation in Python.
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

Edit `simulate_fly(maze)` in [simulation.py](simulation.py) to change the fly
behavior. The starter model begins facing east, favors unvisited passages
straight ahead, and retraces its steps when it runs out of unvisited neighbors.

The maze uses zero-based cell indices in row-major order. A trace contains
`steps` in playback order and a `path` from start to goal, or an empty path
when the goal is unreachable. Fly steps record every move, including
backtracking, and may revisit cells. The path shows the route recovered at the
end of the run.

The browser calls `GET /api/simulation` with the maze settings and algorithm.
For example, request `/api/simulation?size=21&seed=3106&loops=true&algorithm=fly`.
