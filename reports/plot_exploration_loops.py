"""Generate the report figure with `python -m reports.plot_exploration_loops`."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from algorithms.local import run_linear
from app import run_simulation
from simulation import web_models


CASES = (
    ("A", "Q-learning", "q_learning", 67, 104, 105),
    ("B", "Monte Carlo", "monte_carlo", 6, 221, 233),
)
PALETTE = ListedColormap(["#25362d", "#f5f1e3", "#adcebe", "#357453", "#aa513c"])
LOOP_COLOR = "#ad4908"


def plot_maze(ax, maze, steps, first, last):
    size = maze["size"]
    tiles = np.array(maze["open"], dtype=int)
    tiles[steps[:last]] = 2
    tiles[maze["start"]] = 3
    tiles[maze["goal"]] = 4
    edges = np.arange(size + 1) - 0.5
    ax.pcolormesh(edges, edges, tiles.reshape(size, size), cmap=PALETTE, vmin=0, vmax=4,
                  edgecolors="face", linewidth=0.15)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for name, marker in (("start", "o"), ("goal", "s")):
        row, col = divmod(maze[name], size)
        ax.plot(col, row, marker=marker, color="white", markersize=3)

    rows, cols = zip(*(divmod(cell, size) for cell in steps[first - 1:last]))
    if last - first == 1:
        ax.annotate("", (cols[-1] + 0.30, rows[-1]), (cols[0] - 0.30, rows[0]),
                    arrowprops={"arrowstyle": "<->", "color": LOOP_COLOR, "lw": 1.7,
                                "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
    else:
        ax.plot(cols, rows, color=LOOP_COLOR, linewidth=1.7)
        for center in (2, 8):
            dx = cols[center] - cols[center - 1]
            dy = rows[center] - rows[center - 1]
            ax.annotate("", (cols[center] + 0.18 * dx, rows[center] + 0.18 * dy),
                        (cols[center - 1], rows[center - 1]),
                        arrowprops={"arrowstyle": "->", "color": LOOP_COLOR, "lw": 1.7, "shrinkB": 0})
        ax.plot(cols[0], rows[0], marker="o", color=LOOP_COLOR, markersize=3)
    ax.set_axis_off()


def main():
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), layout="constrained")
    for ax, (panel, title, algorithm, seed, first, last) in zip(axes, CASES):
        settings = {"size": 21, "seed": seed, "loops": True, "algorithm": algorithm}
        result = run_simulation(settings)
        maze = result["maze"]
        greedy = result["trace"]
        ax.set_title(f"{panel}  {title} (seed {seed})\nGreedy steps {first}\N{EN DASH}{last}", fontsize=10)
        plot_maze(ax, maze, greedy["steps"], first, last)

        exploring = run_linear(maze, web_models()[algorithm]["weights"], explore=True)
        for strategy, trace in (("greedy", greedy), ("count-based exploration", exploring)):
            outcome = "exit reached" if trace["path"] else "exit not reached"
            print(f"{title} (seed {seed}), {strategy}: {len(trace['steps']) - 1} moves, {outcome}")
    for extension in ("pdf", "svg"):
        fig.savefig(Path(__file__).with_name(f"exploration-loops.{extension}"))
    plt.close(fig)


if __name__ == "__main__":
    main()
