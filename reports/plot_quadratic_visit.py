"""Build the quadratic visit-cost benchmark figures with `python -m reports.plot_quadratic_visit`."""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba
from matplotlib.patches import FancyBboxPatch

from simulation import generate_maze, simulate


SERIES = (
    ("fly", "Original FlyWire", "#17644e", "o", "-"),
    ("fly_rewired", "Rewired FlyWire", "#b55222", "s", "-"),
    ("q_learning_explore", "Q-learning", "#285ea0", "D", "-"),
    ("monte_carlo", "Monte Carlo", "#9b366d", "v", "-"),
    ("adp_explore", "ADP + explore", "#744c96", "^", "--"),
    ("dfs_walk", "DFS walker", "#343834", "P", "--"),
)
REPORTS = Path(__file__).parent
INK = "#253b39"
ACCENT = "#b55222"


def plot_efficiency(data):
    splits = [name for name in data["splits"] if name.startswith("test_")]
    sizes = [int(name.removeprefix("test_")) for name in splits]
    fig, ax = plt.subplots(figsize=(6.3, 3.1), layout="constrained")
    for key, label, color, marker, style in SERIES:
        method = data["methods"][key]
        values = [method[split]["efficiency"]["mean"] if "runs" in method
                  else method[split]["summary"]["efficiency"] for split in splits]
        ax.plot(sizes, values, color=color, marker=marker, linestyle=style, label=label,
                linewidth=1.5, markersize=5, markerfacecolor="white")
    ax.set(xlabel="Maze width (cells)", ylabel="Mean route efficiency", ylim=(0, 1), xticks=sizes)
    ax.grid(axis="y", color="#dedede", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", frameon=False, fontsize=8, ncol=3)
    fig.savefig(REPORTS / "quadratic-visit-efficiency.pdf")
    plt.close(fig)


def box(ax, center, width, height, label, *, accent=False):
    x, y = center
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#fff0e4" if accent else "#eef4f0",
                                edgecolor=ACCENT if accent else INK, linewidth=0.85))
    ax.text(x, y, label, ha="center", va="center", fontsize=9, color=INK)


def arrow(ax, origin, end, *, color=INK):
    ax.annotate("", end, origin, arrowprops={"arrowstyle": "->", "color": color,
                                           "linewidth": 1, "shrinkA": 0, "shrinkB": 0})


def plot_workflow():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.text(0.025, 0.95, "Action selection", fontweight="bold", color=INK)
    for x, width, label in ((0.115, 0.17, "Local\nobservation"),
                            (0.34, 0.19, "Learned score\nFlyWire or Q-learning"),
                            (0.62, 0.22, "Adjusted score\nlearned score − cost"),
                            (0.875, 0.17, "Choose a\nlegal move")):
        box(ax, (x, 0.79), width, 0.18, label)
    for start, end in ((0.21, 0.235), (0.444, 0.50), (0.74, 0.78)):
        arrow(ax, (start, 0.79), (end, 0.79))
    box(ax, (0.34, 0.52), 0.19, 0.15, "Destination cost\n$c n^2$ for $n$ visits", accent=True)
    arrow(ax, (0.444, 0.52), (0.575, 0.688), color=ACCENT)
    ax.text(0.025, 0.376, "Learning", fontweight="bold", color=INK)
    box(ax, (0.22, 0.18), 0.34, 0.19, "Reward for the chosen move\nexit reward − step cost − $c n^2$", accent=True)
    box(ax, (0.72, 0.26), 0.43, 0.11, "FlyWire · rank readouts by episode return")
    box(ax, (0.72, 0.095), 0.43, 0.11, "Q-learning · update from each transition")
    arrow(ax, (0.40, 0.22), (0.495, 0.26))
    arrow(ax, (0.40, 0.14), (0.495, 0.095))
    fig.savefig(REPORTS / "quadratic-visit-workflow.pdf")
    plt.close(fig)


def plot_replay(data):
    # Use the first held-out 21-by-21 maze and the validation-selected web checkpoints.
    layout = data["splits"]["test_21"][0]
    size, seed, loops = layout["size"], layout["seed"], layout["loops"]
    maze = generate_maze(size, seed, loops)
    agents = (
        ("fly", "Original FlyWire"), ("q_learning_explore", "Q-learning"),
        ("monte_carlo", "Monte Carlo"), ("adp_explore", "ADP + explore"),
    )
    replays = [simulate(maze, name, utilities=name == "fly") for name, _ in agents]
    counts = [np.bincount(trace["steps"], minlength=size**2).reshape(size, size) for trace in replays]
    norm = LogNorm(vmin=1, vmax=max(visits.max() for visits in counts))
    cmap = LinearSegmentedColormap.from_list("visits", ["#ccece3", "#429c9e", "#153451"])
    walls = ~np.asarray(maze["open"]).reshape(size, size)
    fig, axes = plt.subplots(1, len(agents), figsize=(7, 2.25), layout="constrained")
    for ax, (_, label), trace, visits in zip(axes, agents, replays, counts):
        colors = cmap(norm(np.maximum(visits, 1)))
        colors[visits == 0] = to_rgba("#f1eee7")
        colors[walls] = to_rgba(INK)
        ax.imshow(colors, interpolation="nearest")
        outcome = " moves" if trace["path"] else " moves, timed out"
        ax.set_title(f"{label}\n{len(trace['steps']) - 1}{outcome}", fontsize=9)
        for key, marker, edge in (("start", "o", "#17644e"), ("goal", "s", "#a83f26")):
            row, col = divmod(maze[key], size)
            ax.plot(col, row, marker=marker, color="white", markeredgecolor=edge,
                    markeredgewidth=1.1, markersize=5)
        ax.set_axis_off()
    fly_trace = replays[0]
    for move, decision in enumerate(fly_trace["decisions"], start=1):
        visits = decision["markers"]
        if visits[decision["action"]] > min(count for count in visits if count is not None):
            start_row, start_col = divmod(fly_trace["steps"][move - 1], size)
            end_row, end_col = divmod(fly_trace["steps"][move], size)
            axes[0].annotate("", (end_col, end_row), (start_col, start_row),
                             arrowprops={"arrowstyle": "-|>", "color": "#ef7937", "linewidth": 1.6})
            break
    scale = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                         orientation="horizontal", fraction=0.08, pad=0.04, shrink=0.66)
    ticks = sorted({int(norm.vmax), *(2**power for power in range(int(np.log2(norm.vmax)) + 1))})
    scale.set_ticks(ticks, labels=ticks)
    scale.set_label("Visits per square", fontsize=9)
    scale.ax.minorticks_off()
    fig.savefig(REPORTS / "quadratic-visit-replay.pdf")
    plt.close(fig)


def main():
    with gzip.open(REPORTS / "quadratic-visit-benchmark.json.gz", "rt", encoding="utf-8") as file:
        data = json.load(file)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    plot_efficiency(data)
    plot_workflow()
    plot_replay(data)


if __name__ == "__main__":
    main()
