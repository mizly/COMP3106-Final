"""Recompute archived scores and plots from recorded moves and shortest paths.

Run from the repository root with python -m reports.rescore_efficiency.
"""

import gzip
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from benchmark import across_seeds, compare_fly_topologies, compare_scaling
from metrics import EFFICIENCY_METRIC, route_efficiency


REPORTS = Path(__file__).resolve().parent
COLORS = ("#22665f", "#a05720", "#3e596d", "#604994")
SERIES = (
    ("fly", "Original FlyWire"), ("fly_rewired", "Degree-preserving rewire"),
    ("dfs_walk", "DFS walker"),
)


def read_archive(name):
    path = REPORTS / name
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as file:
        return json.load(file)


def write_archive(name, data):
    path = REPORTS / name
    content = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(gzip.compress(content, mtime=0) if path.suffix == ".gz" else content)


def rescore(data):
    for method in data["methods"].values():
        runs = method.get("runs", [method])
        if "trials" in method:
            runs = [run for trial in method["trials"] for run in trial["runs"]]
        for run in runs:
            for split, results in run.items():
                if not split.startswith("test_") or "mazes" not in results:
                    continue
                for row in results["mazes"]:
                    row["efficiency"] = route_efficiency(row["success"], row["moves"], row["shortest_moves"])
                results["summary"]["efficiency"] = mean(row["efficiency"] for row in results["mazes"])
        for split, results in method.items():
            if split.startswith("test_") and "mazes" not in results:
                scores = [run[split]["summary"]["efficiency"] for run in runs if split in run]
                results["efficiency"] = across_seeds([{"efficiency": score} for score in scores])["efficiency"]
    if "fly_topology_comparison" in data:
        data["fly_topology_comparison"] = compare_fly_topologies(data["methods"])
    if "fly_scaling" in data:
        data["fly_scaling"] = compare_scaling(data["fly_topology_comparison"])
    data["efficiency_metric"] = EFFICIENCY_METRIC


def efficiency(method, split):
    results = method[split]
    return results["summary"]["efficiency"] if "summary" in results else results["efficiency"]["mean"]


def plot_sizes(filename, layouts, series, comparisons):
    widths = [width for width, _, _ in layouts]
    positions = range(len(widths))
    fig, (scores, differences) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for (method, label), color, marker, style in zip(series, COLORS, "os^D", ("-", "--", ":", "-.")):
        values = [efficiency(data["methods"][method], split) for _, data, split in layouts]
        scores.plot(positions, values, label=label, color=color, marker=marker, linestyle=style)
    scores.set(title="A  Route efficiency", ylabel="Mean logarithmic route efficiency", ylim=(0, 1))
    scores.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    differences.axhline(0, color=COLORS[2], linestyle=":")
    for label, gaps, color in comparisons:
        differences.plot(positions, [100 * gap for gap in gaps], marker="o", label=label, color=color)
    differences.set(title="B  Paired differences", ylabel="Efficiency gap (percentage points)")
    for ax in (scores, differences):
        ax.set_xticks(list(positions), widths)
        ax.set_xlabel("Maze width (cells)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(REPORTS / filename, dpi=240)
    plt.close(fig)


def plot_seed_effects(data):
    comparisons = data["fly_topology_comparison"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True, layout="constrained")
    for ax, (split, label) in zip(axes, (("test_id", "11\N{MULTIPLICATION SIGN}11 and 15\N{MULTIPLICATION SIGN}15"),
                                       ("test_ood", "21\N{MULTIPLICATION SIGN}21"), ("pooled", "All test mazes"))):
        comparison = comparisons[split]
        ax.axvline(0, color=COLORS[2], linestyle=":")
        ax.axvline(comparison["mean"], color="#235382", linestyle="--")
        for row in comparison["per_seed"]:
            gap, seed = row["efficiency"], row["seed"]
            ax.hlines(seed, min(0, gap), max(0, gap), color="#d8e1e9")
            ax.plot(gap, seed, "o", color=COLORS[gap < 0])
        ax.set_title(label)
    axes[0].set_ylabel("Matched training seed")
    axes[0].set_yticks([row["seed"] for row in comparisons["pooled"]["per_seed"]])
    axes[0].invert_yaxis()
    fig.supxlabel("Original FlyWire efficiency minus rewired efficiency")
    fig.savefig(REPORTS / "fly-topology-effects.png", dpi=240)
    plt.close(fig)


def plot_marker_completion(data):
    fig, ax = plt.subplots(figsize=(6.5, 3.25), layout="constrained")
    splits = ("test_id", "test_ood")
    methods = (("fly_no_markers", "Markers off", -0.17, "#8facbf"),
               ("fly", "Markers on", 0.17, COLORS[0]))
    for method, label, offset, color in methods:
        rates = [data["methods"][method][split]["success_rate"]["mean"] for split in splits]
        bars = ax.bar([offset, 1 + offset], rates, width=0.3, label=label, color=color)
        ax.bar_label(bars, labels=[f"{rate:.1%}" if rate < 1 else "100%" for rate in rates], padding=3)
    ax.set_ylabel("Held-out maze completion")
    ax.set_xticks([0, 1], ["11\N{MULTIPLICATION SIGN}11 and 15\N{MULTIPLICATION SIGN}15", "21\N{MULTIPLICATION SIGN}21"])
    ax.set_ylim(0, 1.11)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=2)
    fig.savefig(REPORTS / "hidden-exit-marker-completion.png", dpi=240)
    plt.close(fig)


def main(*, plots_only=False):
    names = (
        "benchmark-results.json", "fly-training-benchmark.json.gz", "hidden-exit-benchmark.json.gz",
        "maze-scaling-benchmark.json.gz", "maze-scaling-extension.json.gz", "fly-circuit-comparison.json.gz",
        "steering-all-sizes.json.gz", "random-wiring-control.json.gz",
    )
    archives = {name: read_archive(name) for name in names}
    for data in archives.values():
        for experiment in ([data] if "methods" in data else data.values()):
            rescore(experiment)

    joint = archives["steering-all-sizes.json.gz"]
    random = archives["random-wiring-control.json.gz"]
    combined = {**joint["methods"], **random["methods"]}
    random["comparisons_against_random_wiring"] = {
        name: compare_fly_topologies(combined, original_name=name, control_name="fly_random")
        for name in ("fly", "fly_rewired")
    }
    if not plots_only:
        for name, data in archives.items():
            write_archive(name, data)

    scaling = archives["maze-scaling-benchmark.json.gz"]
    extension = archives["maze-scaling-extension.json.gz"]
    transfer_layouts = [(21, scaling, "test_ood")] + [
        (width, scaling if width <= 51 else extension, f"test_{width}") for width in range(31, 102, 10)
    ]
    joint_layouts = [(width, joint, f"test_{width}") for width in (11, 15, *range(21, 102, 10))]
    for filename, layouts in (("fly-maze-scaling.png", transfer_layouts), ("steering-all-sizes.png", joint_layouts)):
        gaps = [data["fly_topology_comparison"][split]["mean"] for _, data, split in layouts]
        plot_sizes(filename, layouts, SERIES, [("Original minus rewired", gaps, "#235382")])
    hidden_exit = archives["hidden-exit-benchmark.json.gz"]
    plot_seed_effects(hidden_exit)
    plot_marker_completion(hidden_exit)
    plot_sizes("fly-random-wiring.png", [(width, {"methods": combined}, split) for width, _, split in joint_layouts],
               (*SERIES[:2], ("fly_random", "Fixed-edge-count random")), [
                   (f"{label} minus random", [random["comparisons_against_random_wiring"][method][split]["mean"]
                                             for _, _, split in joint_layouts], color)
                   for (method, label), color in zip(SERIES[:2], COLORS)
               ])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true", help="leave archived results on disk as recorded")
    main(plots_only=parser.parse_args().plots_only)
