"""Plots the Pareto front of each MCTS tuning study from tune_mcts.py: mean env steps to the first failure against the mean loglikelihood per step of that failure, over the tuning seeds.

Every completed trial is drawn, feasible ones (a failure on every seed) filled and infeasible ones hollow, with the front as a staircase and the candidates saved in candidates.json labeled on it. Naive sampling on the same seeds (naive_reference.csv) is drawn per seed and as its mean, the same objectives the trials report.

Saves one figure per study to results/tuning/figures/pareto_<study_key>.png, with the steps axis reversed so faster and more likely is up and to the right. Run from experiments/holos after tune_mcts.py.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from plot_likelihood_by_budget import (
    DPI,
    MCTS_RAMP,
    MUTED,
    NAIVE_COLOR,
    SURFACE,
    TEXT,
    candidate_label,
    legend_below,
    style_axes,
)
from tune_mcts import NO_FAILURE_LOGP_PER_STEP

RESULTS_PATH = Path("results/tuning")
FRONT_COLOR = MCTS_RAMP[2]


def load_study(study_key):
    """Completed trials, the Pareto front, the candidates, and naive sampling of one tuning study.

    Returns:
        tuple: (trials.csv rows of completed trials with a "feasible" and an "on_front" column, candidates.json as a dict, naive_reference.csv)
    """
    path = RESULTS_PATH / f"power_{study_key}_per_step"
    trials = pd.read_csv(path / "trials.csv")
    trials = trials[trials["state"] == "COMPLETE"].copy()
    trials["feasible"] = trials["system_attrs_constraints:seeds_missed"] <= 0
    front = pd.read_csv(path / "pareto.csv")
    trials["on_front"] = trials["number"].isin(front["trial"])
    with open(path / "candidates.json") as f:
        candidates = json.load(f)
    naive = pd.read_csv(path / "naive_reference.csv")
    return trials, candidates, naive


def plot_pareto(trials, candidates, naive, path):
    """Every trial of one study, the front as a staircase with its candidates labeled, and naive sampling per seed and on average. The steps axis is reversed, so faster and more likely is up and to the right."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6), facecolor=SURFACE)
    # trials where no seed found a failure have no loglikelihood to plot
    shown = trials[trials["values_1"] != NO_FAILURE_LOGP_PER_STEP]
    off = shown[~shown["on_front"]]
    feasible, infeasible = off[off["feasible"]], off[~off["feasible"]]
    # a group with no trials gets no legend entry (the white study has no feasible trials)
    ax.scatter(feasible["values_0"], feasible["values_1"], s=16, color=MUTED, alpha=0.6, linewidths=0, label="feasible trial" if len(feasible) else None)
    ax.scatter(infeasible["values_0"], infeasible["values_1"], s=16, facecolors="none", edgecolors=MUTED, linewidths=0.8, alpha=0.6, label="trial that missed a seed" if len(infeasible) else None)

    front = shown[shown["on_front"]].sort_values("values_0")
    all_feasible = front["feasible"].all()
    front_label = "Pareto front" if all_feasible else "Pareto front (no trial found a failure on every seed)"
    # the region a front point dominates has more steps and a lower loglikelihood, so the boundary holds each point's value toward more steps (leftward, on the reversed axis) until the next
    ax.plot(front["values_0"], front["values_1"], drawstyle="steps-post", color=FRONT_COLOR, linewidth=2)
    ax.scatter(front["values_0"], front["values_1"], s=40, color=FRONT_COLOR, edgecolors=SURFACE, linewidths=1.5, zorder=3, label=front_label)

    # each candidate's (steps, log p per step, label), labeled once the layout is final
    labels = []
    for name in candidates["candidates"]:
        number = int(name.rsplit("_trial_", 1)[1])
        t = front[front["number"] == number].iloc[0]
        label = candidate_label(name)
        if not all_feasible:
            label += f" ({t['user_attrs_frac_found']:.0%} of seeds)"
        ax.scatter(t["values_0"], t["values_1"], s=110, facecolors="none", edgecolors=FRONT_COLOR, linewidths=1.2, zorder=3)
        labels.append((t["values_0"], t["values_1"], label))

    found = naive[naive["found"]]
    ax.scatter(found["steps_to_first_failure"], found["first_failure_logp_per_step"], s=16, color=NAIVE_COLOR, marker="s", alpha=0.4, linewidths=0)
    # the same objectives as a trial: mean steps over every seed (misses penalized), mean log p per step over the seeds that found one
    ax.scatter(naive["steps_to_first_failure"].mean(), found["first_failure_logp_per_step"].mean(), s=70, color=NAIVE_COLOR, marker="s", edgecolors=SURFACE, linewidths=2, zorder=3, label="naive sampling (mean, and each seed)")

    ax.set_xscale("log")
    # fewer steps on the right, like a production possibility frontier
    ax.invert_xaxis()
    # 1-2-5 ticks with short labels (2k, 50k), so a range of about a decade still gets several
    ax.xaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.margins(y=0.12)
    ax.set_xlabel("Environment steps to first failure, averaged over tuning seeds")
    ax.set_ylabel("Depth-normalized trajectory log-likelihood\nof first failure, averaged over tuning seeds")
    # inside the axes, where the fewest steps and lowest loglikelihood leave a corner empty, clear of the tick labels and the x label
    ax.annotate("Decreasing →", xy=(0.99, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=8, color=TEXT)
    style_axes(ax)
    legend_below(ax)
    fig.tight_layout()
    label_candidates(ax, labels)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def label_candidates(ax, labels, gap=11, lift=6):
    """Labels points above and to the right of each one, where the front leaves the reversed-axis plot empty, with a leader line.

    Going up in loglikelihood, each label sits lift points above its own point, or gap points above the previous label if that's higher, so labels never overlap and their leader lines never cross.

    Args:
        ax (matplotlib Axes): Axes with its final limits and position
        labels (list): (x, y, label) of each point, in data coordinates
        gap (float, optional): Minimum vertical distance between labels, in points. Defaults to 11.
        lift (float, optional): Height of a label above its point when nothing is in the way, in points. Defaults to 6.
    """
    to_points = 72 / ax.figure.dpi
    previous = -np.inf
    for x, y, label in sorted(labels, key=lambda l: l[1]):
        y_point = ax.transData.transform((x, y))[1] * to_points
        label_y = max(y_point + lift, previous + gap)
        previous = label_y
        ax.annotate(
            label, (x, y), xytext=(12, label_y - y_point), textcoords="offset points",
            ha="left", va="bottom", fontsize=7.5, color=TEXT, arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6, "shrinkB": 6},
        )


def main(study_keys=("drift", "white")):
    """Draws the Pareto front of each given study into results/tuning/figures/pareto_<study_key>.png."""
    figures_path = RESULTS_PATH / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)
    for key in study_keys:
        plot_pareto(*load_study(key), figures_path / f"pareto_{key}.png")


if __name__ == "__main__":
    main()
