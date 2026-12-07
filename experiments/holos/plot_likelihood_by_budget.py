"""Plots the results of likelihood_by_budget.py: naive sampling against the tuned MCTS candidates on each power-only study.

Saves to results/likelihood_by_budget/figures:
    tradeoff.png: per seed, env steps to the first failure against the best loglikelihood per step found within the full budget
    by_budget.png: fraction of seeds with a failure, and the best loglikelihood per step found so far, against the env step budget
    failure_modes.png: when each seed's best failure happens, under the test power profile
    trajectories.png: actual power over time of naive sampling's and MCTS's fastest failure, one panel per study
    trees_<study_key>.png: the MCTS tree that found MCTS's fastest and highest loglikelihood per step failure, as it stood when it found it, one file per study

likelihood_by_budget.py keeps no trajectories, so trajectories.png rebuilds each failure it plots by rerunning its seed up to the env step that found it and replaying its disturbances. The histories are cached in results/likelihood_by_budget/<study_key>/trajectories.
It keeps no trees either, so trees_<study_key>.png reruns the same MCTS seeds up to the same env step. The trees are cached in results/likelihood_by_budget/<study_key>/trees, one row per node.

Run from experiments/holos after likelihood_by_budget.py.
"""

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import pandas as pd
import profiles
from veery.mcts import extract_path, rank_failures, run_MCTS
from veery.naive import direct_falsify
from veery.viz import use_paper_style
from helpers import load_trained_model
from likelihood_by_budget import NAIVE
from tune_mcts import MODEL_NAME, PROFILE, STUDIES, study_disturbance_dist, study_env

use_paper_style()

RESULTS_PATH = Path("results/likelihood_by_budget")
STUDY_TITLES = {"drift": "Drifting Sensor", "white": "White Noise"}
# chart tokens from the dataviz reference palette (light surface)
SURFACE = "#ffffff"
TEXT = "black"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
NAIVE_COLOR = "#eb6834"  # categorical orange, against the blue MCTS ramp
# ordinal blue ramp (steps 250, 400, 550, 700): darker means a larger lambda, i.e. more weight on likelihood
MCTS_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
# marker of each MCTS candidate, smallest lambda first, so candidates of similar blues stay apart
MCTS_MARKERS = ["o", "D", "^", "*"]
# scatter area of each marker relative to a circle's, so every shape looks about as large
MARKER_AREA = {"s": 1, "o": 1, "D": 0.55, "^": 1.2, "*": 2.4}
# a median below this fraction of seeds with a failure rests on too few seeds to plot
MIN_FRAC_FOR_MEDIAN = 0.5
DPI = 300
# falsification type to its color in trajectories.png
FAMILY_COLORS = {"naive": NAIVE_COLOR, "MCTS": MCTS_RAMP[2]}
SPEC_COLOR = (
    "#2e9e5b"  # green band of the specification in trajectories_<study_key>.png
)
# failure picked from each falsification type in trajectories_<study_key>.png, to its label
KINDS = {"fastest": "fastest", "likely": "highest log-likelihood per step"}
# sequential blue of each tree edge in trees_<study_key>.png by its node's visits, light for rarely visited
VISITS_CMAP = LinearSegmentedColormap.from_list("visits", ["#c5dcf8", *MCTS_RAMP])
FAILURE_COLOR = "#d03b3b"  # status critical, for failing nodes in trees_<study_key>.png
# tune_mcts.pareto_candidates names the points between the front's ends spread_1 (nearer fastest) and spread_2 (nearer most_likely)
CANDIDATE_LABELS = {"spread_1": "faster", "spread_2": "more likely"}


def candidate_label(name):
    """Plot label of a candidate from tune_mcts.pareto_candidates, e.g. "spread_1_trial_115" -> "faster", "fastest+knee_trial_3" -> "fastest+knee"."""
    picks = name.rsplit("_trial_", 1)[0].split("+")
    return "+".join(CANDIDATE_LABELS.get(p, p.replace("_", " ")) for p in picks)


def load_study(study_key):
    """Per-seed results of every method on one study.

    Returns:
        tuple: (methods.json as a dict, dict of method name to a dict with "failures", "best_by_budget", and "label")
    """
    study_path = RESULTS_PATH / study_key
    with open(study_path / "methods.json") as f:
        info = json.load(f)
    data = {}
    for method, hyperparams in info["methods"].items():
        if hyperparams is None:
            label = "naive sampling"
        else:
            # e.g. "fastest_trial_62" -> "MCTS fastest, λ=9.4e-04"
            label = f"MCTS {candidate_label(method)}, λ={hyperparams['lambda']:.1e}"
        data[method] = {
            "failures": pd.read_csv(study_path / method / "failures.csv"),
            "best_by_budget": pd.read_csv(study_path / method / "best_by_budget.csv"),
            "label": label,
        }
    return info, data


def method_styles(methods):
    """Color and marker for each method: naive sampling in orange squares, MCTS candidates in blue, darker with larger lambda, each in its own shape from MCTS_MARKERS."""
    mcts = sorted(
        (m for m in methods if methods[m] is not None),
        key=lambda m: methods[m]["lambda"],
    )
    # spread the candidates over the ramp, so a single candidate gets a mid step
    steps = (
        np.linspace(0, len(MCTS_RAMP) - 1, len(mcts)).round().astype(int)
        if len(mcts) > 1
        else [1]
    )
    styles = {NAIVE: {"color": NAIVE_COLOR, "marker": "s"}}
    for j, (m, i) in enumerate(zip(mcts, steps)):
        styles[m] = {"color": MCTS_RAMP[i], "marker": MCTS_MARKERS[j]}
    return styles


def style_axes(ax):
    """Recessive grid, black axes and text."""
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(TEXT)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def legend_below(ax, handles=None, labels=None, fontsize=8):
    """Legend under the axes, so it never covers data."""
    args = () if handles is None else (handles, labels)
    ax.legend(
        *args,
        fontsize=fontsize,
        frameon=False,
        labelcolor=TEXT,
        loc="upper left",
        bbox_to_anchor=(0, -0.2),
    )


def per_seed(info, d):
    """Steps to the first failure and best loglikelihood per step within the full budget for each seed (NaN where none was found)."""
    first = d["failures"].groupby("seed")["steps"].min()
    per = d["best_by_budget"]
    best = per[per["budget"] == per["budget"].max()].set_index("seed")[
        "best_logp_per_step"
    ]
    return pd.DataFrame({"first_steps": first, "best_logp_per_step": best}).reindex(
        info["seeds"]
    )


def plot_tradeoff(studies, path):
    """Per seed (small marks) and per method (median with interquartile whiskers, over seeds that found a failure): env steps to the first failure against the best loglikelihood per step within the full budget."""
    fig, axes = plt.subplots(
        1, len(studies), figsize=(5.2 * len(studies), 4.2), facecolor=SURFACE
    )
    for ax, (key, (info, data)) in zip(np.atleast_1d(axes), studies.items()):
        styles = method_styles(info["methods"])
        for method, d in data.items():
            s = per_seed(info, d).dropna()
            st = styles[method]
            n_found = len(s)
            area = MARKER_AREA[st["marker"]]
            ax.scatter(
                s["first_steps"],
                s["best_logp_per_step"],
                s=14 * area,
                color=st["color"],
                marker=st["marker"],
                alpha=0.35,
                linewidths=0,
            )
            x, y = s["first_steps"], s["best_logp_per_step"]
            mx, my = x.median(), y.median()
            ax.plot(
                [x.quantile(0.25), x.quantile(0.75)],
                [my, my],
                color=st["color"],
                linewidth=2,
            )
            ax.plot(
                [mx, mx],
                [y.quantile(0.25), y.quantile(0.75)],
                color=st["color"],
                linewidth=2,
            )
            found = (
                ""
                if n_found == len(info["seeds"])
                else f" ({n_found}/{len(info['seeds'])} seeds found a failure)"
            )
            ax.scatter(
                mx,
                my,
                s=80 * area,
                color=st["color"],
                marker=st["marker"],
                edgecolors=SURFACE,
                linewidths=1.2,
                zorder=3,
                label=d["label"] + found,
            )
        ax.axvline(
            info["max_env_steps"], color=MUTED, linewidth=1, linestyle=(0, (4, 3))
        )
        ax.text(
            info["max_env_steps"],
            ax.get_ylim()[0],
            " budget",
            color=TEXT,
            fontsize=8,
            rotation=90,
            va="bottom",
            ha="right",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Environment steps to first failure found")
        ax.set_ylabel("Max. normalized log-likelihood\nof all failures found")
        ax.set_title(STUDY_TITLES[key], loc="left", color=TEXT, fontsize=11)
        style_axes(ax)
        legend_below(ax, fontsize=10)
    fig.tight_layout()
    # under the last panel's legend, once the layout is final
    fig.canvas.draw()
    legend_box = (
        ax.get_legend().get_window_extent().transformed(fig.transFigure.inverted())
    )
    note = fig.text(
        legend_box.x0,
        legend_box.y0 - 0.02,
        "Note:",
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
        color=TEXT,
    )
    # the rest of the first line follows the bold "Note:", and the second line starts under it
    ax.annotate(
        " large markers indicate the median over all seeds that found a failure,",
        xy=(1, 1),
        xycoords=note,
        ha="left",
        va="top",
        fontsize=10,
        color=TEXT,
    )
    ax.annotate(
        "with bars spanning the 25th-75th percentiles.",
        xy=(0, 0),
        xycoords=note,
        xytext=(0, -2.5),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=10,
        color=TEXT,
    )
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_by_budget(studies, path):
    """Top row: fraction of seeds that found a failure within each budget (from the exact steps to each seed's first failure). Bottom row: median and interquartile range over those seeds of the best loglikelihood per step found within each budget, where at least MIN_FRAC_FOR_MEDIAN of the seeds found one."""
    fig, axes = plt.subplots(
        2,
        len(studies),
        figsize=(5.2 * len(studies), 6.4),
        facecolor=SURFACE,
        sharex="col",
    )
    axes = np.atleast_2d(axes.T).T if len(studies) == 1 else axes
    for col, (key, (info, data)) in enumerate(studies.items()):
        styles = method_styles(info["methods"])
        ax_found, ax_best = axes[0, col], axes[1, col]
        n_seeds = len(info["seeds"])
        for method, d in data.items():
            st = styles[method]
            first = np.sort(d["failures"].groupby("seed")["steps"].min().values)
            first = first[first <= info["max_env_steps"]]
            xs = np.concatenate([[1e3], first, [info["max_env_steps"]]])
            ys = np.concatenate(
                [[0], np.arange(1, len(first) + 1) / n_seeds, [len(first) / n_seeds]]
            )
            ax_found.step(
                xs, ys, where="post", color=st["color"], linewidth=2, label=d["label"]
            )

            per = d["best_by_budget"]
            g = per.groupby("budget")
            frac = g["n_failures"].apply(lambda n: (n > 0).mean())
            q = g["best_logp_per_step"].quantile([0.25, 0.5, 0.75]).unstack()
            q = q[frac >= MIN_FRAC_FOR_MEDIAN]
            ax_best.fill_between(
                q.index, q[0.25], q[0.75], color=st["color"], alpha=0.18, linewidth=0
            )
            ax_best.plot(
                q.index,
                q[0.5],
                color=st["color"],
                linewidth=2,
                marker=st["marker"],
                markersize=4 * np.sqrt(MARKER_AREA[st["marker"]]),
            )
        ax_found.set_ylim(0, 1.04)
        ax_found.set_ylabel("fraction of seeds with a failure")
        ax_found.set_title(STUDY_TITLES[key], loc="left", color=TEXT, fontsize=11)
        ax_best.set_ylabel(
            "best log-likelihood per step so far\n(median, IQR over seeds with one)"
        )
        ax_best.set_xlabel("env step budget")
        ax_best.set_xscale("log")
        ax_best.set_xlim(1e3, info["max_env_steps"] * 1.05)
        for ax in (ax_found, ax_best):
            style_axes(ax)
        legend_below(ax_best, *ax_found.get_legend_handles_labels())
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_failure_modes(studies, path):
    """Time step of each seed's best failure within the full budget, one row per method, under the test power profile."""
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    t = np.arange(0, testing_kwargs["episode_length"] + 1) * testing_kwargs["dt"]
    n_rows = max(len(data) for _, data in studies.values())
    fig, axes = plt.subplots(
        2,
        len(studies),
        figsize=(5.2 * len(studies), 1.6 + 0.45 * n_rows + 1.2),
        facecolor=SURFACE,
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 0.45 * n_rows]},
    )
    axes = np.atleast_2d(axes.T).T if len(studies) == 1 else axes
    rng = np.random.default_rng(0)
    for col, (key, (info, data)) in enumerate(studies.items()):
        styles = method_styles(info["methods"])
        ax_p, ax_f = axes[0, col], axes[1, col]
        ax_p.plot(t, testing_kwargs["profile"](t), color=TEXT_SECONDARY, linewidth=2)
        ax_p.set_ylabel("power demand\n(fraction)")
        ax_p.set_title(STUDY_TITLES[key], loc="left", color=TEXT, fontsize=11)
        methods = list(data)
        for row, method in enumerate(methods):
            d, st = data[method], styles[method]
            per = d["best_by_budget"]
            depth = (
                per[per["budget"] == per["budget"].max()]["best_depth"].dropna().values
            )
            # depth counts steps from the start, so the failing step ends at time depth * dt
            times = depth * testing_kwargs["dt"]
            jitter = rng.uniform(-0.18, 0.18, len(times))
            ax_f.scatter(
                times,
                row + jitter,
                s=18 * MARKER_AREA[st["marker"]],
                color=st["color"],
                marker=st["marker"],
                alpha=0.7,
                linewidths=0,
            )
        ax_f.set_yticks(range(len(methods)))
        ax_f.set_yticklabels([data[m]["label"] for m in methods], fontsize=8)
        # the same row spacing in every column, so a study with fewer methods leaves space below
        ax_f.set_ylim(n_rows - 0.5, -0.5)
        ax_f.set_xlabel("time of each seed's best failure (s)")
        ax_f.set_xlim(0, t[-1])
        for ax in (ax_p, ax_f):
            style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def select_failures(data):
    """Fastest failure (fewest env steps to find) and highest loglikelihood per step failure of naive sampling and of the MCTS candidates pooled, over every seed.

    Returns:
        dict: (family, kind) to that failure's failures.csv row, with a method column
    """
    families = {
        "naive": [NAIVE],
        "MCTS": [m for m in data if m != NAIVE],
    }
    selected = {}
    for family, methods in families.items():
        failures = pd.concat(
            [data[m]["failures"].assign(method=m) for m in methods], ignore_index=True
        )
        selected[(family, "fastest")] = failures.loc[failures["steps"].idxmin()]
        selected[(family, "likely")] = failures.loc[failures["logp_per_step"].idxmax()]
    return selected


def failure_disturbances(study_key, hyperparams, seed, steps):
    """Disturbances of the failure that a run found after the given env steps, by rerunning that seed up to it.

    Args:
        study_key (str): Key of tune_mcts.STUDIES
        hyperparams (dict): MCTS hyperparameters, or None for naive sampling
        seed (int): Seed of the run
        steps (int): Env steps the run had used when it found the failure (steps in failures.csv)

    Returns:
        list: the failure's disturbance at each step
    """
    if hyperparams is not None:
        tree, dist = rerun_mcts(study_key, hyperparams, seed, steps)
        (node,) = [n for n in rank_failures(tree, dist) if n.cost == steps]
        return [n.edge[2] for n in extract_path(node)]
    study = STUDIES[study_key]
    out = direct_falsify(
        environment=study_env(study),
        model=load_trained_model(MODEL_NAME),
        disturbance_dist=study_disturbance_dist(study),
        m=steps,
        threshold=study["threshold"],
        percent=True,
        seed=seed,
        max_env_steps=steps,
    )
    (i,) = np.flatnonzero((out["cumulative_steps"] == steps) & ~out["passed"])
    return out["disturbances"][i]


def rerun_mcts(study_key, hyperparams, seed, steps):
    """Reruns one seed's MCTS search up to the given env steps. The search only depends on the seed, so the tree matches the run in likelihood_by_budget.py up to that step.

    Returns:
        tuple: (list of the tree's Nodes with the root at index 0, the run's DisturbanceDistribution)
    """
    study = STUDIES[study_key]
    dist = study_disturbance_dist(study)
    with tempfile.TemporaryDirectory() as run_path:
        tree = run_MCTS(
            environment=study_env(study),
            model=load_trained_model(MODEL_NAME),
            disturbance_dist=dist,
            results_path=run_path,
            threshold=study["threshold"],
            iterations=10**9,
            hyperparams=hyperparams,
            percent=True,
            seed=seed,
            save_tree=False,
            max_env_steps=steps,
            save_failure_files=False,
        )
    return tree, dist


def replay(study_key, xs):
    """Power history of the controller under the given disturbances from reset.

    Returns:
        tuple: (pd.DataFrame with Time, Actual, Observed, and Desired power, path loglikelihood of xs)
    """
    study = STUDIES[study_key]
    dist = study_disturbance_dist(study)
    env, model = study_env(study), load_trained_model(MODEL_NAME)
    obs, _ = env.reset()
    for x in xs:
        action, _ = model.predict(obs, deterministic=True)
        obs, *_ = env.step(action=action, disturbance=x)
    logp = sum(np.sum(dist.logpdf(x)) for x in xs)
    return env.render(save=False)[["Time", "Actual", "Observed", "Desired"]], logp


def failure_trajectories(study_key, info, data):
    """Power history of each failure select_failures picks, rebuilt with failure_disturbances and replay unless already cached.

    Returns:
        dict: (family, kind) to a dict with "history" (pd.DataFrame from replay) and "failure" (its failures.csv row, with a method column)
    """
    cache_path = RESULTS_PATH / study_key / "trajectories"
    cache_path.mkdir(parents=True, exist_ok=True)
    out = {}
    for (family, kind), row in select_failures(data).items():
        meta = {
            "method": row["method"],
            "seed": int(row["seed"]),
            "steps": int(row["steps"]),
        }
        csv_file, meta_file = (
            cache_path / f"{family}_{kind}.csv",
            cache_path / f"{family}_{kind}.json",
        )
        cached = (
            meta_file.exists()
            and csv_file.exists()
            and json.loads(meta_file.read_text()) == meta
        )
        if cached:
            history = pd.read_csv(csv_file)
        else:
            print(f"{study_key}: rebuilding {family} {kind} failure ({meta})")
            xs = failure_disturbances(
                study_key, info["methods"][row["method"]], meta["seed"], meta["steps"]
            )
            history, logp = replay(study_key, xs)
            # the rerun must find the same failure that failures.csv recorded
            if len(xs) != row["depth"] or not np.isclose(logp, row["logp"]):
                raise RuntimeError(
                    f"{study_key} {family} {kind}: rebuilt depth {len(xs)}, logp {logp} != recorded {row['depth']}, {row['logp']}"
                )
            history.to_csv(csv_file, index=False)
            meta_file.write_text(json.dumps(meta, indent=4))
        out[(family, kind)] = {"history": history, "failure": row}
    return out


def plot_trajectories(studies, trajectories, path):
    """Actual power over time of each study's fastest failure from failure_trajectories, one axes per study, colored by falsification type, with the test power profile dashed and the specification band shaded."""
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    t = np.arange(0, testing_kwargs["episode_length"] + 1) * testing_kwargs["dt"]
    profile = testing_kwargs["profile"](t)
    fig, axes = plt.subplots(
        1, len(studies), figsize=(5.2 * len(studies), 4.2), facecolor=SURFACE, sharey=True
    )
    for ax, (key, (info, _)) in zip(np.atleast_1d(axes), studies.items()):
        threshold = info["study"]["threshold"]
        ax.fill_between(
            t,
            profile * (1 - threshold),
            profile * (1 + threshold),
            color=SPEC_COLOR,
            alpha=0.18,
            linewidth=0,
            label=f"±{threshold:.0%} specification",
        )
        ax.plot(
            t,
            profile,
            color=TEXT_SECONDARY,
            linewidth=1.5,
            linestyle=(0, (5, 3)),
            label="prescribed power",
        )
        for family, color in FAMILY_COLORS.items():
            traj = trajectories[key][family]
            h, f = traj["history"], traj["failure"]
            name = (
                "naive sampling"
                if family == "naive"
                else f"MCTS {candidate_label(f['method'])}"
            )
            label = f"{name}\n(seed {f['seed']}, {f['steps']:,} steps, LL/step {f['logp_per_step']:.2f})"
            ax.plot(h["Time"], h["Actual"], color=color, linewidth=1.8, label=label)
            ax.scatter(
                h["Time"].iloc[-1],
                h["Actual"].iloc[-1],
                s=40,
                color=color,
                marker="x",
                linewidths=1.8,
                zorder=3,
            )
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("Time, [s]")
        ax.set_title(STUDY_TITLES[key], loc="left", color=TEXT, fontsize=11)
        style_axes(ax)
        legend_below(ax, fontsize=11)
    np.atleast_1d(axes)[0].set_ylabel("Fraction of Rated Power, []")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def tree_table(tree, dist):
    """One row per node of an MCTS tree, in creation order: parent (row of the parent, -1 for the root), time, power (actual), N, Q, path_rho, cost, and logp (loglikelihood of the disturbance into the node, 0 for the root)."""
    row = {id(n): i for i, n in enumerate(tree)}
    return pd.DataFrame(
        {
            "parent": [-1 if n.parent is None else row[id(n.parent)] for n in tree],
            "time": [n.state["time"] for n in tree],
            "power": [n.state["_p"] for n in tree],
            "N": [n.N for n in tree],
            "Q": [n.Q for n in tree],
            "path_rho": [n.path_rho for n in tree],
            "cost": [n.cost for n in tree],
            "logp": [
                0.0 if n.edge is None else float(np.sum(dist.logpdf(n.edge[2])))
                for n in tree
            ],
        }
    )


def tree_path(table, node):
    """Rows of table from the root down to node."""
    path = [node]
    while table["parent"].iat[path[-1]] >= 0:
        path.append(table["parent"].iat[path[-1]])
    return path[::-1]


def mcts_trees(study_key, info, data):
    """MCTS tree that found each of MCTS's failures select_failures picks, as it stood when it found it, rebuilt with rerun_mcts and tree_table unless already cached.

    Returns:
        dict: kind to a dict with "table" (pd.DataFrame from tree_table), "node" (row of the failure in table), and "failure" (its failures.csv row, with a method column)
    """
    cache_path = RESULTS_PATH / study_key / "trees"
    cache_path.mkdir(parents=True, exist_ok=True)
    out = {}
    for (family, kind), row in select_failures(data).items():
        if family != "MCTS":
            continue
        meta = {
            "method": row["method"],
            "seed": int(row["seed"]),
            "steps": int(row["steps"]),
        }
        csv_file, meta_file = (
            cache_path / f"MCTS_{kind}.csv",
            cache_path / f"MCTS_{kind}.json",
        )
        cached = (
            meta_file.exists()
            and csv_file.exists()
            and json.loads(meta_file.read_text()) == meta
        )
        if cached:
            table = pd.read_csv(csv_file)
        else:
            print(f"{study_key}: rebuilding MCTS {kind} tree ({meta})")
            tree, dist = rerun_mcts(
                study_key, info["methods"][row["method"]], meta["seed"], meta["steps"]
            )
            table = tree_table(tree, dist)
        # env steps only grow, so the failing node created at the recorded steps is the failure
        (node,) = np.flatnonzero(
            (table["cost"] == meta["steps"]) & (table["path_rho"] < 0)
        )
        path = tree_path(table, node)
        logp = table["logp"].iloc[path].sum()
        # the rerun must find the same failure that failures.csv recorded
        if len(path) - 1 != row["depth"] or not np.isclose(logp, row["logp"]):
            raise RuntimeError(
                f"{study_key} MCTS {kind}: rebuilt depth {len(path) - 1}, logp {logp} != recorded {row['depth']}, {row['logp']}"
            )
        if not cached:
            table.to_csv(csv_file, index=False)
            meta_file.write_text(json.dumps(meta, indent=4))
        out[kind] = {"table": table, "node": node, "failure": row}
    return out


def leaf_layout(parent):
    """Row of each node in a drawing of the tree: leaves take consecutive rows in depth-first order, and each parent sits level with its child with the largest subtree, so the trunks of the search draw as straight lines and side branches peel off them.

    Args:
        parent (np.ndarray): row of each node's parent, -1 for the root at row 0
    """
    children = [[] for _ in parent]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)
    y, size, slot = np.zeros(len(parent)), np.ones(len(parent), dtype=int), 0
    # iterative post-order, since a tree can be deeper than Python's recursion limit
    stack = [(0, False)]
    while stack:
        i, visited = stack.pop()
        if children[i] and not visited:
            stack.append((i, True))
            stack.extend((c, False) for c in reversed(children[i]))
        elif children[i]:
            size[i] += size[children[i]].sum()
            y[i] = y[max(children[i], key=lambda c: size[c])]
        else:
            y[i] = slot
            slot += 1
    return y


def draw_tree(ax, table, node, y, norm):
    """Every edge of a tree from tree_table at (time, y), colored by its node's visits with the most visited on top, failing nodes marked with an x, and the path to node in black."""
    t, parent = table["time"].values, table["parent"].values
    edges = np.flatnonzero(parent >= 0)
    edges = edges[np.argsort(table["N"].values[edges])]
    segments = np.stack(
        [
            np.column_stack([t[parent[edges]], y[parent[edges]]]),
            np.column_stack([t[edges], y[edges]]),
        ],
        axis=1,
    )
    ax.add_collection(
        LineCollection(
            segments,
            colors=VISITS_CMAP(norm(table["N"].values[edges])),
            linewidths=0.8,
        )
    )
    path = tree_path(table, node)
    ax.plot(t[path], y[path], color=TEXT, linewidth=1.4, zorder=3)
    failed = table["path_rho"].values < 0
    ax.scatter(
        t[failed],
        y[failed],
        s=14,
        marker="x",
        color=FAILURE_COLOR,
        linewidths=1,
        zorder=4,
    )
    ax.scatter(
        t[node], y[node], s=50, marker="x", color=FAILURE_COLOR, linewidths=2, zorder=5
    )


def plot_trees(info, trees, path):
    """One study's trees from mcts_trees, one column per kind of failure. Top row: actual power of every node over time, with the test power profile dashed and the specification band shaded. Bottom row: the tree's branching over time, from leaf_layout. Edges are colored by their node's visits, on one scale for the whole figure."""
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    t = np.arange(0, testing_kwargs["episode_length"] + 1) * testing_kwargs["dt"]
    profile = testing_kwargs["profile"](t)
    threshold = info["study"]["threshold"]
    # the root's visits count every iteration, so the scale ends at its most visited child
    norm = LogNorm(
        1, max(tr["table"]["N"].iloc[1:].max() for tr in trees.values())
    )
    fig, axes = plt.subplots(
        2,
        len(KINDS),
        figsize=(5.2 * len(KINDS), 7.6),
        facecolor=SURFACE,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.2]},
    )
    for col, (kind, kind_label) in enumerate(KINDS.items()):
        ax_p, ax_s = axes[0, col], axes[1, col]
        tr = trees[kind]
        table, node, f = tr["table"], tr["node"], tr["failure"]
        ax_p.fill_between(
            t,
            profile * (1 - threshold),
            profile * (1 + threshold),
            color=SPEC_COLOR,
            alpha=0.18,
            linewidth=0,
        )
        ax_p.plot(
            t, profile, color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (5, 3))
        )
        draw_tree(ax_p, table, node, table["power"].values, norm)
        draw_tree(ax_s, table, node, leaf_layout(table["parent"].values), norm)
        ax_s.autoscale_view()
        ax_p.set_title(
            f"{kind_label.capitalize()} failure, MCTS {candidate_label(f['method'])}\n"
            f"seed {f['seed']}, {len(table):,} nodes after {f['steps']:,} steps",
            loc="left",
            color=TEXT,
            fontsize=10,
        )
        ax_p.set_ylabel("Fraction of Rated Power, []")
        ax_s.set_ylabel("tree branches")
        ax_s.set_yticks([])
        ax_s.set_xlabel("Time, [s]")
        ax_s.set_xlim(0, t[-1])
        for ax in (ax_p, ax_s):
            style_axes(ax)
        ax_s.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], color=TEXT, linewidth=1.4),
        plt.Line2D(
            [], [], color=FAILURE_COLOR, marker="x", linestyle="", markersize=6
        ),
        plt.Line2D([], [], color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (5, 3))),
        plt.Rectangle((0, 0), 1, 1, color=SPEC_COLOR, alpha=0.18, linewidth=0),
    ]
    labels = [
        "path to the failure",
        "failing node",
        "prescribed power",
        f"±{threshold:.0%} specification",
    ]
    fig.tight_layout()
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=VISITS_CMAP),
        ax=axes,
        shrink=0.6,
        pad=0.02,
    )
    cbar.set_label("visits to the edge's node, N", color=TEXT)
    cbar.outline.set_visible(False)
    axes[1, 0].legend(
        handles,
        labels,
        fontsize=8,
        frameon=False,
        labelcolor=TEXT,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
    )
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main(study_keys=("drift", "white")):
    """Draws every figure for the given studies into results/likelihood_by_budget/figures."""
    figures_path = RESULTS_PATH / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)
    studies = {key: load_study(key) for key in study_keys}
    plot_tradeoff(studies, figures_path / "tradeoff.png")
    plot_by_budget(studies, figures_path / "by_budget.png")
    plot_failure_modes(studies, figures_path / "failure_modes.png")
    trajectories = {
        key: {
            family: traj
            for (family, kind), traj in failure_trajectories(key, info, data).items()
            if kind == "fastest"
        }
        for key, (info, data) in studies.items()
    }
    plot_trajectories(studies, trajectories, figures_path / "trajectories.png")
    for key, (info, data) in studies.items():
        plot_trees(info, mcts_trees(key, info, data), figures_path / f"trees_{key}.png")


if __name__ == "__main__":
    main()
