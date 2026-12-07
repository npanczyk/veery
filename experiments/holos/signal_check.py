"""Checks whether the MCTS node score can tell sibling children apart on Holos.

At each depth, a parent node is reached by nominal steps, n_children children are created the way Node.extend does (one sampled disturbance step each), and every child is scored with MCTS.score n_reps times. Each repetition uses a new rollout seed, shared by all siblings when common random numbers are on, the way MCTS scores siblings. Reported per depth:
    child_effect_sd: spread of the children's mean scores, i.e. how much the child actually changes Q
    comparison_noise_sd: spread of the score difference between two siblings across repetitions, i.e. the noise in one comparison
    snr: child_effect_sd / comparison_noise_sd
    rank_agreement: how often a pair of siblings is ordered the same way across the repetitions where they differ (0.5 is a coin flip, 1 is always consistent)
    tie_fraction: fraction of sibling comparisons where both get exactly the same Q, which gives the search nothing to go on

main() saves signal_check.csv and sibling_scores.npz to a run folder (results/signal_check/base by default: the tuning setup with actuator noise and no state noise) and draws its figures there. check_state_noise() runs main() for several noise levels on one state variable (e.g. coolant temperature) and overlays them on the base run in results/signal_check/<variable>. plot_signal_check() redraws an overlay from saved runs.

Runs on the pke.py model before the fuel heat balance fix are archived in results/pre_pkefix/signal_check.

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from veery.mcts import MCTS
from veery.naive import direct_falsify
from veery.viz import use_paper_style
import env
import profiles
from helpers import load_trained_model
from tune_mcts import (
    FIXED,
    MODEL_NAME,
    OBS_DRIFT,
    PROFILE,
    SIGMA_DTHETA,
    THRESHOLD,
    TIE_BREAK_LAMBDA,
    make_disturbance_dist,
)

use_paper_style()

RESULTS_PATH = Path("results/signal_check")
SCORE = "rollouts only"
# score differences below this come only from the lambda tie-breaker (1e-6 * loglikelihood differences of ~2), so they count as ties
TIE_TOLERANCE = 1e-5
INK = "black"
MUTED_INK = "#52514e"
# the run main() saves by default: the tuning setup (FIXED) with actuator noise and no state noise.
# Runs on the pke.py model before the fuel heat balance fix are archived in results/pre_pkefix/signal_check
BASE_PATH = RESULTS_PATH / "base"
# runs overlaid by plot_signal_check by default: (label, folder, color)
RUNS = [("no state noise", BASE_PATH, MUTED_INK)]


def advance(alg, snap, path_rho, n_steps):
    """Takes n_steps nominal steps (sampled disturbances) from snap.

    Returns:
        tuple: snapshot and path robustness after the steps
    """
    observation = alg.environment.set_snapshot(snap)
    for _ in range(n_steps):
        action, _ = alg.model.predict(observation=observation, deterministic=True)
        x = alg.disturbance_dist.sample(state=alg.environment.state, action=action)
        observation, *_ = alg.environment.step(action=action, disturbance=x)
        path_rho = min(
            path_rho,
            alg.environment.state_robustness(threshold=alg.threshold, percent=alg.percent),
        )
    return alg.environment.get_snapshot(), path_rho


def make_children(alg, parent_snap, parent_path_rho, n_children):
    """Creates sibling children of a parent the way Node.extend does.

    Args:
        alg (MCTS): algorithm whose environment, model, and disturbance distribution are used
        parent_snap (dict): snapshot of the parent's state
        parent_path_rho (float): minimum robustness along the path to the parent
        n_children (int): number of children

    Returns:
        list: (snapshot, disturbance, step robustness, path robustness) for each child
    """
    children = []
    for _ in range(n_children):
        observation = alg.environment.set_snapshot(parent_snap)
        action, _ = alg.model.predict(observation=observation, deterministic=True)
        x = alg.disturbance_dist.sample(state=alg.environment.state, action=action)
        alg.environment.step(action=action, disturbance=x)
        rho_step = alg.environment.state_robustness(threshold=alg.threshold, percent=alg.percent)
        children.append(
            (alg.environment.get_snapshot(), x, rho_step, min(parent_path_rho, rho_step))
        )
    return children


def signal_at_depth(alg, root_snap, depth, n_children, n_reps, crn, seed):
    """Scores n_children siblings at one depth n_reps times and summarizes how well the score separates them.

    Returns:
        tuple: dict of summary statistics, and the scores q[rep, child]
    """
    # reseed per depth, so runs with and without common random numbers score the same parent and children
    alg.disturbance_dist.seed([seed, depth])
    parent_snap, parent_path_rho = advance(alg, root_snap, np.inf, depth)
    children = make_children(alg, parent_snap, parent_path_rho, n_children)
    rep_seeds = np.random.default_rng([seed, depth, 1]).integers(2**63, size=n_reps)
    q = np.array(
        [
            [
                alg.score(
                    snapshot=snap,
                    x=x,
                    step_rho=step_rho,
                    rollout_seed=int(rep_seed) if crn else None,
                )
                for snap, x, step_rho, _ in children
            ]
            for rep_seed in rep_seeds
        ]
    )
    pairs = list(combinations(range(n_children), 2))
    diffs = np.array([q[:, a] - q[:, b] for a, b in pairs])
    # center each repetition on its sibling mean, so noise shared by all siblings (common random numbers) isn't counted as noise
    q_centered = q - q.mean(axis=1, keepdims=True)
    # the remaining noise in each child's mean over reps, subtracted so the child effect isn't inflated by noise
    noise_of_means = np.mean(np.var(q_centered, axis=0, ddof=1)) / n_reps
    child_effect_sd = np.sqrt(
        max(np.var(q_centered.mean(axis=0), ddof=1) - noise_of_means, 0)
    )
    comparison_noise_sd = np.mean(np.std(diffs, axis=1, ddof=1))
    # exact ties, e.g. when every sibling's minimum comes from something they share
    differ = np.abs(diffs) > TIE_TOLERANCE
    tie_fraction = 1 - np.mean(differ)
    # ties say nothing about ranking, so each pair's agreement only counts the repetitions where the siblings differ
    informative = np.any(differ, axis=1)
    p_less = np.array(
        [np.mean(d[m] < 0) for d, m in zip(diffs[informative], differ[informative])]
    )
    summary = {
        "depth": depth,
        "common_random_numbers": crn,
        "child_effect_sd": float(child_effect_sd),
        "comparison_noise_sd": float(comparison_noise_sd),
        "snr": float(child_effect_sd / comparison_noise_sd)
        if comparison_noise_sd > 0
        else np.nan,
        "rank_agreement": (
            float(np.mean(np.maximum(p_less, 1 - p_less)))
            if informative.any()
            else np.nan
        ),
        "tie_fraction": float(tie_fraction),
        "mean_q": float(q.mean()),
    }
    return summary, q


def state_noise_label(state_sigmas):
    """Short label for the state noise of a run, e.g. "Tc2" for {"Tc": 2}, or "" for none."""
    return "_".join(f"{k}{float(v):g}" for k, v in sorted((state_sigmas or {}).items()) if v)


def scores_key(sigma, crn, seed, depth, state_label=""):
    """Key of a score matrix in sibling_scores.npz."""
    # :g so the key is the same whether sigma comes back from the csv as 0.0 or was passed as 0
    key = f"sigma{float(sigma):g}_crn{int(crn)}_seed{int(seed)}_depth{int(depth)}"
    return key + (f"_{state_label}" if state_label else "")


def sigma_label(sigma):
    return "observation noise only" if sigma == 0 else f"actuator σ = {sigma:g} deg/step"


def style_axis(ax):
    ax.grid(color=MUTED_INK, alpha=0.15, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelcolor=INK)


def plot_signal_by_depth(df, colors, results_path):
    """Stacked panels against depth for each run: the power profile, snr, child effect, rank agreement, and tie fraction, with common random numbers on."""
    on = df[df["common_random_numbers"]]
    series = list(colors)
    depths = sorted(on["depth"].unique())
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    profile = testing_kwargs["profile"]
    t = np.arange(0, max(depths) + 21)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(8, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [0.7, 1, 1, 1, 1]},
    )
    ax = axes[0]
    ax.plot(t, profile(t), color=MUTED_INK, linewidth=2)
    ax.plot(depths, profile(np.array(depths)), "o", color=INK, markersize=6)
    ax.set_ylabel("desired power\n(fraction)", color=INK)
    ax.set_title(
        f"Can the node score tell siblings apart?\n{sigma_label(on['sigma_dtheta'].iloc[0])}, common random numbers on",
        loc="left",
        color=INK,
    )

    panels = [
        ("snr", "signal / noise\n(child effect ÷ comparison noise)"),
        ("child_effect_sd", "child effect sd"),
        ("rank_agreement", "rank agreement\n(where siblings differ)"),
        ("tie_fraction", "fraction of comparisons\nthat are exact ties"),
    ]
    line_ends = []
    for ax, (column, ylabel) in zip(axes[1:], panels):
        for name in series:
            rows = on[on["series"] == name]
            # faint per-seed points behind the mean line
            ax.scatter(rows["depth"], rows[column], color=colors[name], alpha=0.3, s=14, linewidths=0)
            mean = rows.groupby("depth")[column].mean()
            ax.plot(
                mean.index,
                mean.values,
                "-o",
                color=colors[name],
                linewidth=2,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
                label=name,
            )
            if column == "tie_fraction":
                line_ends.append((mean.values[-1], name.split(" (")[0], mean.index[-1]))
        ax.set_ylabel(ylabel, color=INK)
    axes[3].axhline(0.5, color=MUTED_INK, linestyle="--", linewidth=1)
    axes[3].annotate(
        "coin flip", (0, 0.5), xytext=(2, 4), textcoords="offset points", color=INK, fontsize=9
    )
    axes[4].set_ylim(-0.05, 1.05)
    # direct labels at the line ends of the tie panel, in ink, spread apart so they don't collide
    min_gap = 0.08
    previous = -np.inf
    for y, label, x in sorted(line_ends):
        y_label = max(y, previous + min_gap)
        axes[4].annotate(
            label,
            (x, y),
            xytext=(x + 6, y_label),
            textcoords="data",
            va="center",
            color=INK,
            fontsize=9,
        )
        previous = y_label
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    axes[4].set_xlabel("node depth (episode time step)", color=INK)
    for ax in axes:
        style_axis(ax)
    axes[1].set_xlim(min(t), max(t) + 45)
    fig.tight_layout()
    fig.savefig(results_path / "signal_by_depth.png", dpi=200)
    plt.close(fig)


def plot_crn_noise_reduction(df, colors, results_path):
    """Comparison noise with common random numbers off and on, for each run, pooled over depths and seeds."""
    series = list(colors)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    offsets = np.linspace(-0.08, 0.08, len(series))
    for name, offset in zip(series, offsets):
        rows = df[df["series"] == name]
        means = []
        for x, crn in enumerate([False, True]):
            values = rows[rows["common_random_numbers"] == crn]["comparison_noise_sd"]
            ax.scatter(np.full(len(values), x + offset), values, color=colors[name], alpha=0.25, s=14, linewidths=0)
            means.append(values.mean())
        ax.plot(
            np.array([0, 1]) + offset,
            means,
            "-o",
            color=colors[name],
            linewidth=2,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            # the reduction factor goes in the legend, since the lines end too close together to label directly
            label=f"{name}: {means[0] / means[1]:.0f}× lower",
        )
    ax.set_yscale("log")
    ax.set_xticks([0, 1], ["independent rollouts", "common random numbers"])
    ax.set_xlim(-0.4, 1.6)
    ax.set_ylabel("comparison noise sd (log scale)", color=INK)
    ax.set_title("Noise in one sibling comparison", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(results_path / "crn_noise_reduction.png", dpi=200)
    plt.close(fig)


def plot_sibling_scores(scores, sigma, colors, depth, seed, results_path, state_labels=None):
    """Raw sibling scores at one depth for each run: one gray line per repetition connecting the siblings, with independent rollouts and with common random numbers."""
    series = list(colors)
    fig, axes = plt.subplots(
        len(series), 2, figsize=(8, 2.6 * len(series)), sharey="row", squeeze=False
    )
    for row, name in enumerate(series):
        for col, crn in enumerate([False, True]):
            ax = axes[row, col]
            q = scores[name][
                scores_key(sigma, crn, seed, depth, (state_labels or {}).get(name, ""))
            ]
            # sort children by mean score, so a consistent ranking shows as parallel, rising lines
            order = np.argsort(q.mean(axis=0))
            x = np.arange(q.shape[1])
            for rep in q[:, order]:
                ax.plot(x, rep, color=MUTED_INK, alpha=0.35, linewidth=1)
            ax.plot(
                x,
                q[:, order].mean(axis=0),
                "o",
                color=colors[name],
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
            )
            ax.set_xticks(x, [])
            style_axis(ax)
            if row == 0:
                ax.set_title(
                    "common random numbers" if crn else "independent rollouts",
                    color=INK,
                )
            if col == 0:
                ax.set_ylabel(f"Q\n{name.replace(' (', chr(10) + '(')}", color=INK, fontsize=9)
            if row == len(series) - 1:
                ax.set_xlabel("sibling (sorted by mean Q)", color=INK)
    fig.suptitle(
        f"Sibling scores at depth {depth} (seed {seed}, {sigma_label(sigma)})\ngray lines are repetitions, dots are means",
        x=0.01,
        ha="left",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(results_path / f"sibling_scores_depth{depth}.png", dpi=200)
    plt.close(fig)


def plot_signal_check(
    runs=RUNS,
    sigma_dtheta=SIGMA_DTHETA,
    figures_path=RESULTS_PATH,
    sibling_depth=150,
    sibling_seed=0,
):
    """Overlays the saved results of several runs at one actuator noise level and saves the figures.

    Args:
        runs (list, optional): (label, folder, color) for each run, each folder holding signal_check.csv and sibling_scores.npz. Defaults to RUNS.
        sigma_dtheta (float, optional): Actuator noise level to compare at, in deg/step. Defaults to SIGMA_DTHETA.
        figures_path (Path, optional): Folder the figures are saved to. Defaults to RESULTS_PATH.
        sibling_depth (int, optional): Depth of the sibling score figure. Defaults to 150.
        sibling_seed (int, optional): Seed of the sibling score figure. Defaults to 0.
    """
    figures_path = Path(figures_path)
    figures_path.mkdir(parents=True, exist_ok=True)
    dfs, scores, colors, state_labels = [], {}, {}, {}
    for name, folder, color in runs:
        # keep_default_na so a run without state noise reads back as "" rather than NaN
        df = pd.read_csv(Path(folder) / "signal_check.csv", keep_default_na=False)
        df = df[np.isclose(df["sigma_dtheta"], sigma_dtheta)].assign(series=name)
        dfs.append(df)
        scores[name] = np.load(Path(folder) / "sibling_scores.npz")
        colors[name] = color
        state_labels[name] = str(df["state_noise"].iloc[0])
    df = pd.concat(dfs, ignore_index=True)
    plot_signal_by_depth(df, colors, figures_path)
    plot_crn_noise_reduction(df, colors, figures_path)
    if sibling_depth in df["depth"].values:
        plot_sibling_scores(
            scores, sigma_dtheta, colors, sibling_depth, sibling_seed, figures_path, state_labels
        )


def main(
    sigma_dtheta=SIGMA_DTHETA,
    depths=(20, 60, 100, 130, 150, 170),
    seeds=(0, 1, 2),
    horizon=FIXED["horizon"],
    n_rollouts=3,
    n_children=8,
    n_reps=8,
    threshold=THRESHOLD,
    aggregate=FIXED["aggregate"],
    state_sigmas=None,
    results_path=BASE_PATH,
    plot=True,
    obs_drift=OBS_DRIFT,
):
    """Runs the signal check at one actuator noise level, with and without common random numbers, saves the results to results_path, and redraws the comparison figures.

    Args:
        sigma_dtheta (float, optional): Actuator noise in deg/step, 0 for observation noise only. Defaults to SIGMA_DTHETA.
        depths (tuple, optional): Depths of the parent nodes. Defaults to (20, 60, 100, 130, 150, 170).
        seeds (tuple, optional): Seeds for the environment and disturbances. Defaults to (0, 1, 2).
        horizon (int, optional): Max steps per scoring rollout (None runs to the end of the episode). Defaults to FIXED["horizon"].
        n_rollouts (int, optional): Rollouts per score. Defaults to 3.
        n_children (int, optional): Siblings per parent. Defaults to 8.
        n_reps (int, optional): Times each child is scored. Defaults to 8.
        threshold (float, optional): Specification threshold. Defaults to THRESHOLD.
        aggregate (str, optional): "min" or "mean" of the rollouts' robustness for Q. Defaults to FIXED["aggregate"].
        state_sigmas (dict, optional): State noise per step keyed by disturbances.Ds names, e.g. {"Tc": 2}. Defaults to None, meaning no state noise.
        results_path (Path, optional): Folder for signal_check.csv and sibling_scores.npz. Defaults to BASE_PATH (results/signal_check/base).
        plot (bool, optional): True to draw this run's figures in results_path afterwards. Defaults to True.
        obs_drift (bool, optional): True to make the power observation noise a drifting sensor bias (HolosMulti obs_drift). Defaults to OBS_DRIFT.

    Returns:
        pd.DataFrame: one row per common random numbers setting, seed, and depth
    """
    results_path = Path(results_path)
    results_path.mkdir(parents=True, exist_ok=True)
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    model = load_trained_model(MODEL_NAME)
    rows, scores = [], {}
    for crn in (False, True):
        for seed in seeds:
            alg = MCTS(
                # c, k, alpha, max_children, and k_max only affect the search, which isn't run here
                c=0,
                k=0,
                alpha=0,
                lam=TIE_BREAK_LAMBDA,
                max_children=n_children,
                disturbance_dist=make_disturbance_dist(
                    sigma_dtheta=sigma_dtheta, state_sigmas=state_sigmas or {}
                ),
                k_max=0,
                environment=env.HolosMulti(**testing_kwargs, obs_drift=obs_drift),
                model=model,
                threshold=threshold,
                percent=True,
                n_rollouts=n_rollouts,
                horizon=horizon,
                aggregate=aggregate,
            )
            alg.environment.reset(seed=seed)
            root_snap = alg.environment.get_snapshot()
            for depth in depths:
                summary, q = signal_at_depth(
                    alg, root_snap, depth, n_children, n_reps, crn, seed
                )
                rows.append(
                    {
                        "score": SCORE,
                        "n_rollouts": n_rollouts,
                        "aggregate": aggregate,
                        "sigma_dtheta": sigma_dtheta,
                        "state_noise": state_noise_label(state_sigmas),
                        "seed": seed,
                        **summary,
                    }
                )
                scores[
                    scores_key(sigma_dtheta, crn, seed, depth, state_noise_label(state_sigmas))
                ] = q
        print(f"done: common random numbers {crn}", flush=True)

    df = pd.DataFrame(rows).sort_values(["common_random_numbers", "depth", "seed"])
    df.to_csv(results_path / "signal_check.csv", index=False)
    np.savez(results_path / "sibling_scores.npz", **scores)
    if plot:
        plot_signal_check(
            runs=[(state_noise_label(state_sigmas) or "no state noise", results_path, MUTED_INK)],
            sigma_dtheta=sigma_dtheta,
            figures_path=results_path,
            sibling_seed=seeds[0],
        )

    summary = (
        df[df["common_random_numbers"]]
        .groupby("depth")[
            ["child_effect_sd", "comparison_noise_sd", "snr", "rank_agreement", "tie_fraction"]
        ]
        .mean()
        .round(4)
    )
    print(summary.to_string())
    return df


def naive_failure_rate(state_sigmas, sigma_dtheta=SIGMA_DTHETA, m=300, threshold=THRESHOLD, seed=0):
    """Fraction of m naive rollouts (direct falsification) that fail.

    Returns:
        tuple: failure probability and its standard error
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    out = direct_falsify(
        environment=env.HolosMulti(**testing_kwargs, obs_drift=OBS_DRIFT),
        model=load_trained_model(MODEL_NAME),
        disturbance_dist=make_disturbance_dist(sigma_dtheta=sigma_dtheta, state_sigmas=state_sigmas),
        m=m,
        threshold=threshold,
        percent=True,
        seed=seed,
    )
    return out["p_fail"], out["std_err"]


def check_state_noise(
    variable="Tc",
    values=(1, 2, 5),
    units="K",
    seeds=tuple(range(10)),
    naive_m=300,
):
    """Runs the signal check at each noise level on one state variable, measures naive failure rates, and overlays them on the run without state noise in results/signal_check/<variable>.

    Every level and the reference use the same seeds. Since a zero-sigma disturbance uses the same random draws as a nonzero one (fuzzing.ZeroDist), each seed gives every run the same observation and actuator noise, so the levels are compared on matched noise.

    Args:
        variable (str, optional): State variable to perturb, by its disturbances.Ds name. Defaults to "Tc".
        values (tuple, optional): Noise levels (std per step). Defaults to (1, 2, 5).
        units (str, optional): Units of the noise levels, for labels. Defaults to "K".
        seeds (tuple, optional): Seeds for every run, including the reference. Defaults to 0-9.
        naive_m (int, optional): Naive rollouts per failure rate. Defaults to 300.

    Returns:
        pd.DataFrame: naive failure rate for each level, including 0
    """
    figures_path = RESULTS_PATH / variable
    figures_path.mkdir(parents=True, exist_ok=True)
    # the reference run without state noise, at the same scoring settings and seeds
    main(seeds=seeds, results_path=BASE_PATH, plot=False)
    # the noise level is ordered: gray reference, then one blue ramp
    ramp = ["#86b6ef", "#2a78d6", "#104281", "#0d366b"]
    runs = [(f"{sigma_label(SIGMA_DTHETA)}, no state noise", BASE_PATH, MUTED_INK)]
    for value, color in zip(values, ramp):
        folder = RESULTS_PATH / f"{variable}_{value:g}"
        main(state_sigmas={variable: value}, seeds=seeds, results_path=folder, plot=False)
        runs.append((f"+ {variable} noise σ = {value:g} {units}", folder, color))

    rates = []
    for value in (0, *values):
        p_fail, std_err = naive_failure_rate({variable: value}, m=naive_m)
        rates.append({"variable": variable, "sigma": value, "p_fail": p_fail, "std_err": std_err, "m": naive_m})
        print(f"naive p_fail at sigma_{variable} = {value:g}: {p_fail:.4f} +/- {std_err:.4f}", flush=True)
    rates = pd.DataFrame(rates)
    rates.to_csv(figures_path / "naive_p_fail.csv", index=False)

    plot_signal_check(runs=runs, figures_path=figures_path)
    return rates


if __name__ == "__main__":
    main()
