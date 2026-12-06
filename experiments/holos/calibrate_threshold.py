"""Picks a specification threshold that makes failures rare for naive sampling (direct falsification).

Rollouts are run with a threshold no rollout can reach, so none stop early and each rollout's robustness is 1 - its max fractional deviation from the profile. One batch then gives the failure probability at every threshold: p_fail(T) = P(max_dev >= T).

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from veery.naive import direct_falsify
from veery.viz import use_paper_style
import env
import profiles
from helpers import load_trained_model
from tune_mcts import (
    MODEL_NAME,
    OBS_DRIFT,
    PROFILE,
    SIGMA_DTHETA,
    STUDIES,
    make_disturbance_dist,
    study_disturbance_dist,
)

use_paper_style()

# no rollout deviates by 100%, so no rollout stops early
UNREACHABLE_THRESHOLD = 1.0


def max_deviations(seed, m, sigma_dtheta=SIGMA_DTHETA, obs_drift=OBS_DRIFT, study=None):
    """Max fractional deviation from the profile of each of m naive rollouts.

    Args:
        seed (int): Seed for direct_falsify
        m (int): Number of rollouts
        sigma_dtheta (float, optional): Actuator noise on each drum's rate, in deg/step. Defaults to SIGMA_DTHETA.
        obs_drift (bool, optional): True to make the power observation noise a drifting sensor bias (HolosMulti obs_drift). Defaults to OBS_DRIFT.
        study (str, optional): Name of a power-only study in tune_mcts.STUDIES, whose disturbances and obs_drift replace sigma_dtheta and obs_drift. Defaults to None.

    Returns:
        pd.DataFrame: seed, rollout, and max_dev for each rollout
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    if study is None:
        dist = make_disturbance_dist(sigma_dtheta=sigma_dtheta)
    else:
        dist = study_disturbance_dist(STUDIES[study])
        obs_drift = STUDIES[study]["obs_drift"]
    out = direct_falsify(
        environment=env.HolosMulti(**testing_kwargs, obs_drift=obs_drift),
        model=load_trained_model(MODEL_NAME),
        disturbance_dist=dist,
        m=m,
        threshold=UNREACHABLE_THRESHOLD,
        percent=True,
        seed=seed,
    )
    return pd.DataFrame(
        {
            "seed": seed,
            "rollout": np.arange(m),
            "max_dev": UNREACHABLE_THRESHOLD - out["robustness"],
        }
    )


def p_fail_by_threshold(max_dev, thresholds, episode_length):
    """Naive failure probability at each threshold.

    Args:
        max_dev (np.ndarray): Max fractional deviation of each rollout
        thresholds (np.ndarray): Thresholds to evaluate
        episode_length (int): Steps in a rollout that doesn't fail

    Returns:
        pd.DataFrame: threshold, n_failures, p_fail, std_err, and expected_naive_steps for each threshold
    """
    n = len(max_dev)
    # a rollout fails if its robustness is not positive, the same as direct_falsify
    n_failures = np.array([(max_dev >= t).sum() for t in thresholds])
    p_fail = n_failures / n
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "n_failures": n_failures,
            "p_fail": p_fail,
            "std_err": np.sqrt(p_fail * (1 - p_fail) / n),
            # upper estimate: a failing rollout stops early, so it costs less than a full episode
            "expected_naive_steps": np.where(
                p_fail > 0, episode_length / np.maximum(p_fail, 1e-300), np.inf
            ),
        }
    )


def plot_survival(table, results_path, target=(1e-3, 1e-2)):
    """Plots p_fail against threshold on a log scale, with the target failure rate shaded."""
    fig, ax = plt.subplots(figsize=(6, 4))
    found = table[table["p_fail"] > 0]
    ax.axhspan(*target, color="#52514e", alpha=0.08, linewidth=0)
    ax.text(
        found["threshold"].min(),
        np.sqrt(target[0] * target[1]),
        "target",
        color="black",
        va="center",
    )
    ax.plot(found["threshold"], found["p_fail"], color="#2a78d6", linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("threshold (fractional deviation from profile)")
    ax.set_ylabel("naive failure probability")
    ax.set_title("Naive failure probability by threshold", loc="left")
    ax.grid(color="#52514e", alpha=0.15, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(results_path / "p_fail_by_threshold.png", dpi=200)
    plt.close(fig)


def main(
    m_per_seed=1250,
    seeds=(200, 201, 202, 203),
    target_p_fail=3e-3,
    sigma_dtheta=SIGMA_DTHETA,
    results_path=None,
    obs_drift=OBS_DRIFT,
    study=None,
):
    """Runs naive rollouts on each seed in parallel and saves max_dev.csv, p_fail_by_threshold.csv, and p_fail_by_threshold.png to results_path.

    Args:
        m_per_seed (int, optional): Rollouts per seed. Defaults to 1250.
        seeds (tuple, optional): Seeds, one process each. Defaults to (200, 201, 202, 203), which the tuning seeds don't use.
        target_p_fail (float, optional): Failure probability to suggest a threshold for. Defaults to 3e-3.
        sigma_dtheta (float, optional): Actuator noise on each drum's rate, in deg/step. Defaults to SIGMA_DTHETA.
        results_path (str, optional): Folder for the results. Defaults to None, which uses "results/calibration", or "results/calibration/<study>" for a study.
        obs_drift (bool, optional): True to make the power observation noise a drifting sensor bias (HolosMulti obs_drift). Defaults to OBS_DRIFT.
        study (str, optional): Name of a power-only study in tune_mcts.STUDIES to calibrate, which replaces sigma_dtheta and obs_drift. Defaults to None.

    Returns:
        pd.DataFrame: p_fail at each threshold
    """
    if results_path is None:
        results_path = "results/calibration" if study is None else f"results/calibration/{study}"
    results_path = Path(results_path)
    results_path.mkdir(parents=True, exist_ok=True)

    with Pool(len(seeds)) as pool:
        dfs = pool.starmap(
            max_deviations,
            [(seed, m_per_seed, sigma_dtheta, obs_drift, study) for seed in seeds],
        )
    max_dev = pd.concat(dfs, ignore_index=True)
    max_dev.to_csv(results_path / "max_dev.csv", index=False)

    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    episode_length = env.HolosMulti(**testing_kwargs).episode_length
    # up to the largest deviation seen, so larger noise levels are covered
    upper = max(0.1, max_dev["max_dev"].max())
    thresholds = np.round(np.arange(0.02, upper + 0.001, 0.001), 4)
    table = p_fail_by_threshold(max_dev["max_dev"].values, thresholds, episode_length)
    table.to_csv(results_path / "p_fail_by_threshold.csv", index=False)
    plot_survival(table, results_path)

    print(max_dev["max_dev"].describe(percentiles=[0.5, 0.9, 0.99, 0.999]))
    print(table[table["p_fail"].between(1e-4, 0.1)].to_string(index=False))
    # smallest threshold at or below the target, so the estimate rests on as many failures as possible
    below = table[(table["p_fail"] <= target_p_fail) & (table["p_fail"] > 0)]
    if len(below):
        print(f"Suggested threshold for p_fail <= {target_p_fail}:")
        print(below.iloc[0].to_string())
    return table


if __name__ == "__main__":
    main()
