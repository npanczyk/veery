"""Checks whether the MCTS node score can tell sibling children apart on Holos.

At each depth, a parent node is reached by nominal steps, n_children children are created the way Node.extend does (one sampled disturbance step each), and every child is scored with MCTS.score n_reps times. Each repetition uses a new rollout seed, shared by all siblings when common random numbers are on, the way MCTS scores siblings. Reported per depth:
    child_effect_sd: spread of the children's mean scores, i.e. how much the child actually changes Q
    comparison_noise_sd: spread of the score difference between two siblings across repetitions, i.e. the noise in one comparison
    rank_agreement: how often a pair of siblings is ordered the same way across repetitions (0.5 is a coin flip, 1 is always consistent)

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from veery.mcts import MCTS
import env
import profiles
from helpers import load_trained_model
from tune_mcts import FIXED, MODEL_NAME, PROFILE, THRESHOLD, make_disturbance_dist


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
        list: (snapshot, disturbance, path_rho) for each child
    """
    children = []
    for _ in range(n_children):
        observation = alg.environment.set_snapshot(parent_snap)
        action, _ = alg.model.predict(observation=observation, deterministic=True)
        x = alg.disturbance_dist.sample(state=alg.environment.state, action=action)
        alg.environment.step(action=action, disturbance=x)
        rho_step = alg.environment.state_robustness(threshold=alg.threshold, percent=alg.percent)
        children.append(
            (alg.environment.get_snapshot(), x, min(parent_path_rho, rho_step))
        )
    return children


def signal_at_depth(alg, root_snap, depth, n_children, n_reps, crn, seed):
    """Scores n_children siblings at one depth n_reps times and summarizes how well the score separates them."""
    parent_snap, parent_path_rho = advance(alg, root_snap, np.inf, depth)
    children = make_children(alg, parent_snap, parent_path_rho, n_children)
    rep_seeds = np.random.default_rng([seed, depth]).integers(2**63, size=n_reps)
    # q[r, j]: score of child j in repetition r
    q = np.array(
        [
            [
                alg.score(
                    snapshot=snap,
                    x=x,
                    path_rho=path_rho,
                    rollout_seed=int(rep_seed) if crn else None,
                )
                for snap, x, path_rho in children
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
    child_effect_var = max(
        np.var(q_centered.mean(axis=0), ddof=1) - noise_of_means, 0
    )
    # pairs that never differ (e.g. both children already failed) say nothing about ranking, so leave them out
    informative = np.any(diffs != 0, axis=1)
    p_less = np.mean(diffs[informative] < 0, axis=1)
    return {
        "depth": depth,
        "common_random_numbers": crn,
        "child_effect_sd": float(np.sqrt(child_effect_var)),
        "comparison_noise_sd": float(np.mean(np.std(diffs, axis=1, ddof=1))),
        "rank_agreement": (
            float(np.mean(np.maximum(p_less, 1 - p_less)))
            if informative.any()
            else np.nan
        ),
        "mean_q": float(q.mean()),
    }


def main(
    depths=(20, 100, 150),
    horizon=FIXED["horizon"],
    n_rollouts=1,
    n_children=8,
    n_reps=8,
    threshold=THRESHOLD,
    seed=0,
):
    """Runs the signal check with and without common random numbers and saves results/signal_check.csv.

    Args:
        depths (tuple, optional): Depths of the parent nodes. Defaults to (20, 100, 150).
        horizon (int, optional): Max steps per scoring rollout (None runs to the end of the episode). Defaults to FIXED["horizon"].
        n_rollouts (int, optional): Rollouts per score. Defaults to 1.
        n_children (int, optional): Siblings per parent. Defaults to 8.
        n_reps (int, optional): Times each child is scored. Defaults to 8.
        threshold (float, optional): Specification threshold. Defaults to THRESHOLD.
        seed (int, optional): Seed for the environment and disturbances. Defaults to 0.

    Returns:
        pd.DataFrame: one row per depth and common random numbers setting
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    model = load_trained_model(MODEL_NAME)
    rows = []
    for crn in (False, True):
        # same seed for both settings, so they score the same parents and children
        disturbance_dist = make_disturbance_dist()
        disturbance_dist.seed(seed)
        alg = MCTS(
            # c, k, alpha, max_children, and k_max only affect the search, which isn't run here
            c=0,
            k=0,
            alpha=0,
            lam=FIXED["lambda"],
            max_children=n_children,
            disturbance_dist=disturbance_dist,
            k_max=0,
            environment=env.HolosMulti(**testing_kwargs),
            model=model,
            threshold=threshold,
            percent=True,
            n_rollouts=n_rollouts,
            horizon=horizon,
        )
        alg.environment.reset(seed=seed)
        root_snap = alg.environment.get_snapshot()
        for depth in depths:
            rows.append(
                signal_at_depth(alg, root_snap, depth, n_children, n_reps, crn, seed)
            )

    df = pd.DataFrame(rows).sort_values(["depth", "common_random_numbers"])
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/signal_check.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
