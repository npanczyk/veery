"""Fixed-budget falsification runs for the final evaluation of a study, with every reported metric: steps and wall time to the first failure, failures found, minimum robustness, and the path loglikelihood of the most likely failure.

Unlike tuning, runs don't stop at the first failure, so they use the whole env step budget. Each run saves metrics.json, failures.csv (every failure found), and best_failure.pkl (the most likely failure's disturbances, so it can be replayed).

Run from experiments/holos (load_trained_model uses relative paths).
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from veery.fuzzing import describe_distribution
from veery.mcts import extract_path, path_logp, rank_failures, run_MCTS
from veery.naive import direct_falsify
from tune_mcts import MODEL_NAME, PROFILE, study_disturbance_dist, study_env


def save_run(run_path, metrics, failures, best_failure):
    """Writes metrics.json, failures.csv, and best_failure.pkl to run_path."""
    with open(run_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    pd.DataFrame(failures).to_csv(run_path / "failures.csv", index=False)
    with open(run_path / "best_failure.pkl", "wb") as f:
        pickle.dump(best_failure, f)


def mcts_metrics(hyperparams, study, seed, run_path, model, run_info=None):
    """Runs MCTS for the study's whole env step budget and saves its metrics.

    Args:
        hyperparams (dict): MCTS hyperparameters, including lambda
        study (dict): Entry of tune_mcts.STUDIES
        seed (int): Seed to run MCTS with
        run_path (Path): Folder for this run's results
        model (sb3 model): Controller being falsified
        run_info (dict, optional): Extra run information recorded in config.json and metrics.json. Defaults to None.

    Returns:
        dict: the run's metrics
    """
    run_path = Path(run_path)
    run_info = run_info or {}
    dist = study_disturbance_dist(study)
    tree = run_MCTS(
        environment=study_env(study),
        model=model,
        disturbance_dist=dist,
        results_path=run_path,
        threshold=study["threshold"],
        # the step budget ends the search, so the iteration limit is never reached
        iterations=10**9,
        hyperparams=hyperparams,
        percent=True,
        seed=seed,
        model_name=MODEL_NAME,
        extra_config={"profile": PROFILE, **study, **run_info},
        save_tree=False,
        max_env_steps=study["max_env_steps"],
        # failures.csv and best_failure.pkl are written below, without every failure's full sequence
        save_failure_files=False,
    )
    with open(run_path / "cost.json") as f:
        cost = json.load(f)

    # most likely first
    fails = rank_failures(tree, dist)
    failures = [
        {
            "path_logp": float(path_logp(n, dist)),
            "depth": len(extract_path(n)),
            "fail_time": n.state["time"],
            "path_rho": n.path_rho,
            "steps_to_find": n.cost,
        }
        for n in fails
    ]
    best_failure = None
    if fails:
        path = extract_path(fails[0])
        best_failure = {
            "seed": seed,
            "root_state": tree[0].state,
            "disturbances": [node.edge[2] for node in path],
            "actions": [node.edge[1] for node in path],
        }

    metrics = {
        **run_info,
        "seed": seed,
        **cost,
        # the root's path robustness is inf, so this is the closest any step came to failing (negative for a failure)
        "min_robustness": float(min(n.path_rho for n in tree)),
        "max_path_logp": failures[0]["path_logp"] if fails else None,
        "best_failure_depth": failures[0]["depth"] if fails else None,
        "best_failure_time": failures[0]["fail_time"] if fails else None,
        "hyperparams": hyperparams,
    }
    save_run(run_path, metrics, failures, best_failure)
    return metrics


def naive_metrics(study, seed, run_path, model, run_info=None):
    """Runs naive sampling (direct falsification) for the study's whole env step budget and saves its metrics, in the same form as mcts_metrics.

    Args:
        study (dict): Entry of tune_mcts.STUDIES
        seed (int): Seed to sample with
        run_path (Path): Folder for this run's results
        model (sb3 model): Controller being falsified
        run_info (dict, optional): Extra run information recorded in config.json and metrics.json. Defaults to None.

    Returns:
        dict: the run's metrics
    """
    run_path = Path(run_path)
    run_path.mkdir(parents=True, exist_ok=True)
    run_info = run_info or {}
    dist = study_disturbance_dist(study)
    environment = study_env(study)
    with open(run_path / "config.json", "w") as f:
        json.dump(
            {
                "model": MODEL_NAME,
                "profile": PROFILE,
                **study,
                "seed": seed,
                "disturbance_dist": describe_distribution(dist),
                **run_info,
            },
            f,
            indent=4,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    out = direct_falsify(
        environment=environment,
        model=model,
        disturbance_dist=dist,
        # every rollout takes at least one step, so the budget ends sampling before m does
        m=study["max_env_steps"],
        threshold=study["threshold"],
        percent=True,
        seed=seed,
        max_env_steps=study["max_env_steps"],
    )
    cost = out["cost"]
    with open(run_path / "cost.json", "w") as f:
        json.dump(cost, f, indent=4)

    failed = np.flatnonzero(~out["passed"])
    # most likely first
    order = failed[np.argsort(-out["loglikelihoods"][failed])]
    failures = [
        {
            "path_logp": float(out["loglikelihoods"][i]),
            "depth": len(out["disturbances"][i]),
            "fail_time": len(out["disturbances"][i]) * environment.dt,
            "path_rho": float(out["robustness"][i]),
            "steps_to_find": int(out["cumulative_steps"][i]),
            "rollout": int(i),
        }
        for i in order
    ]
    best_failure = None
    if len(order):
        # actions aren't recorded, but replaying the disturbances from a reset gives them (the controller is deterministic)
        best_failure = {
            "seed": seed,
            "rollout": int(order[0]),
            "disturbances": out["disturbances"][order[0]],
            "actions": None,
        }

    metrics = {
        **run_info,
        "seed": seed,
        **cost,
        "min_robustness": float(out["robustness"].min()),
        "max_path_logp": failures[0]["path_logp"] if failures else None,
        "best_failure_depth": failures[0]["depth"] if failures else None,
        "best_failure_time": failures[0]["fail_time"] if failures else None,
        "hyperparams": None,
    }
    save_run(run_path, metrics, failures, best_failure)
    return metrics
