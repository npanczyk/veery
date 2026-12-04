"""Best failure loglikelihood per step that naive sampling (direct falsification) finds within an env step budget, for the power-only studies in tune_mcts.STUDIES.

tune_mcts.py's naive reference stops at the first failure, whose loglikelihood is just that of a typical draw. Here naive sampling keeps going for the whole budget and keeps every failure, so it gets the same chance as a search that looks for likely failures: the best loglikelihood per step among the failures found within B env steps, for every budget B up to the study's max_env_steps.

With the same seed, the first failure here is the one in tune_mcts.py's results/tuning/power_<study_key>_per_step/naive_reference.csv, since sampling is identical up to it.

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from veery.naive import direct_falsify
from helpers import load_trained_model
from tune_mcts import (
    MODEL_NAME,
    STUDIES,
    failure_summary,
    study_disturbance_dist,
    study_env,
)


def naive_failures(study_key, seed, max_env_steps):
    """Every failure naive sampling finds on one seed within the env step budget.

    Args:
        study_key (str): Key of tune_mcts.STUDIES
        seed (int): Seed for direct_falsify
        max_env_steps (int): Env step budget

    Returns:
        tuple: (pd.DataFrame with seed, rollout, steps (env steps used by the end of the failing rollout), logp, depth, and logp_per_step for each failure, dict with seed, env_steps, and rollouts of the whole run)
    """
    import torch

    # one thread per process, so parallel workers don't oversubscribe the CPUs
    torch.set_num_threads(1)
    study = STUDIES[study_key]
    out = direct_falsify(
        environment=study_env(study),
        model=load_trained_model(MODEL_NAME),
        disturbance_dist=study_disturbance_dist(study),
        # every rollout takes at least one step, so the budget ends sampling before m does
        m=max_env_steps,
        threshold=study["threshold"],
        percent=True,
        seed=seed,
        max_env_steps=max_env_steps,
    )
    rows = [
        {
            "seed": seed,
            "rollout": i,
            "steps": int(out["cumulative_steps"][i]),
            **failure_summary(out["loglikelihoods"][i], len(out["disturbances"][i])),
        }
        for i in np.flatnonzero(~out["passed"])
    ]
    cols = ["seed", "rollout", "steps", "logp", "depth", "logp_per_step"]
    run = {"seed": seed, "env_steps": out["cost"]["env_steps"], "rollouts": out["cost"]["rollouts"]}
    return pd.DataFrame(rows, columns=cols), run


def best_by_budget(failures, seeds, budgets):
    """Best loglikelihood per step among the failures each seed found within each budget.

    Args:
        failures (pd.DataFrame): Output of naive_failures, concatenated over seeds
        seeds (tuple): Seeds that were run, including any that found no failure
        budgets (np.ndarray): Env step budgets

    Returns:
        pd.DataFrame: seed, budget, n_failures, best_logp_per_step (NaN if none found yet), and the logp and depth of that failure
    """
    rows = []
    for seed in seeds:
        f = failures[failures["seed"] == seed]
        for b in budgets:
            within = f[f["steps"] <= b]
            best = within.loc[within["logp_per_step"].idxmax()] if len(within) else None
            rows.append(
                {
                    "seed": seed,
                    "budget": int(b),
                    "n_failures": len(within),
                    "best_logp_per_step": np.nan if best is None else best["logp_per_step"],
                    "best_logp": np.nan if best is None else best["logp"],
                    "best_depth": np.nan if best is None else best["depth"],
                }
            )
    return pd.DataFrame(rows)


def summarize(per_seed):
    """Per budget: fraction of seeds with a failure, and the mean, median, min, and max of the best loglikelihood per step over the seeds that found one."""
    g = per_seed.groupby("budget")
    return pd.DataFrame(
        {
            "frac_found": g["n_failures"].apply(lambda n: (n > 0).mean()),
            "mean_n_failures": g["n_failures"].mean(),
            "mean_best_logp_per_step": g["best_logp_per_step"].mean(),
            "median_best_logp_per_step": g["best_logp_per_step"].median(),
            "min_best_logp_per_step": g["best_logp_per_step"].min(),
            "max_best_logp_per_step": g["best_logp_per_step"].max(),
            "mean_best_depth": g["best_depth"].mean(),
        }
    ).reset_index()


def main(
    study_keys=("drift", "white"),
    seeds=tuple(range(20)),
    workers=4,
    n_budgets=30,
    max_env_steps=None,
):
    """Runs naive sampling over the full budget for each study and seed in parallel, then saves to results/naive_likelihood/<study_key>:
    failures.csv (every failure found), runs.csv (env steps and rollouts of each run), best_by_budget.csv (per seed and budget), and best_by_budget_summary.csv (over seeds, per budget).

    Args:
        study_keys (tuple, optional): Keys of tune_mcts.STUDIES. Defaults to ("drift", "white").
        seeds (tuple, optional): Seeds, one run each. Defaults to 0-19, which include the tuning seeds 0-4.
        workers (int, optional): Worker processes. Defaults to 4.
        n_budgets (int, optional): Budgets evaluated, log spaced from 1000 env steps up to the budget. Defaults to 30.
        max_env_steps (int, optional): Overrides each study's env step budget, e.g. for a quick test. Defaults to None.

    Returns:
        dict: study key to best_by_budget_summary
    """
    budgets = {
        key: max_env_steps if max_env_steps is not None else STUDIES[key]["max_env_steps"]
        for key in study_keys
    }
    jobs = [(key, seed, budgets[key]) for key in study_keys for seed in seeds]
    # spawn, so each worker starts with fresh torch state on Linux too
    with get_context("spawn").Pool(workers) as pool:
        outs = pool.starmap(naive_failures, jobs)

    summaries = {}
    for key in study_keys:
        results_path = Path("results/naive_likelihood") / key
        results_path.mkdir(parents=True, exist_ok=True)
        mine = [out for (k, _, _), out in zip(jobs, outs) if k == key]
        failures = pd.concat([f for f, _ in mine], ignore_index=True)
        runs = pd.DataFrame([r for _, r in mine])
        grid = np.unique(np.geomspace(1000, budgets[key], n_budgets).round().astype(int))
        per_seed = best_by_budget(failures, seeds, grid)
        summary = summarize(per_seed)
        failures.to_csv(results_path / "failures.csv", index=False)
        runs.to_csv(results_path / "runs.csv", index=False)
        per_seed.to_csv(results_path / "best_by_budget.csv", index=False)
        summary.to_csv(results_path / "best_by_budget_summary.csv", index=False)
        summaries[key] = summary
        print(f"===== {key}: {len(failures)} failures over {len(seeds)} seeds")
        print(summary.to_string(index=False))
    return summaries


if __name__ == "__main__":
    main()
