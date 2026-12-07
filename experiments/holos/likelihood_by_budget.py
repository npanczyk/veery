"""Best failure loglikelihood per step that naive sampling (direct falsification) and the tuned MCTS candidates find within an env step budget, for the power-only studies in tune_mcts.STUDIES.

Tuning stopped every run at its first failure, whose loglikelihood for naive sampling is just that of a typical draw. Here every method keeps searching for the whole budget and keeps every failure with the env steps it took to find, so naive sampling gets the same chance as a search that looks for likely failures: the best loglikelihood per step among the failures found within B env steps, for every budget B up to the study's max_env_steps. Every method runs on the same seeds and budget.

A seed only sets the disturbance stream (for MCTS that includes the scoring rollouts' seeds), so seed s gives naive sampling and MCTS unrelated disturbances: compare methods as independent samples, not pairs. The seeds are held out from tuning (seeds 0-4), since the candidates were picked as the best on those.

With the same seed, the first failure is the same as in tune_mcts.py, since the search is identical up to it: naive sampling's matches results/tuning/power_<study_key>_per_step/naive_reference.csv, and a candidate's matches its tuning trial.

Results go to results/likelihood_by_budget/<study_key>/:
    <method>/seed_<s>/: failures.csv and run.json of one run (plus config.json and cost.json for MCTS). A job whose files exist is skipped, so rerunning main() resumes an interrupted run
    <method>/: failures.csv, runs.csv, best_by_budget.csv (per seed and budget), best_by_budget_summary.csv (over seeds, per budget)
    summary.csv: every method's best_by_budget_summary, with a method column
    first_failure.csv: per method, the first failure of each seed summarized, to check against tuning
    methods.json: the settings and hyperparameters of the run

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from veery.mcts import extract_path, path_logp, rank_failures, run_MCTS
from veery.naive import direct_falsify
from helpers import load_trained_model
from tune_mcts import (
    MODEL_NAME,
    PROFILE,
    STUDIES,
    failure_summary,
    study_disturbance_dist,
    study_env,
)

NAIVE = "naive"
# candidates from results/tuning/power_<study_key>_per_step/candidates.json to evaluate next to naive sampling.
# drift drops most_likely_trial_146: it took 74k steps to its first failure in tuning, slower than naive sampling's expected ~50k.
# white had no feasible trial (none found a failure on every seed), so only its fastest runs, to show where MCTS stands against naive sampling
EVAL_CANDIDATES = {
    "drift": ["fastest_trial_62", "spread_1_trial_115", "knee_trial_131", "spread_2_trial_121"],
    "white": ["fastest_trial_85"],
}
FAILURE_COLS = ["seed", "steps", "logp", "depth", "logp_per_step"]


def candidates_path(study_key):
    """candidates.json that tune_mcts.main() saved for the study."""
    return Path("results/tuning") / f"power_{study_key}_per_step" / "candidates.json"


def load_methods(study_key):
    """Methods to evaluate on a study: naive sampling, then each of EVAL_CANDIDATES[study_key].

    Returns:
        dict: method name to MCTS hyperparameters (FIXED included), or None for naive sampling
    """
    with open(candidates_path(study_key)) as f:
        candidates = json.load(f)["candidates"]
    return {NAIVE: None, **{name: candidates[name] for name in EVAL_CANDIDATES[study_key]}}


def naive_failures(study_key, seed, max_env_steps, stop_at_first_failure=False):
    """Every failure naive sampling finds on one seed within the env step budget.

    Args:
        study_key (str): Key of tune_mcts.STUDIES
        seed (int): Seed for direct_falsify
        max_env_steps (int): Env step budget
        stop_at_first_failure (bool, optional): True to stop at the first failure, e.g. to time it. Defaults to False.

    Returns:
        tuple: (pd.DataFrame with seed, steps (env steps used by the end of the failing rollout), logp, depth, and logp_per_step for each failure, dict of the run's cost)
    """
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
        stop_at_first_failure=stop_at_first_failure,
        max_env_steps=max_env_steps,
    )
    rows = [
        {
            "seed": seed,
            "steps": int(out["cumulative_steps"][i]),
            **failure_summary(out["loglikelihoods"][i], len(out["disturbances"][i])),
        }
        for i in np.flatnonzero(~out["passed"])
    ]
    cost = out["cost"]
    run = {k: cost[k] for k in ["env_steps", "rollouts", "wall_time_s", "first_failure_steps", "first_failure_time_s"]}
    return pd.DataFrame(rows, columns=FAILURE_COLS), run


def mcts_failures(study_key, hyperparams, seed, max_env_steps, run_path):
    """Every failure one MCTS run finds within the env step budget.

    Args:
        study_key (str): Key of tune_mcts.STUDIES
        hyperparams (dict): MCTS hyperparameters, including lambda
        seed (int): Seed to run MCTS with
        max_env_steps (int): Env step budget
        run_path (Path): Folder for the run's config.json and cost.json

    Returns:
        tuple: (pd.DataFrame with seed, steps (env steps used when the failing node was created, its scoring rollouts included), logp, depth, and logp_per_step for each failure, dict of the run's cost and tree shape)
    """
    study = STUDIES[study_key]
    dist = study_disturbance_dist(study)
    tree = run_MCTS(
        environment=study_env(study),
        model=load_trained_model(MODEL_NAME),
        disturbance_dist=dist,
        results_path=run_path,
        threshold=study["threshold"],
        # the step budget ends the search, so the iteration limit is never reached
        iterations=10**9,
        hyperparams=hyperparams,
        percent=True,
        seed=seed,
        model_name=MODEL_NAME,
        extra_config={"profile": PROFILE, **study},
        save_tree=False,
        max_env_steps=max_env_steps,
        save_failure_files=False,
    )
    rows = [
        {
            "seed": seed,
            "steps": int(node.cost),
            **failure_summary(path_logp(node, dist), len(extract_path(node))),
        }
        for node in rank_failures(tree, dist)
    ]
    with open(run_path / "cost.json") as f:
        cost = json.load(f)
    keys = ["env_steps", "rollouts", "wall_time_s", "first_failure_steps", "first_failure_time_s", "iterations_run", "tree_size", "max_depth", "root_children"]
    return pd.DataFrame(rows, columns=FAILURE_COLS), {k: cost[k] for k in keys}


def run_job(study_key, method, hyperparams, seed, max_env_steps, out_root, stop_at_first_failure=False):
    """Runs one method on one seed and saves failures.csv and run.json to <out_root>/<study_key>/<method>/seed_<seed>, unless a finished run with the same budget is already there.

    Args:
        study_key (str): Key of tune_mcts.STUDIES
        method (str): NAIVE or a candidate name
        hyperparams (dict): MCTS hyperparameters, or None for naive sampling
        seed (int): Seed
        max_env_steps (int): Env step budget
        out_root (Path): Root folder of the results
        stop_at_first_failure (bool, optional): True to stop naive sampling at its first failure. Defaults to False.

    Returns:
        tuple: (study_key, method, seed, True if the job ran, False if it was skipped)
    """
    import torch

    # one thread per process, so parallel workers don't oversubscribe the CPUs
    torch.set_num_threads(1)
    run_path = out_root / study_key / method / f"seed_{seed}"
    run_file = run_path / "run.json"
    if run_file.exists() and (run_path / "failures.csv").exists():
        with open(run_file) as f:
            if json.load(f)["max_env_steps"] == max_env_steps:
                return study_key, method, seed, False
    run_path.mkdir(parents=True, exist_ok=True)
    if hyperparams is None:
        failures, run = naive_failures(study_key, seed, max_env_steps, stop_at_first_failure)
    else:
        failures, run = mcts_failures(study_key, hyperparams, seed, max_env_steps, run_path)
    failures.to_csv(run_path / "failures.csv", index=False)
    # written last, so a run that crashed partway is rerun
    with open(run_file, "w") as f:
        json.dump({"seed": seed, "max_env_steps": max_env_steps, **run}, f, indent=4)
    return study_key, method, seed, True


def best_by_budget(failures, seeds, budgets):
    """Best loglikelihood per step among the failures each seed found within each budget.

    Args:
        failures (pd.DataFrame): Failures of one method, concatenated over seeds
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


def first_failures(failures, seeds):
    """Summary of each seed's first failure (the one found with the fewest env steps), over the seeds that found one.

    Args:
        failures (pd.DataFrame): Failures of one method, concatenated over seeds
        seeds (tuple): Seeds that were run, including any that found no failure

    Returns:
        dict: frac_found, and the mean, median, and std of the steps to the first failure and the mean of its depth and loglikelihood per step
    """
    first = failures.loc[failures.groupby("seed")["steps"].idxmin()] if len(failures) else failures
    return {
        "frac_found": len(first) / len(seeds),
        "mean_steps_to_first_failure": first["steps"].mean(),
        "median_steps_to_first_failure": first["steps"].median(),
        "std_steps_to_first_failure": first["steps"].std(),
        "mean_first_failure_depth": first["depth"].mean(),
        "mean_first_failure_logp_per_step": first["logp_per_step"].mean(),
    }


def aggregate(study_key, methods, seeds, max_env_steps, n_budgets, out_root):
    """Combines the per-seed runs of a study into the per-method and per-study files described in the module docstring.

    Returns:
        pd.DataFrame: summary.csv, every method's best_by_budget_summary with a method column
    """
    study_path = out_root / study_key
    # the last budget is the full one. A run can overshoot it by up to one rollout or expansion, and failures found after it are left out
    grid = np.unique(np.geomspace(1000, max_env_steps, n_budgets).round().astype(int))
    summaries, firsts = [], []
    for method in methods:
        method_path = study_path / method
        seed_paths = [method_path / f"seed_{seed}" for seed in seeds]
        failures = pd.concat(
            [pd.read_csv(p / "failures.csv") for p in seed_paths], ignore_index=True
        )
        runs = []
        for p in seed_paths:
            with open(p / "run.json") as f:
                runs.append(json.load(f))
        per_seed = best_by_budget(failures, seeds, grid)
        summary = summarize(per_seed)
        failures.to_csv(method_path / "failures.csv", index=False)
        pd.DataFrame(runs).to_csv(method_path / "runs.csv", index=False)
        per_seed.to_csv(method_path / "best_by_budget.csv", index=False)
        summary.to_csv(method_path / "best_by_budget_summary.csv", index=False)
        summaries.append(summary.assign(method=method))
        full = per_seed[per_seed["budget"] == grid[-1]]
        firsts.append(
            {
                "method": method,
                **first_failures(failures, seeds),
                "mean_n_failures": full["n_failures"].mean(),
                "mean_best_logp_per_step": full["best_logp_per_step"].mean(),
            }
        )
    summary = pd.concat(summaries, ignore_index=True)
    summary = summary[["method", *summary.columns.drop("method")]]
    summary.to_csv(study_path / "summary.csv", index=False)
    pd.DataFrame(firsts).to_csv(study_path / "first_failure.csv", index=False)
    with open(study_path / "methods.json", "w") as f:
        json.dump(
            {
                "study_key": study_key,
                "study": STUDIES[study_key],
                "max_env_steps": max_env_steps,
                "model": MODEL_NAME,
                "profile": PROFILE,
                "seeds": list(seeds),
                "candidates_file": str(candidates_path(study_key)),
                "methods": methods,
            },
            f,
            indent=4,
        )
    return summary


def main(
    study_keys=("drift", "white"),
    seeds=tuple(range(100, 120)),
    workers=16,
    n_budgets=30,
    max_env_steps=None,
    out_root="results/likelihood_by_budget",
    naive_only=False,
    stop_at_first_failure=False,
):
    """Runs naive sampling and each study's EVAL_CANDIDATES over the full budget on every seed in parallel, then aggregates the results as described in the module docstring.

    Args:
        study_keys (tuple, optional): Keys of tune_mcts.STUDIES. Defaults to ("drift", "white").
        seeds (tuple, optional): Seeds, one run per method each. Defaults to 100-119, held out from the tuning seeds 0-4.
        workers (int, optional): Worker processes, one job each. Defaults to 16, the physical cores of the remote machine (each job is single threaded).
        n_budgets (int, optional): Budgets evaluated, log spaced from 1000 env steps up to the full budget. Defaults to 30.
        max_env_steps (int, optional): Overrides each study's env step budget, e.g. for a quick test. Defaults to None.
        out_root (str, optional): Root folder of the results. Defaults to "results/likelihood_by_budget".
        naive_only (bool, optional): True to run only naive sampling. Defaults to False.
        stop_at_first_failure (bool, optional): True to stop naive sampling at its first failure, to time it. Use a separate out_root, since the runs keep only the first failure. Defaults to False.

    Returns:
        dict: study key to its summary.csv
    """
    out_root = Path(out_root)
    budgets = {
        key: max_env_steps if max_env_steps is not None else STUDIES[key]["max_env_steps"]
        for key in study_keys
    }
    methods = {key: load_methods(key) for key in study_keys}
    if naive_only:
        methods = {key: {NAIVE: None} for key in study_keys}
    jobs = [
        (key, method, hyperparams, seed, budgets[key], out_root, stop_at_first_failure)
        for key in study_keys
        for method, hyperparams in methods[key].items()
        for seed in seeds
    ]
    t0 = time.perf_counter()
    # spawn, so each worker starts with fresh torch state on Linux too
    with get_context("spawn").Pool(workers) as pool:
        for i, (key, method, seed, ran) in enumerate(
            pool.imap_unordered(_run_job, jobs, chunksize=1), start=1
        ):
            status = "done" if ran else "skipped (already run)"
            print(f"[{i}/{len(jobs)}, {time.perf_counter() - t0:.0f} s] {key} {method} seed {seed}: {status}")

    summaries = {}
    for key in study_keys:
        summaries[key] = aggregate(key, methods[key], seeds, budgets[key], n_budgets, out_root)
        print(f"===== {key}")
        print(pd.read_csv(out_root / key / "first_failure.csv").to_string(index=False))
    return summaries


def _run_job(args):
    """run_job on a tuple of its arguments, for Pool.imap_unordered."""
    return run_job(*args)


if __name__ == "__main__":
    main()
