"""Tunes MCTS hyperparameters on the Holos test profile with Optuna, minimizing the number of environment steps it takes to find the first failure.

Every seed gets the same env step budget, so a seed that finds no failure costs the same for every set of hyperparameters. The top trials are then rerun on held-out seeds, and the best of those is saved.

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from veery.fuzzing import DisturbanceDistribution
from veery.mcts import run_MCTS
import disturbances
import env
import profiles
from helpers import load_trained_model

# same setup as holos_tutorial.ipynb
PROFILE = "test"
MODEL_NAME = "exp__seed14"
THRESHOLD = 0.03
# current run_MCTS defaults, enqueued as the first trial so the tuned values can be compared against them
BASELINE = {
    "c": 0.5,
    "k": 1,
    "alpha": 0.25,
    "lambda": 0.01,
    "max_children": 3,
    "n_rollouts": 3,
}
# trials 42 and 49 of the first study (mcts_ttff), the only ones that found failures
WARM_STARTS = [
    {
        "c": 0.030731200864085876,
        "k": 0.5863540007833532,
        "alpha": 0.10224416142219787,
        "lambda": 0.39053122898848586,
        "max_children": 4,
        "n_rollouts": 1,
    },
    {
        "c": 0.0342010480893781,
        "k": 0.5757963936655566,
        "alpha": 0.1216198942704256,
        "lambda": 0.686222519907392,
        "max_children": 2,
        "n_rollouts": 1,
    },
]


def make_disturbance_dist():
    """Disturbance distribution from holos_tutorial.ipynb (observation noise only)."""
    return DisturbanceDistribution(
        Do=disturbances.Do(sigma_p=0.005, sigma_drum=0.005),
        Da=disturbances.Da(sigma_dtheta=0),
        Ds=disturbances.Ds(
            sigma_nr=0,
            sigma_precursors=0,
            sigma_Tf=0,
            sigma_Tm=0,
            sigma_Tc=0,
            sigma_xe=0,
            sigma_i=0,
        ),
    )


def steps_to_first_failure(
    hyperparams, seed, model, run_path, max_env_steps, no_fail_penalty, run_info
):
    """Env steps one MCTS run takes to find its first failure.

    Args:
        hyperparams (dict): MCTS hyperparameters
        seed (int): Seed to run MCTS with
        model (sb3 model): Controller being falsified
        run_path (Path): Folder for this run's config.json and cost.json
        max_env_steps (int): Env step budget for the run
        no_fail_penalty (float): A run that finds no failure costs max_env_steps * no_fail_penalty
        run_info (dict): Extra run information recorded in config.json

    Returns:
        tuple: (steps to the first failure, True if a failure was found)
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    run_MCTS(
        environment=env.HolosMulti(**testing_kwargs),
        model=model,
        disturbance_dist=make_disturbance_dist(),
        results_path=run_path,
        threshold=THRESHOLD,
        # the step budget ends the search, so the iteration limit is never reached
        iterations=10**9,
        hyperparams=hyperparams,
        percent=True,
        seed=seed,
        model_name=MODEL_NAME,
        extra_config={"profile": PROFILE, **run_info},
        stop_at_first_failure=True,
        save_tree=False,
        max_env_steps=max_env_steps,
        save_failure_files=False,
    )
    with open(run_path / "cost.json") as f:
        cost = json.load(f)
    if cost["first_failure_steps"] is not None:
        return cost["first_failure_steps"], True
    # censored: we only know the first failure takes more than the budget, so penalize the miss
    return max_env_steps * no_fail_penalty, False


def objective(trial, model, results_path, max_env_steps, seeds, no_fail_penalty):
    """Mean env steps to the first failure over seeds for one set of hyperparameters.

    Args:
        trial (optuna.Trial): Trial that suggests the hyperparameters
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for this study's MCTS results
        max_env_steps (int): Env step budget per seed
        seeds (tuple): Seeds to run MCTS with
        no_fail_penalty (float): A seed that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        float: mean env steps to the first failure
    """
    hyperparams = {
        "c": trial.suggest_float("c", 1e-3, 1, log=True),
        "k": trial.suggest_float("k", 0.1, 2),
        "alpha": trial.suggest_float("alpha", 0.01, 0.5),
        # uniform so the likelihood term can be turned off (lambda = 0)
        "lambda": trial.suggest_float("lambda", 0, 1),
        "max_children": trial.suggest_int("max_children", 2, 10),
        "n_rollouts": trial.suggest_int("n_rollouts", 1, 3),
    }

    steps, n_found = [], 0
    for i, seed in enumerate(seeds):
        s, found = steps_to_first_failure(
            hyperparams,
            seed,
            model,
            run_path=results_path / f"trial_{trial.number}" / f"seed_{seed}",
            max_env_steps=max_env_steps,
            no_fail_penalty=no_fail_penalty,
            run_info={"trial": trial.number},
        )
        steps.append(s)
        n_found += found
        trial.set_user_attr("steps_per_seed", steps)
        trial.set_user_attr("n_found", n_found)
        trial.set_user_attr("frac_found", n_found / len(steps))
        # every miss costs the same, so the running mean is comparable across trials and can be pruned on
        trial.report(float(np.mean(steps)), step=i)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(steps))


def confirm(
    study,
    model,
    results_path,
    max_env_steps,
    seeds,
    no_fail_penalty,
    n_top=5,
):
    """Reruns the top trials and the baseline on held-out seeds and saves the best to best_hyperparams.json.

    Args:
        study (optuna.Study): Finished study
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for this study's results
        max_env_steps (int): Env step budget per seed
        seeds (tuple): Held-out seeds, not used by the study
        no_fail_penalty (float): A seed that finds no failure costs max_env_steps * no_fail_penalty
        n_top (int, optional): Number of top completed trials to rerun. Defaults to 5.

    Returns:
        pd.DataFrame: one row per candidate, best first
    """
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    top = sorted(done, key=lambda t: t.value)[:n_top]
    candidates = {f"trial_{t.number}": t.params for t in top}
    # the baseline is enqueued as trial 0, so it may already be in the top trials
    if BASELINE not in candidates.values():
        candidates["baseline"] = BASELINE

    rows = []
    for name, hyperparams in candidates.items():
        steps, n_found = [], 0
        for seed in seeds:
            s, found = steps_to_first_failure(
                hyperparams,
                seed,
                model,
                run_path=results_path / "confirm" / name / f"seed_{seed}",
                max_env_steps=max_env_steps,
                no_fail_penalty=no_fail_penalty,
                run_info={"confirm": name},
            )
            steps.append(s)
            n_found += found
        rows.append(
            {
                "candidate": name,
                "mean_steps_to_first_failure": float(np.mean(steps)),
                "frac_found": n_found / len(seeds),
                "steps_per_seed": steps,
                "hyperparams": hyperparams,
            }
        )

    df = pd.DataFrame(rows).sort_values("mean_steps_to_first_failure")
    df.to_csv(results_path / "confirm.csv", index=False)
    best = df.iloc[0]
    with open(results_path / "best_hyperparams.json", "w") as f:
        json.dump(
            {
                "candidate": best["candidate"],
                "hyperparams": best["hyperparams"],
                "mean_steps_to_first_failure": best["mean_steps_to_first_failure"],
                "frac_found": best["frac_found"],
                "steps_per_seed": best["steps_per_seed"],
                "max_env_steps": max_env_steps,
                "seeds": list(seeds),
            },
            f,
            indent=4,
        )
    return df


def main(
    n_trials=100,
    max_env_steps=150_000,
    seeds=(0, 1, 2, 3, 4),
    confirm_seeds=tuple(range(100, 110)),
    study_name="mcts_ttff_v2",
    no_fail_penalty=2,
):
    """Runs (or resumes) an Optuna study, confirms the top trials on held-out seeds, and saves trials.csv, confirm.csv, and best_hyperparams.json to results/tuning/<study_name>.

    Args:
        n_trials (int, optional): Number of trials to add to the study. Defaults to 100.
        max_env_steps (int, optional): Env step budget per seed. Defaults to 150_000.
        seeds (tuple, optional): Seeds each trial runs MCTS with. Defaults to (0, 1, 2, 3, 4).
        confirm_seeds (tuple, optional): Held-out seeds the top trials are rerun on. Defaults to 100-109.
        study_name (str, optional): Name of the study and its results folder. Defaults to "mcts_ttff_v2".
        no_fail_penalty (float, optional): A seed that finds no failure costs max_env_steps * no_fail_penalty. Defaults to 2.

    Returns:
        optuna.Study: the finished study
    """
    results_path = Path("results/tuning") / study_name
    results_path.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        storage=f"sqlite:///results/tuning/{study_name}.db",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    # seed by the number of trials so far, so a resumed study doesn't repeat the samples it already tried
    study.sampler = optuna.samplers.TPESampler(
        seed=len(study.trials), multivariate=True, n_startup_trials=10
    )
    # only enqueue for a new study, otherwise resuming would rerun them
    if len(study.trials) == 0:
        for params in [BASELINE, *WARM_STARTS]:
            study.enqueue_trial(params)

    model = load_trained_model(MODEL_NAME)
    study.optimize(
        partial(
            objective,
            model=model,
            results_path=results_path,
            max_env_steps=max_env_steps,
            seeds=seeds,
            no_fail_penalty=no_fail_penalty,
        ),
        n_trials=n_trials,
    )
    study.trials_dataframe().to_csv(results_path / "trials.csv", index=False)

    df = confirm(
        study,
        model,
        results_path,
        max_env_steps=max_env_steps,
        seeds=confirm_seeds,
        no_fail_penalty=no_fail_penalty,
    )
    print(df[["candidate", "mean_steps_to_first_failure", "frac_found"]].to_string())
    print(f"Best hyperparams: {df.iloc[0]['hyperparams']}")
    return study


if __name__ == "__main__":
    main()
