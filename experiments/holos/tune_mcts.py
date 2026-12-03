"""Tunes MCTS hyperparameters on the Holos test profile with Optuna, minimizing the number of environment steps it takes to find the first failure.

Every seed gets the same env step budget, so a seed that finds no failure costs the same for every set of hyperparameters. The top trials are then rerun on held-out seeds next to naive sampling (direct falsification), and the best MCTS candidate is saved.

pilot() runs a few hand-picked candidates first, to check the budget and how much the landscape changed after changing the threshold.

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main() and pilot().
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from veery.fuzzing import DisturbanceDistribution
from veery.mcts import run_MCTS
from veery.naive import direct_falsify
import disturbances
import env
import profiles
from helpers import load_trained_model

# same setup as holos_tutorial.ipynb
PROFILE = "test"
MODEL_NAME = "pkefix__seed0"  # retrained on the fixed pke.py model (the "exp_" models used the Tf - Tc typo)
# chosen by calibrate_threshold.py with observation noise only, on the pke.py model before the fuel heat balance fix
# (p_fail ~3e-3). Recalibrate for the fixed model and the final disturbances in make_disturbance_dist
THRESHOLD = 0.05
# actuator noise on each drum's rate (deg/step), 10% of the 0.5 deg/s max drum rate. Provisional, pending signal_check.py
SIGMA_DTHETA = 0.05
# std of the noise added to reactor state variables each step, keyed by the disturbances.Ds names (nr, precursors, Tf, Tm, Tc, xe, i).
# Coolant temperature noise (K, e.g. {"Tc": 2}) stands in for helium inlet temperature and flow fluctuations.
# Empty until signal_check.check_state_noise picks a value
STATE_SIGMAS = {"T_in": 0.5}
# hyperparameters held fixed (not tuned) for every candidate, trial, and pilot run.
# lambda: the per-step disturbance loglikelihood varies by ~2 between siblings while robustness differs by ~1e-3, so 1e-6 only breaks ties
# horizon: scoring rollouts stop after 20 steps instead of running to the end of the episode
# aggregate: Q is the mean over rollouts, which cuts the noise in sibling comparisons by ~sqrt(n_rollouts)
#   (signal_check.py: signal/noise 0.79 for the mean of 3 rollouts vs 0.28 for the min of 3). With 1 rollout, mean and min are the same
FIXED = {"lambda": 1e-6, "horizon": 20, "aggregate": "mean"}
# current run_MCTS defaults (other than FIXED), enqueued as the first trial so the tuned values can be compared against them
BASELINE = {
    "c": 0.5,
    "k": 1,
    "alpha": 0.25,
    "max_children": 3,
    "n_rollouts": 3,
}
# winner of mcts_ttff_v2 (trial 24) at threshold 0.03. It never branches (k * N^alpha < 1), so c and lambda had no effect
V2_BEST = {
    "c": 0.03458060635906981,
    "k": 0.31084396432771866,
    "alpha": 0.039325461334666544,
    "max_children": 9,
    "n_rollouts": 1,
}
PILOT_CANDIDATES = {
    "baseline": BASELINE,
    "v2_best": V2_BEST,
    "branching": {
        "c": 0.05,
        "k": 2,
        "alpha": 0.5,
        "max_children": 10,
        "n_rollouts": 1,
    },
}
NAIVE = "naive"


def make_disturbance_dist(sigma_dtheta=SIGMA_DTHETA, state_sigmas=STATE_SIGMAS):
    """Disturbance distribution from holos_tutorial.ipynb (observation noise) plus actuator noise on the drum rates and state noise.

    Args:
        sigma_dtheta (float, optional): Std of the noise added to each drum's commanded rate, in deg/step. Defaults to SIGMA_DTHETA. 0 gives no actuator noise.
        state_sigmas (dict, optional): Std of the noise added to each state variable per step, keyed by the disturbances.Ds names (e.g. {"Tc": 2}); variables left out get none. Defaults to None, which uses STATE_SIGMAS.

    Returns:
        DisturbanceDistribution: the disturbance distribution
    """
    state_sigmas = STATE_SIGMAS if state_sigmas is None else state_sigmas
    return DisturbanceDistribution(
        Do=disturbances.Do(sigma_p=0.005, sigma_drum=0.005),
        Da=disturbances.Da(sigma_dtheta=sigma_dtheta),
        Ds=disturbances.Ds(**{f"sigma_{k}": v for k, v in state_sigmas.items()}),
    )


def steps_to_first_failure(
    hyperparams,
    seed,
    model,
    run_path,
    threshold,
    max_env_steps,
    no_fail_penalty,
    run_info,
):
    """Env steps one MCTS run takes to find its first failure.

    Args:
        hyperparams (dict): MCTS hyperparameters
        seed (int): Seed to run MCTS with
        model (sb3 model): Controller being falsified
        run_path (Path): Folder for this run's config.json and cost.json
        threshold (float): Specification threshold, as a fractional deviation from the profile
        max_env_steps (int): Env step budget for the run
        no_fail_penalty (float): A run that finds no failure costs max_env_steps * no_fail_penalty
        run_info (dict): Extra run information recorded in config.json

    Returns:
        tuple: (steps to the first failure, True if a failure was found, the run's cost.json as a dict)
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    run_MCTS(
        environment=env.HolosMulti(**testing_kwargs),
        model=model,
        disturbance_dist=make_disturbance_dist(),
        results_path=run_path,
        threshold=threshold,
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
        return cost["first_failure_steps"], True, cost
    # censored: we only know the first failure takes more than the budget, so penalize the miss
    return max_env_steps * no_fail_penalty, False, cost


def naive_steps_to_first_failure(
    seed, model, threshold, max_env_steps, no_fail_penalty
):
    """Env steps naive sampling (direct falsification) takes to find its first failure, under the same budget and penalty as MCTS.

    Args:
        seed (int): Seed to sample with
        model (sb3 model): Controller being falsified
        threshold (float): Specification threshold, as a fractional deviation from the profile
        max_env_steps (int): Env step budget for the run
        no_fail_penalty (float): A run that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        tuple: (steps to the first failure, True if a failure was found, the run's cost as a dict)
    """
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    out = direct_falsify(
        environment=env.HolosMulti(**testing_kwargs),
        model=model,
        disturbance_dist=make_disturbance_dist(),
        # every rollout takes at least one step, so the budget ends sampling before m does
        m=max_env_steps,
        threshold=threshold,
        percent=True,
        seed=seed,
        stop_at_first_failure=True,
        max_env_steps=max_env_steps,
    )
    cost = out["cost"]
    if cost["first_failure_steps"] is not None:
        return cost["first_failure_steps"], True, cost
    return max_env_steps * no_fail_penalty, False, cost


def evaluate(
    candidates,
    model,
    results_path,
    threshold,
    max_env_steps,
    seeds,
    no_fail_penalty,
):
    """Runs each candidate, plus naive sampling, on every seed.

    Args:
        candidates (dict): Name to MCTS hyperparameters. FIXED is applied on top of them.
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for the runs' config.json and cost.json
        threshold (float): Specification threshold, as a fractional deviation from the profile
        max_env_steps (int): Env step budget per seed
        seeds (tuple): Seeds to run each candidate with
        no_fail_penalty (float): A seed that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        pd.DataFrame: one row per candidate (naive sampling's is named "naive"), best first
    """
    rows = []
    for name, hyperparams in {**candidates, NAIVE: None}.items():
        if hyperparams is not None:
            hyperparams = {**hyperparams, **FIXED}
        steps, n_found, depths, root_children = [], 0, [], []
        for seed in seeds:
            if name == NAIVE:
                s, found, cost = naive_steps_to_first_failure(
                    seed, model, threshold, max_env_steps, no_fail_penalty
                )
            else:
                s, found, cost = steps_to_first_failure(
                    hyperparams,
                    seed,
                    model,
                    run_path=results_path / name / f"seed_{seed}",
                    threshold=threshold,
                    max_env_steps=max_env_steps,
                    no_fail_penalty=no_fail_penalty,
                    run_info={"candidate": name},
                )
                depths.append(cost["max_depth"])
                root_children.append(cost["root_children"])
            steps.append(s)
            n_found += found
        rows.append(
            {
                "candidate": name,
                "mean_steps_to_first_failure": float(np.mean(steps)),
                "median_steps_to_first_failure": float(np.median(steps)),
                "frac_found": n_found / len(seeds),
                "steps_per_seed": steps,
                "max_depth_per_seed": depths,
                "root_children_per_seed": root_children,
                "hyperparams": hyperparams,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_steps_to_first_failure")


def objective(
    trial, model, results_path, threshold, max_env_steps, seeds, no_fail_penalty
):
    """Mean env steps to the first failure over seeds for one set of hyperparameters.

    Args:
        trial (optuna.Trial): Trial that suggests the hyperparameters
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for this study's MCTS results
        threshold (float): Specification threshold, as a fractional deviation from the profile
        max_env_steps (int): Env step budget per seed
        seeds (tuple): Seeds to run MCTS with
        no_fail_penalty (float): A seed that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        float: mean env steps to the first failure
    """
    hyperparams = {
        # Q is on the robustness scale (~0.01), so c can be small
        "c": trial.suggest_float("c", 1e-4, 1, log=True),
        "k": trial.suggest_float("k", 0.1, 3),
        "alpha": trial.suggest_float("alpha", 0.01, 0.7),
        "max_children": trial.suggest_int("max_children", 2, 15),
        "n_rollouts": trial.suggest_int("n_rollouts", 1, 3),
        **FIXED,
    }

    steps, n_found, depths, root_children = [], 0, [], []
    for i, seed in enumerate(seeds):
        s, found, cost = steps_to_first_failure(
            hyperparams,
            seed,
            model,
            run_path=results_path / f"trial_{trial.number}" / f"seed_{seed}",
            threshold=threshold,
            max_env_steps=max_env_steps,
            no_fail_penalty=no_fail_penalty,
            run_info={"trial": trial.number},
        )
        steps.append(s)
        n_found += found
        depths.append(cost["max_depth"])
        root_children.append(cost["root_children"])
        trial.set_user_attr("steps_per_seed", steps)
        trial.set_user_attr("n_found", n_found)
        trial.set_user_attr("frac_found", n_found / len(steps))
        # tree shape shows whether the search branches or just walks one path
        trial.set_user_attr("max_depth_per_seed", depths)
        trial.set_user_attr("root_children_per_seed", root_children)
        # every miss costs the same, so the running mean is comparable across trials and can be pruned on
        trial.report(float(np.mean(steps)), step=i)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(steps))


def confirm(
    study,
    model,
    results_path,
    threshold,
    max_env_steps,
    seeds,
    no_fail_penalty,
    n_top=5,
):
    """Reruns the top trials, the baseline, and naive sampling on held-out seeds and saves the best MCTS candidate to best_hyperparams.json.

    Args:
        study (optuna.Study): Finished study
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for this study's results
        threshold (float): Specification threshold, as a fractional deviation from the profile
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

    df = evaluate(
        candidates,
        model,
        results_path / "confirm",
        threshold=threshold,
        max_env_steps=max_env_steps,
        seeds=seeds,
        no_fail_penalty=no_fail_penalty,
    )
    df.to_csv(results_path / "confirm.csv", index=False)
    best = df[df["candidate"] != NAIVE].iloc[0]
    naive = df[df["candidate"] == NAIVE].iloc[0]
    with open(results_path / "best_hyperparams.json", "w") as f:
        json.dump(
            {
                "candidate": best["candidate"],
                "hyperparams": best["hyperparams"],
                "mean_steps_to_first_failure": best["mean_steps_to_first_failure"],
                "frac_found": best["frac_found"],
                "steps_per_seed": best["steps_per_seed"],
                "naive_mean_steps_to_first_failure": naive[
                    "mean_steps_to_first_failure"
                ],
                "speedup_over_naive": naive["mean_steps_to_first_failure"]
                / best["mean_steps_to_first_failure"],
                "threshold": threshold,
                "max_env_steps": max_env_steps,
                "seeds": list(seeds),
            },
            f,
            indent=4,
        )
    return df


def pilot(
    max_env_steps=190_000,
    threshold=THRESHOLD,
    seeds=(0, 1, 2),
    candidates=PILOT_CANDIDATES,
    no_fail_penalty=2,
    name="pilot",
):
    """Runs hand-picked candidates and naive sampling before a study, and saves results/tuning/<name>.csv.

    Args:
        max_env_steps (int): Env step budget per seed, e.g. 3x naive sampling's expected steps to first failure
        threshold (float, optional): Specification threshold. Defaults to THRESHOLD.
        seeds (tuple, optional): Seeds to run each candidate with. Defaults to (0, 1, 2).
        candidates (dict, optional): Name to MCTS hyperparameters. Defaults to PILOT_CANDIDATES.
        no_fail_penalty (float, optional): A seed that finds no failure costs max_env_steps * no_fail_penalty. Defaults to 2.
        name (str, optional): Name of the results folder and csv. Defaults to "pilot".

    Returns:
        pd.DataFrame: one row per candidate, best first
    """
    results_path = Path("results/tuning") / name
    results_path.mkdir(parents=True, exist_ok=True)
    df = evaluate(
        candidates,
        load_trained_model(MODEL_NAME),
        results_path,
        threshold=threshold,
        max_env_steps=max_env_steps,
        seeds=seeds,
        no_fail_penalty=no_fail_penalty,
    )
    df.to_csv(results_path.with_suffix(".csv"), index=False)
    print(df.drop(columns="hyperparams").to_string())
    return df


def main(
    n_trials=100,
    max_env_steps=150_000,
    threshold=THRESHOLD,
    seeds=(0, 1, 2, 3, 4),
    confirm_seeds=tuple(range(100, 110)),
    study_name="mcts_ttff_v3",
    no_fail_penalty=2,
    warm_starts=(),
):
    """Runs (or resumes) an Optuna study, confirms the top trials on held-out seeds next to naive sampling, and saves trials.csv, confirm.csv, and best_hyperparams.json to results/tuning/<study_name>.

    Args:
        n_trials (int, optional): Number of trials to add to the study. Defaults to 100.
        max_env_steps (int, optional): Env step budget per seed. Defaults to 150_000.
        threshold (float, optional): Specification threshold. Defaults to THRESHOLD.
        seeds (tuple, optional): Seeds each trial runs MCTS with. Defaults to (0, 1, 2, 3, 4).
        confirm_seeds (tuple, optional): Held-out seeds the top trials are rerun on. Defaults to 100-109.
        study_name (str, optional): Name of the study and its results folder. Defaults to "mcts_ttff_v3".
        no_fail_penalty (float, optional): A seed that finds no failure costs max_env_steps * no_fail_penalty. Defaults to 2.
        warm_starts (tuple, optional): Extra hyperparameter dicts to enqueue in a new study, e.g. the best pilot candidate. Defaults to ().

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
        for params in [BASELINE, V2_BEST, *warm_starts]:
            # only the searched hyperparameters can be enqueued
            study.enqueue_trial({k: v for k, v in params.items() if k not in FIXED})

    model = load_trained_model(MODEL_NAME)
    study.optimize(
        partial(
            objective,
            model=model,
            results_path=results_path,
            threshold=threshold,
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
        threshold=threshold,
        max_env_steps=max_env_steps,
        seeds=confirm_seeds,
        no_fail_penalty=no_fail_penalty,
    )
    print(df.drop(columns="hyperparams").to_string())
    print(f"Best hyperparams: {df[df['candidate'] != NAIVE].iloc[0]['hyperparams']}")
    return study


if __name__ == "__main__":
    pilot()
    # main()
