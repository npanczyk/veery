"""Tunes MCTS hyperparameters, including lambda, on the Holos test profile with a multi-objective Optuna study: minimize the env steps it takes to find the first failure and maximize that failure's path loglikelihood per step.

The loglikelihood per step is the path loglikelihood divided by the failure's depth, log p(tau) / d = (1/d) sum_t log p(x_t). For Gaussian noise it is -log(sigma sqrt(2 pi)) - mean(z_t^2) / 2, so it measures how large the pushes were on average. The raw path loglikelihood would also reward failing later, since every step adds -log(sigma sqrt(2 pi)) > 0 when sigma is small.

Every seed gets the same env step budget, so a seed that finds no failure costs the same for every set of hyperparameters. Trials that miss a failure on any seed are infeasible, so the Pareto front only holds hyperparameters that always find one. main() saves candidates from the front for the final evaluation next to naive sampling.

Each study in STUDIES disturbs only the power observation, as a drifting sensor bias ("drift") or as white noise ("white").

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from veery.fuzzing import DisturbanceDistribution
from veery.mcts import extract_path, path_logp, rank_failures, run_MCTS
from veery.naive import direct_falsify
import disturbances
import env
import profiles
from helpers import load_trained_model

# same setup as holos_tutorial.ipynb
PROFILE = "test"
MODEL_NAME = "pkefix__seed0"  # retrained on the fixed pke.py model (the "exp_" models used the Tf - Tc typo)
# calibrate_threshold.py on MODEL_NAME with make_disturbance_dist() (observation, actuator, and inlet temperature noise),
# 5000 rollouts: p_fail 2e-3 (10 failures) at 0.05, 3e-3 (15 failures) at 0.049. Recalibrate if the model or disturbances change
THRESHOLD = 0.05
# actuator noise on each drum's rate (deg/step), 10% of the 0.5 deg/s max drum rate
SIGMA_DTHETA = 0.05
# std of the noise added to reactor state variables each step, keyed by the disturbances.Ds names (T_in, nr, precursors, Tf, Tm, Tc, xe, i).
# T_in is an offset on the coolant inlet temperature (K), drawn fresh each step, standing in for helium inlet temperature fluctuations
STATE_SIGMAS = {"T_in": 0.5}
# True makes the power observation noise a drifting sensor bias (HolosMulti obs_drift) instead of white noise
OBS_DRIFT = False
# lambda for scripts that don't tune it (signal_check.py): the loglikelihood term then only breaks ties
TIE_BREAK_LAMBDA = 1e-6

# power-only studies: each disturbs only the power observation, with sigma_p per step. Both share the threshold and env step budget.
# naive rollouts with seeds 200-207, 5000 each study, at threshold 0.05:
#   white (sigma_p 0.005): p_fail 2.2e-3 (11 failures), ~91k expected naive steps
#   drift (sigma_p 0.0006): p_fail 4.0e-3 (20 failures), ~50k expected naive steps (1.6e-3 at sigma_p 0.00055, 1.4e-2 at 0.0007)
# max_env_steps is ~2.7x white's and ~5x drift's expected naive steps. Recalibrate if the model or disturbances change
STUDIES = {
    "drift": {
        "obs_drift": True,
        "sigma_p": 0.0006,
        "threshold": 0.05,
        "max_env_steps": 250_000,
    },
    "white": {
        "obs_drift": False,
        "sigma_p": 0.005,
        "threshold": 0.05,
        "max_env_steps": 250_000,
    },
}

# hyperparameters held fixed (not tuned) for every trial and candidate.
# horizon: scoring rollouts stop after 20 steps instead of running to the end of the episode
# aggregate: Q is the mean over rollouts, which cuts the noise in sibling comparisons by ~sqrt(n_rollouts)
#   (signal_check.py: signal/noise 0.79 for the mean of 3 rollouts vs 0.28 for the min of 3). With 1 rollout, mean and min are the same
FIXED = {"horizon": 20, "aggregate": "mean"}
# lambda is searched on a log scale: 1e-5 only breaks ties, 1e-1 mostly prefers typical draws over ones that push toward failure
LAMBDA_RANGE = (1e-5, 1e-1)
# current run_MCTS defaults (other than FIXED and lambda), enqueued as the first trials so the tuned values can be compared against them
BASELINE = {
    "c": 0.5,
    "k": 1,
    "alpha": 0.25,
    "max_children": 3,
    "n_rollouts": 3,
}
# a widely branching tree with one rollout per score, also enqueued
BRANCHING = {
    "c": 0.05,
    "k": 2,
    "alpha": 0.5,
    "max_children": 10,
    "n_rollouts": 1,
}
# lambdas the warm starts are enqueued at: tie-breaker, moderate, and strong
WARM_START_LAMBDAS = (1e-5, 1e-3, 1e-2)
# a trial's loglikelihood per step objective when no seed found a failure (it's infeasible anyway)
NO_FAILURE_LOGP_PER_STEP = -1e4
NAIVE = "naive"


def make_disturbance_dist(
    sigma_p=0.005,
    sigma_drum=0.005,
    sigma_dtheta=SIGMA_DTHETA,
    state_sigmas=STATE_SIGMAS,
):
    """Disturbance distribution from holos_tutorial.ipynb (observation noise) plus actuator noise on the drum rates and state noise.

    Args:
        sigma_p (float, optional): Std of the noise on the power observation. Defaults to 0.005.
        sigma_drum (float, optional): Std of the noise on each drum angle observation. Defaults to 0.005. 0 gives no drum angle noise.
        sigma_dtheta (float, optional): Std of the noise added to each drum's commanded rate, in deg/step. Defaults to SIGMA_DTHETA. 0 gives no actuator noise.
        state_sigmas (dict, optional): Std of the noise added to each state variable per step, keyed by the disturbances.Ds names (e.g. {"T_in": 0.5}); variables left out get none. Defaults to STATE_SIGMAS. {} gives no state noise.

    Returns:
        DisturbanceDistribution: the disturbance distribution
    """
    return DisturbanceDistribution(
        Do=disturbances.Do(sigma_p=sigma_p, sigma_drum=sigma_drum),
        Da=disturbances.Da(sigma_dtheta=sigma_dtheta),
        Ds=disturbances.Ds(**{f"sigma_{k}": v for k, v in state_sigmas.items()}),
    )


def study_disturbance_dist(study):
    """Disturbance distribution of a power-only study: noise on the power observation and nothing else.

    Args:
        study (dict): Entry of STUDIES

    Returns:
        DisturbanceDistribution: the disturbance distribution
    """
    return make_disturbance_dist(
        sigma_p=study["sigma_p"], sigma_drum=0, sigma_dtheta=0, state_sigmas={}
    )


def study_env(study):
    """HolosMulti env on PROFILE, with the study's obs_drift setting."""
    _, testing_kwargs = profiles.get_profile(name=PROFILE, max_failed_drums=0)
    return env.HolosMulti(**testing_kwargs, obs_drift=study["obs_drift"])


def steps_to_first_failure(
    hyperparams, seed, model, run_path, study, no_fail_penalty, run_info
):
    """Env steps one MCTS run takes to find its first failure, and that failure's path loglikelihood.

    Args:
        hyperparams (dict): MCTS hyperparameters, including lambda
        seed (int): Seed to run MCTS with
        model (sb3 model): Controller being falsified
        run_path (Path): Folder for this run's config.json and cost.json
        study (dict): Entry of STUDIES
        no_fail_penalty (float): A run that finds no failure costs max_env_steps * no_fail_penalty
        run_info (dict): Extra run information recorded in config.json

    Returns:
        tuple: (steps to the first failure, True if a failure was found, failure_summary of it or None, the run's cost.json as a dict)
    """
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
        stop_at_first_failure=True,
        save_tree=False,
        max_env_steps=study["max_env_steps"],
        save_failure_files=False,
    )
    with open(run_path / "cost.json") as f:
        cost = json.load(f)
    if cost["first_failure_steps"] is not None:
        # the search stops right after the first failure, so the tree holds exactly one
        node = rank_failures(tree, dist)[0]
        failure = failure_summary(path_logp(node, dist), len(extract_path(node)))
        return cost["first_failure_steps"], True, failure, cost
    # censored: we only know the first failure takes more than the budget, so penalize the miss
    return study["max_env_steps"] * no_fail_penalty, False, None, cost


def naive_steps_to_first_failure(seed, model, study, no_fail_penalty):
    """Env steps naive sampling (direct falsification) takes to find its first failure, and that failure's path loglikelihood, under the same budget and penalty as MCTS.

    Args:
        seed (int): Seed to sample with
        model (sb3 model): Controller being falsified
        study (dict): Entry of STUDIES
        no_fail_penalty (float): A run that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        tuple: (steps to the first failure, True if a failure was found, failure_summary of it or None, the run's cost as a dict)
    """
    out = direct_falsify(
        environment=study_env(study),
        model=model,
        disturbance_dist=study_disturbance_dist(study),
        # every rollout takes at least one step, so the budget ends sampling before m does
        m=study["max_env_steps"],
        threshold=study["threshold"],
        percent=True,
        seed=seed,
        stop_at_first_failure=True,
        max_env_steps=study["max_env_steps"],
    )
    cost = out["cost"]
    if cost["first_failure_steps"] is not None:
        # sampling stops at the first failing rollout, so it's the last one. Its loglikelihood counts the steps up to the failing one
        failure = failure_summary(out["loglikelihoods"][-1], len(out["disturbances"][-1]))
        return cost["first_failure_steps"], True, failure, cost
    return study["max_env_steps"] * no_fail_penalty, False, None, cost


def failure_summary(logp, depth):
    """Path loglikelihood of a failure, its depth (steps from the root to the failing step), and the loglikelihood per step.

    Args:
        logp (float): Path loglikelihood, summed over the steps up to and including the failing one
        depth (int): Number of steps on the path

    Returns:
        dict: "logp", "depth", and "logp_per_step" (logp / depth)
    """
    return {"logp": float(logp), "depth": int(depth), "logp_per_step": float(logp) / depth}


def objective(trial, model, results_path, study, seeds, no_fail_penalty):
    """Mean env steps to the first failure and mean loglikelihood per step of that failure over seeds, for one set of hyperparameters.

    Args:
        trial (optuna.Trial): Trial that suggests the hyperparameters
        model (sb3 model): Controller being falsified
        results_path (Path): Folder for this study's MCTS results
        study (dict): Entry of STUDIES
        seeds (tuple): Seeds to run MCTS with
        no_fail_penalty (float): A seed that finds no failure costs max_env_steps * no_fail_penalty

    Returns:
        tuple: (mean env steps to the first failure, mean loglikelihood per step over the seeds that found one)
    """
    hyperparams = {
        # Q is on the robustness scale (~0.01), so c can be small
        "c": trial.suggest_float("c", 1e-4, 1, log=True),
        "k": trial.suggest_float("k", 0.1, 3),
        "alpha": trial.suggest_float("alpha", 0.01, 0.7),
        "max_children": trial.suggest_int("max_children", 2, 15),
        "n_rollouts": trial.suggest_int("n_rollouts", 1, 3),
        "lambda": trial.suggest_float("lambda", *LAMBDA_RANGE, log=True),
        **FIXED,
    }

    steps, failures, depths, root_children = [], [], [], []
    for seed in seeds:
        s, found, failure, cost = steps_to_first_failure(
            hyperparams,
            seed,
            model,
            run_path=results_path / f"trial_{trial.number}" / f"seed_{seed}",
            study=study,
            no_fail_penalty=no_fail_penalty,
            run_info={"trial": trial.number},
        )
        steps.append(s)
        if found:
            failures.append(failure)
        depths.append(cost["max_depth"])
        root_children.append(cost["root_children"])

    n_missed = len(seeds) - len(failures)
    per_step = [f["logp_per_step"] for f in failures]
    trial.set_user_attr("steps_per_seed", steps)
    trial.set_user_attr("frac_found", len(failures) / len(seeds))
    # per found seed, in seed order
    trial.set_user_attr("logp_per_step_per_found_seed", per_step)
    trial.set_user_attr("logp_per_found_seed", [f["logp"] for f in failures])
    trial.set_user_attr("failure_depth_per_found_seed", [f["depth"] for f in failures])
    # tree shape shows whether the search branches or just walks one path
    trial.set_user_attr("max_depth_per_seed", depths)
    trial.set_user_attr("root_children_per_seed", root_children)
    # feasible (<= 0) only if every seed found a failure. TPESampler ranks feasible trials above infeasible ones
    trial.set_constraint("seeds_missed", float(n_missed))
    return float(np.mean(steps)), float(np.mean(per_step)) if per_step else NO_FAILURE_LOGP_PER_STEP


def load_study(study_name, results_path, sampler_seed=0):
    """Creates or loads a two-objective study (minimize steps to first failure, maximize its path loglikelihood) stored in a journal file, which several worker processes can share.

    Args:
        study_name (str): Name of the study
        results_path (Path): Folder for the journal file <study_name>.log
        sampler_seed (int, optional): Seed of the TPE sampler. Defaults to 0.

    Returns:
        optuna.Study: the study
    """
    storage = JournalStorage(
        JournalFileBackend(str(results_path / f"{study_name}.log"))
    )
    return optuna.create_study(
        study_name=study_name,
        directions=["minimize", "maximize"],
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=sampler_seed,
            multivariate=True,
            n_startup_trials=10,
        ),
    )


def enqueue_warm_starts(study):
    """Enqueues BASELINE and BRANCHING at each of WARM_START_LAMBDAS, only for a new study (resuming would rerun them)."""
    if len(study.trials) > 0:
        return
    for params in [BASELINE, BRANCHING]:
        for lam in WARM_START_LAMBDAS:
            study.enqueue_trial({**params, "lambda": lam})


def is_feasible(trial):
    """True if every seed of the trial found a failure. A trial without constraint values (e.g. it crashed) isn't."""
    return bool(trial.constraints) and all(v <= 0 for v in trial.constraints.values())


def pareto_front(trials):
    """Non-dominated trials, for minimizing values[0] (steps) and maximizing values[1] (loglikelihood).

    Args:
        trials (list[optuna.trial.FrozenTrial]): Completed trials

    Returns:
        list[optuna.trial.FrozenTrial]: the front, sorted by steps
    """
    front = []
    for t in trials:
        s, ll = t.values
        dominated = any(
            (o.values[0] <= s and o.values[1] >= ll)
            and (o.values[0] < s or o.values[1] > ll)
            for o in trials
        )
        if not dominated:
            front.append(t)
    return sorted(front, key=lambda t: t.values[0])


def pareto_candidates(study, n_spread=2):
    """Picks candidates from the feasible Pareto front: the fastest, the most likely, the knee, and n_spread more points spread along it.

    The knee is the point closest to the utopia point (fewest steps, highest loglikelihood per step) after scaling both objectives to [0, 1] over the front.

    Args:
        study (optuna.Study): Finished study
        n_spread (int, optional): Extra points spread evenly along the front by steps. Defaults to 2.

    Returns:
        tuple: (dict of candidate name to hyperparameters (FIXED included), the knee's name, list of the front's trials). A trial picked more than once gets one candidate with the names joined, e.g. "fastest+knee_trial_3".
    """
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    feasible = [t for t in done if is_feasible(t)]
    if not feasible:
        print(
            "No feasible trials: every trial missed a failure on some seed. Using all completed trials."
        )
        feasible = done
    front = pareto_front(feasible)
    steps = np.array([t.values[0] for t in front])
    per_step = np.array([t.values[1] for t in front])

    def scale(v):
        span = v.max() - v.min()
        return np.zeros_like(v) if span == 0 else (v - v.min()) / span

    knee = int(np.argmin(np.hypot(scale(steps), 1 - scale(per_step))))
    picks = {"fastest": 0, "most_likely": len(front) - 1, "knee": knee}
    for i, q in enumerate(np.linspace(0, len(front) - 1, n_spread + 2)[1:-1]):
        picks[f"spread_{i + 1}"] = int(round(q))
    # group the names by front index, so a trial picked twice is only run once
    names = {}
    for name, i in picks.items():
        names.setdefault(i, []).append(name)
    candidates, knee_name = {}, None
    for i, ns in sorted(names.items()):
        # spread points that land on another pick add nothing to its name
        ns = [n for n in ns if not n.startswith("spread")] or ns
        name = f"{'+'.join(ns)}_trial_{front[i].number}"
        candidates[name] = {**front[i].params, **FIXED}
        if i == knee:
            knee_name = name
    return candidates, knee_name, front


def tune_worker(worker, study_name, results_path, n_trials, seeds, no_fail_penalty, study):
    """Runs trials in one process until the study has n_trials, sharing the journal file with the other workers."""
    import torch

    # one thread per process, so parallel workers don't oversubscribe the CPUs and skew each other's wall times
    torch.set_num_threads(1)
    # a different sampler seed per worker, so workers starting together don't suggest the same hyperparameters
    optuna_study = load_study(study_name, results_path, sampler_seed=worker)
    optuna_study.optimize(
        partial(
            objective,
            model=load_trained_model(MODEL_NAME),
            results_path=results_path,
            study=study,
            seeds=seeds,
            no_fail_penalty=no_fail_penalty,
        ),
        # counts every worker's trials (and those of an earlier run being resumed), so the study stops at n_trials in total
        callbacks=[optuna.study.MaxTrialsCallback(n_trials, states=None)],
    )


def main(
    study_key="drift",
    n_trials=150,
    workers=4,
    seeds=(0, 1, 2, 3, 4),
    no_fail_penalty=2,
    study_name=None,
    max_env_steps=None,
):
    """Runs (or resumes) the multi-objective study for one of STUDIES with parallel workers, then saves to results/tuning/<study_name>:
    trials.csv (every trial), pareto.csv (the feasible Pareto front), candidates.json (the Pareto candidates for the final evaluation and the settings they were tuned with), and naive_reference.csv (naive sampling on the same seeds and objectives, for comparison with the front).

    Args:
        study_key (str, optional): "drift" or "white". Defaults to "drift".
        n_trials (int, optional): Total trials in the study, including any from an earlier run being resumed. Defaults to 150.
        workers (int, optional): Worker processes. Defaults to 4.
        seeds (tuple, optional): Seeds each trial runs MCTS with. Defaults to (0, 1, 2, 3, 4).
        no_fail_penalty (float, optional): A seed that finds no failure costs max_env_steps * no_fail_penalty. Defaults to 2.
        study_name (str, optional): Name of the study and its results folder. Defaults to None, which uses "power_<study_key>_per_step".
        max_env_steps (int, optional): Overrides the study's env step budget, e.g. for a quick test. Defaults to None.

    Returns:
        optuna.Study: the finished study
    """
    study = dict(STUDIES[study_key])
    if max_env_steps is not None:
        study["max_env_steps"] = max_env_steps
    # "per_step" keeps these apart from the earlier power_<study_key> studies, whose second objective was the raw path loglikelihood (archived in results/pre_per_step/tuning)
    study_name = study_name or f"power_{study_key}_per_step"
    results_path = Path("results/tuning") / study_name
    results_path.mkdir(parents=True, exist_ok=True)

    optuna_study = load_study(study_name, results_path)
    enqueue_warm_starts(optuna_study)
    args = (study_name, results_path, n_trials, seeds, no_fail_penalty, study)
    if workers == 1:
        tune_worker(0, *args)
    else:
        # spawn, so each worker starts with fresh torch and sampler state on Linux too
        with get_context("spawn").Pool(workers) as pool:
            pool.starmap(tune_worker, [(w, *args) for w in range(workers)])

    optuna_study = load_study(study_name, results_path)
    optuna_study.trials_dataframe().to_csv(results_path / "trials.csv", index=False)
    candidates, knee_name, front = pareto_candidates(optuna_study)
    pareto = pd.DataFrame(
        [
            {
                "trial": t.number,
                "mean_steps_to_first_failure": t.values[0],
                "mean_first_failure_logp_per_step": t.values[1],
                "mean_first_failure_logp": np.mean(t.user_attrs["logp_per_found_seed"]),
                "mean_first_failure_depth": np.mean(t.user_attrs["failure_depth_per_found_seed"]),
                "frac_found": t.user_attrs["frac_found"],
                **t.params,
            }
            for t in front
        ]
    )
    pareto.to_csv(results_path / "pareto.csv", index=False)

    # naive sampling on the tuning seeds, so it can be placed on the same axes as the front
    model = load_trained_model(MODEL_NAME)
    naive = []
    for seed in seeds:
        s, found, failure, cost = naive_steps_to_first_failure(seed, model, study, no_fail_penalty)
        failure = failure or {"logp": None, "depth": None, "logp_per_step": None}
        naive.append(
            {
                "seed": seed,
                "steps_to_first_failure": s,
                "found": found,
                "first_failure_logp_per_step": failure["logp_per_step"],
                "first_failure_logp": failure["logp"],
                "first_failure_depth": failure["depth"],
                **cost,
            }
        )
    naive = pd.DataFrame(naive)
    naive.to_csv(results_path / "naive_reference.csv", index=False)

    with open(results_path / "candidates.json", "w") as f:
        json.dump(
            {
                "study_key": study_key,
                "study": study,
                "model": MODEL_NAME,
                "profile": PROFILE,
                "fixed": FIXED,
                "lambda_range": LAMBDA_RANGE,
                "seeds": list(seeds),
                "no_fail_penalty": no_fail_penalty,
                "n_trials": len(optuna_study.trials),
                "candidates": candidates,
                "knee": knee_name,
            },
            f,
            indent=4,
        )
    print(pareto.to_string(index=False))
    print(
        naive[
            ["seed", "steps_to_first_failure", "found", "first_failure_logp_per_step", "first_failure_logp", "first_failure_depth"]
        ].to_string(index=False)
    )
    return optuna_study


if __name__ == "__main__":
    main()
