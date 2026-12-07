"""Measures how well trained models track the power profiles with no disturbances.

Each model runs one deterministic rollout per profile through env.Undisturbed (the zero disturbance used in training), so the results are exactly reproducible. Metrics come from helpers.metrics, with errors as fractions of the desired power, |actual - desired| / desired.

Run from experiments/holos (load_trained_model uses relative paths). Change the settings by editing the defaults of main().
"""

from pathlib import Path

import pandas as pd
import env
import profiles
from helpers import load_trained_model, metrics

RESULTS_PATH = Path("results/nominal_performance")


def nominal_metrics(model_name, profile):
    """Runs one undisturbed rollout and summarizes its tracking error and drum movement.

    Args:
        model_name (str): model name inside /models folder
        profile (str): profile name from profiles.py

    Returns:
        dict: model name, profile, and the helpers.metrics of the rollout
    """
    _, testing_kwargs = profiles.get_profile(name=profile, max_failed_drums=0)
    model = load_trained_model(model_name)
    test_env = env.make_undisturbed_env(env.HolosMulti, **testing_kwargs)
    observation, _ = test_env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated

    history = test_env.unwrapped.render(save=False)
    return {"model": model_name, "profile": profile, **metrics(history)}


def main(
    prefixes=("exp_", "pkefix_"),
    seeds=(0, 14, 37),
    profile_names=("train", "test", "low_power"),
):
    """Runs every model on every profile and saves nominal_performance.csv (one row per rollout) and summary.csv (mean over seeds) to results/nominal_performance.

    Args:
        prefixes (tuple, optional): Model name prefixes, as passed to train.train. Defaults to the models before and after the fuel heat balance fix.
        seeds (tuple, optional): Training seeds. Model folders are named <prefix>_seed<seed>. Defaults to (0, 14, 37).
        profile_names (tuple, optional): Profiles to run. Defaults to ("train", "test", "low_power").
    """
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    rows = []
    for prefix in prefixes:
        for seed in seeds:
            for profile in profile_names:
                rows.append(
                    {"prefix": prefix, "seed": seed, **nominal_metrics(f"{prefix}_seed{seed}", profile)}
                )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_PATH / "nominal_performance.csv", index=False)

    summary = (
        table.groupby(["profile", "prefix"])[
            ["mean_error", "max_error", "steps_over_3pct", "control_effort"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(RESULTS_PATH / "summary.csv", index=False)
    print(table.drop(columns="prefix").round(4).to_string(index=False))
    print()
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
