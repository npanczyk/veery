import pytest
from pathlib import Path
from veery.naive import *
import numpy as np


def test_direct_falsify(bakery, dummy_disturbance_dist, dummy_model):
    results_dict = direct_falsify(
        environment=bakery,
        model=dummy_model,
        disturbance_dist=dummy_disturbance_dist,
        m=10,
        threshold=1,
        percent=False,
        get_history=None,
        seed=None,
    )
    assert np.all(results_dict["passed"]) == True


def test_direct_falsify_failing(bakery, failing_disturbance_dist, dummy_model):
    results_dict = direct_falsify(
        environment=bakery,
        model=dummy_model,
        disturbance_dist=failing_disturbance_dist,
        m=10,
        threshold=1,
        percent=False,
        get_history=None,
        seed=None,
    )
    assert not np.all(results_dict["passed"]) == True


def test_direct_falsify_stop_at_first_failure(
    bakery, failing_disturbance_dist, dummy_model
):
    m = 50
    results_dict = direct_falsify(
        environment=bakery,
        model=dummy_model,
        disturbance_dist=failing_disturbance_dist,
        m=m,
        threshold=1,
        percent=False,
        stop_at_first_failure=True,
    )
    cost = results_dict["cost"]
    # sampling ends on the rollout that found the failure, so nothing is spent after it
    assert cost["n_failures"] == 1
    assert cost["first_failure_steps"] == cost["env_steps"]
    assert cost["rollouts"] == len(results_dict["passed"]) < m
    assert not results_dict["passed"][-1]


def test_direct_falsify_max_env_steps(bakery, dummy_disturbance_dist, dummy_model):
    m, max_env_steps = 50, 12
    results_dict = direct_falsify(
        environment=bakery,
        model=dummy_model,
        disturbance_dist=dummy_disturbance_dist,
        m=m,
        threshold=1,
        percent=False,
        max_env_steps=max_env_steps,
    )
    cost = results_dict["cost"]
    # sampling stops after the rollout that reaches the budget, so it overshoots by at most one rollout
    assert max_env_steps <= cost["env_steps"] <= max_env_steps + bakery.runtime
    assert cost["rollouts"] == len(results_dict["robustness"]) < m
    assert len(results_dict["cumulative_steps"]) == cost["rollouts"]


def test_direct_falsify_cost(bakery, failing_disturbance_dist, dummy_model):
    m = 10
    results_dict = direct_falsify(
        environment=bakery,
        model=dummy_model,
        disturbance_dist=failing_disturbance_dist,
        m=m,
        threshold=1,
        percent=False,
    )
    cost = results_dict["cost"]
    failed = ~results_dict["passed"]
    # one disturbance is sampled per step
    assert cost["env_steps"] == sum(len(xs) for xs in results_dict["disturbances"])
    assert cost["rollouts"] == m
    assert cost["n_failures"] == failed.sum()
    assert cost["first_failure_steps"] == results_dict["cumulative_steps"][failed][0]
    assert cost["wall_time_s"] > 0
    assert 0 <= cost["first_failure_time_s"] <= cost["wall_time_s"]
    assert results_dict["p_fail"] == failed.mean()
