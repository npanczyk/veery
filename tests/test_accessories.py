import pytest
from veery.accessories import *
from conftest import DummyDisturbanceDistribution
import pandas as pd


def test_check_spec_percent():
    history = pd.DataFrame({"Actual": [2, 2, 2], "Desired": [1, 1, 1]})
    threshold = 0.5
    check = check_spec(history, threshold, percent=True)
    assert check == False


def test_check_spec_raw_deviation():
    history = pd.DataFrame({"Actual": [0, 1, 0], "Desired": [1, 1, 1]})
    threshold = 1
    check = check_spec(history, threshold, percent=True)
    assert check == False


def test_robustness():
    actual = [1, 1, 1]
    desired = [5, 4, 5]
    threshold = 1
    assert -3 == robustness(actual, desired, threshold, percent=False)


def test_robustness_percent():
    actual = [1, 1, 1]
    desired = [2, 1, 2]
    threshold = 0.5
    assert 0 == robustness(actual, desired, threshold, percent=True)


def test_rollout_from_snapshot_matches_env_method(bakery, dummy_model):
    snap = bakery.get_snapshot()
    # fresh distributions so both rollouts see the same disturbance sequence
    expected = bakery.rollout_from_snapshot(
        dummy_model, snap, DummyDisturbanceDistribution(xs_values=(0, 1))
    )
    actual, desired = rollout_from_snapshot(
        bakery,
        dummy_model,
        snap,
        DummyDisturbanceDistribution(xs_values=(0, 1)),
        get_actual=lambda env: env.cakes,
    )
    assert actual == expected[0]
    assert desired == expected[1]


def test_rollout_from_snapshot_runs_to_runtime(
    bakery, dummy_model, dummy_disturbance_dist
):
    bakery.step(action=1)
    snap = bakery.get_snapshot()
    actual, desired = rollout_from_snapshot(
        bakery,
        dummy_model,
        snap,
        dummy_disturbance_dist,
        get_actual=lambda env: env.cakes,
    )
    # starts at t=1, so 4 steps remain before runtime=5
    assert len(actual) == len(desired) == 4
    assert bakery.time == bakery.runtime


@pytest.mark.parametrize("horizon, expected_steps", [(2, 2), (10, 5), (None, 5)])
def test_rollout_from_snapshot_horizon(
    bakery, dummy_model, dummy_disturbance_dist, horizon, expected_steps
):
    snap = bakery.get_snapshot()
    actual, desired = rollout_from_snapshot(
        bakery,
        dummy_model,
        snap,
        dummy_disturbance_dist,
        get_actual=lambda env: env.cakes,
        horizon=horizon,
    )
    # the rollout stops at the horizon, or at runtime=5 if that comes first
    assert len(actual) == len(desired) == expected_steps


def test_cost_tracker_record_failure():
    cost = CostTracker()
    cost.env_steps = 4
    assert cost.record_failure() == 4
    cost.env_steps = 9
    assert cost.record_failure() == 9
    # first_failure_steps keeps the first failure, n_failures counts all of them
    assert cost.first_failure_steps == 4
    assert cost.n_failures == 2


def test_cost_tracker_timing():
    cost = CostTracker()
    cost.start()
    cost.record_failure()
    first = cost.first_failure_time_s
    cost.record_failure()
    cost.stop()
    # the first failure's time is kept, and comes before the end of the search
    assert cost.first_failure_time_s == first
    assert 0 <= first <= cost.wall_time_s
    # the private clock isn't reported
    assert set(cost.as_dict()) == {
        "env_steps",
        "rollouts",
        "wall_time_s",
        "n_failures",
        "first_failure_steps",
        "first_failure_time_s",
    }
