"""Specification checks (ψ) and robustness (ρ), following Kochenderfer et al.,
Algorithms for Validation (MIT Press, 2026), Ch. 3."""

import time
import numpy as np


def check_spec(history, threshold, percent=True):
    """Checks if a rollout's power trajectory stays within 3% (relative) of desired power.

    Args:
        history (pd.DataFrame): rollout history with 'Actual' and 'Desired' columns
        threshold (float): specficiation value for percent difference limit
        percent (bool): True to use a percent deviation from the "Desired" column in history. Otherwise uses threshold as a flat deviation from "Desired"
    Returns:
        bool: True if actual power never deviates >=3% (relative) from desired power
    """
    if percent:
        dev = np.abs((history["Actual"] - history["Desired"]) / history["Desired"])
    else:
        dev = np.abs(history["Actual"] - history["Desired"])
    return (dev < threshold).all()


def percent_diff(actual, desired):
    return abs(actual - desired) / desired


def robustness(actual, desired, threshold, percent=True):
    """Calculates the robustness of a trajectory defined by the actual power and the desired power for all timesteps. This is based on signal temporal logic.

    Args:
        actual (array): Actual achieved output
        desired (array): Desired output at corresponding times to actual
        threshold (float): specification as a deviation from profile
        percent (bool): True if threshold is a fractional deviation from desired. Otherwise threshold is a flat deviation, which must be used when desired can be 0.
    """
    # if we're at a terminal node, we won't get power arrays, so return infinity (we're going to take a min of this rho and the path rho, so path rho will always get picked if we're at a terminal node)
    if type(actual) != list:
        actual = np.array([actual])
    if type(desired) != list:
        desired = np.array([desired])
    if len(actual) == 0:
        return np.inf
    diffs = abs(np.array(actual) - np.array(desired))
    if percent:
        diffs = diffs / np.array(desired)
    rho = np.min(threshold - diffs)
    return rho


class CostTracker:
    """Counts the computational cost of a falsification run. Algorithms update the counters directly, call start() and stop() around the search loop, and as_dict() gives the results as a dict."""

    def __init__(self):
        self.env_steps = 0  # calls to environment.step
        self.rollouts = 0  # number of episode simulations
        self.wall_time_s = 0.0  # time spent in the search loop
        self.n_failures = 0  # number of failures found
        self.first_failure_steps = None  # env_steps when the first failure was found
        self.first_failure_time_s = None  # seconds into the search loop when the first failure was found
        self._t0 = None  # perf_counter at start()

    def start(self):
        """Starts the clock for wall_time_s and first_failure_time_s."""
        self._t0 = time.perf_counter()

    def elapsed(self):
        """Seconds since start(), or 0 if it hasn't been called."""
        return 0.0 if self._t0 is None else time.perf_counter() - self._t0

    def stop(self):
        """Sets wall_time_s to the time since start()."""
        self.wall_time_s = self.elapsed()

    def record_failure(self):
        """Marks a failure.

        Returns:
            int: env_steps so far, i.e. the cost of finding this failure
        """
        self.n_failures += 1
        if self.first_failure_steps is None:
            self.first_failure_steps = self.env_steps
            self.first_failure_time_s = self.elapsed()
        return self.env_steps

    def as_dict(self):
        """The cost counters as a dict, without the private clock."""
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}


def rollout_from_snapshot(
    env, model, snap, disturbance_distribution, get_actual, horizon=None
):
    """Runs a rollout of a model from a snapshot until the episode ends or horizon steps have run. Environments can call this from their own rollout_from_snapshot method, which MCTS uses to score nodes.

    Args:
        env (object): environment implementing set_snapshot, step (gymnasium-style return), profile, state, time, and runtime
        model (object): model with an SB3-style predict(observation, deterministic) method
        snap (dict): snapshot of the environment state from env.get_snapshot()
        disturbance_distribution (DisturbanceDistribution): sampled once per step
        get_actual (function): takes env and returns the actual output at the current state, compared against env.profile(env.time)
        horizon (int, optional): maximum number of steps in the rollout. Defaults to None, which runs until the episode ends.
    Returns:
        tuple: actual output over rollout, desired output over rollout
    """
    observation = env.set_snapshot(snap)
    actual = []
    desired = []
    done = False
    while (
        env.time < env.runtime
        and not done
        and (horizon is None or len(actual) < horizon)
    ):
        action, _ = model.predict(observation, deterministic=True)
        x = disturbance_distribution.sample(state=env.state, action=action)
        observation, _, terminated, truncated, _ = env.step(action=action, disturbance=x)
        actual.append(get_actual(env))
        desired.append(float(env.profile(env.time)))
        done = terminated or truncated
    return actual, desired
