"""Falsification with Monte Carlo tree search, following Kochenderfer et al.,
Algorithms for Validation (MIT Press, 2026), Ch. 5."""

import numpy as np
import pandas as pd
import os
import json
import pickle
from contextlib import contextmanager
from datetime import datetime
from veery.accessories import robustness, CostTracker
from veery.fuzzing import Disturbance, DisturbanceDistribution, describe_distribution
from veery.viz import plot_tree, plot_tree_structure
from tqdm import tqdm
from pathlib import Path

# hyperparameters run_MCTS uses for any key left out of its hyperparams dict.
# aggregate "mean" cuts the noise in sibling comparisons by ~sqrt(n_rollouts) compared to "min"
DEFAULT_HYPERPARAMS = {
    "c": 0.5,  # exploration constant
    "k": 1,  # progressive widening constant
    "alpha": 0.25,  # progressive widening exponent
    "lambda": 0.01,  # weight on the path log-likelihood in the node score
    "max_children": 3,  # maximum children per node
    "n_rollouts": 3,  # rollouts per node score
    "horizon": 20,  # max steps per scoring rollout (None runs to the end of the episode)
    "aggregate": "mean",  # how the rollouts' robustness is combined into Q ("min" or "mean")
}


def lcb(node, c):
    """Calculates the lower confidence bounds for all of a node's children and returns the node with the minimum LCB.

    Args:
        node (Node): Node from which a child is being chosen
        c (float): Exploration coefficient. Higher values preference exploration while lower values preference exploitation.

    Returns:
        Node: best child node to select based on LCB scores of all child nodes
    """
    live_children = []

    for child in node.children:
        if child.dead == False:
            live_children.append(child)
    # if all the children are dead, return None
    if not live_children:
        return None
    # otherwise, grab the scores (Q) and the number of visits per live-child node (N)
    Qs = [child.Q for child in live_children]
    Ns = [child.N for child in live_children]
    lcbs = []
    # now calculate the lower confidence bounds for all the alive children
    for Q, N in zip(Qs, Ns):
        lcbs.append(Q - c * np.sqrt(np.log(node.N) / N))

    # select the minimum
    best_child_index = np.argmin(np.array(lcbs))

    return live_children[best_child_index]


def draw_rollout_seed(disturbance_dist):
    """Draws a seed for a node's children's rollouts from the disturbance distribution's main random stream.

    Args:
        disturbance_dist (DisturbanceDistribution): distribution with an rng attribute (np.random.Generator)

    Returns:
        int: the seed, or None if the distribution has no rng (e.g. a scripted test distribution)
    """
    rng = getattr(disturbance_dist, "rng", None)
    return None if rng is None else int(rng.integers(2**63))


@contextmanager
def common_random_numbers(disturbance_dist, seed, i):
    """Temporarily samples disturbances from a generator seeded by (seed, i) instead of the main stream, so rollout i of every sibling sees the same disturbances. The main stream is restored afterwards.

    Args:
        disturbance_dist (DisturbanceDistribution): distribution with an rng attribute (np.random.Generator)
        seed (int): the parent's rollout seed, or None to leave the main stream in place
        i (int): index of the rollout
    """
    if seed is None or not hasattr(disturbance_dist, "rng"):
        yield
        return
    main_rng = disturbance_dist.rng
    disturbance_dist.rng = np.random.default_rng([seed, i])
    try:
        yield
    finally:
        disturbance_dist.rng = main_rng


class MCTS:
    def __init__(
        self,
        c,
        k,
        alpha,
        lam,
        max_children,
        disturbance_dist,
        k_max,
        environment,
        model,
        threshold,
        percent=True,
        n_rollouts=3,
        horizon=20,
        aggregate="mean",
    ):
        self.c = c  # exploration constant
        self.k = k  # progressive widening constant
        self.alpha = alpha  # progressive widening exponent
        self.lam = lam  # how much weight to place on the likelihood of the disturbance versus the proximity to failure (captured by rho) for the scoring function
        self.max_children = max_children  # maximum number of children a node can have (important for avoiding getting stuck near a bunch of similar failures)
        self.disturbance_dist = (
            disturbance_dist  # sampling returns x, a disturbance object
        )
        self.k_max = k_max  # number of iterations
        self.environment = environment
        self.model = model
        self.threshold = threshold  # specification threshold
        self.percent = percent  # whether threshold is a fractional or flat deviation
        self.n_rollouts = n_rollouts  # number of rollouts used to score each new node
        self.horizon = horizon  # max steps per scoring rollout (None runs to the end of the episode)
        if aggregate not in ("min", "mean"):
            raise ValueError(f'aggregate must be "min" or "mean", not {aggregate!r}')
        self.aggregate = aggregate  # how the rollouts' robustness is combined into Q
        self.cost = CostTracker()

    def initialize_tree(self, seed=None):
        # reset the environment
        if seed is not None:
            self.environment.reset(seed=seed)
        else:
            self.environment.reset()
        initial_state = self.environment.get_snapshot()
        return [
            Node(
                state=initial_state,
                N=1,
                rollout_seed=draw_rollout_seed(self.disturbance_dist),
            )
        ]

    def select(self, tree):
        """Method to select a node

        Args:
            alg (MCTS object): MCTS algorithm parameters
            tree (list): list of nodes in the tree
        """
        node = tree[0]  # always start at the root
        # check progressive widening condition AND max children condition
        while (
            len(node.children) > self.k * (node.N**self.alpha)
            or len(node.children) >= self.max_children
        ):
            selected_child = lcb(node, self.c)
            # if all the children are dead, lcb will return None
            # if that happens, stop earlier than a leaf and expand
            if selected_child is None:
                break  # get out of the while loop, we're done searching
            node = selected_child
        return node

    def score(self, snapshot, x, step_rho, rollout_seed=None):
        """Scoring function to return Q for a node from self.n_rollouts rollouts of at most self.horizon steps, minus the weighted loglikelihood of the disturbance.

        Each rollout's robustness covers the node's own step and the rollout. With self.aggregate == "min", Q is the worst of them, i.e. how close the node gets to failure in any rollout. With "mean", Q is their average, which is less noisy when n_rollouts > 1. Either way, a node whose own step fails scores below 0.

        Q only measures the margin from the node onward. The path before it is left out: a non-terminal node's path robustness is positive, so it says nothing about whether a failure is reachable from here, and as a running minimum it would give siblings the same Q.

        Args:
            snapshot (dict): Snapshot of environment state from env.get_snapshot()
            x (Disturbance): Disturbance that led to node of interest
            step_rho (float): Robustness of the step that created the node
            rollout_seed (int, optional): The parent's rollout seed, so siblings' rollouts see the same disturbances (common random numbers). Defaults to None, which samples rollouts from the main stream.

        Returns:
            float: Q value for a node
        """

        rho_list = []
        for i in range(self.n_rollouts):
            with common_random_numbers(self.disturbance_dist, rollout_seed, i):
                actual, desired = self.environment.rollout_from_snapshot(
                    model=self.model,
                    snap=snapshot,
                    disturbance_distribution=self.disturbance_dist,
                    horizon=self.horizon,
                )
            # actual has one entry per step, so this counts the rollout's steps exactly
            self.cost.env_steps += len(actual)
            self.cost.rollouts += 1
            # the robustness of the trajectory from the node: its own step, then the rollout
            rho_list.append(
                min(
                    step_rho,
                    robustness(actual, desired, self.threshold, percent=self.percent),
                )
            )

        if not rho_list:
            # no rollouts, so the node's own step is all there is to score
            rho = step_rho
        elif self.aggregate == "min":
            # how close the node gets to failure in any rollout
            rho = np.min(np.array(rho_list))
        else:
            # average over rollouts, so more rollouts reduce the noise in Q
            rho = np.mean(np.array(rho_list))

        # loglikelihood of the disturbance, summed over all three components (xo, xa, xs)
        ll = np.sum(self.disturbance_dist.logpdf(x))
        return rho - self.lam * ll


class Node:
    def __init__(
        self,
        state,
        parent=None,
        edge=None,
        N=0,
        Q=0,
        path_rho=np.inf,
        dead=False,
        cost=0,
        rollout_seed=None,
    ):
        self.state = state
        self.parent = parent
        self.edge = edge
        self.children = []
        self.N = N
        self.Q = Q
        self.path_rho = path_rho  # minimum robustness along the path
        self.dead = dead  # dead means terminal or exhausted
        self.cost = cost  # cumulative env_steps of the search when this node was created
        self.rollout_seed = rollout_seed  # seeds the rollouts of this node's children, so siblings are scored with the same disturbances

    def __repr__(self):
        return (
            f"Node(t={self.state['time']}, N={self.N}, Q={self.Q:.3f}, "
            f"path_rho={self.path_rho:.3f}, children={len(self.children)})"
        )

    def is_terminal(self):
        if self.state["time"] >= self.state["runtime"] or self.path_rho < 0:
            self.dead = True
            return True
        else:
            return False

    def is_exhausted(self, max_children):
        if (
            np.all([c.dead == True for c in self.children])
            and len(self.children) == max_children
        ):
            self.dead = True
            return True
        else:
            return False

    def is_dead(self, max_children):
        if self.dead == True:
            return True
        elif self.is_terminal() or self.is_exhausted(max_children):
            self.dead = True
            return True
        else:
            return False

    def extend(self, alg, tree):
        # reset the environment to the node's state
        alg.environment.set_snapshot(self.state)
        # get edge info
        last_observation = self.state["observation"]
        action, _ = alg.model.predict(observation=last_observation, deterministic=True)
        # sample a disturbance distribution using the environment's state and action we just predicted
        x = alg.disturbance_dist.sample(state=alg.environment.state, action=action)
        # now we actually create the node, by taking a step
        obs, _, terminated, truncated, _ = alg.environment.step(
            action=action, disturbance=x
        )
        alg.cost.env_steps += 1
        # take a snapshot of the environment at this updated state
        snapshot = alg.environment.get_snapshot()
        # get the robustness margin for this step
        rho_step = alg.environment.state_robustness(
            threshold=alg.threshold, percent=alg.percent
        )
        # update the child's path robustness based on this step
        child_path_rho = min(self.path_rho, rho_step)

        # drawn from the main stream before scoring, so it doesn't depend on the scoring rollouts
        child_rollout_seed = draw_rollout_seed(alg.disturbance_dist)
        # score the node from its own step onward, with the same rollout disturbances as its siblings
        q = alg.score(
            snapshot=snapshot,
            x=x,
            step_rho=rho_step,
            rollout_seed=self.rollout_seed,
        )
        child_node = Node(
            state=snapshot,
            parent=self,
            edge=(last_observation, action, x),
            N=1,
            Q=q,
            path_rho=child_path_rho,
            cost=alg.cost.env_steps,
            rollout_seed=child_rollout_seed,
        )
        # extend is only called on non-terminal nodes, so this is the first failing step on the path (same as rank_failures)
        if child_path_rho < 0:
            alg.cost.record_failure()
        self.children.append(child_node)
        tree.append(child_node)
        # now it's time to backpropagate!
        self.backpropagate(q)
        # after expanding, if the child node is terminal, check if the parent is dead, and propagate that up until you reach an alive node
        if child_node.is_terminal():
            node = self
            while node is not None and node.is_dead(alg.max_children):
                node = node.parent
        return

    def backpropagate(self, q):
        # start at the parent node of the child we just created
        # q is the child's score
        node = self
        # when we get to the root, node.parent = None and the loop ends
        while node is not None:
            node.N += 1
            node.Q += (q - node.Q) / node.N
            node = node.parent
        return


# post-processing stuff
def path_logp(node, disturbance_dist):
    """Gets the loglikelihood of the disturbances along a full path (sum of individual loglikelihoods). Does not count the root node!

    Storing depth in here for now so we can normalize the path loglikelihood later. Will need to adjust test_pathlogp in test_mcts.py if this happens.

    Args:
        node (Node)
        disturbance_dist (disturbance distribution)

    Returns:
        float: loglikelihood of the disturbances along the whole path to the input node
    """
    total = 0.0
    depth = 0
    while node.parent is not None:
        # sum over all three components (xo, xa, xs)
        total += np.sum(disturbance_dist.logpdf(node.edge[2]))
        depth += 1
        node = node.parent
    return total


def rank_failures(tree, disturbance_dist):
    """Ranks the failure trajectories from a run.

    Args:
        tree (list): list of nodes after running a tree search
        disturbance_dist (disturbance distribution)

    Returns:
        list: sorted list of failed runs
    """
    fails = [
        n
        for n in tree
        if n.parent is not None and n.path_rho < 0 and n.parent.path_rho >= 0
    ]
    return sorted(fails, key=lambda n: path_logp(n, disturbance_dist), reverse=True)


def extract_path(node):
    """Nodes from just below the root down to `node`, in order.

    Note: excludes the root node and appears in reverse order (top of tree down)"""
    path = []
    while node.parent is not None:
        path.append(node)
        node = node.parent
    return path[::-1]


def save_failures(tree, disturbance_dist, results_path):
    """Saves failures

    Args:
        tree (list): list of nodes that comprise a tree
        disturbance_dist (DisturbanceDistribution): disturbance distribution object used for the tree search
        results_path (str): where to save results

    Returns:
        list: list of failed nodes
    """
    Path(results_path).mkdir(exist_ok=True)
    fails = rank_failures(tree, disturbance_dist)
    tree_idx = {id(n): i for i, n in enumerate(tree)}

    rows, sequences = [], {}
    for rank, n in enumerate(fails, start=1):
        path = extract_path(n)
        rows.append(
            {
                "rank": rank,
                "path_logp": path_logp(n, disturbance_dist),
                "depth": len(path),
                "fail_time": n.state["time"],
                "path_rho": n.path_rho,
                "tree_index": tree_idx[id(n)],
                "steps_to_find": n.cost,
            }
        )
        sequences[rank] = {
            "disturbances": [node.edge[2] for node in path],  # Disturbance objects
            "actions": [node.edge[1] for node in path],
        }

    pd.DataFrame(rows).to_csv(f"{results_path}/failures.csv", index=False)
    with open(f"{results_path}/failure_sequences.pkl", "wb") as f:
        pickle.dump({"root_state": tree[0].state, "sequences": sequences}, f)
    print(f"Saved {len(fails)} failures to {results_path}")
    return rows


def save_config(
    results_path,
    environment,
    model,
    disturbance_dist,
    threshold,
    iterations,
    hyperparams,
    percent,
    seed,
    model_name=None,
    extra_config=None,
    max_env_steps=None,
):
    """Saves the settings for an MCTS run to config.json in results_path.

    Args:
        results_path (str): Folder where config.json is saved
        environment (object): Problem environment. Episode length, runtime, dt, and profile breakpoints are recorded when the environment has them.
        model (object): Controller. Its class name is recorded if model_name is not given.
        disturbance_dist (DisturbanceDistribution): Distribution that disturbances are sampled from
        threshold (float): Specification threshold
        iterations (int): Number of MCTS iterations (k_max)
        hyperparams (dict): MCTS hyperparameters
        percent (bool): True if threshold is a fractional deviation from the profile
        seed (int): Random seed for the run
        model_name (str, optional): Name of the model, e.g. the folder it was loaded from. Defaults to None, which uses the model's class name.
        extra_config (dict, optional): Any other run information to record (e.g. a profile name). Defaults to None.
        max_env_steps (int, optional): Env step budget for the search. Defaults to None, meaning no step budget.

    Returns:
        dict: the saved config
    """
    environment_config = {"name": type(environment).__name__}
    for attr in ["episode_length", "runtime", "dt"]:
        if hasattr(environment, attr):
            environment_config[attr] = getattr(environment, attr)
    # interpolated profiles (e.g. scipy's interp1d) keep their breakpoints in x and y
    profile = getattr(environment, "profile", None)
    if hasattr(profile, "x") and hasattr(profile, "y"):
        environment_config["profile"] = {
            "times": list(profile.x),
            "values": list(profile.y),
        }

    config = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name if model_name is not None else type(model).__name__,
        "environment": environment_config,
        "threshold": threshold,
        "percent": percent,
        "iterations": iterations,
        "max_env_steps": max_env_steps,
        "seed": seed,
        "hyperparams": hyperparams,
        "disturbance_dist": describe_distribution(disturbance_dist),
    }
    if extra_config is not None:
        config.update(extra_config)

    with open(f"{results_path}/config.json", "w") as f:
        # numpy scalars and arrays aren't JSON serializable, so convert them to python types
        json.dump(
            config,
            f,
            indent=4,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    return config


def run_MCTS(
    environment,
    model,
    disturbance_dist,
    results_path,
    threshold,
    iterations=100,
    hyperparams=None,
    percent=True,
    seed=None,
    model_name=None,
    extra_config=None,
    stop_at_first_failure=False,
    save_tree=True,
    max_env_steps=None,
    save_failure_files=True,
):
    """Runs Monte Carlo Tree Search for number of defined iterations.

    Args:
        environment (object): Problem environment that implements the veery interface (profile, state, reset, step, get_snapshot, set_snapshot, rollout_from_snapshot with a horizon keyword, state_robustness)
        model (object): Controller with an SB3-style predict(observation, deterministic=True) method that returns (action, state)
        disturbance_dist (DisturbanceDistribution): Distribution that disturbances are sampled from
        results_path (str): Folder where tree.pkl, failures.csv, failure_sequences.pkl, and cost.json are saved
        threshold (float): Specification threshold, as a deviation from the profile
        iterations (int, optional): Number of MCTS iterations (k_max). Defaults to 100.
        hyperparams (dict, optional): Any subset of the MCTS hyperparameters "c", "k", "alpha", "lambda", "max_children", "n_rollouts", "horizon", and "aggregate"; keys left out take their value from DEFAULT_HYPERPARAMS. Defaults to None, which uses DEFAULT_HYPERPARAMS.
        percent (bool, optional): True if threshold is a fractional deviation from the profile, False if it is a flat deviation. Defaults to True.
        seed (int, optional): Seeds the disturbance distribution and the environment reset (environment.reset(seed=seed)), so the same seed gives the same tree. Defaults to None, which leaves both unseeded.
        model_name (str, optional): Name of the model recorded in config.json. Defaults to None, which uses the model's class name.
        extra_config (dict, optional): Any other run information to record in config.json (e.g. {"profile": "test"}). Defaults to None.
        stop_at_first_failure (bool, optional): True to end the search as soon as a failure is found, e.g. when tuning hyperparameters on time to first failure. Defaults to False.
        save_tree (bool, optional): True to pickle the tree to tree.pkl. Defaults to True.
        max_env_steps (int, optional): Env step budget. The search ends after the iteration that reaches it, so it can overshoot by up to one expansion's steps. Defaults to None, which only limits the search by iterations.
        save_failure_files (bool, optional): True to save failures.csv and failure_sequences.pkl. Defaults to True.

    Returns:
        list: All nodes in the search tree, with the root at index 0
    """
    # check the path and make folders if necessary
    Path(results_path).mkdir(parents=True, exist_ok=True)

    # define the algorithm, with defaults for any hyperparameters left out
    unknown = set(hyperparams or {}) - set(DEFAULT_HYPERPARAMS)
    if unknown:
        raise ValueError(
            f"unknown hyperparameters {sorted(unknown)}, expected some of {list(DEFAULT_HYPERPARAMS)}"
        )
    hyperparams = {**DEFAULT_HYPERPARAMS, **(hyperparams or {})}

    alg = MCTS(
        c=hyperparams["c"],  # exploration constant
        k=hyperparams["k"],  # progressive widening constant
        alpha=hyperparams["alpha"],  # progressive widening exponent
        lam=hyperparams["lambda"],  # likelihood weight for score
        max_children=hyperparams["max_children"],
        disturbance_dist=disturbance_dist,
        k_max=iterations,  # max iterations
        environment=environment,
        model=model,
        threshold=threshold,  # error tolerance for determining failures
        percent=percent,
        n_rollouts=hyperparams["n_rollouts"],
        horizon=hyperparams["horizon"],
        aggregate=hyperparams["aggregate"],
    )

    # save the run settings before searching, so they're there even if the run crashes
    save_config(
        results_path=results_path,
        environment=environment,
        model=model,
        disturbance_dist=disturbance_dist,
        threshold=threshold,
        iterations=iterations,
        # every key is filled in, so the config fully describes the run
        hyperparams=hyperparams,
        percent=percent,
        seed=seed,
        model_name=model_name,
        extra_config=extra_config,
        max_env_steps=max_env_steps,
    )

    if seed is not None:
        disturbance_dist.seed(seed)
    tree = alg.initialize_tree(seed=seed)

    alg.cost.start()
    iterations_run = 0
    for i in tqdm(range(alg.k_max)):
        if tree[0].is_dead(alg.max_children):
            print(f"Search space exhausted after {i} iterations!")
            break
        node = alg.select(tree)
        if node.is_terminal():
            # we need to backpropagate here so that N increases and the tree stops exploring terminal nodes
            node.backpropagate(node.Q)
        else:
            node.extend(alg, tree)
        iterations_run += 1
        # extend records at most one failure, so this stops right after the first one
        if stop_at_first_failure and alg.cost.n_failures > 0:
            break
        if max_env_steps is not None and alg.cost.env_steps >= max_env_steps:
            break
    alg.cost.stop()

    # tree shape, e.g. a search that never branches has root_children == 1 and max_depth == tree_size - 1
    tree_shape = {
        "tree_size": len(tree),
        "max_depth": max(len(extract_path(n)) for n in tree),
        "root_children": len(tree[0].children),
    }
    with open(f"{results_path}/cost.json", "w") as f:
        json.dump(
            {**alg.cost.as_dict(), "iterations_run": iterations_run, **tree_shape},
            f,
            indent=4,
        )

    # pickle the tree object
    if save_tree:
        try:
            with open(f"{results_path}/tree.pkl", "wb") as file:
                pickle.dump(tree, file)
        except RecursionError:
            print("Recursion Error: Could not save tree!")

    if save_failure_files:
        save_failures(tree, disturbance_dist, results_path)

    return tree
