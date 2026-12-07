# veery — a Validation Environment for Exposing RiskY models

veery is a Python library for **falsifying controllers**, especially reinforcement-learning (RL) controllers. Given a controlled system and a specification, it searches for disturbance sequences (sensor noise, actuator noise, and environment perturbations) that cause a system violate its specifications by some threshold value.

In addition to naive sampling, veery provides a targeted search for failures caused by more likely disturbances using Monte Carlo Tree Search (MCTS).

The main case study is an RL controller for the Holos-Quad microreactor (based on the model from [Tunkle et al., 2025](https://doi.org/10.1016/j.ecmx.2025.101090)). We include a simpler inverted pendulum example for demonstration purposes. The falsification framework defined in this repo is based on that defined in *Algorithms for Validation* by [Kochenderfer et al.](https://algorithmsbook.com/validation/).

> **Status:** pre-1.0. The API may still change between minor releases.

## Installation

veery requires Python ≥3.12.

```bash
pip install veery
```

The example problems in `experiments/` are not part of the package. To run them, clone the [repository](https://github.com/npanczyk/veery) and install from source:

```bash
conda env create -f environment.yml   # creates the `veery` env (Python 3.12)
conda activate veery
```

or, in an existing Python ≥3.12 environment:

```bash
pip install -e ".[dev,experiments]"
```

`dev` adds pytest; `experiments` adds stable-baselines3, tensorboard, and gymnasium for the example problems.

## Quick start

See [`pendulum_tutorial.ipynb`](https://github.com/npanczyk/veery/blob/main/experiments/inverted_pendulum/pendulum_tutorial.ipynb) for a full walkthrough on a simple demo problem.

## Defining a problem

veery is problem-agnostic. To use it, you supply an **environment**, a **model** (controller), and a **disturbance distribution**.

### Environment

| Member | Purpose |
|---|---|
| `profile(time)` | Desired value of the controlled variable at `time` |
| `state` | Current state, passed to `DisturbanceDistribution.sample()` |
| `reset()` | Reset to the initial condition |
| `step(action, disturbance)` | Advance one step under an explicit `Disturbance`; returns a gym-style `(obs, reward, terminated, truncated, info)` |
| `get_snapshot()` / `set_snapshot(snap)` | Save/restore full state. The snapshot dict must include `"time"`, `"runtime"`, and `"observation"` |
| `rollout_from_snapshot(model, snap, disturbance_distribution, horizon=None)` | Roll out from `snap` for at most `horizon` steps (to the end of the episode if `None`); returns `(actual, desired)` lists |
| `state_robustness(threshold, percent=True)` | Robustness margin at the current step |

`percent=True` treats `threshold` as a fractional deviation from the profile. Use `percent=False` (a flat deviation) when the profile can be 0. Pass the same value to `run_MCTS`, `check_spec`, and `plot_tree`.

If you want to use `check_spec` or the rollout plots, also log a `history` DataFrame with `Actual` and `Desired` columns. Both examples organize this with `_get_observation(xo)` and `_log_history(...)` helpers.

### Model

Any object with an SB3-style `predict(observation, deterministic=True)` that returns `(action, state)`. We demonstrate a simpler model via a proportional controller for the Inverted Pendulum system (see `PendulumController`).

### Disturbances

```
DisturbanceDistribution          → sample() returns Disturbance(xo, xa, xs)
 ├─ Do: ComponentDistribution    → observation (sensor) disturbances, xo = {name: value}
 ├─ Da: ComponentDistribution    → agent (action) disturbances, xa
 └─ Ds: ComponentDistribution    → state (environment) disturbances, xs
      └─ {name: DisturbedVariable(distribution, size)}
```

Define each component's disturbance distribution by subclassing `ComponentDistribution`. For example, we can write the observation disturbance distribution for the HolosQuad sensors as:

```python
from veery.fuzzing import ComponentDistribution, DisturbedVariable, gaussian

class Do(ComponentDistribution):
    def __init__(self, sigma_p=0.01, sigma_drum=0.005):
        super().__init__({
            "p": DisturbedVariable(gaussian(sigma_p)),
            "drum_angles": DisturbedVariable(gaussian(sigma_drum), size=8),
        })
```

`gaussian(0)` returns a `ZeroDist`, so a zero-sigma component samples zeros and has a "dummy" log-likelihood value of 0. To check a distribution, you can call `D.plot_samples(D.Do, "p")`. If a disturbance depends on state or action, you can override `sample()` in your subclass to accept those conditional values.

## Naive sampling

`direct_falsify(environment, model, disturbance_dist, m, threshold, percent=True, get_history=None, seed=None, stop_at_first_failure=False, max_env_steps=None)` (in `veery.naive`)

Runs up to `m` rollouts with disturbances drawn from the nominal distribution and checks each one against the specification. A rollout ends at its first failing step. Sampling stops early once `max_env_steps` env steps have been used, or at the first failure when `stop_at_first_failure=True`. Pass a `seed` to make the rollouts reproducible.

It returns a dict with one entry per rollout run:
- `passed`, `robustness`, `loglikelihoods`, `disturbances`, `cumulative_steps`: per-rollout results
- `histories`: the output of `get_history(env)` after each rollout, or `None`
- `p_fail`, `std_err`: the estimated probability of failure and its standard error
- `cost`: env steps, rollouts, wall time, and the steps and time to the first failure

## Running MCTS

`run_MCTS(environment, model, disturbance_dist, results_path, threshold, iterations=100, hyperparams=None, percent=True, seed=None, stop_at_first_failure=False, max_env_steps=None, save_tree=True, save_failure_files=True)`

The search runs for `iterations` iterations. It ends early if the tree is exhausted, if `max_env_steps` is reached, or at the first failure when `stop_at_first_failure=True`. A `seed` makes the tree reproducible.

`hyperparams` takes any subset of the keys below. Keys you leave out use the defaults, which are also available as `veery.mcts.DEFAULT_HYPERPARAMS`. An unknown key raises a `ValueError`.

| Hyperparameter | Meaning | Default |
|---|---|---|
| `c` | Exploration constant (lower confidence bound) | 0.5 |
| `k`, `alpha` | Progressive widening: a node gets a new child while `children ≤ k·N^alpha` | 1, 0.25 |
| `max_children` | Maximum children per node | 3 |
| `lambda` | Weight on the disturbance log-likelihood in the node score | 0.01 |
| `n_rollouts` | Rollouts used to score each new node | 3 |
| `horizon` | Maximum steps per scoring rollout (`None` runs to the end of the episode) | 20 |
| `aggregate` | How the rollouts' robustness is combined into Q: `"mean"` or `"min"` | `"mean"` |

Each new node's score is Q minus λ·log-likelihood of its disturbance. Q combines the robustness (ρ) of `n_rollouts` rollouts of up to `horizon` steps from that node. The search minimizes the score, so it looks for trajectories that are both close to failure and likely. `"mean"` is less noisy than `"min"` when `n_rollouts > 1`.

**Outputs** written to `results_path`:
- `config.json`: the run's settings, including every hyperparameter used
- `cost.json`: env steps, rollouts, wall time, iterations run, tree size, and the steps and time to the first failure
- `tree.pkl`: the full search tree (list of `Node`s), unless `save_tree=False`
- `failures.csv`: failures ranked by the path log-likelihood of their disturbances, unless `save_failure_files=False`
- `failure_sequences.pkl`: the disturbance and action sequence for each failure, unless `save_failure_files=False`

**Plotting** (`veery.viz`): `plot_tree`, `plot_tree_structure`, `plot_rollouts`, `plot_overlapping_rollouts`, `plot_robustness`.

## Examples

- **[`experiments/holos/`](https://github.com/npanczyk/veery/tree/main/experiments/holos)**: Holos-Quad microreactor. Gym environment (`HolosMulti`), point-kinetics model, power profiles, and SB3 training (`python train.py`). Demo in `holos_tutorial.ipynb`. To reproduce the paper's naive sampling vs. MCTS comparison, see [`MC27_RESULTS.md`](experiments/holos/MC27_RESULTS.md).
- **[`experiments/inverted_pendulum/`](https://github.com/npanczyk/veery/tree/main/experiments/inverted_pendulum)**: inverted pendulum with a proportional controller. Demo in `pendulum_tutorial.ipynb`.

Experiments should be run from inside their own folder to properly manage imports.

## Repository layout

```
src/veery/
  fuzzing.py      # disturbance classes
  naive.py        # direct falsification (naive sampling)
  mcts.py         # MCTS, failure ranking and saving
  accessories.py  # check_spec (ψ), robustness (ρ)
  viz.py          # plotting
experiments/      # problem-specific code (not part of the package)
tests/            # pytest suite
```

## Testing

```bash
pytest
```

## References

- M. J. Kochenderfer, S. M. Katz, A. L. Corso, and R. J. Moss, *Algorithms for Validation*. MIT Press, 2026. https://algorithmsbook.com/validation/
- L. Tunkle, K. Abdulraheem, L. Lin, and M. I. Radaideh, "Nuclear microreactor transient and load-following control with deep reinforcement learning," *Energy Conversion and Management: X*, vol. 27, p. 101090, 2025. https://doi.org/10.1016/j.ecmx.2025.101090 (original implementation: https://github.com/aims-umich/microdrum-marl)

If you use veery, please cite it using [`CITATION.cff`](https://github.com/npanczyk/veery/blob/main/CITATION.cff).

## License

MIT
