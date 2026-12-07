# Reproducing the likelihood-by-budget study

This study compares naive sampling (direct falsification) with tuned MCTS on the Holos-Quad microreactor. Each method searches for the full env step budget on 20 held-out seeds (100–119). For every budget B up to that limit, the study records the best failure log-likelihood per step found within B env steps.

The study has two power-only disturbance cases:

| Study | Disturbance | `sigma_p` | Threshold | Budget |
|---|---|---|---|---|
| `drift` | drifting bias on the power sensor | 0.0006 | 5% | 250,000 env steps |
| `white` | white noise on the power sensor | 0.005 | 5% | 250,000 env steps |

The pipeline has four stages. The outputs of the first two are archived on Zenodo, so you only need to run the last two:

```
train.py                      ──►  models/pkefix__seed0/            (on Zenodo)
tune_mcts.py                  ──►  results/tuning/.../candidates.json  (on Zenodo)
likelihood_by_budget.py       ──►  results/likelihood_by_budget/    (you run this)
plot_likelihood_by_budget.py  ──►  results/likelihood_by_budget/figures/
```

The data is archived at **https://doi.org/10.5281/zenodo.24950670** and contains:

- `models/pkefix__seed0/`: the trained PPO controller
- `results/tuning/`: the MCTS hyperparameter tuning results. These include `candidates.json`, the hyperparameters evaluated in this study.
- `reference/likelihood_by_budget/`: our outputs and figures, to compare against

## 1. Set up

You need conda, about 2 GB of disk, and a multi-core CPU (no GPU required).

```bash
git clone https://github.com/npanczyk/veery.git
cd veery
git checkout v0.1.0
conda env create -f environment.yml   # creates the `veery` env, Python 3.12
conda activate veery
```

Download `holos-mc27-data.tar.gz` from the Zenodo record and unpack it into `experiments/holos`:

```bash
tar -xzf holos-mc27-data.tar.gz -C experiments/holos
```

To check the download, compare its checksum against `SHA256SUMS` on the Zenodo record (`shasum -a 256 holos-mc27-data.tar.gz`).

Run every command below from `experiments/holos`, since the scripts use paths relative to it:

```bash
cd experiments/holos
```

## 2. Run a quick check (about 1 minute)

Run one seed per method with a small budget, writing to a separate folder:

```bash
python -c "import likelihood_by_budget as l; l.main(seeds=(100,), workers=2, max_env_steps=20_000, out_root='results/smoke')"
```

It should print one line per job and then a `first_failure.csv` table for each study. If it fails with a missing file, the tarball was not unpacked into `experiments/holos`.

## 3. Run the study

```bash
python likelihood_by_budget.py
```

This runs 7 methods on 20 seeds each, for 140 single-threaded jobs:

- **drift:** naive sampling and four MCTS candidates
- **white:** naive sampling and one MCTS candidate

Each job took 200–240 s in our run, and at most about 410 s. Expect about 8 CPU-hours in total, or about 40 minutes with the default 16 workers. If your machine has fewer cores, lower `workers` in the defaults of `main()` in `likelihood_by_budget.py`.

Each job is saved as soon as it finishes. If the run is interrupted, rerun the same command: it skips completed jobs.

Results go to `results/likelihood_by_budget/<study>/`:

| File | Contents |
|---|---|
| `<method>/seed_<s>/failures.csv`, `run.json` | Every failure one run found, with the env steps it took to find it, and the run's cost |
| `<method>/failures.csv`, `runs.csv` | The same, for all seeds of that method |
| `<method>/best_by_budget.csv` | Best log-likelihood per step per seed, on 30 budgets log-spaced from 1,000 steps to the full budget |
| `<method>/best_by_budget_summary.csv` | The same, summarized over seeds |
| `summary.csv` | Every method's summary in one table |
| `first_failure.csv` | Per method: steps to the first failure and the best log-likelihood per step at the full budget |
| `methods.json` | The exact settings and hyperparameters of the run |

## 4. Make the figures

```bash
python plot_likelihood_by_budget.py
```

This writes `tradeoff.png`, `by_budget.png`, `failure_modes.png`, `trajectories.png`, `trees_drift.png`, and `trees_white.png` to `results/likelihood_by_budget/figures/`.

The study saves no trajectories or trees. To draw them, the plotting script reruns the relevant seeds up to the step where each plotted failure was found, so the first run takes several minutes. The rebuilt data is cached in `<study>/trajectories/` and `<study>/trees/`, which makes later runs fast. If you rerun the study with different settings, delete those folders first.

The figures use Times New Roman if it is installed and fall back to DejaVu Serif otherwise.

## 5. Compare with our results

Every run is seeded and every job is single-threaded, so the results are deterministic on a given platform. Our reference results were produced on Linux.

- **On Linux,** your files should match ours exactly.
- **On another platform, such as macOS,** floating-point results differ slightly. Over a long MCTS run, this can flip a near-tie late in the search, so later failures can differ. In our check on macOS, 7 of 8 runs matched exactly. In the eighth, drift `fastest_trial_62` seed 100, the first ~204k of 250k steps matched exactly. That run's first failure and best log-likelihood per step were identical, and it found 9,415 failures to our 9,399. Summary numbers should agree closely, though not always to the last digit.

To compare:

```bash
diff results/likelihood_by_budget/drift/first_failure.csv reference/likelihood_by_budget/drift/first_failure.csv
diff results/likelihood_by_budget/white/first_failure.csv reference/likelihood_by_budget/white/first_failure.csv
```

For reference, these are our means over seeds 100–119:

**drift**

| Method | Seeds with a failure | Mean steps to first failure | Mean best LL/step (full budget) |
|---|---|---|---|
| naive | 100% | 51,552 | 6.04 |
| fastest_trial_62 | 100% | 6,986 | 6.10 |
| spread_1_trial_115 | 100% | 9,869 | 6.17 |
| knee_trial_131 | 100% | 23,064 | 6.24 |
| spread_2_trial_121 | 100% | 23,949 | 6.26 |

**white**

| Method | Seeds with a failure | Mean steps to first failure | Mean best LL/step (full budget) |
|---|---|---|---|
| naive | 95% | 61,017 | 3.89 |
| fastest_trial_85 | 35% | 148,465 | 3.67 |

The `wall_time_s` columns in `runs.csv` will differ, since they depend on your hardware.

You can also check consistency with tuning. On a given seed, the search is identical up to its first failure. So on the tuning seeds 0–4, naive sampling's first failures should match `results/tuning/power_<study>_per_step/naive_reference.csv`. To check this, run:

```bash
python -c "import likelihood_by_budget as l; l.main(seeds=(0, 1, 2, 3, 4), naive_only=True, out_root='results/tuning_check')"
```

When comparing methods, treat them as independent samples, not paired runs. A seed sets only the disturbance stream, so naive sampling and MCTS see unrelated disturbances on the same seed.

## Optional: regenerate the model and tuning results

You don't need this step to reproduce the study. Retraining the controller is not bit-reproducible across machines, so if you regenerate these inputs, your numbers will differ from ours.

1. **Train the controller:** run `python train.py`. It trains `pkefix_` models on seeds 0, 14, and 37 for 5M timesteps each. Only seed 0 (`pkefix__seed0`) is used here. With a new model, recalibrate the thresholds and `sigma_p` values in `tune_mcts.py` (see the comments above `THRESHOLD` and `STUDIES`).
2. **Tune MCTS:** run one Optuna study per disturbance case, each with 150 trials on seeds 0–4. A study can be resumed if interrupted.
   ```bash
   python -c "import tune_mcts; tune_mcts.main(study_key='drift', workers=4)"
   python -c "import tune_mcts; tune_mcts.main(study_key='white', workers=4)"
   ```
3. **Update the candidates:** set `EVAL_CANDIDATES` in `likelihood_by_budget.py` to the candidate names in your new `candidates.json` files. The trial numbers depend on the tuning run. We applied two selection rules:
   - **drift:** drop the `most_likely` candidate, which was slower to its first failure than naive sampling's expected ~50k steps.
   - **white:** keep only `fastest`, since no trial found a failure on every tuning seed.
