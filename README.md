# ridesim

A small ride-sharing simulator I built to compare strategies for repositioning idle drivers, including a DQN agent trained with PyTorch.

Drivers and riders live on a 20x20 grid. Each step new ride requests arrive, idle drivers can move one cell, a greedy dispatcher matches waiting riders to the nearest free driver, and riders who wait too long give up. The question is whether moving idle drivers around helps, and whether a learned policy does it better than a hand-written one.

![policy comparison](results/plots/policy_comparison.png)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Quick comparison of the baseline policies on one scenario:

```bash
python -m ridesim --scenario hotspot
```

## How it works

**Simulation** (`src/ridesim/env.py`). Each tick runs in a fixed order: arrivals, idle-driver moves, trip progress, abandonment, dispatch. Travel time is Manhattan distance. Each rider gets a random patience between 5 and 12 steps.

**Demand scenarios** (`demand.py`, `scenarios.py`)

| scenario | what changes |
|---|---|
| `uniform` | pickups spread evenly over the grid |
| `hotspot` | pickups clustered around one point (gaussian, σ=3) |
| `rush_hour` | uniform locations, but the arrival rate peaks 4x mid-episode |
| `regime_switch` | the hotspot jumps between three locations every 150 steps |

**Repositioning policies** (`baselines.py`, `agent/`)

- `none`: idle drivers stay where they dropped off their last passenger
- `random`: a random move each step
- `heuristic`: keeps an exponentially decaying heatmap of recent requests and walks drivers towards its peak
- `dqn`: a single Q-network shared by every idle driver. Each driver sees its position, the waiting-rider counts in its 3x3 neighbourhood, a few global stats and a vector pointing at the busiest cell. Reward is `-0.01·waiting − 3.5·abandoned + 1.0·completed` per step.

The environment wrapper (`rl_env.py`) follows the gymnasium `reset`/`step` signature, but observations are a dict of `{driver_id: obs}` because the number of idle drivers changes every step.

## Results

Mean abandonment rate over 3 seeds, 15 drivers, 500 steps (lower is better):

| scenario | none | random | heuristic | DQN |
|---|---|---|---|---|
| uniform | 26.4% | 26.4% | 27.3% | 27.8% |
| hotspot | 27.8% | 28.5% | **24.7%** | 29.4% |
| rush hour | 54.1% | 54.6% | 54.2% | 54.6% |
| regime switch | 29.1% | 28.5% | **26.5%** | 29.7% |

The heuristic was the best policy on the two scenarios where demand is concentrated, cutting abandonment by about 11% relative to doing nothing on `hotspot`. On uniform demand, repositioning doesn't help, which makes sense since there's nowhere better to be.

The DQN never beat the heuristic, and it didn't really learn. Episode reward drifts slightly *down* over training as epsilon decays (`results/plots/training_curves.png`), so the greedy policy ends up a bit worse than the mostly-random early episodes. My best guesses at why:

- Credit assignment. The reward is global, so one driver's move gets the same reward as every other driver's that step, which is a noisy signal for any single action.
- A driver's next observation only exists if it's still idle next step. When it gets dispatched I store a zero vector as the next state, which isn't really correct.
- Rush hour is mostly a capacity problem (15 drivers can't keep up with the peak), so no repositioning strategy changes much.

If I came back to this I'd try per-driver rewards (e.g. reward a driver when it picks someone up), proper multi-agent transitions, and longer training.

## Reproducing

```bash
python experiments/sweep.py                    # none/random/heuristic baselines -> results/baseline_sweep.csv
python experiments/train_dqn.py --scenario hotspot --seed 42   # repeat per scenario/seed
python experiments/evaluate.py                 # DQN vs heuristic -> results/all_scenarios.csv
python experiments/plot_results.py             # everything in results/plots/
```

The trained models (`results/dqn_*.pt`) and training logs are included, so the evaluation and plots can be rerun without retraining.

## Layout

```
src/ridesim/
  entities.py      Driver / Rider dataclasses
  demand.py        rider arrival process
  scenarios.py     the four demand settings
  dispatch.py      greedy nearest-driver matching
  env.py           core simulation loop
  baselines.py     none / random / heuristic policies
  rl_env.py        RL wrapper and observation builder
  agent/           DQN, Q-network, replay buffer
  metrics.py       wait time, abandonment, utilisation
  viz.py           plotting
experiments/       training, evaluation and plotting scripts
results/           csvs, trained models, plots
tests/
```
