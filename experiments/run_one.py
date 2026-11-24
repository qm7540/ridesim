"""Run a single evaluation episode for one policy / scenario / seed.

    python experiments/run_one.py --policy heuristic --scenario hotspot --seed 42
    python experiments/run_one.py --policy dqn --scenario hotspot --model results/dqn_hotspot_s42.pt
"""

import argparse
import sys

import numpy as np

from ridesim.agent import DQNAgent
from ridesim.baselines import HeuristicReposition, NoReposition, RandomReposition
from ridesim.entities import Driver
from ridesim.env import RideShareSim
from ridesim.metrics import MetricsTracker, save_run_summary_csv
from ridesim.rl_env import RideShareEnv
from ridesim.scenarios import SCENARIOS, make_demand

GRID_SIZE = 20
NUM_DRIVERS = 15
MAX_STEPS = 500


def make_policy(name, seed, grid_size=GRID_SIZE):
    if name == "none":
        return NoReposition()
    if name == "random":
        return RandomReposition(seed=seed)
    if name == "heuristic":
        return HeuristicReposition(grid_w=grid_size, grid_h=grid_size)
    raise ValueError(f"unknown policy {name!r}")


def run_baseline(policy_name, scenario, seed, grid_size=GRID_SIZE, num_drivers=NUM_DRIVERS,
                 max_steps=MAX_STEPS, csv_path=None):
    """Run one episode with a hand-written policy and return its metrics."""
    rng = np.random.default_rng(seed)
    drivers = [Driver(id=i, x=float(rng.integers(0, grid_size)), y=float(rng.integers(0, grid_size)))
               for i in range(num_drivers)]

    sim = RideShareSim(drivers=drivers, demand_generator=make_demand(scenario, grid_size, max_steps),
                       grid_width=grid_size, grid_height=grid_size)
    sim.reset(seed=seed)
    policy = make_policy(policy_name, seed, grid_size)

    tracker = MetricsTracker()
    tracker.reset(sim.drivers)
    for _ in range(max_steps):
        actions = policy.get_actions(sim.drivers, sim.riders, grid_size, grid_size)
        sim.step(idle_actions=actions)
        tracker.on_tick(sim.drivers, sim.riders)

    summary = tracker.summary()
    _report(scenario, policy_name, seed, summary, csv_path)
    return summary


def run_dqn_eval(model_path, scenario, seed, grid_size=GRID_SIZE, num_drivers=NUM_DRIVERS,
                 max_steps=MAX_STEPS, csv_path=None):
    """Load a trained model and run one greedy (no exploration) episode."""
    env = RideShareEnv(num_drivers=num_drivers, grid_size=grid_size, max_steps=max_steps,
                       demand_generator=make_demand(scenario, grid_size, max_steps))
    agent = DQNAgent(obs_dim=env.obs_dim)
    agent.load(model_path)

    obs_dict, _ = env.reset(seed=seed)
    tracker = MetricsTracker()
    tracker.reset(env.sim.drivers)

    total_reward = 0.0
    done = False
    while not done:
        actions = {did: agent.select_action(obs, training=False) for did, obs in obs_dict.items()}
        obs_dict, reward, done, _, _ = env.step(actions)
        total_reward += reward
        tracker.on_tick(env.sim.drivers, env.sim.riders)

    summary = tracker.summary()
    summary["total_reward"] = total_reward
    _report(scenario, "dqn", seed, summary, csv_path)
    return summary


def _report(scenario, policy, seed, summary, csv_path):
    print(f"[{scenario}/{policy}/seed={seed}] "
          f"abandon={summary['abandonment_rate']:.1%}  mean_wait={summary['mean_wait']:.2f}  "
          f"completed={summary['completed']}")
    if csv_path:
        save_run_summary_csv(csv_path, scenario=scenario, policy=policy, seed=seed, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="none", choices=["none", "random", "heuristic", "dqn"])
    parser.add_argument("--scenario", default="uniform", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default=None, help="append the result to this csv")
    parser.add_argument("--model", default=None, help="path to a trained .pt file (for --policy dqn)")
    args = parser.parse_args()

    if args.policy == "dqn":
        if not args.model:
            sys.exit("--model is required for --policy dqn")
        run_dqn_eval(args.model, args.scenario, args.seed, csv_path=args.csv)
    else:
        run_baseline(args.policy, args.scenario, args.seed, csv_path=args.csv)
