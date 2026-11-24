"""`python -m ridesim` runs a quick comparison of the baseline policies on one scenario."""

import argparse

import numpy as np

from .baselines import HeuristicReposition, NoReposition, RandomReposition
from .entities import Driver
from .env import RideShareSim
from .metrics import MetricsTracker
from .scenarios import SCENARIOS, make_demand


def run_episode(policy, scenario, seed, grid_size=20, num_drivers=15, max_steps=500):
    rng = np.random.default_rng(seed)
    drivers = [Driver(id=i, x=float(rng.integers(0, grid_size)), y=float(rng.integers(0, grid_size)))
               for i in range(num_drivers)]
    sim = RideShareSim(drivers=drivers, demand_generator=make_demand(scenario, grid_size, max_steps),
                       grid_width=grid_size, grid_height=grid_size)
    sim.reset(seed=seed)

    tracker = MetricsTracker()
    tracker.reset(sim.drivers)
    for _ in range(max_steps):
        sim.step(idle_actions=policy.get_actions(sim.drivers, sim.riders, grid_size, grid_size))
        tracker.on_tick(sim.drivers, sim.riders)
    return tracker.summary()


def main() -> None:
    parser = argparse.ArgumentParser(prog="ridesim", description=__doc__)
    parser.add_argument("--scenario", default="hotspot", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    policies = {
        "none": NoReposition(),
        "random": RandomReposition(seed=args.seed),
        "heuristic": HeuristicReposition(),
    }
    print(f"scenario={args.scenario} seed={args.seed}\n")
    print(f"{'policy':<10} {'abandon':>8} {'mean wait':>10} {'p95 wait':>9} {'completed':>10}")
    for name, policy in policies.items():
        s = run_episode(policy, args.scenario, args.seed)
        print(f"{name:<10} {s['abandonment_rate']:>8.1%} {s['mean_wait']:>10.2f} "
              f"{s['p95_wait']:>9.1f} {s['completed']:>10}")


if __name__ == "__main__":
    main()
