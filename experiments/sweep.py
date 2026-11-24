"""Run every baseline policy over every scenario and seed."""

import argparse

from run_one import run_baseline
from ridesim.scenarios import SCENARIOS

POLICIES = ["none", "random", "heuristic"]
SEEDS = [42, 123, 456]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/baseline_sweep.csv")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--policies", nargs="+", default=POLICIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    total = len(args.scenarios) * len(args.policies) * len(args.seeds)
    run = 0
    for scenario in args.scenarios:
        for policy in args.policies:
            for seed in args.seeds:
                run += 1
                print(f"run {run}/{total}: ", end="")
                run_baseline(policy, scenario, seed, max_steps=args.max_steps, csv_path=args.csv)

    print(f"\nresults written to {args.csv}")


if __name__ == "__main__":
    main()
