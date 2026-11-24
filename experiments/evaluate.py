"""Evaluate the trained DQN models against the heuristic baseline.

Expects models at results/dqn_<scenario>_s<seed>.pt (as written by train_dqn.py).
"""

import argparse
from pathlib import Path

from run_one import run_baseline, run_dqn_eval
from ridesim.scenarios import SCENARIOS

SEEDS = [42, 123, 456]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--csv", default="results/all_scenarios.csv")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    for scenario in SCENARIOS:
        for seed in args.seeds:
            model = results_dir / f"dqn_{scenario}_s{seed}.pt"
            if not model.exists():
                print(f"skipping {scenario}/seed={seed}: {model} not found")
                continue
            run_dqn_eval(str(model), scenario, seed, csv_path=args.csv)
            run_baseline("heuristic", scenario, seed, csv_path=args.csv)


if __name__ == "__main__":
    main()
