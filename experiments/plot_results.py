"""Regenerate every figure in results/plots from the csvs in results/."""

import argparse

from ridesim.viz import make_all_plots

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="results/plots")
    args = parser.parse_args()
    make_all_plots(args.results_dir, args.output_dir)
