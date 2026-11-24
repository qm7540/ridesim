"""Plotting for training logs and evaluation results (see experiments/plot_results.py)."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# keep policy colours consistent across every figure
COLORS = {
    "none": "#9e9e9e",
    "random": "#ff9800",
    "heuristic": "#1976d2",
    "dqn": "#e53935",
}

SCENARIOS = ["hotspot", "regime_switch", "uniform", "rush_hour"]
SCENARIO_LABELS = {
    "hotspot": "Hotspot",
    "regime_switch": "Regime Switch",
    "uniform": "Uniform",
    "rush_hour": "Rush Hour",
}
POLICIES = ["none", "random", "heuristic", "dqn"]
SEEDS = ["42", "123", "456"]

METRIC_LABELS = {
    "abandonment_rate": "Abandonment Rate",
    "mean_wait": "Mean Wait Time (steps)",
    "p95_wait": "95th Pct Wait Time (steps)",
    "completed": "Completed Trips",
}

def _label(policy):
    return "DQN" if policy == "dqn" else policy.capitalize()


PERCENT = plt.FuncFormatter(lambda v, _: f"{v:.0%}")


def _load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def _mean(rows, metric):
    return float(np.mean([float(r[metric]) for r in rows]))


def _present(rows, wanted):
    """Filter `wanted` policies down to the ones that actually appear in the data."""
    have = {r["policy"] for r in rows}
    return [p for p in wanted if p in have]


def _save(fig, output_dir, name):
    out = Path(output_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_training_curves(results_dir="results", output_dir="results/plots", window=20):
    """Reward per episode for each scenario: raw seeds faded, smoothed seed-mean on top."""
    results_dir = Path(results_dir)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for ax, scen in zip(axes.flatten(), SCENARIOS):
        all_rewards = []
        for seed in SEEDS:
            fpath = results_dir / f"train_{scen}_s{seed}.csv"
            if not fpath.exists():
                continue
            rows = _load_csv(fpath)
            rewards = [float(r["reward"]) for r in rows]
            ax.plot([int(r["episode"]) for r in rows], rewards,
                    alpha=0.2, color=COLORS["dqn"], linewidth=0.8)
            all_rewards.append(rewards)

        if all_rewards:
            min_len = min(len(r) for r in all_rewards)
            mean_rew = np.array([r[:min_len] for r in all_rewards]).mean(axis=0)
            if len(mean_rew) >= window:
                smoothed = np.convolve(mean_rew, np.ones(window) / window, mode="valid")
                ax.plot(range(window - 1, min_len), smoothed, color=COLORS["dqn"],
                        linewidth=2.0, label=f"mean (smoothed {window}ep)")
                ax.legend(fontsize=8)

        ax.set_title(SCENARIO_LABELS[scen], fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.grid(True, alpha=0.25)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")

    fig.suptitle("DQN Training Reward — All Scenarios (3 seeds)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "training_curves.png")


def plot_policy_comparison(csv_path, output_dir="results/plots"):
    """Grouped bars for abandonment, mean wait and completed trips (mean ± std over seeds)."""
    rows = _load_csv(csv_path)
    grouped = _group(rows, "scenario", "policy")
    policies = _present(rows, POLICIES)
    metrics = ["abandonment_rate", "mean_wait", "completed"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(SCENARIOS))
    bar_w = 0.75 / len(policies)

    for ax, metric in zip(axes, metrics):
        for i, pol in enumerate(policies):
            vals, errs = [], []
            for scen in SCENARIOS:
                data = [float(r[metric]) for r in grouped.get((scen, pol), [])]
                vals.append(np.mean(data) if data else 0.0)
                errs.append(np.std(data) if data else 0.0)

            offset = (i - len(policies) / 2 + 0.5) * bar_w
            ax.bar(x + offset, vals, bar_w, yerr=errs, capsize=3, label=_label(pol),
                   color=COLORS.get(pol, "#aaa"), alpha=0.85, error_kw={"elinewidth": 1.2})

        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS], fontsize=9)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=10)
        ax.set_title(METRIC_LABELS[metric], fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        if metric == "abandonment_rate":
            ax.yaxis.set_major_formatter(PERCENT)

    fig.suptitle("Policy Comparison Across Scenarios (mean ± std over 3 seeds)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "policy_comparison.png")


def plot_head_to_head(csv_path, output_dir="results/plots", metric="abandonment_rate"):
    """Scatter of heuristic vs DQN for each (scenario, seed). Below the diagonal = DQN wins."""
    rows = _load_csv(csv_path)
    by_policy = {
        pol: {(r["scenario"], r["seed"]): float(r[metric]) for r in rows if r["policy"] == pol}
        for pol in ("heuristic", "dqn")
    }
    heur, dqn = by_policy["heuristic"], by_policy["dqn"]
    scenario_colors = ["#e53935", "#7b1fa2", "#1565c0", "#2e7d32"]

    fig, ax = plt.subplots(figsize=(7, 6))
    all_vals = []
    for scen, col in zip(SCENARIOS, scenario_colors):
        keys = [(scen, s) for s in SEEDS if (scen, s) in heur and (scen, s) in dqn]
        hx = [heur[k] for k in keys]
        dy = [dqn[k] for k in keys]
        all_vals += hx + dy
        ax.scatter(hx, dy, color=col, s=80, zorder=3, label=SCENARIO_LABELS[scen])

    if all_vals:
        lo, hi = min(all_vals) * 0.97, max(all_vals) * 1.03
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, alpha=0.5, zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    for xy, text in (((0.27, 0.73), "DQN worse"), ((0.73, 0.27), "DQN better")):
        ax.text(*xy, text, transform=ax.transAxes, fontsize=9, alpha=0.45,
                ha="center", va="center", style="italic")

    ax.set_xlabel("Heuristic " + METRIC_LABELS[metric], fontsize=10)
    ax.set_ylabel("DQN " + METRIC_LABELS[metric], fontsize=10)
    ax.set_title("Heuristic vs DQN — per seed per scenario\n(below diagonal = DQN wins)",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.2)
    if metric == "abandonment_rate":
        ax.xaxis.set_major_formatter(PERCENT)
        ax.yaxis.set_major_formatter(PERCENT)

    fig.tight_layout()
    _save(fig, output_dir, f"head_to_head_{metric}.png")


def plot_abandonment_heatmap(csv_path, output_dir="results/plots"):
    """Scenario x policy grid of mean abandonment rate."""
    rows = _load_csv(csv_path)
    grouped = _group(rows, "scenario", "policy")
    policies = _present(rows, POLICIES)

    data = np.zeros((len(SCENARIOS), len(policies)))
    for i, scen in enumerate(SCENARIOS):
        for j, pol in enumerate(policies):
            if grouped.get((scen, pol)):
                data[i, j] = _mean(grouped[(scen, pol)], "abandonment_rate")

    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(data, cmap="RdYlGn_r", aspect="auto",
                   vmin=data.min() * 0.95, vmax=data.max() * 1.02)

    ax.set_xticks(range(len(policies)))
    ax.set_xticklabels([_label(p) for p in policies], fontsize=10)
    ax.set_yticks(range(len(SCENARIOS)))
    ax.set_yticklabels([SCENARIO_LABELS[s] for s in SCENARIOS], fontsize=10)

    for i in range(len(SCENARIOS)):
        for j in range(len(policies)):
            ax.text(j, i, f"{data[i, j]:.1%}", ha="center", va="center", fontsize=9,
                    fontweight="bold", color="white" if data[i, j] > data.mean() else "black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Abandonment Rate", fontsize=9)
    cbar.ax.yaxis.set_major_formatter(PERCENT)

    ax.set_title("Abandonment Rate — Scenario × Policy (avg over 3 seeds)",
                 fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    _save(fig, output_dir, "abandonment_heatmap.png")


def plot_seed_variance(csv_path, output_dir="results/plots"):
    """Per-seed abandonment for heuristic vs DQN, to show how consistent the results are."""
    rows = _load_csv(csv_path)
    policies = _present(rows, ["heuristic", "dqn"])
    lookup = {(r["scenario"], r["policy"], r["seed"]): float(r["abandonment_rate"]) for r in rows}
    seed_markers = {"42": "o", "123": "s", "456": "^"}
    seed_offsets = {"42": -0.12, "123": 0.0, "456": 0.12}  # jitter so markers don't overlap

    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(13, 5), sharey=True)
    for ax, scen in zip(axes, SCENARIOS):
        for xi, pol in enumerate(policies):
            seed_vals = []
            for seed in SEEDS:
                val = lookup.get((scen, pol, seed))
                if val is None:
                    continue
                seed_vals.append(val)
                ax.scatter(xi + seed_offsets[seed], val, color=COLORS.get(pol, "#aaa"),
                           marker=seed_markers[seed], s=70, zorder=3, alpha=0.9)
            if seed_vals:
                ax.hlines(np.mean(seed_vals), xi - 0.22, xi + 0.22,
                          colors=COLORS.get(pol, "#aaa"), linewidth=2.5, zorder=4)

        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels([_label(p) for p in policies], fontsize=9)
        ax.set_title(SCENARIO_LABELS[scen], fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_xlim(-0.5, len(policies) - 0.5)

    axes[0].set_ylabel("Abandonment Rate", fontsize=10)
    axes[0].yaxis.set_major_formatter(PERCENT)

    seed_handles = [
        plt.Line2D([0], [0], marker=seed_markers[s], color="#555", linestyle="None",
                   markersize=7, label=f"Seed {s}")
        for s in SEEDS
    ]
    fig.legend(handles=seed_handles, title="Seed", fontsize=8, title_fontsize=8,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Abandonment Rate per Seed — Heuristic vs DQN\n(marker = seed, bar = mean)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "seed_variance.png")


def plot_repositioning_benefit(csv_path, output_dir="results/plots"):
    """% reduction in abandonment rate relative to the no-repositioning baseline."""
    rows = _load_csv(csv_path)
    grouped = _group(rows, "scenario", "policy")
    policies = _present(rows, ["random", "heuristic", "dqn"])

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(SCENARIOS))
    bar_w = 0.7 / len(policies)

    for i, pol in enumerate(policies):
        gains = []
        for scen in SCENARIOS:
            none_rows, pol_rows = grouped.get((scen, "none")), grouped.get((scen, pol))
            if none_rows and pol_rows:
                base = _mean(none_rows, "abandonment_rate")
                gains.append((base - _mean(pol_rows, "abandonment_rate")) / base * 100)
            else:
                gains.append(0.0)

        offset = (i - len(policies) / 2 + 0.5) * bar_w
        ax.bar(x + offset, gains, bar_w, label=_label(pol),
               color=COLORS.get(pol, "#aaa"), alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS], fontsize=10)
    ax.set_ylabel("Abandonment Reduction vs No-Reposition (%)", fontsize=10)
    ax.set_title("Repositioning Benefit — % Reduction in Abandonment Rate\n(higher = better)",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, output_dir, "repositioning_benefit.png")


def plot_metric_comparison(csv_path, metric, output_dir="results/plots"):
    """Single-metric grouped bar chart across scenarios."""
    rows = _load_csv(csv_path)
    grouped = _group(rows, "scenario", "policy")
    policies = _present(rows, POLICIES)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(SCENARIOS))
    bar_w = 0.75 / len(policies)
    for i, pol in enumerate(policies):
        vals = [_mean(grouped[(s, pol)], metric) if grouped.get((s, pol)) else 0.0 for s in SCENARIOS]
        offset = (i - len(policies) / 2 + 0.5) * bar_w
        ax.bar(x + offset, vals, bar_w, label=_label(pol), color=COLORS.get(pol, "#aaa"), alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS], fontsize=10)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=10)
    ax.set_title(METRIC_LABELS[metric] + " by Scenario", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    if metric == "abandonment_rate":
        ax.yaxis.set_major_formatter(PERCENT)
    fig.tight_layout()
    _save(fig, output_dir, f"compare_{metric}.png")


def merge_results(results_dir="results"):
    """Combine the none/random rows of the baseline sweep with the heuristic/DQN eval results."""
    results_dir = Path(results_dir)
    sweep = results_dir / "baseline_sweep.csv"
    evals = results_dir / "all_scenarios.csv"
    merged = results_dir / "full_results.csv"

    rows = [r for r in _load_csv(sweep) if r["policy"] in ("none", "random")]
    rows += _load_csv(evals)
    with merged.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {merged}")
    return merged


def make_all_plots(results_dir="results", output_dir="results/plots"):
    results_dir = Path(results_dir)
    evals = results_dir / "all_scenarios.csv"

    if (results_dir / "baseline_sweep.csv").exists() and evals.exists():
        full_csv = merge_results(results_dir)
    else:
        full_csv = evals

    plot_training_curves(results_dir, output_dir)
    plot_policy_comparison(full_csv, output_dir)
    plot_head_to_head(evals, output_dir)
    plot_abandonment_heatmap(full_csv, output_dir)
    plot_seed_variance(evals, output_dir)
    plot_repositioning_benefit(full_csv, output_dir)
    for metric in ("abandonment_rate", "mean_wait", "p95_wait"):
        plot_metric_comparison(full_csv, metric, output_dir)

    print(f"\ndone, {len(list(Path(output_dir).glob('*.png')))} plots in {output_dir}/")
