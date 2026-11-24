"""Demand scenarios used for both training and evaluation.

Keeping these in one place means the DQN is always evaluated on exactly the
same demand process it was trained on.
"""

from .demand import DemandGenerator

SCENARIOS = ("uniform", "hotspot", "rush_hour", "regime_switch")
MAX_WAIT_RANGE = (5, 12)


def make_demand(scenario, grid_size=20, max_steps=500):
    common = dict(width=grid_size, height=grid_size, max_wait_range=MAX_WAIT_RANGE)

    if scenario == "uniform":
        return DemandGenerator(arrival_rate=0.8, mode="uniform", **common)
    if scenario == "hotspot":
        return DemandGenerator(arrival_rate=0.8, mode="hotspot",
                               hotspot_center=(grid_size * 0.7, grid_size * 0.7),
                               hotspot_std=3.0, **common)
    if scenario == "rush_hour":
        return DemandGenerator(arrival_rate=0.5, mode="rush_hour",
                               rush_peak_multiplier=4.0,
                               rush_peak_step=max_steps // 2, **common)
    if scenario == "regime_switch":
        return DemandGenerator(arrival_rate=0.8, mode="regime_switch",
                               regime_interval=150, **common)
    raise ValueError(f"unknown scenario {scenario!r}, expected one of {SCENARIOS}")
