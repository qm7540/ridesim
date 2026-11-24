from dataclasses import dataclass, field

import numpy as np

from .entities import Rider

DEMAND_MODES = ("uniform", "hotspot", "rush_hour", "regime_switch")


@dataclass
class DemandGenerator:
    """Poisson rider arrivals. `mode` controls the spatial/temporal pattern."""

    arrival_rate: float
    width: int
    height: int
    max_wait_range: tuple[int, int]
    mode: str = "uniform"

    # hotspot: pickups drawn from a gaussian around one point
    hotspot_center: tuple[float, float] | None = None
    hotspot_std: float = 3.0

    # rush hour: arrival rate follows a bell curve peaking at rush_peak_step
    rush_peak_multiplier: float = 3.0
    rush_peak_step: int = 250
    rush_width: float = 100.0

    # regime switch: the hotspot jumps between these centres every regime_interval steps
    regime_centers: list[tuple[float, float]] = field(default_factory=list)
    regime_interval: int = 200

    def __post_init__(self) -> None:
        if self.mode not in DEMAND_MODES:
            raise ValueError(f"unknown demand mode {self.mode!r}, expected one of {DEMAND_MODES}")
        if self.arrival_rate < 0:
            raise ValueError("arrival_rate can't be negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("grid dimensions must be positive")
        min_wait, max_wait = self.max_wait_range
        if min_wait <= 0 or max_wait < min_wait:
            raise ValueError("invalid max_wait_range")

        if self.hotspot_center is None:
            self.hotspot_center = (self.width / 2, self.height / 2)
        if not self.regime_centers:
            # default: three corners of the grid
            self.regime_centers = [
                (self.width * 0.25, self.height * 0.25),
                (self.width * 0.75, self.height * 0.25),
                (self.width * 0.75, self.height * 0.75),
            ]

        self.rng = np.random.default_rng()

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def _rate_at(self, tick):
        if self.mode == "rush_hour":
            dist = (tick - self.rush_peak_step) ** 2 / (2 * self.rush_width ** 2)
            multiplier = 1.0 + (self.rush_peak_multiplier - 1.0) * np.exp(-dist)
            return self.arrival_rate * multiplier
        return self.arrival_rate

    def _uniform_cell(self):
        return float(self.rng.integers(0, self.width)), float(self.rng.integers(0, self.height))

    def _gaussian_cell(self, center):
        cx, cy = center
        px = self.rng.normal(cx, self.hotspot_std)
        py = self.rng.normal(cy, self.hotspot_std)
        # round first, then clip, so the edges don't get over-weighted
        px = float(np.clip(round(px), 0, self.width - 1))
        py = float(np.clip(round(py), 0, self.height - 1))
        return px, py

    def _sample_location(self, tick):
        if self.mode == "hotspot":
            return self._gaussian_cell(self.hotspot_center)
        if self.mode == "regime_switch":
            regime_idx = (tick // self.regime_interval) % len(self.regime_centers)
            return self._gaussian_cell(self.regime_centers[regime_idx])
        # uniform and rush_hour are spatially uniform, rush hour only changes the rate
        return self._uniform_cell()

    def generate(self, tick, start_id):
        n = int(self.rng.poisson(self._rate_at(tick)))
        min_wait, max_wait = self.max_wait_range

        riders = []
        for offset in range(n):
            pickup_x, pickup_y = self._sample_location(tick)
            dropoff_x, dropoff_y = self._uniform_cell()
            patience = int(self.rng.integers(min_wait, max_wait + 1))
            riders.append(Rider(
                id=start_id + offset,
                pickup_x=pickup_x, pickup_y=pickup_y,
                dropoff_x=dropoff_x, dropoff_y=dropoff_y,
                request_time=tick, wait_time=0, max_wait=patience,
            ))
        return riders
