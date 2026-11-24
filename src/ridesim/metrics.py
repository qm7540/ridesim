import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .entities import DriverStatus, RiderStatus

CSV_FIELDS = ["scenario", "policy", "seed", "mean_wait", "p95_wait",
              "abandonment_rate", "utilisation", "completed"]


@dataclass
class MetricsTracker:
    completed_wait_times: list[int] = field(default_factory=list)
    abandoned_wait_times: list[int] = field(default_factory=list)
    driver_busy_ticks: dict[int, int] = field(default_factory=dict)
    ticks: int = 0
    _done_ids: set[int] = field(default_factory=set)

    def reset(self, drivers=None):
        self.completed_wait_times.clear()
        self.abandoned_wait_times.clear()
        self.driver_busy_ticks.clear()
        self._done_ids.clear()
        self.ticks = 0

        for driver in drivers or []:
            self.driver_busy_ticks[driver.id] = 0

    def on_tick(self, drivers, riders):
        self.ticks += 1
        for driver in drivers:
            self.driver_busy_ticks.setdefault(driver.id, 0)
            if driver.status != DriverStatus.IDLE:
                self.driver_busy_ticks[driver.id] += 1

        # record each rider once, the first tick they reach a terminal state
        for rider in riders:
            if rider.id in self._done_ids:
                continue
            if rider.status == RiderStatus.COMPLETED:
                self.completed_wait_times.append(rider.wait_time)
                self._done_ids.add(rider.id)
            elif rider.status == RiderStatus.ABANDONED:
                self.abandoned_wait_times.append(rider.wait_time)
                self._done_ids.add(rider.id)

    def summary(self):
        n_done = len(self.completed_wait_times)
        n_abandoned = len(self.abandoned_wait_times)
        n_total = n_done + n_abandoned
        waits = self.completed_wait_times + self.abandoned_wait_times
        n_drivers = len(self.driver_busy_ticks)

        if self.ticks > 0 and n_drivers > 0:
            utilisation = sum(self.driver_busy_ticks.values()) / (self.ticks * n_drivers)
        else:
            utilisation = 0.0

        return {
            "mean_wait": float(np.mean(waits)) if waits else 0.0,
            "p95_wait": float(np.percentile(waits, 95)) if waits else 0.0,
            "abandonment_rate": n_abandoned / n_total if n_total else 0.0,
            "utilisation": float(utilisation),
            "throughput": n_done / self.ticks if self.ticks else 0.0,
            "completed": n_done,
            "abandoned": n_abandoned,
        }


def save_run_summary_csv(csv_path, scenario, policy, seed, summary):
    """Append one run's summary as a row, writing the header if the file is new."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {"scenario": scenario, "policy": policy, "seed": seed}
    for key in CSV_FIELDS[3:]:
        row[key] = summary.get(key, 0)

    need_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if need_header:
            writer.writeheader()
        writer.writerow(row)
