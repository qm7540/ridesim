from abc import ABC, abstractmethod

import numpy as np

from .entities import DriverStatus, RiderStatus

STAY, NORTH, SOUTH, EAST, WEST = range(5)


class BasePolicy(ABC):
    """Repositioning policy: returns {driver_id: action} for idle drivers."""

    @abstractmethod
    def get_actions(self, drivers, riders, grid_w, grid_h):
        ...


class NoReposition(BasePolicy):
    """Idle drivers stay where they dropped off their last rider."""

    def get_actions(self, drivers, riders, grid_w, grid_h):
        return {d.id: STAY for d in drivers if d.status == DriverStatus.IDLE}


class RandomReposition(BasePolicy):
    """Each idle driver takes a uniformly random move every step."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def get_actions(self, drivers, riders, grid_w, grid_h):
        return {
            d.id: int(self.rng.integers(0, 5))
            for d in drivers if d.status == DriverStatus.IDLE
        }


class HeuristicReposition(BasePolicy):
    """Sends idle drivers towards wherever demand has been highest recently.

    Uses an exponentially decaying heatmap of pickup requests so it doesn't
    just chase the most recent rider.
    """

    def __init__(self, grid_w=20, grid_h=20, decay=0.95):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.decay = decay
        self.heatmap = np.zeros((grid_w, grid_h), dtype=np.float32)

    def _refresh_heatmap(self, riders):
        self.heatmap *= self.decay
        for r in riders:
            # count assigned riders too - the demand was there even if it's been served
            if r.status in (RiderStatus.WAITING, RiderStatus.ASSIGNED):
                cx = int(np.clip(r.pickup_x, 0, self.grid_w - 1))
                cy = int(np.clip(r.pickup_y, 0, self.grid_h - 1))
                self.heatmap[cx, cy] += 1.0

    def get_actions(self, drivers, riders, grid_w, grid_h):
        self._refresh_heatmap(riders)
        idle = [d for d in drivers if d.status == DriverStatus.IDLE]

        if self.heatmap.max() < 1e-6:
            return {d.id: STAY for d in idle}

        tx, ty = np.unravel_index(int(np.argmax(self.heatmap)), self.heatmap.shape)
        return {d.id: self._step_towards(int(d.x), int(d.y), tx, ty) for d in idle}

    @staticmethod
    def _step_towards(x, y, tx, ty):
        # move along whichever axis has further to go
        dx, dy = tx - x, ty - y
        if abs(dx) >= abs(dy):
            return EAST if dx > 0 else WEST if dx < 0 else STAY
        return NORTH if dy > 0 else SOUTH
