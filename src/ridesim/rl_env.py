"""RL wrapper around RideShareSim for a shared per-driver policy."""

import numpy as np

from .demand import DemandGenerator
from .entities import Driver, RiderStatus
from .env import RideShareSim

# per-driver observation:
#   x, y | 3x3 local waiting-rider counts | total waiting, total idle, utilisation | direction to demand peak
OBS_DIM = 2 + 9 + 3 + 2


class RideShareEnv:
    """Gymnasium-style reset/step, but not a standard gym env.

    Observations are a dict {driver_id: obs_vector} containing only the
    drivers that are idle this step, so the number of agents varies over
    time. One shared Q-network acts for every idle driver.
    """

    def __init__(
        self,
        num_drivers: int = 15,
        grid_size: int = 20,
        max_steps: int = 500,
        demand_generator: DemandGenerator | None = None,
        alpha: float = 0.01,
        beta: float = 3.5,
        gamma: float = 1.0,
    ):
        self.grid_size = grid_size
        self.num_drivers = num_drivers
        self.max_steps = max_steps
        # reward = -alpha * waiting - beta * abandoned + gamma * completed
        # beta was tuned by hand; abandonments need to hurt a lot or the agent ignores them
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.obs_dim = OBS_DIM

        if demand_generator is None:
            demand_generator = DemandGenerator(
                arrival_rate=0.8, width=grid_size, height=grid_size, max_wait_range=(5, 12),
            )
        self.demand_gen = demand_generator
        self.sim: RideShareSim | None = None
        self._step_count = 0

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        drivers = [
            Driver(id=i, x=float(rng.integers(0, self.grid_size)),
                   y=float(rng.integers(0, self.grid_size)))
            for i in range(self.num_drivers)
        ]
        self.sim = RideShareSim(
            drivers=drivers,
            demand_generator=self.demand_gen,
            grid_width=self.grid_size,
            grid_height=self.grid_size,
        )
        self.sim.reset(seed=seed)
        self._step_count = 0
        return self._get_all_obs(), {}

    def step(self, actions):
        assert self.sim is not None, "call reset() first"

        completed_before = self._count(RiderStatus.COMPLETED)
        abandoned_before = self._count(RiderStatus.ABANDONED)

        self.sim.step(idle_actions=actions)
        self._step_count += 1

        new_completed = self._count(RiderStatus.COMPLETED) - completed_before
        new_abandoned = self._count(RiderStatus.ABANDONED) - abandoned_before
        waiting_now = self.sim.count_waiting()

        reward = (
            -self.alpha * waiting_now
            - self.beta * new_abandoned
            + self.gamma * new_completed
        )
        terminated = self._step_count >= self.max_steps
        info = {
            "waiting": waiting_now,
            "new_completed": new_completed,
            "new_abandoned": new_abandoned,
            "step": self._step_count,
        }
        return self._get_all_obs(), reward, terminated, False, info

    def _count(self, status):
        return sum(1 for r in self.sim.riders if r.status == status)

    def _waiting_grid(self):
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for r in self.sim.riders:
            if r.status == RiderStatus.WAITING:
                cx = int(np.clip(r.pickup_x, 0, self.grid_size - 1))
                cy = int(np.clip(r.pickup_y, 0, self.grid_size - 1))
                grid[cx, cy] += 1
        return grid

    def _make_driver_obs(self, driver, demand_grid, total_waiting, total_idle):
        dx, dy = int(driver.x), int(driver.y)

        # 3x3 neighbourhood demand, cells off the edge of the grid stay zero
        local = np.zeros(9, dtype=np.float32)
        idx = 0
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                nx, ny = dx + ox, dy + oy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    local[idx] = demand_grid[nx, ny]
                idx += 1

        util = (self.num_drivers - total_idle) / max(float(self.num_drivers), 1.0)

        # normalised vector pointing at the cell with the most waiting riders
        if demand_grid.sum() > 1e-6:
            px, py = np.unravel_index(int(np.argmax(demand_grid)), demand_grid.shape)
            dir_x = (px - dx) / float(self.grid_size)
            dir_y = (py - dy) / float(self.grid_size)
        else:
            dir_x = dir_y = 0.0

        return np.array(
            [float(dx), float(dy), *local, total_waiting, total_idle, util, dir_x, dir_y],
            dtype=np.float32,
        )

    def _get_all_obs(self):
        idle = self.sim.get_idle_drivers()
        if not idle:
            return {}

        demand_grid = self._waiting_grid()
        total_waiting = float(self.sim.count_waiting())
        total_idle = float(len(idle))
        return {
            d.id: self._make_driver_obs(d, demand_grid, total_waiting, total_idle)
            for d in idle
        }
