import copy

from .dispatch import GreedyNearestDispatch, manhattan_distance
from .entities import Driver, DriverStatus, Rider, RiderStatus

# movement deltas: 0=stay, 1=north(+y), 2=south(-y), 3=east(+x), 4=west(-x)
ACTION_DELTAS = {
    0: (0, 0),
    1: (0, 1),
    2: (0, -1),
    3: (1, 0),
    4: (-1, 0),
}


class RideShareSim:
    """Discrete-time simulation of drivers serving riders on a grid.

    Each step: new riders arrive, idle drivers reposition, trips advance,
    impatient riders abandon, and the dispatcher matches idle drivers to
    waiting riders.
    """

    def __init__(self, drivers=None, riders=None, demand_generator=None,
                 dispatch_policy=None, grid_width=20, grid_height=20):
        self._initial_drivers = list(drivers or [])
        self._initial_riders = list(riders or [])

        self.drivers: list[Driver] = []
        self.riders: list[Rider] = []
        self.demand_generator = demand_generator
        self.dispatch_policy = dispatch_policy or GreedyNearestDispatch()
        self.grid_w = grid_width
        self.grid_h = grid_height
        self._next_rider_id = 0
        self.t = 0

        self.reset(seed=None)

    def reset(self, seed=None):
        self.t = 0
        self.drivers = copy.deepcopy(self._initial_drivers)
        self.riders = copy.deepcopy(self._initial_riders)
        self._next_rider_id = max((r.id for r in self.riders), default=-1) + 1

        if self.demand_generator is not None:
            self.demand_generator.reset(seed)

    def apply_idle_actions(self, actions):
        """Move idle drivers according to {driver_id: action}. Missing ids stay put."""
        for driver in self.drivers:
            if driver.status != DriverStatus.IDLE:
                continue
            dx, dy = ACTION_DELTAS.get(actions.get(driver.id, 0), (0, 0))
            driver.x = max(0, min(self.grid_w - 1, driver.x + dx))
            driver.y = max(0, min(self.grid_h - 1, driver.y + dy))

    def step(self, idle_actions=None):
        self.t += 1
        # arrivals happen before repositioning so drivers can react to fresh demand
        self._handle_arrivals()
        if idle_actions:
            self.apply_idle_actions(idle_actions)
        self._advance_trips()
        self._expire_waiting()
        self.dispatch_policy.assign(self.drivers, self.riders)

    def _advance_trips(self):
        riders_by_id = {r.id: r for r in self.riders}

        for driver in self.drivers:
            if driver.status not in (DriverStatus.TO_PICKUP, DriverStatus.IN_TRIP):
                continue
            if driver.time_remaining > 0:
                driver.time_remaining -= 1
            if driver.time_remaining > 0:
                continue

            rider = riders_by_id.get(driver.assigned_rider_id)

            if driver.status == DriverStatus.TO_PICKUP:
                if rider is None:
                    # shouldn't happen, but don't leave the driver stuck if it does
                    self._free_driver(driver)
                    continue
                # reached the pickup, start the trip to the dropoff
                driver.x, driver.y = rider.pickup_x, rider.pickup_y
                driver.status = DriverStatus.IN_TRIP
                driver.time_remaining = manhattan_distance(
                    rider.pickup_x, rider.pickup_y, rider.dropoff_x, rider.dropoff_y,
                )
            else:
                if rider is not None:
                    rider.status = RiderStatus.COMPLETED
                    driver.x, driver.y = rider.dropoff_x, rider.dropoff_y
                self._free_driver(driver)

    @staticmethod
    def _free_driver(driver):
        driver.status = DriverStatus.IDLE
        driver.assigned_rider_id = None
        driver.time_remaining = 0

    def _expire_waiting(self):
        for rider in self.riders:
            if rider.status == RiderStatus.WAITING:
                rider.wait_time += 1
                if rider.wait_time >= rider.max_wait:
                    rider.status = RiderStatus.ABANDONED

    def _handle_arrivals(self):
        if self.demand_generator is None:
            return
        new_riders = self.demand_generator.generate(tick=self.t, start_id=self._next_rider_id)
        self._next_rider_id += len(new_riders)
        self.riders.extend(new_riders)

    def count_waiting(self):
        return sum(1 for r in self.riders if r.status == RiderStatus.WAITING)

    def count_idle_drivers(self):
        return sum(1 for d in self.drivers if d.status == DriverStatus.IDLE)

    def get_idle_drivers(self):
        return [d for d in self.drivers if d.status == DriverStatus.IDLE]
