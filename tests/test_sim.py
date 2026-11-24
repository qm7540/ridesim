import numpy as np
import pytest

from ridesim.baselines import EAST, NORTH, STAY, HeuristicReposition
from ridesim.demand import DemandGenerator
from ridesim.dispatch import GreedyNearestDispatch
from ridesim.entities import Driver, DriverStatus, Rider, RiderStatus
from ridesim.env import RideShareSim
from ridesim.metrics import MetricsTracker
from ridesim.rl_env import OBS_DIM, RideShareEnv
from ridesim.scenarios import SCENARIOS, make_demand


def make_rider(id, pickup, dropoff, t=0, max_wait=10):
    return Rider(id=id, pickup_x=pickup[0], pickup_y=pickup[1],
                 dropoff_x=dropoff[0], dropoff_y=dropoff[1],
                 request_time=t, wait_time=0, max_wait=max_wait)


def test_dispatch_picks_nearest_driver():
    near = Driver(id=0, x=2, y=2)
    far = Driver(id=1, x=9, y=9)
    rider = make_rider(0, pickup=(3, 2), dropoff=(5, 2))

    GreedyNearestDispatch().assign([far, near], [rider])

    assert near.status == DriverStatus.TO_PICKUP
    assert near.time_remaining == 1
    assert far.status == DriverStatus.IDLE
    assert rider.status == RiderStatus.ASSIGNED


def test_trip_completes_after_pickup_plus_travel_time():
    driver = Driver(id=0, x=0, y=0)
    rider = make_rider(0, pickup=(2, 0), dropoff=(2, 3))
    sim = RideShareSim(drivers=[driver], riders=[rider], grid_width=10, grid_height=10)

    sim.step()  # dispatcher assigns at the end of the first step
    for _ in range(2 + 3):
        sim.step()

    assert sim.riders[0].status == RiderStatus.COMPLETED
    assert (sim.drivers[0].x, sim.drivers[0].y) == (2, 3)
    assert sim.drivers[0].status == DriverStatus.IDLE


def test_rider_abandons_when_no_drivers():
    sim = RideShareSim(riders=[make_rider(0, (1, 1), (2, 2), max_wait=3)])
    for _ in range(3):
        sim.step()
    assert sim.riders[0].status == RiderStatus.ABANDONED


def test_idle_actions_are_clamped_to_grid():
    sim = RideShareSim(drivers=[Driver(id=0, x=0, y=0)], grid_width=5, grid_height=5)
    sim.apply_idle_actions({0: 4})  # west, off the edge
    assert sim.drivers[0].x == 0
    sim.apply_idle_actions({0: 3})
    assert sim.drivers[0].x == 1


def test_reset_restores_initial_state():
    sim = RideShareSim(drivers=[Driver(id=0, x=1, y=1)], demand_generator=make_demand("uniform"))
    for _ in range(20):
        sim.step()
    sim.reset(seed=0)
    assert sim.t == 0
    assert sim.riders == []
    assert (sim.drivers[0].x, sim.drivers[0].y) == (1, 1)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_demand_is_reproducible_and_in_bounds(scenario):
    def sample(seed):
        dg = make_demand(scenario, grid_size=10)
        dg.reset(seed)
        riders = []
        for t in range(50):
            riders += dg.generate(tick=t, start_id=len(riders))
        return riders

    a, b = sample(7), sample(7)
    assert [(r.pickup_x, r.pickup_y, r.max_wait) for r in a] == [(r.pickup_x, r.pickup_y, r.max_wait) for r in b]
    assert all(0 <= r.pickup_x < 10 and 0 <= r.pickup_y < 10 for r in a)


def test_demand_rejects_unknown_mode():
    with pytest.raises(ValueError):
        DemandGenerator(arrival_rate=1, width=5, height=5, max_wait_range=(2, 4), mode="nope")


def test_heuristic_moves_towards_demand():
    policy = HeuristicReposition(grid_w=10, grid_h=10)
    riders = [make_rider(i, pickup=(8, 2), dropoff=(0, 0)) for i in range(3)]
    drivers = [Driver(id=0, x=2, y=2), Driver(id=1, x=8, y=0), Driver(id=2, x=8, y=2)]

    actions = policy.get_actions(drivers, riders, 10, 10)

    assert actions == {0: EAST, 1: NORTH, 2: STAY}


def test_metrics_summary():
    tracker = MetricsTracker()
    tracker.reset([Driver(id=0, x=0, y=0)])
    done = make_rider(0, (0, 0), (1, 1))
    done.status, done.wait_time = RiderStatus.COMPLETED, 2
    gone = make_rider(1, (0, 0), (1, 1))
    gone.status, gone.wait_time = RiderStatus.ABANDONED, 6

    tracker.on_tick([Driver(id=0, x=0, y=0, status=DriverStatus.IN_TRIP)], [done, gone])
    tracker.on_tick([Driver(id=0, x=0, y=0)], [done, gone])  # same riders again shouldn't double count
    s = tracker.summary()

    assert s["completed"] == 1 and s["abandoned"] == 1
    assert s["abandonment_rate"] == 0.5
    assert s["mean_wait"] == 4.0
    assert s["utilisation"] == 0.5


def test_rl_env_observations():
    env = RideShareEnv(num_drivers=4, grid_size=10, max_steps=5, demand_generator=make_demand("hotspot", 10, 5))
    obs, _ = env.reset(seed=1)
    assert len(obs) == 4
    assert all(o.shape == (OBS_DIM,) and o.dtype == np.float32 for o in obs.values())

    done = False
    steps = 0
    while not done:
        obs, reward, done, truncated, info = env.step({did: 0 for did in obs})
        steps += 1
        assert not truncated
    assert steps == 5
