from .entities import DriverStatus, RiderStatus


def manhattan_distance(x1, y1, x2, y2):
    return int(abs(x1 - x2) + abs(y1 - y2))


class GreedyNearestDispatch:
    """Riders are served FIFO; each one gets the nearest idle driver."""

    def assign(self, drivers, riders):
        idle = [d for d in drivers if d.status == DriverStatus.IDLE]
        if not idle:
            return

        waiting = [r for r in riders if r.status == RiderStatus.WAITING]
        waiting.sort(key=lambda r: (r.request_time, r.id))  # tie-break on id to stay deterministic

        for rider in waiting:
            if not idle:
                break

            best = min(idle, key=lambda d: (manhattan_distance(d.x, d.y, rider.pickup_x, rider.pickup_y), d.id))
            idle.remove(best)

            best.status = DriverStatus.TO_PICKUP
            best.time_remaining = manhattan_distance(best.x, best.y, rider.pickup_x, rider.pickup_y)
            best.assigned_rider_id = rider.id
            rider.status = RiderStatus.ASSIGNED
