from dataclasses import dataclass
from enum import Enum


class DriverStatus(str, Enum):
    IDLE = "IDLE"
    TO_PICKUP = "TO_PICKUP"
    IN_TRIP = "IN_TRIP"


class RiderStatus(str, Enum):
    WAITING = "WAITING"
    ASSIGNED = "ASSIGNED"
    COMPLETED = "COMPLETED"
    ABANDONED = "ABANDONED"  # rider gave up waiting


@dataclass
class Driver:
    id: int
    x: float
    y: float
    status: DriverStatus = DriverStatus.IDLE
    time_remaining: int = 0
    assigned_rider_id: int | None = None


@dataclass
class Rider:
    id: int
    pickup_x: float
    pickup_y: float
    dropoff_x: float
    dropoff_y: float
    request_time: int
    wait_time: int
    max_wait: int
    status: RiderStatus = RiderStatus.WAITING
