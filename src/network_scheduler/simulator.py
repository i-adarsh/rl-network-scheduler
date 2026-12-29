from __future__ import annotations

from dataclasses import dataclass
import random

State = tuple[int, int]
Action = int


@dataclass(frozen=True)
class StepResult:
    state: State
    reward: float
    delivered_urgent: int
    delivered_bulk: int
    done: bool
    dropped_urgent: int = 0
    dropped_bulk: int = 0
    truncated: bool = False


class NetworkFabric:
    """Two finite queues sharing a link with fixed per-step packet capacity."""

    def __init__(
        self,
        seed: int = 0,
        horizon: int = 120,
        link_capacity: int = 2,
        queue_limit: int = 24,
    ) -> None:
        if horizon <= 0 or link_capacity <= 0 or queue_limit <= 0:
            raise ValueError("horizon, link_capacity, and queue_limit must be positive")
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.link_capacity = link_capacity
        self.queue_limit = queue_limit
        self.reset()

    def reset(self) -> State:
        self.urgent_queue = 0
        self.bulk_queue = 0
        self.steps = 0
        return self.state

    @property
    def state(self) -> State:
        return (min(5, self.urgent_queue // 4), min(5, self.bulk_queue // 4))

    def step(self, action: Action) -> StepResult:
        if action not in (0, 1):
            raise ValueError("action must be 0 (urgent-first) or 1 (bulk-first)")
        if self.steps >= self.horizon:
            raise RuntimeError("episode is complete; call reset before stepping")

        urgent_arrival = self.rng.choices((0, 1, 2), (0.10, 0.35, 0.55))[0]
        bulk_arrival = self.rng.choices((0, 1, 2), (0.08, 0.32, 0.60))[0]
        next_urgent = self.urgent_queue + urgent_arrival
        next_bulk = self.bulk_queue + bulk_arrival
        dropped_urgent = max(0, next_urgent - self.queue_limit)
        dropped_bulk = max(0, next_bulk - self.queue_limit)
        self.urgent_queue = min(self.queue_limit, next_urgent)
        self.bulk_queue = min(self.queue_limit, next_bulk)

        remaining = self.link_capacity
        delivered = [0, 0]
        priority = (0, 1) if action == 0 else (1, 0)
        queues = [self.urgent_queue, self.bulk_queue]
        for traffic_class in priority:
            count = min(queues[traffic_class], remaining)
            delivered[traffic_class] = count
            queues[traffic_class] -= count
            remaining -= count

        self.urgent_queue, self.bulk_queue = queues
        self.steps += 1
        reward = (
            1.0 * delivered[0]
            + 0.55 * delivered[1]
            - 0.12 * self.urgent_queue
            - 0.04 * self.bulk_queue
        )
        reached_horizon = self.steps >= self.horizon
        return StepResult(
            state=self.state,
            reward=reward,
            delivered_urgent=delivered[0],
            delivered_bulk=delivered[1],
            done=reached_horizon,
            dropped_urgent=dropped_urgent,
            dropped_bulk=dropped_bulk,
            truncated=reached_horizon,
        )
