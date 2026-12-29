from __future__ import annotations

from collections.abc import Callable

from .agent import QLearningAgent
from .simulator import NetworkFabric


def evaluate_policy(
    policy: Callable[[tuple[int, int]], int],
    episodes: int = 300,
    seed: int = 10000,
    horizon: int = 120,
) -> dict[str, float]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    totals = {
        "reward": 0.0,
        "urgent": 0.0,
        "bulk": 0.0,
        "dropped_urgent": 0.0,
        "dropped_bulk": 0.0,
        "queue": 0.0,
    }
    steps = 0
    for episode in range(episodes):
        env = NetworkFabric(seed=seed + episode, horizon=horizon)
        state = env.reset()
        while True:
            result = env.step(policy(state))
            totals["reward"] += result.reward
            totals["urgent"] += result.delivered_urgent
            totals["bulk"] += result.delivered_bulk
            totals["dropped_urgent"] += result.dropped_urgent
            totals["dropped_bulk"] += result.dropped_bulk
            totals["queue"] += env.urgent_queue + env.bulk_queue
            steps += 1
            state = result.state
            if result.done:
                break
    return {
        "reward_per_step": totals["reward"] / steps,
        "urgent_packets_per_episode": totals["urgent"] / episodes,
        "bulk_packets_per_episode": totals["bulk"] / episodes,
        "dropped_urgent_per_episode": totals["dropped_urgent"] / episodes,
        "dropped_bulk_per_episode": totals["dropped_bulk"] / episodes,
        "mean_total_queue": totals["queue"] / steps,
    }


def compare_policies(
    agent: QLearningAgent,
    episodes: int = 300,
    seed: int = 10000,
    horizon: int = 120,
) -> dict[str, dict[str, float]]:
    return {
        "q_learning": evaluate_policy(
            lambda state: agent.choose_action(state, explore=False),
            episodes=episodes,
            seed=seed,
            horizon=horizon,
        ),
        "urgent_first": evaluate_policy(lambda _state: 0, episodes=episodes, seed=seed, horizon=horizon),
        "bulk_first": evaluate_policy(lambda _state: 1, episodes=episodes, seed=seed, horizon=horizon),
    }
