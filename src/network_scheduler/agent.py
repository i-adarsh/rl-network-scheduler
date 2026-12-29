from __future__ import annotations

import random

from .simulator import Action, NetworkFabric, State


class QLearningAgent:
    def __init__(
        self,
        seed: int = 0,
        learning_rate: float = 0.15,
        discount: float = 0.92,
        epsilon: float = 0.2,
    ) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= discount <= 1.0 or not 0.0 <= epsilon <= 1.0:
            raise ValueError("discount and epsilon must be in [0, 1]")
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q: dict[tuple[State, Action], float] = {}

    def value(self, state: State, action: Action) -> float:
        return self.q.get((state, action), 0.0)

    def choose_action(self, state: State, explore: bool = True) -> Action:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(2)
        values = [self.value(state, action) for action in (0, 1)]
        if values[0] == values[1]:
            return self.rng.randrange(2) if explore else 0
        return int(values[1] > values[0])

    def update(self, state: State, action: Action, reward: float, next_state: State, done: bool) -> None:
        current = self.value(state, action)
        future = 0.0 if done else max(self.value(next_state, candidate) for candidate in (0, 1))
        target = reward + self.discount * future
        self.q[(state, action)] = current + self.learning_rate * (target - current)

    def train(self, episodes: int = 3000, seed: int = 23) -> list[float]:
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        rewards = []
        for episode in range(episodes):
            env = NetworkFabric(seed=seed + episode)
            state = env.reset()
            total = 0.0
            while True:
                action = self.choose_action(state)
                result = env.step(action)
                # Keep bootstrapping on fixed-horizon truncation; only true terminal states end returns.
                terminated = result.done and not result.truncated
                self.update(state, action, result.reward, result.state, terminated)
                state = result.state
                total += result.reward
                if result.done:
                    break
            rewards.append(total)
        return rewards
