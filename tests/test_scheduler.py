import pytest

from network_scheduler.agent import QLearningAgent
from network_scheduler.simulator import NetworkFabric


def test_simulator_enforces_capacity_and_finishes_episode():
    env = NetworkFabric(seed=3, horizon=2, link_capacity=2)
    env.reset()

    first = env.step(0)
    assert first.delivered_urgent + first.delivered_bulk <= 2
    assert not first.done

    second = env.step(1)
    assert second.done
    with pytest.raises(RuntimeError, match="episode is complete"):
        env.step(0)


def test_simulator_rejects_invalid_action():
    env = NetworkFabric()
    with pytest.raises(ValueError, match="action must be"):
        env.step(2)


def test_q_learning_updates_a_state_action_value():
    agent = QLearningAgent(learning_rate=1.0, discount=0.0)

    agent.update((0, 0), 1, reward=2.5, next_state=(1, 0), done=False)

    assert agent.value((0, 0), 1) == 2.5
