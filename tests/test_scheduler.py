import json
from pathlib import Path

import pytest

from network_scheduler.agent import QLearningAgent
from network_scheduler.cli import load_q_table, main
from network_scheduler.evaluation import compare_policies, evaluate_policy
from network_scheduler.simulator import NetworkFabric


def test_simulator_enforces_capacity_and_finishes_episode():
    env = NetworkFabric(seed=3, horizon=2, link_capacity=2)
    env.reset()

    first = env.step(0)
    assert first.delivered_urgent + first.delivered_bulk <= 2
    assert not first.done
    assert not first.truncated

    second = env.step(1)
    assert second.done
    assert second.truncated
    with pytest.raises(RuntimeError, match="episode is complete"):
        env.step(0)


def test_simulator_counts_tail_drops():
    env = NetworkFabric(seed=5, horizon=30, link_capacity=1, queue_limit=1)
    dropped_urgent = 0
    dropped_bulk = 0
    for _ in range(30):
        result = env.step(0)
        assert result.dropped_urgent >= 0
        assert result.dropped_bulk >= 0
        assert env.urgent_queue <= 1
        assert env.bulk_queue <= 1
        dropped_urgent += result.dropped_urgent
        dropped_bulk += result.dropped_bulk
    assert dropped_urgent + dropped_bulk > 0


def test_simulator_rejects_invalid_action():
    env = NetworkFabric()
    with pytest.raises(ValueError, match="action must be"):
        env.step(2)


def test_q_learning_updates_a_state_action_value():
    agent = QLearningAgent(learning_rate=1.0, discount=0.0)

    agent.update((0, 0), 1, reward=2.5, next_state=(1, 0), done=False)

    assert agent.value((0, 0), 1) == 2.5


def test_evaluate_policy_uses_actual_horizon_and_seed():
    env = NetworkFabric(seed=404, horizon=7)
    total_reward = sum(env.step(0).reward for _ in range(7))
    metrics = evaluate_policy(lambda _state: 0, episodes=1, seed=404, horizon=7)
    assert metrics["reward_per_step"] == pytest.approx(total_reward / 7)

    agent = QLearningAgent(seed=1)
    run_a = compare_policies(agent, episodes=5, seed=10001, horizon=12)
    run_b = compare_policies(agent, episodes=5, seed=20002, horizon=12)
    assert run_a["urgent_first"] != run_b["urgent_first"]


def test_q_learning_matches_urgent_first_with_truncation_bootstrap():
    agent = QLearningAgent(seed=23)
    agent.train(episodes=3000, seed=23)
    results = compare_policies(agent, episodes=300, seed=10000)
    assert results["q_learning"]["reward_per_step"] == pytest.approx(
        results["urgent_first"]["reward_per_step"], abs=1e-3
    )


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[1, 2, 3]",
        '{"0,5:2": 1.0}',
        '{"badkey": 1.0}',
        '{"0,5:0": true}',
        '{"0,5:0": NaN}',
    ],
)
def test_load_q_table_rejects_malformed_json(tmp_path: Path, payload: str):
    bad = tmp_path / "bad.json"
    bad.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_q_table(bad)


def test_cli_train_and_benchmark_roundtrip(tmp_path: Path, capsys):
    q_path = tmp_path / "q_table.json"
    main(["train", "--episodes", "50", "--seed", "7", "--output", str(q_path)])
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["episodes"] == 50
    assert train_out["state_action_values"] > 0

    main(["benchmark", "--episodes", "10", "--seed", "10000", "--q-table", str(q_path)])
    bench_out = json.loads(capsys.readouterr().out)
    assert set(bench_out.keys()) == {"q_learning", "urgent_first", "bulk_first"}
    assert "dropped_bulk_per_episode" in bench_out["q_learning"]
