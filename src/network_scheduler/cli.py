from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import re

from .agent import QLearningAgent
from .evaluation import compare_policies
from .simulator import Action, State

_Q_KEY_RE = re.compile(r"^([0-9]+),([0-9]+):([01])$")


def load_q_table(path: str | Path) -> dict[tuple[State, Action], float]:
    table_path = Path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"Q-table file does not exist: {table_path}")
    try:
        raw = json.loads(table_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to parse Q-table JSON: {table_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Q-table JSON must be an object mapping 'u,b:a' to finite numbers")
    parsed: dict[tuple[State, Action], float] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"invalid Q-table key: {key!r}")
        match = _Q_KEY_RE.match(key)
        if not match:
            raise ValueError(f"malformed Q-table key {key!r}; expected 'u,b:a' with action 0 or 1")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Q-table value for {key!r} must be a finite number")
        state = (int(match.group(1)), int(match.group(2)))
        action = int(match.group(3))
        parsed[(state, action)] = float(value)
    return parsed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="network-scheduler")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a Q-learning policy")
    train_parser.add_argument("--episodes", type=int, default=3000)
    train_parser.add_argument("--seed", type=int, default=23)
    train_parser.add_argument("--output", default="artifacts/q_table.json")

    benchmark_parser = subparsers.add_parser("benchmark", help="compare against fixed policies")
    benchmark_parser.add_argument("--episodes", type=int, default=300)
    benchmark_parser.add_argument("--seed", type=int, default=10000)
    benchmark_parser.add_argument("--q-table", default="artifacts/q_table.json")

    args = parser.parse_args(argv)
    if args.command == "train":
        agent = QLearningAgent(seed=args.seed)
        rewards = agent.train(episodes=args.episodes, seed=args.seed)
        q_table = {
            f"{state[0]},{state[1]}:{action}": value
            for (state, action), value in sorted(agent.q.items())
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(q_table, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "episodes": args.episodes,
            "mean_reward_last_100": sum(rewards[-100:]) / min(100, len(rewards)),
            "q_table": str(output),
            "state_action_values": len(q_table),
        }, indent=2))
    else:
        agent = QLearningAgent(seed=args.seed)
        agent.q = load_q_table(args.q_table)
        print(json.dumps(compare_policies(agent, episodes=args.episodes, seed=args.seed), indent=2))
