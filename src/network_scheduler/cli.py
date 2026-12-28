from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import QLearningAgent
from .evaluation import compare_policies


def main() -> None:
    parser = argparse.ArgumentParser(prog="network-scheduler")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a Q-learning policy")
    train_parser.add_argument("--episodes", type=int, default=3000)
    train_parser.add_argument("--seed", type=int, default=23)
    train_parser.add_argument("--output", default="artifacts/q_table.json")

    benchmark_parser = subparsers.add_parser("benchmark", help="compare against fixed policies")
    benchmark_parser.add_argument("--episodes", type=int, default=300)
    benchmark_parser.add_argument("--seed", type=int, default=23)
    benchmark_parser.add_argument("--q-table", default="artifacts/q_table.json")

    args = parser.parse_args()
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
        q_table = json.loads(Path(args.q_table).read_text(encoding="utf-8"))
        agent = QLearningAgent(seed=args.seed)
        agent.q = {
            ((int(key.split(":")[0].split(",")[0]), int(key.split(":")[0].split(",")[1])), int(key.split(":")[1])): value
            for key, value in q_table.items()
        }
        print(json.dumps(compare_policies(agent, episodes=args.episodes), indent=2))
