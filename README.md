# RL Network Scheduler

A deterministic, zero-runtime-dependency simulation of a two-queue finite-buffer
network egress link. A tabular Q-learning agent selects whether to drain
`urgent` or `bulk` packets first under congestion, and a benchmark compares it
against fixed `urgent_first` and `bulk_first` policies on reward, delivered
packets, tail drops, and mean queue depth.

## Setup and Run

Requires Python 3.10+.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m network_scheduler train --episodes 3000 --seed 23
python -m network_scheduler benchmark --episodes 300 --seed 10000
pytest
```

The default `benchmark --seed 10000` is disjoint from the default training
episode seeds (`23..3022`).

## Environment and Agent

- **Defaults:** `horizon=120`, `link_capacity=2` packets/step, `queue_limit=24`
  packets per class. Expected arrivals are `1.45` urgent + `1.52` bulk = `2.97`
  packets/step (oversubscribed).
- **State & actions:** Bucketed queue state `(min(5, urgent // 4), min(5, bulk // 4))`;
  action `0` serves urgent first, action `1` serves bulk first.
- **Per-step reward:** `1.0 * delivered_urgent + 0.55 * delivered_bulk - 0.12 * urgent_queue - 0.04 * bulk_queue`.
- **Truncation handling:** Episodes stop via fixed-horizon truncation
  (`StepResult.truncated=True`), so `QLearningAgent.train` keeps bootstrapping
  the next-state value instead of treating step 120 as an absorbing terminal state.
- **Persistence:** `train` saves a JSON Q-table (`"u,b:a": value`); `benchmark`
  validates key format, action range (`0` or `1`), and finite numeric values on load.

## Benchmark (`train --episodes 3000 --seed 23`, `benchmark --episodes 300 --seed 10000`)

| Policy | Reward / step | Urgent / ep | Bulk / ep | Dropped urgent / ep | Dropped bulk / ep | Mean total queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_learning` | 0.909 | 173.97 | 65.90 | 0.00 | 93.96 | 21.07 |
| `urgent_first` | 0.909 | 173.97 | 65.90 | 0.00 | 93.96 | 21.07 |
| `bulk_first` | -1.224 | 56.61 | 183.26 | 93.98 | 0.00 | 21.13 |

## Limitations

- Under the current linear reward (higher urgent delivery reward and holding
  penalty, equal service cost, and no drop, deadline, or starvation penalties),
  `urgent_first` is optimal across all `(urgent, bulk)` states (verified by exact
  dynamic programming for discounted `gamma=0.92` and undiscounted `horizon=120`).
  This benchmark verifies Q-learning convergence to the optimal policy rather
  than showing RL outperforming strict priority.
- Evaluation tracks mean queue depth and tail-drop counts, not per-packet
  queuing delay or percentile latency (p95/p99).
- Queue state is coarsely discretized (`queue // 4`), and the simulator is a toy
  discrete-time model, not a production packet scheduler.
