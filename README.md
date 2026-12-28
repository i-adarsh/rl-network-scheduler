# RL Network Scheduler

A deterministic, dependency-free simulation of a two-queue network egress
scheduler. A tabular Q-learning agent chooses which traffic class to prioritize
under a link-capacity constraint. The benchmark compares it with fixed
urgent-first and bulk-first policies using delivered packets and queue delay.
Traffic arrivals can exceed link capacity, so the scheduler must learn under
congestion rather than only on an uncongested link.

## Run

Requires Python 3.10+.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m network_scheduler train --episodes 3000 --seed 23
python -m network_scheduler benchmark --episodes 300 --seed 23
pytest
```

The simulator is intentionally small enough to inspect and extend. It is not a
production network stack or a claim of optimal routing; its metrics make the
reward/latency trade-offs visible for experiments.

## Resume summary

Implemented and evaluated a tabular reinforcement-learning scheduler for a
simulated network fabric, including congestion/queue state, reproducible
traffic traces, baseline comparisons, and latency/throughput metrics.
