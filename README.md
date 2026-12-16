# HDD: Event-Driven Partial Offloading in UAV-Assisted Vehicular Edge Computing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Companion repository for the manuscript:

> **Event-Driven Partial Offloading in UAV-Assisted Vehicular Edge Computing: A Node-Conditioned Hierarchical Reinforcement Learning Approach**

## Overview

The manuscript models partial offloading for vehicles sharing uplink channels and remote processors as an event-driven semi-Markov decision process. A double deep Q-network (DDQN) selects an execution site, and a deep deterministic policy gradient (DDPG) actor chooses the offloading ratio, transmit power, and computing share from a state conditioned on the selected node. The proposed algorithm is referred to as **HDD** (hierarchical DDQN--DDPG).

This repository provides the evaluation materials accompanying the study: the online metaheuristic baseline code, the observation-only latency surrogate and supporting observation components, the reference-scenario evaluation records, and the aggregation script for the reported summary.

## Repository layout

```text
.
├── data/reference_scenario/   # reference-scenario evaluation records
│   ├── method_summary.csv
│   ├── stream_metrics.csv
│   ├── task_metrics.csv
│   └── README.md
├── docs/
│   └── data_dictionary.md
├── scripts/
│   └── summarize_reference_results.py
├── src/
│   ├── baselines/
│   │   ├── metaheuristics/
│   │   │   ├── latency_search.py             # five search strategies on the observation-only model
│   │   │   └── completion_latency_search.py  # adapter for the completion-latency route
│   │   ├── planning/latency_model.py         # two-branch latency surrogate
│   │   └── rl/action_space.py                # shared action-space constants
│   └── envs/
│       ├── partial_offloading_latency_observation.py
│       ├── partial_offloading_queue_report.py
│       └── partial_offloading_radio.py
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

## Baseline code

`src/baselines/metaheuristics/latency_search.py` implements one stateless, observation-only search interface with five strategies:

```python
from src.baselines.metaheuristics.latency_search import build_metaheuristic

policy = build_metaheuristic("firefly", targets=["local", "uav_0", "uav_1", "cloud"],
                             seed=0, evaluations=60)
```

`src/baselines/metaheuristics/completion_latency_search.py` adapts the same searchers to the completion-latency route and exposes a decision interface that accepts simulator state:

```python
from src.baselines.metaheuristics.completion_latency_search import CompletionMetaheuristic

policy = CompletionMetaheuristic("firefly", seed=0, evaluations=60)
target, resource = policy.choose(
    sim, task, targets, mask, now,
    remaining_seconds, local_estimate, remote_estimate, check_gap=True)
```

Scope and fairness properties of this baseline code are documented in the module docstrings. In particular, every search strategy reads only the current observation and receives the same evaluation budget per decision. The second snippet expects the simulator state objects used by the evaluation environment.

## Requirements

Python 3.10 or newer is required. The released modules import NumPy directly and PyTorch through the shared action-space helpers:

```bash
pip install -r requirements.txt
```

## Data and code availability

All code and accompanying evaluation material in this repository are released under the MIT License.

## Citation

If you use this repository, please cite the associated article. A machine-readable entry is available in `CITATION.cff`.
