"""The one action-space convention shared by every learned method.

Why this file exists
--------------------
The objective is latency only; energy is excluded by contract. Under that
objective:

* transmit power and remote compute share are monotone in the latency they
  produce, so they have no interior optimum -- more is always at least as good;
* the offload ratio does have an interior optimum, because the local branch and
  the remote branch run concurrently and completion is their maximum.

Measured on this environment (greedy target choice, 2 evaluation seeds, load
0.5) so the claim is evidence, not preference:

    power 1.0 -> 0.614 s | 0.5 -> 0.646 s | 0.2 -> 0.713 s
    share 1.0 -> 0.614 s | 0.5 -> 0.864 s | 0.2 -> 1.714 s
    theta 1.0 -> 0.614 s | 0.7 -> 0.547 s | 0.5 -> 0.996 s | 0.3 -> 1.534 s

Therefore every learned method here decides (target, theta) and keeps power and
compute share at their upper bound. Keeping those two as free outputs also let
actors wander into the corner theta~0, power~0, where the upload never finishes
and the non-preemptive queue stalls for hundreds of seconds.

Binary offloading (theta = 1) remains available as an explicit baseline through
`FULL_RESOURCE`, which is what the heuristic and game-theoretic rules use.
"""
import numpy as np
import torch

THETA_LOW = 0.02
THETA_SPAN = 0.48995
THETA_HIGH = 0.9999

# [offload_ratio, transmit_power, compute_fraction]
FULL_RESOURCE = np.array([THETA_HIGH, 1.0, 1.0], dtype=np.float32)


def bound_theta(raw):
    """Map a tanh output onto the admissible offload-ratio range."""
    return THETA_LOW + (raw + 1.) * THETA_SPAN


def clip_theta(theta):
    return float(min(max(float(theta), THETA_LOW), THETA_HIGH))


def resource_of(theta):
    """Three-value resource vector with power and compute share at their max."""
    return np.array([clip_theta(theta), 1.0, 1.0], dtype=np.float32)


def theta_from_resource(resource_batch, device):
    """Take the learned component out of a stack of stored resource vectors."""
    return torch.as_tensor(resource_batch, dtype=torch.float32,
                           device=device)[..., :1].contiguous()
