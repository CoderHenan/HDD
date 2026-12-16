"""Metaheuristic adapter for the completion-latency route.

Why this adapter exists
-----------------------
The search strategies in `latency_search.py` (PSO, firefly, simulated
annealing, differential evolution, and a genetic algorithm) search a
two-dimensional space, "target x offloading ratio", independent of the route.
The completion-latency route (`partial_offloading_event_env` plus
`LatencyOnlySimulator`) has a different observation width, but both branches
keep the same linear structure:

    local (theta) = (1 - theta) * work_local  + backlog_local
    remote(theta) =      theta  * work_remote + backlog_remote
    completion    = max(local, remote)

This module only fills the completion-side (work, backlog) pairs into the same
dictionary and delegates to `choose_from_plan`. Search strategy, evaluation
budget (60 evaluations), and random schedule are unchanged, so differences
between methods still come only from how they search, not from what they see.

Information contract
--------------------
The coefficients are bit-for-bit consistent with `queue_latency_greedy`: only
the current task, current resource queues, and jobs already running are read;
candidate actions are not simulated and future arrivals are not accessed.
`full_offload_gap` enforces that the theta = 1 estimate matches the greedy
local/remote estimate; any drift raises an error rather than being masked.
"""
from __future__ import annotations

import time

import numpy as np

from src.baselines.metaheuristics.latency_search import MetaheuristicPolicy
from src.envs.partial_offloading_latency_observation import nominal_rate


def predict_completion(entry, theta):
    """Two-branch surrogate; endpoint branches do not create phantom jobs."""
    theta = float(theta)
    if not 0. <= theta <= 1.:
        raise ValueError('Offload ratio outside [0, 1]')
    local = entry['local_backlog'] + (1.-theta)*entry['local_work']
    if entry['name'] == 'local' or theta == 0.:
        return entry['local_backlog'] + entry['local_work']
    remote = entry['remote_backlog'] + theta*entry['remote_work']
    return remote if theta == 1. else max(local, remote)


class CompletionSearchPolicy(MetaheuristicPolicy):
    def _fitness(self, x, legal, plan):
        target, theta = self._decode(x, legal, plan)
        return predict_completion(plan[target], theta)


def _upload_backlog(sim, task, name, now, own_upload, remaining_seconds):
    """Upload-queue wait: remaining running job plus queued jobs estimated at this task's upload time."""
    resource = sim.resources[f'upload:{name}']
    running = remaining_seconds(sim, f'upload:{name}', now, stage='upload')
    return (running + len(resource.queue) * own_upload) / max(1., float(resource.capacity))


def _compute_backlog(sim, task, name, now, provider, remaining_seconds):
    """Remote compute-queue wait: remaining running job plus queued jobs with their demands."""
    key = f'compute:{name}'
    waiting = remaining_seconds(sim, key, now, stage='remote')
    for job in sim.resources[key].queue:
        old = sim.tasks[job.task_id]
        waiting += job.demand * old['task'].cycles / provider.compute_hz
    return waiting


def target_entry(sim, task, targets, index, now, remaining_seconds):
    """Return (work, backlog, name) for one target on the completion-latency route."""
    name = targets[index]
    if name == 'local':
        work = task.cycles / task.local_hz
        backlog = remaining_seconds(sim, f'local:{task.vehicle_id}', now)
        return dict(name=name, work=work, backlog=backlog)
    system = sim.system
    provider = sim.providers[name]
    # Nominal uplink rate at the current position; same function as queue_latency_greedy.
    rate = nominal_rate(system, task, provider, now)
    own_upload = task.data_bits / rate
    own_compute = task.cycles / provider.compute_hz
    cloud_extra = (task.data_bits / system.backhaul_rate_bps
                   + system.cloud_propagation_s + system.cloud_network_baseline_s
                   if name == 'cloud' else 0.)
    backlog = (_upload_backlog(sim, task, name, now, own_upload, remaining_seconds)
               + _compute_backlog(sim, task, name, now, provider, remaining_seconds)
               + cloud_extra)
    return dict(name=name, work=own_upload + own_compute, backlog=backlog,
                own_upload=own_upload, own_compute=own_compute, cloud_extra=cloud_extra)


def build_plan(sim, task, targets, mask, now, remaining_seconds):
    """Express each legal target as a dictionary of the same shape as `latency_model.plan`."""
    plan = {}
    for index, name in enumerate(targets):
        if mask[index] <= .5:
            continue
        entry = target_entry(sim, task, targets, index, now, remaining_seconds)
        cloud_variable = task.data_bits / sim.system.backhaul_rate_bps if name == 'cloud' else 0.
        plan[index] = dict(name=name,
                           local_work=task.cycles / task.local_hz,
                           local_backlog=remaining_seconds(sim, f'local:{task.vehicle_id}', now),
                           remote_work=0. if name == 'local' else entry['work'] + cloud_variable,
                           remote_backlog=0. if name == 'local' else entry['backlog'] - cloud_variable,
                           deadline=max(1e-6, float(task.deadline_s)))
    return plan


def full_offload_gap(sim, task, targets, mask, now, remaining_seconds,
                     local_estimate, remote_estimate):
    """Gap between these coefficients and the queue_latency_greedy estimate at theta = 1 (should be 0).

    `queue_latency_greedy` uses "remaining + own computation" for the local
    target, and "upload wait + uplink + compute wait + own computation + cloud
    segment" for a remote target. Here work + backlog should match bit for bit;
    a non-zero gap means the two estimators have drifted apart.
    """
    worst = 0.
    plan = build_plan(sim, task, targets, mask, now, remaining_seconds)
    for index, name in enumerate(targets):
        if mask[index] <= .5:
            continue
        mine = predict_completion(plan[index], 0. if name == 'local' else 1.)
        theirs = (local_estimate(sim, task, now) if name == 'local'
                  else remote_estimate(sim, task, name, now))
        worst = max(worst, abs(mine - theirs))
    return worst


class CompletionMetaheuristic:
    """Connect `MetaheuristicPolicy` to the completion-latency route with an environment-compatible interface."""

    trainable = False
    on_policy = False

    def __init__(self, method_id, seed=0, evaluations=60):
        self.method_id = method_id
        self.seed, self.evaluations = int(seed), int(evaluations)
        self.policy = CompletionSearchPolicy(method_id, seed, evaluations)
        self.decision_s = 0.
        self.calls = 0

    def choose(self, sim, task, targets, mask, now, remaining_seconds,
               local_estimate, remote_estimate, check_gap=False):
        started = time.perf_counter()
        plan = build_plan(sim, task, targets, mask, now, remaining_seconds)
        if not plan:
            raise ValueError('No legal target for the metaheuristic reference')
        if check_gap:
            gap = full_offload_gap(sim, task, targets, mask, now, remaining_seconds,
                                   local_estimate, remote_estimate)
            if gap > 1e-9:
                raise ValueError(f'Metaheuristic and queue_latency_greedy estimates drifted by {gap:.3e} s')
        target, resource = self.policy.choose_from_plan(plan)
        # Decision time covers the whole choose call: from reading queues and building
        # coefficients to emitting the action, matching the rule-based timing protocol.
        self.decision_s = time.perf_counter() - started
        self.calls += 1
        if mask[target] <= .5:
            raise ValueError('Metaheuristic selected a physically unavailable target')
        if targets[target] == 'local':
            # Completion time for the local target does not depend on theta (it is a
            # constant in the model), and the environment requires theta = 0 with
            # target = local. Return the zero action so no invalid searched dimension
            # reaches the environment.
            resource = np.zeros(3, dtype=np.float32)
        return target, resource
