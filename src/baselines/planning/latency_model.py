"""Observable latency model shared by every non-learned decision rule.

Every method that is not trained reads the same 73-dim observation and builds
the same two-branch model from it. That is the whole point of this module: the
metaheuristics, the game-theoretic methods and the simple rules must differ in
*how they search*, never in *what they are allowed to see*. No future arrivals,
no simulator cloning, no hidden state.

The model
---------
For target k and offload ratio theta, the task's work splits into two branches
that run concurrently:

    local( theta) = (1 - theta) * L_k + backlog_local
    remote(theta) =      theta  * W_k + backlog_remote

    completion(theta) = max(local(theta), remote(theta))

L_k is the local service time of the whole task, W_k the remote chain time
(upload + compute + fixed network) of the whole task, and the backlogs are the
already-queued work on each side. Both branch terms are linear in theta, so the
maximum is a convex "tent" whose minimum sits where the two lines cross:

    theta* = (L_k + backlog_local - backlog_remote) / (L_k + W_k)

which is why the simple rule `split_offload` is hard to beat: on this model the
closed form *is* the optimum, and a metaheuristic can only re-derive it at a
higher computational cost. That comparison is the point, not an accident.
"""
import math

import numpy as np

from src.envs.partial_offloading_latency_observation import schema

AGE_FIELD = 'queue_report_age'
AGE_SECONDS_FIELD = 'queue_report_age_s'


def _raw(obs):
    """Undo the log1p compression applied by the observation builder."""
    return np.expm1(np.asarray(obs, dtype=np.float64))


def fields(obs, targets, memory=False):
    """Decode one observation into {field: value}.

    With `memory=True` the previous report generation is included as
    `prev:<field>`, which only exists when the environment carries report memory.
    A short vector falls back to base fields so every caller keeps working.
    """
    names = schema(targets, True) if memory else schema(targets)
    raw = _raw(obs)
    if len(raw) < len(names):
        names = schema(targets)
    return {name: raw[index] for index, name in enumerate(names)}


def _reconstruct(reported_s, sent_s, age_s):
    """Rebuild a provider backlog at the current instant.

    `reported_s` is the backlog the last status message carried, `sent_s` the
    work this scheduler admitted since that message, and `age_s` how long ago it
    arrived. Both non-preemptive queues here serve work at one second of backlog
    per second, so the backlog drains at unit rate while it is non-empty:

        now = max(0, reported + sent - age)

    This is bookkeeping, not extrapolation. An earlier version inferred the drift
    from two consecutive reports and pushed it forward; measured, it made every
    cell worse (-12% to -53% of the recoverable gap), because the backlog
    decorrelates inside one reporting period. Integrating the decisions the
    scheduler actually made has no such problem.
    """
    return max(0., reported_s + sent_s - age_s)


def plan(obs, mask, targets, memory=False):
    """Per-target branch coefficients, for the legal targets only.

    `memory=True` replaces every reported remote backlog with its extrapolation
    to the current instant, using the previous report generation. The base
    (stateless) behaviour is unchanged, so `split_offload` stays the same
    opponent it always was.

    Returns {index: dict(name, local_work, remote_work, local_backlog,
                         remote_backlog, deadline)}.
    """
    field = fields(obs, targets, memory)
    age_s = field.get(AGE_SECONDS_FIELD, 0.) if memory else 0.
    deadline = max(1e-6, field['deadline'] * 3.)
    local_work = field['local_service_over_deadline'] * deadline
    local_backlog = max(0., field['local_backlog_over_deadline']) * deadline
    out = {}
    for index, name in enumerate(targets):
        if mask[index] <= .5:
            continue
        if name == 'local':
            out[index] = dict(name=name, local_work=local_work, local_backlog=local_backlog,
                              remote_work=0., remote_backlog=0., deadline=deadline)
            continue
        remote_work = (field[f'{name}:nominal_upload_over_deadline']
                       + field[f'{name}:full_compute_over_deadline']
                       + field[f'{name}:fixed_network_over_deadline']) * deadline
        backlog = max(0., field[f'{name}:remote_work_over_deadline']) * deadline
        if memory:
            backlog = _reconstruct(backlog,
                                   field.get(f'sent_since_report:{name}', 0.) * deadline,
                                   age_s)
        out[index] = dict(name=name, local_work=local_work, local_backlog=local_backlog,
                          remote_work=remote_work,
                          remote_backlog=backlog, deadline=deadline)
    return out


def predict(entry, theta, theta_low, theta_high):
    """Predicted completion time for one target at one offload ratio."""
    if entry['name'] == 'local':
        return entry['local_work'] + entry['local_backlog']
    theta = min(max(theta, theta_low), theta_high)
    local = (1. - theta) * entry['local_work'] + entry['local_backlog']
    remote = theta * entry['remote_work'] + entry['remote_backlog']
    return max(local, remote)


def crossing(entry, theta_low, theta_high):
    """Closed-form minimiser of the two-branch model, clipped to the action box."""
    if entry['name'] == 'local':
        return 0.
    span = entry['local_work'] + entry['remote_work']
    if span <= 0:
        return theta_high
    theta = (entry['local_work'] + entry['local_backlog'] - entry['remote_backlog']) / span
    if not math.isfinite(theta):
        return theta_high
    return min(max(theta, theta_low), theta_high)


def best(plan_by_target, theta_low, theta_high):
    """Return (index, theta, predicted_latency) for the best target under the model."""
    if not plan_by_target:
        raise ValueError('No legal target')
    scored = []
    for index, entry in plan_by_target.items():
        theta = crossing(entry, theta_low, theta_high)
        scored.append((predict(entry, theta, theta_low, theta_high), index, theta))
    latency, index, theta = min(scored, key=lambda item: (item[0], item[1]))
    return index, theta, latency
