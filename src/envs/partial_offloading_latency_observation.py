"""Timing-only causal node observations; no rollout or future-task access."""

import math

import numpy as np

from src.envs.partial_offloading_queue_report import (
    AGE_FIELD, AGE_SECONDS_FIELD, PREVIOUS_PREFIX, SENT_PREFIX, reported_names)
from src.envs.partial_offloading_radio import uma_pathloss_db


GLOBAL_NAMES = ['elapsed_window', 'remaining_window', 'active_task_fraction',
                'input_bits', 'compute_cycles', 'deadline', 'local_frequency',
                'local_service_over_deadline', 'local_service_over_reference',
                'local_used', 'local_queue_fraction', 'local_backlog_over_deadline',
                'backhaul_used', 'backhaul_queue_fraction', 'backhaul_backlog_over_deadline',
                AGE_FIELD]
NODE_NAMES = ['reachable', 'cloud', 'nominal_upload_over_deadline', 'full_compute_over_deadline',
              'full_compute_over_reference', 'upload_used_fraction', 'upload_queue_fraction',
              'compute_used', 'compute_queue_fraction', 'remote_work_over_deadline',
              'upload_active_fraction', 'fixed_network_over_deadline', 'compute_capacity', 'bandwidth']


def schema(targets, memory=False):
    """Field names in observation order.

    `memory=True` appends two memory blocks, both of which only a stateful policy
    can use: the work this scheduler admitted to each provider since the last
    report (`sent_since_report:`), and the previous report generation itself
    (`prev:`). It is off by default because it costs dimensions.
    """
    base = GLOBAL_NAMES + [f'{target}:{field}' for target in targets[1:] for field in NODE_NAMES]
    if not memory:
        return base
    return (base + [f'{SENT_PREFIX}{target}' for target in targets[1:]]
            + [AGE_SECONDS_FIELD]
            + [f'{PREVIOUS_PREFIX}{name}' for name in base if name in reported_names(base)])


def nominal_rate(system, task, provider, time_s):
    x = (task.x_at_arrival_m + task.speed_mps * (time_s - task.arrival_s)) % system.road_length_m
    distance_sq = (x - provider.x_m)**2 + (task.y_m - provider.y_m)**2
    if provider.name == 'cloud':
        gain = (10**(-uma_pathloss_db(math.sqrt(distance_sq), provider.cellular_carrier_ghz,
                                    task.cellular_line_of_sight) / 10)
                if provider.cellular_model == 'uma_large_scale' else provider.cellular_gain)
    else:
        gain = provider.gain_at_one_m / (distance_sq + provider.height_m**2)**(provider.pathloss_exponent / 2)
    return provider.bandwidth_per_channel_hz * math.log2(1 + provider.max_upload_power_w * gain / provider.noise_per_channel_w)


def observation(env):
    memory = bool(getattr(env, 'queue_report_memory', False))
    base_names = schema(env.targets)
    names = schema(env.targets, memory)
    if env.terminated:
        return np.zeros(len(names), dtype=np.float32)
    sim, task = env.simulator, env.current_task
    system, now, deadline = sim.system, sim.time_s, task.deadline_s
    active = [state for key, state in sim.tasks.items() if key not in sim.records]
    running = {}
    for when, _, kind, payload in sim.events:
        if kind == 'done':
            key, job = payload
            running[(key, job.task_id)] = (max(0., when - now), job)
    local_key = f'local:{task.vehicle_id}'
    local = sim.resources.get(local_key)
    local_backlog = sum(remaining for (key, _), (remaining, _) in running.items() if key == local_key)
    if local:
        for job in local.queue:
            old = sim.tasks[job.task_id]
            local_backlog += (1 - old['action'].offload_ratio) * old['task'].cycles / old['task'].local_hz
    backhaul = sim.resources['backhaul']
    backhaul_work = sum(remaining for (key, _), (remaining, _) in running.items() if key == 'backhaul')
    for job in backhaul.queue:
        old = sim.tasks[job.task_id]
        backhaul_work += old['action'].offload_ratio * old['task'].data_bits / system.backhaul_rate_bps
    values = [now / env.arrival_window_s, max(0., env.arrival_window_s - now) / env.arrival_window_s,
              len(active) / env.max_pending, task.data_bits / 2e6, task.cycles / 3e9,
              deadline / 3, task.local_hz / 1.1e9, task.cycles / task.local_hz / deadline,
              task.cycles / task.local_hz / system.latency_reference_s,
              local.used if local else 0., len(local.queue) / env.max_pending if local else 0.,
              local_backlog / deadline, backhaul.used, len(backhaul.queue) / env.max_pending,
              backhaul_work / deadline,
              # Placeholder; replaced below with the age of the last report.
              0.]
    mask = env.action_mask()
    for index, name in enumerate(env.targets[1:], 1):
        provider = sim.providers[name]
        upload, compute = sim.resources[f'upload:{name}'], sim.resources[f'compute:{name}']
        work = 0.
        for old in active:
            if old['action'].target != name or old['remote_end'] is not None:
                continue
            key = (f'compute:{name}', old['task'].task_id)
            if key in running:
                remaining, job = running[key]
                work += remaining * job.demand
            else:
                work += old['action'].offload_ratio * old['task'].cycles / provider.compute_hz
        upload_active = sum(key == f'upload:{name}' for key, _ in running)
        cloud = name == 'cloud'
        rate = nominal_rate(system, task, provider, now)
        values.extend([float(mask[index]), float(cloud), task.data_bits / rate / deadline,
            task.cycles / provider.compute_hz / deadline,
            task.cycles / provider.compute_hz / system.latency_reference_s,
            upload.used / upload.capacity, len(upload.queue) / env.max_pending,
            compute.used, len(compute.queue) / env.max_pending, work / deadline,
            upload_active / upload.capacity,
            (system.cloud_propagation_s + system.cloud_network_baseline_s + task.data_bits / system.backhaul_rate_bps) / deadline if cloud else 0.,
            provider.compute_hz / 1e10, provider.bandwidth_per_channel_hz / 2e6])
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (len(base_names),) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError('Invalid compact observable state')
    # Remote queue state arrives over a delayed, quantized reporting channel; the
    # vehicle's own state and the static provider parameters do not. With no
    # reporter attached the vector is exact and the reported age stays 0.
    reporter = getattr(env, 'queue_reporter', None)
    if reporter is not None and reporter.enabled:
        stale = reported_names(base_names)
        current = {name: float(array[index])
                   for index, name in enumerate(base_names) if name in stale}
        reported, age = reporter.observe(now, current)
        for index, name in enumerate(base_names):
            if name in stale:
                array[index] = reported[name]
        array[base_names.index(AGE_FIELD)] = np.float32(age)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('Invalid reported observable state')
        if memory:
            # One generation of history. Until a second report has arrived the
            # previous value is set equal to the current one, so the implied
            # drift is zero rather than a spurious jump from a blank field.
            history = [float(reporter.previous.get(name, reporter.cache.get(name, 0.)))
                       for name in base_names if name in stale]
            # Own admitted work since the last report, over this task's deadline
            # so it is in the same units as every other backlog field.
            sent = [reporter.sent_since_report(name, now) / deadline
                    for name in env.targets[1:]]
            age_s = [reporter.report_age_s(now)]
            array = np.concatenate((array,
                                    np.asarray(sent, dtype=np.float32),
                                    np.asarray(age_s, dtype=np.float32),
                                    np.asarray(history, dtype=np.float32)))
    elif memory:
        # No channel means the observation is already exact; duplicated history
        # would be constant and would only add input noise.
        raise ValueError('Report memory requires an active reporting channel')
    if array.shape != (len(names),):
        raise ValueError('Observation length does not match the declared schema')
    # Fixed, invertible scale compression; no test-set or running statistics.
    return np.log1p(array)
