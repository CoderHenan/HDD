"""Delayed, quantized state reports from the remote nodes.

Why this exists
---------------
Every field in the observation is either measured locally by the vehicle (its own
task, its own frequency, its own local queue) or reported by the infrastructure
(the shared backhaul, each provider's upload queue, compute queue and queued
work). A real UAV does not stream its queue depth continuously to every vehicle:
it broadcasts a status message on a fixed period, and that message is quantized
because the control channel has a small payload budget.

With instantaneous, exact reports the per-decision problem is analytically
solvable: `local_service`, `nominal_upload`, `full_compute`, `remote_work` and
`deadline` are all present, so the two-branch completion time can be written down
in closed form and inverted for the optimal offload ratio. Under those
conditions a hand-written rule is near-optimal and no learner can beat it by more
than approximation error -- which is exactly what the measurements showed.

This module makes the reporting realistic. The values the scheduler receives are
the ones from the most recent report (`period_s` seconds ago) and are quantized
to `1/levels` of their natural unit. The closed form then runs on stale numbers
and systematically over-offloads during a burst, while a policy that also sees
the report age and the admitted task count can learn to compensate.

Fairness
--------
The reporter sits in the observation builder, upstream of every method. Rules,
metaheuristics, game-theoretic methods and learned policies all read the same
stale, quantized vector, and `queue_report_age` tells all of them the same thing.
Nothing here privileges the learned methods; it only removes the closed-form
shortcut. Set `period_s = 0` to recover exact reporting for the contrast run.

What is NOT reported
--------------------
- `reachable` and `cloud`: link coverage, known from the radio layer.
- `nominal_upload_over_deadline`, `full_compute_over_deadline`,
  `fixed_network_over_deadline`, `compute_capacity`, `bandwidth`: static provider
  parameters, broadcast once when the vehicle associates, not per-decision state.
- `local_*`: this vehicle's own queue, measured locally.
- `elapsed_window`, `remaining_window`, `active_task_fraction`, task size and
  deadline: known to the scheduler because it admitted the tasks itself.
"""
import math

# Shared backhaul state: occupancy and queued work. Reported by the infrastructure.
REPORTED_GLOBAL = ('backhaul_used', 'backhaul_queue_fraction',
                   'backhaul_backlog_over_deadline')
# Per-provider queue state. Reported by each provider.
REPORTED_NODE = ('upload_used_fraction', 'upload_queue_fraction', 'compute_used',
                 'compute_queue_fraction', 'remote_work_over_deadline',
                 'upload_active_fraction')
AGE_FIELD = 'queue_report_age'

# Prefix for the previous report generation. A stateless rule cannot use these
# fields; a policy with memory can difference two consecutive reports and
# extrapolate the backlog over the age of the current one, which is the only way
# to recover the information the reporting channel removed.
PREVIOUS_PREFIX = 'prev:'
# Work the scheduler itself admitted to a provider since the last report, in
# seconds, expressed over the current deadline. Unlike extrapolating a difference
# between two reports -- measured and found actively harmful, because the backlog
# decorrelates within one reporting period -- this is exact bookkeeping: the
# scheduler issued every one of those decisions, so it knows precisely how much
# work it added while the report went stale.
SENT_PREFIX = 'sent_since_report:'
# Age of the last report in seconds. The fraction of the period is already in the
# base vector, but reconstruction has to subtract the work served since the
# report, which needs real time.
AGE_SECONDS_FIELD = 'queue_report_age_s'


def reported_names(names):
    """Subset of `names` that arrives over the reporting channel."""
    out = set()
    for name in names:
        if name in REPORTED_GLOBAL:
            out.add(name)
        elif ':' in name and name.split(':', 1)[1] in REPORTED_NODE:
            out.add(name)
    return out


def quantize(value, step):
    """Round to the nearest multiple of `step`; values are non-negative."""
    if step <= 0.:
        return float(value)
    return round(float(value) / step) * step


class QueueReporter:
    """Last-reported, quantized view of the remote queue state.

    Attributes
    ----------
    period_s : float
        Reporting period. `0` disables the channel and every value passes through
        unchanged (`age` is then 0).
    step : float
        Quantization step, `1/levels` of the natural unit of each field.
    """

    def __init__(self, period_s=0., levels=4):
        self.period_s = float(period_s)
        self.levels = int(levels)
        self.step = 1.0 / float(self.levels) if self.levels > 0 else 0.
        self.last_s = None
        self.cache = {}
        # One generation of history. `previous` is the report before the current
        # one, `previous_s` the instant it was emitted, so `last_s - previous_s`
        # is the realised interval between the two reports.
        self.previous = {}
        self.previous_s = None
        self.sent = {}
        self.refreshes = 0

    @property
    def enabled(self):
        return self.period_s > 0.

    def observe(self, now_s, current):
        """Return ({name: reported value}, age fraction in [0, 1]).

        A report is emitted when the period has elapsed since the previous one.
        Between reports the caller keeps receiving the previous values, which is
        what makes the closed form myopic under a burst.
        """
        if not self.enabled:
            return dict(current), 0.
        now_s = float(now_s)
        due = (self.last_s is None
               or now_s - self.last_s >= self.period_s - 1e-12)
        if due:
            self.previous = dict(self.cache)
            self.previous_s = self.last_s
            self.cache = {name: quantize(value, self.step)
                          for name, value in current.items()}
            self.last_s = now_s
            # The fresh report already contains everything admitted so far, so
            # the bookkeeping since the previous report starts again from zero.
            self.sent = {}
            self.refreshes += 1
        age = 0. if self.last_s is None else (now_s - self.last_s) / self.period_s
        return dict(self.cache), float(min(1., max(0., age)))

    def accumulate(self, provider, work_s, ready_s=0.):
        """Record compute work this scheduler admitted to `provider`.

        `ready_s` is the instant the work reaches the compute queue. Work still
        in upload has not joined the backlog yet, so it must not be counted until
        then -- counting it immediately makes the estimate systematically high
        and pushes the scheduler away from a node that is about to be free.
        """
        if not self.enabled or work_s <= 0.:
            return
        self.sent.setdefault(provider, []).append((float(ready_s), float(work_s)))

    def sent_since_report(self, provider, now_s=None):
        if not self.enabled:
            return 0.
        entries = self.sent.get(provider, ())
        if now_s is None:
            return float(sum(work for _, work in entries))
        return float(sum(work for ready, work in entries if ready <= float(now_s) + 1e-12))

    def state(self):
        return dict(period_s=self.period_s, levels=self.levels,
                    last_s=self.last_s, cache=dict(self.cache),
                    previous=dict(self.previous), previous_s=self.previous_s,
                    sent=dict(self.sent), refreshes=self.refreshes)

    def restore(self, state):
        self.period_s = float(state['period_s'])
        self.levels = int(state['levels'])
        self.step = 1.0 / float(self.levels) if self.levels > 0 else 0.
        self.last_s = state['last_s']
        self.cache = dict(state['cache'])
        self.previous = dict(state.get('previous', {}))
        self.previous_s = state.get('previous_s')
        self.sent = dict(state.get('sent', {}))
        self.refreshes = int(state.get('refreshes', 0))

    def report_age_s(self, now_s):
        if self.last_s is None:
            return 0.
        return max(0., float(now_s) - self.last_s)

    def report_interval_s(self):
        """Realised gap between the two most recent reports, or `period_s`."""
        if self.last_s is None or self.previous_s is None:
            return self.period_s
        gap = float(self.last_s) - float(self.previous_s)
        return gap if gap > 1e-9 else self.period_s

    def extrapolate(self, name, now_s):
        """Linear extrapolation of one reported field to `now_s`.

        Backlog terms only make sense when two reports exist; without history the
        last report is the best available estimate, which is exactly what the
        stateless rule already uses.
        """
        if name not in self.cache:
            return None
        current = self.cache[name]
        if name not in self.previous:
            return current
        span = self.report_interval_s()
        if span <= 0.:
            return current
        rate = (current - self.previous[name]) / span
        return max(0., current + rate * self.report_age_s(now_s))


def summarize(reporter):
    """One-line description for protocol.json."""
    if reporter is None or not reporter.enabled:
        return 'exact'
    return f'delayed {reporter.period_s:g}s, {reporter.levels} levels'


def is_finite_report(values):
    return all(math.isfinite(v) for v in values)
