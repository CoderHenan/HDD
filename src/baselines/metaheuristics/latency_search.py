"""Metaheuristic baselines that search the observable latency model per decision.

Scope: this module belongs to the current latency-only line. It does not import
`DecisionView` or the energy-inclusive objective used by the retired modules
(`pso.py`, `firefly.py`, `bpso.py`, `observable_objective.py`) in this package.

Each algorithm solves the same problem every step:

    min_{k in legal targets, theta in [low, high]}  completion(k, theta)

on the two-branch model in `latency_model.py`, with a fixed evaluation budget.
They differ only in the search strategy: particle swarm, firefly, simulated
annealing, differential evolution and a genetic algorithm.

Two fairness rules are enforced by construction:

1. **Same information.** Every algorithm reads only the 73-dim observation, so
   none of them sees future arrivals or the simulator internals. The surrogate
   they optimise is the same one the simple rule uses.
2. **Same budget.** All five get the same number of objective evaluations per
   decision (`evaluations`), so the comparison is between search strategies,
   not between compute allowances.

Because the surrogate is convex in theta and separable across targets, the
closed form in `latency_model.crossing` already attains the optimum. These
algorithms therefore mostly re-derive it, at a measurable computational cost:
that is the honest finding to report, and it is why `decision_ms` is recorded
next to every method.
"""
import math
import time

import numpy as np

from src.baselines.planning import latency_model
from src.baselines.rl.action_space import THETA_HIGH, THETA_LOW, resource_of

KINDS = ('pso', 'firefly', 'simulated_annealing', 'differential_evolution',
         'genetic_algorithm')


class MetaheuristicPolicy:
    """Stateless metaheuristic search on a shared observation-only model."""

    trainable = False
    on_policy = False

    def __init__(self, method_id, seed=0, evaluations=60):
        self.method_id, self.seed = method_id, int(seed)
        self.evaluations = int(evaluations)
        self.updates = 0
        self.episode = 0
        self.calls = 0
        self.evaluations_used = 0
        self.decision_s = 0.

    def ready(self):
        return False

    def record(self, *args, **kwargs):
        return None

    def update(self):
        return {}

    # ---- search space -----------------------------------------------------
    def _decode(self, x, legal, plan):
        index = int(np.floor(min(max(float(x[0]), 0.), len(legal) - 1e-9)))
        target = int(legal[index])
        theta = min(max(float(x[1]), THETA_LOW), THETA_HIGH)
        return target, theta

    def _fitness(self, x, legal, plan):
        target, theta = self._decode(x, legal, plan)
        entry = plan[target]
        return latency_model.predict(entry, theta, THETA_LOW, THETA_HIGH)

    # ---- entry point ------------------------------------------------------
    def choose(self, obs, mask, deterministic=True):
        return self.choose_from_plan(latency_model.plan(obs, mask, self.targets))

    def choose_from_plan(self, plan):
        """Run the same search on externally supplied model coefficients.

        The completion-latency route (`partial_offloading_event_env` plus
        `LatencyOnlySimulator`) uses a different observation width from the
        original 73-dimensional observation, but the search space
        "target x offloading ratio" and the two-branch linear structure are
        identical. This entry point lets the metaheuristics reuse the same
        searchers with coefficients replaced by the completion-side backlog
        and service time; search strategy, evaluation budget, and random
        schedule are unchanged.
        """
        if not plan:
            return 0, resource_of(THETA_HIGH)
        legal = np.array(sorted(plan), dtype=int)
        self.calls += 1
        rng = np.random.default_rng((self.seed * 1000003 + self.calls) % (2 ** 32))
        started = time.perf_counter()
        if self.method_id == 'pso':
            target, theta = self._pso(legal, plan, rng)
        elif self.method_id == 'firefly':
            target, theta = self._firefly(legal, plan, rng)
        elif self.method_id == 'simulated_annealing':
            target, theta = self._annealing(legal, plan, rng)
        elif self.method_id == 'differential_evolution':
            target, theta = self._differential_evolution(legal, plan, rng)
        elif self.method_id == 'genetic_algorithm':
            target, theta = self._genetic(legal, plan, rng)
        else:
            raise ValueError(f'Unknown metaheuristic {self.method_id}')
        self.decision_s = time.perf_counter() - started
        return target, resource_of(theta)

    # ---- shared helpers ---------------------------------------------------
    def _bounds(self, legal):
        return np.array([0., THETA_LOW]), np.array([float(len(legal)), THETA_HIGH])

    def _sample(self, legal, rng, count):
        low, high = self._bounds(legal)
        return low + rng.random((count, 2)) * (high - low)

    def _population_rounds(self):
        """Turn the evaluation budget into (population, iterations)."""
        population = 12
        return population, max(1, self.evaluations // population)

    def _finish(self, best_x, legal, plan):
        return self._decode(best_x, legal, plan)

    # ---- particle swarm ---------------------------------------------------
    def _pso(self, legal, plan, rng):
        population, rounds = self._population_rounds()
        x = self._sample(legal, rng, population)
        v = np.zeros_like(x)
        low, high = self._bounds(legal)
        score = np.array([self._fitness(item, legal, plan) for item in x])
        self.evaluations_used += population
        best_x, best_score = x.copy(), score.copy()
        g = int(np.argmin(score))
        gx, gscore = x[g].copy(), float(score[g])
        inertia, c1, c2 = 0.72, 1.49, 1.49
        for _ in range(rounds - 1):
            r1, r2 = rng.random((population, 2)), rng.random((population, 2))
            v = inertia * v + c1 * r1 * (best_x - x) + c2 * r2 * (gx - x)
            v = np.clip(v, -0.5 * (high - low), 0.5 * (high - low))
            x = np.clip(x + v, low, high)
            score = np.array([self._fitness(item, legal, plan) for item in x])
            self.evaluations_used += population
            improved = score < best_score
            best_x[improved], best_score[improved] = x[improved], score[improved]
            g = int(np.argmin(best_score))
            if best_score[g] < gscore:
                gx, gscore = best_x[g].copy(), float(best_score[g])
        return self._finish(gx, legal, plan)

    # ---- firefly ----------------------------------------------------------
    def _firefly(self, legal, plan, rng):
        population, rounds = self._population_rounds()
        x = self._sample(legal, rng, population)
        low, high = self._bounds(legal)
        score = np.array([self._fitness(item, legal, plan) for item in x])
        self.evaluations_used += population
        beta0, absorption, alpha = 1.0, 1.0, 0.2
        span = float(np.max(high - low))
        for _ in range(rounds - 1):
            for i in range(population):
                for j in range(population):
                    if score[j] >= score[i]:
                        continue
                    distance = float(np.linalg.norm(x[i] - x[j])) / max(span, 1e-9)
                    beta = beta0 * math.exp(-absorption * distance ** 2)
                    x[i] = x[i] + beta * (x[j] - x[i]) + alpha * (rng.random(2) - .5) * (high - low) * .2
                x[i] = np.clip(x[i], low, high)
            score = np.array([self._fitness(item, legal, plan) for item in x])
            self.evaluations_used += population
        return self._finish(x[int(np.argmin(score))], legal, plan)

    # ---- simulated annealing ----------------------------------------------
    def _annealing(self, legal, plan, rng):
        low, high = self._bounds(legal)
        x = low + rng.random(2) * (high - low)
        score = self._fitness(x, legal, plan)
        self.evaluations_used += 1
        best_x, best_score = x.copy(), float(score)
        # Temperature from the model's own scale, not a tuned constant.
        scale = max(1e-6, float(score))
        temperature, cooling = scale * .5, (1e-3 / .5) ** (1. / max(1, self.evaluations - 1))
        sigma = .25 * (high - low)
        for _ in range(self.evaluations - 1):
            proposal = np.clip(x + rng.normal(0., 1., 2) * sigma, low, high)
            value = self._fitness(proposal, legal, plan)
            self.evaluations_used += 1
            delta = value - score
            if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                x, score = proposal, value
                if value < best_score:
                    best_x, best_score = proposal.copy(), float(value)
            temperature *= cooling
        return self._finish(best_x, legal, plan)

    # ---- differential evolution -------------------------------------------
    def _differential_evolution(self, legal, plan, rng):
        population, rounds = self._population_rounds()
        low, high = self._bounds(legal)
        x = self._sample(legal, rng, population)
        score = np.array([self._fitness(item, legal, plan) for item in x])
        self.evaluations_used += population
        F, CR = .6, .7
        for _ in range(rounds - 1):
            for i in range(population):
                a, b, c = rng.choice(population, 3, replace=False)
                mutant = np.clip(x[a] + F * (x[b] - x[c]), low, high)
                cross = rng.random(2) < CR
                trial = np.where(cross, mutant, x[i])
                value = self._fitness(trial, legal, plan)
                self.evaluations_used += 1
                if value <= score[i]:
                    x[i], score[i] = trial, value
        return self._finish(x[int(np.argmin(score))], legal, plan)

    # ---- genetic algorithm ------------------------------------------------
    def _genetic(self, legal, plan, rng):
        population, rounds = self._population_rounds()
        low, high = self._bounds(legal)
        x = self._sample(legal, rng, population)
        score = np.array([self._fitness(item, legal, plan) for item in x])
        self.evaluations_used += population
        for _ in range(rounds - 1):
            order = np.argsort(score)
            children = []
            while len(children) < population - 2:
                i, j, k, l = rng.choice(population, 4, replace=False)
                first = x[i] if score[i] <= score[j] else x[j]
                second = x[k] if score[k] <= score[l] else x[l]
                alpha = rng.random(2)
                child = alpha * first + (1 - alpha) * second
                if rng.random() < .3:
                    child = child + rng.normal(0., .1, 2) * (high - low)
                children.append(np.clip(child, low, high))
            x = np.vstack([x[order[:2]]] + children)
            score = np.array([self._fitness(item, legal, plan) for item in x])
            self.evaluations_used += population
        return self._finish(x[int(np.argmin(score))], legal, plan)

    def state(self):
        return dict(method=self.method_id, seed=self.seed,
                    evaluations=self.evaluations, calls=self.calls)

    def restore(self, state):
        if state['method'] != self.method_id:
            raise ValueError('Resume contract mismatch')
        self.calls = state['calls']


def build_metaheuristic(method_id, targets, seed, evaluations=60):
    policy = MetaheuristicPolicy(method_id, seed, evaluations)
    policy.targets = list(targets)
    return policy
