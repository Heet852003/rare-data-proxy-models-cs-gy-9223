"""Budgeted select-then-label loop shared by all samplers."""
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SamplingRun:
    method: str
    seed: int
    budget: int
    batch_size: int
    selected_ids: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)
    rounds: list = field(default_factory=list)
    sampling_seconds: float = 0.0
    labeling_seconds: float = 0.0
    status: str = 'ok'

    @property
    def budget_used(self):
        return len(self.selected_ids)

    @property
    def positives_found(self):
        return sum(1 for value in self.labels.values() if value == 1)

    @property
    def errors(self):
        return sum(1 for value in self.labels.values() if value is None)

    def training_ids(self):
        """IDs with a 0/1 answer, in request order, for fitting the proxy."""
        return [row_id for row_id in self.selected_ids if self.labels[row_id] in (0, 1)]

    def summary(self):
        return {'method': self.method, 'seed': self.seed, 'budget': self.budget,
                'batch_size': self.batch_size, 'budget_used': self.budget_used,
                'positives_found': self.positives_found, 'errors': self.errors,
                'status': self.status, 'sampling_seconds': self.sampling_seconds,
                'labeling_seconds': self.labeling_seconds, 'selected_ids': self.selected_ids}


def run_sampling(sampler, pool_ids, vectors, label_fn, budget, batch_size, seed):
    """Select and label until the budget or the pool runs out.

    `label_fn(ids)` returns {row_id: 0 | 1 | error}. Anything other than the integers
    0 and 1 is stored as None (an error) and still uses budget. Status is `ok` when both
    classes were found, `one_class` when only one was, and `no_labels` when every request
    failed. A one-class run is a recorded failure; nothing is added to rescue it.
    """
    if budget < 1 or batch_size < 1:
        raise ValueError('budget and batch_size must be at least 1')
    pool_ids = list(pool_ids)
    pool = set(pool_ids)
    run = SamplingRun(getattr(sampler, 'name', type(sampler).__name__), seed, budget, batch_size)
    while run.budget_used < min(budget, len(pool_ids)):
        size = min(batch_size, budget - run.budget_used)
        start = time.perf_counter()
        ids = sampler.select(pool_ids, vectors, dict(run.labels), size, seed)
        run.sampling_seconds += time.perf_counter() - start
        _check_selection(ids, pool, run.labels, size)
        if not ids:
            break
        start = time.perf_counter()
        answers = label_fn(list(ids))
        run.labeling_seconds += time.perf_counter() - start
        for row_id in ids:
            run.labels[row_id] = _answer(answers.get(row_id))
        run.selected_ids.extend(ids)
        run.rounds.append({'round': len(run.rounds), 'ids': list(ids),
                           'positives': sum(run.labels[row_id] == 1 for row_id in ids)})
    found = {value for value in run.labels.values() if value is not None}
    run.status = 'ok' if found == {0, 1} else ('no_labels' if not found else 'one_class')
    return run


def _answer(value):
    """0 or 1 for a valid label; None for anything else (errors, missing, bools, floats)."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) \
            and value in (0, 1):
        return int(value)
    return None


def _check_selection(ids, pool, labels, size):
    if len(ids) > size:
        raise RuntimeError(f'Sampler returned {len(ids)} IDs for a batch of {size}')
    if len(set(ids)) != len(ids):
        raise RuntimeError('Sampler returned duplicate IDs')
    outside = [row_id for row_id in ids if row_id not in pool]
    if outside:
        raise RuntimeError(f'Sampler returned IDs outside the pool: {outside[:3]}')
    repeated = [row_id for row_id in ids if row_id in labels]
    if repeated:
        raise RuntimeError(f'Sampler returned already requested IDs: {repeated[:3]}')
