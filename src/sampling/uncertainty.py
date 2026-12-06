"""Uncertainty sampling: label the rows the proxy is least sure about."""
import numpy as np

from src.proxy import ProxyClassifier
from src.sampling.base import check_inputs, labeled_positions, round_rng, unseen_positions
from src.sampling.random import RandomSampler


class UncertaintySampler:
    """Random start, then pick unseen rows with probability closest to 0.5.

    Until `initial_size` rows have been requested, and while the labels contain only one
    class, it samples at random (the same order as the random baseline for that seed).
    It retrains the proxy from scratch on every call, using only the `labels` given.
    """

    name = 'uncertainty'

    def __init__(self, initial_size=100, proxy_settings=None):
        if initial_size < 1:
            raise ValueError('initial_size must be at least 1')
        self.initial_size = initial_size
        self.proxy_settings = dict(proxy_settings or {})
        self.random = RandomSampler()
        self.last_mode = None

    def settings(self):
        return {'method': self.name, 'initial_size': self.initial_size,
                'proxy': self.proxy_settings}

    def select(self, pool_ids, vectors, labels, batch_size, seed):
        vectors = check_inputs(pool_ids, vectors, labels, batch_size)
        if len(labels) < self.initial_size:
            self.last_mode = 'initial_random'
            needed = min(batch_size, self.initial_size - len(labels))
            return self.random.select(pool_ids, vectors, labels, needed, seed)
        positions, answers = labeled_positions(pool_ids, labels)
        if len(set(answers.tolist())) < 2:
            # Only one class so far: keep exploring at random within the budget.
            self.last_mode = 'one_class_random'
            return self.random.select(pool_ids, vectors, labels, batch_size, seed)
        unseen = unseen_positions(pool_ids, labels)
        if len(unseen) == 0:
            return []
        proxy = ProxyClassifier(seed=seed, **self.proxy_settings)
        proxy.fit(vectors[positions], answers)
        distance = np.abs(proxy.predict_proba(vectors[unseen]) - 0.5)
        # Random tie-break, then stable sort by distance from 0.5.
        tie_break = round_rng(seed, labels).permutation(len(unseen))
        order = tie_break[np.argsort(distance[tie_break], kind='stable')]
        self.last_mode = 'uncertainty'
        return [pool_ids[i] for i in unseen[order[:batch_size]]]
