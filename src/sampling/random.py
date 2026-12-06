"""Random sampling baseline."""
import numpy as np

from src.sampling.base import check_inputs


class RandomSampler:
    """Uniform sampling without replacement.

    The pool is shuffled once per seed (after sorting IDs, so input order does not matter)
    and rows are taken in that order, skipping anything already requested. A smaller budget
    is therefore a prefix of a larger one with the same seed.
    """

    name = 'random'

    def settings(self):
        return {'method': self.name}

    def select(self, pool_ids, vectors, labels, batch_size, seed):
        check_inputs(pool_ids, vectors, labels, batch_size)
        order = np.random.default_rng(seed).permutation(len(pool_ids))
        ids = sorted(pool_ids)
        chosen = []
        for index in order:
            row_id = ids[index]
            if row_id not in labels:
                chosen.append(row_id)
                if len(chosen) == batch_size:
                    break
        return chosen
