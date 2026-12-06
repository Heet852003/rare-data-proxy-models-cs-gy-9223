"""Shared checks for samplers. See experiments/sampling_interface.md."""
import numpy as np


def check_inputs(pool_ids, vectors, labels, batch_size):
    if batch_size < 1:
        raise ValueError('batch_size must be at least 1')
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or vectors.shape[0] != len(pool_ids):
        raise ValueError('vectors must have one row per pool ID')
    if len(set(pool_ids)) != len(pool_ids):
        raise ValueError('pool_ids contains duplicates')
    for value in labels.values():
        if value not in (0, 1, None):
            raise ValueError('labels must be 0, 1, or None (labeler error)')
    return vectors


def unseen_positions(pool_ids, labels):
    """Positions in pool_ids whose IDs have not been requested yet."""
    return np.array([i for i, row_id in enumerate(pool_ids) if row_id not in labels], dtype=int)


def labeled_positions(pool_ids, labels):
    """Positions and answers for rows with a 0/1 label (errors are skipped)."""
    positions, answers = [], []
    for i, row_id in enumerate(pool_ids):
        value = labels.get(row_id)
        if value in (0, 1):
            positions.append(i)
            answers.append(value)
    return np.array(positions, dtype=int), np.array(answers, dtype=int)


def round_rng(seed, labels):
    """A generator that is reproducible for a seed and labeling history length."""
    return np.random.default_rng([seed, len(labels)])
