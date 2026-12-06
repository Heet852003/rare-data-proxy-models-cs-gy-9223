"""Cluster-adaptive sampling with Thompson sampling over clusters (LTS-inspired)."""
import hashlib

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

from src.sampling.base import check_inputs, round_rng, unseen_positions


class ClusterBanditSampler:
    """Treat each cluster of the training pool as a bandit arm.

    1. Cluster the whole training pool once per (pool, seed) with k-means.
    2. Each cluster has a Beta(prior_alpha + positives, prior_beta + negatives) posterior
       over its positive rate. Labeler errors do not update it.
    3. For every pick in a batch: with probability `exploration`, choose a random cluster
       that still has unseen rows; otherwise draw one rate per cluster from its posterior
       and choose the highest. Then take a uniformly random unseen row from that cluster.

    The exploration step and the Beta prior keep every non-empty cluster reachable, so a
    cluster whose first labels were negative is never hidden permanently.
    """

    name = 'cluster_bandit'
    minibatch_threshold = 20_000

    def __init__(self, n_clusters=20, exploration=0.1, prior_alpha=1.0, prior_beta=1.0):
        if n_clusters < 1:
            raise ValueError('n_clusters must be at least 1')
        if not 0.0 <= exploration <= 1.0:
            raise ValueError('exploration must be between 0 and 1')
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError('Beta prior parameters must be positive')
        self.n_clusters = n_clusters
        self.exploration = exploration
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self._cache_key = None
        self._assignments = None
        self.last_picks = []

    def settings(self):
        return {'method': self.name, 'n_clusters': self.n_clusters,
                'exploration': self.exploration, 'prior_alpha': self.prior_alpha,
                'prior_beta': self.prior_beta, 'clustering': 'kmeans',
                'within_cluster': 'uniform_random'}

    def clusters(self, pool_ids, vectors, seed):
        """Cluster index for each pool position (cached per pool and seed)."""
        digest = hashlib.sha256('\n'.join(pool_ids).encode('utf-8')).hexdigest()
        key = (digest, vectors.shape, seed, self.n_clusters)
        if key != self._cache_key:
            k = min(self.n_clusters, len(pool_ids))
            data = np.asarray(vectors, dtype=np.float64)
            if len(pool_ids) > self.minibatch_threshold:
                model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3,
                                        batch_size=4096)
            else:
                model = KMeans(n_clusters=k, random_state=seed, n_init=10)
            self._assignments = model.fit_predict(data)
            self._cache_key = key
        return self._assignments

    def posterior(self, assignments, pool_ids, labels):
        k = int(assignments.max()) + 1
        positives = np.zeros(k)
        negatives = np.zeros(k)
        for cluster, row_id in zip(assignments, pool_ids):
            value = labels.get(row_id)
            if value == 1:
                positives[cluster] += 1
            elif value == 0:
                negatives[cluster] += 1
        return self.prior_alpha + positives, self.prior_beta + negatives

    def select(self, pool_ids, vectors, labels, batch_size, seed):
        vectors = check_inputs(pool_ids, vectors, labels, batch_size)
        unseen = unseen_positions(pool_ids, labels)
        if len(unseen) == 0:
            return []
        assignments = self.clusters(pool_ids, vectors, seed)
        alpha, beta = self.posterior(assignments, pool_ids, labels)
        rng = round_rng(seed, labels)
        remaining = {}
        for position in unseen:
            remaining.setdefault(int(assignments[position]), []).append(int(position))
        chosen = []
        self.last_picks = []
        while len(chosen) < batch_size and remaining:
            open_clusters = np.array(sorted(remaining))
            if rng.random() < self.exploration:
                cluster = int(rng.choice(open_clusters))
                reason = 'explore'
            else:
                draws = rng.beta(alpha[open_clusters], beta[open_clusters])
                cluster = int(open_clusters[np.argmax(draws)])
                reason = 'thompson'
            members = remaining[cluster]
            position = members.pop(int(rng.integers(len(members))))
            if not members:
                del remaining[cluster]
            chosen.append(pool_ids[position])
            self.last_picks.append((cluster, reason))
        return chosen
