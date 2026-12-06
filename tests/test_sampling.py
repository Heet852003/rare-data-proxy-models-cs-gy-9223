from pathlib import Path

import numpy as np
import pytest

from src.data import load_embeddings, load_gold, load_rows
from src.proxy import ProxyClassifier, ProxyTrainingError, train_proxy
from src.sampling import (ClusterBanditSampler, RandomSampler, UncertaintySampler,
                          make_sampler, run_sampling)

SAMPLE = Path(__file__).parent / 'fixtures' / 'sample'
METHODS = [('random', {}), ('uncertainty', {'initial_size': 6}),
           ('cluster_bandit', {'n_clusters': 4})]


def sample_pool():
    ids = [row['row_id'] for row in load_rows(SAMPLE, 'train')]
    return ids, load_embeddings(SAMPLE, ids)


def fake_labeler(answers):
    """Temporary stand-in for the labeler: looks up training answers by ID."""
    return lambda ids: {row_id: answers[row_id] for row_id in ids}


def rare_pool(n=600, positives=12, dim=16, seed=0):
    """Synthetic pool with one tight group of rare positives."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=6.0, size=(10, dim))
    groups = rng.integers(1, 10, size=n)
    groups[:positives] = 0
    vectors = centers[groups] + rng.normal(size=(n, dim))
    ids = [f'row_{i:04d}' for i in range(n)]
    return ids, vectors, {row_id: int(i < positives) for i, row_id in enumerate(ids)}


@pytest.mark.parametrize('name,settings', METHODS)
def test_sampler_returns_unseen_pool_ids_reproducibly(name, settings):
    ids, vectors = sample_pool()
    gold = load_gold(SAMPLE, 'train')
    labels = {row_id: gold[row_id] for row_id in ids[:8]}
    labels[ids[8]] = None  # a labeler error is seen but not retried
    first = make_sampler(name, **settings).select(ids, vectors, labels, 5, seed=42)
    second = make_sampler(name, **settings).select(ids, vectors, labels, 5, seed=42)
    assert first == second
    assert len(first) == len(set(first)) == 5
    assert set(first) <= set(ids) - set(labels)


@pytest.mark.parametrize('name,settings', METHODS)
def test_loop_stays_within_budget_and_pool(name, settings):
    ids, vectors = sample_pool()
    run = run_sampling(make_sampler(name, **settings), ids, vectors,
                       fake_labeler(load_gold(SAMPLE, 'train')), budget=13, batch_size=4, seed=7)
    assert run.budget_used == 13
    sizes = [len(r['ids']) for r in run.rounds]
    assert all(0 < size <= 4 for size in sizes)
    if name != 'uncertainty':
        assert sizes == [4, 4, 4, 1]
    else:
        assert sizes[:2] == [4, 2]  # random start ends at exactly initial_size=6
    assert len(set(run.selected_ids)) == 13 and set(run.selected_ids) <= set(ids)

    full = run_sampling(make_sampler(name, **settings), ids, vectors,
                        fake_labeler(load_gold(SAMPLE, 'train')), budget=500, batch_size=3, seed=7)
    assert sorted(full.selected_ids) == sorted(ids)
    assert full.status == 'ok'


def test_samplers_read_vector_width_from_the_array():
    ids, vectors, answers = rare_pool(n=80, positives=8, dim=384)
    for name, settings in METHODS:
        run = run_sampling(make_sampler(name, **settings), ids, vectors,
                           fake_labeler(answers), budget=30, batch_size=10, seed=1)
        assert run.budget_used == 30


def test_random_is_nested_across_budgets_and_ignores_input_order():
    ids, vectors = sample_pool()
    labeler = fake_labeler(load_gold(SAMPLE, 'train'))
    small = run_sampling(RandomSampler(), ids, vectors, labeler, 5, 5, seed=42)
    large = run_sampling(RandomSampler(), ids, vectors, labeler, 12, 3, seed=42)
    assert large.selected_ids[:5] == small.selected_ids
    reversed_pick = RandomSampler().select(ids[::-1], vectors[::-1], {}, 5, seed=42)
    assert reversed_pick == small.selected_ids
    assert RandomSampler().select(ids, vectors, {}, 5, seed=43) != small.selected_ids


def test_vector_shape_must_match_pool():
    ids, vectors = sample_pool()
    with pytest.raises(ValueError):
        RandomSampler().select(ids, vectors[:-1], {}, 2, seed=1)
    with pytest.raises(ValueError):
        RandomSampler().select(ids, vectors, {ids[0]: 2}, 2, seed=1)


def test_errors_use_budget_but_are_not_labels():
    ids, vectors = sample_pool()
    gold = load_gold(SAMPLE, 'train')
    flaky = lambda batch: {row_id: (RuntimeError('timeout') if i == 0 else gold[row_id])
                           for i, row_id in enumerate(batch)}
    run = run_sampling(RandomSampler(), ids, vectors, flaky, budget=9, batch_size=3, seed=1)
    assert run.budget_used == 9
    assert run.errors == 3
    assert len(run.training_ids()) == 6
    assert all(run.labels[row_id] in (0, 1) for row_id in run.training_ids())


@pytest.mark.parametrize('bad', [None, 0.0, True, '1', {'error': 'x'}])
def test_non_integer_answers_become_errors(bad):
    ids, vectors = sample_pool()
    run = run_sampling(RandomSampler(), ids, vectors, lambda b: {r: bad for r in b}, 4, 4, 1)
    assert run.status == 'no_labels' and run.errors == 4


def test_one_class_run_is_recorded_not_rescued():
    ids, vectors, _ = rare_pool(n=100, positives=5)
    run = run_sampling(UncertaintySampler(initial_size=5), ids, vectors,
                       lambda batch: {row_id: 0 for row_id in batch}, 20, 5, seed=3)
    assert run.status == 'one_class'
    assert run.budget_used == 20  # kept exploring instead of stopping
    result = train_proxy(vectors[:20], [0] * 20)
    assert result.status == 'one_class' and result.model is None


def test_uncertainty_starts_random_then_picks_closest_to_half():
    ids, vectors = sample_pool()
    gold = load_gold(SAMPLE, 'train')
    sampler = UncertaintySampler(initial_size=6)
    first = sampler.select(ids, vectors, {}, 10, seed=42)
    assert sampler.last_mode == 'initial_random'
    assert first == RandomSampler().select(ids, vectors, {}, 6, seed=42)

    labels = {row_id: gold[row_id] for row_id in first}
    assert set(labels.values()) == {0, 1}
    picked = sampler.select(ids, vectors, labels, 3, seed=42)
    assert sampler.last_mode == 'uncertainty'
    proxy = ProxyClassifier(seed=42).fit(vectors[[ids.index(r) for r in labels]],
                                         list(labels.values()))
    unseen = [r for r in ids if r not in labels]
    distance = np.abs(proxy.predict_proba(vectors[[ids.index(r) for r in unseen]]) - 0.5)
    expected = sorted(distance)[:3]
    got = sorted(distance[[unseen.index(r) for r in picked]])
    assert np.allclose(got, expected)


def test_uncertainty_keeps_exploring_with_one_class():
    ids, vectors = sample_pool()
    sampler = UncertaintySampler(initial_size=2)
    labels = {row_id: 0 for row_id in ids[:4]}
    picked = sampler.select(ids, vectors, labels, 3, seed=1)
    assert sampler.last_mode == 'one_class_random' and len(picked) == 3


def test_cluster_bandit_keeps_exploring_clusters_with_negative_labels():
    ids, vectors, _ = rare_pool(n=400)
    sampler = ClusterBanditSampler(n_clusters=10, exploration=0.2)
    clusters = sampler.clusters(ids, vectors, seed=5)
    hot = clusters[0]
    labels = {}
    for cluster in set(clusters.tolist()) - {hot}:
        members = [ids[i] for i in np.flatnonzero(clusters == cluster)][:5]
        labels.update({row_id: 0 for row_id in members})
    labels.update({ids[i]: 1 for i in np.flatnonzero(clusters == hot)[:3]})
    picks = sampler.select(ids, vectors, labels, 100, seed=5)
    chosen = {clusters[ids.index(row_id)] for row_id in picks}
    assert hot in chosen
    assert len(chosen - {hot}) >= 3  # negative clusters still get explored
    assert any(reason == 'explore' for _, reason in sampler.last_picks)


def test_cluster_bandit_prefers_clusters_with_positives():
    ids, vectors, answers = rare_pool(n=600, positives=12)
    found = {'random': [], 'cluster_bandit': []}
    for seed in (42, 43, 44):
        for name in found:
            sampler = make_sampler(name, **({'n_clusters': 10} if name != 'random' else {}))
            run = run_sampling(sampler, ids, vectors, fake_labeler(answers), 120, 10, seed)
            found[name].append(run.positives_found)
    assert sum(found['cluster_bandit']) > sum(found['random'])


def test_proxy_is_reproducible_and_returns_probabilities():
    ids, vectors = sample_pool()
    gold = load_gold(SAMPLE, 'train')
    y = [gold[row_id] for row_id in ids]
    test_ids = [row['row_id'] for row in load_rows(SAMPLE, 'test')]
    test_vectors = load_embeddings(SAMPLE, test_ids)
    a = ProxyClassifier(seed=42).fit(vectors, y)
    b = train_proxy(vectors, y, seed=42).model
    probs = a.predict_proba(test_vectors)
    assert probs.shape == (len(test_ids),)
    assert np.all((probs >= 0) & (probs <= 1))
    assert np.array_equal(probs, b.predict_proba(test_vectors))
    assert set(a.predict(test_vectors)) <= {0, 1}
    assert a.settings()['class_weight'] == 'balanced' and a.settings()['n_features'] == 8


def test_proxy_rejects_one_class_and_bad_shapes():
    with pytest.raises(ProxyTrainingError):
        ProxyClassifier().fit(np.zeros((4, 3)), [1, 1, 1, 1])
    proxy = ProxyClassifier().fit(np.eye(4), [0, 1, 0, 1])
    with pytest.raises(ValueError):
        proxy.predict_proba(np.zeros((2, 5)))
    with pytest.raises(ValueError):
        ProxyClassifier(threshold=1.5)
