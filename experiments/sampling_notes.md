# Sampling and proxy methods

Code: `src/sampling/`, `src/proxy.py`. Interface: [sampling_interface.md](sampling_interface.md). Tests: `tests/test_sampling.py`.

All three samplers choose only from the training pool, see only the labels the labeler has returned for rows they requested, and share the same total budget. Every requested row counts against that budget, including the initial random sample, labeler errors, and answers served from the label cache.

## Random (baseline)

The training IDs are sorted, then shuffled once with `numpy.random.default_rng(seed)`, and rows are taken in that order, skipping any already requested. Results do not depend on file order, and a budget of 200 is the first 200 rows of the budget-500 run with the same seed.

## Uncertainty sampling

1. Take the first `initial_size` rows from the random baseline's order, so the initial sample matches random sampling for that seed.
2. While the labels contain only one class, continue in random order. There is no proxy to train yet, so this is the "keep exploring within the budget" rule.
3. Otherwise, retrain the proxy from scratch on every 0/1 label collected so far, score all unseen training rows, and select the `batch_size` rows whose positive probability is closest to 0.5. Ties are broken randomly using the seed.

Setting: `initial_size` (default 100; choose about 10–20% of the budget and keep it the same across seeds). The random start ends at exactly `initial_size` rows, so the batch that crosses it is shorter than the others.

## Cluster-adaptive sampling (Thompson sampling over clusters)

Inspired by the LTS idea of treating strata as bandit arms and sampling more from strata that return positives.

1. Run k-means on the full training pool once per seed (`KMeans`, `n_init=10`; `MiniBatchKMeans` above 20,000 rows). Each cluster is an arm.
2. Each cluster has a posterior `Beta(1 + positives, 1 + negatives)`. Labeler errors do not update it.
3. For each row in a batch:
   - with probability `exploration` (default 0.1), choose a random cluster that still has unseen rows;
   - otherwise, draw one value from each open cluster's posterior and choose the cluster with the highest draw;
   - take a uniformly random unseen row from that cluster.

The uniform prior and the exploration step keep every non-empty cluster selectable. A cluster whose first few labels were negative still keeps a non-zero chance, which the tests check. Each pick is logged as `explore` or `thompson` in `sampler.last_picks`.

Settings: `n_clusters` (default 20), `exploration` (0.1), `prior_alpha` and `prior_beta` (1, 1).

Changes from the reference methods, to record in the report:
- Clusters come from k-means on embeddings, not from metadata or a learned stratification.
- Rows within a cluster are chosen at random rather than by proxy score. Ranking by proxy score inside a chosen cluster is an easy extension.
- Draws within a batch do not see the labels from the same batch. Labels update the posteriors between batches, so smaller batches adapt sooner.
- Cluster-bandit sampling has no random warm-up; the uniform prior and exploration rate do that job.

Before the final write-up, check these details against the reference paper's description of LTS.

## Proxy classifier

`ProxyClassifier` uses scikit-learn `LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000, random_state=seed)` on the raw embedding vectors. It returns positive-class probabilities and 0/1 predictions at `threshold` (default 0.5). `settings()` returns everything that should be saved with a run. Tune `threshold` and `C` on the validation split only.

If the collected labels contain only one class, `fit` raises `ProxyTrainingError`, and `train_proxy` returns `status='one_class'`. The run is saved as a training failure. Gold positives are never added to rescue it.

## Run status from `run_sampling`

| Status | Meaning |
| --- | --- |
| `ok` | Both classes found within the budget |
| `one_class` | The budget or pool ran out with only one class; record it as a training failure |
| `no_labels` | Every request returned an error |

## Checks (tests/test_sampling.py)

- Each sampler returns distinct, unseen, in-pool IDs, gives the same IDs for the same seed, and reads the vector width from the array (tested with 8 and 384 columns).
- The loop spends exactly the budget, stops when the pool runs out, and treats errors, `None`, floats, bools and strings as errors that still count against the budget.
- Random runs with the same seed are nested across budgets and do not depend on input order.
- Uncertainty sampling starts with the random order and then picks the rows closest to 0.5. It keeps exploring when only one class has been found.
- The cluster bandit keeps exploring clusters with negative labels and finds more positives than random on a synthetic rare-positive pool.
- The proxy gives identical results for the same seed, refuses one-class training, and checks the number of columns.

## Synthetic sanity check (not a result)

Synthetic pool: 2,000 rows and 20 positives forming one tight group. Budget 200, batch 20, seeds 42, 43 and 44.

| Method | Positives found | Status |
| --- | --- | --- |
| random | 0, 0, 1 | one_class, one_class, ok |
| uncertainty (initial 40) | 0, 0, 9 | one_class, one_class, ok |
| cluster_bandit (k=10) | 20, 20, 20 | ok, ok, ok |

This only shows the methods behave as intended on easy synthetic data. Real positives are unlikely to fall in one cluster this cleanly. The comparison must come from Riddhi's runs on the prepared datasets.
