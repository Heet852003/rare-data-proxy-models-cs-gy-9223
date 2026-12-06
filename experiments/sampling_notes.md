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

## Simulated-label check on the prepared data (not the LLM comparison)

Command: `python scripts/check_samplers.py`. The script uses gold training answers as the labeler. It sets batch 50, uncertainty `initial_size` to 20% of the budget, and uses 20 clusters with exploration 0.1. The proxy is scored on the validation split; the test split is not used. Outputs go to `results/simulated/` and are not committed.

Training pools: Banking77 has 9,149 rows with 145 positives (1.6%). Jigsaw threat has 111,514 rows with 329 positives (0.30%). CUAD non-compete has 21,423 rows with 173 positives (0.81%).

| Dataset | Budget | Method | Mean positives found (3 seeds) | Proxy failures | Mean val F1 (successful runs) |
|---|---|---|---|---|---|
| banking77 | 200 | random | 3.3 | 0/3 | 0.55 |
| banking77 | 200 | uncertainty | 23.7 | 0/3 | 0.88 |
| banking77 | 200 | cluster_bandit | 14.0 | 0/3 | 0.58 |
| banking77 | 500 | random | 7.3 | 0/3 | 0.58 |
| banking77 | 500 | uncertainty | 39.7 | 0/3 | 0.93 |
| banking77 | 500 | cluster_bandit | 106.7 | 0/3 | 0.83 |
| banking77 | 1000 | random | 14.3 | 0/3 | 0.58 |
| banking77 | 1000 | uncertainty | 56.3 | 0/3 | 0.92 |
| banking77 | 1000 | cluster_bandit | 135.0 | 0/3 | 0.82 |
| jigsaw_threat | 200 | random | 0.0 | 3/3 | n/a |
| jigsaw_threat | 200 | uncertainty | 0.0 | 3/3 | n/a |
| jigsaw_threat | 200 | cluster_bandit | 0.7 | 1/3 | 0.00 |
| jigsaw_threat | 500 | random | 0.3 | 2/3 | 0.00 |
| jigsaw_threat | 500 | uncertainty | 7.7 | 2/3 | 0.45 |
| jigsaw_threat | 500 | cluster_bandit | 2.0 | 1/3 | 0.12 |
| jigsaw_threat | 1000 | random | 1.7 | 1/3 | 0.12 |
| jigsaw_threat | 1000 | uncertainty | 43.0 | 1/3 | 0.41 |
| jigsaw_threat | 1000 | cluster_bandit | 3.3 | 1/3 | 0.30 |
| cuad_noncompete | 200 | random | 2.3 | 0/3 | 0.00 |
| cuad_noncompete | 200 | uncertainty | 5.0 | 0/3 | 0.00 |
| cuad_noncompete | 200 | cluster_bandit | 2.0 | 1/3 | 0.05 |
| cuad_noncompete | 500 | random | 5.0 | 0/3 | 0.03 |
| cuad_noncompete | 500 | uncertainty | 31.0 | 0/3 | 0.02 |
| cuad_noncompete | 500 | cluster_bandit | 5.7 | 0/3 | 0.03 |
| cuad_noncompete | 1000 | random | 9.7 | 0/3 | 0.07 |
| cuad_noncompete | 1000 | uncertainty | 69.7 | 0/3 | 0.07 |
| cuad_noncompete | 1000 | cluster_bandit | 10.3 | 0/3 | 0.06 |

Observations:
- **Banking77.** The positive intent forms one tight cluster. The bandit finds it and collects nearly every positive (135 of 145 at budget 1000). Uncertainty finds fewer positives but trains the best proxy, because it labels rows near the decision boundary. The bandit's sample is dominated by one cluster, which costs it boundary negatives.
- **Jigsaw threat.** At 0.3%, most runs fail if no positive turns up early. Random and uncertainty share the same random start, so a start without positives leaves uncertainty with nothing to learn from. Threats do not form a single k-means cluster, so the bandit's posteriors barely move and it behaves close to random. Uncertainty is the clear winner once its start contains a positive.
- **CUAD non-compete.** Uncertainty finds 7 times as many positives as random, but no proxy generalizes: validation F1 is at most 0.2 and there are only 27 validation positives. MiniLM embeddings of 256-word legal passages do not separate non-compete clauses linearly. This is an embedding or proxy limitation, not a sampling one, and it should be reported as such.

Next changes to try: choose rows within a cluster by proxy uncertainty instead of at random; combine bandit exploration with uncertainty picks; use fewer clusters at small budgets; tune the threshold on validation. Each must be tested on validation only.
