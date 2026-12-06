# Sampler and proxy interface

This is the agreement between the sampling code (Rohith) and the runner (Riddhi). Change it only after both agree.

## Sampler

Every sampler is an object with one method:

```python
selected_ids = sampler.select(pool_ids, vectors, labels, batch_size, seed)
```

| Argument | Type | Meaning |
| --- | --- | --- |
| `pool_ids` | `list[str]` | Eligible **training** row IDs. Never validation or test IDs. |
| `vectors` | `np.ndarray`, shape `(len(pool_ids), d)` | Row `i` belongs to `pool_ids[i]`. Read `d` from the array. Use `load_embeddings(folder, pool_ids)` to build it. |
| `labels` | `dict[str, int \| None]` | Every ID requested so far. `0`/`1` are labeler answers; `None` means the labeler returned an error. Errored IDs count as seen and are not selected again. Never pass gold labels here except in a run marked as simulated. |
| `batch_size` | `int` | How many IDs to return. |
| `seed` | `int` | The run seed. The same inputs and seed always give the same output. |

It returns a `list[str]` of at most `batch_size` distinct IDs from `pool_ids` that are not keys of `labels`. It returns an empty list only when no unseen rows remain. A batch may be shorter than asked: uncertainty sampling stops its random start at exactly `initial_size` rows so the first proxy is trained on that sample. Callers should keep asking until the budget is spent. Samplers never call the labeler and never see answers other than `labels`.

Create samplers by name:

```python
from src.sampling import make_sampler
sampler = make_sampler('random')                      # baseline
sampler = make_sampler('uncertainty', initial_size=100)
sampler = make_sampler('cluster_bandit', n_clusters=20, exploration=0.1)
```

## Labeling loop (optional helper)

`run_sampling(sampler, pool_ids, vectors, label_fn, budget, batch_size, seed)` in `src/sampling/loop.py` repeats `select` → `label_fn` until the budget or pool is used up. `label_fn(ids)` must return `{row_id: 0 | 1 | error}`; anything other than the integers 0 and 1 is stored as an error (`None`). Every requested ID counts against the budget, including errors and cached answers. The runner may use this helper or its own loop with the same rules.

It returns a `SamplingRun` with `selected_ids` (in request order), `labels`, `rounds`, `budget_used`, `positives_found`, `errors`, `sampling_seconds`, `labeling_seconds`, and `status` (`ok`, `one_class`, or `no_labels`).

## Proxy

```python
from src.proxy import ProxyClassifier, ProxyTrainingError
proxy = ProxyClassifier(seed=42)          # class-weighted logistic regression
proxy.fit(train_vectors, train_labels)    # raises ProxyTrainingError if only one class
probs = proxy.predict_proba(test_vectors) # positive-class probability, shape (n,)
preds = proxy.predict(test_vectors)       # 0/1 using proxy.threshold (default 0.5)
proxy.settings()                          # dict to save with the run
```

Or, without exceptions: `train_proxy(vectors, labels, seed)` returns a `ProxyResult` with `status` (`ok` or `one_class`), `model` (or `None`), `error`, and `train_seconds`. A one-class result is a recorded training failure; do not add gold positives to rescue it.

Tune `threshold` (and `C` if needed) on the validation split only.
