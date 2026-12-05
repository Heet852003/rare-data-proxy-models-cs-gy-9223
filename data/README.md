# Preparing the data

Run these commands from the repository root with Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
python scripts/prepare_data.py
python scripts/check_data.py
```

On Windows, activate with `.venv\Scripts\activate`. For a CPU-only PyTorch installation, install `torch==2.15.0` from `https://download.pytorch.org/whl/cpu` before installing the requirements file.

The first run downloads the pinned dataset snapshots and embedding model. It prepares all three full datasets and computes embeddings on CPU. No API key is needed. Repeating the command checks the existing files and reuses them. To work without network access after the first run, add `--offline`.

If encoding stops, run the same command again. It checks the input hash, model settings, and completed vectors, then resumes from the last flushed batch in `embedding_progress.json`. An unmarked partial array is rejected instead of being overwritten. Resumed runs are marked `timing_complete: false`, because their wall-clock timing does not cover the whole preparation.

For one dataset:

```bash
python scripts/prepare_data.py --dataset banking77
```

To prepare text and splits before computing embeddings:

```bash
python scripts/prepare_data.py --skip-embeddings
```

The data split seed defaults to 42. Use this fixed split with all sampler seeds. To prepare a different split, use a separate directory, for example `--seed 43 --data-dir data/seed43`. Changing settings in an existing output directory is rejected rather than overwriting the team's inputs.

## Output files

Each dataset has a folder under `data/processed/`:

| File | Contents |
| --- | --- |
| `rows.jsonl` | ID, text, dataset, split, and source information; no answers |
| `gold_labels.csv` | Human-derived binary labels and original category, keyed by ID |
| `splits.json` | Fixed train, validation, and test IDs |
| `summary.json` | Counts, positive rates, and small-evaluation warnings |
| `metadata.json` | Source snapshots, download checksums, cleaning counts, settings, package versions, output checksums |
| `embeddings.npy` | Float32 unit vectors, one per row |
| `embedding_ids.json` | Exact row order of the vectors |
| `embeddings_meta.json` | Model revision, chunking settings, timings, dimensions, checksums |

`data/raw/` contains checked downloads; `data/model_cache/` contains the pinned model. These generated folders stay out of Git. Do not delete a bad cache silently: the checker names changed files so the problem can be inspected first. To rebuild, use a new `--data-dir` or move the affected generated dataset folder aside.

## Using the prepared files

```python
from src.data import load_rows, load_embeddings

folder = 'data/processed/banking77'
rows = load_rows(folder, split='train')
ids = [row['row_id'] for row in rows]
vectors = load_embeddings(folder, ids)
```

This returns vectors in the requested ID order. Labels are not included in either object. A simulated training labeler can explicitly call `load_gold(folder, split='train')`. Only evaluation should load test answers; use validation answers for tuning.

Run `python scripts/check_data.py` before handing files to another member. It checks file hashes, unique IDs and texts, split membership, source-group isolation, gold-label coverage, vector alignment, shape, and normalization.

## Small shared example

`tests/fixtures/sample/` is ready to use without downloading anything. It contains 30 artificial rows, a separate answer lookup, 20/5/5 splits, and eight-dimensional vectors. The real vectors have 384 columns. Use the sample to connect interfaces, never to report experiment results.

Regenerate it with `python scripts/make_sample.py`. See `experiments/data_contract.md` for the handoff to the sampling and runner components.

## GitHub checks

The data workflow runs the tests, prepares each dataset, checks the files, and checks offline cache reuse. Each successful dataset job saves a `data-<dataset>` artifact on the workflow run page. Extract its contents in the repository root, then run `python scripts/check_data.py` after all three artifacts are extracted. Artifacts are retained for 14 days.

To save the counts and hashes locally, run `python scripts/check_data.py --report experiments/data_checks.json`. This report is generated from the files on your machine.
