# Data handoff

Heet's part ends at prepared data and embeddings. Sampling, model fitting, LLM labeling, and the experiment runner belong to the other components.

## Start with the sample

The committed sample is in `tests/fixtures/sample/`. Each text row has:

```json
{"row_id":"sample_001","text":"...","dataset":"sample","split":"train"}
```

The three split names are `train`, `validation`, and `test`. Real datasets add `source_id`, `source_split`, and `group_id`. Treat IDs as strings. These source fields are for tracing and checking records, not model features.

The array in `embeddings.npy` has its own ordered IDs in `embedding_ids.json`. Never assume file position equals a row ID. `load_embeddings(folder, requested_ids)` selects and orders the vectors for you. Read the number of columns from the array; the sample has eight, the real data 384.

## What Rohith can use now

Load training rows and their vectors. Use only those IDs as the candidate pool. A sampler returns unseen IDs, not answers. The sample's separate training-answer lookup is enough to test selection and retraining before the real labeler exists.

## What Riddhi can use now

Load the same rows and vectors into the runner. A fake labeler can look up selected training IDs in `gold_labels.csv`. Keep its output interface the same as the planned API labeler. Use a simple temporary sampler until Rohith's version is ready.

Do not expose the entire gold lookup to the sampler, proxy, or real API prompt. Explicitly choose a split when reading gold labels. Test answers are for evaluation only. The fake labeler and artificial vectors are development inputs, not an alternative experimental result.

## Replace the sample with real data

Run `python scripts/prepare_data.py`, then point the component at `data/processed/<dataset>`. The row and vector interfaces stay the same. All methods use the same split seed and prepared data. Vary the sampler seed separately.

The source label and the team's semantic predicate will not always agree with an LLM response. Gold answers remain the evaluation target; do not overwrite them with LLM labels. Keep model labels in the runner's own cache keyed by dataset version, row ID, predicate, model, and prompt version.
