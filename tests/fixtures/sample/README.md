# Sample inputs

These 30 rows and eight-dimensional vectors are artificial. Use them to connect the data, sampler, and labeler interfaces, not to report results.

- `rows.jsonl`: IDs, text, dataset, and split. No answers.
- `gold_labels.csv`: separate answer lookup. A fake labeler should expose training answers only.
- `embeddings.npy` and `embedding_ids.json`: vectors and their exact row order.
- `splits.json`: 20 training, 5 validation, and 5 test IDs.

Both classes are present in each split. The real embedding dimension is 384; read the array shape instead of assuming eight.

To regenerate: `python scripts/make_sample.py`.
