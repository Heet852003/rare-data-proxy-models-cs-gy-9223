# Dataset choices and preparation

We use one yes/no predicate per dataset. The raw snapshots and their SHA-256 checksums are fixed in `configs/datasets.json`. Gold answers come from the published human annotations, not from an LLM.

| Dataset | Positive predicate | Why it is included |
| --- | --- | --- |
| Banking77 | A card payment used the wrong exchange rate | A benchmark used in Chung et al.; one intent against the remaining intents |
| Jigsaw | The comment contains a threat of harm | Naturally rare positives |
| CUAD | The passage contains an annotated non-compete restriction | A legal distinction requiring more than a keyword match |

## Banking77

The source is [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`. The dataset card describes expert-generated intent labels and a CC BY 4.0 license. Label 17 is `card_payment_wrong_exchange_rate`.

We join the published train and test files, remove duplicate normalized text, and make our own fixed splits. This uses a benchmark from [Chung et al., Table 3](https://arxiv.org/html/2603.15970v1#S5.T3); it is not an exact replication of their prompt, encoder, or reported scores. Emotion was not selected because its dataset card lists machine-generated annotations.

## Jigsaw threats

The source task is [Jigsaw Toxic Comment Classification](https://huggingface.co/datasets/google/jigsaw_toxicity_pred). Downloads use the public CSV mirror [tasksource/jigsaw_toxicity](https://huggingface.co/datasets/tasksource/jigsaw_toxicity), revision `d72c9a21492fe5db98cebb029f4fb0ec20e78e30`, because the original card requires a manual Kaggle download. The mirror has the original 159,571 training comments and six labels. We use the human `threat` label only.

The annotations are released as CC0; the underlying Wikipedia comments retain their CC BY-SA 3.0 terms. No raw text is committed to this repository. The positive rate is left as observed after cleaning; we do not add or oversample positives to make the proxy train more easily.

## CUAD non-compete passages

The source is [The Atticus Project's CUAD v1](https://huggingface.co/datasets/theatticusproject/cuad), revision `a3c393f5d103fd0c516374e4fdff676c8176dcb1`, under CC BY 4.0. The release contains lawyer-annotated answer spans for contract review. The category descriptions are in the [CUAD readme](https://huggingface.co/datasets/theatticusproject/cuad/blob/main/CUAD_v1/CUAD%20v1%20ReadMe%20_%20Datasheet/CUAD_v1_README.txt).

We create 256-word passages at a 128-word stride, using text boundaries only. A passage is positive when it contains a complete annotated Non-Compete span. It is negative when it overlaps no such span. If it cuts through an annotated span, we exclude it rather than pretending that a partial clause is a reliable binary example. Answer offsets are checked against the exact source text before whitespace normalization.

These are labels derived from human spans, not independent human judgments of every passage. Long annotations may be omitted if no window contains them completely. Excluding cut-off spans changes the eligible corpus; results apply to this passage benchmark. Overlapping positive passages are correlated. Report contract counts as well as row counts, and use contracts as the resampling unit if calculating uncertainty intervals.

Passages from a contract always stay together. Text repeated across different contracts is removed entirely, preventing shared boilerplate from appearing in more than one split. The fixed split has 11 positive validation contracts and 22 positive test contracts, despite having more positive passage rows. Contract grouping does not detect every paraphrase or related agreement family, which remains a limitation.

## Common rules

Normalize Unicode with NFKC and collapse whitespace, but keep punctuation and case in the saved text. Use a case-folded version for duplicate checks and content-derived row IDs. Collapse matching duplicates, discard all copies of contradictory duplicates, and keep source IDs for traceability. This produces stable IDs independent of input order.

Use a 70/10/20 train/validation/test split with seed 42. For CUAD these percentages apply to source groups, so row proportions differ. Stratify groups by whether they contain a positive. Using gold labels to construct balanced evaluation partitions is separate from model training: neither the sampler nor the real labeler receives those answers. All sampler seeds reuse these fixed partitions.

A split without both classes is rejected. Validation or test splits with fewer than 20 positives are flagged rather than silently enlarged or rebalanced. Run `python scripts/check_data.py --report experiments/data_checks.json` to record the checked counts and hashes. The GitHub data artifacts include the report for each dataset.

## Embeddings

Use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It produces 384-dimensional vectors and is licensed under Apache 2.0. We run it on CPU with a 256-wordpiece input limit.

Long rows are divided into non-overlapping tokenizer chunks. Encode each chunk, average its unit vector using the chunk's token count as weight, and normalize the final row vector. This keeps all chunks in the representation instead of dropping the end of the text. It remains a simple aggregate of chunk representations, not a long-context model; the complete text is saved for the LLM labeler.

The cache records the input hash, pinned model, pooling rule, dimensions, package versions, and measured encoding time. Reusing a cache validates its IDs, checksums, finite values, and vector norms first. Saved timings are local measurements, not claims about another machine's performance.

Interrupted encoding runs keep a checkpoint after each flushed batch. On resumption, the input fingerprint, model settings, completed row count, vector shapes, and completed vector norms are checked. Resumed caches have `timing_complete: false`: wall-clock time covers the completion attempt, and batch timing includes recorded batches only. Do not treat these timings as the full embedding cost. The cached vectors remain usable for sampling and quality comparisons.
