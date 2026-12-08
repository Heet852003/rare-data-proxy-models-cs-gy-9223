# RareData final experiment results

We compared random, uncertainty, and cluster-adaptive sampling on Banking77
wrong exchange rates, Jigsaw threats, and CUAD non-compete passages. Each
method received 200, 500, or 1,000 GPT-6 Luna labels per run. We repeated each
setting with seeds 42, 43, and 44 on the same data splits. A class-weighted
logistic regression learned from the selected training embeddings and Luna
labels. We measured positive-class precision, recall, and F1 against the human
labels on the held-out test sets.

## Evaluation metrics

A **true positive** (TP) is a human-positive test row the classifier flags.
A **false positive** (FP) is a human-negative row it flags. A **false
negative** (FN) is a human-positive row it misses. A **true negative** (TN)
is a human-negative row it leaves unflagged. The positive class is specific
to each dataset: a wrong exchange rate on a card payment, a threat, or a
non-compete restriction.

| Metric | Definition | Interpretation in this study |
|---|---|---|
| Accuracy | (TP + TN) / all rows | Jigsaw reached 98.69% with 500-label uncertainty sampling, while predicting no on every row would reach 99.70% and catch zero threats. Accuracy mainly reflects the large negative class. |
| Precision | TP / (TP + FP) | About 89% of Banking77 flags were correct at the same setting, compared with 14% for Jigsaw and 7% for CUAD. Low precision means a reviewer would spend most of their time on false alarms. |
| Recall (sensitivity) | TP / (TP + FN) | The classifier recovered 95% of Banking77 positives, 61% of Jigsaw threats, and 35% of CUAD positives on average. Recall answers how much of the target class the filter retrieves. |
| F1 | Harmonic mean of precision and recall | Jigsaw's mean F1 was .222 despite 61% recall because precision was low. Banking77 reached .921 by maintaining both high precision and high recall. |
| Specificity | TN / (TN + FP) | Jigsaw correctly rejected about 98.81% of negative comments. The remaining 1.19% still represents hundreds of comments because the test set has 31,768 negatives. |
| False-positive rate | FP / (FP + TN) | CUAD flagged 3.89% of otherwise negative passages, or about 256 false alarms per run. This rate expresses the burden created by errors on the negative class. |
| Balanced accuracy | Mean of recall and specificity | Each class contributes equally. On CUAD it was 65.70% even though ordinary accuracy was 95.64%, reflecting the weak recovery of positives. An always-no classifier scores 50% on this metric when both classes are present. |
| Matthews correlation coefficient (MCC) | Correlation between binary predictions and labels, using all four confusion counts | It ranges from −1 for complete reversal to +1 for perfect agreement. A value near zero indicates little association. Banking77's .921 indicates strong agreement, while Jigsaw's .282 and CUAD's .138 show much weaker agreement. |

## Held-out results

The table shows mean test F1 across the three seeds, with sample standard
deviation in parentheses. All 81 classifiers trained and produced scores.
The reported spread describes variation across three seeds.

| Dataset | Label budget | Random | Uncertainty | Cluster |
|---|---:|---:|---:|---:|
| Banking77 | 200 | .591 (.082) | **.912 (.014)** | .579 (.075) |
| Banking77 | 500 | .569 (.058) | **.921 (.012)** | .825 (.082) |
| Banking77 | 1,000 | .565 (.092) | .844 (.033) | **.844 (.105)** |
| Jigsaw | 200 | .000 (.000) | **.171 (.109)** | .000 (.000) |
| Jigsaw | 500 | .082 (.019) | **.222 (.042)** | .058 (.042) |
| Jigsaw | 1,000 | .071 (.010) | **.202 (.028)** | .088 (.038) |
| CUAD | 200 | .055 (.020) | **.089 (.025)** | .064 (.012) |
| CUAD | 500 | .060 (.011) | **.111 (.003)** | .062 (.006) |
| CUAD | 1,000 | .059 (.010) | **.098 (.013)** | .065 (.012) |

Uncertainty led eight of nine comparisons. At 1,000 labels on Banking77, its
mean F1 was .84373 and cluster sampling reached .84392, a difference of less
than .0002. At 500 labels on Banking77, cluster sampling collected a mean
81.7 Luna-positive labels compared with uncertainty sampling's 40.7, while
uncertainty produced the higher test F1. In this experiment, collecting more
Luna-positive labels did not always improve the classifier.

## Detailed test metrics across all settings

Each row averages three scored runs (seeds 42, 43, and 44). All
three tables together summarize the same 81 runs as the F1 table.
F1 and MCC are shown as decimals. Other metrics are percentages.

### Banking77

**Test positives:** 41 of 2,615. **Always-no accuracy:** 98.43%.

| Label budget | Method | Accuracy | Precision | Recall | F1 | Specificity | False-positive rate | Balanced accuracy | MCC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | Random | 98.00% | 44.04% | 91.06% | 0.591 | 98.11% | 1.89% | 94.58% | 0.624 |
| 200 | Uncertainty | 99.72% | 90.03% | 92.68% | 0.912 | 99.83% | 0.17% | 96.26% | 0.911 |
| 200 | Cluster | 98.61% | 58.14% | 65.04% | 0.579 | 99.15% | 0.85% | 82.09% | 0.591 |
| 500 | Random | 97.86% | 41.97% | 89.43% | 0.569 | 97.99% | 2.01% | 93.71% | 0.603 |
| 500 | Uncertainty | 99.75% | 89.35% | 95.12% | 0.921 | 99.82% | 0.18% | 97.47% | 0.921 |
| 500 | Cluster | 99.39% | 79.01% | 87.80% | 0.825 | 99.57% | 0.43% | 93.69% | 0.827 |
| 1,000 | Random | 97.63% | 40.68% | 94.31% | 0.565 | 97.68% | 2.32% | 96.00% | 0.609 |
| 1,000 | Uncertainty | 99.43% | 73.90% | 98.37% | 0.844 | 99.44% | 0.56% | 98.91% | 0.850 |
| 1,000 | Cluster | 99.41% | 78.32% | 93.50% | 0.844 | 99.51% | 0.49% | 96.50% | 0.849 |

### Jigsaw threats

**Test positives:** 94 of 31,862. **Always-no accuracy:** 99.70%.

| Label budget | Method | Accuracy | Precision | Recall | F1 | Specificity | False-positive rate | Balanced accuracy | MCC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | Random | 99.57% | 0.00% | 0.00% | 0.000 | 99.87% | 0.13% | 49.93% | -0.001 |
| 200 | Uncertainty | 98.98% | 12.38% | 35.11% | 0.171 | 99.17% | 0.83% | 67.14% | 0.196 |
| 200 | Cluster | 99.68% | 0.00% | 0.00% | 0.000 | 99.97% | 0.03% | 49.99% | -0.001 |
| 500 | Random | 98.34% | 5.09% | 24.82% | 0.082 | 98.56% | 1.44% | 61.69% | 0.104 |
| 500 | Uncertainty | 98.69% | 13.68% | 60.64% | 0.222 | 98.81% | 1.19% | 79.72% | 0.282 |
| 500 | Cluster | 98.38% | 3.61% | 24.47% | 0.058 | 98.60% | 1.40% | 61.53% | 0.083 |
| 1,000 | Random | 95.87% | 3.82% | 52.84% | 0.071 | 96.00% | 4.00% | 74.42% | 0.132 |
| 1,000 | Uncertainty | 98.46% | 12.04% | 64.89% | 0.202 | 98.56% | 1.44% | 81.73% | 0.274 |
| 1,000 | Cluster | 97.02% | 4.82% | 52.13% | 0.088 | 97.15% | 2.85% | 74.64% | 0.151 |

### CUAD non-compete

**Test positives:** 51 of 6,624. **Always-no accuracy:** 99.23%.

| Label budget | Method | Accuracy | Precision | Recall | F1 | Specificity | False-positive rate | Balanced accuracy | MCC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | Random | 89.38% | 2.94% | 41.18% | 0.055 | 89.76% | 10.24% | 65.47% | 0.087 |
| 200 | Uncertainty | 96.69% | 5.71% | 22.22% | 0.089 | 97.27% | 2.73% | 59.74% | 0.098 |
| 200 | Cluster | 93.58% | 3.66% | 28.76% | 0.064 | 94.08% | 5.92% | 61.42% | 0.083 |
| 500 | Random | 85.17% | 3.17% | 60.78% | 0.060 | 85.36% | 14.64% | 73.07% | 0.114 |
| 500 | Uncertainty | 95.64% | 6.74% | 35.29% | 0.111 | 96.11% | 3.89% | 65.70% | 0.138 |
| 500 | Cluster | 87.36% | 3.30% | 54.25% | 0.062 | 87.62% | 12.38% | 70.93% | 0.110 |
| 1,000 | Random | 81.99% | 3.10% | 72.55% | 0.059 | 82.07% | 17.93% | 77.31% | 0.124 |
| 1,000 | Uncertainty | 92.84% | 5.42% | 49.67% | 0.098 | 93.17% | 6.83% | 71.42% | 0.146 |
| 1,000 | Cluster | 86.66% | 3.45% | 58.17% | 0.065 | 86.89% | 13.11% | 72.53% | 0.117 |

- [Per-run scores and usage](summary.csv)
- [Aggregate metrics](aggregate.csv)
- [F1 chart](f1.png)

## Failure analysis

The [separate failure analysis](failure-analysis.md) compares Luna with
the human labels at all three budgets, and examines
individual label disagreements and classifier errors. It also reports a
controlled label-swap diagnostic on validation data.

## Reproduce

Configure the data, API, and model using the [project README](../../README.md).
Use GPT-6 Luna and the default classifier settings. Run the full grid with
the command below, then pass the resulting run directory to the summary script.
If the grid runs in multiple invocations, pass the nonoverlapping run
directories together.

```powershell
py scripts/run_experiment.py --dataset all --labels api --seeds 42 43 44 --max-api-requests 46000
py scripts/summarize_results.py "results/api/<run-id>" --output reports/luna
```
