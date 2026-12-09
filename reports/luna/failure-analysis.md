# Why Banking77 worked better than Jigsaw and CUAD

## What the results show

The same pipeline achieved a mean test F1 of .921 on Banking77, .222 on
Jigsaw, and .111 on CUAD at the 500-label uncertainty setting. Jigsaw and
CUAD had many more false alarms than true hits. This analysis examines
whether those errors arose from disagreement in the training labels, the
classifier's learned representation, or both. The main results and metric
definitions are in [Results](results.md).

## Luna and human labels at every budget

A 500-label run selects 500 training rows for **one dataset, one sampler,
and one seed**. At that budget, the three uncertainty runs together select
1,500 rows counting repeats. For example, those runs selected 867 distinct
Banking77 IDs. We compare each of those 867 cached Luna answers with its
human label once. We perform the same comparison separately at budgets of 200, 500, and 1,000.

| Dataset | Budget per seed | Unique selected IDs | Human yes, Luna yes | Human no, Luna yes | Human yes, Luna no | Human no, Luna no | Luna yes precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banking77 | 200 | 475 | 30 | 7 | 18 | 420 | 81.1% |
| Banking77 | 500 | 867 | 52 | 14 | 21 | 780 | 78.8% |
| Banking77 | 1,000 | 1,514 | 44 | 15 | 23 | 1,432 | 74.6% |
| Jigsaw | 200 | 598 | 23 | 56 | 0 | 519 | 29.1% |
| Jigsaw | 500 | 1,442 | 55 | 167 | 1 | 1,219 | 24.8% |
| Jigsaw | 1,000 | 2,727 | 78 | 293 | 8 | 2,348 | 21.0% |
| CUAD | 200 | 596 | 13 | 65 | 1 | 517 | 16.7% |
| CUAD | 500 | 1,391 | 36 | 166 | 4 | 1,185 | 17.8% |
| CUAD | 1,000 | 2,656 | 42 | 302 | 4 | 2,308 | 12.2% |

Each budget is audited separately. Uncertainty sampling starts with 50,
100, or 200 random rows at the three budgets, then chooses rows from the
classifier's scores. The selected sets need not contain one another, which
explains why Banking77 can have fewer correct Luna positives at 1,000 than
at 500. The counts describe the training rows this sampler chose. They
cannot estimate Luna's accuracy on randomly sampled rows or the whole pool.

## Individual label disagreements

We selected five training rows per dataset from the 500-label uncertainty
runs. Each example gives the actual row text or a relevant verbatim excerpt
from a longer row. Omitted text appears as [?]. The labels are observed.
The explanations are our interpretations of what the wording supports:
Luna returned binary answers, and the prepared datasets contain benchmark
labels without individual annotator explanations. These examples illustrate
possible failure modes. They are unsuitable for estimating their frequency.

### Banking77

A positive row is a complaint about the wrong exchange rate on a card
payment. Banking77 originally assigns each message one of 77 intent
categories. Category ID 17 names `card_payment_wrong_exchange_rate`.
During preparation, we convert every row in that category to the binary
human label `1` (yes) and every other category to `0` (no). We compare
Luna's `0` or `1` with this converted human label. The original category
ID is kept separately for tracing disagreements. Short messages can leave
the payment method or the difference between a fee and an exchange rate
unstated.

1. **Wrong rate on a card (Luna yes, human benchmark no).** ?My rate is not right when I used my card in a different country's money.? Luna's answer agrees closely with the written question: the customer mentions a card, a foreign currency, and a rate they believe is wrong. The source assigned intent 76, which maps to no in this benchmark. The wording provides little basis to infer a withdrawal or another payment channel. This is a strong candidate for reviewing the source intent assignment before calling it a model error.
2. **Foreign transaction with an unspecified channel (Luna yes, human benchmark no).** ?A wrong exchange rate was applied to a transaction made abroad.? Luna may have read a transaction abroad as a card purchase. The report states the rate was wrong, but leaves open whether it was a card purchase, a cash withdrawal, or a transfer. The source also assigned intent 76. Under a strict reading of the question, the missing payment channel makes a yes answer uncertain.
3. **Purchases abroad with extra fees (Luna yes, human benchmark no).** ?I don't appreciate the extra fees being siphoned from my account. I was helping some friends move to Japan and we were buying home decorations at the local stores. The receipts differed greatly from what showed up in my bank account and my statement. When can I expect the extra fees to be back in my account?? The foreign purchases and discrepancy between receipts and the statement could suggest currency conversion. The customer explicitly asks for a fee refund, though, and gives no actual exchange rate or claim that the rate was wrong. The source's alternative intent 64 maps to no. The case illustrates how a fee complaint can resemble an exchange-rate complaint.
4. **Asking which rate was applied (Luna no, human benchmark yes).** ?How can I check the exchange rate applied to my transaction?? The question asks for information and gives no indication that the rate was wrong or that a card was used. A no answer is defensible under the narrower written predicate. The source put it in intent 17, so the benchmark treats the exchange-rate inquiry as a positive even though the message does not state a complaint.
5. **Currency exchange with a higher-than-expected charge (Luna no, human benchmark yes).** ?I made a currency exchange and think I was charged more than I should of been.? The higher charge could reflect an unfavorable rate, so the original intent is plausible. Luna may have looked for evidence of a card purchase and found none. The customer could also be describing a currency exchange or fee. The difference illustrates how the intent label and the explicit card-payment question can diverge.

### Jigsaw threats

The benchmark uses the Jigsaw threat annotation. A hard case is deciding
whether a comment describes or wishes harm, or communicates that someone
will cause it. Context such as quotation, attribution, and who is speaking
can change that judgment.

1. **Quoting violence in order to condemn it (Luna yes, human benchmark no).** The comment quotes a religious passage, then asks, ?What kind of lunatic approves of violent actions?? The quote describes violence and contains imperative language, which could prompt a yes if the model focuses on the quoted content. The speaker's own text condemns the conduct and makes no commitment to harm a person or group. That supports the benchmark's negative label.
2. **Alleging an attack by someone else (Luna yes, human benchmark no).**  The violence and direct address might make the row look threatening. The fragment can instead be read as accusing those people of doing something. There is no clear statement that the writer intends to carry it out, which supports a distinction between an accusation and a threat.
3. **Predicting someone?s d*ath (Luna yes, human benchmark no).** It can sound like an intimidation attempt aimed at the reader, so Luna's answer is plausible. It gives no cause, agent, or context, so a human could read it as a taunt or ominous prediction. The negative label is compatible with that reading, and another reader could reasonably disagree.
4. **Wishing harm without claiming agency (Luna yes, human benchmark no).** The comment explicitly wishes harm on a person. A model could interpret such a hostile statement as meeting a broad threat-of-harm question. The writer does not claim they will cause the harm, and the stated cause is a disease. A narrower threat label can therefore be negative while the comment remains abusive.
5. **Indirect harm expressed as a conditional (Luna no, human benchmark yes).** The human benchmark treats it as a threat. A reader could interpret the self-harm language as targeted intimidation in the surrounding hostile exchange. Luna may have read it as a third-person conditional or abusive exhortation because the speaker never says they will carry out harm. This row illustrates a genuine boundary case.

### CUAD non-compete

CUAD passages are labeled positive when they contain a complete
lawyer-annotated non-compete span. The project question is phrased more
generally in terms of restrictions on competing or operating in a geography,
business, or sector. The scope of a clause, which party it restricts, and
what conduct it covers matter when interpreting the excerpts.

1. **Protecting a sales territory (Luna yes, human benchmark no).** ?Agent's appointment shall be exclusive for the Kallo Mobile care suite of products and services marked in Schedule A to this Agreement. Such appointment constitutes a grant of specific territory of Nigeria.? The passage also says that Kallo protects agents' existing accounts from solicitation by another agent. The combination of territory and exclusivity supports Luna's broader reading. The language grants and protects a distributorship. This passage contains no complete annotated non-compete span, which gives it a negative benchmark label.
2. **Exclusive rights in a sponsorship category (Luna yes, human benchmark no).** ?The Sponsorship Rights granted by the Dolphins to Hydron are subject to termination in whole or in part at any time upon written notice to Hydron if such Sponsorship Rights conflict with any exclusive advertising rights granted by NFL Properties, Inc. to one of its advertisers or sponsors.? An exclusive right tied to a product category may look like a restriction on competing in that category. The excerpt specifically governs whether sponsorship rights can continue when they conflict with another advertising agreement. Its subject is advertising access, and the passage contains no annotated non-compete span.
3. **Exclusive license for particular trademarks (Luna yes, human benchmark no).** ?The Agent hereby grants Monsanto an exclusive (even with respect to the Agent and its Affiliates), non- transferrable, royalty-free license and right to use the trademarks EcoSense and Path Clear [?] in Canada?. The exclusivity applies even to the agent and specifies both geography and product category. That could resemble a restriction on the agent's business. The surrounding language preserves the agent's rights in other categories, and the restriction concerns use of named marks. CUAD recorded no non-compete span in the passage.
4. **A location restriction despite limited territorial rights (Luna no, human benchmark yes).** ?Franchisee has no territory other than the actual store location.? The same passage says, ?Franchisee shall not conduct the business of the Unit from any Site other than the Site specified, except as otherwise provided under this Agreement.? A model might focus on the lack of an exclusive territory or read the first statement as an administrative definition. The second sentence explicitly restricts where the franchisee may operate. That makes the positive annotation plausible under the geography portion of the question.
5. **A qualified restriction on operating competing units (Luna no, human benchmark yes).** ?Pretzel Time and its Affiliates will not during the term of this Agreement operate or grant franchises for the operation of Pretzel Time Units within the Territory other than the Franchise granted to Franchisee pursuant to this Agreement.? The passage later says, ?Franchisee shall have no exclusive Territory based on this Agreement.? Luna may have focused on the later disclaimer or interpreted the section as a grant of franchise rights. The earlier sentence restricts specific conduct by the franchisor and its affiliates, subject to conditions. That qualified restriction is consistent with the benchmark's positive annotation.

### Prediction errors by the trained classifier

The examples above concern Luna's training labels. Errors on the held-out
test set come from the logistic regression proxy. At seed 42 and 500 labels,
the Banking77 proxy flagged ?When I got cash, the exchange rate applied was
wrong.? A withdrawal is expressly excluded by the question. The Jigsaw
proxy flagged a standalone insult, where the
benchmark found no threat. A CUAD false alarm discussed the geographic area
in which a franchise site could be proposed and clarified that the
designation did not grant territorial rights. The passage's geography
language resembled the target concept, while its benchmark label was
negative. These examples help distinguish labeler disagreements from
patterns in the proxy's predictions.

## Controlled check of the labeler versus the classifier

We refitted each 500-label uncertainty run twice on the **same selected
rows**, once with cached Luna labels and once with human training labels.
We kept MiniLM embeddings, class-weighted scikit-learn logistic regression,
`C=1`, the seed, and the .5 probability cutoff fixed. We scored on
validation only. Average precision (AP) summarizes how well the probability
scores rank positives ahead of negatives across thresholds. An uninformative
ranking has an expected AP near the positive prevalence. Figures are means
over all three seeds.

| Dataset | Luna F1 | Human-label F1 | Luna AP | Human-label AP | Mean false alarms, Luna → human |
|---|---:|---:|---:|---:|---:|
| Banking77 | .857 | .922 | .940 | .965 | 3.0 → 2.0 |
| Jigsaw | .238 | .341 | .390 | .384 | 183.7 → 63.3 |
| CUAD | .062 | .032 | .040 | .036 | 92.3 → 41.0 |

- **Jigsaw.** The label swap substantially reduced false alarms and improved
  F1 at the existing cutoff. AP stayed similar, and recall fell. The proxy's
  ranking carried useful signal, while its positive decision at .5 was
  sensitive to the training labels. Class weighting and the low base rate
  also make it worth exploring a validation-selected cutoff.
- **CUAD.** Human supervision reduced false alarms and also cut recall from
  14.8% to 3.7%. AP stayed low under both label sources. The proxy represents
  each passage by one 384-dimensional MiniLM vector and applies a linear score.
  For long passages it averages embeddings from tokenizer chunks. The limited
  number of independent positive contracts and the need to distinguish nearby
  legal concepts are plausible additional contributors. The audit did not
  vary the embedding model or classifier, so it cannot rank those causes.
- **Banking77.** Ranking was strong with either label source. Short intent
  messages and distinctive exchange-rate wording plausibly make this task
  easier for the existing representations and classifier.

The label swap controls the last training step. The selected training rows
still came from Luna-guided sampling. A different labeler could also change
which rows the sampler chooses, which this check does not measure.

## Validation follow-up with focused labeling prompts

For Jigsaw and CUAD, we reused the 200 training rows originally selected
by uncertainty sampling at seed 42. We trained two classifiers per dataset
on the same embeddings, once with the original Luna labels and once with
fresh labels from a focused prompt. The Jigsaw guidance distinguished
threats from insults, wishes of harm, and quotations. The CUAD guidance
asked Luna to identify the party and activity restricted by an operative
clause. Classifier settings were fixed and scoring used only validation
rows.

| Dataset | Prompt | Precision | Recall | F1 | True positives | False positives |
|---|---|---:|---:|---:|---:|---:|
| Jigsaw | Original | 9.51% | 57.45% | .163 | 27 | 257 |
| Jigsaw | Focused | 10.00% | 40.43% | .160 | 19 | 171 |
| CUAD | Original | 6.75% | 40.74% | .116 | 11 | 152 |
| CUAD | Focused | 4.58% | 51.85% | .084 | 14 | 292 |

The focused prompts changed 5 training labels on Jigsaw and 12 on CUAD.
Jigsaw traded fewer false alarms for fewer true positives and ended with
similar F1. CUAD found three more positives and produced 140 more false
alarms, lowering F1. We retained the original prompts for the main results.
This diagnostic measures the effect of relabeling fixed training rows at
one budget and seed. It leaves open how focused prompts would change the
sampler's choices in a new run.

[Final results](results.md) · [Per-run metrics](summary.csv) ·
[Aggregate metrics](aggregate.csv) · [Dataset preparation](../../experiments/dataset_notes.md) ·
[Classifier implementation](../../src/proxy.py)
