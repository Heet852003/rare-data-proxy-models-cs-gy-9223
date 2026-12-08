# RareData

Data Engineering (CS-GY 9223), Fall 2026  
Project 6: Proxy Models for Needle-in-a-Haystack Semantic Filters

We are studying how to find rare matching records without calling an LLM on every row. The idea is to label a small sample, train a lightweight classifier on those labels, and use it to filter the remaining data.

Our focus is sampling. When very few rows match a query, a random sample may miss most of the useful examples. We want to see whether adaptive sampling can find more positives with the same labeling budget.

## What we plan to compare

- Random sampling as the baseline.
- Uncertainty sampling, with an initial random sample.
- A cluster-based sampler that adjusts where it samples as it finds positives.

We will start with a logistic regression proxy trained on text embeddings. Each method will use the same label budget and evaluation split. We will compare positive examples found, precision, recall, F1, and time spent on sampling and training. LLM calls and costs will be recorded separately.

The data setup uses Banking77, Jigsaw threats, and CUAD non-compete passages. Their source snapshots, predicates, and label handling are described in [the dataset notes](experiments/dataset_notes.md).

## Repository layout

| Folder | Contents |
| --- | --- |
| `src/` | Dataset loading, sampling, proxy models, and evaluation code |
| `configs/` | Experiment settings |
| `scripts/` | Commands for running experiments |
| `notebooks/` | Data exploration and plots |
| `experiments/` | Experiment plan and run notes |
| `data/` | Local datasets and cached embeddings |
| `results/` | Metrics and figures |

## Setup

Use Python 3.11 or newer.

```bash
git clone https://github.com/Heet852003/rare-data-proxy-models-cs-gy-9223.git
cd rare-data-proxy-models-cs-gy-9223
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Data preparation is implemented in `src/data.py`, `src/datasets.py`, and `src/embeddings.py`. See [data setup](data/README.md) for the preparation command and [the shared format](experiments/data_contract.md) for the handoff to the sampler and runner. The small sample under `tests/fixtures/sample/` works without downloads.

## Run the comparison

Install `requirements.txt` and put the prepared datasets under `data/processed/`.
You can extract the GitHub Actions artifacts into the repository, or install
`requirements-data.txt` and run `python scripts/prepare_data.py` to download the
pinned sources and build all three datasets and embeddings locally.
See [data setup](data/README.md) for both options and the verification command.
Copy `.env.example` to `.env` and set `API_KEY`. The template selects OpenAI
and GPT-6 Luna. For another Chat Completions-compatible API, set
`API_BASE_URL`, `API_KEY`, and `MODEL` for that service. Set the base URL
without `/chat/completions`. Terminal values override the ignored `.env` file.

Check the model on ten Banking77 validation rows (up to ten API calls):

```powershell
python scripts/check_labeler.py
```

Then time a validation pilot:

```powershell
python scripts/run_experiment.py --dataset banking77 --labels api --methods random --budgets 200 --seeds 42 --max-api-requests 260 --pilot
```

Omit `--pilot` for held-out test evaluation. With `--dataset all` and the
default methods, budgets and seeds, the runner schedules 81 runs. Use one
model and API consistently for the final comparison. The local answer
cache is keyed by base URL, model, prompt version and row identity.

Set `--max-api-requests` for the full command, including retries. Luna
defaults to four concurrent requests within a sampling round and 120
request starts per minute. Other endpoints default to one worker and 25
requests per minute. Use `--workers` and `--requests-per-minute` to match
the API project's limits. Run one invocation at a time.

If a run stops at a request cap or rate limit, rerun the same settings
when ready to reuse successful cached answers.

Offline integration check:

```powershell
python scripts/run_experiment.py --dataset sample --labels simulated --budgets 20 --seeds 42 --batch-size 5
```

Each invocation prints the output directory in the paths of its run records.
To generate a CSV and an F1 figure from that directory, run
`python scripts/summarize_results.py <run-directory>`. The CSV includes
failed runs. The figure averages F1 only where a proxy produced predictions.

## Working together

Create a branch for your changes and open a pull request when they are ready. Keep datasets, API keys, and large model files out of Git. Record the config and random seed with each experiment so we can reproduce the results.
