"""Check a labeler on five positive and five negative Banking77 validation rows."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
from uuid import uuid4

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_gold, load_rows
from src.evaluation import evaluate
from src.labeling import BinaryLabeler, DEFAULT_API_URL, DEFAULT_MODEL, PROMPT_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env', override=False)
    model = args.model or os.getenv('MODEL', DEFAULT_MODEL)
    base_url = os.getenv('API_BASE_URL', DEFAULT_API_URL).rstrip('/')
    api_key = os.getenv('API_KEY')
    if not api_key:
        raise SystemExit('Set API_KEY in .env or in the current terminal.')

    folder = ROOT / 'data/processed/banking77'
    config = json.loads((ROOT / 'configs/datasets.json').read_text(encoding='utf-8'))
    predicate = config['banking77']['predicate']
    version = hashlib.sha256((folder / 'metadata.json').read_bytes()).hexdigest()
    gold = load_gold(folder, 'validation')
    rows = {row['row_id']: row for row in load_rows(folder, 'validation')}
    seed = 42
    rng = random.Random(seed)
    row_ids = []
    for label in (0, 1):
        row_ids.extend(rng.sample(sorted(row_id for row_id in rows if gold[row_id] == label), 5))
    rng.shuffle(row_ids)

    results = ROOT / 'results'
    output = results / 'labeler-checks' / f'banking77-{uuid4().hex[:12]}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(results / 'api-labels.sqlite3')) as cache:
        labeler = BinaryLabeler(cache, api_key, version, predicate, model, max_requests=10,
                                base_url=base_url, requests_per_minute=25)
        answers = {row_id: labeler.label(rows[row_id]) for row_id in row_ids}
    metrics = None
    if all(answer is not None for answer in answers.values()):
        metrics = evaluate([gold[row_id] for row_id in row_ids], list(answers.values()))
    record = {
        'dataset': 'banking77', 'dataset_version': version, 'split': 'validation',
        'api_base_url': base_url, 'model': model, 'prompt_version': PROMPT_VERSION,
        'predicate': predicate, 'seed': seed,
        'human_labels': {row_id: gold[row_id] for row_id in row_ids}, 'llm_labels': answers,
        'api_requests': labeler.requests, 'label_events': labeler.events, 'metrics': metrics,
        'status': 'ok' if metrics is not None else 'incomplete',
    }
    output.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'{output}: {record["status"]}')
    if metrics is None:
        raise SystemExit('Some labels are missing. See label_events in the result file.')
    print(f'Agreed with human labels on {metrics["tp"] + metrics["tn"]}/10 rows. '
          f'Found {metrics["tp"]}/5 human positives.')


if __name__ == '__main__':
    main()
