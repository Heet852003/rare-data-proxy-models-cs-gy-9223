"""Compare two training-label prompts on identical rows, scoring on validation only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_embeddings, load_gold, load_rows
from src.evaluation import evaluate
from src.labeling import BinaryLabeler
from src.proxy import train_proxy

GUIDANCE = {
    'jigsaw_threat': (
        ' Focus on whether the speaker communicates a threat toward someone. '
        'A threat may be implicit, conditional, or attributed to another person '
        'if the speaker uses it to intimidate. Distinguish it from reporting, '
        'condemning, or quoting violence, and from an insult or a wish that harm occurs. '
        'Use the speaker and target indicated by the comment.'
    ),
    'cuad_noncompete': (
        ' Look for an operative contractual clause that limits a party’s ability '
        'to compete or to operate in a specified geography, business, or technology sector. '
        'Identify the restricted party and the activity limited by the clause. '
        'Distinguish a restriction on operating from a grant of trademark, advertising, '
        'or territorial rights by itself. Interpret exceptions and qualifying language '
        'in context. Use the passage as given when it references other sections.'
    ),
}


def compare(original, cache, api_key):
    dataset = original['dataset']
    folder = ROOT / 'data/processed' / dataset
    selected = original['selected_ids']
    version = hashlib.sha256((folder / 'metadata.json').read_bytes()).hexdigest()
    training = {row['row_id']: row for row in load_rows(folder, 'train')}
    if original['dataset_version'] != version or not set(selected) <= training.keys():
        raise ValueError(f'Original run and prepared training data do not match for {dataset}')
    original_labels = [original['labels'][row_id] for row_id in selected]
    if any(label not in (0, 1) for label in original_labels):
        raise ValueError(f'Original run has missing training labels for {dataset}')

    question = original['predicate'] + GUIDANCE[dataset]
    labeler = BinaryLabeler(cache, api_key, version, question, original['model'],
                            max_requests=len(selected) + 20, base_url=original['api_base_url'],
                            requests_per_minute=120, max_spend=0.10)
    with ThreadPoolExecutor(max_workers=4) as workers:
        focused_labels = list(workers.map(labeler.label, (training[i] for i in selected)))
    record = {
        'dataset': dataset, 'dataset_version': version, 'split': 'validation',
        'model': original['model'], 'seed': original['seed'], 'budget': len(selected),
        'method': original['method'], 'selected_ids': selected,
        'original_question': original['predicate'], 'focused_question': question,
        'original_labels': original_labels, 'focused_labels': focused_labels,
        'api_requests': labeler.requests, 'label_events': labeler.events,
        'metrics': {}, 'status': 'incomplete',
    }
    if any(label is None for label in focused_labels):
        return record
    valid = load_gold(folder, 'validation')
    train_vectors = load_embeddings(folder, selected)
    valid_vectors = load_embeddings(folder, list(valid))
    settings = {key: original['proxy_settings'][key]
                for key in ('C', 'class_weight', 'max_iter', 'threshold')}
    for name, labels in [('original', original_labels), ('focused', focused_labels)]:
        proxy = train_proxy(train_vectors, labels, seed=original['seed'], **settings)
        record['metrics'][name] = {
            'status': proxy.status,
            'scores': evaluate(list(valid.values()), proxy.model.predict(valid_vectors))
            if proxy.model is not None else None,
        }
    record['status'] = 'ok'
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_run_dir', type=Path)
    args = parser.parse_args()
    load_dotenv(ROOT / '.env', override=False)
    api_key = os.getenv('API_KEY')
    if not api_key:
        parser.error('Set API_KEY in .env or in the current terminal.')
    originals = []
    for dataset in GUIDANCE:
        path = args.original_run_dir / f'{dataset}-uncertainty-200-42.json'
        original = json.loads(path.read_text(encoding='utf-8'))
        if (original['model'], original['api_base_url'], original['status']) != (
            'gpt-6-luna', 'https://api.openai.com/v1', 'ok'
        ) or original['dataset'] != dataset or len(original['selected_ids']) != 200:
            parser.error(f'Expected a complete original Luna run in {path}')
        originals.append(original)
    results = ROOT / 'results'
    output = results / 'prompt-validation' / uuid4().hex[:12]
    output.mkdir(parents=True)
    with closing(sqlite3.connect(results / 'prompt-validation-labels.sqlite3',
                                 check_same_thread=False)) as cache:
        for original in originals:
            record = compare(original, cache, api_key)
            path = output / f'{original["dataset"]}.json'
            path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
            print(f'{path}: {record["status"]}', flush=True)
            if record['status'] == 'incomplete':
                raise SystemExit('Some focused labels are missing. Rerun to reuse saved labels.')


if __name__ == '__main__':
    main()
