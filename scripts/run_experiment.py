"""Run the agreed comparison (or a subset) and save individual run records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from contextlib import closing, nullcontext
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_embeddings, load_gold, load_rows
from src.evaluation import evaluate
from src.labeling import BinaryLabeler, DEFAULT_API_URL, DEFAULT_MODEL, PROMPT_VERSION
from src.proxy import train_proxy
from src.sampling import make_sampler, run_sampling

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['random', 'uncertainty', 'cluster_bandit']


def run_dataset(args, name, predicate, cache, output, request_limit, spend_limit):
    folder = args.data_dir / 'processed' / name
    if name == 'sample':
        folder = ROOT / 'tests/fixtures/sample'
    metadata_bytes = (folder / 'metadata.json').read_bytes()
    version = hashlib.sha256(metadata_bytes).hexdigest()
    train_rows = {row['row_id']: row for row in load_rows(folder, 'train')}
    pool = list(train_rows)
    if max(args.budgets) > len(pool):
        raise SystemExit(f'{name} has only {len(pool)} training rows. Lower the label budget.')
    vectors = load_embeddings(folder, pool)
    index = {row_id: i for i, row_id in enumerate(pool)}
    eval_split = 'test' if args.labels == 'api' and not args.pilot else 'validation'
    gold = load_gold(folder, eval_split)
    eval_ids = list(gold)
    eval_vectors = load_embeddings(folder, eval_ids)
    embedding_path = folder / 'embeddings_meta.json'
    embedding = json.loads(embedding_path.read_text(encoding='utf-8')) if embedding_path.exists() else None

    if args.labels == 'api':
        labeler = BinaryLabeler(cache, os.environ['API_KEY'], version, predicate,
                                args.model, request_limit, args.base_url,
                                args.requests_per_minute, spend_limit)

        def label_batch(ids):
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                labels = executor.map(labeler.label, (train_rows[row_id] for row_id in ids))
                return dict(zip(ids, labels, strict=True))
    else:
        labeler = None
        train_gold = load_gold(folder, 'train')

        def label_batch(ids):
            return {row_id: train_gold.get(row_id) for row_id in ids}

    for seed, budget, method in product(args.seeds, args.budgets, args.methods):
        settings = {}
        if method == 'uncertainty':
            settings['initial_size'] = max(args.batch_size, int(budget * 0.2))
        elif method == 'cluster_bandit':
            settings['n_clusters'] = min(20, len(pool))
        sampler = make_sampler(method, **settings)
        first_spend = labeler.spend if labeler else 0
        first_event = len(labeler.events) if labeler else 0
        first_request = labeler.requests if labeler else 0
        run = run_sampling(sampler, pool, vectors, label_batch, budget, args.batch_size, seed)
        events = labeler.events[first_event:] if labeler else []
        stop = next((event['error'] for event in events
                     if event.get('error') in ('request_limit', 'spend_limit', 'http_429', 'http_400', 'http_401',
                                                'http_403', 'http_404')), None)
        record = {
            **run.summary(), 'dataset': name, 'dataset_version': version,
            'label_source': args.labels, 'predicate': predicate, 'embedding': embedding,
            'model': args.model if labeler else None,
            'prompt_version': PROMPT_VERSION if labeler else None,
            'sampler_settings': sampler.settings(), 'labels': run.labels, 'rounds': run.rounds,
            'api_requests': labeler.requests - first_request if labeler else 0,
            'cache_hits': sum(event['cache_hit'] for event in events),
            'label_events': events, 'evaluation_split': eval_split,
            'pilot': args.pilot, 'metrics': None,
            'api_spend_usd': round(labeler.spend - first_spend, 8)
            if labeler and labeler.is_luna else None,
            'api_spend_is_estimate': bool(labeler and labeler.is_luna),
            'api_base_url': args.base_url if labeler else None,
        }
        usage = [attempt['usage'] for event in events for attempt in event['attempts']
                 if attempt.get('usage')]
        record['api_tokens_reported'] = sum(item.get('total_tokens', 0) for item in usage)
        ids = run.training_ids()
        if stop:
            record.update(status='interrupted', error=stop)
        elif run.status == 'ok':
            proxy = train_proxy(vectors[[index[row_id] for row_id in ids]],
                                [run.labels[row_id] for row_id in ids], seed=seed)
            record.update(status=proxy.status, proxy_settings=proxy.settings,
                          train_seconds=proxy.train_seconds, error=proxy.error)
            if proxy.model is not None:
                start = time.perf_counter()
                predictions = proxy.model.predict(eval_vectors).tolist()
                record['inference_seconds'] = time.perf_counter() - start
                record['predictions'] = dict(zip(eval_ids, predictions, strict=True))
                record['metrics'] = evaluate(list(gold.values()), predictions)
        handle = output / f'{name}-{method}-{budget}-{seed}.json'
        temporary = handle.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        temporary.replace(handle)
        print(f'{handle}: {record["status"]}', flush=True)
        if stop:
            return labeler.requests, labeler.spend, stop
    return (labeler.requests, labeler.spend, None) if labeler else (0, 0, None)


def main():
    datasets = json.loads((ROOT / 'configs/datasets.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', 'sample', *datasets], required=True)
    parser.add_argument('--labels', choices=['api', 'simulated'], required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--budgets', nargs='+', type=int, default=[200, 500, 1000])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--model', help='Override MODEL from the environment')
    parser.add_argument('--max-api-requests', type=int)
    parser.add_argument('--max-spend-usd', type=float, help='Luna estimated cap per command (default 4.50)')
    parser.add_argument('--requests-per-minute', type=int, help='Request starts per minute, including retries')
    parser.add_argument('--workers', type=int, help='Maximum simultaneous calls within a sampling round')
    parser.add_argument('--pilot', action='store_true', help='Evaluate on validation instead of test')
    args = parser.parse_args()
    if min(args.budgets) < 1 or args.batch_size < 1:
        parser.error('budgets and batch size must be positive')
    if args.labels == 'api':
        from dotenv import load_dotenv

        load_dotenv(ROOT / '.env', override=False)
        if args.dataset == 'sample':
            parser.error('the artificial sample supports simulated labels only')
        args.base_url = os.getenv('API_BASE_URL', DEFAULT_API_URL).rstrip('/')
        args.model = args.model or os.getenv('MODEL', DEFAULT_MODEL)
        if not os.environ.get('API_KEY'):
            parser.error('set API_KEY in .env or in the current terminal')
        is_luna = args.base_url == DEFAULT_API_URL and args.model == DEFAULT_MODEL
        if args.max_spend_usd is None and is_luna:
            args.max_spend_usd = 4.50
        if args.max_spend_usd is not None and (
            not is_luna or not isfinite(args.max_spend_usd) or args.max_spend_usd < 0
        ):
            parser.error('--max-spend-usd requires OpenAI GPT-6 Luna and a finite nonnegative value')
        if args.requests_per_minute is None:
            args.requests_per_minute = 120 if is_luna else 25
        if args.workers is None:
            args.workers = 4 if is_luna else 1
        if args.requests_per_minute < 1 or args.workers < 1:
            parser.error('requests per minute and workers must be positive')
        if args.max_api_requests is None or args.max_api_requests < 0:
            parser.error('live runs require a nonnegative --max-api-requests')

    names = list(datasets) if args.dataset == 'all' else [args.dataset]
    for name in names:
        if name != 'sample' and not (args.data_dir / 'processed' / name / 'embeddings.npy').is_file():
            parser.error(f'missing prepared embeddings for {name} under {args.data_dir / "processed"}')
    result_root = ROOT / 'results'
    mode = 'pilot' if args.pilot and args.labels == 'api' else args.labels
    output = result_root / mode / uuid4().hex[:12]
    output.mkdir(parents=True)
    remaining = args.max_api_requests or 0
    connection = nullcontext()
    if args.labels == 'api':
        connection = closing(sqlite3.connect(result_root / 'api-labels.sqlite3', check_same_thread=False))
    spend_remaining = args.max_spend_usd
    with connection as cache:
        for name in names:
            predicate = (datasets.get(name) or json.loads(
                (ROOT / 'tests/fixtures/sample/metadata.json').read_text(encoding='utf-8')
            ))['predicate']
            used, spend, stop = run_dataset(args, name, predicate, cache, output, remaining, spend_remaining)
            remaining -= used
            if spend_remaining is not None:
                spend_remaining = max(0, spend_remaining - spend)
            if stop:
                raise SystemExit(f'Run interrupted ({stop}). See label_events in the result file for details.')

if __name__ == '__main__':
    main()
