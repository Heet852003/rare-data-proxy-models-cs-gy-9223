"""Check the samplers and proxy on prepared data with SIMULATED labels.

The labeler here looks up gold training answers. These runs test sampler behaviour on real
embeddings; they are not the LLM comparison. The proxy is scored on the validation split
only, so the test split stays untouched for the real experiment.

    python scripts/check_samplers.py --dataset banking77
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_embeddings, load_gold, load_rows
from src.proxy import train_proxy
from src.sampling import make_sampler, run_sampling

DATASETS = ['banking77', 'jigsaw_threat', 'cuad_noncompete']


def method_settings(name, budget, args):
    if name == 'uncertainty':
        return {'initial_size': max(args.batch_size, int(budget * args.initial_fraction))}
    if name == 'cluster_bandit':
        return {'n_clusters': args.n_clusters, 'exploration': args.exploration}
    return {}


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def check_dataset(name, args):
    folder = args.data_dir / 'processed' / name
    pool_ids = [row['row_id'] for row in load_rows(folder, 'train')]
    vectors = load_embeddings(folder, pool_ids)
    train_gold = load_gold(folder, 'train')
    val_ids = [row['row_id'] for row in load_rows(folder, 'validation')]
    val_vectors = load_embeddings(folder, val_ids)
    val_gold = load_gold(folder, 'validation')
    val_y = [val_gold[row_id] for row_id in val_ids]
    index = {row_id: i for i, row_id in enumerate(pool_ids)}
    labeler = lambda ids: {row_id: train_gold[row_id] for row_id in ids}
    pool_positives = sum(train_gold.values())
    print(f'{name}: pool {len(pool_ids):,} rows, {pool_positives:,} positives '
          f'({pool_positives / len(pool_ids):.2%}), {vectors.shape[1]} dims', flush=True)

    samplers = {method: None for method in args.methods}  # reuse cluster cache per seed
    records = []
    for seed in args.seeds:
        for budget in args.budgets:
            for method in args.methods:
                settings = method_settings(method, budget, args)
                sampler = samplers[method]
                if sampler is None or method == 'uncertainty':
                    sampler = make_sampler(method, **settings)
                    samplers[method] = sampler
                run = run_sampling(sampler, pool_ids, vectors, labeler, budget,
                                   args.batch_size, seed)
                ids = run.training_ids()
                proxy = train_proxy(vectors[[index[r] for r in ids]],
                                    [run.labels[r] for r in ids], seed=seed)
                record = {'dataset': name, 'method': method, 'seed': seed, 'budget': budget,
                          'label_source': 'simulated_gold_train', 'sampler_settings':
                          sampler.settings(), 'batch_size': args.batch_size,
                          'positives_found': run.positives_found,
                          'expected_random_positives': budget * pool_positives / len(pool_ids),
                          'sampling_status': run.status, 'proxy_status': proxy.status,
                          'sampling_seconds': round(run.sampling_seconds, 3),
                          'train_seconds': round(proxy.train_seconds, 3)}
                if proxy.model is not None:
                    start = time.perf_counter()
                    preds = proxy.model.predict(val_vectors)
                    record['inference_seconds'] = round(time.perf_counter() - start, 3)
                    record['validation'] = metrics(val_y, preds)
                    record['proxy_settings'] = proxy.settings
                records.append(record)
                f1 = record.get('validation', {}).get('f1')
                print(f'  seed {seed} budget {budget:>5} {method:<15} positives '
                      f'{run.positives_found:>4}  val F1 '
                      f'{"failed" if f1 is None else f"{f1:.3f}"}  '
                      f'sampling {run.sampling_seconds:.1f}s', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset', choices=['all', *DATASETS], default='all')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--methods', nargs='+', default=['random', 'uncertainty', 'cluster_bandit'])
    parser.add_argument('--budgets', nargs='+', type=int, default=[200, 500, 1000])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--initial-fraction', type=float, default=0.2)
    parser.add_argument('--n-clusters', type=int, default=20)
    parser.add_argument('--exploration', type=float, default=0.1)
    parser.add_argument('--output', type=Path, default=Path('results/simulated/sampler_checks.jsonl'))
    args = parser.parse_args()
    names = DATASETS if args.dataset == 'all' else [args.dataset]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as handle:
        for name in names:
            for record in check_dataset(name, args):
                handle.write(json.dumps(record) + '\n')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
