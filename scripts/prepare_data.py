import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import assign_splits, clean_records, validate_prepared, write_prepared
from src.datasets import LOADERS, dataset_config, fetch_sources


def main():
    parser = argparse.ArgumentParser(description='Prepare text, gold labels, splits, and embeddings.')
    parser.add_argument('--dataset', choices=['all', *LOADERS], default='all')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--offline', action='store_true', help='Require cached source and model files')
    parser.add_argument('--skip-embeddings', action='store_true')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    names = list(LOADERS) if args.dataset == 'all' else [args.dataset]
    for name in names:
        config = dataset_config(name)
        output = args.data_dir / 'processed' / name
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if (output / 'metadata.json').exists():
            saved = json.loads((output / 'metadata.json').read_text())
            if saved['seed'] != args.seed or saved['config_sha256'] != config_hash or saved.get('pipeline_version') != 1:
                raise ValueError(f'{output} was prepared with different settings; choose a new --data-dir')
            summary = validate_prepared(output)
            print(f'{name}: using checked data cache', flush=True)
        else:
            fetch_sources(config, args.data_dir / 'raw', offline=args.offline)
            records, source_notes = LOADERS[name](args.data_dir / 'raw', config)
            cleaned, cleaning = clean_records(records, name)
            prepared = assign_splits(cleaned, args.seed)
            metadata = {'dataset': name, 'seed': args.seed, 'pipeline_version': 1,
                        'config_sha256': config_hash, 'source': config,
                        'input_rows': len(records), 'cleaning': {**source_notes, **cleaning},
                        'python': platform.python_version(),
                        'packages': {pkg: version(pkg) for pkg in ['numpy', 'pandas', 'scikit-learn', 'pyarrow']},
                        'split_policy': '70/10/20 source groups, stratified by any positive; fixed for all sampler seeds'}
            summary = write_prepared(prepared, output, metadata)
            validate_prepared(output)
        print(f'{name}: {summary["rows"]:,} rows, {summary["positives"]:,} positives', flush=True)
        for warning in summary['warnings']:
            print(f'  Warning: {warning}', flush=True)
        if not args.skip_embeddings:
            from src.embeddings import embed_dataset
            embed_dataset(output, args.data_dir / 'model_cache',
                          batch_size=args.batch_size, threads=args.threads, offline=args.offline)


if __name__ == '__main__':
    main()
