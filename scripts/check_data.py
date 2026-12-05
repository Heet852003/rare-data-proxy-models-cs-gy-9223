import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_gold, load_rows, validate_prepared
from src.datasets import LOADERS
from src.embeddings import validate_embeddings


def main():
    parser = argparse.ArgumentParser(description='Check prepared data and embedding caches.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--dataset', choices=['all', *LOADERS], default='all')
    parser.add_argument('--skip-embeddings', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    names = list(LOADERS) if args.dataset == 'all' else [args.dataset]
    report = {}
    for name in names:
        directory = args.data_dir / 'processed' / name
        summary = validate_prepared(directory)
        metadata = json.loads((directory / 'metadata.json').read_text())
        report[name] = {'summary': summary, 'cleaning': metadata['cleaning'],
                        'input_rows': metadata['input_rows'],
                        'source_revision': metadata['source']['revision'],
                        'checksums': metadata['checksums']}
        report[name]['positive_groups'] = {}
        for split in ['train', 'validation', 'test']:
            gold = load_gold(directory, split)
            report[name]['positive_groups'][split] = len({
                row['group_id'] for row in load_rows(directory, split)
                if gold[row['row_id']] == 1
            })
        report[name]['group_warnings'] = [
            f'{split} has only {count} positive source groups.'
            for split, count in report[name]['positive_groups'].items()
            if split != 'train' and count < 20
        ]
        if not args.skip_embeddings:
            report[name]['embeddings'] = validate_embeddings(directory)
        print(f'{name}: checks passed', flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
