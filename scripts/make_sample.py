import csv
import json
from pathlib import Path

import numpy as np


def make_sample(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    labels = []
    for index in range(30):
        row_id = f'sample_{index + 1:03d}'
        label = index % 2
        split = 'train' if index < 20 else 'validation' if index < 25 else 'test'
        text = ('The customer says a card payment used the wrong exchange rate.'
                if label else 'The customer wants to activate a new card.')
        rows.append({'row_id': row_id, 'text': f'{text} Example {index + 1}.',
                     'dataset': 'sample', 'split': split})
        labels.append({'row_id': row_id, 'label': label})
    vectors = rng.normal(size=(30, 8)).astype('float32')
    vectors[:, 0] += np.array([row['label'] * 2 - 1 for row in labels])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    (output / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with (output / 'gold_labels.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['row_id', 'label'])
        writer.writeheader()
        writer.writerows(labels)
    np.save(output / 'embeddings.npy', vectors, allow_pickle=False)
    (output / 'embedding_ids.json').write_text(json.dumps([row['row_id'] for row in rows]) + '\n')
    (output / 'splits.json').write_text(json.dumps({
        name: [row['row_id'] for row in rows if row['split'] == name]
        for name in ['train', 'validation', 'test']
    }, indent=2) + '\n')
    (output / 'metadata.json').write_text(json.dumps({
        'artificial': True, 'rows': 30, 'dimensions': 8, 'seed': 42,
        'predicate': 'Does the customer report the wrong exchange rate on a card payment?',
        'note': 'Made-up texts and vectors for interface checks only. Not experiment data.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('tests/fixtures/sample'))
    make_sample(parser.parse_args().output)
