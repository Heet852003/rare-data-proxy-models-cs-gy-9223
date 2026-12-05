import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.datasets import file_hash


SPLITS = ('train', 'validation', 'test')


def normalize_text(text):
    if not isinstance(text, str):
        return ''
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def clean_records(records, dataset):
    by_text = {}
    empty = 0
    for record in records:
        text = normalize_text(record['text'])
        if not text:
            empty += 1
            continue
        if record['label'] not in (0, 1):
            raise ValueError('Expected binary gold labels')
        key = text.casefold()
        by_text.setdefault(key, []).append({**record, 'text': text})
    cleaned = []
    counts = {'empty_rows_removed': empty, 'duplicate_rows_removed': 0,
              'conflicting_rows_removed': 0, 'cross_document_rows_removed': 0}
    for key in sorted(by_text):
        matches = by_text[key]
        if len({row['label'] for row in matches}) > 1:
            counts['conflicting_rows_removed'] += len(matches)
            continue
        groups = {row['group_id'] for row in matches if 'group_id' in row}
        if len(groups) > 1:
            counts['cross_document_rows_removed'] += len(matches)
            continue
        row = min(matches, key=lambda item: item['source_id'])
        digest = hashlib.sha256(key.encode('utf-8')).hexdigest()
        row_id = f'{dataset}_{digest[:24]}'
        cleaned.append({**row, 'row_id': row_id, 'dataset': dataset,
                        'group_id': row.get('group_id', row_id)})
        counts['duplicate_rows_removed'] += len(matches) - 1
    cleaned.sort(key=lambda row: row['row_id'])
    if not cleaned:
        raise ValueError(f'No usable records for {dataset}')
    if len({row['row_id'] for row in cleaned}) != len(cleaned):
        raise ValueError('Row ID collision')
    return cleaned, counts


def assign_splits(records, seed=42):
    groups = {}
    for row in records:
        groups.setdefault(row['group_id'], []).append(row)
    group_ids = sorted(groups)
    # Stratify contracts by whether they contain a positive; never split a contract.
    labels = [max(row['label'] for row in groups[group]) for group in group_ids]
    try:
        train, held = train_test_split(group_ids, test_size=0.3, random_state=seed,
                                       stratify=labels)
        held_labels = [max(row['label'] for row in groups[group]) for group in held]
        validation, test = train_test_split(held, test_size=2/3, random_state=seed,
                                            stratify=held_labels)
    except ValueError as error:
        raise ValueError('Not enough positive/negative source groups for 70/10/20 splits') from error
    assignments = {group: name for name, selected in zip(SPLITS, [train, validation, test])
                   for group in selected}
    return [{**row, 'split': assignments[row['group_id']]} for row in records]


def check_records(records):
    ids = [row['row_id'] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate row IDs')
    seen_text = set()
    group_splits = {}
    for row in records:
        if row['split'] not in SPLITS:
            raise ValueError(f'Unknown split: {row["split"]}')
        key = normalize_text(row['text']).casefold()
        if not key or key in seen_text:
            raise ValueError('Empty or duplicated normalized text')
        seen_text.add(key)
        group = row.get('group_id', row['row_id'])
        if group in group_splits and group_splits[group] != row['split']:
            raise ValueError('A source group appears in more than one split')
        group_splits[group] = row['split']
    if not records:
        raise ValueError('Empty dataset')


def split_summary(records):
    summary = {}
    warnings = []
    for split in SPLITS:
        selected = [row for row in records if row['split'] == split]
        positives = sum(row['label'] for row in selected)
        if not 0 < positives < len(selected):
            raise ValueError(f'{split} must contain positive and negative examples')
        summary[split] = {'rows': len(selected), 'positives': positives,
                          'positive_rate': positives / len(selected),
                          'groups': len({row['group_id'] for row in selected})}
        if split != 'train' and positives < 20:
            warnings.append(f'{split} has only {positives} positives; recall estimates will be noisy.')
    return summary, warnings


def write_prepared(records, output, metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    check_records(records)
    counts, warnings = split_summary(records)
    rows = [{key: row[key] for key in ('row_id', 'text', 'dataset', 'split',
                                      'source_id', 'source_split', 'group_id')}
            for row in records]
    (output / 'rows.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                               for row in rows), encoding='utf-8')
    with (output / 'gold_labels.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['row_id', 'label', 'original_label'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in records)
    splits = {name: [row['row_id'] for row in rows if row['split'] == name] for name in SPLITS}
    (output / 'splits.json').write_text(json.dumps(splits, indent=2) + '\n')
    summary = {'rows': len(records), 'positives': sum(row['label'] for row in records),
               'positive_rate': sum(row['label'] for row in records) / len(records),
               'splits': counts, 'warnings': warnings}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    checksums = {name: file_hash(output / name)
                 for name in ('rows.jsonl', 'gold_labels.csv', 'splits.json', 'summary.json')}
    (output / 'metadata.json').write_text(json.dumps({**metadata, 'checksums': checksums}, indent=2) + '\n')
    return summary


def load_rows(directory, split=None):
    with (Path(directory) / 'rows.jsonl').open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if split is not None and split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    return rows if split is None else [row for row in rows if row['split'] == split]


def load_gold(directory, split):
    if split not in SPLITS:
        raise ValueError('Choose train, validation, or test explicitly when reading gold labels')
    ids = {row['row_id'] for row in load_rows(directory, split)}
    with (Path(directory) / 'gold_labels.csv').open(encoding='utf-8') as handle:
        return {row['row_id']: int(row['label']) for row in csv.DictReader(handle)
                if row['row_id'] in ids}


def validate_prepared(directory):
    directory = Path(directory)
    with (directory / 'metadata.json').open() as handle:
        metadata = json.load(handle)
    for name, expected in metadata['checksums'].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f'Prepared file changed: {name}')
    rows = load_rows(directory)
    if any('label' in row or 'original_label' in row for row in rows):
        raise ValueError('Text rows must not contain gold labels')
    check_records(rows)
    with (directory / 'gold_labels.csv').open() as handle:
        gold = list(csv.DictReader(handle))
    ids = [row['row_id'] for row in rows]
    if len(gold) != len(rows) or {row['row_id'] for row in gold} != set(ids):
        raise ValueError('Gold labels do not match the prepared row IDs')
    lookup = {row['row_id']: row for row in gold}
    if any(row['label'] not in ('0', '1') for row in gold):
        raise ValueError('Gold labels must be binary')
    with (directory / 'splits.json').open() as handle:
        splits = json.load(handle)
    expected = {name: [row['row_id'] for row in rows if row['split'] == name] for name in SPLITS}
    if splits != expected:
        raise ValueError('Saved split IDs disagree with rows')
    labeled = [{**row, 'label': int(lookup[row['row_id']]['label'])} for row in rows]
    counts, warnings = split_summary(labeled)
    summary = json.loads((directory / 'summary.json').read_text())
    total_positive = sum(row['label'] for row in labeled)
    if (summary['rows'] != len(rows) or summary['positives'] != total_positive
            or summary['positive_rate'] != total_positive / len(rows)
            or summary['splits'] != counts or summary['warnings'] != warnings):
        raise ValueError('Summary does not match the prepared records')
    return summary


def load_embeddings(directory, row_ids=None):
    directory = Path(directory)
    with (directory / 'embedding_ids.json').open() as handle:
        ids = json.load(handle)
    values = np.load(directory / 'embeddings.npy', mmap_mode='r', allow_pickle=False)
    if values.ndim != 2 or values.shape[0] != len(ids) or len(ids) != len(set(ids)):
        raise ValueError('Embedding shape or row IDs are invalid')
    if row_ids is None:
        return ids, values
    positions = {row_id: index for index, row_id in enumerate(ids)}
    return np.asarray(values[[positions[row_id] for row_id in row_ids]])
