import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


CONFIG_PATH = Path(__file__).resolve().parents[1] / 'configs' / 'datasets.json'


def dataset_config(name):
    with CONFIG_PATH.open(encoding='utf-8') as handle:
        return json.load(handle)[name]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_sources(config, raw_dir, offline=False):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, source in config['files'].items():
        path = raw_dir / name
        if path.exists():
            if file_hash(path) != source['sha256']:
                raise ValueError(f'Checksum mismatch: {path}. Remove it and download again.')
            continue
        if offline:
            raise FileNotFoundError(f'Offline mode requires {path}')
        temporary = path.with_suffix(path.suffix + '.part')
        try:
            with urlopen(source['url'], timeout=120) as response, temporary.open('wb') as out:
                shutil.copyfileobj(response, out)
            if file_hash(temporary) != source['sha256']:
                raise ValueError(f'Checksum mismatch after downloading {name}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_banking77(raw_dir, config):
    records = []
    for name in config['files']:
        source_split = 'train' if 'train' in name else 'test'
        frame = pd.read_parquet(Path(raw_dir) / name)
        if not frame['label'].between(0, 76).all():
            raise ValueError('Unexpected Banking77 labels')
        for index, row in frame.iterrows():
            records.append({
                'text': row['text'],
                'label': int(row['label'] == config['positive_label']),
                'original_label': str(row['label']),
                'source_id': f'{source_split}:{index}',
                'source_split': source_split,
            })
    return records, {}


def load_jigsaw(raw_dir, config):
    frame = pd.read_csv(Path(raw_dir) / 'jigsaw.csv', dtype={'id': str})
    if frame['id'].isna().any() or frame['id'].duplicated().any():
        raise ValueError('Jigsaw IDs must be present and unique')
    if not frame['threat'].isin([0, 1]).all():
        raise ValueError('Jigsaw threat labels must be 0 or 1')
    return [{
        'text': row.comment_text,
        'label': int(row.threat),
        'original_label': str(row.threat),
        'source_id': row.id,
        'source_split': 'train',
    } for row in frame.itertuples()], {}


def cuad_passages(document, label_name, words=256, stride=128):
    if not 0 < stride <= words:
        raise ValueError('Passage stride must be between 1 and passage length')
    records = []
    skipped = 0
    for paragraph_index, paragraph in enumerate(document['paragraphs']):
        context = paragraph['context']
        question = next((q for q in paragraph['qas']
                         if f'"{label_name}"' in q['question']), None)
        if question is None:
            raise ValueError(f'Missing {label_name} annotations in {document["title"]}')
        spans = []
        for answer in question['answers']:
            start = answer['answer_start']
            end = start + len(answer['text'])
            if context[start:end] != answer['text']:
                raise ValueError('CUAD answer offsets do not match the source text')
            spans.append((start, end))
        tokens = list(re.finditer(r'\S+', context))
        for offset in range(0, len(tokens), stride):
            start = tokens[offset].start()
            end = tokens[min(offset + words, len(tokens)) - 1].end()
            overlaps = [(a, b) for a, b in spans if a < end and b > start]
            # A cut-off clause is not a reliable positive or negative example.
            if any(a < start or b > end for a, b in overlaps):
                skipped += 1
                continue
            records.append({
                'text': context[start:end],
                'label': int(bool(overlaps)),
                'original_label': label_name if overlaps else 'no_annotated_noncompete_span',
                'source_id': f'{document["title"]}:{paragraph_index}:{start}:{end}',
                'group_id': document['title'],
                'source_split': 'unsplit',
            })
            if end == len(context.rstrip()):
                break
    return records, skipped


def load_cuad(raw_dir, config):
    with (Path(raw_dir) / 'cuad.json').open(encoding='utf-8') as handle:
        data = json.load(handle)
    records = []
    skipped = 0
    for document in data['data']:
        rows, cut_off = cuad_passages(document, config['label_name'],
                                     config['passage_words'], config['stride_words'])
        records.extend(rows)
        skipped += cut_off
    return records, {'partial_span_passages_removed': skipped}


LOADERS = {
    'banking77': load_banking77,
    'jigsaw_threat': load_jigsaw,
    'cuad_noncompete': load_cuad,
}
