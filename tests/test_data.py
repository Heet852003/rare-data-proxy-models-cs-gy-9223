import json
from pathlib import Path

import pytest

from src.data import (assign_splits, check_records, clean_records, load_embeddings,
                      load_gold, load_rows, validate_prepared, write_prepared)
from src.datasets import cuad_passages, fetch_sources


def records(count=100):
    return [{'text': f'Customer message {index}', 'label': index % 2,
             'original_label': str(index % 2), 'source_id': str(index),
             'source_split': 'unsplit'} for index in range(count)]


def prepared():
    rows, _ = clean_records(records(), 'test')
    return assign_splits(rows)


def test_cleaning_is_order_independent_and_drops_conflicting_answers():
    rows = records(2) + [
        {'text': '  CUSTOMER\nmessage 0 ', 'label': 0, 'source_id': 'duplicate'},
        {'text': '', 'label': 0, 'source_id': 'empty'},
        {'text': 'Customer message 1', 'label': 0, 'source_id': 'conflict'},
    ]
    first, counts = clean_records(rows, 'test')
    second, _ = clean_records(list(reversed(rows)), 'test')
    assert first == second
    assert len(first) == 1
    assert counts['duplicate_rows_removed'] == 1
    assert counts['conflicting_rows_removed'] == 2
    assert counts['empty_rows_removed'] == 1


def test_boilerplate_shared_between_contracts_is_removed():
    rows = [{'text': 'The same clause', 'label': 0, 'source_id': title, 'group_id': title}
            for title in ['contract_a', 'contract_b']]
    rows += [{'text': 'A unique clause', 'label': 1, 'source_id': 'unique', 'group_id': 'contract_a'}]
    cleaned, counts = clean_records(rows, 'cuad')
    assert len(cleaned) == 1
    assert counts['cross_document_rows_removed'] == 2


def test_contracts_and_texts_never_cross_splits():
    rows = records(200)
    for index, row in enumerate(rows):
        row['group_id'] = f'contract_{index // 2}'
        row['label'] = (index // 2) % 2
    cleaned, _ = clean_records(rows, 'test')
    split = assign_splits(cleaned, seed=42)
    check_records(split)
    assert split == assign_splits(list(reversed(cleaned)), seed=42)[::-1]
    assert {row['row_id']: row['split'] for row in split} != {
        row['row_id']: row['split'] for row in assign_splits(cleaned, seed=43)}
    for group in {row['group_id'] for row in split}:
        assert len({row['split'] for row in split if row['group_id'] == group}) == 1


def test_too_few_positive_groups_fails_clearly():
    cleaned, _ = clean_records(records(2), 'tiny')
    with pytest.raises(ValueError, match='Not enough'):
        assign_splits(cleaned)


def test_outputs_separate_answers_and_reject_changed_files(tmp_path):
    rows = prepared()
    write_prepared(rows, tmp_path, {'artificial': True})
    summary = validate_prepared(tmp_path)
    assert summary['rows'] == 100
    assert all('label' not in row and 'original_label' not in row for row in load_rows(tmp_path))
    train_ids = {row['row_id'] for row in rows if row['split'] == 'train'}
    assert set(load_gold(tmp_path, 'train')) == train_ids
    with pytest.raises(ValueError, match='explicitly'):
        load_gold(tmp_path, None)
    with (tmp_path / 'rows.jsonl').open('a') as handle:
        handle.write('\n')
    with pytest.raises(ValueError, match='changed'):
        validate_prepared(tmp_path)


def test_source_download_checks_cache_before_use(tmp_path):
    (tmp_path / 'source.txt').write_text('wrong')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        fetch_sources({'files': {'source.txt': {'sha256': 'wrong'}}}, tmp_path, offline=True)
    with pytest.raises(FileNotFoundError):
        fetch_sources({'files': {'missing.txt': {'sha256': 'unused'}}}, tmp_path, offline=True)


def test_cuad_labels_only_complete_spans():
    context = 'zero one two three four five six seven eight nine'
    answer = 'four five'
    document = {'title': 'contract', 'paragraphs': [{
        'context': context, 'qas': [{'question': 'Find "Non-Compete".',
        'answers': [{'answer_start': context.index(answer), 'text': answer}]}]
    }]}
    rows, skipped = cuad_passages(document, 'Non-Compete', words=5, stride=3)
    assert skipped > 0
    assert any(row['label'] == 1 and answer in row['text'] for row in rows)
    assert all(answer not in row['text'] for row in rows if row['label'] == 0)
    document['paragraphs'][0]['qas'][0]['answers'][0]['answer_start'] = 0
    with pytest.raises(ValueError, match='offsets'):
        cuad_passages(document, 'Non-Compete')


def test_shared_sample_has_separate_answers_and_expected_splits():
    path = Path(__file__).parent / 'fixtures' / 'sample'
    rows = load_rows(path)
    assert len(rows) == 30
    assert [len(load_rows(path, split)) for split in ['train', 'validation', 'test']] == [20, 5, 5]
    assert all(set(load_gold(path, split).values()) == {0, 1}
               for split in ['train', 'validation', 'test'])
    ids, vectors = load_embeddings(path)
    assert ids == [row['row_id'] for row in rows]
    assert vectors.shape == (30, 8)
    assert all('label' not in row for row in rows)


def test_check_rejects_a_contract_shared_across_splits():
    rows = [{'row_id': 'a', 'text': 'first clause', 'group_id': 'contract', 'split': 'train'},
            {'row_id': 'b', 'text': 'second clause', 'group_id': 'contract', 'split': 'test'}]
    with pytest.raises(ValueError, match='source group'):
        check_records(rows)


def test_checker_rejects_answers_in_the_text_file(tmp_path):
    from src.datasets import file_hash
    write_prepared(prepared(), tmp_path, {})
    rows = load_rows(tmp_path)
    rows[0]['label'] = 1
    path = tmp_path / 'rows.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    metadata_path = tmp_path / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['checksums']['rows.jsonl'] = file_hash(path)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='must not contain gold labels'):
        validate_prepared(tmp_path)
