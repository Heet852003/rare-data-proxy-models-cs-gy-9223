import json

import numpy as np
import pytest

from src.data import load_embeddings
from src.embeddings import pool_chunks, validate_embeddings


def test_embedding_selection_follows_requested_ids(tmp_path):
    ids = ['b', 'a', 'c']
    np.save(tmp_path / 'embeddings.npy', np.eye(3, dtype=np.float32))
    (tmp_path / 'embedding_ids.json').write_text(json.dumps(ids))
    actual = load_embeddings(tmp_path, ['c', 'b'])
    np.testing.assert_array_equal(actual, [[0, 0, 1], [1, 0, 0]])
    with pytest.raises(KeyError):
        load_embeddings(tmp_path, ['missing'])
    (tmp_path / 'embedding_ids.json').write_text(json.dumps(['a', 'a', 'c']))
    with pytest.raises(ValueError, match='invalid'):
        load_embeddings(tmp_path)


def test_long_text_pooling_counts_every_chunk():
    vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    result = pool_chunks(vectors, [0, 0, 1], [3, 1, 2], 2)
    np.testing.assert_allclose(result[0], np.array([3, 1]) / np.sqrt(10), rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, rtol=1e-6)


def test_embedding_cache_checks_alignment_even_with_matching_hashes(tmp_path):
    from src.datasets import file_hash
    rows = [{'row_id': 'a', 'text': 'first'}, {'row_id': 'b', 'text': 'second'}]
    (tmp_path / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (tmp_path / 'embedding_ids.json').write_text(json.dumps(['b', 'a']))
    np.save(tmp_path / 'embeddings.npy', np.eye(2, dtype=np.float32))
    metadata = {'input_sha256': file_hash(tmp_path / 'rows.jsonl'), 'rows': 2, 'dimensions': 2,
                'checksums': {name: file_hash(tmp_path / name)
                              for name in ['embeddings.npy', 'embedding_ids.json']}}
    (tmp_path / 'embeddings_meta.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='row order'):
        validate_embeddings(tmp_path)

