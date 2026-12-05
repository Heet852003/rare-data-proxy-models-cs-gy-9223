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



def test_partial_cache_rejects_changed_inputs_and_bad_vectors(tmp_path):
    from src.embeddings import open_partial, save_checkpoint
    settings = {'input_sha256': 'original', 'revision': 'model'}
    np.save(tmp_path / 'embeddings.part.npy', np.array([[1, 0], [0, 0]], dtype=np.float32))
    progress = {'settings': settings, 'rows': 2, 'dimensions': 2, 'completed': 1}
    save_checkpoint(tmp_path / 'embedding_progress.json', progress)
    values, saved = open_partial(tmp_path, settings, 2, 2)
    np.testing.assert_array_equal(values[0], [1, 0])
    del values
    with pytest.raises(ValueError, match='different inputs'):
        open_partial(tmp_path, {'input_sha256': 'changed'}, 2, 2)
    progress['completed'] = 2
    save_checkpoint(tmp_path / 'embedding_progress.json', progress)
    with pytest.raises(ValueError, match='invalid vectors'):
        open_partial(tmp_path, settings, 2, 2)


def test_partial_cache_handles_interruption_after_final_rename(tmp_path):
    from src.embeddings import open_partial, save_checkpoint
    settings = {'input_sha256': 'same', 'revision': 'model'}
    np.save(tmp_path / 'embeddings.npy', np.eye(2, dtype=np.float32))
    save_checkpoint(tmp_path / 'embedding_progress.json', {
        'settings': settings, 'rows': 2, 'dimensions': 2, 'completed': 2})
    values, saved = open_partial(tmp_path, settings, 2, 2)
    np.testing.assert_array_equal(values, np.eye(2))
    del values
    assert saved['completed'] == 2
    assert (tmp_path / 'embeddings.part.npy').exists()


def test_encoding_resumes_after_an_interrupted_batch(tmp_path, monkeypatch):
    import sentence_transformers
    from src.embeddings import embed_dataset

    class Tokenizer:
        def num_special_tokens_to_add(self, pair=False):
            return 2

        def __call__(self, texts, **kwargs):
            return {'input_ids': [[1, 2] for text in texts]}

    class Encoder:
        interrupt = True

        def __init__(self, *args, **kwargs):
            self.tokenizer = Tokenizer()
            self.calls = 0

        def get_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            self.calls += 1
            if self.interrupt and self.calls == 2:
                raise RuntimeError('interrupted')
            return np.array([[1, 0] if int(text.split()[-1]) % 2 == 0 else [0, 1]
                             for text in texts], dtype=np.float32)

    rows = [{'row_id': str(index), 'text': f'Row {index}'} for index in range(300)]
    (tmp_path / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    monkeypatch.setattr(sentence_transformers, 'SentenceTransformer', Encoder)
    with pytest.raises(RuntimeError, match='interrupted'):
        embed_dataset(tmp_path, tmp_path / 'models')
    progress = json.loads((tmp_path / 'embedding_progress.json').read_text())
    assert progress['completed'] == 256
    before = np.load(tmp_path / 'embeddings.part.npy')[:256].copy()
    Encoder.interrupt = False
    metadata = embed_dataset(tmp_path, tmp_path / 'models')
    actual = np.load(tmp_path / 'embeddings.npy')
    np.testing.assert_array_equal(actual[:256], before)
    np.testing.assert_array_equal(actual[256:], [[1, 0] if i % 2 == 0 else [0, 1]
                                               for i in range(256, 300)])
    assert metadata['resumed_rows'] == 256
    assert metadata['timing_complete'] is False
    assert not (tmp_path / 'embedding_progress.json').exists()
