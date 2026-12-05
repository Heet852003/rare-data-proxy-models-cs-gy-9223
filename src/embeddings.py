import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.data import load_embeddings, load_rows
from src.datasets import file_hash


MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MAX_TOKENS = 256


def pool_chunks(vectors, owners, weights, row_count):
    result = np.zeros((row_count, vectors.shape[1]), dtype=np.float32)
    np.add.at(result, owners, vectors * np.asarray(weights, dtype=np.float32)[:, None])
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if not np.isfinite(result).all() or np.any(norms == 0):
        raise ValueError('Encoder produced invalid or zero vectors')
    return result / norms


def validate_embeddings(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'embeddings_meta.json').read_text())
    for name, expected in metadata['checksums'].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f'Embedding cache changed: {name}')
    if file_hash(directory / 'rows.jsonl') != metadata['input_sha256']:
        raise ValueError('Embedding cache belongs to different input rows')
    ids, values = load_embeddings(directory)
    if ids != [row['row_id'] for row in load_rows(directory)]:
        raise ValueError('Embedding IDs do not match the prepared row order')
    if values.dtype != np.float32:
        raise ValueError('Embeddings must use float32')
    if list(values.shape) != [metadata['rows'], metadata['dimensions']]:
        raise ValueError('Embedding dimensions do not match the cache metadata')
    for start in range(0, len(values), 4096):
        block = values[start:start + 4096]
        if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-4):
            raise ValueError('Embeddings must be finite unit vectors')
    return metadata


def embed_dataset(directory, model_cache, batch_size=64, threads=4, offline=False):
    if batch_size < 1 or threads < 1:
        raise ValueError('Batch size and thread count must be positive')
    directory = Path(directory)
    settings = {'model': MODEL, 'revision': REVISION, 'max_tokens': MAX_TOKENS,
                'pooling': 'token-weighted mean of non-overlapping chunk embeddings, then L2 normalization',
                'input_sha256': file_hash(directory / 'rows.jsonl')}
    if (directory / 'embeddings_meta.json').exists():
        metadata = validate_embeddings(directory)
        if any(metadata[key] != value for key, value in settings.items()):
            raise ValueError('Embedding settings changed; use a new output directory')
        print(f'{directory.name}: using checked embedding cache', flush=True)
        return metadata

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    started = time.perf_counter()
    model = SentenceTransformer(MODEL, revision=REVISION, device='cpu',
                                cache_folder=str(model_cache), local_files_only=offline)
    model.max_seq_length = MAX_TOKENS
    rows = load_rows(directory)
    if not rows:
        raise ValueError('Cannot embed an empty dataset')
    dimensions = model.get_embedding_dimension()
    temporary = directory / 'embeddings.part.npy'
    vectors = np.lib.format.open_memmap(temporary, mode='w+', dtype='float32',
                                        shape=(len(rows), dimensions))
    payload = MAX_TOKENS - model.tokenizer.num_special_tokens_to_add(pair=False)
    chunk_count = 0
    long_rows = 0
    encode_seconds = 0.0
    try:
        for start in range(0, len(rows), 256):
            selected = rows[start:start + 256]
            texts = [row['text'] for row in selected]
            token_lists = model.tokenizer(texts, add_special_tokens=False,
                                           truncation=False, verbose=False)['input_ids']
            chunks, owners, weights = [], [], []
            for index, (text, tokens) in enumerate(zip(texts, token_lists)):
                if len(tokens) <= payload:
                    chunks.append(text)
                    owners.append(index)
                    weights.append(max(1, len(tokens)))
                    continue
                long_rows += 1
                for offset in range(0, len(tokens), payload):
                    piece = tokens[offset:offset + payload]
                    chunks.append(model.tokenizer.decode(piece, skip_special_tokens=True))
                    owners.append(index)
                    weights.append(len(piece))
            before = time.perf_counter()
            encoded = model.encode(chunks, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            encode_seconds += time.perf_counter() - before
            vectors[start:start + len(selected)] = pool_chunks(encoded, owners, weights, len(selected))
            chunk_count += len(chunks)
            if start == 0 or (start // 256) % 20 == 0 or start + len(selected) == len(rows):
                print(f'{directory.name}: embedded {start + len(selected):,}/{len(rows):,} rows', flush=True)
        vectors.flush()
        del vectors
        os.replace(temporary, directory / 'embeddings.npy')
    finally:
        temporary.unlink(missing_ok=True)
    (directory / 'embedding_ids.json').write_text(json.dumps([row['row_id'] for row in rows]) + '\n')
    metadata = {**settings, 'rows': len(rows), 'dimensions': dimensions, 'dtype': 'float32',
                'device': 'cpu', 'threads': threads, 'batch_size': batch_size,
                'long_rows': long_rows, 'chunks': chunk_count,
                'encode_seconds': encode_seconds, 'total_seconds': time.perf_counter() - started,
                'packages': {pkg: version(pkg) for pkg in ['sentence-transformers', 'transformers', 'torch']},
                'checksums': {name: file_hash(directory / name)
                              for name in ['embeddings.npy', 'embedding_ids.json']}}
    (directory / 'embeddings_meta.json').write_text(json.dumps(metadata, indent=2) + '\n')
    validate_embeddings(directory)
    return metadata
