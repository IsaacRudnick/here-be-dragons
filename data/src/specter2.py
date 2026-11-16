"""SPECTER2 proximity-adapter encoding and precomputed lookup."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from tqdm import tqdm

from config import SPECTER2_BASE_MODEL, SPECTER2_MAX_LENGTH, SPECTER2_PROXIMITY_ADAPTER
from .preprocessing import Paper, make_specter2_input
from .storage import EmbeddingStore, get_default_store

_TOKENIZER = None
_MODEL = None
_DEVICE = None


def _load_model(device: str | None = None):
    global _TOKENIZER, _MODEL, _DEVICE
    if _MODEL is None:
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        _DEVICE = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        _TOKENIZER = AutoTokenizer.from_pretrained(SPECTER2_BASE_MODEL)
        _MODEL = AutoAdapterModel.from_pretrained(SPECTER2_BASE_MODEL)
        _MODEL.load_adapter(SPECTER2_PROXIMITY_ADAPTER, source="hf", set_active=True)
        _MODEL.to(_DEVICE)
        _MODEL.eval()
    elif device is not None and str(_DEVICE) != device:
        raise ValueError(f"SPECTER2 is already loaded on {_DEVICE}; cannot switch to {device} in-process")
    return _TOKENIZER, _MODEL, _DEVICE


def _encode_batch(papers: list[tuple[str, str]], max_length: int, device: str | None) -> np.ndarray:
    import torch

    tokenizer, model, model_device = _load_model(device)
    texts = [make_specter2_input(title, abstract, tokenizer.sep_token) for title, abstract in papers]
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    inputs = {name: tensor.to(model_device) for name, tensor in inputs.items()}
    with torch.inference_mode():
        output = model(**inputs)
        vectors = output.last_hidden_state[:, 0, :]
    return vectors.to(dtype=torch.float32, device="cpu").numpy()


def _paper_batches(papers: Iterable[Paper], batch_size: int) -> Iterator[list[Paper]]:
    iterator = iter(papers)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def encode_papers_to_npy(
    papers: Iterable[Paper],
    count: int,
    output_path: str | Path,
    batch_size: int = 32,
    max_length: int = SPECTER2_MAX_LENGTH,
    device: str | None = None,
) -> int:
    """Encode in batches into a float32 .npy memmap; return embedding dimension."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if count < 1:
        raise ValueError("Cannot encode an empty corpus")

    _, model, _ = _load_model(device)
    dimension = int(model.config.hidden_size)
    output_path = Path(output_path)
    mapped = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=(count, dimension)
    )
    row = 0
    for batch in tqdm(
        _paper_batches(papers, batch_size),
        total=(count + batch_size - 1) // batch_size,
        desc="Encoding SPECTER2",
        unit="batches",
    ):
        vectors = _encode_batch([(paper.title, paper.abstract) for paper in batch], max_length, device)
        end = row + len(batch)
        mapped[row:end] = vectors
        row = end
    mapped.flush()
    del mapped
    if row != count:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"SPECTER2 produced {row} rows for {count} documents")
    return dimension


def make_paper_to_specter2(
    title: str,
    abstract: str,
    max_length: int = SPECTER2_MAX_LENGTH,
    device: str | None = None,
) -> np.ndarray:
    """Generate a new paper's SPECTER2 CLS vector (no normalization applied)."""
    return _encode_batch([(title, abstract)], max_length, device)[0]


def get_paper_specter2(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> np.ndarray:
    """Retrieve a stored vector; this function never runs the model."""
    return (store or get_default_store()).get_paper_specter2(arxiv_id)


def get_specter2_64(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> np.ndarray:
    """Retrieve a precomputed 64-dimensional SPECTER2 projection."""
    return (store or get_default_store()).get_specter2_64(arxiv_id)


def get_specter2_umap(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> np.ndarray:
    """Retrieve saved [x, y, red, green, blue] SPECTER2 plot data."""
    return (store or get_default_store()).get_specter2_umap(arxiv_id)