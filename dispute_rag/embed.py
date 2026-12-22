"""Embedders. All return L2-normalised float32 vectors, so cosine similarity is a dot product.

- HashingEmbedder: no model, no download, no network, deterministic on every OS.
  Words (and word pairs) are hashed into a fixed-size vector. It captures shared
  vocabulary, not meaning, so it is the baseline a real embedding model must beat.
- SentenceTransformerEmbedder: a small open model (all-MiniLM-L6-v2 by default)
  run locally on the CPU. Captures meaning ("never arrived" ~ "not received").
- OnnxEmbedder: the same model on ONNX Runtime, without PyTorch, so it fits in a small
  container. This is what the deployed app and the CI gate use.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from .config import Settings
from .text import analyze


class HashingEmbedder:
    def __init__(self, dims: int = 1024):
        self.dims = dims
        self.id = f"hashing-v1-{dims}"

    def _index(self, feature: str) -> tuple[int, float]:
        # blake2b, not Python's hash(), which is randomised per process.
        h = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")
        return h % self.dims, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = analyze(text)
            unigrams = Counter(tokens)
            bigrams = Counter(f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False))
            # Word pairs get half weight: they add phrase information ("not received")
            # without drowning out single words.
            for counts, scale in ((unigrams, 1.0), (bigrams, 0.5)):
                for feature, tf in counts.items():
                    index, sign = self._index(feature)
                    out[row, index] += sign * scale * (1.0 + math.log(tf))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)
        self.id = f"st-{model_name.split('/')[-1]}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class OnnxEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # slow import, only needed for this embedder

        # Downloads once to FASTEMBED_CACHE_PATH. The Docker image ships with the files.
        self.model = TextEmbedding(model_name)
        self.id = f"onnx-{model_name.split('/')[-1]}"

    def embed(self, texts: list[str]) -> np.ndarray:
        # FastEmbed already returns normalised vectors for this model.
        return np.asarray(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)


def get_embedder(settings: Settings):
    if settings.embedder == "hashing":
        return HashingEmbedder(settings.hashing_dims)
    if settings.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embed_model)
    if settings.embedder == "onnx":
        return OnnxEmbedder(settings.embed_model)
    raise ValueError(f"EMBEDDER must be 'hashing', 'onnx' or 'sentence-transformers', not {settings.embedder!r}")
