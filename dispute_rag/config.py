"""Settings, read from environment variables (and a local .env file if present).

Everything that changes between a laptop run, CI and a live run lives here,
so the rest of the code never touches os.environ directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal .env reader: KEY=value lines, '#' comments. Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    # "sample" reads the hand-written files in corpus/sample (offline, used by tests and CI).
    # "live" reads the public documents downloaded by `fetch` into data/raw.
    source_mode: str
    sample_dir: Path
    sources_csv: Path
    raw_dir: Path

    duckdb_path: Path
    # Set to search in PostgreSQL + pgvector instead of DuckDB.
    database_url: str

    # Chunking. Words, not model tokens, so the numbers mean the same for every embedder.
    chunk_max_words: int
    chunk_overlap_words: int

    # "hashing" is local, free and deterministic (no download). "onnx" runs a small open
    # embedding model on the CPU (downloads it once, ~90 MB); the container uses it.
    # "sentence-transformers" runs the same model on PyTorch (requirements-llm.txt).
    embedder: str
    embed_model: str
    hashing_dims: int

    # Retrieval: "hybrid" (BM25 + vector, fused), "vector" or "bm25".
    retriever: str
    top_k: int
    # "auto" restricts the search to one card network when the question names exactly one.
    network_filter: str

    # Answering: "extractive" (no API key, picks cited sentences) or "claude" (Anthropic API, paid).
    answerer: str
    claude_model: str
    # Below this retrieval confidence the system says it does not know instead of answering.
    min_confidence: float

    evals_dir: Path
    eval_set: str
    reports_dir: Path


def get_settings(**overrides) -> Settings:
    load_dotenv()
    env = os.getenv
    settings = dict(
        source_mode=env("SOURCE_MODE", "sample"),
        sample_dir=Path(env("SAMPLE_DIR", str(REPO_ROOT / "corpus" / "sample"))),
        sources_csv=Path(env("SOURCES_CSV", str(REPO_ROOT / "config" / "sources.csv"))),
        raw_dir=Path(env("RAW_DIR", str(REPO_ROOT / "data" / "raw"))),
        duckdb_path=Path(env("DUCKDB_PATH", str(REPO_ROOT / "index.duckdb"))),
        database_url=env("DATABASE_URL", ""),
        chunk_max_words=int(env("CHUNK_MAX_WORDS", "120")),
        chunk_overlap_words=int(env("CHUNK_OVERLAP_WORDS", "25")),
        embedder=env("EMBEDDER", "hashing"),
        embed_model=env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        hashing_dims=int(env("HASHING_DIMS", "1024")),
        retriever=env("RETRIEVER", "hybrid"),
        top_k=int(env("TOP_K", "5")),
        network_filter=env("NETWORK_FILTER", "auto"),
        answerer=env("ANSWERER", "extractive"),
        claude_model=env("CLAUDE_MODEL", "claude-opus-5-5"),
        min_confidence=float(env("MIN_CONFIDENCE", "0.3")),
        evals_dir=Path(env("EVALS_DIR", str(REPO_ROOT / "evals"))),
        eval_set=env("EVAL_SET", "v1"),
        reports_dir=Path(env("REPORTS_DIR", str(REPO_ROOT / "reports"))),
    )
    settings.update(overrides)
    return Settings(**settings)
