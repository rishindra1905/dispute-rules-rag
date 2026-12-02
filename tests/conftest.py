from pathlib import Path

import pytest

from dispute_rag import store
from dispute_rag.config import REPO_ROOT, get_settings
from dispute_rag.pipeline import build


@pytest.fixture
def settings(tmp_path: Path):
    return get_settings(
        source_mode="sample",
        sample_dir=REPO_ROOT / "corpus" / "sample",
        duckdb_path=tmp_path / "test.duckdb",
        reports_dir=tmp_path / "reports",
        raw_dir=tmp_path / "raw",
        embedder="hashing",
        retriever="hybrid",
        network_filter="auto",
        answerer="extractive",
        min_confidence=0.3,
        top_k=5,
        chunk_max_words=120,
        chunk_overlap_words=25,
    )


@pytest.fixture
def built(settings):
    """A connection to an index built from the sample corpus."""
    con = store.connect(settings.duckdb_path)
    build(con, settings)
    yield con
    con.close()
