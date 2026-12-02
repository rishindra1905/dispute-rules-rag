import shutil

from dispute_rag import store
from dispute_rag.config import REPO_ROOT
from dispute_rag.pipeline import build
from dispute_rag.quality import run_checks


def count(con, sql):
    return con.execute(sql).fetchone()[0]


def test_first_build_then_rebuild_is_a_no_op(settings, built):
    docs = count(built, "select count(*) from rag.current_documents")
    chunks = count(built, "select count(*) from rag.chunks")
    assert docs == 10 and chunks > 30

    again = build(built, settings)
    assert (again.docs_new, again.docs_changed, again.chunks_written, again.embeddings_computed) == (0, 0, 0, 0)
    assert again.embeddings_reused == count(built, "select count(distinct content_hash) from rag.chunks")
    assert count(built, "select count(*) from rag.documents") == docs  # nothing appended


def test_changed_and_deleted_documents(settings, tmp_path):
    corpus = tmp_path / "corpus"
    shutil.copytree(REPO_ROOT / "corpus" / "sample", corpus)
    local = settings.__class__(**{**settings.__dict__, "sample_dir": corpus})
    con = store.connect(local.duckdb_path)
    build(con, local)

    target = corpus / "visa" / "visa-processing-errors.md"
    target.write_text(
        target.read_text(encoding="utf-8") + "\n## 12.6.3 New code\nA brand new rule.\n", encoding="utf-8"
    )
    (corpus / "amex" / "amex-disputes.md").unlink()
    stats = build(con, local)

    assert (stats.docs_changed, stats.docs_deleted, stats.docs_new) == (1, 1, 0)
    # Only the new section needed an embedding: unchanged sections were reused from the cache.
    assert stats.embeddings_computed == 1
    assert count(con, "select count(*) from rag.chunks where doc_id = 'amex-disputes'") == 0
    assert count(con, "select count(*) from rag.current_documents where doc_id = 'amex-disputes'") == 0
    assert count(con, "select count(*) from rag.documents where doc_id = 'amex-disputes'") == 2  # version + tombstone
    con.close()


def test_new_chunk_size_rechunks_everything(settings, built):
    smaller = settings.__class__(**{**settings.__dict__, "chunk_max_words": 30, "chunk_overlap_words": 5})
    stats = build(built, smaller)
    assert stats.docs_changed == 0 and stats.chunks_written > 0
    assert count(built, "select count(distinct chunker) from rag.chunks") == 1


def test_quality_checks_pass_on_sample(settings, built):
    failures = [r for r in run_checks(built, settings) if not r[1]]
    assert failures == []


def test_database_file_named_like_the_schema_is_refused(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        store.connect(tmp_path / "rag.duckdb")
