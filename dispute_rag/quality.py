"""Data quality checks on the index. Run after every build (CI does).

Each check returns (name, passed, detail). They are plain SQL so they can be read,
and copied into a dbt test or an Airflow check later, without the Python around them.
"""

from __future__ import annotations

import json

import duckdb

from .chunk import chunker_id
from .config import Settings
from .embed import get_embedder
from .evaluate import load_eval_set


def run_checks(con: duckdb.DuckDBPyConnection, settings: Settings, embedder=None) -> list[tuple[str, bool, str]]:
    embedder = embedder or get_embedder(settings)
    results = []

    def check(name: str, sql: str, params=None, expect_zero: bool = True):
        value = con.execute(sql, params or []).fetchone()[0]
        results.append((name, (value == 0) if expect_zero else bool(value), f"{value}"))

    check("index has documents", "select count(*) from rag.current_documents", expect_zero=False)
    check(
        "every document has at least one chunk",
        "select count(*) from rag.current_documents d where not exists "
        "(select 1 from rag.chunks c where c.doc_id = d.doc_id)",
    )
    check("no empty chunks", "select count(*) from rag.chunks where n_words = 0 or trim(text) = ''")
    check(
        "chunks are within the size limit",
        "select count(*) from rag.chunks where n_words > ?",
        [settings.chunk_max_words * 2],  # one long sentence may overflow the soft limit
    )
    check(
        "chunks belong to current document versions",
        "select count(*) from rag.chunks c left join rag.current_documents d "
        "on c.doc_id = d.doc_id and c.version_hash = d.version_hash where d.doc_id is null",
    )
    check(
        "all chunks use the configured chunker",
        "select count(*) from rag.chunks where chunker <> ?",
        [chunker_id(settings.chunk_max_words, settings.chunk_overlap_words)],
    )
    check(
        f"every chunk has an embedding ({embedder.id})",
        "select count(*) from rag.chunks c anti join rag.embeddings e "
        "on e.content_hash = c.content_hash and e.embedder = ?",
        [embedder.id],
    )
    check(
        "embeddings have one dimension per embedder",
        "select count(*) from (select embedder from rag.embeddings group by embedder "
        "having count(distinct dims) > 1 or min(len(vector)) <> max(dims))",
    )

    # The labeled questions must point at sections that exist, or recall is silently 0.
    manifest, questions = load_eval_set(settings)
    if manifest["corpus"] == settings.source_mode:
        sections = {row[0] for row in con.execute("select distinct section_id from rag.chunks").fetchall()}
        missing = sorted({g for q in questions for g in q["gold_sections"]} - sections)
        results.append(("eval gold sections exist in the index", not missing, json.dumps(missing) if missing else "0"))
    return results
