"""Build the index: load documents, chunk the changed ones, embed only what is new.

Every stage is incremental and safe to re-run:
  - a document is written to rag.documents only when its content hash changed;
  - only changed documents are re-chunked (their old chunks are replaced);
  - a chunk is embedded only if (content_hash, embedder) is not already cached.
A second build with no source changes writes nothing and embeds nothing.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import duckdb

from .chunk import chunk_document, chunker_id
from .config import Settings
from .embed import get_embedder
from .sources import Document, load_documents
from .text import sha256

log = logging.getLogger(__name__)

EMBED_BATCH = 256


@dataclass
class BuildStats:
    run_id: str
    docs_seen: int = 0
    docs_new: int = 0
    docs_changed: int = 0
    docs_deleted: int = 0
    chunks_written: int = 0
    embeddings_computed: int = 0
    embeddings_reused: int = 0


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def upsert_documents(con: duckdb.DuckDBPyConnection, docs: list[Document], stats: BuildStats) -> list[Document]:
    """Append new versions and tombstones. Returns the documents whose content changed."""
    current = dict(con.execute("select doc_id, version_hash from rag.current_documents").fetchall())
    seen_ids = set()
    changed = []
    now = _now()
    for doc in docs:
        if doc.doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id {doc.doc_id!r}")
        seen_ids.add(doc.doc_id)
        version = sha256(f"{doc.title}\n{doc.network}\n{doc.body}")
        if current.get(doc.doc_id) == version:
            continue
        if doc.doc_id in current:
            stats.docs_changed += 1
        else:
            stats.docs_new += 1
        con.execute(
            "insert into rag.documents (doc_id, version_hash, source_id, network, title, url, is_sample,"
            " is_deleted, body, loaded_at, run_id) values (?, ?, ?, ?, ?, ?, ?, false, ?, ?, ?)",
            [
                doc.doc_id,
                version,
                doc.source_id,
                doc.network,
                doc.title,
                doc.url,
                doc.is_sample,
                doc.body,
                now,
                stats.run_id,
            ],
        )
        changed.append(doc)

    for doc_id in sorted(set(current) - seen_ids):
        stats.docs_deleted += 1
        con.execute(
            "insert into rag.documents (doc_id, version_hash, is_deleted, loaded_at, run_id) values (?, ?, true, ?, ?)",
            [doc_id, current[doc_id], now, stats.run_id],
        )
        con.execute("delete from rag.chunks where doc_id = ?", [doc_id])
    stats.docs_seen = len(docs)
    return changed


def rechunk(con: duckdb.DuckDBPyConnection, docs: list[Document], settings: Settings, stats: BuildStats) -> None:
    chunker = chunker_id(settings.chunk_max_words, settings.chunk_overlap_words)
    # A different chunk size means every document is re-chunked, not only the changed ones.
    stale = con.execute("select distinct doc_id from rag.chunks where chunker <> ?", [chunker]).fetchall()
    stale_ids = {row[0] for row in stale}
    to_chunk = {d.doc_id: d for d in docs}
    if stale_ids:
        for doc in load_current(con):
            if doc.doc_id in stale_ids:
                to_chunk.setdefault(doc.doc_id, doc)

    versions = dict(con.execute("select doc_id, version_hash from rag.current_documents").fetchall())
    for doc in to_chunk.values():
        con.execute("delete from rag.chunks where doc_id = ?", [doc.doc_id])
        rows = [
            (c.chunk_id, c.doc_id, versions[c.doc_id], c.section_id, c.heading_path, c.ordinal, c.text,
             c.embed_text, c.content_hash, c.n_words, chunker)
            for c in chunk_document(doc, settings.chunk_max_words, settings.chunk_overlap_words)
        ]  # fmt: skip
        if rows:
            con.executemany("insert into rag.chunks values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        stats.chunks_written += len(rows)


def load_current(con: duckdb.DuckDBPyConnection) -> list[Document]:
    rows = con.execute("select doc_id, title, network, source_id, url, body, is_sample from rag.current_documents")
    return [Document(*row[:6], is_sample=row[6]) for row in rows.fetchall()]


def embed_missing(con: duckdb.DuckDBPyConnection, embedder, stats: BuildStats) -> None:
    missing = con.execute(
        """
        select distinct c.content_hash, c.embed_text
        from rag.chunks c
        anti join rag.embeddings e on e.content_hash = c.content_hash and e.embedder = ?
        order by c.content_hash
        """,
        [embedder.id],
    ).fetchall()
    total = con.execute("select count(distinct content_hash) from rag.chunks").fetchone()[0]
    stats.embeddings_reused = total - len(missing)
    for start in range(0, len(missing), EMBED_BATCH):
        batch = missing[start : start + EMBED_BATCH]
        vectors = embedder.embed([text for _, text in batch])
        now = _now()
        con.executemany(
            "insert into rag.embeddings values (?, ?, ?, ?, ?)",
            [(h, embedder.id, vectors.shape[1], vec.tolist(), now) for (h, _), vec in zip(batch, vectors, strict=True)],
        )
        stats.embeddings_computed += len(batch)


def build(con: duckdb.DuckDBPyConnection, settings: Settings, embedder=None) -> BuildStats:
    stats = BuildStats(run_id=uuid.uuid4().hex[:12])
    started = _now()
    embedder = embedder or get_embedder(settings)
    docs = load_documents(settings)
    if not docs:
        raise RuntimeError(f"No documents found for SOURCE_MODE={settings.source_mode} (did you run `fetch`?)")
    con.execute("begin transaction")
    try:
        changed = upsert_documents(con, docs, stats)
        rechunk(con, changed, settings, stats)
        con.execute("commit")
    except Exception:
        con.execute("rollback")
        raise
    embed_missing(con, embedder, stats)
    con.execute(
        "insert into rag.pipeline_runs values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [stats.run_id, started, _now(), settings.source_mode, stats.docs_seen, stats.docs_new, stats.docs_changed,
         stats.docs_deleted, stats.chunks_written, stats.embeddings_computed, stats.embeddings_reused, embedder.id,
         chunker_id(settings.chunk_max_words, settings.chunk_overlap_words)],
    )  # fmt: skip
    log.info("build %s", asdict(stats))
    return stats
