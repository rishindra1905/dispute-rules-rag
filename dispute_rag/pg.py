"""PostgreSQL + pgvector as the serving store.

The pipeline still builds its index in DuckDB (documents, chunks, embedding cache).
`publish` copies the current chunks and their vectors into Postgres, and
PostgresRetriever reads from there. BM25, rank fusion, the network filter and the
confidence score are inherited unchanged, so both backends can be scored by the
same eval.
"""

from __future__ import annotations

import duckdb
import psycopg

from .retrieve import CANDIDATES, Retriever

SCHEMA = """
create schema if not exists rag;
create table if not exists rag.serving_chunks (
    embedder      text not null,
    chunk_id      text not null,
    doc_id        text not null,
    section_id    text not null,
    title         text not null,
    heading_path  text not null,
    network       text not null,
    content       text not null,
    embed_text    text not null,
    embedding     vector not null,
    primary key (embedder, chunk_id)
);
"""

# Any constant works: it stops two app replicas publishing at the same moment.
LOCK_KEY = 726_001


def vector_literal(values) -> str:
    return "[" + ",".join(f"{v:.9g}" for v in values) + "]"


def publish(con: duckdb.DuckDBPyConnection, dsn: str, embedder_id: str) -> int:
    """Replace this embedder's rows in Postgres with the current DuckDB index, in one transaction."""
    rows = con.execute(
        """
        select c.chunk_id, c.doc_id, c.section_id, d.title, c.heading_path, d.network, c.text, c.embed_text, e.vector
        from rag.chunks c
        join rag.current_documents d using (doc_id)
        join rag.embeddings e on e.content_hash = c.content_hash and e.embedder = ?
        order by c.chunk_id
        """,
        [embedder_id],
    ).fetchall()
    if not rows:
        raise RuntimeError("Nothing to publish: build the index first")
    with psycopg.connect(dsn) as pg, pg.cursor() as cur:
        cur.execute("select pg_advisory_xact_lock(%s)", [LOCK_KEY])
        # Azure needs "vector" added to the azure.extensions server parameter first.
        cur.execute("create extension if not exists vector")
        cur.execute(SCHEMA)
        cur.execute("delete from rag.serving_chunks where embedder = %s", [embedder_id])
        cur.executemany(
            "insert into rag.serving_chunks values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            [(embedder_id, *r[:8], vector_literal(r[8])) for r in rows],
        )
    return len(rows)


class PostgresRetriever(Retriever):
    def __init__(self, pool, embedder, mode: str = "hybrid", network_filter: str = "auto"):
        self.pool = pool
        super().__init__(None, embedder, mode, network_filter)

    def _load_rows(self) -> list[tuple]:
        with self.pool.connection() as pg:
            return pg.execute(
                "select chunk_id, doc_id, section_id, title, heading_path, network, content, embed_text "
                'from rag.serving_chunks where embedder = %s order by chunk_id collate "C"',
                [self.embedder.id],
            ).fetchall()

    def _vector_ranked(self, question: str, allowed: list[str] | None) -> list[tuple[str, float]]:
        query = vector_literal(self.embedder.embed([question])[0].tolist())
        # <=> is pgvector's cosine distance. The search is exact (no ANN index): the corpus is small.
        with self.pool.connection() as pg:
            return pg.execute(
                """
                select chunk_id, 1 - (embedding <=> %(q)s::vector) as score
                from rag.serving_chunks
                where embedder = %(e)s and (%(a)s::text[] is null or network = any(%(a)s::text[]))
                order by score desc, chunk_id collate "C"
                limit %(n)s
                """,
                {"q": query, "e": self.embedder.id, "a": allowed, "n": CANDIDATES},
            ).fetchall()
