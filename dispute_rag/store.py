"""The DuckDB store: documents, chunks, embeddings, pipeline runs and evaluation results.

Layout (schema `rag`):
  documents      append-only. One row per document version, plus a tombstone row
                 (is_deleted) when a document disappears from the source.
  chunks         chunks of the current version of each document.
  embeddings     cache keyed by (content_hash, embedder). A chunk whose text did not
                 change is never embedded twice, even after a re-chunk or a rebuild.
  pipeline_runs  one row per build, with counts for each stage.
  eval_runs      one row per evaluation run: eval set version and hash, corpus hash, config, metrics.
  eval_results   one row per question per evaluation run.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

SCHEMA = """
create schema if not exists rag;

create table if not exists rag.documents (
    doc_id        varchar   not null,
    version_hash  varchar   not null,
    source_id     varchar,
    network       varchar,
    title         varchar,
    url           varchar,
    is_sample     boolean,
    is_deleted    boolean   not null default false,
    body          varchar,
    loaded_at     timestamp not null,
    run_id        varchar   not null
);

create table if not exists rag.chunks (
    chunk_id      varchar primary key,
    doc_id        varchar not null,
    version_hash  varchar not null,
    section_id    varchar not null,
    heading_path  varchar not null,
    ordinal       integer not null,
    text          varchar not null,
    embed_text    varchar not null,
    content_hash  varchar not null,
    n_words       integer not null,
    chunker       varchar not null
);

create table if not exists rag.embeddings (
    content_hash  varchar   not null,
    embedder      varchar   not null,
    dims          integer   not null,
    vector        float[]   not null,
    created_at    timestamp not null,
    primary key (content_hash, embedder)
);

create table if not exists rag.pipeline_runs (
    run_id               varchar primary key,
    started_at           timestamp,
    finished_at          timestamp,
    source_mode          varchar,
    docs_seen            integer,
    docs_new             integer,
    docs_changed         integer,
    docs_deleted         integer,
    chunks_written       integer,
    embeddings_computed  integer,
    embeddings_reused    integer,
    embedder             varchar,
    chunker              varchar
);

create table if not exists rag.eval_runs (
    run_id            varchar primary key,
    created_at        timestamp,
    eval_set          varchar,
    eval_set_sha256   varchar,
    corpus_sha256     varchar,
    config            json,
    metrics           json
);

create table if not exists rag.eval_results (
    run_id                  varchar,
    question_id             varchar,
    answerable              boolean,
    network                 varchar,
    retrieved_sections      varchar[],
    recall_at_1             double,
    recall_at_3             double,
    recall_at_5             double,
    reciprocal_rank         double,
    confidence              double,
    abstained               boolean,
    abstention_correct      boolean,
    citation_valid_rate     double,
    citation_precision      double,
    key_fact_recall         double,
    supported_sentence_rate double,
    latency_ms              double,
    answer                  varchar
);

create or replace view rag.current_documents as
select * exclude (rn)
from (
    select *, row_number() over (partition by doc_id order by loaded_at desc, run_id desc) as rn
    from rag.documents
)
where rn = 1 and not is_deleted;
"""


def connect(path: Path | str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if Path(path).stem == "rag":
        # DuckDB names the catalog after the file, and a catalog called "rag" clashes with the schema.
        raise ValueError("Name the database file something other than rag.duckdb")
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


def corpus_sha256(con: duckdb.DuckDBPyConnection) -> str:
    """One hash for the whole indexed corpus, so an eval result can say exactly what it ran on."""
    row = con.execute(
        "select sha256(coalesce(string_agg(doc_id || ':' || version_hash, ',' order by doc_id), '')) "
        "from rag.current_documents"
    ).fetchone()
    return row[0]
