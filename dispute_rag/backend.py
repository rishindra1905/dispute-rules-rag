"""Pick the search backend: PostgreSQL when DATABASE_URL is set, otherwise DuckDB."""

from __future__ import annotations

from contextlib import contextmanager

from .config import Settings
from .retrieve import Retriever


@contextmanager
def retriever_factory(con, settings: Settings, embedder):
    """Yield make(mode, network_filter) -> Retriever for the configured backend."""
    if not settings.database_url:
        yield lambda mode, network_filter: Retriever(con, embedder, mode, network_filter)
        return

    from psycopg_pool import ConnectionPool

    from .pg import PostgresRetriever, publish

    publish(con, settings.database_url, embedder.id)
    with ConnectionPool(settings.database_url, min_size=1, max_size=5, check=ConnectionPool.check_connection) as pool:
        yield lambda mode, network_filter: PostgresRetriever(pool, embedder, mode, network_filter)
