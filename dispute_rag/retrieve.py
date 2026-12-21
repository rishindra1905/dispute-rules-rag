"""Retrieval: BM25 (keywords), vector search in DuckDB, and a hybrid of the two.

Hybrid uses reciprocal rank fusion (RRF): each chunk scores sum(1 / (60 + rank))
over the two ranked lists. RRF needs no score calibration between BM25 and cosine
similarity, which live on different scales.

Network filter: when a question names exactly one card network ("Visa 13.1 ..."),
the search is limited to that network plus Stripe and general documents. A Visa
question should not be answered from the Mastercard rules.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import duckdb

from .text import analyze

RRF_K = 60
CANDIDATES = 50

_NETWORK_PATTERNS = {
    "visa": r"\bvisa\b",
    "mastercard": r"\bmaster\s?card\b|\bmc\b",
    "amex": r"\bamex\b|\bamerican express\b",
}
SHARED_NETWORKS = ("stripe", "all")

# Query expansion: words people use that the rules documents spell differently.
SYNONYMS = {
    "amex": "american express",
    "chargeback": "dispute",
    "chargebacks": "disputes",
    "card member": "cardholder",
    "customer": "cardholder",
    "never arrived": "not received",
    "never showed up": "not received",
    "stolen card": "fraud unauthorized",
    "refund": "credit",
    "rebuttal": "dispute response",
    "charged twice": "duplicate",
    "double charged": "duplicate",
}


def expand_query(question: str) -> tuple[str, set[str]]:
    """Return the question with synonyms appended, and the words that were translated."""
    lowered = question.lower()
    matched = [p for p in SYNONYMS if re.search(rf"\b{re.escape(p)}\b", lowered)]
    if not matched:
        return question, set()
    translated = {t for p in matched for t in analyze(p)}
    return f"{question} {' '.join(SYNONYMS[p] for p in matched)}", translated


def detect_network(question: str) -> str | None:
    found = [net for net, pattern in _NETWORK_PATTERNS.items() if re.search(pattern, question, re.IGNORECASE)]
    return found[0] if len(found) == 1 else None


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    section_id: str
    title: str
    heading_path: str
    network: str
    text: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None


@dataclass
class Retrieval:
    question: str
    hits: list[Hit]
    confidence: float
    network: str | None
    mode: str
    detail: dict = field(default_factory=dict)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = sum(self.lengths) / max(len(docs), 1)
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # A word that never appears in the corpus is a strong sign the question is out of
        # scope, so it weighs as much as the rarest known word.
        self.unknown_idf = max(self.idf.values(), default=1.0)

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.lengths, strict=True):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out

    def weight(self, term: str) -> float:
        return self.idf.get(term, self.unknown_idf)


class Retriever:
    def __init__(self, con: duckdb.DuckDBPyConnection, embedder, mode: str = "hybrid", network_filter: str = "auto"):
        if mode not in {"hybrid", "vector", "bm25"}:
            raise ValueError(f"RETRIEVER must be hybrid, vector or bm25, not {mode!r}")
        self.con, self.embedder, self.mode, self.network_filter = con, embedder, mode, network_filter
        rows = self._load_rows()
        self.chunks = {r[0]: r for r in rows}
        self.order = [r[0] for r in rows]
        self.tokens = [analyze(r[7]) for r in rows]
        self.bm25 = BM25(self.tokens)

    def _load_rows(self) -> list[tuple]:
        return self.con.execute(
            """
            select c.chunk_id, c.doc_id, c.section_id, d.title, c.heading_path, d.network, c.text, c.embed_text
            from rag.chunks c join rag.current_documents d using (doc_id)
            order by c.chunk_id
            """
        ).fetchall()

    def _allowed(self, network: str | None) -> list[str] | None:
        return [network, *SHARED_NETWORKS] if network else None

    def _bm25_ranked(self, question: str, allowed: list[str] | None) -> list[tuple[str, float]]:
        scores = self.bm25.scores(analyze(question))
        ranked = [
            (cid, s)
            for cid, s in zip(self.order, scores, strict=True)
            if s > 0 and (allowed is None or self.chunks[cid][5] in allowed)
        ]
        return sorted(ranked, key=lambda x: (-x[1], x[0]))[:CANDIDATES]

    def _vector_ranked(self, question: str, allowed: list[str] | None) -> list[tuple[str, float]]:
        query = self.embedder.embed([question])[0].tolist()
        # The similarity search itself runs in DuckDB over the stored FLOAT[] vectors.
        return self.con.execute(
            """
            select c.chunk_id, list_cosine_similarity(e.vector, ?::float[]) as score
            from rag.chunks c
            join rag.embeddings e on e.content_hash = c.content_hash and e.embedder = ?
            join rag.current_documents d using (doc_id)
            where ?::varchar[] is null or list_contains(?::varchar[], d.network)
            order by score desc, c.chunk_id
            limit ?
            """,
            [query, self.embedder.id, allowed, allowed, CANDIDATES],
        ).fetchall()

    def confidence(self, query: str, hits: list[Hit], translated: frozenset[str] = frozenset()) -> float:
        """Share of the question's meaning (IDF-weighted terms) found in the top 3 chunks, 0 to 1.

        Words that query expansion translated ("amex" -> "american express") are left out
        when the corpus never uses them; their translation is scored instead.
        """
        terms = {t for t in analyze(query) if not (t in translated and t not in self.bm25.idf)}
        if not terms or not hits:
            return 0.0
        found: set[str] = set()
        for hit in hits[:3]:
            found.update(analyze(self.chunks[hit.chunk_id][7]))
        total = sum(self.bm25.weight(t) for t in terms)
        return sum(self.bm25.weight(t) for t in terms if t in found) / total

    def search(self, question: str, k: int = 5, network: str | None = None) -> Retrieval:
        if network is None and self.network_filter == "auto":
            network = detect_network(question)
        allowed = self._allowed(network)
        query, translated = expand_query(question)

        bm25 = self._bm25_ranked(query, allowed) if self.mode in {"bm25", "hybrid"} else []
        vector = self._vector_ranked(query, allowed) if self.mode in {"vector", "hybrid"} else []
        bm25_scores, vector_scores = dict(bm25), dict(vector)

        if self.mode == "bm25":
            ranked = bm25
        elif self.mode == "vector":
            ranked = vector
        else:
            fused: dict[str, float] = {}
            for ranking in (bm25, vector):
                for rank, (cid, _) in enumerate(ranking, start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda x: (-x[1], x[0]))

        hits = []
        for cid, score in ranked[:k]:
            r = self.chunks[cid]
            hits.append(
                Hit(cid, r[1], r[2], r[3], r[4], r[5], r[6], score, vector_scores.get(cid), bm25_scores.get(cid))
            )
        return Retrieval(question, hits, self.confidence(query, hits, frozenset(translated)), network, self.mode)
