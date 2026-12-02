"""Where documents come from.

- sample: the hand-written markdown files in corpus/sample (committed, offline).
- live:   the public documents listed in config/sources.csv, downloaded by `fetch`
          into data/raw (not committed: they belong to their publishers).
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .text import html_to_markdown, parse_front_matter

log = logging.getLogger(__name__)

USER_AGENT = "dispute-rules-rag/0.1 (personal research project)"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    network: str
    source_id: str
    url: str
    body: str  # markdown: '#' headings mark sections
    is_sample: bool


def read_sources(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_sample_documents(sample_dir: Path, sources: dict[str, dict[str, str]]) -> list[Document]:
    docs = []
    for path in sorted(sample_dir.rglob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        based_on = [s.strip() for s in meta.get("based_on", "").split(",") if s.strip()]
        first = sources.get(based_on[0], {}) if based_on else {}
        docs.append(
            Document(
                doc_id=meta.get("doc_id", path.stem),
                title=meta.get("title", path.stem),
                network=meta.get("network", "all"),
                source_id=",".join(based_on),
                url=first.get("url", ""),
                body=body,
                is_sample=True,
            )
        )
    return docs


def raw_path(raw_dir: Path, source: dict[str, str]) -> Path:
    ext = {"pdf": ".pdf", "html": ".html", "markdown": ".md"}[source["format"]]
    return raw_dir / f"{source['source_id']}{ext}"


def fetch_sources(settings: Settings, timeout: int = 60) -> dict[str, str]:
    """Download every source in sources.csv. A failed source is logged and skipped, the rest still load."""
    import requests

    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for source in read_sources(settings.sources_csv):
        target = raw_path(settings.raw_dir, source)
        try:
            response = session.get(source["url"], timeout=timeout)
            response.raise_for_status()
            target.write_bytes(response.content)
            meta = {
                "url": source["url"],
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "bytes": len(response.content),
                "content_type": response.headers.get("content-type", ""),
            }
            target.with_suffix(target.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            status[source["source_id"]] = f"ok ({len(response.content):,} bytes)"
        except Exception as exc:  # one bad source must not stop the others
            log.warning("could not fetch %s: %s", source["source_id"], exc)
            status[source["source_id"]] = f"failed: {exc}"
        time.sleep(1)  # be polite to the publishers' servers
    return status


def pdf_to_markdown(path: Path) -> str:
    from pypdf import PdfReader

    pages = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {number}\n\n{text}")
    return "\n\n".join(pages)


def load_live_documents(settings: Settings) -> list[Document]:
    docs = []
    for source in read_sources(settings.sources_csv):
        path = raw_path(settings.raw_dir, source)
        if not path.exists():
            log.warning("%s not downloaded yet (run `fetch`); skipping", source["source_id"])
            continue
        if source["format"] == "pdf":
            body = pdf_to_markdown(path)
        elif source["format"] == "html":
            body = html_to_markdown(path.read_text(encoding="utf-8", errors="replace"))
        else:
            body = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            Document(
                doc_id=source["source_id"],
                title=source["title"],
                network=source["network"],
                source_id=source["source_id"],
                url=source["url"],
                body=body,
                is_sample=False,
            )
        )
    return docs


def load_documents(settings: Settings) -> list[Document]:
    sources = {s["source_id"]: s for s in read_sources(settings.sources_csv)}
    if settings.source_mode == "sample":
        return load_sample_documents(settings.sample_dir, sources)
    if settings.source_mode == "live":
        return load_live_documents(settings)
    raise ValueError(f"SOURCE_MODE must be 'sample' or 'live', not {settings.source_mode!r}")
