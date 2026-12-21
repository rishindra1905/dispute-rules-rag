"""Command line: python -m dispute_rag <command>

fetch      download the public documents in config/sources.csv into data/raw
build      load documents, chunk, embed (incremental)
ask        answer one question with citations
eval       run the labeled question set and write a report
check      data quality checks on the index
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict

from . import store
from .answer import get_answerer
from .backend import retriever_factory
from .config import get_settings
from .embed import get_embedder


def cmd_fetch(settings, args) -> int:
    from .sources import fetch_sources

    status = fetch_sources(settings)
    for source_id, result in status.items():
        print(f"{source_id:36} {result}")
    return 0 if any(r.startswith("ok") for r in status.values()) else 1


def cmd_build(settings, args) -> int:
    from .pipeline import build

    with store.connect(settings.duckdb_path) as con:
        stats = build(con, settings)
    print(json.dumps(asdict(stats), indent=2))
    return 0


def cmd_ask(settings, args) -> int:
    with store.connect(settings.duckdb_path) as con:
        with retriever_factory(con, settings, get_embedder(settings)) as make:
            retriever = make(settings.retriever, settings.network_filter)
            retrieval = retriever.search(args.question, k=args.k or settings.top_k, network=args.network)
        answer = get_answerer(settings).answer(retrieval, idf=retriever.bm25.weight)
    print(f"\n{answer.text}\n")
    print(f"confidence {retrieval.confidence:.2f}   network filter: {retrieval.network or 'none'}   "
          f"answerer: {answer.model}   {answer.latency_ms:.0f} ms")  # fmt: skip
    print("\nSources:")
    for n, hit in enumerate(retrieval.hits, start=1):
        marker = "*" if hit.chunk_id in answer.citations else " "
        print(f" {marker}[{n}] {hit.title} > {hit.heading_path}  ({hit.section_id}, score {hit.score:.3f})")
    return 0


def cmd_eval(settings, args) -> int:
    from .evaluate import run_eval_command

    return run_eval_command(settings, args)


def cmd_check(settings, args) -> int:
    from .quality import run_checks

    with store.connect(settings.duckdb_path) as con:
        results = run_checks(con, settings)
    failed = 0
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name:45} {detail}")
        failed += not passed
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="dispute_rag", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch")
    sub.add_parser("build")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--k", type=int)
    ask.add_argument("--network", choices=["visa", "mastercard", "amex", "stripe"])
    ev = sub.add_parser("eval")
    ev.add_argument("--set", dest="eval_set")
    ev.add_argument("--matrix", action="store_true", help="also compare retrievers and network filter settings")
    ev.add_argument("--check-baseline", action="store_true", help="exit 1 if a gated metric regressed")
    ev.add_argument("--update-baseline", action="store_true", help="save this run's metrics as the new baseline")
    ev.add_argument("--limit", type=int, help="only the first N questions (useful for a cheap paid run)")
    sub.add_parser("check")
    args = parser.parse_args(argv)

    overrides = {}
    if getattr(args, "eval_set", None):
        overrides["eval_set"] = args.eval_set
    settings = get_settings(**overrides)
    commands = {"fetch": cmd_fetch, "build": cmd_build, "ask": cmd_ask, "eval": cmd_eval, "check": cmd_check}
    return commands[args.command](settings, args)


if __name__ == "__main__":
    sys.exit(main())
