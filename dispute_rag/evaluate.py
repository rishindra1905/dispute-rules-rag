"""Evaluation harness.

The labeled question set lives in evals/sets/<version>/questions.jsonl, next to a
manifest.json with its SHA-256. The set is versioned like data: editing questions
without making a new version fails the run, so two results with the same set
version were always measured on exactly the same questions.

Each question is labeled with the *sections* that answer it (not chunk ids), so the
labels survive any change to chunk size. Some questions are deliberately out of
scope: the right behaviour there is to say "not found".

Metrics
  retrieval (answerable questions)
    recall@k         share of gold sections found in the top k sections
    hit@k            1 if any gold section is in the top k
    mrr              1 / rank of the first gold section (0 if none in the top k)
  answer (answerable questions)
    citation_valid_rate      cited sources that exist among the retrieved chunks
    citation_precision       cited chunks that belong to a gold section
    key_fact_recall          expected facts ("must_mention") that appear in the answer
    supported_sentence_rate  answer sentences whose words are mostly found in the
                             chunks they cite (a cheap faithfulness check)
  abstention (all questions)
    abstention_accuracy      answered when answerable, abstained when not
    false_answer_rate        out-of-scope questions that got an answer anyway
"""

from __future__ import annotations

import json
import logging
import statistics
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import store
from .answer import Answer, get_answerer, strip_citations
from .backend import retriever_factory
from .config import Settings
from .embed import get_embedder
from .retrieve import Retrieval, Retriever
from .text import analyze, sha256, split_sentences

log = logging.getLogger(__name__)

KS = (1, 3, 5)
SUPPORT_THRESHOLD = 0.7  # share of a sentence's words that must appear in its cited chunks


class EvalSetChanged(Exception):
    pass


# ---------------------------------------------------------------- eval set


def set_dir(settings: Settings, version: str) -> Path:
    return settings.evals_dir / "sets" / version


def freeze_eval_set(directory: Path, corpus: str, description: str) -> dict:
    """Write manifest.json for a question file. Run once when a new version is created."""
    text = (directory / "questions.jsonl").read_text(encoding="utf-8")
    questions = [json.loads(line) for line in text.splitlines() if line.strip()]
    manifest = {
        "version": directory.name,
        "description": description,
        "corpus": corpus,
        "created": datetime.now(timezone.utc).date().isoformat(),
        "questions": len(questions),
        "answerable": sum(q["answerable"] for q in questions),
        "sha256": sha256(text),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_eval_set(settings: Settings, version: str | None = None) -> tuple[dict, list[dict]]:
    directory = set_dir(settings, version or settings.eval_set)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    text = (directory / "questions.jsonl").read_text(encoding="utf-8")
    if sha256(text) != manifest["sha256"]:
        raise EvalSetChanged(
            f"{directory / 'questions.jsonl'} no longer matches its manifest. "
            "Labeled sets are immutable: copy it to a new version folder and freeze that instead."
        )
    questions = [json.loads(line) for line in text.splitlines() if line.strip()]
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in eval set")
    return manifest, questions


# ---------------------------------------------------------------- metrics


def ranked_sections(retrieval: Retrieval) -> list[str]:
    return list(dict.fromkeys(hit.section_id for hit in retrieval.hits))


def recall_at(sections: list[str], gold: list[str], k: int) -> float:
    return len(set(sections[:k]) & set(gold)) / len(gold) if gold else 0.0


def reciprocal_rank(sections: list[str], gold: list[str]) -> float:
    for rank, section in enumerate(sections, start=1):
        if section in gold:
            return 1.0 / rank
    return 0.0


def key_fact_recall(answer_text: str, must_mention: list[str]) -> float:
    """Each expected fact may list alternatives separated by '|'; any one counts."""
    if not must_mention:
        return 1.0
    text = answer_text.lower()
    found = sum(any(alt.strip().lower() in text for alt in fact.split("|")) for fact in must_mention)
    return found / len(must_mention)


def supported_sentence_rate(answer: Answer, chunk_text: dict[str, str]) -> float:
    """Share of answer sentences whose content words are (mostly) found in the cited chunks.

    A lexical check, not a judge: it catches claims with no basis in the cited text,
    but not a sentence that reuses the source's words to say something different.
    """
    cited = set()
    for chunk_id in answer.citations:
        cited.update(analyze(chunk_text.get(chunk_id, "")))
    sentences = [s for s in split_sentences(strip_citations(answer.text)) if analyze(s)]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        terms = analyze(sentence)
        supported += sum(t in cited for t in terms) / len(terms) >= SUPPORT_THRESHOLD
    return supported / len(sentences)


@dataclass
class QuestionResult:
    question_id: str
    answerable: bool
    network: str | None
    retrieved_sections: list[str]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    confidence: float
    abstained: bool
    abstention_correct: bool
    citation_valid_rate: float
    citation_precision: float
    key_fact_recall: float
    supported_sentence_rate: float
    latency_ms: float
    answer: str


def score_question(question: dict, retrieval: Retrieval, answer: Answer) -> QuestionResult:
    sections = ranked_sections(retrieval)
    gold = question["gold_sections"]
    chunk_text = {h.chunk_id: h.text for h in retrieval.hits}
    chunk_section = {h.chunk_id: h.section_id for h in retrieval.hits}
    n_cited = len(answer.citations) + answer.invalid_citations
    answered = not answer.abstained
    return QuestionResult(
        question_id=question["id"],
        answerable=question["answerable"],
        network=question.get("network"),
        retrieved_sections=sections,
        recall_at_1=recall_at(sections, gold, 1),
        recall_at_3=recall_at(sections, gold, 3),
        recall_at_5=recall_at(sections, gold, 5),
        reciprocal_rank=reciprocal_rank(sections, gold),
        confidence=round(retrieval.confidence, 4),
        abstained=answer.abstained,
        abstention_correct=answered == question["answerable"],
        citation_valid_rate=(len(answer.citations) / n_cited) if n_cited else 0.0,
        citation_precision=(
            sum(chunk_section[c] in gold for c in answer.citations) / len(answer.citations) if answer.citations else 0.0
        ),
        key_fact_recall=key_fact_recall(answer.text, question["must_mention"]) if answered else 0.0,
        supported_sentence_rate=supported_sentence_rate(answer, chunk_text) if answered else 0.0,
        latency_ms=answer.latency_ms,
        answer=answer.text,
    )


def _mean(values) -> float:
    values = list(values)
    return round(statistics.fmean(values), 4) if values else 0.0


def aggregate(results: list[QuestionResult]) -> dict:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    answered = [r for r in answerable if not r.abstained]
    return {
        "questions": len(results),
        "answerable": len(answerable),
        "recall_at_1": _mean(r.recall_at_1 for r in answerable),
        "recall_at_3": _mean(r.recall_at_3 for r in answerable),
        "recall_at_5": _mean(r.recall_at_5 for r in answerable),
        "hit_at_5": _mean(r.recall_at_5 > 0 for r in answerable),
        "mrr": _mean(r.reciprocal_rank for r in answerable),
        "answered_rate": _mean(not r.abstained for r in answerable),
        # Answer-quality metrics are averaged over every answerable question; an abstention scores 0.
        "citation_valid_rate": _mean(r.citation_valid_rate for r in answered) if answered else 0.0,
        "citation_precision": _mean(r.citation_precision for r in answerable),
        "key_fact_recall": _mean(r.key_fact_recall for r in answerable),
        "supported_sentence_rate": _mean(r.supported_sentence_rate for r in answered) if answered else 0.0,
        "abstention_accuracy": _mean(r.abstention_correct for r in results),
        "false_answer_rate": _mean(not r.abstained for r in unanswerable),
        "latency_ms_p50": round(statistics.median(r.latency_ms for r in results), 1) if results else 0.0,
    }


def by_network(results: list[QuestionResult]) -> dict[str, dict]:
    out = {}
    for network in sorted({r.network or "none" for r in results if r.answerable}):
        group = [r for r in results if r.answerable and (r.network or "none") == network]
        out[network] = {
            "questions": len(group),
            "recall_at_5": _mean(r.recall_at_5 for r in group),
            "mrr": _mean(r.reciprocal_rank for r in group),
            "key_fact_recall": _mean(r.key_fact_recall for r in group),
        }
    return out


# ---------------------------------------------------------------- running


def evaluate(questions: list[dict], retriever: Retriever, answerer, k: int) -> list[QuestionResult]:
    results = []
    for question in questions:
        retrieval = retriever.search(question["question"], k=k)
        answer = answerer.answer(retrieval, idf=retriever.bm25.weight)
        results.append(score_question(question, retrieval, answer))
    return results


def run_matrix(make_retriever, settings: Settings, questions: list[dict]) -> list[dict]:
    """Retrieval metrics for every retriever and network-filter setting (no answering, no cost)."""
    answerable = [q for q in questions if q["answerable"]]
    rows = []
    for mode in ("bm25", "vector", "hybrid"):
        for network_filter in ("off", "auto"):
            retriever = make_retriever(mode, network_filter)
            sections = [ranked_sections(retriever.search(q["question"], k=settings.top_k)) for q in answerable]
            golds = [q["gold_sections"] for q in answerable]
            rows.append(
                {
                    "retriever": mode,
                    "network_filter": network_filter,
                    "recall_at_1": _mean(recall_at(s, g, 1) for s, g in zip(sections, golds, strict=True)),
                    "recall_at_5": _mean(recall_at(s, g, 5) for s, g in zip(sections, golds, strict=True)),
                    "mrr": _mean(reciprocal_rank(s, g) for s, g in zip(sections, golds, strict=True)),
                }
            )
    return rows


def threshold_sweep(results: list[QuestionResult]) -> list[dict]:
    """How the abstention threshold trades answered questions against false answers."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    rows = []
    for step in range(1, 8):
        threshold = step / 10
        rows.append(
            {
                "min_confidence": threshold,
                "answered_rate": _mean(r.confidence >= threshold for r in answerable),
                "false_answer_rate": _mean(r.confidence >= threshold for r in unanswerable),
            }
        )
    return rows


def compare_to_baseline(metrics: dict, baseline: dict) -> list[str]:
    """Return one message per gated metric that got worse by more than the tolerance."""
    problems = []
    tolerance = baseline.get("tolerance", 0.02)
    for name in baseline["gated_metrics"]:
        before, now = baseline["metrics"][name], metrics[name]
        # false_answer_rate is the one metric where lower is better.
        worse = now - before if name == "false_answer_rate" else before - now
        if worse > tolerance:
            problems.append(f"{name}: {before:.3f} -> {now:.3f} (allowed drop {tolerance:.3f})")
    return problems


def write_report(path_base: Path, report: dict, results: list[QuestionResult], baseline_problems: list[str] | None):
    path_base.parent.mkdir(parents=True, exist_ok=True)
    path_base.with_suffix(".json").write_text(
        json.dumps({**report, "results": [asdict(r) for r in results]}, indent=2), encoding="utf-8"
    )
    m = report["metrics"]
    lines = [
        f"# Eval report {report['run_id']}",
        "",
        f"Eval set **{report['eval_set']}** ({m['questions']} questions, {m['answerable']} answerable) · "
        f"corpus `{report['corpus_sha256'][:12]}` · retriever **{report['config']['retriever']}** · "
        f"embedder `{report['config']['embedder']}` · answerer `{report['config']['answerer']}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {name} | {value} |" for name, value in m.items()],
        "",
        "## By network",
        "",
        "| Network | Questions | Recall@5 | MRR | Key facts |",
        "|---|---|---|---|---|",
        *[
            f"| {net} | {v['questions']} | {v['recall_at_5']} | {v['mrr']} | {v['key_fact_recall']} |"
            for net, v in report["by_network"].items()
        ],
    ]
    if report.get("matrix"):
        lines += ["", "## Retriever comparison", "", "| Retriever | Network filter | Recall@1 | Recall@5 | MRR |",
                  "|---|---|---|---|---|"]  # fmt: skip
        lines += [
            f"| {r['retriever']} | {r['network_filter']} | {r['recall_at_1']} | {r['recall_at_5']} | {r['mrr']} |"
            for r in report["matrix"]
        ]
    misses = [
        r
        for r in results
        if (r.answerable and (r.recall_at_5 == 0 or r.key_fact_recall < 1)) or not r.abstention_correct
    ]
    if misses:
        lines += ["", "## Questions to look at", "", "| Question | Problem |", "|---|---|"]
        for r in misses:
            problem = []
            if not r.abstention_correct:
                problem.append("answered out-of-scope question" if not r.answerable else "abstained")
            if r.answerable and r.recall_at_5 == 0:
                problem.append("gold section not retrieved")
            elif r.answerable and not r.abstained and r.key_fact_recall < 1:
                problem.append(f"missing facts ({r.key_fact_recall:.2f})")
            lines.append(f"| {r.question_id} | {', '.join(problem)} |")
    if report.get("threshold_sweep"):
        lines += ["", "## Abstention threshold (retrieval confidence)", "",
                  "| min_confidence | Answerable questions answered | Out-of-scope questions answered |",
                  "|---|---|---|"]  # fmt: skip
        lines += [
            f"| {r['min_confidence']} | {r['answered_rate']} | {r['false_answer_rate']} |"
            for r in report["threshold_sweep"]
        ]
    if baseline_problems is not None:
        lines += ["", "## Baseline check", ""]
        lines += [f"- REGRESSION {p}" for p in baseline_problems] or ["No gated metric regressed."]
    path_base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_run(con, report: dict, results: list[QuestionResult]) -> None:
    con.execute(
        "insert into rag.eval_runs values (?, ?, ?, ?, ?, ?, ?)",
        [
            report["run_id"],
            datetime.now(timezone.utc).replace(tzinfo=None),
            report["eval_set"],
            report["eval_set_sha256"],
            report["corpus_sha256"],
            json.dumps(report["config"]),
            json.dumps(report["metrics"]),
        ],
    )
    con.executemany(
        "insert into rag.eval_results values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(report["run_id"], *asdict(r).values()) for r in results],
    )


def run_eval_command(settings: Settings, args) -> int:
    manifest, questions = load_eval_set(settings)
    if manifest["corpus"] != settings.source_mode:
        log.warning("eval set %s is labeled for the %s corpus but SOURCE_MODE=%s: gold sections will not match",
                    manifest["version"], manifest["corpus"], settings.source_mode)  # fmt: skip
    if args.limit:
        questions = questions[: args.limit]
    embedder = get_embedder(settings)
    with store.connect(settings.duckdb_path) as con:
        with retriever_factory(con, settings, embedder) as make:
            retriever = make(settings.retriever, settings.network_filter)
            results = evaluate(questions, retriever, get_answerer(settings), settings.top_k)
            report = {
                "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
                "eval_set": manifest["version"],
                "eval_set_sha256": manifest["sha256"],
                "corpus_sha256": store.corpus_sha256(con),
                "config": {
                    "retriever": settings.retriever,
                    "network_filter": settings.network_filter,
                    "top_k": settings.top_k,
                    "embedder": embedder.id,
                    "chunk_max_words": settings.chunk_max_words,
                    "chunk_overlap_words": settings.chunk_overlap_words,
                    "answerer": settings.answerer
                    if settings.answerer != "claude"
                    else f"claude:{settings.claude_model}",
                    "min_confidence": settings.min_confidence,
                },
                "metrics": aggregate(results),
                "by_network": by_network(results),
                "matrix": run_matrix(make, settings, questions) if args.matrix else None,
            }
            report["threshold_sweep"] = threshold_sweep(results) if args.matrix else None
            save_run(con, report, results)

    baseline_path = settings.evals_dir / "baseline.json"
    problems = None
    if args.check_baseline:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline["eval_set_sha256"] != report["eval_set_sha256"] or baseline["config"] != report["config"]:
            log.warning("baseline was recorded with a different eval set or config; comparing anyway")
        if baseline["corpus_sha256"] != report["corpus_sha256"]:
            log.warning("baseline was recorded on a different corpus version")
        problems = compare_to_baseline(report["metrics"], baseline)

    report_base = settings.reports_dir / f"eval-{report['run_id']}"
    write_report(report_base, report, results, problems)
    (settings.reports_dir / "latest.md").write_text(
        report_base.with_suffix(".md").read_text(encoding="utf-8"), encoding="utf-8"
    )

    if args.update_baseline:
        baseline = {
            "eval_set": report["eval_set"],
            "eval_set_sha256": report["eval_set_sha256"],
            "corpus_sha256": report["corpus_sha256"],
            "config": report["config"],
            "tolerance": 0.02,
            "gated_metrics": ["recall_at_5", "mrr", "key_fact_recall", "abstention_accuracy", "false_answer_rate"],
            "metrics": report["metrics"],
        }
        baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"baseline updated: {baseline_path}")

    print(report_base.with_suffix(".md").read_text(encoding="utf-8"))
    if problems:
        print("\n".join(["REGRESSION:", *problems]))
        return 1
    return 0
