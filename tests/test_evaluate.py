import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dispute_rag import store
from dispute_rag.answer import Answer
from dispute_rag.config import REPO_ROOT
from dispute_rag.evaluate import (
    EvalSetChanged,
    compare_to_baseline,
    freeze_eval_set,
    key_fact_recall,
    load_eval_set,
    recall_at,
    reciprocal_rank,
    run_eval_command,
    supported_sentence_rate,
)
from dispute_rag.pipeline import build


def test_retrieval_metrics():
    ranked = ["a", "b", "c", "d"]
    assert recall_at(ranked, ["c"], 1) == 0 and recall_at(ranked, ["c"], 3) == 1
    assert recall_at(ranked, ["a", "z"], 5) == 0.5
    assert reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0


def test_key_fact_recall_accepts_alternatives():
    assert key_fact_recall("Send the tracking number.", ["proof of delivery|tracking", "signature"]) == 0.5


def test_supported_sentence_rate():
    chunks = {"c1": "Provide proof of delivery to the cardholder address."}
    good = Answer("Provide proof of delivery to the cardholder address [1].", ["c1"], False, "x")
    bad = Answer("Call the bank manager and ask for a refund [1].", ["c1"], False, "x")
    assert supported_sentence_rate(good, chunks) == 1.0
    assert supported_sentence_rate(bad, chunks) == 0.0


def test_baseline_gate():
    baseline = {"tolerance": 0.02, "gated_metrics": ["recall_at_5", "false_answer_rate"],
                "metrics": {"recall_at_5": 0.90, "false_answer_rate": 0.25}}  # fmt: skip
    assert compare_to_baseline({"recall_at_5": 0.89, "false_answer_rate": 0.25}, baseline) == []
    problems = compare_to_baseline({"recall_at_5": 0.80, "false_answer_rate": 0.50}, baseline)
    assert len(problems) == 2


def test_committed_eval_set_matches_manifest(settings):
    manifest, questions = load_eval_set(settings, "v1")
    assert manifest["questions"] == len(questions)
    assert {"id", "question", "answerable", "gold_sections", "must_mention"} <= set(questions[0])


def test_edited_eval_set_is_rejected(settings, tmp_path):
    evals = tmp_path / "evals"
    shutil.copytree(REPO_ROOT / "evals", evals)
    questions = evals / "sets" / "v1" / "questions.jsonl"
    questions.write_text(questions.read_text(encoding="utf-8").replace("Visa 13.1", "Visa 13.2", 1), encoding="utf-8")
    edited = settings.__class__(**{**settings.__dict__, "evals_dir": evals})
    with pytest.raises(EvalSetChanged):
        load_eval_set(edited, "v1")
    freeze_eval_set(questions.parent, "sample", "edited copy")  # a re-freeze makes it valid again
    load_eval_set(edited, "v1")


GATE = SimpleNamespace(matrix=True, check_baseline=True, update_baseline=False, limit=None)


def test_eval_meets_the_committed_baseline(settings, tmp_path):
    shipped = replace(settings, embedder="onnx")  # the baseline is recorded with the embedder that ships
    con = store.connect(shipped.duckdb_path)
    build(con, shipped)
    con.close()
    assert run_eval_command(shipped, GATE) == 0
    report = json.loads(next((tmp_path / "reports").glob("eval-*.json")).read_text(encoding="utf-8"))
    assert report["metrics"]["questions"] == 38
    assert {r["retriever"] for r in report["matrix"]} == {"bm25", "vector", "hybrid"}


def test_gate_blocks_a_weaker_embedder(settings, built):
    built.close()
    assert run_eval_command(settings, GATE) == 1
