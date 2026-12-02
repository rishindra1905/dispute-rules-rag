"""Answer a question from retrieved chunks, with numbered citations.

Two answerers share one interface so the eval can compare them on the same questions:
  - ExtractiveAnswerer: no API key. Picks the sentences that best match the question
    from the retrieved chunks and cites where each came from. Cannot paraphrase, so it
    is faithful by construction; the question is whether it picks the right sentences.
  - ClaudeAnswerer: Claude through the Anthropic API (paid, needs ANTHROPIC_API_KEY).
    Writes a real answer, constrained by a JSON schema, and must cite the sources it used.

Both refuse to answer ("abstain") when the retrieved text does not cover the question.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .retrieve import Retrieval
from .text import analyze, split_sentences

ABSTAIN_TEXT = "I could not find this in the indexed dispute documents."

# Most questions here ask "what evidence wins X?". When they do, sentences that actually
# list evidence beat sentences that only restate the claim. A simple answer-type cue.
_EVIDENCE_QUESTION = {"evide", "proof", "prove", "send", "submit", "win", "wins", "docum", "show"}
_EVIDENCE_SENTENCE = {"evide", "proof", "show", "provi", "use", "inclu", "give", "submi"}
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    text: str
    citations: list[str]  # chunk ids, in the order cited
    abstained: bool
    model: str
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    invalid_citations: int = 0  # citation numbers that point at no retrieved chunk
    notes: list[str] = field(default_factory=list)


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


class ExtractiveAnswerer:
    name = "extractive"

    def __init__(self, min_confidence: float = 0.3, max_sentences: int = 3):
        self.min_confidence = min_confidence
        self.max_sentences = max_sentences

    def answer(self, retrieval: Retrieval, idf=None) -> Answer:
        start = time.perf_counter()
        if not retrieval.hits or retrieval.confidence < self.min_confidence:
            return Answer(ABSTAIN_TEXT, [], True, "extractive-v1", (time.perf_counter() - start) * 1000)

        weight = idf or (lambda _t: 1.0)
        question_terms = set(analyze(retrieval.question))
        asks_for_evidence = bool(question_terms & _EVIDENCE_QUESTION)
        candidates = []
        for rank, hit in enumerate(retrieval.hits):
            # Words in the section heading count for every sentence under it, at half weight:
            # "proof of delivery" matters because it sits under "13.1 ... not received".
            heading_terms = set(analyze(hit.heading_path))
            for position, sentence in enumerate(split_sentences(hit.text)):
                terms = set(analyze(sentence))
                overlap = sum(weight(t) for t in question_terms & terms)
                overlap += 0.5 * sum(weight(t) for t in (question_terms & heading_terms) - terms)
                if asks_for_evidence and terms & _EVIDENCE_SENTENCE:
                    overlap *= 1.5
                if overlap > 0:
                    # Prefer sentences from higher-ranked chunks when overlap is similar.
                    candidates.append((overlap * (1.0 - 0.05 * rank), rank, position, sentence))

        chosen, seen = [], set()
        for _, rank, position, sentence in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
            key = sentence.lower()
            if key not in seen:
                seen.add(key)
                chosen.append((rank, position, sentence))
            if len(chosen) == self.max_sentences:
                break
        if not chosen:
            return Answer(ABSTAIN_TEXT, [], True, "extractive-v1", (time.perf_counter() - start) * 1000)

        chosen.sort()  # read in source order: best chunk first, sentences in document order
        text = " ".join(f"{sentence} [{rank + 1}]" for rank, _, sentence in chosen)
        citations = list(dict.fromkeys(retrieval.hits[rank].chunk_id for rank, _, _ in chosen))
        return Answer(text, citations, False, "extractive-v1", (time.perf_counter() - start) * 1000)


SYSTEM_PROMPT = """You answer questions about card payment disputes (chargebacks): what a dispute
reason code means, and what evidence a merchant should submit to win it.

Rules:
- Use only the numbered sources in the user message. Do not use outside knowledge.
- Put the source number in square brackets after each sentence that uses it, like [2].
- List every source number you cited in "citations".
- If the sources do not answer the question, set "abstained" to true and say briefly that
  the indexed documents do not cover it. Do not guess.
- Be concise: at most five sentences. Name concrete evidence documents and fields."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "abstained": {"type": "boolean"},
    },
    "required": ["answer", "citations", "abstained"],
    "additionalProperties": False,
}


def format_sources(retrieval: Retrieval) -> str:
    parts = []
    for n, hit in enumerate(retrieval.hits, start=1):
        parts.append(f'<source id="{n}" title="{hit.title}" section="{hit.heading_path}">\n{hit.text}\n</source>')
    return "<sources>\n" + "\n".join(parts) + "\n</sources>"


class ClaudeAnswerer:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", client=None):
        if client is None:
            import anthropic  # imported here so the free path needs neither the package nor a key

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment (or .env)
        self.client = client
        self.model = model

    def answer(self, retrieval: Retrieval, idf=None) -> Answer:
        start = time.perf_counter()
        if not retrieval.hits:
            return Answer(ABSTAIN_TEXT, [], True, self.model, 0.0)
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"{format_sources(retrieval)}\n\n<question>{retrieval.question}</question>",
                }
            ],
            # The reply always matches ANSWER_SCHEMA. Low effort: a short grounded answer
            # over five passages is not a hard reasoning task.
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
            # If the model declines a request, let the API retry it on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        latency = (time.perf_counter() - start) * 1000
        usage = response.usage
        if response.stop_reason == "refusal":
            return Answer(ABSTAIN_TEXT, [], True, response.model, latency, usage.input_tokens, usage.output_tokens,
                          notes=["model declined"])  # fmt: skip
        data = json.loads(next(b.text for b in response.content if b.type == "text"))
        numbers = list(dict.fromkeys(data["citations"] + [int(n) for n in _CITATION.findall(data["answer"])]))
        valid = [n for n in numbers if 1 <= n <= len(retrieval.hits)]
        return Answer(
            text=data["answer"],
            citations=list(dict.fromkeys(retrieval.hits[n - 1].chunk_id for n in valid)),
            abstained=bool(data["abstained"]),
            model=response.model,
            latency_ms=latency,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            invalid_citations=len(numbers) - len(valid),
        )


def get_answerer(settings):
    if settings.answerer == "extractive":
        return ExtractiveAnswerer(settings.min_confidence)
    if settings.answerer == "claude":
        return ClaudeAnswerer(settings.claude_model)
    raise ValueError(f"ANSWERER must be 'extractive' or 'claude', not {settings.answerer!r}")
