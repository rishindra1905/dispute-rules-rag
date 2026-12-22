# Dispute Rules RAG

Ask "what evidence wins this dispute?" and get an answer with citations, retrieved from
public card-network and Stripe dispute rules. Every change is scored against a versioned,
hand-labeled question set, and CI fails if retrieval or answer quality drops.

- **Ingestion** from public sources (Stripe docs as markdown, Visa and Mastercard rule books as PDF),
  incremental: unchanged documents are skipped, deleted ones get a tombstone row
- **Heading-aware chunking** with sentence overlap; every chunk keeps its section id and heading path
- **Embeddings store in DuckDB** (`FLOAT[]` column) with a cache keyed by content hash, so a chunk is
  never embedded twice; vector search runs in SQL (`list_cosine_similarity`)
- **Hybrid retrieval**: BM25 plus vector search fused with reciprocal rank fusion, a card-network
  metadata filter and query expansion for dispute jargon
- **Two answerers** behind one interface: an extractive baseline (free, no key) and Claude
  (structured JSON output, must cite its sources)
- **Evaluation harness**: recall@k, MRR, citation validity and precision, key-fact recall, a
  faithfulness check, abstention on out-of-scope questions; results stored in DuckDB and as reports
- **Data quality checks** on the index and **GitHub Actions** CI with a regression gate against a
  committed baseline

## Web app and API

**Live demo:** https://dispute-rag-api.gentlemeadow-6df87891.eastus2.azurecontainerapps.io (Azure Container Apps with Azure Database for PostgreSQL; the
first request after idle time is slow).

A FastAPI service (`POST /api/ask`, `GET /healthz`) with a small React page, searching either
DuckDB or PostgreSQL with pgvector.

```bash
docker compose up --build      # app + PostgreSQL, then open http://localhost:8000
```

Without Docker (Windows: use `py`):

```bash
python run.py setup
cd web && npm ci && npm run build && cd ..
python run.py serve
```

Set `DATABASE_URL` to search in PostgreSQL. BM25, rank fusion and the confidence score are the
same code on both backends, and CI scores both against the same baseline. The container answers
with the free extractive answerer over the sample corpus, using `all-MiniLM-L6-v2` embeddings on ONNX
Runtime. The model is baked into the image, so startup needs no download. The paid Claude answerer is refused
unless `ALLOW_PAID_API=1` is also set. Azure deployment steps: [deploy/azure.md](deploy/azure.md).

## Architecture

```mermaid
flowchart LR
    A[config/sources.csv<br/>Stripe docs, Visa rules,<br/>Mastercard guide] -->|fetch| B[data/raw<br/>md, pdf]
    S[corpus/sample<br/>hand-written summaries] --> C
    B -->|parse to markdown| C[(rag.documents<br/>append-only,<br/>content hash)]
    C -->|changed docs only| D[(rag.chunks<br/>section id,<br/>heading path)]
    D -->|new content hashes only| E[(rag.embeddings<br/>cache per embedder)]
    D & E --> F[hybrid retriever<br/>BM25 + vector, RRF,<br/>network filter]
    F --> G[answerer<br/>extractive or Claude]
    H[evals/sets/v1<br/>labeled questions<br/>+ manifest hash] --> I[eval harness]
    F & G --> I
    I --> J[(rag.eval_runs,<br/>rag.eval_results)]
    I --> K[reports/*.md<br/>baseline gate in CI]
```

| Table | Grain | Notes |
|---|---|---|
| `rag.documents` | one row per document version | Append-only. A new row only when the content hash changes; a tombstone row when a document disappears. `rag.current_documents` is the latest live version. |
| `rag.chunks` | one row per chunk of a current document | `section_id` (e.g. `visa-consumer-disputes#13-1-merchandise-or-services-not-received`), `heading_path`, `content_hash`, `chunker` version. |
| `rag.embeddings` | one row per (content_hash, embedder) | The cache. Re-chunking or rebuilding reuses every vector whose text did not change. |
| `rag.pipeline_runs` | one row per build | Documents new, changed and deleted; chunks written; embeddings computed and reused. |
| `rag.eval_runs`, `rag.eval_results` | one row per eval run, per question | Eval set version and hash, corpus hash, config, every metric. |

## Quick start (no account, no API key, no network, about 2 minutes)

Needs Python 3.11 to 3.13. The demo uses the **sample corpus** in `corpus/sample`: ten short
summaries written for this project that paraphrase the public sources (they are marked as samples
and are not official text).

**Windows (PowerShell)**

```powershell
git clone https://github.com/rishindra1905/dispute-rules-rag.git
cd dispute-rules-rag
py run.py setup
py run.py demo
```

**macOS / Linux**

```bash
git clone https://github.com/rishindra1905/dispute-rules-rag.git
cd dispute-rules-rag
python3 run.py setup
python3 run.py demo
```

`demo` builds the index, runs the data checks, answers two questions and prints the eval report.
Ask your own question with `run.py ask "..."`:

```
> py run.py ask "What evidence wins a Visa 13.1 merchandise not received dispute?"

Examples: Visa 13.1 (merchandise or services not received), ... [1] Strong evidence is proof of
delivery to the address the cardholder gave, such as a carrier tracking record showing delivery,
or a signed delivery confirmation. [2] Proof of delivery wins a not-received dispute but does
nothing for a canceled-subscription dispute. [3]

confidence 1.00   network filter: visa   answerer: extractive-v1   0 ms

Sources:
 *[1] Stripe dispute categories and network reason codes > Product not received
 *[2] Visa 13.x consumer disputes > 13.1 Merchandise or services not received
 ...
```

Other tasks: `run.py test` (lint and unit tests), `run.py eval` (eval plus the baseline check).

## How it is evaluated

`evals/sets/v1/questions.jsonl` holds 38 hand-labeled questions: 34 answerable (Visa, Mastercard,
American Express, Stripe API fields, general process, and two paraphrased questions that avoid the
documents' wording) and 4 out of scope (the right answer is "not found").

- **Labels point at sections, not chunks.** A question's gold answer is a section id such as
  `visa-fraud-card-absent#compelling-evidence-3-0`. Changing the chunk size never invalidates the labels.
- **The set is versioned like data.** `manifest.json` stores the file's SHA-256. If a question is
  edited without creating a new version, the eval refuses to run, so two results that say "v1" were
  measured on identical questions. Every run also records a hash of the indexed corpus and its config.
- **Regression gate.** `evals/baseline.json` holds the accepted metrics. CI runs the eval and fails
  if `recall_at_5`, `mrr`, `key_fact_recall`, `abstention_accuracy` or `false_answer_rate` gets worse
  by more than 0.02. Run `python -m dispute_rag eval --update-baseline` to accept a new baseline
  on purpose (the change then shows up in the pull request).

| Metric | What it measures |
|---|---|
| recall@k, hit@5, MRR | Did the right sections come back, and how high? |
| citation_valid_rate | Do the cited source numbers exist among the retrieved chunks? |
| citation_precision | Are the cited chunks from a gold section? |
| key_fact_recall | Does the answer contain the facts the label expects (e.g. "proof of delivery", "IP address")? |
| supported_sentence_rate | Are an answer's words mostly found in the chunks it cites (a cheap faithfulness check)? |
| abstention_accuracy, false_answer_rate | Does it answer what it can and refuse what it cannot? |

### Results on the sample corpus (extractive answerer)

The deployed app and the CI gate use `all-MiniLM-L6-v2` on ONNX Runtime (`EMBEDDER=onnx`). The hashing
embedder is the no-download baseline it had to beat.

| Metric | Hashing baseline | MiniLM (deployed) |
|---|---|---|
| recall@1 / @3 / @5 | 0.69 / 0.93 / 0.96 | 0.85 / 0.96 / 0.99 |
| MRR | 0.83 | 0.93 |
| key_fact_recall | 0.79 | 0.84 |
| citation_valid_rate / supported_sentence_rate | 1.00 / 1.00 | 1.00 / 1.00 |
| abstention_accuracy | 0.95 (2 of 4 out-of-scope questions still answered) | 0.95 (same 2) |

`eval --matrix` also compares every retriever with and without the network filter:

| Retriever | Network filter | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|
| bm25 | off | 0.65 | 0.99 | 0.82 |
| bm25 | auto | 0.68 | 0.99 | 0.83 |
| vector (hashing) | auto | 0.69 | 0.96 | 0.83 |
| hybrid (hashing) | auto | 0.69 | 0.96 | 0.83 |
| vector (MiniLM) | auto | 0.76 | 0.94 | 0.86 |
| hybrid (MiniLM) | auto | 0.85 | 0.99 | 0.93 |

What the numbers say, honestly:

- Hashing is lexical like BM25, so fusing the two adds little. MiniLM captures meaning, so the hybrid
  beats either half on its own.
- This is a small set: 34 answerable questions, so one question is worth about 0.03.
- The network filter helps rank 1 (a Visa question stops matching Mastercard text).
- Abstention from retrieval confidence alone is a trade-off, shown in the report's threshold sweep:
  at `MIN_CONFIDENCE=0.3` every answerable question is answered but 2 of 4 out-of-scope questions are
  too; at 0.5 no out-of-scope question is answered but 18% of answerable ones are refused. The Claude
  answerer reads the passages and decides abstention itself.
- The threshold was chosen on the same 38 questions it is measured on, so treat it as tuned, not tested.
  A v2 set with held-out questions is the next step.
- The extractive answerer can only copy sentences, so it is faithful by construction (1.00) but
  misses facts that a written answer would combine.

## Run it on the real public documents

```powershell
py run.py live
py run.py ask-live "What evidence wins a Mastercard 4837 chargeback?"
```

```bash
python3 run.py live
python3 run.py ask-live "What evidence wins a Mastercard 4837 chargeback?"
```

`live` downloads every source in `config/sources.csv` into `data/raw`, indexes them into
`live_index.duckdb` and runs the data checks. A source that fails to download is reported and skipped;
the rest still load. Downloaded files stay on your machine: `data/` is in `.gitignore` because
the documents belong to their publishers.

| Source | Format |
|---|---|
| [Stripe docs: Disputes](https://docs.stripe.com/disputes) | markdown |
| [Stripe docs: Respond to disputes](https://docs.stripe.com/disputes/responding) | markdown |
| [Stripe docs: Dispute reason code categories](https://docs.stripe.com/disputes/categories) | markdown |
| [Stripe docs: Dispute reason codes and defense requirements](https://docs.stripe.com/disputes/reason-codes-defense-requirements) | markdown |
| [Visa Core Rules and Visa Product and Service Rules](https://usa.visa.com/dam/VCOM/download/about-visa/visa-rules-public.pdf) (public edition, large PDF) | pdf |
| [Mastercard Chargeback Guide](https://www.mastercard.us/content/dam/mccom/en-us/documents/rules/chargeback-guide.pdf) (merchant edition) | pdf |

Publishers move files. If a link breaks, update its row in `config/sources.csv`.
The v1 eval set is labeled for the sample corpus, so on live data use `ask-live` to inspect answers;
a labeled set for the live documents would be a new eval set version.

## Optional: Claude answers and a real embedding model

The Claude answerer needs the extras: `.venv\Scripts\pip install -r requirements-llm.txt` (Windows) or
`.venv/bin/pip install -r requirements-llm.txt`.

**Claude answerer (paid per token).** Copy `.env.example` to `.env`, set `ANSWERER=claude` and
`ANTHROPIC_API_KEY=...`. The key is read only from `.env` or your environment; `.env` is in
`.gitignore`. Claude gets the five retrieved passages as numbered sources, must reply in a JSON
schema (`answer`, `citations`, `abstained`) and is told to abstain when the sources do not answer.
Citation numbers that point at no retrieved passage are counted as invalid in the eval.
`python -m dispute_rag eval --limit 5` runs a cheap first check. The default model is
`claude-opus-5-5`; set `CLAUDE_MODEL` to compare others.

**Local embedding model (free, no extras needed).** Set `EMBEDDER=onnx` (model `all-MiniLM-L6-v2` by
default, about 90 MB, downloaded once, runs on CPU) and rebuild. `run.py eval` already uses it.
`EMBEDDER=sentence-transformers` runs the same model on PyTorch and scores the same. Vectors are cached
per embedder, so switching back and forth does not recompute anything.

## Design choices

- **Append-only documents, content hashes everywhere.** A rebuild with no source changes writes and
  embeds nothing (`pipeline_runs` shows it). A changed document re-chunks only itself, and only
  its changed sections get new embeddings.
- **Section ids as the unit of truth.** Labels, citations and reports talk about sections, which
  stay stable when the chunking strategy changes; a chunker change is detected and re-chunks all.
- **Contextual chunk headers.** Each chunk is embedded as "document title > heading path" plus its
  text, so "Evidence: proof of delivery" is findable as a Visa 13.1 answer.
- **Vector search in the warehouse.** Vectors live in DuckDB next to the metadata, so the network
  filter and the similarity search are one SQL query. At this size no separate vector database is needed.
- **Reciprocal rank fusion** for hybrid search, because BM25 scores and cosine similarities are on
  different scales and RRF needs no tuning between them.
- **A free path for everything.** CI and the demo need no key: local embeddings, extractive answerer,
  sample corpus. `run.py demo` also needs no network, because it uses the hashing embedder. The paid model is swapped in by configuration, and both are
  scored by the same eval.
- **Immutable, hashed eval sets.** A metric is only comparable across runs when the questions,
  the corpus and the config are known, so all three are recorded with every result.

## Repository layout

```
dispute_rag/          Python: sources, chunking, embeddings, store, retrieval, answering, eval, checks, CLI
corpus/sample/        hand-written sample corpus (marked as samples; see its README)
config/sources.csv    public source documents for live mode
evals/sets/v1/        labeled questions + manifest (hash)
evals/baseline.json   accepted metrics for the regression gate
tests/                pytest tests
run.py                setup / demo / test / eval / ask / live / ask-live, on any OS
.github/workflows/    CI
```

## Tested on

Runs done in December 2026:

- **Windows 11, Python 3.11.3:** `py run.py setup`, `py run.py demo`, `py run.py test` (47 tests) and
  `py run.py eval` (no gated metric regressed) pass.
- **Live mode on Windows:** `py run.py live` downloaded all 6 sources (the Visa PDF is 7.7 MB, the
  Mastercard PDF 2.0 MB), parsed them into 4,785 chunks and passed all 8 data checks. This run found a
  bug the sample corpus never hit: Stripe's categories page repeats one sub-heading and paragraph, which
  produced duplicate chunk ids. Chunk ids now include the sub-section's position.
- **Eval set v1 on the live index**, for reference only. Its gold sections point at the sample corpus,
  so retrieval metrics are 0 by construction; only the answer-side metrics carry over. There is no
  Amex source in live mode.

  | Metric | Sample corpus (baseline) | Live documents |
  |---|---|---|
  | key_fact_recall | 0.79 | 0.53 |
  | answerable questions answered | 34 of 34 | 33 of 34 |
  | off-topic questions answered | 2 of 4 | 3 of 4 |
  | abstention_accuracy | 0.95 | 0.89 |

  `evals/baseline.json` is unchanged; a live baseline needs a labeled live eval set (see below).
- **CI (Ubuntu):** lint, unit tests and the eval with the baseline gate on every push.

## Not done yet

- Results with the Claude answerer, compared with the free baseline.
- Labeled eval set for the live public documents (v2), with held-out questions for the abstention threshold.
- A judge model for faithfulness, to catch answers that reuse the source's words but change the meaning.
- A reranking step on the top 20 hits.
