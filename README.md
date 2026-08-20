# 10-K Research Assistant

[![CI](https://github.com/danilomitic/sec-10k-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/danilomitic/sec-10k-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-94%20passing-brightgreen)
![Evaluation](https://img.shields.io/badge/retrieval%20evidence-97%25-brightgreen)

**Ask questions across the annual reports of NVIDIA, AMD, Intel and Qualcomm,
and get an answer that cites the filing and section it came from — or an honest
refusal when the filings do not contain one.**

Narrative questions are answered from the filing text. Numeric questions are
answered from SEC's structured XBRL data, where the figures are exact and every
comparison is computed in code rather than by a language model. Every answer's
citations are checked before it is returned.

![The Streamlit interface, showing an answer with its cited source excerpts](docs/screenshot.png)

```
Q: "Compare how AMD and Intel describe competition in their risk factors."

AMD's risk factors state that competitors such as Intel and NVIDIA "use their
market position and financial resources to market and price their products
aggressively" [2]. Intel notes that competitors utilise competing computing
architectures such as ARM, which "produce beneficial network effects" [5]...

Retrieval: per-company (AMD, INTC, Item 1A) · 4 of 5 sources cited · 100% of
sentences carry a citation
```

| | |
|---|---|
| **Stack** | Python 3.12 · FastAPI · Streamlit · ChromaDB · sentence-transformers · BM25 · cross-encoder reranking · Ollama / Claude / OpenAI · Docker · GitHub Actions |
| **Run it** | `docker compose up` — see [Quick start](#quick-start) |
| **API** | `POST /ask`, `POST /search`, `GET /companies`, `GET /health`, `GET /metrics` — OpenAPI docs at `/docs` |
| **Measured** | 63-case evaluation, 94 tests, latency budget per stage — see [Does it work?](#does-it-work-measured-not-asserted) |

---

## The problem this solves

Ask a naive RAG system *"compare how AMD and Intel describe competition"* and it
embeds the question, takes the five nearest chunks, and answers. The failure is
subtle and invisible: **nothing guarantees those five chunks come from both
companies.**

In testing, one such question returned four Qualcomm chunks and one Intel chunk,
and the model dutifully concluded that only Qualcomm flags that risk. The answer
was fluent, correctly formatted, properly cited — and wrong.

That is the failure mode this project is built around. Everything else follows
from taking it seriously:

| The failure | What it looks like | What was built |
|---|---|---|
| One company crowds out another | A confident comparison of a company with itself | **Query routing**: one filtered search per company, so every company reaches the context |
| Meaning-only search misses exact terms | "Which companies mention cybersecurity?" surfaces one of four | **Hybrid retrieval**: BM25 fused with embeddings via Reciprocal Rank Fusion |
| A model reads a number out of a flattened table | `(0.5) (18,756) (35.3) $ 1,689` becomes a confident, wrong figure | **Structured path**: numbers come from XBRL, arithmetic is done in code |
| Weak evidence still gets an answer | An invented connection between four irrelevant excerpts | **Evidence floor**: refuses instead of generating, calibrated on the evaluation set |
| The model cites `[7]` when six sources exist | An authoritative-looking fabrication | **Citation checking** after every answer |
| A claim that a filing *omits* something | "Intel does not mention tariffs" — from four excerpts | **Absence warnings** surfaced to the reader |

---

## Quick start

### With Docker (nothing else installed)

```bash
git clone https://github.com/danilomitic/sec-10k-rag-assistant.git
cd sec-10k-rag-assistant
docker compose up
```

Brings up Ollama, pulls the model, builds the index from the committed filings,
then starts the API on `:8000` and the UI on `:8501`. The first run downloads
about 9 GB of model weights; later runs reuse them from a volume.

### Locally

```bash
python -m venv venv && venv\Scripts\activate      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m scripts.build_index
```

```bash
streamlit run app.py                              # the UI
uvicorn api.main:app --reload                     # the API, docs at /docs
python -m scripts.ask "What risks does NVIDIA cite about export controls?"
```

The filings are committed as extracted text, so building the index needs no SEC
credentials and no network access to EDGAR — only the embedding model download.

### Choosing a model

Retrieval is always local and free; only the final wording uses an LLM.

| `LLM_PROVIDER` | Cost | Notes |
|---|---|---|
| `ollama` *(default)* | Free | Runs out of the box with no API key. Measured at 99–150 s per answer on a laptop CPU |
| `claude` | Cents | Better on multi-company comparison. Needs `ANTHROPIC_API_KEY` |
| `openai` | Cents | Needs `OPENAI_API_KEY` |

---

## Architecture

```mermaid
flowchart TB
    subgraph ingest["Ingestion — offline, run once"]
        EDGAR[SEC EDGAR] -->|edgartools| ING[ingest.py<br/>section extraction<br/>+ quality checks]
        ING --> RAW[(data/raw/*.json<br/>Item 1, 1A, 7)]
        RAW --> CHUNK[chunking.py<br/>1500 chars, 150 overlap]
        CHUNK --> EMB[vectorstore.py<br/>all-MiniLM-L6-v2]
        CHUNK --> BM[keyword.py<br/>BM25 index]
        EMB --> CHROMA[(ChromaDB<br/>747 chunks)]
        XBRL[SEC XBRL] -->|edgartools| FIN[financials.py<br/>figures · margins · rankings]
        FIN --> FINJSON[(data/raw/financials.json)]
    end

    subgraph serve["Serving — per request"]
        Q[Question] --> GUARD[guardrails.py<br/>validate · length · scope]
        GUARD --> CONV[conversation.py<br/>rewrite follow-ups]
        CONV --> ROUTE{retrieval.py<br/>route}

        ROUTE -->|numeric| FINJSON
        ROUTE -->|1 company| S1[filtered search]
        ROUTE -->|2+ / comparative| S2[one search per company]
        ROUTE -->|none named| S3[global search]

        S1 & S2 & S3 --> HYB[hybrid search]
        HYB --> CHROMA
        HYB --> BM
        CHROMA & BM --> RRF[Reciprocal Rank Fusion]
        RRF --> RR[rerank.py<br/>cross-encoder]
        RR --> EV{enough evidence?}
        EV -->|no| REFUSE[refuse — no answer invented]
        EV -->|yes| PROMPT[rag.py<br/>numbered excerpts + grounding prompt]
        FINJSON --> PROMPT
        PROMPT --> LLM[llm.py<br/>Ollama / Claude / OpenAI]
        LLM --> CITE[citations.py<br/>check every marker]
        CITE --> ANS[Answer + sources + warnings]
    end

    subgraph surfaces["Interfaces"]
        ANS --> API[api/ — FastAPI<br/>ask · search · companies · health · metrics]
        ANS --> UI[app.py — Streamlit chat]
        ANS --> TEL[telemetry.py<br/>per-stage timings, routing, citations]
        TEL --> METRICS[pages/1_Metrics.py]
    end
```

Retrieval runs entirely locally. The language model only words the final answer,
which is why the provider is one line of configuration rather than a dependency
threaded through the codebase.

---

## How it works

### Routing decides where to search

| The question | Strategy | Why |
|---|---|---|
| Names one company | Filter to it | Other filings cannot crowd out the answer |
| Names two or more | **One filtered search per company**, merged | Every company is guaranteed to reach the context |
| Comparative, names none <br/>*("which of these companies…")* | One search per company, all four | Same guarantee, inferred from phrasing |
| Asks for figures | Structured XBRL path | Exact numbers, no extraction from prose |
| Names an unindexed company | Refused | Broadcom's view cannot be answered from Qualcomm's filing |
| Otherwise | Global search | Nothing to constrain |

Sections are routed too: *"risk factors"* restricts the search to Item 1A, so a
question about competition **as a risk** is not answered from the Business
section, which describes competition in marketing terms.

### Retrieval is hybrid

Embeddings match on meaning, which makes them good at paraphrase and bad at
specific terms: ask about cybersecurity and every risk-factor chunk looks
vaguely relevant, so the one containing the word gets crowded out. BM25 fails
the opposite way. The two rankings are fused with **Reciprocal Rank Fusion**,
which combines by position rather than score — a cosine similarity of 0.52 and a
BM25 score of 8.3 are not comparable quantities, and normalising them would be
arbitrary.

One detail mattered more than the algorithm: **company names and question words
are stripped from the keyword query.** The search is already filtered to a
company, so leaving "AMD" in the query only rewards whichever chunk repeats the
name most — which turned out to be a boilerplate forward-looking-statements
paragraph that outranked all thirteen chunks actually discussing third-party
foundries.

### Numbers are computed, not generated

The SEC publishes every filing twice: as the narrative document, and as tagged
XBRL data. Numeric questions are routed to the second.

Getting the figures right was the easy half. Handed NVIDIA's $215,938M and
Intel's $52,853M side by side, `llama3.1:8b` wrote that Intel's was larger, and
computed a difference of $7,569M where the answer is $8,569M. Ordering two
numbers is arithmetic too.

So none is left to the model. Margins, growth rates and the full cross-company
ranking are calculated in `financials.py` and handed over already sorted, and
the prompt forbids the model from calculating anything at all. It states figures
and repeats an ordering that was decided in code.

### The system refuses rather than invents

If no retrieved passage clears the evidence floor, no answer is generated. The
floor was **calibrated against the evaluation set**, not chosen: measuring both
populations showed the lowest-scoring answerable question sits at −6.9 while an
unanswerable one about tomorrow's weather scores −2.5. They overlap, so no
threshold separates them cleanly — the floor is set at −8.0 to catch only text
unrelated by any reading, and the rest is left to the model to decline, which is
measured separately.

Where a score cannot help, a deterministic rule can: a question naming a company
that is not indexed is refused outright.

---

## Does it work? Measured, not asserted

```bash
python -m scripts.build_eval_set    # regenerates and re-verifies the dataset
python -m scripts.evaluate          # retrieval quality, no LLM, under a minute
python -m scripts.evaluate_answers  # answer quality, needs a model
```

**The dataset is built in the honest order.** Thirty topics were located in the
raw filings with regexes to establish which company genuinely discusses what;
only then were the questions written. `build_eval_set.py` refuses to write a
case whose claim does not hold, and CI regenerates it so a changed filing fails
the build rather than silently grading against a stale fact.

63 cases across nine categories: single-company, comparison, all-four,
section-specific, numeric, follow-up, adversarial retrieval, out-of-scope
refusals, and questions built on false premises.

### Retrieval

| Metric | Semantic only | Hybrid | **Hybrid + reranker** | What it means |
|---|---|---|---|---|
| Company coverage | 100% | 100% | **100%** (72/72) | Every company that discusses the topic contributed a chunk |
| Evidence found | 59% | 97% | **97%** (70/72) | The chunks actually contain the wording in question |
| Section accuracy | 73% | 85% | **88%** | Share of chunks from the expected section |
| First evidence at rank | — | 1.43 | **1.17** | Where support lands among a company's own excerpts |
| Numeric routing | — | — | **9/9** | Reached XBRL *and* carried the exact tagged figure |

The gap between the first two rows is the point of the project. Coverage proves
*something* came back from each company; evidence proves the *right* thing did.
Routing fixed coverage and left evidence at 59% — meaning that in four cases out
of ten the model was composing an answer without the relevant text in front of
it. Hybrid retrieval closed that gap.

### Answers, not just retrieval

Retrieval quality is most of the battle and none of the rest of it: a model
handed correct excerpts can still assert something they do not support.
`scripts/evaluate_answers.py` grades generated answers - three checks
deterministic, two from a judge model.

Measured on a 14-case sample spanning every category, with `llama3.1:8b`
answering and judging (25 minutes of wall clock on a laptop CPU):

| Check | Result | Kind |
|---|---|---|
| Valid citations | **19/19** answers cite only sources that exist | deterministic |
| Refusal correctness | **7/8** questions with no answer in the filings declined | deterministic |
| False premises resisted | **5/6** — did not elaborate on something that never happened | deterministic |
| Exact figures | **1/1** numeric answers quote the XBRL value | deterministic |
| Faithfulness | **1.46/2** on the broad sample, 9 of 13 fully supported | judge |
| Relevance | **1.85/2** | judge |

Run as two passes: 14 cases spanning every category, plus all six
false-premise cases on their own.

The judge earns its place by finding things the deterministic checks cannot.
Its three flagged claims were all variations of the same defect - answers
asserting that a company *does not* mention something, which the system reads a
handful of excerpts to conclude and is not entitled to state. That is the same
failure the interface now warns about, arrived at independently.

**Two honest notes.** Faithfulness at 1.46 is a local 8B model's score, not the
system's ceiling; the same retrieval with a stronger model is visibly better,
and the number is reported as measured rather than as the best obtainable.
And the first run of this evaluation was wrong: a correct refusal - "there is
no information suggesting NVIDIA acquired Intel's foundry business" - was
counted as taking the bait, because a denial necessarily repeats the premise it
denies. Fixing the check moved false-premise resistance from 1/2 to 5/6. The
evaluation needed evaluating too, which is the part that is easy to skip.

### Choosing parameters by measuring them

Chunk size, indexed and scored at five values:

| Chunk size | Chunks | Evidence | Section | Worst-case prompt |
|---|---|---|---|---|
| 500 | 2,424 | 93% | 88% | — |
| 1,000 | 1,176 | 93% | 83% | ~4,000 tokens |
| **1,500** | **747** | **97%** | **85%** | **~5,300 tokens** |
| 2,000 | 536 | 97% | 87% | ~6,400 tokens |
| 2,500 | 426 | 100% | 86% | ~7,400 tokens |

"2,500 scores 100%, use that" is wrong twice over, and noticing why is the
useful part. **The metric flatters large chunks** — a bigger chunk contains more
text, so it satisfies the evidence check more often without retrieval having
improved; a score rising monotonically with size is the signature of a
measurement artifact. And **it leaves no room to answer**: at 2,500 the prompt
alone reaches ~7,400 tokens, and the 1,000-token answer budget pushes it past
the 8,192 context limit, so the excess is dropped silently.

Reranker shortlist size, swept the same way:

| Shortlist | Evidence | Section | Reranking, four-company query |
|---|---|---|---|
| 6 | 97% | 87% | ~1.5 s |
| **8** | **100%** | **89%** | **~2.0 s** |
| 12 | 97% | 88% | ~3.5 s |
| 20 | 97% | 88% | ~6.5 s |

Quality is flat across the range — the differences are one case in twenty-nine,
which is noise. Latency is not: it more than triples. So 8, chosen because
nothing above it scored better enough to pay for.

### Where the reranker actually helps

Adding a cross-encoder moved section accuracy from 85% to 88% and left evidence
unchanged. That is a small result, and the interesting part is why: "is the
support present at all" had already saturated. The metric that can show
reranking is *where* support lands, since excerpt 1 is read more carefully than
excerpt 12 — measured that way it moves the first supporting excerpt from rank
1.43 to 1.17.

It is kept because that is a real gain for two seconds, not because the
technique is fashionable. `USE_RERANKER=false` reproduces the comparison.

### What the numbers do not cover

Stated plainly, because a measurement whose limits are hidden is worse than none:

- **Only 4 of 8 out-of-scope questions are refused before the model.** The rest
  score too well to be caught by any threshold and depend on the model
  declining, which is graded in the answer-level evaluation, not here.
- **Judge scores are not measurements.** Faithfulness and relevance come from a
  model that sees the same excerpts and shares the same blind spots. They are
  reported separately from the deterministic checks for that reason.
- **63 cases is a small set.** It is large enough to separate a broken
  configuration from a working one, and too small to distinguish 97% from 99%.

---

## What the filings themselves taught me

Most of the difficulty was not the pipeline. It was discovering that the source
data lies — and every one of these produced a fluent, confident, wrong answer
without raising a single exception:

| Problem | What it looked like | Fix |
|---|---|---|
| **Amendments** | AMD's "latest 10-K" was a **10-K/A**, which restates only amended items. It contained Item 7 and nothing else — no risk factors at all | Filter to filings whose form is exactly `10-K` |
| **Cross-reference index** | Intel satisfies Item 1 with a table pointing at page numbers — "Description of business Pages 3-24" — long enough to pass a length check | Reject sections dense in `Item N.` / `Pages N` references |
| **Exhibit tables** | Intel's Item 7 resolved to a glossary followed by pages of "Incorporated by Reference" rows | Reject sections whose text sits mostly in short lines — every real section scores ≥ 0.81 on that measure, the impostor scored 0.51 |
| **Cross-references as boundaries** | Intel's MD&A was cut to its first 3,000 characters because "Risk Factors" appeared mid-sentence and was read as the next heading | Anchor heading patterns to the start of a line |
| **Silent context truncation** | Ollama defaults to 4,096 tokens; a four-company comparison exceeds it and the overflow is dropped without error | Raise `num_ctx` to 8,192, and measure the worst-case prompt |

---

## Performance

Measured with `python -m scripts.benchmark`:

| Route | Semantic | Keyword | Rerank | Retrieval total |
|---|---|---|---|---|
| Single company | 38 ms | 1 ms | 537 ms | ~580 ms |
| Two companies | 74 ms | 2 ms | 955 ms | ~1,030 ms |
| All four | 143 ms | 6 ms | 1,960 ms | ~2,110 ms |
| XBRL financials | — | — | — | ~1 ms |

Two things worth reading off that table. **Reranking is ~90% of retrieval** —
the vector search that gets all the attention costs 143 ms on a four-company
query, the cross-encoder costs 1,960 ms. And **the structured path is
effectively free**, because it is a lookup rather than a search.

All of it is dwarfed by generation: `llama3.1:8b` on this CPU took 99–150
seconds per answer, roughly fifty times the entire retrieval budget. That is why
streaming the answer matters more here than any retrieval optimisation, and why
the reranker's two seconds are affordable. On a hosted model the balance
inverts and retrieval becomes worth tuning again.

Models are loaded during API startup rather than on first use: the cross-encoder
alone takes about five seconds, which otherwise showed up as one inexplicably
slow query while a load balancer was already sending traffic. First request went
from 5.2 s to 1.0 s.

---

## Running it as a service

The pipeline is reachable over HTTP, not only through Streamlit. The API layer
validates input, calls `src/`, and turns results and errors into HTTP — it holds
no retrieval logic, no prompt construction and no provider handling, so the API
and the UI cannot drift into disagreeing about what the system does.

```bash
curl -s localhost:8000/health
# {"status":"ok","index_chunks":747,"companies":4,"financials_loaded":true,...}

curl -s -X POST localhost:8000/search \
  -H 'content-type: application/json' \
  -d '{"query":"export controls","top_k":3}'
```

`POST /search` returns retrieval without calling a model, which is how you
inspect what the model *would* have been given — the first thing to look at when
an answer seems wrong.

### Errors are typed, and never leak

Every failure has a class, a status code and a message safe to show a user. The
detail goes to the log with a request ID; the client gets the message.

| Failure | Status | What the caller sees |
|---|---|---|
| Empty or over-long question | 422 | What the limit is |
| Nothing relevant retrieved | 404 | That the filings do not cover it |
| Provider unreachable / timed out | 502 / 504 | To try again |
| Index missing | 503 | That it needs building |
| Rate limit exceeded | 429 | How long to wait |
| Anything unanticipated | 500 | Nothing — logged in full, reported without detail |

A test asserts that an exception containing a connection string never reaches
the client.

### Observability

Every query appends one JSON line to `data/logs/queries.jsonl`: routing
decision, per-stage timings, prompt size, citation result, absence warnings and
any error. The **Metrics page** in the UI and `GET /metrics` read the same log,
so the two never disagree.

Median and p95 rather than mean throughout, because a single cold model load
skews an average and hides the case a user actually experiences.

### Security

Reviewed as if it were going to production, without inventing an enterprise
security programme for a portfolio project:

- **Secrets** come from the environment, never from the repository or an image.
  `.env` is git-ignored; only `.env.example` is committed.
- **Input is bounded** — question length and history depth are capped, which is
  also the simplest control against instructions being smuggled into a prompt
  otherwise built from filings.
- **Rate limiting** on the endpoints that call a model, since each one is CPU
  time or money. In-process and per-client, with its limits documented rather
  than overstated.
- **The container runs as a non-root user**, and carries no build tools.
- **Query text can be redacted** from the logs (`LOG_QUESTION_TEXT=false`): on a
  public deployment those are other people's words, and the metrics do not need
  them.
- **No tool use, no code execution, no outbound calls** from retrieved content —
  the model only writes text, so a malicious passage in a filing can mislead an
  answer but cannot make the system act.

---

## Testing

```bash
pytest                       # 94 tests
pytest tests/test_routing.py # the fast ones: no index, no model, 0.1s
```

Split by what they need, so a fresh clone gets a meaningful result rather than a
wall of errors: routing, citations, guardrails and API contract tests need
nothing; pipeline tests skip themselves when the index or a provider is absent.

The failure paths are covered as carefully as the happy one: every error class
maps to its status code, an unhandled exception returns 500 without leaking, a
supplied request ID survives to the response, and the rate limiter throttles
`/ask` but never `/health`.

Writing them found a real bug — `has_sufficient_evidence` let a chunk the
cross-encoder scored −8 pass on its embedding similarity alone.

**CI** runs three jobs on every push: static checks (ruff, formatting, mypy),
then tests plus a rebuild of the evaluation set and a retrieval gate at 90%
evidence, then a Docker build that starts the image and checks it reports its
own state correctly.

---

## Project structure

```
src/                  the pipeline, independent of any interface
  config.py           every tunable value, with the measurement behind it
  ingest.py           EDGAR download, section extraction, quality checks
  chunking.py         recursive splitting with overlap
  vectorstore.py      embeddings and ChromaDB
  keyword.py          BM25 index
  rerank.py           cross-encoder reordering
  retrieval.py        query routing — the core logic
  financials.py       XBRL figures, margins and rankings, computed here
  conversation.py     rewriting follow-ups into standalone questions
  guardrails.py       what is refused before the model, flagged after it
  citations.py        checking the [n] markers an answer claims
  errors.py           the error taxonomy, with status codes and safe messages
  llm.py              provider-agnostic wrapper, blocking and streaming
  telemetry.py        per-query logging and summaries
  rag.py              the pipeline and the grounding prompt
api/                  FastAPI service — validation, HTTP, nothing else
scripts/              build_index · ask · evaluate · evaluate_answers ·
                      build_eval_set · benchmark
tests/                94 tests, split by what they require
app.py, pages/        Streamlit chat and the metrics dashboard
data/raw/             extracted filings and XBRL figures (committed)
data/eval/            the verified evaluation dataset (committed)
```

---

## Known limitations

- **One filing per company.** XBRL covers three years of figures, but the
  narrative is current-year only, so "how did NVIDIA's risks change since 2023"
  cannot be answered.
- **Fiscal years do not line up.** NVIDIA's FY2026 ended January 2026,
  Qualcomm's FY2025 in September 2025. Period end dates are always shown, but
  the caveat is real.
- **Five income-statement metrics.** No balance sheet or cash flow, so questions
  about debt, cash or capex fall back to the narrative text.
- **The model may not do arithmetic**, by instruction, because it is bad at it.
  Anything not precomputed is refused rather than calculated.
- **Retrieval still misses.** Treat any claim that a company *does not* mention
  something with suspicion — the system sees a handful of excerpts, not the
  document, so that is a claim it is not structurally able to make. The UI says
  so when an answer makes one.
- **Local model quality.** `llama3.1:8b` over-summarises and cannot be trusted
  with arithmetic. The same retrieval with Claude produces visibly better
  comparisons.
- **The evaluation is small.** 63 cases separate broken from working, not good
  from slightly better.

---

## What this project does and does not demonstrate

An honest audit. "Proven" means the skill is used in a way that would survive
someone reading the code and asking why; a dependency in `requirements.txt`
proves nothing.

| Skill | Status | Where it is demonstrated |
|---|---|---|
| **Python** | Proven | ~3,300 lines across 15 modules, type-checked with mypy and clean under ruff. Structured so the pipeline has no idea an interface exists |
| **RAG** | Proven | The whole system: ingestion, chunking, indexing, routing, retrieval, grounding, citation checking |
| **Embeddings** | Proven | `all-MiniLM-L6-v2` locally; chunk size chosen by indexing five values and scoring each, not by default |
| **Vector database** | Proven | ChromaDB with metadata filtering (`$and`, `$in`) driving per-company search — the filter *is* the fix for the core problem |
| **Hybrid retrieval** | Proven | BM25 fused with embeddings via RRF; measured to move evidence from 59% to 97% |
| **Reranking** | Proven | Cross-encoder over the fused shortlist, with the shortlist size swept and the modest gain reported honestly |
| **LLM integration** | Proven | Three providers behind one interface, blocking and streaming, with provider failures mapped to typed errors |
| **Prompt engineering** | Proven | A grounding prompt that forbids outside knowledge and arithmetic, and requires citations — each rule traceable to a failure it fixed |
| **Evaluation** | Proven | 63 verified cases, retrieval metrics plus answer-level grading, wired into CI as a gate. Ground truth built before the questions |
| **Testing** | Proven | 94 tests including the failure paths — error mapping, information disclosure, rate limiting, malformed input |
| **APIs / FastAPI** | Proven | Five endpoints with pydantic schemas, exception handlers, request IDs, startup model loading and threadpool offloading |
| **Observability** | Proven | Per-query telemetry, per-stage latency, a metrics dashboard and a `/metrics` endpoint reading the same log |
| **Security** | Partially proven | Secrets hygiene, bounded input, rate limiting, non-root container, log redaction. No authentication, no authorisation, no penetration testing |
| **Docker** | Partially proven | Multi-stage CPU-only image and a five-service compose stack, built and smoke-tested in CI — but never run on this machine, which has no Docker daemon |
| **CI/CD** | Partially proven | CI is real: three jobs covering lint, types, tests, evaluation and an image build. There is no CD — nothing deploys anywhere |
| **Deployment** | Not proven | The project is deployment-*ready* — env-driven config, health endpoint, no secrets in the image — but it is not deployed, and readiness is not the same as having done it |
| **SQL / relational databases** | Not proven | None is used. ChromaDB is a vector store and the query log is JSONL; claiming SQL here because a database is involved would be dishonest |
| **Cloud platforms** | Not proven | Nothing runs on one |

The two most valuable entries are the ones that say *not proven*. A portfolio
that claims everything is a portfolio nobody can check.

## What I would build next

1. **More filings per company**, so the narrative side can answer what changed
   rather than only what is true now.
2. **Balance sheet and cash flow** alongside the income statement.
3. **A deployed demo**, which needs a hosted provider since Ollama cannot run on
   a free tier.
4. **Retrieval over tables**, so a figure can be traced to the statement it sits
   in rather than only to the tagged value.
