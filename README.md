# 10-K Research Assistant

[![CI](https://github.com/danilomitic16210-design/portfoliorag/actions/workflows/ci.yml/badge.svg)](https://github.com/danilomitic16210-design/portfoliorag/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) system that answers plain-English questions
about the annual reports of four US semiconductor companies — **NVIDIA, AMD, Intel
and Qualcomm** — and cites the filing and section every claim came from.

- **Narrative questions** — risks, strategy, competition — are answered from the
  filing text, with every claim cited back to a company and a section.
- **Numeric questions** are answered from SEC's structured XBRL data instead,
  where the figures are exact and every comparison is computed in code.
- **Follow-up questions** work: "and what about AMD?" is rewritten into a
  standalone question before retrieval runs.
- **Citations are checked** after generation, so a fabricated `[7]` is caught
  rather than trusted.

It handles both single-company questions and cross-company comparisons:

> **"Compare how AMD and Intel describe competition in their risk factors."**
>
> AMD's risk factors state that competitors such as Intel and NVIDIA "use their
> market position and financial resources to market and price their products
> aggressively" [2]... Intel notes that competitors utilise competing computing
> architectures such as ARM, which "produce beneficial network effects" [5]...
>
> *Sources: AMD 10-K (2026), Item 1A · Intel 10-K (2026), Item 1A*

![The Streamlit interface, showing an answer with its cited source excerpts](docs/screenshot.png)

---

## Why this project

A 10-K is the annual report every US public company must file with the SEC. The
sections that matter to a human reader — what the business does, what management
thinks could go wrong, how they explain the year's results — run to a hundred
pages of dense prose per company. Reading four of them side by side to answer one
question is a genuinely tedious task, and a genuinely good fit for retrieval.

**Why these four companies.** They compete in the same industry, so their filings
discuss the same markets, the same supply chain, and largely the same risks —
export controls, foundry dependence, customer concentration, AI demand. That makes
comparison meaningful. Comparing a chipmaker to a bank would produce contrasts
that are real but uninformative.

**Why comparison specifically.** Single-document RAG is a solved tutorial problem.
Multi-document comparison is where naive implementations quietly break, and fixing
that is the engineering content of this project — see
[The problem this project actually solves](#the-problem-this-project-actually-solves).

---

## Architecture

```mermaid
flowchart TD
    A[SEC EDGAR] -->|edgartools| B[ingest.py<br/>download + section extraction]
    B --> C[data/raw/*.json<br/>Item 1, 1A, 7 as plain text]
    C --> D[chunking.py<br/>recursive split, 1500 chars, 150 overlap]
    D --> E[vectorstore.py<br/>all-MiniLM-L6-v2 embeddings]
    E --> F[(ChromaDB<br/>747 chunks)]
    D --> K[keyword.py<br/>BM25 index]

    X[SEC XBRL] -->|edgartools| FIN[financials.py<br/>figures, margins, rankings]

    Q[User question] --> CV[conversation.py<br/>rewrite follow-ups]
    CV --> R[retrieval.py<br/>route the query]

    R -->|asks for figures| FIN
    R -->|names 1 company| S1[filtered search]
    R -->|names 2+ / comparative| S2[one search per company]
    R -->|no company named| S3[global search]
    S1 --> H[hybrid search]
    S2 --> H
    S3 --> H
    H --> F
    H --> K
    F --> RRF[Reciprocal Rank Fusion]
    K --> RRF
    RRF --> RR[rerank.py<br/>cross-encoder]

    RR --> P[rag.py<br/>numbered excerpts + grounding prompt]
    FIN --> P
    P --> L[llm.py<br/>Ollama / Claude / OpenAI<br/>streamed]
    L --> CH[citations.py<br/>check every marker]
    CH --> UI[app.py — Streamlit chat]
    RR -.-> UI
    FIN -.->|table + chart| UI
```

Retrieval runs entirely locally and free. The language model is only used to word
the final answer, which is why it is a swappable detail rather than a dependency
running through the codebase.

---

## The problem this project actually solves

Ask a naive RAG system *"compare how AMD and Intel describe competition"* and it
embeds the question, takes the five nearest chunks, and answers. The failure is
subtle: **nothing guarantees those five chunks come from both companies.** In
testing, one such question returned four Qualcomm chunks and one Intel chunk, and
the model dutifully concluded that only Qualcomm flags that risk — fluent,
well-cited, and wrong.

The fix is to route the query before searching:

| The question | Strategy | Why |
|---|---|---|
| Names one company | Filter by that company | Avoids other filings crowding out the answer |
| Names two or more | **One filtered search per company**, merged | Guarantees every company reaches the context |
| Comparative but names none <br/>*("which of these companies…")* | One search per company, all four | Same guarantee, inferred from phrasing |
| Names none, not comparative | Global search | Nothing to constrain |

Questions are also routed by section: *"risk factors"* restricts the search to
Item 1A, so a question about competition **as a risk** is not answered from the
Business section, which describes competition in marketing terms.

Routing decisions are covered by tests that need neither the vector store nor an
LLM — [`tests/test_retrieval_routing.py`](tests/test_retrieval_routing.py). They
have already earned their keep: the phrasing *"which of these **companies**"* was
being routed to a global search because the rule only matched the singular
"which company".

```bash
python -m tests.test_retrieval_routing
```

### Retrieval is hybrid, because meaning alone was not enough

Routing decides *where* to search. It says nothing about whether the right text
comes back — and measurement showed that it often did not.

Embeddings match on meaning, which is what makes them good at paraphrase and
bad at specific terms. Ask about cybersecurity and every risk-factor chunk looks
vaguely relevant, so the one chunk containing the word gets crowded out.
BM25 keyword search fails the opposite way. Results from both are combined with
**Reciprocal Rank Fusion**, which ranks by position rather than score — a cosine
similarity of 0.52 and a BM25 score of 8.3 are not comparable quantities, and
any attempt to normalise them would be arbitrary.

One detail mattered more than the algorithm: **company names and question words
are stripped from the keyword query.** The search is already filtered to a
company, so leaving "AMD" in the query only rewards the chunk that repeats the
name most — which was a boilerplate forward-looking-statements paragraph,
outranking all thirteen chunks that actually discussed third-party foundries.

---

## Does it actually work? Measured, not asserted

An answer can be fluent, well-formatted and cite its sources while being wrong,
because retrieval handed the model the wrong evidence. Reading answers cannot
catch that at scale, so retrieval is evaluated directly:

```bash
python -m scripts.evaluate
```

The ground truth was built in the honest order: twelve topics were searched for
in the **raw filings** with regexes to establish which company genuinely
discusses what, and only then were the questions written. Recording whatever the
system returns as "correct" would measure nothing. No LLM is involved, so the
evaluation runs in seconds and costs nothing.

| Metric | Semantic only | Hybrid | **Hybrid + reranker** | What it means |
|---|---|---|---|---|
| Company coverage | 100% | 100% | **100%** | Every company that discusses the topic contributed at least one chunk |
| Evidence found | 59% | 97% | **100%** | The retrieved chunks actually contain the wording in question |
| Section accuracy | 73% | 85% | **89%** | Share of chunks from the expected section |
| First evidence at rank | — | 1.43 | **1.38** | Where the supporting excerpt lands among that company's excerpts |

**A caveat about that 100%: the evaluation is now saturated.** Twenty-nine
expectations across twelve questions no longer discriminate between a good
configuration and a slightly better one — the pool-size sweep below moves the
score by one case in either direction, which is noise, not signal. Harder
questions are needed before this number can be trusted to improve further, and
that is a limitation of the measurement rather than a property of the system.

The gap between the first two rows is the point of the whole project. Coverage
proves *something* came back from each company; evidence proves the *right*
thing did. Query routing fixed coverage and left evidence at 59% — meaning that
in four cases out of ten the model was composing an answer without the relevant
text in front of it. Hybrid retrieval closed most of that gap.

Concretely, before the fix: all four companies warn about cybersecurity
incidents, and retrieval surfaced the relevant text for exactly one of them. A
question about it would have produced a confident, well-cited claim that three
of them stay silent on the subject.

One case out of twenty-nine still fails, and it is named in the evaluation
output rather than rounded away.

**The 97% is a lower bound, deliberately.** Evidence is checked with literal
regexes, so a chunk that discusses the topic in different words counts as a
miss. The one remaining failure — NVIDIA on cybersecurity — is exactly that: the
retrieved excerpts are about attacks on its systems, but say "attacks" where the
pattern expects "cybersecurity attack". Loosening the patterns would raise the
score without improving the system, so they stay strict.

### Choosing the chunk size by measuring it

With an evaluation in place, chunk size stops being a guess. Each size was
indexed and scored, and the prompt size for a worst-case four-company question
was measured alongside it:

| Chunk size | Chunks | Evidence | Section | Worst-case prompt |
|---|---|---|---|---|
| 500 | 2,424 | 93% | 88% | — |
| 1,000 | 1,176 | 93% | 83% | ~4,000 tokens |
| **1,500** | **747** | **97%** | **85%** | **~5,300 tokens** |
| 2,000 | 536 | 97% | 87% | ~6,400 tokens |
| 2,500 | 426 | 100% | 86% | ~7,400 tokens |

The obvious reading — "2,500 scores 100%, use that" — is wrong twice over, and
noticing why is the useful part:

1. **The metric flatters large chunks.** Evidence asks whether the retrieved
   text contains the topic's wording. A bigger chunk contains more text, so it
   passes more often without retrieval having improved at all. The score rising
   monotonically with size is the signature of a measurement artifact, not a
   finding.
2. **It does not leave room to answer.** Ollama's `num_ctx` covers the prompt
   *and* the generation. At 2,500 the prompt alone reaches ~7,400 tokens; add
   the 1,000-token answer budget and it exceeds the 8,192 limit, so the excess
   is dropped silently — the exact failure this project already fixed once.

1,500 is the largest size that scores well and still leaves comfortable
headroom, so that is the default.

### What the reranker was worth, honestly

A cross-encoder reads question and excerpt *together* rather than embedding
each separately, and reordering the shortlist with one is the standard step
after hybrid retrieval. Adding it moved section accuracy from 85% to 88% and
nothing else — evidence stayed at 97%.

That is a small result, and the interesting part is why. "Is the supporting
text present at all" had already saturated, so it could not show what
reranking does. The metric that could is *where* the support lands: excerpt 1
is read more carefully than excerpt 12. Measured that way the reranker moves
the first supporting excerpt from rank 1.43 to 1.29 — more often the very
first thing the model reads.

### The setting that actually mattered was the pool size

The reranker's shortlist size was set to 20 without thinking about it. Since
the cross-encoder scores every pair, that number *is* the price of a query, and
sweeping it changed the picture:

| Shortlist | Evidence | Section | First evidence at rank | Reranking, four-company query |
|---|---|---|---|---|
| 6 | 97% | 87% | 1.25 | ~1.5 s |
| **8** | **100%** | **89%** | **1.38** | **~2.0 s** |
| 10 | 100% | 89% | 1.41 | ~2.4 s |
| 12 | 97% | 88% | 1.32 | ~3.5 s |
| 16 | 97% | 88% | 1.29 | ~4.6 s |
| 20 | 97% | 88% | 1.29 | ~6.5 s |

Quality is flat across that whole range — the differences are one case out of
twenty-nine, which is noise on a suite this size. Latency is not flat: it more
than triples. So 8 is the default, chosen because **nothing above it scored
better enough to pay for**, and a four-company question got three seconds
faster.

The reranker is kept for the same kind of reason: a real if modest gain for
about two seconds. `USE_RERANKER=false` and `RERANK_POOL` make both decisions
reproducible rather than assertions.

## What a query costs

Measured on this machine, in milliseconds, with `python -m scripts.benchmark`:

| Route | Semantic | Keyword | Rerank | Retrieval total |
|---|---|---|---|---|
| Single company | 38 | 1 | 537 | ~580 |
| Two companies | 74 | 2 | 955 | ~1,030 |
| All four | 143 | 6 | 1,960 | ~2,110 |
| XBRL financials | — | — | — | ~1 |

Two things worth reading off that table. **Reranking is 90% of retrieval** — the
vector search that gets all the attention costs 143ms for a four-company query,
the cross-encoder costs 1,960ms. And **the structured path is effectively free**,
because it is a dictionary lookup rather than a search.

All of it is dwarfed by generation. Measured end to end with
`--with-llm`, `llama3.1:8b` on this CPU took 99-150 seconds per answer,
varying with how long the answer is rather than how much was retrieved. That is
roughly fifty times the entire retrieval budget, which is why streaming the
answer matters more here than any retrieval optimisation. On a hosted model
generation drops to seconds and retrieval becomes worth tuning again.

## Watching it in production

A demo cannot tell you what people ask, which route those questions take, or how
often the answer failed its citation check. Every query therefore appends one
JSON line to `data/logs/queries.jsonl` — routing decision, per-stage timings,
prompt size, citation result, and any error — and the **Metrics page** in the app
reads it back: median and p95 latency per stage, strategy distribution, prompt
size over time, and the queries themselves.

JSONL because it needs no service, survives restarts, and can be read with any
tool. Logging is wrapped so that a failure to write can never take down an
answer: observability must not break the thing it observes.

p95 rather than mean, throughout, because a single cold model load skews an
average badly and hides the case a user actually experiences.

## Numbers are computed, not generated

Figures do appear in the narrative text, and reading them out of it mostly
works. It is also unnecessary: the SEC publishes every filing twice, once as
the document and once as tagged XBRL data. Numeric questions are routed there
instead, so the exact figure is looked up rather than extracted from a
sentence — or worse, from a table flattened into `(0.5) (18,756) (35.3)`.

Getting the figures right turned out to be the easy half. Handed NVIDIA's
$215,938M and Intel's $52,853M side by side, `llama3.1:8b` wrote that Intel's
was the larger, and computed a difference of $7,569M where the answer is
$8,569M. Small models are unreliable at arithmetic, including the arithmetic
of deciding which of two numbers is bigger.

So none is left to the model. Margins, growth rates and the full cross-company
ranking are calculated in `financials.py` and handed over already sorted, and
the prompt forbids the model from computing anything at all: it states figures
and repeats an ordering that was decided in code. The UI renders the same data
as a table and chart, where the comparison is visual and cannot be
paraphrased wrong.

The routing is deliberately conservative — a question that names a section or
mentions risk stays on the text path, because "what risks does NVIDIA cite
about revenue concentration" contains the word revenue but wants the risk
factors. Those cases are covered by tests.

## Citations are checked, not trusted

The prompt asks for a citation on every claim. Nothing makes that happen, so
after generation every `[n]` is parsed and compared against the excerpts that
were actually supplied. A citation pointing at a source that does not exist,
or an answer that cites nothing at all, is flagged in the interface rather
than left to look authoritative.

This is deterministic and free — no judge model — and it catches the cheapest
form of fabrication. It does not check that a cited excerpt genuinely supports
the claim; that needs a second model and is listed below as future work.

## What the filings themselves taught me

Most of the real work was not the RAG pipeline — it was discovering that the
source data lies. Each of these was found by reading the retrieved chunks rather
than trusting the ingestion output:

| Problem | What it looked like | Fix |
|---|---|---|
| **Amendments** | AMD's "latest 10-K" was a **10-K/A**, which restates only the amended items. It contained Item 7 and nothing else — no risk factors at all. | Filter to filings whose form is exactly `10-K` |
| **Cross-reference index** | Intel satisfies Item 1 with a table pointing at page numbers — "Description of business Pages 3-24" — plus a page of director signatures. It is long enough to pass a length check. | Reject sections dense in `Item N.` / `Pages N` references |
| **Exhibit tables** | Intel's Item 7 resolved to a glossary of abbreviations followed by pages of "Incorporated by Reference" rows. | Reject sections whose text sits mostly in short lines — every real section here scores ≥ 0.81 on that measure, the impostor scored 0.51 |
| **Cross-references as false boundaries** | Intel's MD&A was cut to its first 3,000 characters because the phrase "Risk Factors" appeared mid-sentence and was read as the next heading. | Anchor heading patterns to the start of a line; real headings open one, references do not |
| **Silent context truncation** | Ollama defaults to a 4,096-token context. A four-company comparison exceeds it, and the overflow is dropped without any error. | Raise `num_ctx` to 8,192 |

The through-line: **every one of these failures produced a fluent, confident,
well-formatted answer.** None raised an exception. That is what makes RAG on real
documents harder than it looks, and why ingestion now warns loudly when a section
cannot be extracted rather than quietly indexing less.

---

## Running it locally

**Requirements:** Python 3.12 (3.13 works; avoid 3.14+, where ML wheels lag) and
[Ollama](https://ollama.com/download) if you want to run it for free.

```bash
git clone <your-repo-url>
cd portfoliorag
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your SEC identity — the SEC requires
automated requests to identify themselves:

```
SEC_IDENTITY="Your Name your.email@example.com"
```

Download the filings and build the index (a few minutes; downloads an 80 MB
embedding model on first run):

```bash
python -m scripts.build_index
```

Pull the local model, then ask something:

```bash
ollama pull llama3.1:8b
```

```bash
python -m scripts.ask "What risks does NVIDIA cite about export controls to China?"
```

Or start the web interface, which also carries the Metrics page:

```bash
streamlit run app.py
```

To see where the time goes on your own machine:

```bash
python -m scripts.benchmark
```

### Choosing a model

Retrieval is always local and free; only the final answer uses an LLM. Switch
providers with one line in `.env`:

| `LLM_PROVIDER` | Cost | Notes |
|---|---|---|
| `ollama` *(default)* | Free | No API key needed, so the project runs out of the box. Measured at 99–150 s per answer on a laptop CPU |
| `claude` | ~cents | Noticeably better on multi-company comparison. Needs `ANTHROPIC_API_KEY` |
| `openai` | ~cents | Needs `OPENAI_API_KEY` |

The Streamlit sidebar exposes the same choice, so answers from different models
can be compared side by side.

---

## Project structure

```
src/
  config.py        all tunable values - companies, chunk size, model names
  ingest.py        SEC EDGAR download, section extraction, quality checks
  chunking.py      recursive splitting with overlap, carries citation metadata
  vectorstore.py   embeddings and ChromaDB
  keyword.py       BM25 index for the keyword half of retrieval
  rerank.py        cross-encoder reordering of the shortlist
  retrieval.py     query routing - the core logic
  financials.py    XBRL figures, margins and rankings, computed here
  conversation.py  rewriting follow-up questions into standalone ones
  citations.py     checking the [n] markers an answer claims
  llm.py           provider-agnostic LLM wrapper, blocking and streaming
  telemetry.py     per-query logging and the summaries the Metrics page shows
  rag.py           pipeline and grounding prompt
scripts/
  build_index.py   one-off: download -> fetch financials -> chunk -> embed
  ask.py           terminal Q&A, useful for testing without the UI
  evaluate.py      retrieval quality against facts verified in the filings
  benchmark.py     per-stage latency, the numbers in the table above
tests/
  test_retrieval_routing.py
  test_citations.py
app.py             Streamlit chat UI
pages/
  1_Metrics.py     operational view of the query log
```

---

## Known limitations

Stated plainly, because a system whose failure modes are undocumented cannot be
trusted:

- **Fiscal years do not line up.** NVIDIA's FY2026 ended January 2026,
  Qualcomm's FY2025 in September 2025. Comparisons of "the latest year" span
  different months. Period end dates are always shown, but the caveat is real
  and no amount of interface can remove it.
- **Only five income-statement metrics.** Revenue, gross profit, operating
  income, net income and R&D. Balance sheet and cash flow are not loaded, so
  questions about debt, cash or capex fall back to the narrative text.
- **The model may not do arithmetic**, by instruction, because it is bad at it.
  Anything not precomputed — a three-way ratio, a figure per employee — will be
  refused rather than calculated.
- **Intel has no Item 1.** Intel's filing points at page numbers instead of
  containing a Business section, and indexing that index would be worse than
  omitting it. Questions about Intel's business fall back to Item 1A and Item 7.
- **The evaluation passes completely, which is now a problem with the
  evaluation.** Twenty-nine of twenty-nine expectations are met, so the suite
  can no longer tell a good configuration from a better one — every
  configuration in the pool-size sweep scores within one case of every other.
  Harder questions are the next thing it needs.
- **Retrieval can still miss.** Treat any claim that a company *does not*
  mention something with suspicion: the model sees a handful of excerpts, not
  the document, so that is a claim the system is not structurally able to make.
- **One filing per company** — the most recent. The XBRL data covers three
  years of figures, but the narrative sections are current-year only, so
  "how did NVIDIA's stated risks change since 2023" cannot be answered.
- **Follow-up rewriting costs a model call.** It only runs when a question
  looks context-dependent, but when it does, that is an extra few seconds on
  Ollama before retrieval even starts.
- **English only.** The filings are in English, and questions in other languages
  retrieve poorly.
- **Local model quality.** `llama3.1:8b` over-summarises and, as above, cannot
  be trusted with arithmetic. The same retrieval with Claude produces visibly
  better comparisons.

## What I would build next

1. **Answer-level evaluation.** The current suite measures retrieval, which is
   where most failures live, and citation checking catches fabricated markers —
   but nothing verifies that a cited excerpt actually supports the claim it is
   attached to. That needs a judge model scoring faithfulness, and it is the
   last significant gap in the measurement.
2. **Several years of filings per company**, so the narrative side can answer
   what changed rather than only what is true now.
3. **Balance sheet and cash flow** alongside the income statement, which would
   let the structured path answer questions about debt, cash and capex.
4. **Docker + a deployed demo**, so the project can be tried from a link rather
   than cloned.
