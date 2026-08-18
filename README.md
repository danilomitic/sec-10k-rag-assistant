# 10-K Research Assistant

[![CI](https://github.com/danilomitic16210-design/portfoliorag/actions/workflows/ci.yml/badge.svg)](https://github.com/danilomitic16210-design/portfoliorag/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) system that answers plain-English questions
about the annual reports of four US semiconductor companies — **NVIDIA, AMD, Intel
and Qualcomm** — and cites the filing and section every claim came from.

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

    Q[User question] --> R[retrieval.py<br/>route the query]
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

    RRF --> P[rag.py<br/>numbered excerpts + grounding prompt]
    P --> L[llm.py<br/>Ollama / Claude / OpenAI]
    L --> ANS[Answer with inline citations]
    RRF -.-> SRC[Source excerpts shown in UI]
    ANS --> UI[app.py — Streamlit]
    SRC --> UI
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

| Metric | Semantic only | **Hybrid** | What it means |
|---|---|---|---|
| Company coverage | 100% | **100%** | Every company that discusses the topic contributed at least one chunk |
| Evidence found | 59% | **97%** | The retrieved chunks actually contain the wording in question |
| Section accuracy | 73% | **85%** | Share of chunks from the expected section |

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

Or start the web interface:

```bash
streamlit run app.py
```

### Choosing a model

Retrieval is always local and free; only the final answer uses an LLM. Switch
providers with one line in `.env`:

| `LLM_PROVIDER` | Cost | Notes |
|---|---|---|
| `ollama` *(default)* | Free | No API key needed, so the project runs out of the box. 30–90 s per answer on CPU |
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
  retrieval.py     query routing - the core logic
  llm.py           provider-agnostic LLM wrapper
  rag.py           pipeline and grounding prompt
scripts/
  build_index.py   one-off: download -> chunk -> embed
  ask.py           terminal Q&A, useful for testing without the UI
tests/
  test_retrieval_routing.py
app.py             Streamlit UI
```

---

## Known limitations

Stated plainly, because a system whose failure modes are undocumented cannot be
trusted:

- **Numbers come from prose, and that is fragile.** Headline figures usually do
  work, because MD&A states them in sentences: asked for NVIDIA's revenue the
  system answers $215,938M for FY2026 and 65% growth, which matches the
  official XBRL data exactly. But the figures are being *read out of text*, and
  some retrieved chunks are flattened tables — `(0.5) (18,756) (35.3) $ 1,689` —
  where a model has every opportunity to pair the wrong number with the wrong
  label. Treat any figure as needing a check against the cited excerpt. Reading
  the numbers from SEC's structured XBRL data instead would make them exact by
  construction; see below.
- **Intel has no Item 1.** Intel's filing points at page numbers instead of
  containing a Business section, and indexing that index would be worse than
  omitting it. Questions about Intel's business fall back to Item 1A and Item 7.
- **Retrieval still misses things — 3% of the time, measured.** One evaluation
  case fails: NVIDIA on cybersecurity, and even that is partly the metric's
  strictness rather than a real miss (see above). Treat any
  claim that a company *does not* mention something with suspicion: the model
  sees four excerpts, not the document, so that is a claim the system is not
  structurally able to make.
- **One filing per company** — the most recent. No year-over-year questions.
- **English only.** The filings are in English, and questions in other languages
  retrieve poorly.
- **Local model quality.** `llama3.1:8b` occasionally over-summarises. The same
  retrieval with Claude produces visibly better comparisons.

## What I would build next

1. **Answer-level evaluation.** The current suite measures retrieval, which is
   where most failures live — but not whether the model's wording is faithful to
   the excerpts it was given. Checking that every claim traces to a cited
   excerpt would catch the remaining class of error.
2. **A reranker.** A cross-encoder scoring the top ~30 fused candidates before
   the final cut is the standard next step after hybrid search, and the two
   remaining evaluation failures look like the kind it fixes.
3. **Read the numbers from XBRL instead of from prose.** The SEC publishes every
   filing twice: as the narrative document this project indexes, and as tagged
   structured data. A router sending "what was the revenue" to the structured
   source and "what are the risks" to the text would make financial figures
   exact by construction rather than dependent on a model reading a flattened
   table correctly.
4. **Multiple years per company**, enabling "how did NVIDIA's stated risks change
   after 2023?"
5. **Docker + a deployed demo**, so the project can be tried from a link rather
   than cloned.
