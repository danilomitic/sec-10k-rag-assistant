"""Central configuration.

Every tunable value lives here so that the rest of the code contains no
magic numbers and experiments only need a change in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # downloaded filings, committed to git
CHROMA_DIR = DATA_DIR / "chroma"  # generated vector database, git-ignored

# --------------------------------------------------------------------------
# Companies
# --------------------------------------------------------------------------
# Four US semiconductor companies. Picking one industry matters: it means the
# filings discuss the same markets, the same supply chain and largely the same
# risks, so comparing them is meaningful rather than apples-to-oranges.

COMPANIES: dict[str, str] = {
    "NVDA": "NVIDIA",
    "AMD": "AMD",
    "INTC": "Intel",
    "QCOM": "Qualcomm",
}

# 10-K sections worth indexing. A full 10-K is mostly boilerplate, exhibits and
# accounting notes; these three carry the narrative content that a reader would
# actually ask questions about.
TARGET_SECTIONS: list[str] = [
    "Item 1",  # Business - what the company does
    "Item 1A",  # Risk Factors - what could go wrong
    "Item 7",  # MD&A - management's discussion of results
]

# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
# Characters, not tokens: simpler to reason about and accurate enough here.
# 1500 is measured, not guessed: 500 / 1000 / 1500 / 2000 / 2500 were each
# indexed and scored with scripts/evaluate.py. 1500 reaches the best score that
# still leaves room for the model's own answer inside an 8k context - see the
# chunk size table in the README, including why the larger sizes score higher
# than they deserve to. Overridable so the experiment can be repeated.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))

# Chunks repeat the last 150 characters of their predecessor so that a fact
# sitting on a chunk boundary survives in at least one complete piece.
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# --------------------------------------------------------------------------
# Embeddings & retrieval
# --------------------------------------------------------------------------
# Small, fast, runs on CPU, and free. Downloaded once (~80 MB) and cached.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "tenk_filings"

# How many chunks to retrieve for a single-company question.
TOP_K = 5

# Retrieval is hybrid: semantic (embeddings) plus keyword (BM25), fused with
# Reciprocal Rank Fusion. Each half proposes TOP_K * CANDIDATE_MULTIPLIER
# candidates so a chunk ranked mid-table by one method can still win overall.
CANDIDATE_MULTIPLIER = 6

# The constant in RRF's 1/(k + rank). 60 is the value from the original paper;
# it damps the gap between rank 1 and rank 2 so a single method cannot dominate.
RRF_K = 60

# A cross-encoder reads question and chunk together and reorders the shortlist
# the fast search produced. Set USE_RERANKER=false to skip it - the first query
# then avoids an ~80 MB model download and a second or two of scoring.
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() in ("1", "true", "yes")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# How many fused candidates the reranker is given to choose from. The
# cross-encoder is the slowest part of retrieval by two orders of magnitude, so
# this is the setting that decides what a query costs. Swept from 6 to 20: the
# quality differences across that range are within the noise of a 12-question
# evaluation, while a four-company query goes from 2.2s to 6.5s of reranking.
# 8 is chosen for that reason - not because it scored highest, but because
# nothing above it scored better enough to pay for.
RERANK_POOL = int(os.getenv("RERANK_POOL", "8"))

# How many chunks to retrieve *per company* for a comparison question. Lower,
# because the context of several companies has to fit in one prompt.
TOP_K_PER_COMPANY = 4

# Below this similarity, retrieved text is treated as unrelated to the question
# rather than as weak evidence, and the system refuses instead of inviting the
# model to invent a connection. Applies only when no reranker score exists.
MIN_EVIDENCE_SCORE = float(os.getenv("MIN_EVIDENCE_SCORE", "0.25"))

# The same floor on the cross-encoder's scale, which is logits rather than
# similarity. Calibrated against the 63-case evaluation set rather than chosen:
# the lowest-scoring question that *should* be answered came in at -6.9
# ("compare profitability across all four companies"), so the floor sits below
# that with margin. It is deliberately loose. Measuring the two populations
# showed they overlap - an unanswerable question about tomorrow's weather
# scores -2.5, above many legitimate ones - so this catches only text that is
# unrelated by any reading. Everything subtler is left to the model to decline,
# which is what scripts/evaluate_answers.py measures.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-8.0"))

# --------------------------------------------------------------------------
# Input limits
# --------------------------------------------------------------------------
# A question is a sentence. Anything much longer is either a mistake or an
# attempt to smuggle instructions into the prompt, and both are better refused
# than embedded.
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))

# How many previous turns of conversation are considered when rewriting a
# follow-up. Bounded so a long session cannot grow the rewrite prompt without
# limit.
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# Requests per minute per client for the endpoints that call a model. Generous
# for a person, restrictive for a script: every /ask is seconds of CPU locally
# or money on a hosted provider.
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
RATE_LIMIT_BURST = int(os.getenv("RATE_LIMIT_BURST", "5"))

# Query text is logged so the Metrics page can show what people ask, which is
# the whole point of having telemetry. On a public deployment that is user
# content: set this to false to keep the timings and drop the wording.
LOG_QUESTION_TEXT = os.getenv("LOG_QUESTION_TEXT", "true").lower() in ("1", "true", "yes")

# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Ollama's default context is 4096 tokens, which a multi-company comparison
# exceeds. Anything over the limit is dropped without warning, so raise it.
OLLAMA_CONTEXT_TOKENS = int(os.getenv("OLLAMA_CONTEXT_TOKENS", "8192"))

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Answers should be grounded in the retrieved text, not invented, so keep
# sampling close to deterministic.
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1000

# SEC requires a contact identity on automated requests.
SEC_IDENTITY = os.getenv("SEC_IDENTITY", "")
