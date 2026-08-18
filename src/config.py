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
RAW_DIR = DATA_DIR / "raw"        # downloaded filings, committed to git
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
    "Item 1",   # Business - what the company does
    "Item 1A",  # Risk Factors - what could go wrong
    "Item 7",   # MD&A - management's discussion of results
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

# How many fused candidates the reranker is given to choose from. Too few and
# it cannot rescue anything the first stage ranked poorly; too many and it slows
# down for no gain.
RERANK_POOL = 20

# How many chunks to retrieve *per company* for a comparison question. Lower,
# because the context of several companies has to fit in one prompt.
TOP_K_PER_COMPANY = 4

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
