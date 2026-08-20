"""Step 3 - embed chunks and store them in ChromaDB.

An *embedding* maps a piece of text to a list of numbers that encodes its
meaning. Texts about similar things land close together in that space, which is
why this finds "competition from rival chipmakers" when the user typed
"competitors" - a keyword search would not.

Embeddings are computed locally with sentence-transformers, so indexing costs
nothing and needs no API key. Only the final answer goes through an LLM.
"""

from __future__ import annotations

import contextlib

import chromadb
from chromadb.config import Settings

from . import config
from .chunking import Chunk
from .errors import IndexUnavailableError

_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it.

    The first call downloads roughly 80 MB and caches it under the user's home
    directory; later calls are instant.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts: list[str], show_progress: bool = False) -> list[list[float]]:
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def get_client() -> chromadb.ClientAPI:
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def require_collection() -> chromadb.Collection:
    """The collection, or a typed error explaining how to create it.

    Chroma's own exception for a missing store is not something to show a user,
    and "the index has not been built" is by far the most likely reason a fresh
    clone fails. It deserves its own message rather than a stack trace.
    """
    try:
        collection = get_collection()
        count = collection.count()
    except IndexUnavailableError:
        raise
    except Exception as exc:
        raise IndexUnavailableError(f"could not open the vector store: {exc}") from exc

    if count == 0:
        raise IndexUnavailableError("the vector store is empty")

    return collection


def get_collection(reset: bool = False) -> chromadb.Collection:
    client = get_client()

    if reset:
        # Nothing to delete on a first run, which is not an error.
        with contextlib.suppress(Exception):
            client.delete_collection(config.COLLECTION_NAME)

    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        # Cosine similarity is the right metric for normalised text embeddings.
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: list[Chunk], reset: bool = True, batch_size: int = 128) -> int:
    """Embed `chunks` and write them into the collection."""
    collection = get_collection(reset=reset)

    print(f"Embedding {len(chunks):,} chunks...")
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            # Chroma accepts a list of float lists at runtime; its stub is narrower.
            embeddings=embed([c.text for c in batch]),  # type: ignore[arg-type]
            metadatas=[c.metadata() for c in batch],
        )
        print(f"  indexed {min(start + batch_size, len(chunks)):,}/{len(chunks):,}")

    return collection.count()


def collection_stats() -> dict[str, int]:
    """Chunk count per company - used by the UI to show what is indexed."""
    try:
        collection = get_collection()
    except Exception:
        return {}

    if collection.count() == 0:
        return {}

    records = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for metadata in records["metadatas"] or []:
        company = str(metadata.get("company", "unknown"))
        counts[company] = counts.get(company, 0) + 1
    return counts
