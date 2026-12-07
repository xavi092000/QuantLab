"""Ranking and chunking backends.

The QuantMind backend reuses QuantMind's local LlamaIndex BM25 retriever and
sentence splitter (no network, no embeddings). The lexical backend is a
dependency-free BM25 implementation used when QuantMind is not installed, so
the pipeline stays testable offline.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from literature.chunking import split_pages
from literature.types import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BM25_K1 = 1.5
_BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization shared by both backends."""
    return _TOKEN_RE.findall(text.lower())


class LiteratureBackendError(RuntimeError):
    """Raised when a required retrieval backend cannot actually run."""


# Cached import probe: (available, failure reason). ``reason`` is ``None`` when
# the QuantMind retrieval stack imports cleanly, otherwise the exact exception.
_PROBE: tuple[bool, str | None] | None = None


def _probe_quantmind() -> tuple[bool, str | None]:
    global _PROBE
    if _PROBE is None:
        try:
            import llama_index.core  # noqa: F401
            import llama_index.retrievers.bm25  # noqa: F401
            from quantmind.rag.document import retrieve_parsed_document  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on environment
            _PROBE = (False, f"{type(exc).__name__}: {exc}")
        else:
            _PROBE = (True, None)
    return _PROBE


def quantmind_available() -> bool:
    """True when the optional QuantMind retrieval stack can be imported."""
    return _probe_quantmind()[0]


def quantmind_import_error() -> str | None:
    """Exact import failure behind :func:`quantmind_available`, or ``None``."""
    return _probe_quantmind()[1]


def backend_name() -> str:
    return "quantmind" if quantmind_available() else "lexical"


def rank(
    chunks: list[Chunk],
    query: str,
    *,
    top_k: int,
    require: str = "auto",
) -> tuple[list[tuple[str, float]], str]:
    """Rank chunks and report which backend actually executed.

    ``require`` is one of ``"auto"`` (QuantMind when usable, else lexical),
    ``"quantmind"`` (raise :class:`LiteratureBackendError` instead of falling
    back silently) or ``"lexical"``. The returned backend name reflects the
    code path that ran, never mere availability.
    """
    if require not in ("auto", "quantmind", "lexical"):
        raise ValueError(f"unknown backend requirement: {require!r}")

    if require == "lexical":
        return lexical_rank(chunks, query, top_k=top_k), "lexical"

    if require == "quantmind":
        if not quantmind_available():
            raise LiteratureBackendError(
                "quantmind backend unavailable: "
                f"{quantmind_import_error() or 'unknown import error'}"
            )
        ranked = quantmind_rank(chunks, query, top_k=top_k)
        if ranked is None:
            raise LiteratureBackendError(
                "quantmind retrieve_parsed_document could not be imported"
            )
        return ranked, "quantmind"

    if quantmind_available():
        ranked = quantmind_rank(chunks, query, top_k=top_k)
        if ranked is not None:
            return ranked, "quantmind"
    return lexical_rank(chunks, query, top_k=top_k), "lexical"


def quantmind_chunk(
    text: str, *, document_id: str, content_hash: str
) -> list[Chunk] | None:
    """Chunk text through QuantMind's sentence splitter, or ``None``."""
    try:
        from quantmind.preprocess.format import (
            BoundingBox,
            ParsedDocument,
            ParsedPage,
            TextBlock,
        )
        from quantmind.rag.document import chunk_parsed_document
    except Exception:
        return None

    pages = []
    for page_number, page_text in enumerate(split_pages(text), start=1):
        block = TextBlock(
            text=page_text,
            page_number=page_number,
            bbox=BoundingBox(0.0, 0.0, 1.0, 1.0),
        )
        pages.append(
            ParsedPage(
                page_number=page_number,
                width=1.0,
                height=1.0,
                text=page_text,
                blocks=(block,),
            )
        )
    document = ParsedDocument(
        source_hash=content_hash,
        parser_name="quantlab-literature",
        parser_version="1",
        cleanup_version="1",
        pages=tuple(pages),
    )
    return [
        Chunk(
            chunk_id=parsed.chunk_id,
            document_id=document_id,
            text=parsed.text,
            page_number=parsed.page_number,
            start_char=parsed.start_char,
            end_char=parsed.end_char,
        )
        for parsed in chunk_parsed_document(document)
    ]


def quantmind_rank(
    chunks: list[Chunk], query: str, *, top_k: int
) -> list[tuple[str, float]] | None:
    """Rank chunks through QuantMind's BM25 retriever, or ``None`` if absent."""
    try:
        from quantmind.rag.document import ParsedChunk, retrieve_parsed_document
    except Exception:
        return None

    parsed = tuple(
        ParsedChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            source_hash="",
            page_number=chunk.page_number or 1,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            block_boxes=(),
            screenshot_path=None,
            image_paths=(),
        )
        for chunk in chunks
    )
    hits = retrieve_parsed_document(parsed, query, top_k=top_k)
    return [(hit.chunk.chunk_id, float(hit.score)) for hit in hits]


def lexical_rank(
    chunks: list[Chunk], query: str, *, top_k: int
) -> list[tuple[str, float]]:
    """Deterministic BM25 ranking over the supplied chunks."""
    query_terms = tokenize(query)
    if not query_terms or not chunks:
        return []

    tokenized = {chunk.chunk_id: tokenize(chunk.text) for chunk in chunks}
    lengths = {cid: len(tokens) for cid, tokens in tokenized.items()}
    avg_length = sum(lengths.values()) / len(lengths) or 1.0
    doc_freq = Counter()
    for tokens in tokenized.values():
        for term in set(tokens):
            doc_freq[term] += 1

    total = len(chunks)
    scored: list[tuple[str, float]] = []
    for chunk in chunks:
        tokens = tokenized[chunk.chunk_id]
        counts = Counter(tokens)
        length = lengths[chunk.chunk_id] or 1
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if frequency == 0:
                continue
            idf = math.log(1 + (total - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            denominator = frequency + _BM25_K1 * (
                1 - _BM25_B + _BM25_B * length / avg_length
            )
            score += idf * frequency * (_BM25_K1 + 1) / denominator
        if score > 0:
            scored.append((chunk.chunk_id, score))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]
