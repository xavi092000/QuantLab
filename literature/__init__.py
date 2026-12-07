"""QuantLab literature research: import, reference and search documents."""

from __future__ import annotations

from literature.backends import (
    LiteratureBackendError,
    backend_name,
    quantmind_available,
    quantmind_import_error,
)
from literature.ingest import ingest_local_document, ingest_text
from literature.search import search, search_with_backend
from literature.store import DEFAULT_STORE_DIR, LiteratureStore
from literature.types import (
    SOURCE_KINDS,
    Chunk,
    DocumentReference,
    SearchHit,
    SourceKind,
    SourceRef,
)

__all__ = [
    "SOURCE_KINDS",
    "Chunk",
    "DocumentReference",
    "LiteratureBackendError",
    "LiteratureStore",
    "SearchHit",
    "SourceKind",
    "SourceRef",
    "backend_name",
    "DEFAULT_STORE_DIR",
    "ingest_local_document",
    "ingest_text",
    "quantmind_available",
    "quantmind_import_error",
    "search",
    "search_with_backend",
]
