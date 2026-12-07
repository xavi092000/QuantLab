"""Traceable document types for QuantLab literature research.

The shapes mirror the QuantMind knowledge contract (`SourceRef`, `Citation`
and the mandatory `as_of` / optional `available_at` financial-time fields) so
references produced here can be migrated to QuantMind later without loss.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal

SourceKind = Literal[
    "arxiv", "http", "doi", "local", "rss", "transcript", "manual"
]

SOURCE_KINDS: tuple[SourceKind, ...] = (
    "arxiv",
    "http",
    "doi",
    "local",
    "rss",
    "transcript",
    "manual",
)


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _parse(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def ensure_aware(value: datetime, *, field: str) -> datetime:
    """Return a timezone-aware datetime or raise for naive input."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value


@dataclass(frozen=True)
class SourceRef:
    """Typed provenance reference for one imported document version."""

    kind: SourceKind
    uri: str | None = None
    fetched_at: datetime | None = None
    content_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "uri": self.uri,
            "fetched_at": _iso(self.fetched_at),
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceRef":
        return cls(
            kind=data["kind"],
            uri=data.get("uri"),
            fetched_at=_parse(data.get("fetched_at")),
            content_hash=data.get("content_hash"),
        )


@dataclass(frozen=True)
class DocumentReference:
    """One imported publication with publication, collection and cutoff dates."""

    document_id: str
    title: str
    source: SourceRef
    as_of: datetime
    published_at: datetime | None = None
    collected_at: datetime | None = None
    available_at: datetime | None = None
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "source": self.source.to_dict(),
            "as_of": _iso(self.as_of),
            "published_at": _iso(self.published_at),
            "collected_at": _iso(self.collected_at),
            "available_at": _iso(self.available_at),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentReference":
        return cls(
            document_id=data["document_id"],
            title=data["title"],
            source=SourceRef.from_dict(data["source"]),
            as_of=ensure_aware(_parse(data["as_of"]), field="as_of"),
            published_at=_parse(data.get("published_at")),
            collected_at=_parse(data.get("collected_at")),
            available_at=_parse(data.get("available_at")),
            tags=tuple(data.get("tags", ())),
        )


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage anchored to a document span."""

    chunk_id: str
    document_id: str
    text: str
    page_number: int | None
    start_char: int
    end_char: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "page_number": self.page_number,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            text=data["text"],
            page_number=data.get("page_number"),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
        )


@dataclass(frozen=True)
class SearchHit:
    """A ranked passage plus the verifiable source needed to audit it."""

    document_id: str
    chunk_id: str
    title: str
    score: float
    text: str
    quote: str
    page_number: int | None
    start_char: int
    end_char: int
    as_of: datetime
    available_at: datetime | None
    source: SourceRef

    def with_score(self, score: float) -> "SearchHit":
        return replace(self, score=score)
