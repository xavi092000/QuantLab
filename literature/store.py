"""Local JSONL persistence for imported references and their passages."""

from __future__ import annotations

import json
from pathlib import Path

from literature.types import Chunk, DocumentReference

REFERENCES_FILENAME = "references.jsonl"
CHUNKS_FILENAME = "chunks.jsonl"
DEFAULT_STORE_DIR = Path("data") / "literature"


class LiteratureStore:
    """A file-backed store keyed by document id, rewritten atomically."""

    def __init__(self, root: str | Path = DEFAULT_STORE_DIR) -> None:
        self.root = Path(root)
        self._references: dict[str, DocumentReference] = {}
        self._chunks: dict[str, list[Chunk]] = {}

    def _reference_path(self) -> Path:
        return self.root / REFERENCES_FILENAME

    def _chunk_path(self) -> Path:
        return self.root / CHUNKS_FILENAME

    def load(self) -> None:
        """Read both JSONL files; absent files yield an empty store."""
        self._references = {}
        self._chunks = {}
        for line in self._read_lines(self._reference_path()):
            reference = DocumentReference.from_dict(json.loads(line))
            self._references[reference.document_id] = reference
        for line in self._read_lines(self._chunk_path()):
            chunk = Chunk.from_dict(json.loads(line))
            self._chunks.setdefault(chunk.document_id, []).append(chunk)

    @staticmethod
    def _read_lines(path: Path) -> list[str]:
        if not path.exists():
            return []
        return [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def save(self) -> None:
        """Persist references and chunks, creating the store directory."""
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_lines(
            self._reference_path(),
            (json.dumps(r.to_dict(), ensure_ascii=False) for r in self._references.values()),
        )
        chunk_lines: list[str] = []
        for document_id in self._references:
            for chunk in self._chunks.get(document_id, []):
                chunk_lines.append(json.dumps(chunk.to_dict(), ensure_ascii=False))
        self._write_lines(self._chunk_path(), chunk_lines)

    @staticmethod
    def _write_lines(path: Path, lines) -> None:
        payload = "".join(f"{line}\n" for line in lines)
        path.write_text(payload, encoding="utf-8")

    def add_document(
        self, reference: DocumentReference, chunks: list[Chunk]
    ) -> None:
        """Replace any existing record for the document id and re-save."""
        self._references[reference.document_id] = reference
        self._chunks[reference.document_id] = list(chunks)

    def has_document(self, document_id: str) -> bool:
        return document_id in self._references

    @property
    def references(self) -> list[DocumentReference]:
        return list(self._references.values())

    def get_reference(self, document_id: str) -> DocumentReference:
        try:
            return self._references[document_id]
        except KeyError as exc:
            raise KeyError(f"unknown document: {document_id}") from exc

    def chunks_for(self, document_id: str) -> list[Chunk]:
        return list(self._chunks.get(document_id, []))

    @property
    def all_chunks(self) -> list[Chunk]:
        return [
            chunk
            for document_id in self._references
            for chunk in self._chunks.get(document_id, [])
        ]
