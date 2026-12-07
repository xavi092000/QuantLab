"""Command-line entry point: ``python -m literature``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from literature import (
    LiteratureBackendError,
    backends,
    ingest_local_document,
    ingest_text,
    quantmind_available,
    quantmind_import_error,
    search_with_backend,
)
from literature.store import DEFAULT_STORE_DIR, LiteratureStore
from literature.types import SOURCE_KINDS, SearchHit


def _parse_iso(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def _format_hit(hit: SearchHit) -> str:
    location = f"page {hit.page_number}, chars {hit.start_char}-{hit.end_char}"
    source = hit.source.uri or hit.source.kind
    return (
        f"[{hit.score:.3f}] {hit.title} ({location})\n"
        f"    source: {hit.source.kind} {source}\n"
        f"    as_of: {hit.as_of.isoformat()}  available_at: "
        f"{hit.available_at.isoformat() if hit.available_at else 'unknown'}\n"
        f"    quote: {hit.quote.strip()[:200]}"
    )


def _emit(hits: list[SearchHit], as_json: bool) -> None:
    if as_json:
        payload = [
            {
                "document_id": hit.document_id,
                "chunk_id": hit.chunk_id,
                "title": hit.title,
                "score": hit.score,
                "page_number": hit.page_number,
                "start_char": hit.start_char,
                "end_char": hit.end_char,
                "as_of": hit.as_of.isoformat(),
                "available_at": (
                    hit.available_at.isoformat() if hit.available_at else None
                ),
                "source_kind": hit.source.kind,
                "source_uri": hit.source.uri,
                "quote": hit.quote,
            }
            for hit in hits
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if not hits:
        print("no matching passages")
        return
    for hit in hits:
        print(_format_hit(hit))
        print()


def _cmd_ingest(args: argparse.Namespace) -> int:
    store = LiteratureStore(args.store)
    store.load()
    reference = ingest_local_document(
        args.path,
        store=store,
        title=args.title,
        source_kind=args.kind,
        as_of=_parse_iso(args.as_of),
        available_at=_parse_iso(args.available_at),
        published_at=_parse_iso(args.published_at),
        tags=tuple(args.tag or ()),
    )
    print(
        f"imported {reference.document_id[:12]} "
        f"({len(store.chunks_for(reference.document_id))} chunks) "
        f"title={reference.title!r}"
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    store = LiteratureStore(args.store)
    store.load()
    try:
        hits, executed = search_with_backend(
            store,
            args.query,
            top_k=args.top_k,
            as_of_before=_parse_iso(args.as_of_before),
            available_at_before=_parse_iso(args.available_at_before),
            source_kinds=tuple(args.kind) if args.kind else None,
            tags=tuple(args.tag) if args.tag else None,
            require_backend=args.require,
        )
    except LiteratureBackendError as exc:
        print(f"backend error: {exc}", file=sys.stderr)
        return 2
    print(f"backend executed: {executed}")
    _emit(hits, args.json)
    return 0


def _cmd_backend(args: argparse.Namespace) -> int:
    available = quantmind_available()
    reason = quantmind_import_error()
    print(f"quantmind_available: {available}")
    if reason is not None:
        print(f"quantmind_import_error: {reason}")

    probe = (
        "QuantMind page aware chunking enables verifiable retrieval evidence "
        "for quantitative research."
    )
    qm_chunks = backends.quantmind_chunk(
        probe, document_id="backend-probe", content_hash="backend-probe"
    )
    if qm_chunks is not None:
        print(f"chunk_backend: quantmind ({len(qm_chunks)} chunks)")
    else:
        print("chunk_backend: lexical")

    root = Path(tempfile.mkdtemp(prefix="literature-backend-"))
    store = LiteratureStore(root)
    store.load()
    ingest_text(
        probe,
        store=store,
        title="backend proof",
        uri="demo://backend-proof",
        source_kind="local",
    )
    try:
        hits, executed = search_with_backend(
            store,
            "verifiable retrieval evidence",
            top_k=3,
            require_backend=args.require,
        )
    except LiteratureBackendError as exc:
        print("rank_backend: error")
        print(f"error: {exc}")
        return 2

    print(f"requested_backend: {args.require}")
    print(f"rank_backend: {executed}")
    print(f"hits: {len(hits)}")
    if hits:
        print(f"first_quote: {hits[0].quote[:100]!r}")
    if args.require == "quantmind":
        if executed != "quantmind":
            return 3
        if qm_chunks is None:
            return 4
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    root = Path(tempfile.mkdtemp(prefix="literature-demo-"))
    store = LiteratureStore(root)
    store.load()

    ingest_text(
        "Momentum strategies benefit from persistent trends. Volatility "
        "filtering improves momentum Sharpe during stressed regimes.",
        store=store,
        title="Momentum and volatility filtering",
        uri="demo://momentum",
        source_kind="local",
        as_of=datetime.fromisoformat("2024-01-01T00:00:00+00:00"),
        available_at=datetime.fromisoformat("2024-01-02T00:00:00+00:00"),
        tags=("momentum", "volatility"),
    )
    ingest_text(
        "Mean reversion profits when volatility is high and trends are "
        "weak. Regime detection gates whether to trade reversion.",
        store=store,
        title="Regime detection for mean reversion",
        uri="demo://mean-reversion",
        source_kind="local",
        as_of=datetime.fromisoformat("2024-06-01T00:00:00+00:00"),
        available_at=datetime.fromisoformat("2024-06-03T00:00:00+00:00"),
        tags=("mean-reversion", "volatility"),
    )

    print(f"backend: {backends.backend_name()}")
    print(f"store:   {root}")
    print("\n== search: 'momentum volatility' ==")
    hits, executed = search_with_backend(store, "momentum volatility", top_k=5)
    print(f"backend executed: {executed}")
    _emit(hits, args.json)

    print("== search 'reversion volatility' as_of_before 2024-03-01 "
          "(no look-ahead) ==")
    hits, executed = search_with_backend(
        store,
        "reversion volatility",
        top_k=5,
        as_of_before=datetime.fromisoformat("2024-03-01T00:00:00+00:00"),
    )
    print(f"backend executed: {executed}")
    _emit(hits, args.json)
    return 0


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store",
        default=argparse.SUPPRESS,
        help="store directory (default: %s)" % DEFAULT_STORE_DIR,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="emit JSON instead of text",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m literature",
        description="Import, reference and search quantitative documents.",
    )
    parser.add_argument("--store", default=str(DEFAULT_STORE_DIR))
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="import a local document")
    _add_common_flags(ingest)
    ingest.add_argument("path")
    ingest.add_argument("--title")
    ingest.add_argument("--kind", choices=SOURCE_KINDS, default="local")
    ingest.add_argument("--as-of")
    ingest.add_argument("--available-at")
    ingest.add_argument("--published-at")
    ingest.add_argument("--tag", action="append")
    ingest.set_defaults(func=_cmd_ingest)

    query = sub.add_parser("search", help="search imported documents")
    _add_common_flags(query)
    query.add_argument("query")
    query.add_argument("--top-k", type=int, default=10)
    query.add_argument("--as-of-before")
    query.add_argument("--available-at-before")
    query.add_argument("--kind", action="append", choices=SOURCE_KINDS)
    query.add_argument("--tag", action="append")
    query.add_argument(
        "--require",
        choices=["auto", "quantmind", "lexical"],
        default="auto",
        help="force a backend; 'quantmind' fails loudly if unavailable",
    )
    query.set_defaults(func=_cmd_search)

    demo = sub.add_parser("demo", help="run an offline end-to-end demo")
    _add_common_flags(demo)
    demo.set_defaults(func=_cmd_demo)

    backend = sub.add_parser(
        "backend", help="report the retrieval backend that actually executes"
    )
    _add_common_flags(backend)
    backend.add_argument(
        "--require",
        choices=["auto", "quantmind", "lexical"],
        default="auto",
        help="require a backend; 'quantmind' exits non-zero if unavailable",
    )
    backend.set_defaults(func=_cmd_backend)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
