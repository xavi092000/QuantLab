from __future__ import annotations

from datetime import datetime, timezone

import pytest

from literature import (
    LiteratureBackendError,
    LiteratureStore,
    ingest_text,
    search,
    search_with_backend,
)


def _store(tmp_path) -> LiteratureStore:
    store = LiteratureStore(tmp_path / "literature")
    store.load()
    return store


def _aware(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def test_ingest_preserves_reference_and_dates(tmp_path) -> None:
    store = _store(tmp_path)
    reference = ingest_text(
        "Momentum profits from persistent trends and volatility filtering.",
        store=store,
        title="Momentum note",
        uri="local://momentum",
        as_of=_aware("2024-01-01T00:00:00"),
        available_at=_aware("2024-01-02T00:00:00"),
        published_at=_aware("2023-12-31T00:00:00"),
        tags=("momentum",),
    )

    assert reference.source.kind == "local"
    assert reference.source.uri == "local://momentum"
    assert reference.source.content_hash is not None
    assert reference.as_of == _aware("2024-01-01T00:00:00")
    assert reference.available_at == _aware("2024-01-02T00:00:00")
    assert reference.published_at == _aware("2023-12-31T00:00:00")
    assert reference.collected_at is not None
    assert store.has_document(reference.document_id)
    assert store.chunks_for(reference.document_id)


def test_search_returns_verifiable_source(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Momentum strategies profit from persistent trends over long horizons.",
        store=store,
        title="Momentum note",
        uri="local://momentum",
        as_of=_aware("2024-01-01T00:00:00"),
    )
    ingest_text(
        "Mean reversion works when volatility is elevated and trends are weak.",
        store=store,
        title="Reversion note",
        uri="local://reversion",
        as_of=_aware("2024-01-01T00:00:00"),
    )

    hits = search(store, "momentum trends", top_k=5)

    assert hits
    top = hits[0]
    assert top.title == "Momentum note"
    assert top.source.uri == "local://momentum"
    assert top.page_number == 1
    assert top.end_char > top.start_char > -1
    assert "Momentum" in top.quote


def test_as_of_cutoff_prevents_look_ahead(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Reversion regimes require elevated volatility.",
        store=store,
        title="Future note",
        as_of=_aware("2024-06-01T00:00:00"),
        available_at=_aware("2024-06-03T00:00:00"),
    )

    before = search(
        store,
        "reversion volatility",
        as_of_before=_aware("2024-03-01T00:00:00"),
    )
    after = search(
        store,
        "reversion volatility",
        as_of_before=_aware("2024-07-01T00:00:00"),
    )

    assert before == []
    assert after


def test_available_at_cutoff_excludes_unknown_availability(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Unknown availability cannot be proven available historically.",
        store=store,
        title="Unknown availability",
        as_of=_aware("2024-01-01T00:00:00"),
    )

    hits = search(
        store,
        "availability",
        available_at_before=_aware("2024-12-31T00:00:00"),
    )

    assert hits == []


def test_date_fields_are_distinct(tmp_path) -> None:
    store = _store(tmp_path)
    reference = ingest_text(
        "Publication, collection and availability are distinct dates.",
        store=store,
        title="Dates",
        as_of=_aware("2024-01-01T00:00:00"),
        available_at=_aware("2024-01-02T00:00:00"),
        published_at=_aware("2023-12-31T00:00:00"),
    )

    assert reference.published_at == _aware("2023-12-31T00:00:00")
    assert reference.available_at == _aware("2024-01-02T00:00:00")
    assert reference.as_of == _aware("2024-01-01T00:00:00")
    assert reference.collected_at is not None
    assert reference.collected_at > reference.available_at


def test_as_of_before_keeps_documents_equal_to_cutoff(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Boundary document dated exactly at the cutoff.",
        store=store,
        title="Boundary",
        as_of=_aware("2024-03-01T00:00:00"),
    )

    kept = search(store, "boundary", as_of_before=_aware("2024-03-01T00:00:00"))
    dropped = search(store, "boundary", as_of_before=_aware("2024-02-28T00:00:00"))

    assert kept
    assert dropped == []


def test_filters_by_source_kind_and_tag(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Momentum and volatility content.",
        store=store,
        title="Tagged",
        source_kind="arxiv",
        as_of=_aware("2024-01-01T00:00:00"),
        tags=("momentum",),
    )
    ingest_text(
        "Momentum and volatility content, untagged and local.",
        store=store,
        title="Untagged",
        source_kind="local",
        as_of=_aware("2024-01-01T00:00:00"),
    )

    arxiv_only = search(store, "momentum", source_kinds=("arxiv",))
    tagged = search(store, "momentum", tags=("momentum",))

    assert {hit.title for hit in arxiv_only} == {"Tagged"}
    assert {hit.title for hit in tagged} == {"Tagged"}


def test_persistence_roundtrip(tmp_path) -> None:
    root = tmp_path / "literature"
    store = LiteratureStore(root)
    store.load()
    reference = ingest_text(
        "Persisted momentum content.",
        store=store,
        title="Persisted",
        as_of=_aware("2024-01-01T00:00:00"),
    )

    reloaded = LiteratureStore(root)
    reloaded.load()

    assert reloaded.get_reference(reference.document_id).title == "Persisted"
    assert reloaded.chunks_for(reference.document_id)


def test_validation_rejects_naive_and_blank(tmp_path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        ingest_text(
            "text",
            store=store,
            title="naive",
            as_of=datetime(2024, 1, 1),
        )
    with pytest.raises(ValueError):
        search(store, "   ")


def test_backend_is_reported() -> None:
    from literature import backend_name

    assert backend_name() in {"quantmind", "lexical"}


def test_search_with_backend_reports_executed_backend(tmp_path) -> None:
    store = _store(tmp_path)
    ingest_text(
        "Momentum profits from persistent trends.",
        store=store,
        title="Momentum note",
        as_of=_aware("2024-01-01T00:00:00"),
    )

    hits, executed = search_with_backend(store, "momentum", top_k=3)

    assert hits
    assert executed in {"quantmind", "lexical"}


def test_require_quantmind_fails_loudly_when_unavailable(tmp_path, monkeypatch) -> None:
    import literature.backends as backends_module

    store = _store(tmp_path)
    ingest_text(
        "Momentum profits from persistent trends.",
        store=store,
        title="Momentum note",
        as_of=_aware("2024-01-01T00:00:00"),
    )
    monkeypatch.setattr(
        backends_module, "_PROBE", (False, "test: quantmind unavailable")
    )

    with pytest.raises(LiteratureBackendError):
        search_with_backend(store, "momentum", require_backend="quantmind")


def test_auto_backend_falls_back_and_labels_lexical(tmp_path, monkeypatch) -> None:
    import literature.backends as backends_module

    store = _store(tmp_path)
    ingest_text(
        "Momentum profits from persistent trends.",
        store=store,
        title="Momentum note",
        as_of=_aware("2024-01-01T00:00:00"),
    )
    monkeypatch.setattr(
        backends_module, "_PROBE", (False, "test: quantmind unavailable")
    )

    hits, executed = search_with_backend(store, "momentum")

    assert hits
    assert executed == "lexical"


def test_require_lexical_backend_is_honored(tmp_path, monkeypatch) -> None:
    import literature.backends as backends_module

    store = _store(tmp_path)
    ingest_text(
        "Momentum profits from persistent trends.",
        store=store,
        title="Momentum note",
        as_of=_aware("2024-01-01T00:00:00"),
    )
    monkeypatch.setattr(backends_module, "_PROBE", (True, None))

    hits, executed = search_with_backend(store, "momentum", require_backend="lexical")

    assert hits
    assert executed == "lexical"
