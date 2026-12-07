from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from literature import LiteratureStore, ingest_text

ORCHESTRATOR_PATH = Path(__file__).resolve().parents[2] / "ml" / "quantlab_orchestrator.py"


def _load_orchestrator():
    spec = importlib.util.spec_from_file_location(
        "quantlab_orchestrator", ORCHESTRATOR_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


orchestrator = _load_orchestrator()


def _aware(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _seeded_store(tmp_path) -> str:
    store = LiteratureStore(tmp_path)
    store.load()
    ingest_text(
        "Momentum signals must be volatility filtered before sizing.",
        store=store,
        title="Momentum note",
        uri="local://momentum",
        source_kind="local",
        as_of=_aware("2024-01-01T00:00:00"),
        available_at=_aware("2024-01-02T00:00:00"),
    )
    return str(tmp_path)


def test_research_disabled_by_default(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["quantlab_orchestrator"])
    args = orchestrator.parse_args()

    assert args.research_query is None
    assert orchestrator._research_config(args) is None


def test_research_config_built_when_query_given(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "quantlab_orchestrator",
            "--research-query",
            "momentum volatility",
            "--research-as-of-before",
            "2024-03-01T00:00:00+00:00",
        ],
    )
    args = orchestrator.parse_args()
    config = orchestrator._research_config(args)

    assert config["query"] == "momentum volatility"
    assert config["as_of_before"] == _aware("2024-03-01T00:00:00")
    assert config["require_backend"] == "auto"


def test_run_research_context_returns_passages_refs_and_dates(tmp_path, capsys) -> None:
    store_dir = _seeded_store(tmp_path)

    code = orchestrator.run_research_context(
        "volatility filtered momentum", store_dir=store_dir, top_k=3
    )
    out = capsys.readouterr().out

    assert code == 0
    assert "backend executed:" in out
    assert "Momentum note" in out
    assert "local://momentum" in out
    assert "as_of=2024-01-01T00:00:00+00:00" in out
    assert "available_at=2024-01-02T00:00:00+00:00" in out


def test_run_research_context_respects_as_of_cutoff(tmp_path, capsys) -> None:
    store_dir = _seeded_store(tmp_path)

    code = orchestrator.run_research_context(
        "momentum",
        store_dir=store_dir,
        as_of_before=_aware("2023-12-01T00:00:00"),
    )
    out = capsys.readouterr().out

    assert code == 0
    assert "passages: 0" in out
    assert "Momentum note" not in out


def test_run_research_context_requires_quantmind_fails_loudly(
    tmp_path, monkeypatch, capsys
) -> None:
    import literature.backends as backends_module

    monkeypatch.setattr(backends_module, "_PROBE", (False, "test: no quantmind"))
    store_dir = _seeded_store(tmp_path)

    code = orchestrator.run_research_context(
        "momentum", store_dir=store_dir, require_backend="quantmind"
    )
    out = capsys.readouterr().out

    assert code == 2
    assert "backend error" in out
    assert "test: no quantmind" in out
