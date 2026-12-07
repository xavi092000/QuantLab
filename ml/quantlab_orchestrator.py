from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_CYCLE_SECONDS = 60.0

PIPELINE_STEPS = [
    "ml.quant_metrics_engine",
    "ml.live_return_signal_engine",
    "ml.strategy_router",
    "ml.adaptive_strategy_engine",
    "ml.momentum_strategy_engine",
    "ml.final_strategy_decision_engine",
    "ml.portfolio_construction_engine",
    "ml.risk_management_v2",
    "ml.trade_execution_engine",
    "ml.position_monitor_engine",
    "ml.equity_curve_engine",
    "ml.trade_performance_engine",
    "ml.strategy_attribution_engine",
    "ml.strategy_analytics_engine",
    "ml.regime_analytics_engine",
    "ml.meta_strategy_engine",
    "ml.strategy_selection_engine",
]


def run_step(module_name: str) -> None:
    print()
    print("=" * 50)
    print(f"[{datetime.now()}]")
    print(f"RUNNING: {module_name}")
    print("=" * 50)

    result = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")

    if result.returncode != 0:
        if result.stderr:
            print("ERRORS:")
            print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")
        raise RuntimeError(
            f"Pipeline stopped because {module_name} failed "
            f"with exit code {result.returncode}."
        )

    if result.stderr:
        print("WARNINGS:")
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")

    print(f"SUCCESS: {module_name}")


def run_research_context(
    query: str,
    *,
    store_dir: str | None = None,
    top_k: int = 5,
    as_of_before: datetime | None = None,
    available_at_before: datetime | None = None,
    require_backend: str = "auto",
) -> int:
    """Retrieve literature passages with verifiable refs/dates.

    Opt-in only. Imported lazily so the pipeline runs unchanged when the
    ``literature`` package or the optional QuantMind stack is absent. Returns
    a process-style code: 0 success, 1 literature import failure, 2 backend
    failure (e.g. ``require_backend="quantmind"`` while QuantMind is missing).
    """
    print()
    print("=" * 50)
    print("RESEARCH CONTEXT (literature)")
    print("=" * 50)

    try:
        from literature import (
            LiteratureBackendError,
            LiteratureStore,
            search_with_backend,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"literature unavailable: {type(exc).__name__}: {exc}")
        return 1

    store = LiteratureStore(store_dir) if store_dir else LiteratureStore()
    store.load()

    try:
        hits, executed = search_with_backend(
            store,
            query,
            top_k=top_k,
            as_of_before=as_of_before,
            available_at_before=available_at_before,
            require_backend=require_backend,
        )
    except LiteratureBackendError as exc:
        print(f"backend error: {exc}")
        return 2

    print(f"query: {query!r}")
    print(f"backend executed: {executed}")
    print(f"passages: {len(hits)}")
    for hit in hits:
        stamp = hit.as_of.isoformat() if hit.as_of else "unknown"
        available = hit.available_at.isoformat() if hit.available_at else "unknown"
        print(
            f"- [{hit.score:.3f}] {hit.title} | {hit.source.kind} {hit.source.uri}"
            f" | as_of={stamp} | available_at={available}"
        )
        print(f"    quote: {hit.quote}")
    return 0


def run_cycle(research: dict | None = None) -> float:
    cycle_started = time.perf_counter()

    print()
    print("=" * 50)
    print(f"CYCLE START: {datetime.now()}")
    print("=" * 50)

    if research is not None:
        code = run_research_context(**research)
        if code != 0:
            print("WARNING: research context step reported a problem; "
                  "continuing the pipeline.")

    for step in PIPELINE_STEPS:
        run_step(step)

    elapsed = time.perf_counter() - cycle_started

    print()
    print("=" * 50)
    print(f"CYCLE COMPLETE in {elapsed:.2f} seconds")
    print("=" * 50)

    return elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the QuantLab autonomous pipeline."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run exactly one complete pipeline cycle, then exit.",
    )
    parser.add_argument(
        "--research-query",
        default=None,
        help="Enable the opt-in literature research step with this query "
        "(disabled by default).",
    )
    parser.add_argument(
        "--research-store",
        default=None,
        help="Literature store directory (default: data/literature).",
    )
    parser.add_argument("--research-top-k", type=int, default=5)
    parser.add_argument(
        "--research-as-of-before",
        default=None,
        help="ISO timestamp; keep only documents dated before it (no look-ahead).",
    )
    parser.add_argument("--research-available-at-before", default=None)
    parser.add_argument(
        "--research-require-backend",
        choices=["auto", "quantmind", "lexical"],
        default="auto",
        help="Force a retrieval backend for the research step.",
    )
    return parser.parse_args()


def _research_config(args: argparse.Namespace) -> dict | None:
    if not args.research_query:
        return None
    return {
        "query": args.research_query,
        "store_dir": args.research_store,
        "top_k": args.research_top_k,
        "as_of_before": (
            datetime.fromisoformat(args.research_as_of_before)
            if args.research_as_of_before
            else None
        ),
        "available_at_before": (
            datetime.fromisoformat(args.research_available_at_before)
            if args.research_available_at_before
            else None
        ),
        "require_backend": args.research_require_backend,
    }


def main() -> None:
    args = parse_args()
    research = _research_config(args)

    print()
    print("====================================")
    print("QUANTLAB AUTONOMOUS PIPELINE")
    print("====================================")

    try:
        if args.once:
            run_cycle(research)
            return

        while True:
            elapsed = run_cycle(research)
            sleep_seconds = max(0.0, TARGET_CYCLE_SECONDS - elapsed)

            print()
            print("------------------------------------")
            print(
                f"Cycle duration: {elapsed:.2f} seconds | "
                f"Sleeping: {sleep_seconds:.2f} seconds"
            )
            print("------------------------------------")

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    except KeyboardInterrupt:
        print()
        print("QuantLab pipeline stopped.")


if __name__ == "__main__":
    main()
