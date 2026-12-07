from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def fixture_authorization(cycle: int = 1) -> tuple[Path, Path]:
    """Return the (authorization, freeze) fixture paths for a cycle."""
    auth = FIXTURES_DIR / f"level3_authorization_cycle{cycle}.json"
    freeze = FIXTURES_DIR / f"level3_authorization_cycle{cycle}_freeze.json"
    return auth, freeze


def authorize_scientific(controller, *, cycle: int = 1, target_id: str | None = None):
    """Activate an authorized cycle and enable SCIENTIFIC accounting.

    Mirrors the real single-source governance gate: activation first (which
    verifies the frozen authorization), then ``enable_scientific_mode`` with
    no arguments (the gate reads and verifies the artifact itself).
    """
    controller.activate_authorized_cycle(cycle_number=cycle, target_id=target_id)
    controller.enable_scientific_mode()
    return controller
