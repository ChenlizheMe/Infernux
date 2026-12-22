"""Build helpers shared by GameBuilder and its content-packing mixin."""

from __future__ import annotations

import time

from infernux.engine.build_cancellation import BuildCancelled


_BuildCancelled = BuildCancelled


def _yield_editor_thread() -> None:
    """Release the GIL so the editor can keep rendering during a Player build."""
    time.sleep(0)
