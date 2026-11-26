"""Runtime publication of failed asset loads.

Runtime code (scene transactions, particle artifacts, fonts, the asset
manager) reports load failures here. The Console diagnostic is the runtime
contract; an editor presenter, when one exists, registers itself through
``set_asset_load_error_presenter`` and receives the reports instead, so this
layer never imports editor UI.
"""

from __future__ import annotations

import os

from infernux.debug import Debug
from infernux.engine.path_utils import lexical_path_key

_presenter = None


def set_asset_load_error_presenter(presenter) -> None:
    """Route reports to ``presenter.report(path, error)`` / ``presenter.clear(path)``."""
    global _presenter
    _presenter = presenter


def asset_load_error_presenter():
    return _presenter


def publish_asset_load_diagnostic(path: str, error: str) -> None:
    Debug.set_diagnostic("asset.import", lexical_path_key(path),
                         f"Cannot load {os.path.basename(path)}",
                         source_file=path, details=error)


def report_asset_load_error(path: str, error: str) -> None:
    if _presenter is not None:
        _presenter.report(path, error)
    else:
        publish_asset_load_diagnostic(path, error)


def clear_asset_load_error(path: str) -> None:
    if _presenter is not None:
        _presenter.clear(path)
    else:
        Debug.resolve_diagnostic("asset.import", lexical_path_key(path))


__all__ = [
    "asset_load_error_presenter",
    "clear_asset_load_error",
    "publish_asset_load_diagnostic",
    "report_asset_load_error",
    "set_asset_load_error_presenter",
]
