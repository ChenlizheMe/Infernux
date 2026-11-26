"""Runtime modules shipped in the Player never import the editor UI package.

The editor registers its presenters into these runtime layers
(``core.asset_load_reporting``, ``core.asset_editor_hooks``); the runtime
layers themselves must not reach upward into ``infernux.engine.ui``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[2] / "python" / "infernux"
_RUNTIME_MODULES = (
    "core/asset_editor_hooks.py",
    "core/asset_load_reporting.py",
    "core/assets.py",
    "engine/runtime_scene_transaction.py",
    "particle/artifact.py",
    "ui/inx_ui_screen_component.py",
    "ui/ui_font_asset.py",
    "ui/ui_world_frame.py",
)


def _editor_ui_imports(path: Path) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        found.extend((node.lineno, name) for name in names
                     if name == "infernux.engine.ui" or name.startswith("infernux.engine.ui."))
    return found


@pytest.mark.parametrize("relative", _RUNTIME_MODULES)
def test_runtime_module_does_not_import_editor_ui(relative):
    assert _editor_ui_imports(_PACKAGE / relative) == []


def test_editor_presenter_receives_runtime_asset_load_reports(monkeypatch):
    from infernux.core import asset_load_reporting as reporting

    received = []

    class Presenter:
        def report(self, path, error):
            received.append(("report", path, error))

        def clear(self, path):
            received.append(("clear", path))

    monkeypatch.setattr(reporting, "_presenter", None)
    diagnostics = []
    monkeypatch.setattr(reporting.Debug, "set_diagnostic", lambda *args, **kwargs: diagnostics.append(args))
    reporting.report_asset_load_error("Assets/a.png", "broken")
    assert diagnostics and diagnostics[0][0] == "asset.import"
    reporting.set_asset_load_error_presenter(Presenter())
    reporting.report_asset_load_error("Assets/a.png", "broken")
    reporting.clear_asset_load_error("Assets/a.png")
    assert received == [("report", "Assets/a.png", "broken"), ("clear", "Assets/a.png")]
