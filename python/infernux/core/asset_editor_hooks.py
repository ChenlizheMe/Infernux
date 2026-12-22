"""Editor observers of asset mutations.

The asset layer publishes mutations; the editor UI owns previews and
thumbnails. The editor registers its observer with
``set_asset_editor_observer`` so this layer never imports editor UI. Without
an editor there are no previews to invalidate.
"""

from __future__ import annotations

from typing import Protocol


class AssetEditorObserver(Protocol):
    def invalidate_resource_preview(self, path: str) -> None: ...

    def invalidate_live_material_preview(self, path: str) -> None: ...

    def invalidate_texture_thumbnail(self, path: str) -> None: ...

    def invalidate_material_thumbnail(self, path: str) -> None: ...


_observer: AssetEditorObserver | None = None


def set_asset_editor_observer(observer: AssetEditorObserver | None) -> None:
    global _observer
    _observer = observer


def asset_editor_observer() -> AssetEditorObserver | None:
    return _observer


__all__ = ["AssetEditorObserver", "asset_editor_observer", "set_asset_editor_observer"]
