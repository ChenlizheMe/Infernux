"""Editor implementation of the asset layer's preview/thumbnail observer."""

from __future__ import annotations


class EditorAssetObserver:
    """Invalidate editor previews and panel thumbnails for mutated assets."""

    @staticmethod
    def invalidate_resource_preview(path: str) -> None:
        from .asset_resource_preview import invalidate_resource_preview

        invalidate_resource_preview(path)

    @staticmethod
    def invalidate_live_material_preview(path: str) -> None:
        from .asset_resource_preview import invalidate_live_material_preview

        invalidate_live_material_preview(path)

    @staticmethod
    def _invalidate_panels(method: str, path: str) -> None:
        from .window_manager import WindowManager

        manager = WindowManager.instance()
        if manager is None:
            return
        for panel in list(getattr(manager, "_window_instances", {}).values()):
            invalidate = getattr(panel, method, None)
            if callable(invalidate):
                invalidate(path)

    @classmethod
    def invalidate_texture_thumbnail(cls, path: str) -> None:
        cls._invalidate_panels("invalidate_texture_thumbnail", path)

    @classmethod
    def invalidate_material_thumbnail(cls, path: str) -> None:
        cls._invalidate_panels("invalidate_material_thumbnail", path)


__all__ = ["EditorAssetObserver"]
