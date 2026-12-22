"""Presentation settings available to game scripts on native graphical hosts."""

from infernux.application import Application

def _graphical_engine():
    engine = Application._current_engine()
    if engine is None or Application.is_headless():
        raise RuntimeError("VSync requires a running graphical application")
    return engine


class _QualitySettingsMeta(type):
    @property
    def v_sync_count(cls) -> int:
        """Refresh intervals between game frames, or 0 to use the Play FPS cap."""
        return _graphical_engine().get_native_engine().get_v_sync_count()

    @v_sync_count.setter
    def v_sync_count(cls, count: int) -> None:
        if type(count) is not int or not 0 <= count <= 4:
            raise ValueError("QualitySettings.v_sync_count must be an integer from 0 to 4")
        engine = _graphical_engine()
        native = engine.get_native_engine()
        previous = native.get_v_sync_count()
        native.set_v_sync_count(count)
        if bool(previous) != bool(count):
            engine._requested_present_mode = 2 if count else 0


class QualitySettings(metaclass=_QualitySettingsMeta):
    """Control the active Player's presentation policy without editing project settings."""
