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
        """Return 0 for unsynchronized presentation or 1 for every refresh."""
        engine = _graphical_engine()
        mode = engine._requested_present_mode
        if mode is None:
            mode = engine.get_present_mode()
        return int(mode in (2, 3))

    @v_sync_count.setter
    def v_sync_count(cls, count: int) -> None:
        if type(count) is not int or count not in (0, 1):
            raise ValueError("QualitySettings.v_sync_count must be 0 or 1")
        _graphical_engine().set_present_mode(2 if count else 0)


class QualitySettings(metaclass=_QualitySettingsMeta):
    """Control the active Player's presentation policy without editing project settings."""
