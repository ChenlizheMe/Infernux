"""Exercise the Game toolbar, a native floating viewport and re-docking on Windows."""

import ctypes
import os
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from unittest.mock import patch

from infernux.engine import Engine, release_engine
from infernux.lib import AudioEngine, get_gui_semantic_snapshot, set_gui_semantic_capture_enabled


def _windows():
    user = ctypes.windll.user32
    windows = {}

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def collect(hwnd, _):
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid() and user.IsWindowVisible(hwnd):
            rect = wintypes.RECT()
            user.GetWindowRect(hwnd, ctypes.byref(rect))
            windows[hwnd] = (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
        return True

    user.EnumWindows(collect, 0)
    return windows


def _exercise(native):
    user = ctypes.windll.user32
    windows = _windows()
    main = max(windows, key=lambda hwnd: windows[hwnd][2])
    user.ShowWindow(main, 9)  # Restore before positioning.
    user.MoveWindow(main, 20, 60, 1090, 765, True)
    for _ in range(6):
        yield
    native.select_docked_window("game_view")

    def item(name):
        return next(t for t in get_gui_semantic_snapshot()["targets"] if t["semantic_id"] == name)

    def toggle(expected):
        x, y = item("game_view.mute")["click_point"]
        native.queue_synthetic_mouse_motion_input(x, y, 0, 0)
        yield
        for down in (True, False):
            native.queue_synthetic_mouse_button_input(0, down, x, y)
            yield
        for _ in range(5):
            yield
        assert AudioEngine.instance().game_muted == item("game_view.mute")["value"] == expected

    def floating_window():
        windows = _windows()
        edge = windows[main][0] + windows[main][2]
        return next((h for h, (left, _, w, height) in windows.items()
                     if h != main and left + w > edge and w >= size[0] and height >= size[1]), None)

    def drag(start, end):
        x, y = start
        native.queue_synthetic_mouse_motion_input(x, y, 0, 0)
        yield
        native.queue_synthetic_mouse_button_input(0, True, x, y)
        yield
        for remaining in range(15, 0, -1):
            dx, dy = (end[0] - x) / remaining, (end[1] - y) / remaining
            x, y = x + dx, y + dy
            native.queue_synthetic_mouse_motion_input(x, y, dx, dy)
            yield
        for _ in range(6):
            yield
        assert get_gui_semantic_snapshot()["drag_drop"]["active"]
        assert item("game_view")["rect"][2:] == size
        if end == outside:
            assert floating_window(), "No full-size platform window during drag"
        native.queue_synthetic_mouse_button_input(0, False, x, y)
        for _ in range(7):
            yield

    for _ in range(8):
        yield
    assert get_gui_semantic_snapshot()["coordinates"]["space"] == "imgui_desktop"
    yield from toggle(True)
    size = item("game_view")["rect"][2:]
    x, y = item("game_view.close")["click_point"]
    tab = (x - 30, y)
    outside = (1216, y + 100)
    yield from drag(tab, outside)
    detached = floating_window()
    assert detached, "Game did not remain outside the workspace"
    assert item("game_view")["rect"][2:] == size
    yield from toggle(False)
    yield from drag(outside, tab)
    assert detached not in _windows()
    assert item("game_view")["rect"] == item("scene_view")["rect"]
    print(f"Game panel detached and re-docked at {size}, both mute toggles passed")


def main():
    original_run = Engine.run

    def run(engine):
        native = engine.get_native_engine()
        set_gui_semantic_capture_enabled(True)
        steps = _exercise(native)
        last_frame = -1
        deadline = time.monotonic() + 60
        failures = []

        def advance(_presented):
            nonlocal last_frame
            try:
                if time.monotonic() > deadline:
                    raise TimeoutError("Editor did not complete the drag sequence")
                frame = get_gui_semantic_snapshot()["frame"]
                if frame != last_frame:
                    last_frame = frame
                    next(steps)
            except StopIteration:
                native.exit()
            except Exception as exc:
                failures.append(exc)
                native.exit()

        native.set_end_frame_callback(advance)
        original_run(engine)
        if failures:
            raise failures[0]
        assert steps.gi_frame is None, "Editor exited before the drag sequence finished"

    root = Path("out/acceptance")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory, patch.object(Engine, "run", run):
        project = Path(directory).resolve()
        (project / "Assets").mkdir()
        (project / "ProjectSettings").mkdir()
        (project / "ProjectSettings/requirements.txt").touch()
        release_engine(str(project))


if __name__ == "__main__":
    main()
