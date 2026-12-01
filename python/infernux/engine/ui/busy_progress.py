"""Independent desktop progress presentation for synchronous Editor work.

The helper is a presentation-only child process. Its lifecycle is a real
boundary: a missing executable or a helper that exits early must degrade to
"no progress window", never abort Enter Play Mode or raise into the frame.
"""

import os
from pathlib import Path
import subprocess
import sys
from threading import Thread


class BusyProgress:
    def __init__(self):
        from infernux.lib import get_editor_theme, native_dir
        from infernux.resources import engine_font_path
        from infernux.engine.i18n import get_locale

        executable = Path(native_dir) / (
            "InfernuxEditorProgress.exe" if sys.platform == "win32"
            else "InfernuxEditorProgress"
        )
        self._process = subprocess.Popen(
            [str(executable), engine_font_path, get_editor_theme(), get_locale(), str(os.getpid())],
            stdin=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def _disable(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=0.05)
            return
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            return
        # EOF dismisses the helper. Reap it away from the editor's frame loop.
        Thread(target=process.wait, name="Editor progress cleanup", daemon=True).start()

    def update(self, progress: float, message: str) -> None:
        process = self._process
        if process is None or process.stdin is None:
            return
        try:
            process.stdin.write(f"{progress}\t{message}\n")
            process.stdin.flush()
        except OSError:
            # The helper exited (crash, user closed it, permission change).
            # Progress reporting is best-effort from this point on.
            self._disable()

    def close(self) -> None:
        self._disable()
