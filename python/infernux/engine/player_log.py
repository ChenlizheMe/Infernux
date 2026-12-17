"""Lightweight packaged-player log writer shared by platform hosts."""

from __future__ import annotations

import json
import os
import sys
import time

from infernux.debug import Debug
from infernux.engine.path_utils import resolved_path


def profile_scene_request(kind: str, requested_ns: int, service, *, target=None, mode=None, accepted: bool) -> None:
    """Trace the real caller boundary using the startup profiler's opt-in clock."""
    if os.environ.get("INFERNUX_PROFILE_STARTUP", "").strip() != "1":
        return
    write_player_log("[SceneRequest] " + json.dumps({
        "kind": kind,
        "requested_ns": requested_ns,
        "returned_ns": time.perf_counter_ns(),
        "generation": getattr(service, "_request_generation", None),
        "target": target if target is not None else getattr(service, "_transaction_path", None),
        "mode": mode if mode is not None else getattr(service, "_transaction_mode", None),
        "accepted": accepted,
    }, separators=(",", ":")))


def write_player_log(message: object) -> None:
    """Append one diagnostic line without importing a graphical Player host."""
    path = os.environ.get("_INFERNUX_PLAYER_LOG")
    if not path:
        executable = getattr(sys, "executable", "") or ""
        logs_dir = os.path.join(
            os.path.dirname(resolved_path(executable)), "Data", "Logs"
        )
        os.makedirs(logs_dir, exist_ok=True)
        path = os.path.join(logs_dir, "player.log")
    try:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(f"{message}\n")
    except OSError as exc:
        Debug.log_suppressed("player_log.write", exc)
