"""Utility helpers shared across the Hub codebase."""

import json
import os
import shutil
import sys
import time
import tempfile
from enum import Enum


def replace_path(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    """Publish atomically, with the engine's bounded Windows sharing policy.

    Indexers/readers may briefly deny FILE_SHARE_DELETE. Only those Windows
    errors wait, at most 254 ms; ordinary success performs one rename. Never
    replace this with copy/delete, which would expose a partial installation.
    """
    for attempt in range(8):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if (sys.platform != "win32" or getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == 7):
                raise
            time.sleep(0.002 * (2 ** attempt))


def remove_directory_tree(path: str | os.PathLike[str]) -> None:
    """Remove one explicitly owned directory through literal filesystem paths.

    The Hub ships without the engine package, so it owns this stdlib boundary.
    Linked roots are rejected; shutil does not follow links inside the tree.
    Missing targets are already clean. Other failures must reach the caller.
    """
    if not path:
        raise ValueError("Directory cleanup requires an explicit path")
    target = os.path.abspath(path)
    if target == os.path.dirname(target):
        raise ValueError("Directory cleanup cannot remove a filesystem root")
    try:
        os.lstat(target)
    except FileNotFoundError:
        return
    if os.path.islink(target) or os.path.isjunction(target):
        raise ValueError(f"Directory cleanup cannot remove a linked root: {target}")
    shutil.rmtree(target)


class HubLaunchContext(Enum):
    """Explicit policy boundary between source and installed Hub launches."""

    SOURCE = "source"
    INSTALLED = "installed"

    @classmethod
    def current(cls) -> "HubLaunchContext":
        return cls.INSTALLED if is_frozen() else cls.SOURCE

    @property
    def uses_installed_versions(self) -> bool:
        return self is HubLaunchContext.INSTALLED


def is_frozen() -> bool:
    """Return *True* inside a Nuitka compiled application."""
    # Nuitka defines ``__compiled__`` on the executable's main module.  It is
    # not guaranteed to copy that marker into imported modules such as this
    # one, so checking only ``globals()`` makes a standalone Hub look like a
    # source checkout.  The launcher then skips packaged-only startup work,
    # including the automatic update check.
    if "__compiled__" in globals():
        return True
    main_module = sys.modules.get("__main__")
    return bool(main_module and "__compiled__" in vars(main_module))


# Source Hub tools load only the shared stdlib protocol, without putting the
# checkout's engine package ahead of the operator's installed environment.
# Preserve normal module identity when another host already imported it.
# Frozen apps bundle the canonical import below.
if not is_frozen() and "infernux_project_lock" not in sys.modules:
    import importlib.util

    _protocol_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        "python", "infernux_project_lock.py",
    )
    _protocol_spec = importlib.util.spec_from_file_location("infernux_project_lock", _protocol_path)
    _protocol_module = importlib.util.module_from_spec(_protocol_spec)
    sys.modules["infernux_project_lock"] = _protocol_module
    try:
        _protocol_spec.loader.exec_module(_protocol_module)
    except BaseException:
        del sys.modules["infernux_project_lock"]
        raise

import infernux_project_lock as project_lock


def get_bundle_dir() -> str:
    """Return the directory containing bundled data files."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_app_dir() -> str:
    """Return the executable directory for the running Hub."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_inner_dir() -> str:
    """Return the Hub private data directory.

    In packaged builds this resolves next to the Hub executable. In source mode
    it resolves under packaging/InfernuxHubData so dev runs behave the same way.
    """
    return get_hub_data_dir()


def get_hub_data_dir() -> str:
    """Return the Hub application data directory next to the executable."""
    return os.path.join(get_app_dir(), "InfernuxHubData")


def get_hub_shared_data_dir(app_dir: str | None = None) -> str:
    """Mutable, reusable content beside or associated with the Hub installation."""
    if app_dir is None:
        configured = os.environ.get("INFERNUX_SHARED_DATA_ROOT", "").strip()
        if configured:
            return os.path.abspath(os.path.expandvars(os.path.expanduser(configured)))
        app_dir = get_app_dir()
    marker_path = os.path.join(app_dir, ".infernux-hub-install.json")
    if os.path.isfile(marker_path):
        try:
            with open(marker_path, "r", encoding="utf-8") as stream:
                marker = json.load(stream)
            if isinstance(marker, dict):
                data_root = str(marker.get("data_root", "") or "").strip()
                if data_root:
                    return os.path.abspath(os.path.join(os.path.expandvars(os.path.expanduser(data_root)), "Shared"))
        except (OSError, json.JSONDecodeError):
            pass
    return os.path.abspath(os.path.join(app_dir, "InfernuxHubData", "Shared"))


def get_hub_user_data_dir() -> str:
    """Return the per-user Hub data root shared by source and installed launches."""
    configured = os.environ.get("INFERNUX_DATA_ROOT", "").strip()
    if configured:
        return os.path.abspath(os.path.expandvars(os.path.expanduser(configured)))
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if not local_app_data:
            raise RuntimeError("Infernux Hub requires LOCALAPPDATA on Windows")
        return os.path.join(local_app_data, "InfernuxHub")
    xdg_data_home = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data_home:
        return os.path.join(os.path.expanduser(xdg_data_home), "InfernuxHub")
    return os.path.expanduser("~/.local/share/InfernuxHub")


def publish_hub_shared_data_root() -> None:
    """Make the actual install root available to Editors launched outside Hub."""
    root = get_hub_user_data_dir()
    os.makedirs(root, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as output:
        json.dump({"shared_data_root": get_hub_shared_data_dir()}, output, ensure_ascii=False)
        temporary = output.name
    try:
        replace_path(temporary, os.path.join(root, "hub-shared-root.json"))
    finally:
        if os.path.isfile(temporary):
            os.unlink(temporary)


def get_project_lock_path(project_path: str) -> str:
    """Return the lock-file path that marks a project as opened by the engine."""
    return project_lock.lock_path(project_path)


def is_pid_running(pid: int) -> bool:
    """Return True if *pid* currently exists."""
    return project_lock.is_pid_running(pid)


def read_project_lock(project_path: str) -> dict | None:
    """Return active lock metadata for *project_path*, removing stale locks automatically."""
    return project_lock.read_lock(project_path, probe=is_pid_running)


def is_project_open(project_path: str) -> bool:
    """Return True if the project currently has a live engine process."""
    return read_project_lock(project_path) is not None


def write_project_lock(project_path: str, pid: int, token: str, mode: str, state: str) -> str:
    """Reserve project preparation or transfer that reservation to its child."""
    return project_lock.reserve(project_path, pid, token, mode, state, probe=is_pid_running)


def merge_child_env_utf8(extra: dict[str, str | None] | None = None) -> dict[str, str]:
    """Inherit child settings, remove None overrides, and prefer UTF-8 on Windows."""
    merged = {key: value for key, value in {**os.environ, **(extra or {})}.items() if value is not None}
    if not merged.get("INFERNUX_DATA_ROOT", "").strip():
        merged["INFERNUX_DATA_ROOT"] = get_hub_user_data_dir()
    if not merged.get("INFERNUX_SHARED_DATA_ROOT", "").strip():
        merged["INFERNUX_SHARED_DATA_ROOT"] = get_hub_shared_data_dir()
    if not merged.get("INFERNUX_PACKAGE_CACHE_ROOT", "").strip():
        merged["INFERNUX_PACKAGE_CACHE_ROOT"] = os.path.join(
            merged["INFERNUX_SHARED_DATA_ROOT"], "Library", "Plugins",
        )
    if not merged.get("PIP_CACHE_DIR", "").strip():
        merged["PIP_CACHE_DIR"] = os.path.join(
            merged["INFERNUX_SHARED_DATA_ROOT"], "Cache", "Python", "Pip"
        )
    if sys.platform == "win32":
        merged.setdefault("PYTHONUTF8", "1")
        merged.setdefault("PYTHONIOENCODING", "utf-8")
    return merged


def remove_project_lock(project_path: str, token: str | None = None) -> None:
    """Release only this launch's own reservation or its stopped child."""
    if project_path:
        project_lock.remove_lock(get_project_lock_path(project_path), token, probe=is_pid_running)
