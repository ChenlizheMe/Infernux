"""Opt-in, unsealed companion files for desktop distributions, outside the runtime."""
from __future__ import annotations

import json
import ntpath
from pathlib import Path
import shutil

from infernux.engine.path_utils import portable_relative_path


def _path(value: str) -> Path:
    if not isinstance(value, str) or portable_relative_path(value) != value:
        raise ValueError(f"Expected a canonical project-relative path, got {value!r}")
    parts = value.split("/")
    if len(parts) < 2 or any(
        part.startswith(".") or part.endswith((".", " ")) or ntpath.isreserved(part)
        for part in parts
    ):
        raise ValueError(f"Invalid desktop companion path: {value!r}")
    return Path(*parts)


def _regular_file(root: Path, path: Path) -> Path:
    file = root / path
    if file.resolve(strict=True) != file or not file.is_file():
        raise ValueError(f"Expected a regular file inside the project: {path}")
    return file


def desktop_files(project: Path) -> dict[Path, Path]:
    """Map public package paths to individual sources. Never walk the project."""
    root = project.resolve()
    manifest = Path("ProjectSettings/PlayerFiles.json")
    if not (root / manifest).exists():
        return {}
    data = json.loads(_regular_file(root, manifest).read_bytes())
    if (not isinstance(data, dict) or set(data) != {"version", "files"}
            or type(data["version"]) is not int or data["version"] != 1
            or not isinstance(data["files"], list)):
        raise ValueError(f"{manifest} requires version 1 and a files array")
    result, seen = {}, set()
    for row in data["files"]:
        if not isinstance(row, dict) or set(row) != {"source", "path"}:
            raise ValueError(f"Each {manifest} entry needs source and path")
        source, target = _path(row["source"]), _path(row["path"])
        if source.parts[0] not in {"PlayerFiles", "Assets"}:
            raise ValueError(f"Desktop companions require PlayerFiles/ or Assets/: {source}")
        if target.as_posix().casefold() in seen:
            raise ValueError(f"Duplicate public desktop file: {target}")
        seen.add(target.as_posix().casefold())
        result[target] = _regular_file(root, source)
    return result


def stage_desktop_files(output: Path, files: dict[Path, Path]) -> None:
    """Only create new top-level directories. The executable and sealed data are off limits."""
    roots = {path.parts[0] for path in files}
    existing = {file.name.casefold() for file in output.iterdir()}
    if existing.intersection(name.casefold() for name in roots):
        raise ValueError("A desktop companion folder would overwrite a Player product")
    for target, source in files.items():
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def audit_desktop_files(output: Path, files: dict[Path, Path]) -> set[str]:
    roots = {path.parts[0] for path in files}
    found = set()
    for name in roots:
        root = output / name
        if root.resolve() != root.absolute() or not root.is_dir():
            raise RuntimeError(f"Missing or linked desktop companion directory: {name}")
        for file in root.rglob("*"):
            if file.resolve() != file.absolute():
                raise RuntimeError(f"Linked desktop companion file: {file}")
            if not file.is_dir():
                found.add(file.relative_to(output))
    if found != files.keys():
        raise RuntimeError(f"Unexpected or missing desktop companions: {found ^ files.keys()}")
    return roots
