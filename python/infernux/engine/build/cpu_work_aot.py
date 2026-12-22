"""Cook CPU Work images prepared through the public Work API."""

import hashlib
import json
from pathlib import Path
import shutil

from infernux.engine.filesystem import write_json_atomic


def _source_key(source):
    return hashlib.blake2b(source.encode("utf-8"), digest_size=16).hexdigest()


def _project_path(path, root):
    path = Path(path).resolve()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()


def record_cpu_work(programs, library, path, source):
    """Keep the prepared entry set and its portable code in the Editor cache."""
    from infernux.engine.project_context import get_project_root

    root = Path(get_project_root()).resolve()
    sources = {}
    for path_name in sorted({program._work_source_path for program in programs}):
        relative = _project_path(path_name, root)
        if relative is not None and Path(path_name).is_file():
            sources[relative] = _source_key(Path(path_name).read_text(encoding="utf-8"))

    receipt = Path(path).parent.parent / "Work" / (library["file"] + ".json")
    write_json_atomic(receipt, {
        "identities": sorted({program.cost_identity for program in programs}),
        "sources": sources,
        "library": library,
        "c99": source,
    }, indent=None)


def stage_cpu_work_artifacts(project_root, source_snapshots, data_directory, *, platform, architecture=None):
    """Seal prepared Work belonging to the frozen Player source closure."""
    from infernux._compiler.cpu_native import build_work_library
    from infernux.cpu_programs import native_cpu_target

    root = Path(project_root).resolve()
    cache = root / "Library/Artifacts/Compute/CPU"
    receipts = sorted((cache / "Work").glob("*.json"))
    if not receipts:
        return

    host = native_cpu_target()
    if platform == "android":
        target = {"arm64-v8a": "android-arm64", "x86_64": "android-x86_64"}[architecture]
    elif platform == "web":
        target = "wasm32"
    elif host and host.startswith(platform + "-"):
        target = host
    else:
        # No compatible linker/loader for this builder and Player target.
        return

    sources = {_project_path(path, root): _source_key(source) for path, source in source_snapshots.items()}
    output = Path(data_directory) / "Library/Artifacts/Compute/CPU"
    modules = {}
    for path in receipts:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if any(sources.get(name) != expected for name, expected in receipt["sources"].items()):
            continue
        identities = receipt["identities"]
        key = ",".join(identities)
        if key in modules:
            continue
        library = receipt["library"]
        native = output / "Native"
        if library["target"] == target:
            native.mkdir(parents=True, exist_ok=True)
            filename = library["file"]
            shutil.copyfile(cache / "Native" / filename, native / filename)
        else:
            library, _ = build_work_library(receipt["c99"], ["inx_cpu_" + k for k in identities], native,
                                           target=target)
        modules[key] = library
    if modules:
        write_json_atomic(output / "WorkManifest.json", {"version": 1, "target": target, "modules": modules})
