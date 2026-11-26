"""Build the official catalog and only the wheel-bundled default packages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# The official catalog is built from the repository checkout before Infernux
# itself is necessarily installed.  Make that source dependency explicit so
# the documented root-level command is reproducible in a clean environment.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_PYTHON = _REPOSITORY_ROOT / "python"
if _SOURCE_PYTHON.is_dir() and str(_SOURCE_PYTHON) not in sys.path:
    sys.path.insert(0, str(_SOURCE_PYTHON))

from infernux.plugins import InxPackage
from infernux.plugins.content import discover_plugin_pages, merge_plugin_pages
from infernux.plugins.official import (
    OFFICIAL_REGISTRY_SCHEMA,
    _catalog_entries,
    _read_document,
)


_DISTRIBUTION_BASE_URL = "https://downloads.infernux-engine.com"


def _write_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build(source_root: Path, output_root: Path, catalog_path: Path, releases_path: Path) -> None:
    source_document = json.loads(catalog_path.read_text(encoding="utf-8"))
    if (
        not isinstance(source_document, dict)
        or source_document.get("$schema") != "infernux.official_plugin_sources"
        or set(source_document) != {"$schema", "plugins"}
        or not isinstance(source_document.get("plugins"), list)
    ):
        raise RuntimeError(f"Invalid official plugin source catalog: {catalog_path}")

    output_root.mkdir(parents=True, exist_ok=True)
    registry: list[dict[str, object]] = []
    defaults: list[str] = []
    expected_outputs = {"official-registry.json", "default-libraries.json"}
    for source_entry in source_document["plugins"]:
        if not isinstance(source_entry, dict):
            raise RuntimeError("Official plugin source entry must be an object")
        relative = str(source_entry.get("path", "")).strip()
        repository = str(source_entry.get("repository", "")).strip()
        plugin_source = (source_root / relative).resolve()
        if plugin_source.parent != source_root.resolve() or not plugin_source.is_dir():
            raise RuntimeError(f"Official plugin source is missing or unsafe: {relative}")
        manifest_path = plugin_source / "package" / "inx_package.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        reference = str(manifest.get("reference", "")).strip()
        if not reference:
            raise RuntimeError(f"Official plugin has no reference: {plugin_source}")
        artifact = f"{reference.replace('/', '.')}.inxpkg"
        if bool(source_entry.get("default", False)):
            expected_outputs.add(artifact)
            archive = (output_root / artifact).resolve()
            packager = source_entry.get("packager")
            if packager:
                subprocess.run([sys.executable, str(plugin_source / packager), "build", str(archive)],
                               check=True)
                metadata = InxPackage.inspect(str(archive)).metadata
            else:
                metadata = InxPackage.export_source(str(plugin_source), str(archive), profile="release").metadata
        else:
            # Independent platform releases own their archives. Catalog refresh
            # needs metadata only, not another serialization of every runtime.
            metadata = dict(manifest)
            metadata["pages"] = merge_plugin_pages(
                discover_plugin_pages(str(plugin_source / "package")), manifest.get("pages"),
            )
        source: dict[str, object] = {
            "type": "url",
            "location": (
                f"{_DISTRIBUTION_BASE_URL}/plugins/"
                f"{reference.replace('/', '.')}/{metadata.get('version', '')}/{artifact}"
            ),
        }
        if source_entry.get("packager"):
            source["location"] = f"{repository}/releases/download/v{metadata['version']}/{artifact}"
        if bool(source_entry.get("default", False)):
            # The packager is reproducible: the built archive is the published one.
            with archive.open("rb") as stream:
                source["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            # Independently released archives publish their digest in the
            # release manifest beside the archive.
            source["release_manifest"] = str(source["location"]).removesuffix(".inxpkg") + ".release.json"
        registry.append(
            {
                "reference": reference,
                "name": str(metadata.get("name", reference)),
                "version": str(metadata.get("version", "")),
                "intro": str(metadata.get("intro", "")),
                "intros": dict(metadata.get("intros", {})),
                "artifact": artifact,
                "engine": str(metadata.get("engine", "")),
                "dependencies": [],
                "repository": repository,
                "source": source,
                "category": str(source_entry.get("category", "Other")),
                "targets": [str(value) for value in source_entry.get("targets", [])],
                "pages": list(metadata.get("pages", [])),
            }
        )
        if bool(source_entry.get("default", False)):
            defaults.append(reference)

    releases = _read_document(str(releases_path), OFFICIAL_REGISTRY_SCHEMA, "packages")
    registry.extend(releases["packages"])
    document = {"$schema": OFFICIAL_REGISTRY_SCHEMA, "packages": registry}
    _catalog_entries(document, "")
    references = [str(entry["reference"]).casefold() for entry in registry]
    if len(set(references)) != len(references):
        raise RuntimeError("Official plugin references must be unique across sources and releases")
    registry.sort(key=lambda entry: str(entry["reference"]).casefold())

    for existing in output_root.iterdir():
        if existing.is_file() and existing.name not in expected_outputs:
            existing.unlink()
    _write_json(
        output_root / "official-registry.json",
        {
            "$schema": "infernux.official_plugin_registry",
            "packages": registry,
        },
    )
    _write_json(
        output_root / "default-libraries.json",
        {
            "$schema": "infernux.default_libraries",
            "libraries": defaults,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--releases", required=True, type=Path)
    args = parser.parse_args()
    build(args.source_root, args.output_root, args.catalog, args.releases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
