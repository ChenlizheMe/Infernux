"""Copy the registry's exact GitHub release assets to the official R2 channel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import urllib.parse
import urllib.request

from publish_hub_objects import Publisher
from build_platform_plugins import PLATFORM_REFERENCES, RELEASE, catalog
from plugin_catalog_history import merge_history, published_catalog

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "python/infernux/resources/official_packages/official-registry.json"


def release_identity(package: dict) -> tuple[str, str, str]:
    repository = urllib.parse.urlparse(package["repository"])
    source = urllib.parse.urlparse(package["source"]["location"])
    name = package["artifact"]
    if package["reference"] in PLATFORM_REFERENCES:
        key = f"platform-plugins/{RELEASE}/{name}"
        if (package.get("engine_release") != RELEASE
                or source.geturl() != "https://downloads.infernux-engine.com/" + key):
            raise ValueError("Platform plugin source must identify this exact engine release")
        repositories = json.loads((ROOT / "packaging/official_plugin_repositories.json").read_text(encoding="utf-8"))
        if repositories[package['reference']] != package['repository']:
            raise ValueError('Platform plugin source repository disagrees with its registry identity')
        return repository.path.strip('/'), 'v' + package['version'], key
    expected = f"plugins/{package['reference'].replace('/', '.')}/{package['version']}/{name}"
    if repository.scheme != "https" or repository.netloc != "github.com":
        raise ValueError("Official plugin releases must come from GitHub")
    repositories = json.loads((ROOT / "packaging/official_plugin_repositories.json").read_text(encoding="utf-8"))
    if repositories.get(package["reference"]) != package["repository"]:
        raise ValueError("Plugin reference is not registered to this official repository")
    if source.scheme != "https" or source.netloc != "downloads.infernux-engine.com" or source.path != "/" + expected:
        raise ValueError("Official plugin destination disagrees with its registry identity")
    if Path(name).name != name or not name.endswith(".inxpkg"):
        raise ValueError("Invalid plugin artifact name")
    return repository.path.strip("/"), "v" + package["version"], expected


def publication_entry(package: dict) -> dict:
    """Keep the bundled GitHub asset usable before its official mirror exists."""
    source = package["source"]
    if urllib.parse.urlparse(source["location"]).netloc != "github.com":
        return package
    asset = f"{package['repository']}/releases/download/v{package['version']}/{package['artifact']}"
    if source["location"] != asset:
        raise ValueError("Official plugin destination disagrees with its registry identity")
    if not source.get("sha256"):
        raise ValueError("A bundled GitHub release must pin its package digest")
    key = f"plugins/{package['reference'].replace('/', '.')}/{package['version']}/{package['artifact']}"
    package = {**package, "source": {**source, "location": f"https://downloads.infernux-engine.com/{key}"}}
    release_identity(package)
    return package


def stage(package: dict, destination: Path) -> tuple[Path, str]:
    repository, tag, key = release_identity(package)
    release = json.loads(subprocess.check_output([
        "gh", "release", "view", tag, "--repo", repository,
        "--json", "tagName,isDraft,assets",
    ], text=True))
    if release["isDraft"] or release["tagName"] != tag:
        raise ValueError(f"Plugin release is not public: {repository}/{tag}")
    name = package["artifact"]
    assets = [asset for asset in release["assets"] if asset["name"] == name]
    if len(assets) != 1 or assets[0]["size"] <= 0:
        raise ValueError(f"Missing complete plugin payload: {repository}/{tag}")
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "gh", "release", "download", tag, "--repo", repository,
        "--pattern", name, "--dir", str(destination), "--clobber",
    ], check=True)
    path = destination / name
    if path.stat().st_size != assets[0]["size"]:
        raise ValueError(f"Incomplete download: {name}")
    digest = package["source"].get("sha256")
    with path.open("rb") as stream:
        if digest:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Release digest mismatch: {name}")
            stream.seek(0)
        if stream.read(8) != b"INXPKG\0\0":
            raise ValueError(f"Invalid InxPackage: {name}")
    return path, key


def verify_player_releases(registry: dict) -> None:
    """Require the advertised desktop Players to carry this exact SDK release."""
    references = PLATFORM_REFERENCES
    packages = [item for item in registry["packages"] if item["reference"] in references]
    if {item["reference"] for item in packages} != references:
        raise ValueError("The official registry must include all four matching Player packages")
    engine_release = runpy.run_path(str(ROOT / "python/infernux/version.py"))["ENGINE_RELEASE"]
    for package in packages:
        repository, tag, _ = release_identity(package)
        name = Path(package["artifact"]).with_suffix(".release.json").name
        document = json.loads(subprocess.check_output([
            "gh", "release", "download", tag, "--repo", repository,
            "--pattern", name, "--output", "-",
        ], text=True))
        expected = {
            "reference": package["reference"], "version": package["version"],
            "engine_release": engine_release,
        }
        if (any(document.get(key) != value for key, value in expected.items())
                or document["artifact"]["name"] != package["artifact"]):
            raise ValueError(f"Rebuild and publish {repository}/{tag} for Infernux {engine_release}")
        print(f"{package['reference']} {package['version']}: Infernux {engine_release}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="", help="Publish one reference, or all official packages; always update the registry last")
    parser.add_argument("--check-player-releases", action="store_true", help="Check matching published desktop Players without uploading")
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if args.check_player_releases:
        verify_player_releases(catalog())
        return
    platform_references = PLATFORM_REFERENCES
    if args.reference in platform_references:
        raise ValueError("Publish platform plugins through the engine's engine-platform-plugins workflow")
    packages = [publication_entry(item) for item in registry["packages"] if item["reference"] not in platform_references
                and (not args.reference or item["reference"] == args.reference)]
    if not packages:
        raise ValueError(f"No matching official package: {args.reference}")
    registry = merge_history(published_catalog(), {'$schema': registry['$schema'], 'packages': packages})
    publisher = Publisher(os.environ["R2_UPLOAD_TOKEN"])
    staged = [stage(item, ROOT / "out/plugin-publication" / item["reference"] / item["version"]) for item in packages]
    for path, key in staged:
        publisher.upload(path, key)
    # Never advertise missing packages. This also checks unchanged editor tools.
    for item in registry["packages"]:
        request = urllib.request.Request(
            item["source"]["location"], method="HEAD",
            headers={"User-Agent": "Infernux-Release-Publisher"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if int(response.headers["Content-Length"]) <= 0:
                raise ValueError(f"Empty public plugin: {item['reference']}")
    generated = ROOT / "out/plugin-publication/official-registry.json"
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    publisher.upload(generated, "plugins/official-registry.json")


if __name__ == "__main__":
    main()
