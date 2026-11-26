"""Stream package/source downloads and publish the completed file atomically."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import uuid
from pathlib import Path
from typing import Callable, Mapping

from infernux.version import ENGINE_VERSION


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


_RELEASE_MANIFEST_SCHEMA = "infernux.plugin_release"
_RELEASE_MANIFEST_LIMIT = 1024 * 1024


def published_sha256(source: Mapping[str, object]) -> str:
    """Return the archive digest a ``url`` package source publishes.

    A source records the digest inline as ``sha256``, or names the release
    manifest published beside the archive as ``release_manifest`` (the
    manifest's ``artifact.sha256``). Official sources must publish one of
    them; other URL sources are verified whenever they publish a digest.
    """
    inline = source.get("sha256")
    if inline is not None:
        if not is_sha256(inline):
            raise ValueError(f"Plugin source has an invalid sha256: {inline!r}")
        return str(inline)
    manifest_url = str(source.get("release_manifest", "") or "").strip()
    if manifest_url:
        request = urllib.request.Request(
            manifest_url, headers={"User-Agent": f"infernux/{ENGINE_VERSION}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read(_RELEASE_MANIFEST_LIMIT + 1)
        if len(payload) > _RELEASE_MANIFEST_LIMIT:
            raise RuntimeError(f"Plugin release manifest exceeds the metadata size limit: {manifest_url}")
        document = json.loads(payload.decode("utf-8"))
        artifact = document.get("artifact") if isinstance(document, dict) else None
        location = str(source.get("location", ""))
        if (
            not isinstance(artifact, dict)
            or document.get("$schema") != _RELEASE_MANIFEST_SCHEMA
            or str(artifact.get("name", "")) != location.rsplit("/", 1)[-1]
            or not is_sha256(artifact.get("sha256"))
        ):
            raise RuntimeError(f"Plugin release manifest does not publish this archive's sha256: {manifest_url}")
        return str(artifact["sha256"])
    if source.get("official"):
        raise RuntimeError(f"Official plugin source publishes no sha256: {source.get('location', '')}")
    return ""


def _size_text(received: int, total: int) -> str:
    def size(value: int) -> str:
        amount = float(value)
        for unit in ("B", "KiB", "MiB"):
            if amount < 1024.0:
                return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
            amount /= 1024.0
        return f"{amount:.1f} GiB"

    return f"{size(received)} / {size(total)}" if total else size(received)


def download_file(
    url: str,
    destination: str | Path,
    *,
    progress: Callable[[str, float, str], None] | None = None,
    phase: str = "download_package",
    start: float = 0.08,
    end: float = 0.30,
    headers: Mapping[str, str] | None = None,
    sha256: str = "",
) -> None:
    """Download ``url``; a published ``sha256`` must match before publication.

    The destination only appears once the complete payload matched its
    published digest, so a tampered or truncated archive is never inspected
    or extracted.
    """
    expected = str(sha256).strip().casefold()
    if expected and not is_sha256(expected):
        raise ValueError(f"Invalid published SHA-256 for {url}: {sha256!r}")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"infernux/{ENGINE_VERSION}", **(headers or {})},
    )
    partial = Path(f"{destination}.{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as stream:
            total = int(response.headers.get("Content-Length", "0") or 0)
            received = 0
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                if progress is not None:
                    fraction = min(1.0, received / total) if total else 0.0
                    progress(phase, start + (end - start) * fraction, _size_text(received, total))
        if expected and digest.hexdigest() != expected:
            raise RuntimeError(
                f"Downloaded package SHA-256 mismatch for {url}: "
                f"published {expected}, received {digest.hexdigest()}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
