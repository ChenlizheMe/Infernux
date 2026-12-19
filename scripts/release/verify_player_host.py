"""Verify the Windows plugin's unsigned launcher and extract its Player DLL."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import struct


ROOT = Path(__file__).resolve().parents[2]
HOST_ENTRY = "package/editor/infernux_windows/player/InfernuxPlayer.dll"
LAUNCHER_ENTRY = "package/editor/infernux_windows/player/InfernuxPlayerHost.exe"
PACKAGE = "infernux.platform-windows.inxpkg"


def packaged_host(directory: Path) -> bytes:
    read_entries = runpy.run_path(str(ROOT / "scripts/plugins/package.py"))["read_stored_entries"]
    entries = read_entries(directory / PACKAGE, {HOST_ENTRY, LAUNCHER_ENTRY})
    for name in (HOST_ENTRY, LAUNCHER_ENTRY):
        if name not in entries:
            raise ValueError(f"Windows plugin is missing {name}")
    pe = runpy.run_path(str(ROOT / "scripts/release/verify_signed_payload.py"))
    launcher = entries[LAUNCHER_ENTRY]
    _, security = pe["pe_fields"](launcher)
    if struct.unpack_from("<II", launcher, security) != (0, 0):
        raise ValueError("The project launcher must be unsigned for custom icons")
    return entries[HOST_ENTRY]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", type=Path)
    mode.add_argument("--extract", type=Path)
    args = parser.parse_args()
    host = packaged_host(args.directory)
    if args.compare is not None:
        if host != args.compare.read_bytes():
            raise ValueError("The packaged InfernuxPlayer.dll differs from the verified build")
    else:
        with args.extract.open("xb") as output:
            output.write(host)


if __name__ == "__main__":
    main()
