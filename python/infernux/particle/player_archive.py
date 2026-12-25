"""A cooked ParticleGraph retains layouts and target programs, without authored Slang."""

from __future__ import annotations

import json
import struct

from .gpu_backend import decode_gpu_particle_target


_HEADER = struct.Struct("<8sI")
_MAGIC = b"INXPFX01"


def _stage_tables(emitter):
    yield emitter["stages"]
    if emitter.get("continuation") is not None:
        yield emitter["continuation"]["stages"]


def cook_particle_archive(source: bytes) -> bytes:
    """Convert the staging copy once. The enclosing INXPACK owns compression."""
    if source.startswith(_MAGIC):
        return source
    document = json.loads(source)
    target = document["gpu_target"]
    for layout in document["gpu_source"]["emitters"]:
        layout.pop("stages", None)
        if layout.get("continuation") is not None:
            layout["continuation"].pop("stages", None)

    programs = bytearray()
    spans = {}
    for index, emitter in enumerate(target["emitters"]):
        decoded = decode_gpu_particle_target(target, index)
        for table, binaries in zip(_stage_tables(emitter), _stage_tables(decoded), strict=True):
            for name, code in binaries.items():
                if code not in spans:
                    spans[code] = (len(programs), len(code))
                    programs.extend(code)
                table[name] = spans[code]
    metadata = json.dumps(document, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return b"".join((_HEADER.pack(_MAGIC, len(metadata)), metadata, programs))


def read_particle_archive(data: bytes) -> dict:
    """Read the Player representation or the loose Library used by scene rehearsals."""
    if not data.startswith(_MAGIC):
        return json.loads(data)
    if len(data) < _HEADER.size:
        raise ValueError("Truncated Player particle header")
    _, size = _HEADER.unpack_from(data)
    start = _HEADER.size + size
    if start > len(data):
        raise ValueError("Truncated Player particle metadata")
    document = json.loads(data[_HEADER.size:start])
    programs = {}
    cursor = 0
    for emitter in document["gpu_target"]["emitters"]:
        for table in _stage_tables(emitter):
            for name, entry in table.items():
                if not isinstance(entry, list) or len(entry) != 2 or any(type(n) is not int for n in entry):
                    raise ValueError(f"Invalid particle program span for {name}")
                offset, length = entry
                span = offset, length
                if span not in programs:
                    if offset != cursor or length <= 0 or start + offset + length > len(data):
                        raise ValueError(f"Invalid particle program bounds for {name}")
                    cursor += length
                    programs[span] = data[start + offset:start + cursor]
                table[name] = programs[span]
    if start + cursor != len(data):
        raise ValueError("Unexpected data after Player particle programs")
    return document
