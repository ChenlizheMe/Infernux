"""Fixed-width POD value handles unifying entity, component, and asset references.

Matches ``cpp/infernux/core/handles/InxHandles.h`` bit-for-bit:
- ``AssetGuid128``: 128-bit ``(hi: uint64, lo: uint64)`` offline asset identity.
- ``AssetHandle32``: 32-bit ``(generation:8 << 24) | (index:24)`` runtime slot handle.
- ``EntityHandle64``: 64-bit ``(world_id:16 << 48) | (generation:16 << 32) | (slot:32)`` runtime handle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_U64_MASK = 0xFFFFFFFFFFFFFFFF
_U32_MASK = 0xFFFFFFFF
_U24_MASK = 0xFFFFFF
_U16_MASK = 0xFFFF
_U8_MASK = 0xFF


@dataclass(frozen=True, slots=True)
class AssetGuid128:
    """128-bit value-type asset GUID (zero heap string overhead in hot tables)."""

    hi: int = 0
    lo: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.hi <= _U64_MASK and 0 <= self.lo <= _U64_MASK):
            raise ValueError("AssetGuid128 words must be unsigned 64-bit integers")

    @property
    def is_valid(self) -> bool:
        return self.hi != 0 or self.lo != 0

    def __bool__(self) -> bool:
        return self.is_valid

    @classmethod
    def from_hex(cls, text: str | None) -> "AssetGuid128":
        if not text:
            return cls(0, 0)
        compact = (
            str(text)
            .strip()
            .replace("-", "")
            .replace("{", "")
            .replace("}", "")
            .lower()
        )
        if not compact:
            return cls(0, 0)
        if len(compact) != 32:
            raise ValueError(f"AssetGuid128 requires 32 hex digits, got {len(compact)}")
        return cls(int(compact[:16], 16), int(compact[16:], 16))

    def to_hex(self) -> str:
        if not self.is_valid:
            return ""
        return f"{self.hi:016x}{self.lo:016x}"

    def __str__(self) -> str:
        return self.to_hex()


@dataclass(frozen=True, slots=True)
class AssetHandle32:
    """32-bit generational runtime asset slot handle ``[gen:8 | index:24]``."""

    raw: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.raw <= _U32_MASK):
            raise ValueError("AssetHandle32.raw must fit in uint32")

    @classmethod
    def pack(cls, index: int, generation: int = 1) -> "AssetHandle32":
        gen = int(generation) & _U8_MASK
        if gen == 0:
            return cls(0)
        return cls((gen << 24) | (int(index) & _U24_MASK))

    @property
    def index(self) -> int:
        return self.raw & _U24_MASK

    @property
    def generation(self) -> int:
        return (self.raw >> 24) & _U8_MASK

    @property
    def is_valid(self) -> bool:
        return self.generation != 0

    def __bool__(self) -> bool:
        return self.is_valid

    def __int__(self) -> int:
        return self.raw


@dataclass(frozen=True, slots=True)
class EntityHandle64:
    """64-bit multi-world entity/component handle ``[world:16 | gen:16 | slot:32]``."""

    raw: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.raw <= _U64_MASK):
            raise ValueError("EntityHandle64.raw must fit in uint64")

    @classmethod
    def pack(cls, world_id: int, slot: int, generation: int = 1) -> "EntityHandle64":
        gen = int(generation) & _U16_MASK
        if gen == 0:
            return cls(0)
        raw = (
            ((int(world_id) & _U16_MASK) << 48)
            | (gen << 32)
            | (int(slot) & _U32_MASK)
        )
        return cls(raw)

    @property
    def world_id(self) -> int:
        return (self.raw >> 48) & _U16_MASK

    @property
    def generation(self) -> int:
        return (self.raw >> 32) & _U16_MASK

    @property
    def slot(self) -> int:
        return self.raw & _U32_MASK

    @property
    def is_valid(self) -> bool:
        return self.generation != 0

    def __bool__(self) -> bool:
        return self.is_valid

    def __int__(self) -> int:
        return self.raw


def entity_handle_from_value(value: Any) -> EntityHandle64:
    """Convert any GameObject, Component, GameObjectRef, ComponentRef, or int to EntityHandle64."""
    if isinstance(value, EntityHandle64):
        return value
    if value is None:
        return EntityHandle64(0)
    if type(value) is int:
        return EntityHandle64(value & _U64_MASK)
    # GameObjectRef / ComponentRef
    pid = getattr(value, "persistent_id", None)
    if pid is not None:
        if not pid:
            return EntityHandle64(0)
        wid = int(getattr(value, "_value_owner_world_id", 0) or 0)
        return EntityHandle64.pack(wid, int(pid), 1)
    go_id = getattr(value, "game_object_id", None)
    if go_id is not None:
        if not go_id:
            return EntityHandle64(0)
        wid = int(getattr(value, "_value_owner_world_id", 0) or 0)
        return EntityHandle64.pack(wid, int(go_id), 1)
    # Live GameObject or Component
    handle = getattr(value, "handle", None)
    if handle is not None:
        idx = int(getattr(handle, "id", getattr(handle, "index", 0)) or 0)
        gen = int(getattr(handle, "generation", 1) or 1)
        scene = getattr(value, "scene", None)
        wid = int(getattr(scene, "world_id", 0) or 0)
        return EntityHandle64.pack(wid, idx, max(1, gen & _U16_MASK))
    obj_id = getattr(value, "id", None) or getattr(value, "component_id", None)
    if obj_id:
        scene = getattr(value, "scene", None)
        wid = int(getattr(scene, "world_id", 0) or 0)
        return EntityHandle64.pack(wid, int(obj_id), 1)
    return EntityHandle64(0)


def guid128_from_value(value: Any) -> AssetGuid128:
    """Extract fixed-width AssetGuid128 from any AssetRefBase, MaterialRef, asset wrapper, or hex string."""
    if isinstance(value, AssetGuid128):
        return value
    if value is None:
        return AssetGuid128(0, 0)
    if isinstance(value, str):
        return AssetGuid128.from_hex(value)
    guid = getattr(value, "guid", "") or getattr(getattr(value, "native", None), "guid", "")
    if guid:
        return AssetGuid128.from_hex(str(guid))
    return AssetGuid128(0, 0)


__all__ = [
    "AssetGuid128",
    "AssetHandle32",
    "EntityHandle64",
    "entity_handle_from_value",
    "guid128_from_value",
]
