"""Animation Timeline data model (``.animtimeline``).

A minimal, Unity-Timeline-style asset for animating a single GameObject's
transform over time.  This is the 0.2.1 "most basic" timeline: ONE track of
transform keyframes (position / euler-rotation / scale), each keyframe carrying
the transition curve used to interpolate *into* it from the previous keyframe.

The asset mirrors :class:`AnimationClip3D` conventions: strict plain JSON on
disk using the ``.animtimeline`` extension.
"""

from __future__ import annotations

import json
import math
import os
import struct
import uuid
from bisect import bisect_left
from dataclasses import dataclass, field
from operator import attrgetter
from typing import List, Optional, Tuple

Vec3 = List[float]
# Interpolation modes describing the transition from the PREVIOUS keyframe INTO
# this keyframe.
INTERP_CONSTANT = "constant"
INTERP_LINEAR = "linear"
INTERP_EASE_IN = "ease_in"
INTERP_EASE_OUT = "ease_out"
INTERP_EASE_IN_OUT = "ease_in_out"

INTERP_MODES: Tuple[str, ...] = (
    INTERP_CONSTANT,
    INTERP_LINEAR,
    INTERP_EASE_IN,
    INTERP_EASE_OUT,
    INTERP_EASE_IN_OUT,
)

# How sampled values are applied to the owner transform at runtime.
#   "additive"  — keyframes are deltas applied on top of the entry transform
#                 (pos += , euler += , scale *= ). The natural FSM mode.
#   "absolute"  — keyframes are the final local transform values.
APPLY_ADDITIVE = "additive"
APPLY_ABSOLUTE = "absolute"
APPLY_MODES: Tuple[str, ...] = (APPLY_ADDITIVE, APPLY_ABSOLUTE)


# Version 1 uses a UTF-8 string table and a contiguous little-endian transform
# stream. Values keep the full precision of the validated authoring document.
_TIMELINE_MAGIC = b"INXTLN01"
_HEADER = struct.Struct("<8sdI")
_TRANSFORM = struct.Struct("<10dB")
_CURVES_V1 = (INTERP_CONSTANT, INTERP_LINEAR, INTERP_EASE_IN, INTERP_EASE_OUT, INTERP_EASE_IN_OUT)


def encode_timeline(document: dict) -> bytes:
    timeline = AnimationTimeline.from_dict(document)
    names = [timeline.name, timeline.apply_mode, *(k.stable_id for k in timeline.keyframes)]
    table = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    stream = bytearray(_HEADER.pack(_TIMELINE_MAGIC, timeline.duration, len(table)))
    stream.extend(table)
    for k in timeline.keyframes:
        stream.extend(_TRANSFORM.pack(k.time, *k.position, *k.rotation, *k.scale, _CURVES_V1.index(k.interp)))
    return bytes(stream)


def _apply_interp(mode: str, u: float) -> float:
    """Remap a normalized 0..1 segment parameter *u* by interpolation *mode*."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if mode == INTERP_CONSTANT:
        return 0.0  # hold the previous key until this one is reached
    if mode == INTERP_EASE_IN:
        return u * u
    if mode == INTERP_EASE_OUT:
        return 1.0 - (1.0 - u) * (1.0 - u)
    if mode == INTERP_EASE_IN_OUT:
        return u * u * (3.0 - 2.0 * u)  # smoothstep
    return u  # INTERP_LINEAR (default)


def _lerp3(a: Vec3, b: Vec3, w: float) -> Vec3:
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w]


_key_time = attrgetter("time")


def sample_sorted_keys(keys: List["TimelineKeyframe"], t: float) -> Optional[Tuple[Vec3, Vec3, Vec3]]:
    """Sample independent position, rotation and scale lists from sorted keys."""
    return _sample_pose(keys, t, False)


def _sample_pose(keys, t, borrow, times=None):
    """Sample position, rotation, and scale from keys sorted by ascending time.

    Playback consumes the vectors synchronously and stores a flattened pose.
    All other callers receive independent, mutable samples.
    """
    if not keys:
        return None
    if t <= keys[0].time:
        k = keys[0]
        if borrow:
            return k.position, k.rotation, k.scale
        return (list(k.position), list(k.rotation), list(k.scale))
    if not t < keys[-1].time:
        k = keys[-1]
        if borrow:
            return k.position, k.rotation, k.scale
        return (list(k.position), list(k.rotation), list(k.scale))
    # At an exact key time the first segment ending there owns the sample.
    # This matters for hold curves and for multiple keys at the same time.
    i = (bisect_left(times, t, 1, len(keys) - 1) if times is not None
         else bisect_left(keys, t, 1, len(keys) - 1, key=_key_time))
    a, b = keys[i - 1], keys[i]
    span = b.time - a.time
    u = 0.0 if span <= 1e-9 else (t - a.time) / span
    w = _apply_interp(b.interp, u)
    if borrow:
        return (
            a.position if a.position == b.position else _lerp3(a.position, b.position, w),
            a.rotation if a.rotation == b.rotation else _lerp3(a.rotation, b.rotation, w),
            a.scale if a.scale == b.scale else _lerp3(a.scale, b.scale, w),
        )
    return (
        _lerp3(a.position, b.position, w),
        _lerp3(a.rotation, b.rotation, w),
        _lerp3(a.scale, b.scale, w),
    )


def _vec3(v, location: str) -> Vec3:
    if type(v) is not list or len(v) != 3:
        raise TypeError(f"{location} must be an array of three finite numbers")
    # This is the inner loop of timeline import. Validate the three values
    # directly, keeping a private, editable list for every keyframe.
    for item in v:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise TypeError(f"{location} must be an array of three finite numbers")
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{location} must contain finite numbers")
    return [x, y, z]


@dataclass
class TimelineKeyframe:
    """A keyframe holding a full local transform + the curve used to reach it."""

    time: float = 0.0
    position: Vec3 = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: Vec3 = field(default_factory=lambda: [0.0, 0.0, 0.0])   # euler degrees
    scale: Vec3 = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # Transition from the PREVIOUS keyframe into this one.
    interp: str = INTERP_LINEAR
    stable_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict:
        return {
            "stable_id": self.stable_id,
            "time": float(self.time),
            "position": list(self.position),
            "rotation": list(self.rotation),
            "scale": list(self.scale),
            "interp": self.interp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimelineKeyframe":
        expected = {"stable_id", "time", "position", "rotation", "scale", "interp"}
        if type(d) is not dict or set(d) != expected:
            actual = set(d) if type(d) is dict else set()
            raise ValueError(
                f"timeline keyframe fields mismatch; "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        if not isinstance(d["time"], (int, float)) or isinstance(d["time"], bool):
            raise TypeError("timeline keyframe time must be numeric")
        stable_id = d["stable_id"]
        if type(stable_id) is not str or not stable_id.strip():
            raise ValueError("timeline keyframe stable_id must be a non-empty string")
        time = float(d["time"])
        if not math.isfinite(time):
            raise ValueError("timeline keyframe time must be finite")
        interp = d["interp"]
        if interp not in INTERP_MODES:
            raise ValueError(f"unsupported timeline interpolation mode: {interp!r}")
        return cls(
            time=time,
            position=_vec3(d["position"], "timeline keyframe position"),
            rotation=_vec3(d["rotation"], "timeline keyframe rotation"),
            scale=_vec3(d["scale"], "timeline keyframe scale"),
            interp=interp,
            stable_id=stable_id,
        )


@dataclass
class AnimationTimeline:
    """A single-track transform timeline asset (``.animtimeline``).

    Looping is *not* a property of the timeline — it is decided by the owning
    FSM state's ``loop`` flag.  ``apply_mode`` selects additive (delta) vs
    absolute application of the sampled transform.
    """

    name: str = ""
    duration: float = 2.0
    apply_mode: str = APPLY_ADDITIVE
    keyframes: List[TimelineKeyframe] = field(default_factory=list)

    # Non-serialized runtime field.
    file_path: str = ""

    # ── Evaluation ─────────────────────────────────────────────────────
    def sorted_keys(self) -> List[TimelineKeyframe]:
        return sorted(self.keyframes, key=lambda k: k.time)

    def find_keyframe(self, stable_id: str) -> Optional[TimelineKeyframe]:
        identifier = str(stable_id or "")
        return next((key for key in self.keyframes if key.stable_id == identifier), None)

    def sample(self, t: float) -> Optional[Tuple[Vec3, Vec3, Vec3]]:
        """Return ``(position, rotation, scale)`` at time *t*; ``None`` if empty.

        Editor-facing convenience that re-sorts each call (fine for interactive
        scrubbing).  Runtime code should sort once and call
        :func:`sample_sorted_keys` to avoid the per-frame sort.
        """
        return sample_sorted_keys(self.sorted_keys(), t)

    # ── Serialization ──────────────────────────────────────────────────
    def to_dict(self) -> dict:
        self._validate_keyframe_ids(self.keyframes)
        return {
            "name": self.name,
            "duration": float(self.duration),
            "apply_mode": self.apply_mode,
            "keyframes": [k.to_dict() for k in self.keyframes],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AnimationTimeline":
        expected = {"name", "duration", "apply_mode", "keyframes"}
        if type(d) is not dict or set(d) != expected:
            actual = set(d) if type(d) is dict else set()
            raise ValueError(
                f"animation timeline fields mismatch; "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        if type(d["name"]) is not str:
            raise TypeError("animation timeline name must be a string")
        if not isinstance(d["duration"], (int, float)) or isinstance(d["duration"], bool):
            raise TypeError("animation timeline duration must be numeric")
        duration = float(d["duration"])
        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError("animation timeline duration must be finite and non-negative")
        mode = d["apply_mode"]
        if mode not in APPLY_MODES:
            raise ValueError(f"unsupported animation timeline apply_mode: {mode!r}")
        if type(d["keyframes"]) is not list:
            raise TypeError("animation timeline keyframes must be an array")
        keys = [TimelineKeyframe.from_dict(k) for k in d["keyframes"]]
        cls._validate_keyframe_ids(keys)
        return cls(
            name=d["name"],
            duration=duration,
            apply_mode=mode,
            keyframes=keys,
        )

    @staticmethod
    def _validate_keyframe_ids(keys: List[TimelineKeyframe]) -> None:
        identifiers = [key.stable_id for key in keys]
        if any(type(identifier) is not str or not identifier.strip() for identifier in identifiers):
            raise ValueError("timeline keyframe stable_id must be a non-empty string")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("timeline keyframe stable_id values must be unique")

    def save(self, path: str = "") -> bool:
        target = path or self.file_path
        if not target:
            return False
        try:
            document = self.to_dict()
            type(self).from_dict(document)
            from infernux.core.document_store import write_document_text
            write_document_text(target, json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            return True
        except (OSError, RuntimeError, TypeError, ValueError):
            return False

    @classmethod
    def _from_cooked(cls, payload: bytes) -> "AnimationTimeline":
        if len(payload) < _HEADER.size:
            raise ValueError("Incomplete timeline header")
        magic, duration, length = _HEADER.unpack_from(payload)
        if magic != _TIMELINE_MAGIC or not math.isfinite(duration) or duration < 0.0:
            raise ValueError("Invalid timeline header")
        offset = _HEADER.size + length
        if offset > len(payload):
            raise ValueError("Incomplete timeline string table")
        table = json.loads(payload[_HEADER.size:offset].decode("utf-8"))
        if (type(table) is not list or len(table) < 2 or type(table[0]) is not str
                or table[1] not in APPLY_MODES or len(payload) - offset != (len(table) - 2) * _TRANSFORM.size):
            raise ValueError("Invalid timeline string table or transform count")
        keys = []
        for index, row in enumerate(_TRANSFORM.iter_unpack(memoryview(payload)[offset:]), 2):
            if row[10] >= len(_CURVES_V1) or not all(map(math.isfinite, row)):
                raise ValueError("Invalid timeline transform or interpolation")
            keys.append(TimelineKeyframe(row[0], list(row[1:4]), list(row[4:7]), list(row[7:10]),
                                         _CURVES_V1[row[10]], table[index]))
        cls._validate_keyframe_ids(keys)
        return cls(table[0], duration, table[1], keys)

    @classmethod
    def load(cls, path: str) -> Optional["AnimationTimeline"]:
        if not path:
            return None
        try:
            if os.path.splitext(path)[1].casefold() == ".inxtl":
                from infernux.engine.platform_player_bootstrap import read_project_bytes
                tl = cls._from_cooked(read_project_bytes(path))
            else:
                from infernux.core.asset_document import read_asset_document
                tl = cls.from_dict(read_asset_document(path))
            tl.file_path = path
            tl.name = os.path.splitext(os.path.basename(path))[0]
            return tl
        except (OSError, RuntimeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None
