"""Regression tests for handles, component storage, adaptive lists, tensors, and channels."""

from __future__ import annotations

import gc
import math
from typing import Annotated, Any
from unittest.mock import MagicMock

import numpy as np
import pytest

import infernux as inx
from infernux import Channel, batch_read, batch_write, nn
from infernux.components import (
    AdaptiveListProxy,
    FixedShape,
    InxComponent,
    Precision,
    canonical_float32,
    get_serialized_fields,
    serialized_field,
)
from infernux.core import AssetGuid128, AssetHandle32, AssetManager, EntityHandle64
from infernux.core.texture import Texture
from infernux.lib import _Infernux


# Fixed-width handles and texture cache eviction


def test_unified_handles_python_and_cpp_parity() -> None:
    hex_guid = "a1b2c3d4-e5f6-7890-abcd-ef0123456789"
    py_guid = AssetGuid128.from_hex(hex_guid)
    cpp_guid = _Infernux._AssetGuid128.from_hex(hex_guid)
    assert py_guid.is_valid and cpp_guid.is_valid
    assert py_guid.hi == cpp_guid.hi
    assert py_guid.lo == cpp_guid.lo
    assert py_guid.to_hex() == cpp_guid.to_hex() == "a1b2c3d4e5f67890abcdef0123456789"
    assert not AssetGuid128().is_valid and not _Infernux._AssetGuid128().is_valid

    py_ah = AssetHandle32.pack(index=0x123456, generation=7)
    cpp_ah = _Infernux._AssetHandle32.pack(0x123456, 7)
    assert py_ah.raw == cpp_ah.raw
    assert py_ah.index == cpp_ah.index == 0x123456
    assert py_ah.generation == cpp_ah.generation == 7
    assert not AssetHandle32.pack(10, 0).is_valid

    py_eh = EntityHandle64.pack(world_id=42, slot=987654, generation=19)
    cpp_eh = _Infernux._EntityHandle64.pack(42, 987654, 19)
    assert py_eh.raw == cpp_eh.raw
    assert py_eh.world_id == cpp_eh.world_id == 42
    assert py_eh.slot == cpp_eh.slot == 987654
    assert py_eh.generation == cpp_eh.generation == 19


def test_asset_manager_texture_cache_bounded_lru(monkeypatch) -> None:
    monkeypatch.setattr(AssetManager, "_MAX_TEXTURE_CACHE_ENTRIES", 4)
    saved_cache = dict(AssetManager._texture_cache)
    AssetManager._texture_cache.clear()
    try:
        for i in range(6):
            tex = object.__new__(Texture)
            AssetManager._put_cache(f"{i:032x}", tex)
        assert len(AssetManager._texture_cache) == 4
        assert f"{0:032x}" not in AssetManager._texture_cache
        assert f"{1:032x}" not in AssetManager._texture_cache
        # Touching key 2 moves it to MRU so inserting key 6 evicts key 3 instead of key 2
        assert AssetManager._get_cached(f"{2:032x}") is not None
        AssetManager._put_cache(f"{6:032x}", object.__new__(Texture))
        assert f"{2:032x}" in AssetManager._texture_cache
        assert f"{3:032x}" not in AssetManager._texture_cache
    finally:
        AssetManager._texture_cache.clear()
        AssetManager._texture_cache.update(saved_cache)


# Default and explicit numeric dtypes


class _UnityPrecisionComp(InxComponent):
    speed: float = 0.1
    hp: int = 100
    exact_time: Annotated[float, inx.float64] = 0.1
    big_id: Annotated[int, inx.int64] = 10**15
    half_val: Annotated[float, inx.float16] = 1.5
    bf16_val: Annotated[float, inx.bfloat16] = 2.25
    byte_flag: Annotated[int, inx.uint8] = 200
    auto_big_epoch = 1700000000000  # Unannotated > int32 literal auto-promotes to int64


def test_unity_32bit_default_precision_and_escape_hatches() -> None:
    fields = get_serialized_fields(_UnityPrecisionComp)
    assert fields["speed"].precision == "float32"
    assert fields["hp"].precision == "int32"
    assert fields["exact_time"].precision == "float64"
    assert fields["big_id"].precision == "int64"
    assert fields["half_val"].precision == "float16"
    assert fields["bf16_val"].precision == "bfloat16"
    assert fields["byte_flag"].precision == "uint8"
    assert fields["auto_big_epoch"].precision == "int64"

    c1, c2 = _UnityPrecisionComp(), _UnityPrecisionComp()
    try:
        # Batch reads default to float32 and int32.
        speeds = batch_read([c1, c2], "speed")
        hps = batch_read([c1, c2], "hp")
        exact_times = batch_read([c1, c2], "exact_time")
        big_ids = batch_read([c1, c2], "big_id")
        assert speeds.dtype == np.float32
        assert hps.dtype == np.int32
        assert exact_times.dtype == np.float64
        assert big_ids.dtype == np.int64

        # 2. 0.1 round-trip canonical comparison (no perpetual dirty mismatch)
        assert c1.speed == canonical_float32(0.1)
        assert c1.exact_time == 0.1  # Full 64-bit IEEE double preserved

        # 3. Runtime int32 overflow raises explicit OverflowError (no silent wraparound)
        with pytest.raises(OverflowError, match="int64"):
            c1.hp = 10**18
        with pytest.raises(OverflowError, match="int64"):
            batch_write([c1, c2], np.array([10**18, 5], dtype=np.int64), "hp")
        assert c1.hp == 100

        # 4. Annotated int64 & auto-promoted int64 accept > 32-bit integers
        c1.big_id = 10**17
        c1.auto_big_epoch = 1750000000999
        assert c1.big_id == 10**17
        assert c1.auto_big_epoch == 1750000000999

        # 5. C++ UB-free double -> float32 saturation (> FLT_MAX saturates to +inf without UB)
        c1.speed = 1e100
        assert math.isinf(c1.speed) and c1.speed > 0
        c1.speed = -1e100
        assert math.isinf(c1.speed) and c1.speed < 0
    finally:
        c1._call_on_destroy()
        c2._call_on_destroy()


# Adaptive list behavior


class _AdaptiveListComp(InxComponent):
    weights: list[float] = serialized_field(default=[1.0, 2.0, 3.0])
    counts: list[int] = serialized_field(default=[10, 20])
    flags: list[bool] = serialized_field(default=[True, False])
    fixed_vec: Annotated[list[float], FixedShape(4)] = serialized_field(default=[1.0, 2.0, 3.0, 4.0])
    mixed = [1, "as"]
    empty_untyped = []


def test_adaptive_list_all_8_python_cpp_edge_cases() -> None:
    comp = _AdaptiveListComp()
    try:
        assert type(comp.weights) is list
        assert isinstance(comp.fixed_vec, AdaptiveListProxy)
        assert comp.fixed_vec.storage_mode == "inline_fixed"
        assert type(comp.mixed) is list and comp.mixed == [1, "as"]
        assert comp.empty_untyped == []

        # Existing aliases retain their identity when storage changes.
        alias_a = comp.weights
        alias_b = comp.weights
        assert alias_a is alias_b

        alias_a.append("as")
        assert alias_a is alias_b and alias_b is comp.weights
        assert comp.weights == [1.0, 2.0, 3.0, "as"]

        comp.weights[:] = [4.0, 5.0]
        assert alias_b == [4.0, 5.0]

        # Reassigning `comp.weights = ...` detaches previous alias (standard Python semantics)
        saved_before_reassign = comp.weights
        source = [7.0, 8.0, 9.0]
        comp.weights = source
        assert comp.weights is source
        source.extend([2, "as", 10**400])
        assert type(comp.weights[3]) is int and comp.weights[4:] == ["as", 10**400]
        assert saved_before_reassign == [4.0, 5.0]

        # Booleans retain their type when added to an integer list.
        comp.counts.append(True)
        assert comp.counts[-1] is True and type(comp.counts[-1]) is bool
        assert repr(comp.counts) == "[10, 20, True]"

        comp.flags.append(2)
        assert comp.flags[-1] == 2 and type(comp.flags[-1]) is int

        # Large integers, NaN, and signed zero retain their values.
        comp.counts = [1, 2]
        huge_int = 10**35
        comp.counts.append(huge_int)  # Must not raise OverflowError
        assert comp.counts[-1] == huge_int

        comp.weights = [-0.0, float("inf"), float("-inf")]
        assert math.copysign(1.0, comp.weights[0]) == -1.0
        nan_singleton = float("nan")
        comp.weights.append(nan_singleton)
        assert nan_singleton in comp.weights
        assert comp.weights.count(nan_singleton) == 1
        assert float("nan") not in comp.weights  # Distinct NaN object != nan_singleton

        # A Python list iterator sees newly appended entries.
        comp.weights = [1.0, 2.0]
        visited = []
        for item in comp.weights:
            visited.append(item)
            if item == 1.0:
                comp.weights.append("mid_loop_str")
        assert visited == [1.0, 2.0, "mid_loop_str"]

        # Self-assignment, extended slices, index conversion, and mutation during iteration
        comp.weights = [10.0, 20.0, 30.0, 40.0]
        comp.weights[:] = comp.weights
        assert comp.weights == [10.0, 20.0, 30.0, 40.0]

        with pytest.raises(ValueError, match="extended slice"):
            comp.weights[0:4:2] = [99.0]  # Length 1 != 2 -> must fail with zero mutation
        assert comp.weights == [10.0, 20.0, 30.0, 40.0]

        with pytest.raises(TypeError):
            _ = comp.weights[1.5]  # Non-__index__ float must raise TypeError

        class _Idx:
            def __index__(self) -> int:
                return -1

        assert comp.weights[_Idx()] == 40.0
        comp.weights.extend(x * 10.0 for x in tuple(comp.weights))
        assert comp.weights == [10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0]
        comp.weights *= -2
        assert comp.weights == []

        # Comparison, hashing, and cyclic references
        comp.weights = [1.0, 2.0]
        assert comp.weights == [1.0, 2.0]
        assert [1.0, 2.0] == comp.weights
        assert not (comp.weights == (1.0, 2.0))
        with pytest.raises(TypeError, match="unhashable"):
            hash(comp.weights)

        cyclic_ref = comp.weights
        cyclic_ref.append(cyclic_ref)
        assert "[...]" in repr(cyclic_ref)
        comp.weights = [3.0, 4.0]
        del cyclic_ref
        gc.collect()

        # An external list reference remains usable after its owner is destroyed.
        live_ref = comp.weights
    finally:
        comp._call_on_destroy()

    assert live_ref == [3.0, 4.0]
    live_ref.append("after_destroy")
    assert live_ref == [3.0, 4.0, "after_destroy"]


def test_adaptive_list_edge_case_8_batch_read_pinpoint_type_error() -> None:
    c0, c1 = _AdaptiveListComp(), _AdaptiveListComp()
    try:
        # Numeric lists gather and scatter as (N, M) float32.
        gathered = batch_read([c0, c1], "weights")
        assert gathered.shape == (2, 3) and gathered.dtype == np.float32
        np.testing.assert_allclose(gathered, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])

        batch_write([c0, c1], np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32), "weights")
        assert c0.weights == [4.0, 5.0, 6.0]
        assert c1.weights == [7.0, 8.0, 9.0]

        # The string is valid in the list. A numeric batch read reports its field and index.
        c1.weights[1] = "as"
        with pytest.raises(TypeError, match=r"_AdaptiveListComp\.weights.*index 1.*str"):
            batch_read([c0, c1], "weights")
    finally:
        c0._call_on_destroy()
        c1._call_on_destroy()


# 4. Multi-Dtype Strided TensorBuffer, QuantizationSpec & DLPack


def test_tensor_multi_dtype_quantization_empty_strided_views_and_dlpack() -> None:
    # 1. 0-row empty tensor
    empty_t = nn.Tensor.empty(0, 16, dtype=inx.float16)
    assert empty_t.shape == (0, 16)
    assert empty_t.numel() == 0
    assert empty_t.numpy().shape == (0, 16)

    # 2. O(1) zero-copy strided views (transpose, permute, expand, slice)
    base = nn.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    transposed = base.T
    assert transposed.shape == (4, 3)
    assert transposed.strides == (1, 4)
    assert not transposed.is_contiguous()
    assert transposed._data is base._data  # The view shares the backing buffer.
    np.testing.assert_array_equal(transposed.numpy(), np.arange(12, dtype=np.float32).reshape(3, 4).T)

    sliced = base[1:, ::2]
    assert sliced.shape == (2, 2)
    assert sliced.storage_offset == 4
    assert sliced.strides == (4, 2)
    np.testing.assert_array_equal(sliced.numpy(), np.array([[4.0, 6.0], [8.0, 10.0]], dtype=np.float32))

    bcast = nn.tensor([[1.0], [2.0], [3.0]]).expand(3, 5)
    assert bcast.shape == (3, 5) and bcast.strides == (1, 0)
    np.testing.assert_array_equal(bcast.numpy(), np.repeat([[1.0], [2.0], [3.0]], 5, axis=1))

    # Numeric and quantized dtype coverage
    vals = np.array([-3.5, -0.25, 0.0, 0.5, 2.75, 6.0], dtype=np.float32)

    t_bf16 = nn.Tensor(vals, dtype=inx.bfloat16, requires_grad=True)
    assert t_bf16.requires_grad and t_bf16.nbytes == 12
    np.testing.assert_allclose(t_bf16.numpy(), vals, rtol=1e-2, atol=1e-2)

    t_e4m3 = nn.Tensor(vals, dtype=inx.float8_e4m3fn)
    assert t_e4m3.nbytes == 6
    np.testing.assert_allclose(t_e4m3.numpy(), vals, rtol=0.15, atol=0.05)

    t_e5m2 = nn.Tensor(vals, dtype=inx.float8_e5m2)
    assert t_e5m2.nbytes == 6
    np.testing.assert_allclose(t_e5m2.numpy(), vals, rtol=0.25, atol=0.05)

    t_c64 = nn.Tensor(np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64), dtype=inx.complex64, requires_grad=True)
    np.testing.assert_allclose(t_c64.numpy(), np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64))

    # 4. Block & Per-Channel Quantization (NF4, INT4, INT8, FP8)
    weights = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    q_nf4 = nn.tensor(weights).quantize(inx.nf4, scheme="block", group_size=16)
    assert q_nf4.nbytes == 32  # 64 four-bit values occupy 32 bytes.
    assert q_nf4.quant_spec is not None and q_nf4.quant_spec.scheme == "block"
    restored_nf4 = q_nf4.dequantize().numpy()
    np.testing.assert_allclose(restored_nf4, weights, atol=0.31)

    q_i8 = nn.tensor(weights).quantize(inx.int8, scheme="per_channel", axis=0)
    assert q_i8.nbytes == 64
    np.testing.assert_allclose(q_i8.dequantize().numpy(), weights, atol=0.03)

    # 5. DLPack round-trip
    src_np = np.array([[1.25, -2.5], [3.75, 4.0]], dtype=np.float32)
    imported = nn.from_dlpack(src_np)
    exported = np.from_dlpack(imported)
    np.testing.assert_array_equal(exported, src_np)


# Single-world and multi-world batch access


def test_unified_channel_multi_world_and_tensor_batch_io() -> None:
    world_0 = [_UnityPrecisionComp(), _UnityPrecisionComp(), _UnityPrecisionComp()]
    world_1 = [_UnityPrecisionComp(), _UnityPrecisionComp(), _UnityPrecisionComp()]
    try:
        ch = Channel([world_0, world_1], "speed")
        assert ch.is_multi_world
        assert ch.leading_shape == (2, 3)

        # Read as `(W, E)` Tensor
        t_obs = ch.read(as_tensor=True)
        assert isinstance(t_obs, nn.Tensor)
        assert t_obs.shape == (2, 3) and t_obs.dtype == np.float32

        # Write `(W, E)` Tensor directly into multi-world Channel
        new_speeds = nn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        ch.write(new_speeds)
        assert [c.speed for c in world_0] == [1.0, 2.0, 3.0]
        assert [c.speed for c in world_1] == [4.0, 5.0, 6.0]

        # Partial masked update (`mask=`) across `(W * E)`
        mask = np.array([False, True, False, False, False, True])
        ch.write(nn.tensor([99.0, 99.0, 99.0, 99.0, 99.0, 88.0]), mask=mask)
        assert [c.speed for c in world_0] == [1.0, 99.0, 3.0]
        assert [c.speed for c in world_1] == [4.0, 5.0, 88.0]

        out_strided = np.full((3, 2), -99.0, dtype=np.float32).T
        assert ch.read(out=out_strided) is out_strided
        np.testing.assert_array_equal(out_strided, [[1.0, 99.0, 3.0], [4.0, 5.0, 88.0]])

        # Direct `batch_read(..., out=tensor)` into preallocated `nn.Tensor`
        out_tensor = nn.Tensor.zeros(3, dtype=np.float32)
        batch_read(world_0, "speed", out=out_tensor)
        np.testing.assert_allclose(out_tensor.numpy(), [1.0, 99.0, 3.0])
    finally:
        for c in (*world_0, *world_1):
            c._call_on_destroy()
