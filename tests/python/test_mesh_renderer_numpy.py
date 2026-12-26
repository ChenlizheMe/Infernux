"""Public NumPy mesh upload uses the existing native mesh contract."""

import json

import numpy as np
import pytest

from infernux.components.builtin.mesh_renderer import MeshRenderer
from infernux import vector3
from infernux.lib import _Infernux


def _section(vertices, faces, distances):
    normal = np.array([1., 0., 0.])
    basis = np.eye(3)[:, 1:].copy()
    return _Infernux._split_indexed_mesh(vertices, faces, distances, normal, basis)


@pytest.mark.parametrize("dtype,width", [(np.float32, 8), (np.float64, 3)])
@pytest.mark.parametrize("count", [1, 23, 1024])
def test_position_center_span_preserves_precision_and_ignores_attributes(dtype, width, count):
    points = np.random.default_rng(19).uniform(-5, 17, (count, width)).astype(dtype)
    points[:, 3:] = np.nan
    for stream in (points, points[::-1]):
        center, span = _Infernux._position_center_span(stream)
        lo, hi = stream[:, :3].min(axis=0), stream[:, :3].max(axis=0)
        assert center.dtype == span.dtype == dtype
        np.testing.assert_array_equal(center, (lo + hi) * .5)
        np.testing.assert_array_equal(span, hi - lo)


def test_position_center_span_invalid_stream():
    for shape in ((0, 3), (3,), (3, 2)):
        with pytest.raises(ValueError, match="XYZ"):
            _Infernux._position_center_span(np.zeros(shape))
    with pytest.raises(ValueError, match="finite"):
        _Infernux._position_center_span(np.array([[1., 0., 1.], [0., np.nan, 2.]]))
    with pytest.raises(ValueError, match="aligned"):
        _Infernux._position_center_span(np.ndarray((1, 3), np.float64, buffer=bytearray(25), offset=1))


@pytest.mark.parametrize("count", [0, 1, 31, 512])
def test_indexed_face_terms_preserve_order_and_reference_origin(count):
    rng = np.random.default_rng(713)
    v = rng.uniform(-10, 10, (2048, 8)).astype(np.float32)
    faces = rng.integers(1, len(v), (count, 4), dtype=np.int32)
    if count > 1:
        faces[1, 1] = faces[1, 0]
    a, b, c = v[faces[:, :3], :3].transpose(1, 0, 2)
    vectors = np.cross(b - a, c - a)
    lengths = np.sqrt((vectors * vectors).sum(axis=1))
    for surface_only in (False, True):
        area, offsets, cross = _Infernux._indexed_triangle_terms(v, faces, surface_only)
        np.testing.assert_array_equal(area, lengths)
        n = 0 if surface_only else count
        np.testing.assert_array_equal(offsets, a[:n] - a[:1])
        np.testing.assert_array_equal(cross, vectors[:n])


def test_indexed_face_terms_validate_streams_before_access():
    v = np.zeros((3, 8), np.float32)
    faces = np.array([[0, 1, 2, 11]], dtype=np.int32)
    terms = _Infernux._indexed_triangle_terms
    with pytest.raises(ValueError):
        terms(v[:, :3], faces, False)
    with pytest.raises(ValueError):
        terms(v, faces[:, :3], True)
    for index in (-1, len(v)):
        faces[0, 1] = index
        with pytest.raises(IndexError):
            terms(v, faces, True)


def test_indexed_split_preserves_hard_edges_and_closes_both_sides():
    # Each triangle has its own vertex stream. Three cut segments have to
    # meet despite their separate corner normals, UVs and material indices.
    points = np.array([[-1, 0, 0], [1, 0, 0], [1, 2, 0], [1, 0, 2]], np.float32)
    v = np.zeros((12, 8), np.float32)
    v[:, :3] = points[[0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2]]
    v[:, 3:6] = np.eye(3)[np.arange(12) // 3 % 3]
    v[:, 6] = np.repeat(np.arange(4), 3)
    faces = np.column_stack((np.arange(12).reshape(4, 3), np.arange(4))).astype(np.int32)
    left, right = _section(v, faces, v[:, 0].astype(float))
    for (vertices, triangles), sign, expected in ((left, 1, 6), (right, -1, 10)):
        assert triangles.shape == (expected, 4)
        assert set(triangles[:-3, 3]) == set(range(3 if sign == 1 else 4))
        assert np.all(vertices[:, 0] * sign <= 0)
        cap = vertices[triangles[-3:, :3]]
        assert (cap[:, :, 0] == 0).all() and (cap[:, :, 3] == sign).all()
        area = np.cross(cap[:, 1, :3] - cap[:, 0, :3], cap[:, 2, :3] - cap[:, 0, :3])
        assert (area[:, 0] * sign > 0).all()
        rim = vertices[triangles[:-3, :3]]
        assert set(rim[:, :, 6][rim[:, :, 0] == 0]) == {0, 1, 2}


@pytest.mark.parametrize("direction,offset", [
    ((1., 0., 0.), 0.), ((0., -1., 0.), -.4), ((0., 0., 1.), .5),
    ((1., 1., 1.), 0.), ((-1., .2, .3), .1), ((.1, .2, 1.), 24.),
])
def test_projected_split_preserves_explicit_corner_offset_and_cap_uvs(direction, offset):
    v = np.zeros((4, 8), np.float32)
    v[:, :3] = [[-1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 2.]]
    faces = np.array([[0, 1, 2, 1], [0, 2, 3, 2], [0, 3, 1, 3], [1, 3, 2, 4]], np.int32)
    n = np.array(direction) / np.linalg.norm(direction)
    heights = v[:, :3] @ n
    saved = heights.copy()
    u = np.cross(np.eye(3)[abs(n).argmin()], n)
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(n, u)))
    d = heights - offset
    if abs(d).min() < 1.e-6:
        d = heights - (offset + 3.e-6)
    expected = _Infernux._split_indexed_mesh(v, faces, d, n, basis)
    result = _Infernux._split_projected_mesh(v, faces, heights, n, offset, 1.e-6)
    np.testing.assert_array_equal(heights, saved)
    assert result is not None and len(result) == len(expected)
    for (vertices, indices), (ref_v, ref_i) in zip(result, expected):
        np.testing.assert_array_equal(vertices, ref_v)
        np.testing.assert_array_equal(indices, ref_i)


def test_projected_split_validates_plane_and_vertex_stream():
    v = np.zeros((3, 8), np.float32)
    faces = np.array([[0, 1, 2, 8]], np.int32)
    normal = np.array([0., 1., 0.])
    for heights, n, offset, tolerance in [
        (np.zeros(2), normal, 0., 0.), (np.zeros(3), normal * 0., 0., 0.),
        (np.zeros(3), normal, np.inf, 0.), (np.zeros(3), normal, 0., -1.),
        (np.array([0., np.nan, 1.]), normal, 0., 0.),
    ]:
        with pytest.raises(ValueError):
            _Infernux._split_projected_mesh(v, faces, heights, n, offset, tolerance)


def test_indexed_split_open_faces_missed_plane_and_invalid_indices():
    v = np.zeros((3, 8), np.float32)
    v[:, :3] = [[-1, 0, 0], [1, 1, 0], [1, -1, 0]]
    faces = np.array([[0, 1, 2, 8]], dtype=np.int32)
    assert _section(v, faces, np.ones(3)) == ()
    a, b = _section(v, faces, v[:, 0].astype(float))
    assert a[1][:, 3].tolist() == [8] and b[1][:, 3].tolist() == [8, 8]
    with pytest.raises(ValueError):
        _section(v, faces, np.ones(4))
    for index in (-1, 3):
        faces[0, 1] = index
        with pytest.raises(IndexError):
            _section(v, faces, np.ones(3))


def test_concave_mesh_split_ear_clips_and_closes_both_halves():
    # Extruded L-prism whose 6-vertex section centroid (1, 1) sits directly on
    # the reflex corner, forcing concave ear clipping rather than a star fan.
    ring = np.array([[0., 0.], [2., 0.], [2., 1.], [1., 1.], [1., 2.], [0., 2.]], dtype=np.float32)
    v = np.zeros((12, 8), dtype=np.float32)
    v[:6, 0], v[6:, 0] = -1.0, 1.0
    v[:6, 1:3] = v[6:, 1:3] = ring
    v[:, 3] = 1.0
    tris = [
        [0, 3, 1, 5], [1, 3, 2, 5], [0, 4, 3, 5], [0, 5, 4, 5],
        [6, 7, 9, 5], [7, 8, 9, 5], [6, 9, 10, 5], [6, 10, 11, 5],
    ]
    for i in range(6):
        j = (i + 1) % 6
        tris.append([i, j, 6 + j, 5])
        tris.append([i, 6 + j, 6 + i, 5])
    faces = np.asarray(tris, dtype=np.int32)

    normal = np.array([1., 0., 0.], dtype=np.float64)
    u = np.cross(np.eye(3)[np.abs(normal).argmin()], normal)
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    heights = v[:, :3].astype(np.float64) @ normal
    indexed = _Infernux._split_indexed_mesh(v, faces, heights, normal, basis)
    projected = _Infernux._split_projected_mesh(v, faces, heights, normal, 0.0, 1.e-6)
    assert indexed is not None and projected is not None
    assert len(indexed) == len(projected) == 2

    for (pv, pf), (iv, ifaces), sign in zip(projected, indexed, (1.0, -1.0)):
        np.testing.assert_array_equal(pv, iv)
        np.testing.assert_array_equal(pf, ifaces)
        assert np.all(pv[:, 0] * sign <= 1.e-6)
        cap_tris = pv[pf[:, :3]]
        on_plane = np.all(np.abs(cap_tris[:, :, 0]) <= 1.e-6, axis=1)
        assert int(on_plane.sum()) == 10
        cap = cap_tris[on_plane]
        np.testing.assert_allclose(cap[:, :, 3], sign, atol=1.e-6)
        cross = np.cross(cap[:, 1, :3] - cap[:, 0, :3], cap[:, 2, :3] - cap[:, 0, :3])
        assert np.all(cross[:, 0] * sign > 0.0)
        assert float(0.5 * np.abs(cross[:, 0]).sum()) == pytest.approx(3.0, abs=1.e-5)

    # Recursive oblique re-cut through the ear-clipped concave cap must also stay native.
    left_v, left_f = projected[0]
    diag = np.array([0., 1., 1.], dtype=np.float64) / np.sqrt(2.0)
    recut = _Infernux._split_projected_mesh(left_v, left_f, left_v[:, :3].astype(np.float64) @ diag, diag, 1.5 / np.sqrt(2.0), 1.e-6)
    assert recut is not None and len(recut) == 2

    # Parallel batch split and fragment OBB fitting must match single-mesh results.
    batch = _Infernux._split_projected_mesh_batch([
        (v, faces, heights, normal, 0.0, 1.e-6),
        (v, faces, None, normal, 0.0, 1.e-6),
        (left_v, left_f, None, diag, 1.5 / np.sqrt(2.0), 1.e-6),
        (left_v, left_f, None, normal, 5.0, 1.e-6),
    ])
    assert len(batch) == 4 and batch[3] == ()
    for b_idx in (0, 1):
        for (bv, bf), (pv, pf) in zip(batch[b_idx], projected):
            np.testing.assert_array_equal(bv, pv)
            np.testing.assert_array_equal(bf, pf)
    fit_v = left_v.copy()
    area, volume, center, size, rot = _Infernux._fit_fragment_skin(fit_v, left_f, False, True)
    assert area > 0.0 and volume == pytest.approx(3.0, abs=1.e-4)
    assert len(center) == 3 and len(size) == 3 and (rot is None or len(rot) == 4)


@pytest.mark.parametrize("type_name", ["MeshRenderer", "SpriteRenderer", "LineRenderer", "SkinnedMeshRenderer"])
def test_renderer_clone_keeps_fresh_identity_and_source_references(scene, type_name):
    from infernux.engine.component_restore import clone_game_object_transactionally

    source = scene.create_game_object("Renderer source")
    original = source.add_component(type_name)
    original_id = original.component_id
    original.enabled = False
    copied = clone_game_object_transactionally(scene, source)
    clone = copied.get_component(type_name)
    assert clone.component_id != original_id
    assert clone.game_object.id == copied.id
    assert original.component_id == original_id
    assert original.game_object.id == source.id
    assert not clone.enabled
    clone.enabled = True
    assert not original.enabled
    scene._remove_game_object_immediately(copied)
    assert original.is_valid
    original.enabled = True
    assert source.get_component(type_name).enabled


def test_renderer_parameters_layer_over_shared_material_without_mutation(scene):
    first = scene.create_game_object("parameter override A").add_component("MeshRenderer")
    second = scene.create_game_object("parameter override B").add_component("MeshRenderer")
    shared = first.get_effective_material()
    assert shared is second.get_effective_material()
    original = tuple(shared.get_color("base_color"))

    first.set_parameter("base_color", (0.8, 0.2, 0.1, 1.0), persistent=True)
    first.set_parameter("metallic", 0.4, persistent=True)
    first.set_parameter("base_color", (0.1, 0.7, 0.2, 1.0))

    assert first.get_parameter("base_color") == pytest.approx((0.1, 0.7, 0.2, 1.0))
    assert first.get_parameter("base_color", persistent_only=True) == pytest.approx((0.8, 0.2, 0.1, 1.0))
    assert first.get_parameter("metallic") == pytest.approx(0.4)
    assert tuple(shared.get_color("base_color")) == original
    assert tuple(second.get_effective_material().get_color("base_color")) == original

    document = json.loads(first._require_cpp_component().serialize())
    assert document["parameterOverrides"][0]["base_color"]["type"] == 7
    assert document["parameterOverrides"][0]["base_color"]["value"] == pytest.approx([0.8, 0.2, 0.1, 1.0])
    assert document["parameterOverrides"][0]["metallic"]["value"] == pytest.approx(0.4)

    assert first.remove_parameter("base_color") is True
    assert first.get_parameter("base_color") == pytest.approx((0.8, 0.2, 0.1, 1.0))
    assert first.remove_parameter("base_color") is False
    first.clear_parameters(persistent=True)
    assert first.get_parameter("base_color") is None
    assert first.get_parameter("metallic") is None

    restored_object = scene.create_game_object("restored parameter override")
    restored = restored_object.add_component("MeshRenderer")
    document["component_id"] = restored.component_id
    assert restored.deserialize_document(document) is True
    restored = restored_object.get_component("MeshRenderer")
    assert restored.get_parameter("base_color") == pytest.approx((0.8, 0.2, 0.1, 1.0))
    assert restored.get_parameter("metallic") == pytest.approx(0.4)


def test_renderer_parameter_slots_clone_and_field_removal_are_isolated(scene):
    source_object = scene.create_game_object("two-slot renderer parameters")
    renderer = source_object.add_component("MeshRenderer")
    renderer.set_material_slot_count(2)
    renderer.set_parameter("base_color", (0.8, 0.1, 0.1, 1.0), material_slot=0, persistent=True)
    renderer.set_parameter("base_color", (0.1, 0.8, 0.1, 1.0), material_slot=1, persistent=True)
    renderer.set_parameter("metallic", 0.75, material_slot=1)

    document = json.loads(renderer._require_cpp_component().serialize())
    assert len(document["parameterOverrides"]) == 2
    assert document["parameterOverrides"][0]["base_color"]["value"] == pytest.approx([0.8, 0.1, 0.1, 1.0])
    assert document["parameterOverrides"][1]["base_color"]["value"] == pytest.approx([0.1, 0.8, 0.1, 1.0])
    assert "metallic" not in document["parameterOverrides"][1]

    clone_object, _ = scene._clone_game_object(source_object)
    clone = clone_object.get_component("MeshRenderer")
    assert clone.get_parameter("base_color", material_slot=0) == pytest.approx((0.8, 0.1, 0.1, 1.0))
    assert clone.get_parameter("base_color", material_slot=1) == pytest.approx((0.1, 0.8, 0.1, 1.0))
    assert clone.get_parameter("metallic", material_slot=1) is None

    assert renderer.remove_parameter("base_color", material_slot=0, persistent=True)
    assert renderer.get_parameter("base_color", material_slot=0) is None
    assert renderer.get_parameter("base_color", material_slot=1) == pytest.approx((0.1, 0.8, 0.1, 1.0))
    assert renderer.get_parameter("metallic", material_slot=1) == pytest.approx(0.75)
    renderer.clear_parameters(material_slot=1, persistent=True)
    assert renderer.get_parameter("base_color", material_slot=1) is None
    assert renderer.get_parameter("metallic", material_slot=1) == pytest.approx(0.75)

    with pytest.raises((IndexError, ValueError), match="material slot"):
        renderer.set_parameter("metallic", 0.5, material_slot=2)


def test_runtime_parameter_owners_do_not_erase_each_other(scene):
    renderer = scene.create_game_object("owned runtime renderer parameters").add_component("MeshRenderer")
    renderer.set_parameter("metallic", 0.25, owner="animation")
    renderer.set_parameter("metallic", 0.75, owner="gameplay")
    renderer.set_parameter("smoothness", 0.4, owner="animation")

    assert renderer.get_parameter("metallic") == pytest.approx(0.75)
    assert renderer.get_parameter("metallic", owner="animation") == pytest.approx(0.25)
    assert renderer.remove_parameter("metallic", owner="gameplay")
    assert renderer.get_parameter("metallic") == pytest.approx(0.25)

    renderer.clear_parameters(owner="animation")
    assert renderer.get_parameter("metallic") is None
    assert renderer.get_parameter("smoothness") is None


def test_renderer_texture_parameter_uses_asset_guid_boundary(scene):
    renderer = scene.create_game_object("renderer texture boundary").add_component("MeshRenderer")
    material = renderer.get_effective_material().clone()
    material.set_texture_guid("albedo_map", "white")
    renderer.set_material(material)
    renderer.set_parameter("albedo_map", "white")
    assert renderer.get_parameter("albedo_map") == "white"
    with pytest.raises(ValueError, match="texture GUID does not exist"):
        renderer.set_parameter("albedo_map", "missing-texture-guid")

    document = json.loads(renderer._require_cpp_component().serialize())
    document["parameterOverrides"] = [{"albedo_map": {"type": 0, "value": 1.0}}]
    restored = scene.create_game_object("invalid renderer document").add_component("MeshRenderer")
    document["component_id"] = restored.component_id
    assert restored.deserialize_document(document) is False


def test_numpy_mesh_upload_copies_and_replaces_native_storage(scene):
    go = scene.create_game_object("numpy mesh")
    native = go.add_component("MeshRenderer")
    renderer = MeshRenderer._get_or_create_wrapper(native, go)
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    uvs = np.zeros((3, 2), dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices, "triangle")
    assert renderer.vertex_count == renderer.index_count == 3
    np.testing.assert_array_equal(renderer.get_positions(), positions)
    positions[1, 0] = 2
    assert renderer.get_positions()[1][0] == 1
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    assert renderer.get_positions()[1][0] == 2
    with pytest.raises(ValueError, match="positions must have shape"):
        renderer.set_inline_mesh_data(positions.ravel(), normals, uvs, indices)


def test_inline_mesh_exposes_canonical_interleaved_vertex_storage(scene):
    renderer = scene.create_game_object("resident mesh source").add_component("MeshRenderer")
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    renderer.set_inline_mesh_data(positions, normals, uvs, np.array([0, 1, 2], dtype=np.uint32))
    words = renderer._require_cpp_component().get_vertex_buffer_data()
    assert words.shape == (3, 25)
    np.testing.assert_array_equal(words[:, 0:3], positions)
    np.testing.assert_array_equal(words[:, 3:6], normals)
    np.testing.assert_array_equal(words[:, 13:15], uvs)
    tangents = np.asarray(renderer.get_tangents())
    np.testing.assert_allclose(tangents[:, :3], [[1, 0, 0]] * 3, atol=1e-6)
    np.testing.assert_array_equal(tangents[:, 3], 1)


def test_vertex_buffer_capacity_is_explicit_and_cannot_shrink_below_mesh(scene):
    renderer = scene.create_game_object("resident mesh capacity").add_component("MeshRenderer")
    renderer.set_inline_mesh_data(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1)),
        np.zeros((3, 2), dtype=np.float32),
        np.array([0, 1, 2], dtype=np.uint32),
    )
    with pytest.raises(ValueError, match="smaller than vertex_count"):
        renderer.create_vertex_buffer(capacity=2)
    with pytest.raises(TypeError, match="must be an integer"):
        renderer.create_vertex_buffer(capacity=3.5)


def test_native_normal_generation_is_area_weighted_and_manual_normals_are_preserved(scene):
    renderer = scene.create_game_object("generated normals").add_component("MeshRenderer")
    positions = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 2], [10, 0, 0]], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 3, 1], dtype=np.uint32)
    uvs = np.zeros((len(positions), 2), dtype=np.float32)
    renderer.set_inline_mesh_data(positions, None, uvs, indices)
    shared = np.array([0, 4, 2]) / np.sqrt(20)
    np.testing.assert_allclose(renderer.get_normals(), [shared, shared, [0, 0, 1], [0, 1, 0], [0, 0, 0]], atol=1e-6)
    manual = np.tile([1, 0, 0], (len(positions), 1)).astype(np.float32)
    renderer.set_inline_mesh_data(positions, manual, uvs, indices)
    np.testing.assert_array_equal(renderer.get_normals(), manual)


def test_native_tangent_generation_and_manual_override(scene):
    renderer = scene.create_game_object("generated tangents").add_component("MeshRenderer")
    positions = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.tile([0, 0, 1], (3, 1)).astype(np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    np.testing.assert_allclose(renderer.get_tangents(), [[1, 0, 0, 1]] * 3, atol=1e-6)

    manual = np.tile([0, 1, 0, -1], (3, 1)).astype(np.float32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices, tangents=manual)
    np.testing.assert_array_equal(renderer.get_tangents(), manual)

    positions[2] = [0, 1, 1]
    renderer.set_inline_mesh_data(positions, None, uvs, indices, tangents=manual)
    renderer.recalculate_tangents()
    rebuilt = np.asarray(renderer.get_tangents())
    generated_normals = np.asarray(renderer.get_normals())
    np.testing.assert_allclose(np.linalg.norm(rebuilt[:, :3], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.sum(rebuilt[:, :3] * generated_normals, axis=1), 0, atol=1e-6)


def test_tangent_generation_normalizes_authored_normals_for_frame_projection(scene):
    renderer = scene.create_game_object("non-unit normals").add_component("MeshRenderer")
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    # Imported/procedural callers are allowed to provide a scaled normal. The
    # authored value remains intact, while the derived tangent frame must be
    # orthogonal to its normalized direction.
    normals = np.tile([0, 0, 4], (3, 1)).astype(np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    tangents = np.asarray(renderer.get_tangents(), dtype=np.float32)
    np.testing.assert_allclose(np.linalg.norm(tangents[:, :3], axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        tangents[
            :,
            :3,
        ]
        @ np.array([0, 0, 1], dtype=np.float32),
        0.0,
        atol=1e-6,
    )


def test_generated_normals_preserve_split_vertices_and_degenerate_faces(scene):
    renderer = scene.create_game_object("split normals").add_component("MeshRenderer")
    positions = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0], [2, 0, 0]], dtype=np.float32
    )
    uvs = np.zeros((len(positions), 2), dtype=np.float32)
    indices = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, None, uvs, indices)
    expected = [[0, 0, 1]] * 3 + [[0, 1, 0]] * 3 + [[0, 0, 0]]
    np.testing.assert_array_equal(renderer.get_normals(), expected)
    with pytest.raises(ValueError, match="triangles"):
        renderer.set_inline_mesh_data(positions, None, uvs, indices[:2])
    np.testing.assert_array_equal(renderer.get_normals(), expected)
    renderer.set_inline_mesh_data(positions[:0], None, uvs[:0], indices[:0])
    assert renderer.vertex_count == renderer.index_count == 0
    assert renderer.get_normals() == []


def test_inline_geometry_generation_and_world_bounds_are_authoritative(scene):
    from infernux.lib import Vector3

    go = scene.create_game_object("versioned bounds")
    renderer = go.add_component("MeshRenderer")
    positions = np.array([[-2, -1, -3], [4, 5, 6], [1, 2, -2]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    initial_version = renderer.inline_mesh_version

    renderer.set_inline_mesh_data(positions, None, uvs, indices)
    assert renderer.inline_mesh_version == initial_version + 1
    renderer.recalculate_normals()
    assert renderer.inline_mesh_version == initial_version + 2
    renderer.recalculate_tangents()
    assert renderer.inline_mesh_version == initial_version + 3
    renderer.recalculate_bounds()
    assert renderer.inline_mesh_version == initial_version + 3

    go.transform.position = Vector3(10, 20, 30)
    go.transform.local_scale = Vector3(2, 3, 4)
    np.testing.assert_allclose(renderer._require_cpp_component().get_world_bounds(), [6, 17, 18, 18, 35, 54], atol=1e-6)

    with pytest.raises(ValueError, match="outside positions"):
        renderer.set_inline_mesh_data(positions, None, uvs, np.array([0, 1, 7], dtype=np.uint32))
    assert renderer.inline_mesh_version == initial_version + 3


@pytest.mark.parametrize("raw_native", [False, True])
def test_visual_mesh_update_requires_explicit_collision_recook(scene, raw_native):
    from infernux.lib import MeshCollider as NativeMeshCollider, Physics, Vector3

    NativeMeshCollider.clear_cooking_cache()
    go = scene.create_game_object("deforming surface")
    renderer = go.add_component("MeshRenderer")
    if raw_native:
        renderer = renderer._require_cpp_component()
    positions = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32)
    normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uvs = np.zeros((4, 2), dtype=np.float32)
    indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider = go.add_component("MeshCollider")
    if raw_native:
        collider = collider._require_cpp_component()
    Physics.sync_transforms()
    before = NativeMeshCollider.get_cooking_cache_stats()["async_submissions"]
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(0)

    for height in (0.5, 1.0, 2.0):
        positions[:, 1] = height
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        Physics.sync_transforms()
        assert NativeMeshCollider.get_cooking_cache_stats()["async_submissions"] == before
        assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(0)
    collider.recook()
    Physics.sync_transforms()
    assert NativeMeshCollider.get_cooking_cache_stats()["async_submissions"] == before + 1
    assert collider.shape_error == ""
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(2)


@pytest.mark.parametrize("supersede", [False, True])
def test_recook_uses_requested_geometry_while_visual_mesh_keeps_changing(scene, supersede):
    from infernux.lib import GameObject, MeshCollider as NativeMeshCollider, Physics, Vector3

    NativeMeshCollider.clear_cooking_cache()
    go = scene.create_game_object("cooking snapshot")
    renderer = go.add_component("MeshRenderer")
    positions = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32)
    normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uvs = np.zeros((4, 2), dtype=np.float32)
    indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider = go.add_component("MeshCollider")
    Physics.sync_transforms()
    positions[:, 1] = 1
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider.recook()
    assert collider.is_cooking
    requested_height = 1.0
    if supersede:
        requested_height = 1.25
        positions[:, 1] = requested_height
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        collider.recook()
    positions[:, 1] = 2
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    Physics.sync_transforms()
    assert not collider.is_cooking
    assert NativeMeshCollider.get_cooking_cache_stats()["async_submissions"] == 2 + int(supersede)
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(requested_height)
    clone = GameObject.instantiate(go)
    clone.transform.position = Vector3(5, 0, 0)
    Physics.sync_transforms()
    assert Physics.raycast(Vector3(5, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(requested_height)
    clone.get_component("MeshCollider").recook()
    Physics.sync_transforms()
    assert Physics.raycast(Vector3(5, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(2)
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(requested_height)
    # A collider-only edit must also use its chosen source, not the latest mesh.
    collider.center = Vector3(0, 0.5, 0)
    Physics.sync_transforms()
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(requested_height + 0.5)
    go.transform.local_scale = Vector3(1, 2, 1)
    Physics.sync_transforms()
    assert not collider.is_cooking
    assert Physics.raycast(Vector3(0, 6, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(
        (requested_height + 0.5) * 2
    )
    go.transform.local_scale = Vector3(1, 1, 1)
    Physics.sync_transforms()
    collider.recook()
    Physics.sync_transforms()
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(2.5)


@pytest.mark.parametrize("worker_failure,compound", [(False, True), (True, False)])
def test_failed_recook_preserves_complete_collision_and_can_be_replaced(scene, compound, worker_failure):
    from infernux.lib import Physics, Vector3

    go = scene.create_game_object("atomic collision replacement")
    renderer = go.add_component("MeshRenderer")
    positions = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32)
    normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uvs = np.zeros((4, 2), dtype=np.float32)
    indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider = go.add_component("MeshCollider")
    if compound:
        box = go.add_component("BoxCollider")
        box.size = Vector3(1, 1, 1)
        box.center = Vector3(5, 0, 0)
    Physics.sync_transforms()

    if worker_failure:
        renderer.set_inline_mesh_data(np.zeros_like(positions), normals, uvs, indices)
    else:
        renderer.set_inline_mesh_data(positions, normals, uvs, indices[:2])
    collider.recook()
    Physics.sync_transforms()
    assert collider.shape_error
    assert not collider.is_cooking
    hit = Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10)
    assert hit is not None, "A rejected mesh must not remove an existing compound child"
    assert hit.point.y == pytest.approx(0)

    positions[:, 1] = 2
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider.recook()
    Physics.sync_transforms()
    assert collider.shape_error == ""
    assert Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(2)
    if compound:
        assert Physics.raycast(Vector3(5, 5, 0), Vector3(0, -1, 0), 10).point.y == pytest.approx(0.5)


def test_destroyed_cooking_owner_cannot_publish_to_replacement(scene):
    from infernux.lib import MeshCollider as NativeMeshCollider, Physics, Vector3

    NativeMeshCollider.clear_cooking_cache()
    positions = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32)
    normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uvs = np.zeros((4, 2), dtype=np.float32)
    indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
    for height in range(4):
        go = scene.create_game_object("retired cooking owner")
        renderer = go.add_component("MeshRenderer")
        positions[:, 1] = -1
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        collider = go.add_component("MeshCollider")
        Physics.sync_transforms()
        positions[:, 1] = height
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        collider.recook()
        assert collider.is_cooking
        scene.destroy_game_object(go)
    replacement = scene.create_game_object("new collision owner")
    renderer = replacement.add_component("MeshRenderer")
    positions[:, 1] = 7
    renderer.set_inline_mesh_data(positions, normals, uvs, indices)
    collider = replacement.add_component("MeshCollider")
    Physics.sync_transforms()
    assert collider.shape_error == ""
    assert NativeMeshCollider.get_cooking_cache_stats()["pending"] == 0
    hit = Physics.raycast(Vector3(0, 10, 0), Vector3(0, -1, 0), 20)
    assert hit is not None
    assert hit.point.y == pytest.approx(7)


def test_runtime_mesh_from_data_batch_and_destroy_batch_preserve_exact_geometry(scene):
    from types import MappingProxyType

    from infernux.core.mesh import Mesh

    specs = []
    singles = []
    for index in range(6):
        offset = float(index) * 2.5
        positions = np.array(
            [
                [offset, 0.0, 0.0],
                [offset + 1.0, 0.0, 0.0],
                [offset + 1.0, 1.0, 0.0],
                [offset, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        submeshes = [
            {"index_start": 0, "index_count": 3, "material_slot": 0, "name": "Lower"},
            {"index_start": 3, "index_count": 3, "material_slot": 1, "name": "Upper"},
        ]
        slots = ("Stone", "Trim")
        name = f"BatchChip_{index}"
        specs.append(
            {
                "positions": positions,
                "indices": indices,
                "uvs": uvs,
                "submeshes": submeshes,
                "material_slots": slots,
                "name": name,
            }
        )
        singles.append(
            Mesh.from_data(
                positions,
                indices,
                uvs=uvs,
                submeshes=submeshes,
                material_slots=slots,
                name=name,
            )
        )

    batched = Mesh.from_data_batch([MappingProxyType(specs[0]), *specs[1:]])
    assert len(batched) == len(singles) == 6
    assert len({m.guid for m in batched}) == 6

    for single, batch_mesh in zip(singles, batched):
        assert batch_mesh.name == single.name
        assert batch_mesh.vertex_count == single.vertex_count == 4
        assert batch_mesh.index_count == single.index_count == 6
        assert batch_mesh.submesh_count == single.submesh_count == 2
        assert batch_mesh.material_slots == single.material_slots == ("Stone", "Trim")
        assert batch_mesh.bounds == pytest.approx(single.bounds)
        s_vb = single.vertex_buffer
        b_vb = batch_mesh.vertex_buffer
        for stream in ("positions", "normals", "tangents", "uvs"):
            np.testing.assert_allclose(b_vb[stream], s_vb[stream], atol=1e-6)
        np.testing.assert_array_equal(batch_mesh.index_buffer, single.index_buffer)

    updated_pos = np.array([[10.0, 2.0, -1.0], [11.0, 3.0, -1.0]], dtype=np.float32)
    batched[0].update_vertices(1, positions=updated_pos)
    np.testing.assert_allclose(batched[0].vertex_buffer["positions"][1:3], updated_pos, atol=1e-6)

    batch_guids = [m.guid for m in batched]
    Mesh.destroy_batch(batched)
    Mesh.destroy_batch(singles)
    for guid in batch_guids:
        assert Mesh.load_guid(guid) is None



def test_mesh_renderer_assign_batch_binds_meshes_and_material_groups(scene):
    from infernux.components.builtin.mesh_renderer import MeshRenderer
    from infernux.core.mesh import Mesh

    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    meshes = Mesh.from_data_batch(
        [
            {"positions": positions, "indices": indices, "name": "AssignBatchA"},
            {
                "positions": positions * 2.0,
                "indices": indices,
                "submeshes": [
                    {"index_start": 0, "index_count": 3, "material_slot": 0},
                    {"index_start": 3, "index_count": 3, "material_slot": 1},
                ],
                "material_slots": ("slot_0", "slot_1"),
                "name": "AssignBatchB",
            },
        ]
    )
    try:
        r0 = scene.create_game_object("assign_batch_0").add_component("MeshRenderer")
        r1 = scene.create_game_object("assign_batch_1").add_component("MeshRenderer")
        r2 = scene.create_game_object("assign_batch_2").add_component("MeshRenderer")

        mat_a = r0.get_effective_material().clone()
        mat_b = r0.get_effective_material().clone()
        mat_a.set_color("base_color", 0.9, 0.1, 0.1, 1.0)
        mat_b.set_color("base_color", 0.1, 0.9, 0.2, 1.0)

        MeshRenderer.assign_batch(
            [r0, r1, r2],
            [meshes[0].guid, meshes[1].guid, ""],
            [[mat_a], [mat_b.native, mat_a]],
            np.array([0, 1, 0], dtype=np.int32),
        )

        assert r0.mesh_asset_guid == meshes[0].guid
        assert r1.mesh_asset_guid == meshes[1].guid
        assert r2.mesh_asset_guid == ""
        assert r0.material_count == 1
        assert r1.material_count == 2
        assert tuple(r0.get_material(0).get_color("base_color")) == pytest.approx((0.9, 0.1, 0.1, 1.0))
        assert tuple(r1.get_material(0).get_color("base_color")) == pytest.approx((0.1, 0.9, 0.2, 1.0))
        assert tuple(r1.get_material(1).get_color("base_color")) == pytest.approx((0.9, 0.1, 0.1, 1.0))
    finally:
        Mesh.destroy_batch(meshes)


def test_mesh_from_data_batch_interleaved_and_assign_batch_game_objects(scene):
    from infernux.components.builtin.mesh_renderer import MeshRenderer
    from infernux.core.mesh import Mesh

    interleaved = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    reference = Mesh.from_data(
        np.ascontiguousarray(interleaved[:, :3]),
        indices,
        normals=np.ascontiguousarray(interleaved[:, 3:6]),
        uvs=np.ascontiguousarray(interleaved[:, 6:8]),
        submeshes=[
            {"index_start": 0, "index_count": 3, "material_slot": 0},
            {"index_start": 3, "index_count": 3, "material_slot": 1},
        ],
        material_slots=("FaceA", "FaceB"),
        name="ReferenceInterleaved",
    )
    meshes = Mesh.from_data_batch(
        [
            {
                "interleaved_vertices": interleaved,
                "indices": indices,
                "submeshes": [(0, 3, 0), (3, 3, 1)],
                "material_slots": ("FaceA", "FaceB"),
                "name": "InterleavedBatchMesh",
            },
            {
                "positions": interleaved[:, :3],
                "normals": interleaved[:, 3:6],
                "uvs": interleaved[:, 6:8],
                "indices": indices,
                "submeshes": [(0, 3, 0), (3, 3, 1)],
                "material_slots": ("FaceA", "FaceB"),
                "name": "StridedViewBatchMesh",
            },
        ]
    )
    try:
        ref_vb = reference.vertex_buffer
        for mesh in meshes:
            assert mesh.submesh_count == 2
            assert mesh.material_slots == ("FaceA", "FaceB")
            assert mesh.bounds == pytest.approx(reference.bounds)
            vb = mesh.vertex_buffer
            for stream in ("positions", "normals", "tangents", "uvs"):
                np.testing.assert_allclose(vb[stream], ref_vb[stream], atol=1e-6)
            np.testing.assert_array_equal(mesh.index_buffer, reference.index_buffer)

        go_with_mr = scene.create_game_object("assign_batch_go_existing")
        existing_mr = go_with_mr.add_component("MeshRenderer")
        go_without_mr = scene.create_game_object("assign_batch_go_added")

        mat_a = existing_mr.get_effective_material().clone()
        mat_b = existing_mr.get_effective_material().clone()
        mat_a.set_color("base_color", 0.8, 0.2, 0.1, 1.0)
        mat_b.set_color("base_color", 0.2, 0.7, 0.4, 1.0)

        MeshRenderer.assign_batch(
            [go_with_mr, go_without_mr],
            [meshes[0], meshes[1].guid],
            [[mat_a.native, mat_b.native]],
            np.array([0, 0], dtype=np.int32),
        )

        added_mr = go_without_mr.get_component("MeshRenderer")
        assert added_mr is not None
        assert existing_mr.mesh_asset_guid == meshes[0].guid
        assert added_mr.mesh_asset_guid == meshes[1].guid
        assert existing_mr.material_count == 2
        assert added_mr.material_count == 2
        assert tuple(added_mr.get_material(0).get_color("base_color")) == pytest.approx((0.8, 0.2, 0.1, 1.0))
        assert tuple(added_mr.get_material(1).get_color("base_color")) == pytest.approx((0.2, 0.7, 0.4, 1.0))
    finally:
        reference.destroy()
        Mesh.destroy_batch(meshes)
