"""Execute native contact-solver decisions with their production Slang helpers."""

from pathlib import Path
import shutil

import numpy as np
import pytest


_AVBD_HISTORY_WORDS_PER_CONTACT = 38


class _NativeContactContracts:
    """Run production structured-buffer helpers without a Python scalar ABI wrapper."""

    def __init__(self, tmp_path, engine):
        self.directory = tmp_path / "Assets/Kernels"
        self.directory.mkdir(parents=True)
        source = Path(__file__).resolve().parents[2] / "cpp/infernux/function/scene/physics/inxphygpu"
        self.libraries = []
        for path in source.glob("*.slang"):
            destination = self.directory / path.name
            shutil.copyfile(path, destination)
            self.libraries.append(("inxphygpu_" + path.stem, str(destination), path.read_text(encoding="utf-8")))
        self.host = engine._acquire_compute_host()
        self.buffers = []
        self.kernels = {}

    def close(self):
        self.kernels.clear()
        self.buffers.clear()
        self.host._release_lease()

    def buffer(self, values):
        values = np.asarray(values)
        result = self.host.create_buffer(values.nbytes // 4, "uint32")
        result.set_bytes(values.tobytes())
        self.buffers.append(result)
        return result

    @staticmethod
    def read(buffer, dtype=np.uint32):
        return np.frombuffer(buffer.get_bytes(buffer.byte_size), dtype=dtype).copy()

    def run(self, entry, source, buffers, *, groups=1, worlds=1, groups_z=1):
        from infernux.lib import _Infernux

        if entry not in self.kernels:
            path = self.directory / (entry + ".slang")
            path.write_text(source, encoding="utf-8")
            targets = {}
            for target in ("spirv", "wgsl"):
                portable = "#define INX_SHADER_TARGET_WGSL 1\n" if target == "wgsl" else ""
                compiled = _Infernux._compile_shader_program(
                    portable + source, str(path), entry + "_" + target,
                    libraries=self.libraries, targets=[target], entry_point=entry,
                )
                targets[target] = compiled["targets"][0]
            program = targets[self.host.shader_target]
            compiled_entry = program["entries"][0]
            slots = sorted(binding[1] for binding in compiled_entry["bindings"])
            resources = {resource["binding"]: resource for resource in program["resources"]}
            layout = [(slot, "uniform" if resources[slot]["type"] == 0 else
                       "read_only_storage" if resources[slot]["read_only"] else "storage") for slot in slots]
            kernel = self.host._create_kernel_from_compiler(
                compiled_entry["code"], layout, entry_point=compiled_entry["name"], target=self.host.shader_target,
            )
            self.kernels[entry] = kernel, slots
        kernel, slots = self.kernels[entry]
        kernel.dispatch([buffers[slot] for slot in slots], group_count_x=groups, group_count_y=worlds,
                        group_count_z=groups_z)
        kernel.wait()


def test_box_contact_reduces_octagon_to_four_ordered_witnesses(tmp_path, engine):
    """Two squares at 45 degrees clip to eight vertices, in either body order."""
    contracts = _NativeContactContracts(tmp_path, engine)
    source = """
#include "convex_sweep.slang"
#include "box_contacts.slang"
[[vk::binding(0, 0)]] RWStructuredBuffer<float4> output;
[shader("compute")]
[numthreads(1, 1, 1)]
void test_octagon(uint3 id : SV_DispatchThreadID)
{
    const CartesianFrame a = cartesianFrame(float3(0.0), float4(1, 0, 0, 0));
    const CartesianFrame b = cartesianFrame(float3(0, 0, .95), float4(.92387953, 0, 0, .38268343));
    const float3 size = float3(1, 1, .5);
    const BoxManifold patch = boxBoxContact(id.x == 0 ? a : b, size, id.x == 0 ? b : a, size, .0);
    const uint base = id.x * 5;
    output[base] = float4(patch.normal, float(patch.count));
    for (uint i = 0; i < min(patch.count, 4u); ++i)
        output[base + i + 1] = patch.points[i];
}
"""
    try:
        output = contracts.buffer(np.zeros((2, 5, 4), np.float32))
        contracts.run("test_octagon", source, {0: output}, groups=2)
        patches = contracts.read(output, np.float32).reshape(2, 5, 4)
        for patch, sign in zip(patches, (1, -1)):
            np.testing.assert_allclose(patch[0], (0, 0, sign, 4), atol=1e-6)
            points = patch[1:]
            np.testing.assert_allclose(points[:, 2], .475, atol=1e-6)
            np.testing.assert_allclose(points[:, 3], -.05, atol=1e-6)
            # Every retained point lies on the octagon. Consecutive edges
            # turn in one direction, independent of the starting corner.
            corners = np.sort(np.abs(points[:, :2]), axis=1)
            np.testing.assert_allclose(corners[:, 0], np.sqrt(2) - 1, atol=1e-6)
            np.testing.assert_allclose(corners[:, 1], 1, atol=1e-6)
            edges = np.roll(points[:, :2], -1, axis=0) - points[:, :2]
            following = np.roll(edges, -1, axis=0)
            turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
            assert np.all(turns > 0) or np.all(turns < 0)
    finally:
        contracts.close()


def test_ccd_sweeps_rounded_edges_and_recontact(tmp_path, engine):
    """Exercise the same casts used on both the initial sweep and the remainder of an impact step."""
    contracts = _NativeContactContracts(tmp_path, engine)
    # Relative target position, linear velocity, target half extents and
    # rounding, orientation (wxyz), spin. The final three rows rotate the source.
    rows = np.array([
        [(-.26389474, .1115855, .8013743, 0), (-.4730488, -9.371023, 19.174742, 0),
         (.25164896, .23507594, .2633498, .04), (1, 0, 0, 0), (0, 0, 0, 0)],
        [(-.25094295, .36921144, .47660977, 0), (.83613676, -8.5495, 10.459243, 0),
         (.34911945, .21068022, .25034732, .04), (-.81274933, -.3929975, .3762432, .20840468),
         (-1.3650818, -7.5208855, 4.3418975, 0)],
        [(0, 0, .52, 0), (0, 0, -4, 0), (.3, .3, .15, .04), (1, 0, 0, 0), (0, 0, 3, 0)],
        [(0, 0, .52, 0), (0, 0, 4, 0), (.3, .3, .15, .04), (1, 0, 0, 0), (0, 0, 3, 0)],
        [(0, 0, .50, 0), (0, 0, 4, 0), (.3, .3, .15, .04), (1, 0, 0, 0), (0, 0, 3, 0)],
        [(0, -.46, 0, 0), (0, .1, 0, 0), (45, .28, 35, .04), (1, 0, 0, 0), (0, 0, 4, 0)],
        [(8.973009, -.46800047, 7.5490847, 0), (9.728802, .1347541, -9.032687, 0),
         (45, .28, 35, .04), (.9997333, -.01745039, .01507339, .001248568),
         (-5.786696, -3.285904, -5.209922, 0)],
        # Contact starts inside the tolerance band with zero normal velocity.
        # The edge then turns back into the plane before the step finishes.
        [(-3.8770266, -.47280842, -3.4239562, 0), (-6.921627, .81631291, 9.9089565, 0),
         (45, .28, 35, .04), (.99928242, .0052278354, .0268654, -.026183920),
         (1.1483206, 7.1601048, -2.8353369, 0)],
    ], np.float32)
    source = """
#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float4> rows;
[[vk::binding(1, 0)]] RWStructuredBuffer<ShapeCastHit> hits;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> geometry;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> scratch;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> horizon;

[shader("compute")]
[numthreads(1, 1, 1)]
void test_contact_sweep(uint3 id : SV_DispatchThreadID)
{
    const uint i = id.x * 5;
    const float3 center = rows[i].xyz, linear = rows[i + 1].xyz, spin = rows[i + 4].xyz;
    const float4 rotation = rows[i + 3], unit = float4(1, 0, 0, 0);
    const float3 zero = float3(0.0);
    const uint4 identity = uint4(1, 2, NoIndex, NoIndex);
    const CollisionShape sphere = {float4(.37, 0, 0, 0), uint4(GeomSphere, 0, 0, 0)};
    const CollisionShape block = {float4(.24, .18, .26, .04), uint4(GeomBox, 0, 0, 0)};
    const CollisionShape target = {rows[i + 2], uint4(GeomBox, 0, 0, 0)};
    const float dt = .02;
    ShapeCastHit hit = {float4(0, 0, 0, dt), uint4(NoIndex), float4(0.0)};
    if (id.x == 0u)
    {
        const ConvexGeometry a = queryConvexGeometry(cartesianFrame(zero, unit), sphere);
        const ConvexGeometry b = queryConvexGeometry(cartesianFrame(center, rotation), target);
        hit.normalDistance.w *= length(linear);
        castConvexPair(a, b, normalize(linear), 1.0e-5, zero, 0u, identity, castWorkspace(0u),
                       geometry, scratch, horizon, hit);
        hit.normalDistance.w /= length(linear);
    }
    else
    {
        const bool rotateSource = id.x >= 5u;
        GeomModel model = {};
        model.rotation = unit;
        const CcdAngularTrajectory a = {zero, rotateSource ? rotation : unit, linear, rotateSource ? spin : zero,
                                        zero, rotateSource ? length(block.size.xyz) : .37};
        const CcdAngularTrajectory b = {center, rotateSource ? unit : rotation, zero, rotateSource ? zero : spin,
                                        zero, length(target.size.xyz)};
        castCcdAngularPair(a, model, rotateSource ? block : sphere, b, model, target, dt, identity, geometry, hit);
    }
    hits[id.x] = hit;
}
"""
    try:
        results = contracts.buffer(np.zeros((len(rows), 3, 4), np.float32))
        bindings = {0: contracts.buffer(rows), 1: results, 2: contracts.buffer(np.zeros(4, np.uint32)),
                    3: contracts.buffer(np.zeros((1360, 4), np.uint32)),
                    4: contracts.buffer(np.zeros(512, np.uint32))}
        contracts.run("test_contact_sweep", source, bindings, groups=len(rows))
        hits = contracts.read(results, np.float32).reshape(-1, 3, 4)
        assert np.all(hits[:, 2, 3] == 0), "unresolved CCD sweep"
        # A separating touch and an existing penetration are not new impacts.
        np.testing.assert_array_equal(hits[:, 1, 0].view(np.uint32) == 1, [1, 1, 0, 1, 0, 1, 1, 1])
        assert hits[0, 0, 3] == pytest.approx(.00891003, abs=1e-6)
        assert hits[1, 0, 3] == pytest.approx(.01423, abs=2e-5)
        assert hits[3, 0, 3] == hits[5, 0, 3] == 0
        assert hits[5, 2, 0] < -.18  # leading edge of the rotating face
        assert 0 < hits[6, 0, 3] < .002
        assert 0 < hits[7, 0, 3] < .002
        np.testing.assert_allclose(hits[5:, 0, 1], 1, atol=1e-4)
    finally:
        contracts.close()


def test_ccd_nearly_parallel_rounded_cores(tmp_path, engine):
    """A support plane and its witness must agree even on a very long face."""
    contracts = _NativeContactContracts(tmp_path, engine)
    # Source orientation, box position, relative velocity, both spins, and shape sizes.
    # Preserve float32 poses: these initial gaps are on the order of the cast skin.
    unit, zero, floor = (1, 0, 0, 0), (0, 0, 0, 0), (45, .28, 35, .04)
    rows = np.array([
        # Linear capsule moving down, initially just outside the skin.
        [(1, .00010888329, .000085931584, .00005382956), (.26230448, -.57761854, -.2226793, 0),
         (.7179178, -10.359235, 5.964322, 0), zero, zero, (.29759786, .04699863, 0, 0), floor],
        # Rounded boxes with an opening and a closing contact, respectively.
        [(1, .000052808246, .000022672964, .00007187983), (-6.585081, -.548428, -5.1434407, 0),
         (-2.2701867, 2.6740189, -2.1317585, 0), (.81322825, -.6317116, -4.6879334, 0),
         zero, (.1560656, .26838815, .27036914, .04), floor],
        [(1, .00008380391, .00006599368, .00006110504), (-12.10699, -.53992724, -9.4089785, 0),
         (8.114132, -.068071626, -1.4880834, 0), (10.213167, -.01962818, 2.4860504, 0),
         zero, (.29986414, .25987032, .21541272, .04), floor],
        # The capsule rolls away before swinging back into the floor.
        [(-.22025928, -.6937887, -.046949472, -.6840605), (-2.2258806, -.48466823, -1.9131516, 0),
         (11.645715, -5.9532194, -4.5724053, 0), (11.4128065, 10.785057, 17.917948, 0),
         zero, (.10240423, .42356023, 0, 0), floor],
        # Both edges turn. The closest point lies between the capsule ends.
        [(1, .00003834869, -.00009742664, .000011153195), (.09848444, -.47583258, -.22288759, 0),
         (5.519526, .8804268, -7.5998735, 0), (7.8303103, 15.796485, 17.01603, 0),
         (-11.960082, -7.22001, -5.2219753, 0), (.13910051, .41834536, 0, 0),
         (.45080757, .33668616, .14879279, .04)],
        # Both face projections overlap, but the rounded corner is clear.
        [unit, (.48, -.48, 0, 0), (.2, -.2, 0, 0), (0, 0, 1, 0),
         zero, (.2, .12, 0, 0), (.3, .3, .3, .04)],
        # A rotating capsule end reaches a moving box edge just short of its corner.
        [(1, -.00008547035, .0000021853034, -.000027568081), (-.20748214, -.3677915, .14558098, 0),
         (1.8752047, -2.6519458, 1.0097381, 0), (-.49505237, -10.986614, 1.1852182, 0),
         (9.084257, 3.0864449, -12.118524, 0), (.12721078, .17498046, 0, 0),
         (.16387805, .24056844, .32477826, 0)],
        # A flat capsule pivots onto +Z even though its centre and -Z
        # witness rise. Exercise both body orders, then let +Z overhang.
        [unit, (0, -.48, 0, 0), (0, 1, 0, 0), (45, 0, 0, 0),
         zero, (.2, .4, 0, 0), floor],
        [unit, (0, -.48, 0, 0), (0, 1, 0, 0), (45, 0, 0, 0),
         zero, (.2, .4, 0, 0), floor],
        [unit, (0, -.48, -.4, 0), (0, 1, 0, 0), (45, 0, 0, 0),
         zero, (.2, .4, 0, 0), (.3, .28, .12, .04)],
    ], np.float32)
    source = """
#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"
[[vk::binding(0, 0)]] StructuredBuffer<float4> rows;
[[vk::binding(1, 0)]] RWStructuredBuffer<ShapeCastHit> hits;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> geometry;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> scratch;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> horizon;

[shader("compute")]
[numthreads(1, 1, 1)]
void test_flat_cast(uint3 id : SV_DispatchThreadID)
{
    const uint i = id.x * 7;
    const float3 zero = float3(0.0);
    const uint4 identity = uint4(1, 2, NoIndex, NoIndex);
    const bool capsule = rows[i+5].z == 0;
    const CollisionShape a = {rows[i+5], uint4(capsule ? GeomCapsule : GeomBox, 0, 0, 0)};
    const CollisionShape b = {rows[i+6], uint4(GeomBox, 0, 0, 0)};
    GeomModel model = {};
    model.rotation = float4(1, 0, 0, 0);
    const CcdAngularTrajectory ma = {zero, rows[i], rows[i+2].xyz, rows[i+3].xyz, zero,
                                     capsule ? a.size.x + a.size.y : length(a.size.xyz)};
    const CcdAngularTrajectory mb = {rows[i+1].xyz, model.rotation, zero, rows[i+4].xyz, zero, length(b.size.xyz)};
    ShapeCastHit hit = {float4(0, 0, 0, .02), uint4(NoIndex), float4(0.0)};
    if (id.x == 0u)
    {
        hit.normalDistance.w *= length(ma.linear);
        castConvexPair(queryConvexGeometry(cartesianFrame(zero, ma.rotation), a),
                       queryConvexGeometry(cartesianFrame(mb.center, mb.rotation), b),
                       normalize(ma.linear), 1.0e-5, zero, 0u, identity, castWorkspace(0u),
                       geometry, scratch, horizon, hit);
        hit.normalDistance.w /= length(ma.linear);
    }
    else if (id.x == 8u)
        castCcdAngularPair(mb, model, b, ma, model, a, .02, identity, geometry, hit);
    else
        castCcdAngularPair(ma, model, a, mb, model, b, .02, identity, geometry, hit);
    hits[id.x] = hit;
}
"""
    try:
        result = contracts.buffer(np.zeros((len(rows), 3, 4), np.float32))
        bindings = {0: contracts.buffer(rows), 1: result, 2: contracts.buffer(np.zeros(4, np.uint32)),
                    3: contracts.buffer(np.zeros((1360, 4), np.uint32)),
                    4: contracts.buffer(np.zeros(512, np.uint32))}
        contracts.run("test_flat_cast", source, bindings, groups=len(rows))
        hits = contracts.read(result, np.float32).reshape(-1, 3, 4)
        np.testing.assert_array_equal(hits[:, 2, 3], 0)
        np.testing.assert_array_equal(hits[:, 1, 0].view(np.uint32) == 1, [1, 0, 1, 1, 1, 0, 1, 1, 1, 0])
        np.testing.assert_allclose(hits[7:9, 0], [[0, 1, 0, 0], [0, -1, 0, 0]], atol=1e-6)
        np.testing.assert_allclose(hits[7:9, 2, 2], .4, atol=1e-6)
        np.testing.assert_allclose(hits[[0, 2, 3], 0, :3], [[0, 1, 0]] * 3, atol=1e-5)
        np.testing.assert_allclose(hits[[0, 2, 3], 2, 1], rows[[0, 2, 3], 1, 1] + .28, atol=1e-5)
        assert 0 < hits[0, 0, 3] < 2e-6
        assert hits[2, 0, 3] == 0
        assert hits[3, 0, 3] == pytest.approx(.01488751, abs=2e-6)
        assert 0 < hits[4, 0, 3] < .002
        assert hits[6, 0, 3] == pytest.approx(.002635, abs=8e-6)
    finally:
        contracts.close()


def test_ccd_slender_simplex_projection(tmp_path, engine):
    """The same nearly coincident supports can arrive in any order during a sweep."""
    contracts = _NativeContactContracts(tmp_path, engine)
    source = """
#include "convex_sweep.slang"
[[vk::binding(0, 0)]] StructuredBuffer<float4> points;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> result;
[shader("compute")]
[numthreads(1, 1, 1)]
void test_slender_projection(uint3 id : SV_DispatchThreadID)
{
    float3 face[3];
    for (uint i = 0u; i < 3u; ++i)
        face[i] = points[(id.x + (id.x < 3u ? i : 2u * i)) % 3u].xyz;
    float3 projection;
    const float3 w = projectConvexTriangle(face, projection);
    result[2u * id.x] = float4(projection, 0);
    result[2u * id.x + 1u] = float4(w.x * face[0] + w.y * face[1] + w.z * face[2], 0);
}
"""
    # A thin face of a tumbling hull opposite the end of a capsule.
    points = np.array([[.26724216, .59551579, -.68421674, 0],
                       [-.28184962, -.52677768, .69342083, 0],
                       [.26750562, .59555298, -.68408138, 0]], np.float32)
    points[:, :3] -= np.float32([.09765555, .52189726, -.33366901])
    a, b, c = points[:, :3].astype(np.float64)
    normal = np.cross(b - a, c - a)
    reference = normal * (normal @ a) / (normal @ normal)
    try:
        result = contracts.buffer(np.zeros((12, 4), np.float32))
        contracts.run("test_slender_projection", source, {0: contracts.buffer(points), 1: result}, groups=6)
        output = contracts.read(result, np.float32).reshape(-1, 4)
        np.testing.assert_allclose(output[:, :3], np.tile(reference, (12, 1)), atol=1e-6)
    finally:
        contracts.close()


def test_ccd_slender_hull_at_box_edge_and_floor(tmp_path, engine):
    """A dropped tool clips a crate, then rolls on a floor much wider than the tool."""
    contracts = _NativeContactContracts(tmp_path, engine)
    source = """
#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"
[[vk::binding(0, 0)]] RWStructuredBuffer<ShapeCastHit> hits;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> geometry;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> scratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> horizon;
[[vk::binding(4, 0)]] StructuredBuffer<float4> poses;

[shader("compute")]
[numthreads(1, 1, 1)]
void test_hull_sweep(uint3 id : SV_DispatchThreadID)
{
    const float3 zero = float3(0);
    const float4 unit = float4(1, 0, 0, 0);
    const uint4 identity = uint4(1, 2, NoIndex, NoIndex);
    const CollisionShape tool = {float4(.038, .044, .705, 0), uint4(GeomMesh, 0, 8, NoIndex)};
    ShapeCastHit hit = {float4(0, 0, 0, .02), uint4(NoIndex), float4(0)};
    if (id.x < 2u)
    {
        const float4 rotation = poses[id.x * 3u];
        const float3 center = poses[id.x * 3u + 1u].xyz;
        const float3 velocity = poses[id.x * 3u + 2u].xyz;
        const CollisionShape box = {float4(.45, .28, .35, 0), uint4(GeomBox, 0, 0, 0)};
        hit.normalDistance.w *= length(velocity);
        castConvexPair(queryConvexGeometry(cartesianFrame(zero, rotation), tool),
                       queryConvexGeometry(cartesianFrame(center, unit), box),
                       normalize(velocity), 1.e-5, zero, 0u, identity, castWorkspace(id.x),
                       geometry, scratch, horizon, hit);
        hit.normalDistance.w /= length(velocity);
    }
    else
    {
        const CollisionShape floor = {float4(45, .28, 35, .04), uint4(GeomBox, 0, 0, 0)};
        GeomModel model = {};
        model.rotation = unit;
        const float4 rotation = float4(1, .0000167042, .00000045174292, -.000016286502);
        const float3 velocity = float3(12.809218, id.x == 4u ? 5.0 : 2.4881654, -9.483746);
        const CcdAngularTrajectory moving = {zero, rotation, velocity, float3(3.3162856, 5.6953554, 8.7919),
                                             zero, length(tool.size.xyz)};
        const CcdAngularTrajectory ground = {float3(-12.678898, -.32403508, -9.183511), unit,
                                             zero, zero, zero, length(floor.size.xyz)};
        const bool swap = id.x == 3u;
        castCcdAngularPair(swap ? ground : moving, model, swap ? floor : tool,
                           swap ? moving : ground, model, swap ? tool : floor, .02, identity, geometry, hit);
    }
    hits[id.x] = hit;
}
"""
    try:
        model = np.zeros((11, 4), np.uint32)
        model[2, 0] = 3
        model[3:].view(np.float32)[:, :3] = [
            (x, y, z) for x in (-.038, .038) for y in (-.044, .044) for z in (-.705, .705)
        ]
        poses = np.array([
            [.19742793, -.69121343, -.63549763, .28176054], [.14122409, -.3885189, .15823592, 0],
            [-10.970232, -4.5103745, -5.698438, 0],
            [.18681093, .44320145, .080597036, -.8730283], [-.0440737, -.54599613, -.19320042, 0],
            [-7.942744, -12.878941, 7.3316016, 0],
        ], np.float32)
        result = contracts.buffer(np.zeros((5, 3, 4), np.float32))
        bindings = {0: result, 1: contracts.buffer(model), 2: contracts.buffer(np.zeros((2 * 1360, 4), np.uint32)),
                    3: contracts.buffer(np.zeros(2 * 512, np.uint32)), 4: contracts.buffer(poses)}
        contracts.run("test_hull_sweep", source, bindings, groups=5)
        hits = contracts.read(result, np.float32).reshape(-1, 3, 4)
        np.testing.assert_array_equal(hits[:, 2, 3], 0)
        np.testing.assert_array_equal(hits[:, 1, 0].view(np.uint32) == 1, [1, 1, 1, 1, 0])
        # Independent interval intersection on the 15 box separating axes.
        np.testing.assert_allclose(hits[:2, 0, 3], [.012127183, .01318082], atol=2e-6)
        # Both ends are clear at 20 ms. Rotation causes a brief intermediate impact.
        assert 0 < hits[2, 0, 3] < .0001
        assert hits[3, 0, 3] == pytest.approx(hits[2, 0, 3], abs=2e-6)
        np.testing.assert_allclose(hits[2:4, 0, :3], [[0, 1, 0], [0, -1, 0]], atol=1e-5)
    finally:
        contracts.close()


def test_ccd_rotating_edge_pair(tmp_path, engine):
    """Crossed rounded and sharp edges start almost touching and turn about different axes."""
    contracts = _NativeContactContracts(tmp_path, engine)
    source = """
#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"
[[vk::binding(0, 0)]] RWStructuredBuffer<ShapeCastHit> hits;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> geometry;

[shader("compute")]
[numthreads(1, 1, 1)]
void test_edge_sweep(uint3 id : SV_DispatchThreadID)
{
    const float4 unit = float4(1, 0, 0, 0);
    const float3 zero = float3(0.0);
    const float3 origin = (id.x & 2u) == 0u ? zero : float3(-28, 4, 37);
    const float speed = (id.x & 1u) == 0u ? .002 : .01;
    CollisionShape x = {float4(.75, .03, .03, .03), uint4(GeomBox, 0, 0, 0)};
    if (id.x >= 4u)
        x.type = uint4(GeomMesh, 0, 8, NoIndex);
    CollisionShape z = {float4(.03, .03, .75, .03), uint4(GeomBox, 0, 0, 0)};
    if (id.x >= 8u)
    {
        z.type.x = GeomCapsule;
        z.size = float4(.03, .72, 0, 0);
    }
    const CcdAngularTrajectory a = {origin, unit, float3(0, -speed, 0), float3(0, 0, 2), zero, .76};
    const CcdAngularTrajectory b = {origin + float3(0, .060003, 0), unit, zero, float3(2, 0, 0), zero, .76};
    GeomModel model = {};
    model.rotation = unit;
    ShapeCastHit hit = {float4(0, 0, 0, .02), uint4(NoIndex), float4(0.0)};
    castCcdAngularPair(a, model, x, b, model, z, .02, uint4(1, 2, NoIndex, NoIndex), geometry, hit);
    hits[id.x] = hit;
}
"""
    try:
        # Diamond section with a sharp ridge along x and the same initial clearance.
        model = np.zeros((11, 4), np.uint32)
        model[2, 0] = 3
        model[3:].view(np.float32)[:, :3] = [
            (x, y, z) for x in (-.72, .72) for y, z in ((.03, 0), (0, .03), (-.03, 0), (0, -.03))
        ]
        result = contracts.buffer(np.zeros((12, 3, 4), np.float32))
        contracts.run("test_edge_sweep", source, {0: result, 1: contracts.buffer(model)}, groups=12)
        hits = contracts.read(result, np.float32).reshape(-1, 3, 4)
        assert np.all(hits[:, 2, 3] == 0)
        # For the rounded pair the distance between the two lines is (.060003 + speed*t) / sqrt(1 + 2*tan(2*t)^2).
        # Only the slower pair closes the gap again within the 20 ms sweep.
        np.testing.assert_array_equal(hits[:, 1, 0].view(np.uint32) == 1, [1, 0, 1, 0] * 3)
        assert np.all((hits[::2, 0, 3] > 0) & (hits[::2, 0, 3] < .02))
        np.testing.assert_allclose(hits[2::4, 2, :3] - hits[::4, 2, :3], [[-28, 4, 37]] * 3, atol=2e-4)
    finally:
        contracts.close()


def test_ccd_angular_edge_witness_and_inside_start(tmp_path, engine):
    """Two limbs, limb on box, and a rotating ridge crossing or starting inside a sphere."""
    contracts = _NativeContactContracts(tmp_path, engine)
    # Each row is rotation A, centre B, relative velocity, spin A, rotation B, spin B.
    # Retain float32 precision at the feature changes in these 20 ms trajectories.
    samples = np.array([
        [[-0.6918315, -0.6641679, 0.06990865, -0.2745231],
         [0.162178, -0.035247136, -0.24934925, 0],
         [4.8653398, -1.057414, -7.4804773, 0],
         [9.870492, -13.884813, 40.677475, 0],
         [-0.54816914, -0.19660267, -0.39015615, -0.7131873],
         [-6.426284, -8.398953, 4.6813354, 0]],
        [[0.18270876, 0.056435756, 0.5768819, -0.7941283],
         [-0.35010096, -0.2748464, 0.53301704, 0],
         [-10.503029, -8.245392, 15.990511, 0],
         [-0.8114068, 9.655856, 13.519469, 0],
         [0.20412284, -0.71583587, -0.13592565, -0.6537867],
         [8.817043, 0.64103246, 0.5101489, 0]],
        [[-0.13243176, -0.6029739, -0.31279424, -0.7218338],
         [-0.012640768, -0.3854978, -0.12889831, 0],
         [-0.37922302, -11.564934, -3.8669493, 0],
         [-2.0977814, 12.100437, 9.877557, 0],
         [-0.31458277, -0.69799155, -0.5900828, -0.2562181],
         [-0.19886324, 2.069079, -3.888287, 0]],
        [[-0.10525848, 0.1193561, 0.6807143, 0.7150544],
         [0.031819478, -0.0006560815, -0.02739141, 0],
         [0.95458436, -0.019682445, -0.8217423, 0],
         [-3.7080846, -5.057838, 27.370321, 0],
         [-0.6840364, -0.25146148, 0.067928165, -0.6813568],
         [-6.0512047, -2.9845984, -0.78422844, 0]],
    ], np.float32)
    source = """
#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"
[[vk::binding(0, 0)]] RWStructuredBuffer<ShapeCastHit> hits;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> geometry;
[[vk::binding(2, 0)]] StructuredBuffer<float4> rows;

[shader("compute")]
[numthreads(1, 1, 1)]
void test_angular_witness(uint3 id : SV_DispatchThreadID)
{
    const uint i = 6u * id.x;
    const float3 zero = float3(0.0);
    CollisionShape a = {float4(.062, .23, 0, 0), uint4(GeomCapsule, 0, 0, 0)};
    CollisionShape b = {float4(.051, .19, 0, 0), uint4(GeomCapsule, 0, 0, 0)};
    if (id.x == 1u)
        b = {float4(.25, .14, .17, .018), uint4(GeomBox, 0, 0, 0)};
    if (id.x >= 2u)
    {
        a = {float4(.75, .03, .03, .03), uint4(GeomMesh, 0, 8, NoIndex)};
        b = {float4(.084, 0, 0, 0), uint4(GeomSphere, 0, 0, 0)};
    }
    const CcdAngularTrajectory ma = {zero, rows[i], rows[i+2].xyz, rows[i+3].xyz, zero, .77};
    const CcdAngularTrajectory mb = {rows[i+1].xyz, rows[i+4], zero, rows[i+5].xyz, zero, .39};
    GeomModel model = {};
    model.rotation = float4(1, 0, 0, 0);
    ShapeCastHit hit = {float4(0, 0, 0, .02), uint4(NoIndex), float4(0.0)};
    castCcdAngularPair(ma, model, a, mb, model, b, .02, uint4(1, 2, NoIndex, NoIndex), geometry, hit);
    hits[id.x] = hit;
}
"""
    try:
        model = np.zeros((11, 4), np.uint32)
        model[2, 0] = 3
        model[3:].view(np.float32)[:, :3] = [
            (x, y, z) for x in (-.72, .72) for y, z in ((.03, 0), (0, .03), (-.03, 0), (0, -.03))
        ]
        results = contracts.buffer(np.zeros((len(samples), 3, 4), np.float32))
        bindings = {0: results, 1: contracts.buffer(model), 2: contracts.buffer(samples)}
        contracts.run("test_angular_witness", source, bindings, groups=len(samples))
        hits = contracts.read(results, np.float32).reshape(-1, 3, 4)
        assert np.all(hits[:, 2, 3] == 0)
        np.testing.assert_array_equal(hits[:, 1, 0].view(np.uint32) == 1, [1, 1, 1, 0])
        np.testing.assert_allclose(hits[:3, 0, 3], [.017599, .014830, .019377], atol=2e-5)
        np.testing.assert_allclose(np.linalg.norm(hits[:3, 0, :3], axis=1), 1., atol=1e-5)
    finally:
        contracts.close()


def test_ccd_compares_certified_sweep_intervals(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    source = r'''
#include "convex_sweep.slang"
[[vk::binding(24, 0)]] RWStructuredBuffer<uint4> results;
[shader("compute")]
[numthreads(1, 1, 1)]
void compare_certified_casts(uint3 id : SV_DispatchThreadID)
{
    ShapeCastHit best = {float4(0, 0, 0, 1.0), uint4(NoIndex), float4(0.0)};
    const float t = 0.25 * float(1u + id.x / 2u);
    if (id.x % 2u == 0u)
        limitUnresolvedCast(0.5, uint4(1, 2, NoIndex, NoIndex), best);
    acceptCast(float3(1, 0, 0), t, float3(0.0), uint4(3, 4, NoIndex, NoIndex), best);
    if (id.x % 2u == 1u)
        limitUnresolvedCast(0.5, uint4(1, 2, NoIndex, NoIndex), best);
    results[id.x] = uint4(best.identity.x, best.identity.z, asuint(best.normalDistance.w), uint(best.point.w));
}
'''
    try:
        out = contracts.buffer(np.zeros((6, 4), np.uint32))
        contracts.run("compare_certified_casts", source, {24: out}, groups=6)
        rows = contracts.read(out).reshape(6, 4)
        # The exact hit wins up to and including the certified time, in either order.
        np.testing.assert_array_equal(rows[:4, 0], 3)
        np.testing.assert_array_equal(rows[4:, 0], 0xFFFFFFFF)
        np.testing.assert_array_equal(rows[4:, 1], 1)
        np.testing.assert_array_equal(rows.view(np.float32)[:, 2], [.25, .25, .5, .5, .5, .5])
        np.testing.assert_array_equal(rows[:, 3], [0, 0, 0, 0, 1, 1])
    finally:
        contracts.close()


def _ccd_layout(contracts, capacity):
    # Query the shared Slang/C++ dispatch ABI before allocating the probe buffers.
    layout = contracts.buffer(np.array([capacity, 0, 0, 0], np.uint32))
    contracts.run("read_ccd_layout", r'''
#include "contact_report_layout.slang"
[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> layoutInfo;
[shader("compute")]
[numthreads(1, 1, 1)]
void read_ccd_layout()
{
    const uint capacity = layoutInfo[0].x;
    layoutInfo[0] = uint4(INX_CCD_STATE_ROWS(capacity), INX_CCD_HEADER_ROWS,
                          INX_CCD_LINEAR_GROUPS, INX_CCD_ANGULAR_GROUPS);
}
''', {0: layout})
    return tuple(map(int, contracts.read(layout)))


def test_ccd_recovery_stops_at_certified_sweep_time(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    source = r'''
#include "scene_ccd.slang"
[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void advance_failed_sweep(uint lane : SV_GroupIndex)
{
    advanceCcd<false>(lane, 0u);
    syncSweepMotion();
    finishSceneCcd<false>(lane, 0u);
}
'''
    try:
        # One swept body, its discrete target and a second sweep elsewhere.
        table = np.zeros((9, 4), np.uint32)
        table[0, 0] = 6
        table[1, 2] = 4
        table[6, 2] = table[8, 2] = 2
        geoms = np.zeros((2, 3, 4), np.uint32)
        geoms[:, 0, 0] = 1, 2
        motion = np.zeros((4, 4, 4), np.float32)
        motion[:, 1, 0] = 1.
        motion[1:, 2, 0] = 8., -4., 1.
        state_rows, _, linear_groups, _ = _ccd_layout(contracts, 6)
        control = np.zeros((state_rows, 4), np.uint32)
        control[0] = 1, 0, 0, 0xFFFFFFFF
        control.view(np.float32)[1, 0] = .5
        control.view(np.float32)[2, 3] = .125
        control[3] = 0xFFFFFFFF, 0xFFFFFFFF, 0, 1
        for flags, search_round in ((0, 1), (2, 1), (2, 7)):
            table[0, 3] = flags
            control[0, 0] = search_round
            grid = contracts.buffer(np.zeros((6, 4), np.uint32))
            state = contracts.buffer(control)
            poses = contracts.buffer(motion)
            contracts.run("advance_failed_sweep", source, {
                9: contracts.buffer(np.zeros((4, 10, 4), np.uint32)),
                10: contracts.buffer(table), 14: poses, 17: contracts.buffer(geoms), 33: state, 34: grid,
            })
            result = contracts.read(state)
            rows = contracts.read(poses, np.float32).reshape(4, 4, 4)
            centers = rows[:, 0]
            if flags == 0:
                assert result[0] == 0
                np.testing.assert_array_equal(centers[:, 3], [4., 0., 0., 0.])
                continue
            np.testing.assert_allclose(centers[1:3, 0], [1., -.5])
            if search_round == 1:
                # Only the pair stops. A new search is scheduled without
                # inventing an impact or consuming any report slot.
                np.testing.assert_array_equal(result[:4], [2, 0, 2, 0])
                assert contracts.read(grid)[0] == linear_groups
                np.testing.assert_array_equal(centers[:, 3], [1., 1., 1., 0.])
                np.testing.assert_array_equal(rows[1:, 2, 0], [0., 0., 1.])
            else:
                assert result[0] == 0
                assert not contracts.read(grid).any()
                np.testing.assert_array_equal(centers[:, 3], [1., 1., 1., 1.])
    finally:
        contracts.close()


def test_ccd_screen_keeps_the_fastest_distinct_target(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # All 64 lanes see the source first. The last shape shares lane zero
        # with the source, but belongs to a different moving body.
        bodies, geometries, capacity = 3, 65, 6
        table = np.zeros((13, 4), np.uint32)
        table[0, 0] = capacity
        table.view(np.float32)[0, 1] = 1.0
        table[1, 2] = bodies
        table[2, 0] = geometries
        table[3, :2] = 8, 10
        table[4, 2] = 1
        table[6, :3] = 0, 0, 2
        table.view(np.float32)[6, 3] = 15.0
        table[7, :3] = 7, 6, 0
        table[10, 0] = 1
        table[12, 0] = 0xFFFFFFFF
        body_table = np.zeros((bodies, 10, 4), np.uint32)
        body_table[0, 1, 1] = bodies
        shape_table = np.zeros((geometries, 3, 4), np.uint32)
        shape_table[:-1, 0, 0] = 1
        shape_table[-1, 0, 0] = 2
        motion = np.zeros((bodies, 4, 4), np.float32)
        motion[0, 2, 3] = 1.0
        motion[1, 2, 0] = 10.0
        # The screen may clear only the header. Guard both the support
        # history and the next world's storage, even on robust-buffer devices.
        state_rows, header_rows, linear_groups, _ = _ccd_layout(contracts, capacity)
        guard = np.uint32(0xBADCAFE)
        state = contracts.buffer(np.full((state_rows + 64, 4), guard, np.uint32))
        grid = contracts.buffer(np.zeros((capacity // 2 + 3, 4), np.uint32))
        motion_buffer = contracts.buffer(motion)
        bindings = {
            9: contracts.buffer(body_table),
            10: contracts.buffer(table),
            14: motion_buffer,
            17: contracts.buffer(shape_table),
            19: contracts.buffer(np.zeros((geometries, 4), np.uint32)),
            27: contracts.buffer(np.zeros((geometries, 4, 4), np.uint32)),
            33: state,
            34: grid,
        }
        active = []
        for target_speed in (3.0, 9.0):
            motion[2, 2, 0] = target_speed
            motion_buffer.set_bytes(motion.tobytes())
            contracts.run("init_scene_ccd", '#include "scene_ccd.slang"\n', bindings)
            words = contracts.read(state)
            assert np.all(words[8:4 * header_rows] == 0)
            assert np.all(words[4 * header_rows:] == guard)
            active.append((words[0], contracts.read(grid)[0]))
        assert active == [(0, 0), (1, linear_groups)]
        # The same fast target is ignored for a continuous source until it
        # becomes kinematic and appears in the compact target list.
        table[6, 2] = 1
        table[7, 1] = 0xFFFFFFFF
        table[12, :2] = 1, geometries - 1
        bindings[10].set_bytes(table.tobytes())
        grid.set_bytes(np.zeros((capacity // 2 + 3, 4), np.uint32).tobytes())
        contracts.run("init_scene_ccd", '#include "scene_ccd.slang"\n', bindings)
        assert (contracts.read(state)[0], contracts.read(grid)[0]) == (1, linear_groups)
    finally:
        contracts.close()


def test_tilted_box_mesh_face_contact_reconstructs_both_witnesses(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    source = '''
#include "triangle_mesh_contacts.slang"

[[vk::binding(24, 0)]] RWStructuredBuffer<float4> witnessOutput;

[shader("compute")]
[numthreads(1, 1, 1)]
void clip_tilted_box(uint3 id : SV_DispatchThreadID)
{
    const float3 face = float3(0.0, 1.0, 0.0);
    const float3 center = float3(0.0, 0.25, 0.0);
    const float3 size = float3(0.25, 0.5, 0.25);
    ConvexGeometry box = {};
    box.frame = cartesianFrame(center, axisAngleQuat(float3(0.0, 0.0, 1.0), PhysicsPi / 6.0));
    const float3 a = id.x == 0u ? float3(-3.0, 0.0, -2.0) : float3(0.22, 0.0, -0.03);
    const float3 b = id.x == 0u ? float3(0.0, 0.0, 3.0) : float3(0.22, 0.0, 0.03);
    const float3 c = id.x == 0u ? float3(3.0, 0.0, -2.0) : float3(0.28, 0.0, -0.03);
    const float3 v0 = inverseRotatePoint(box.frame, a - center);
    const float3 v1 = inverseRotatePoint(box.frame, b - center);
    const float3 v2 = inverseRotatePoint(box.frame, c - center);
    const float3 localFace = inverseRotatePoint(box.frame, face);
    MeshManifold contacts = {};
    clipBoxFaceTriangleFast(box, a, b, c, face, localFace, size, center.y, v0, v1, v2,
                            cross(localFace, normalize(v1 - v0)), cross(localFace, normalize(v2 - v1)),
                            cross(localFace, normalize(v0 - v2)), 1u, localFace.y, 0.0, 0u, contacts);
    witnessOutput[5u * id.x] = float4(float(contacts.count), 0.0, 0.0, 0.0);
    witnessOutput[5u * id.x + 1u] = float4(contacts.p0.point, contacts.p0.distance);
    witnessOutput[5u * id.x + 2u] = float4(contacts.p1.point, contacts.p1.distance);
    witnessOutput[5u * id.x + 3u] = float4(contacts.p2.point, contacts.p2.distance);
    witnessOutput[5u * id.x + 4u] = float4(contacts.p3.point, contacts.p3.distance);
}
'''
    try:
        output = contracts.buffer(np.zeros((2, 5, 4), np.float32))
        contracts.run("clip_tilted_box", source, {24: output}, groups=2)
        witnesses = contracts.read(output, np.float32).reshape(2, 5, 4)
        np.testing.assert_array_equal(witnesses[:, 0, 0], [4, 3])
        for manifold, count in zip(witnesses, (4, 3)):
            x, mid_y, _, distance = manifold[1:count + 1].T
            np.testing.assert_allclose(mid_y - .5 * distance, 0., atol=2e-7)
            np.testing.assert_allclose(-.5 * x + np.cos(np.pi / 6) * (mid_y + .5 * distance - .25),
                                       -.5, atol=2e-7)
    finally:
        contracts.close()


def test_contacts_wake_dynamic_endpoints_on_motion_or_loss_of_support(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds, bodies, dofs = 8, 3, 12
        awake = 0xFFFFFFFF
        activity = np.zeros((worlds, bodies, 4), np.uint32)
        activity[:, :, 1] = awake
        activity[2:4, 2, 1] = 2
        activity[2:4, 1, 0] = np.float32(.125).view(np.uint32)
        activity[4:6, 1:, 1] = (1, 2)
        any_support, sleeping_support = 1 << 20, 1 << 10
        activity[4:6, 2, 2] = any_support | sleeping_support
        activity[6:, 2, 1] = 2
        velocities = np.zeros((worlds, dofs), np.float32)
        velocities[3, 1] = .10  # A moving support must wake the sleeper above it.
        settings = np.zeros((worlds + 5, 4), np.uint32)
        settings[:2] = [[2, 2, 0, 0], [bodies, dofs, worlds, 0]]
        settings[-1, 2] = np.float32(.0025).view(np.uint32)
        models = np.zeros((bodies, 40), np.uint32)
        models[1:, [2, 5]] = 1
        models[1:, 32:34] = ((0, 6), (6, 6))
        contacts = np.zeros((worlds, 2, 40), np.uint32)
        contacts[:, :, 5] = np.float32(1.).view(np.uint32)
        constraint, proximity, support = 1, 4, 8
        pending = constraint | proximity
        supporting = constraint | support
        contacts[:5, 0, 32:36] = ((0, 1, 1, pending), (0, 1, 3, supporting),
                                 (0, 1, 1, pending), (0, 1, 3, supporting), (0, 1, 3, supporting))
        contacts[4, 1, 32:36] = (0, 1, 3, constraint)
        contacts[6:, 0, 32:36] = ((0, 1, 1, pending), (0, 1, 3, supporting))
        counts = np.array([1, 1, 1, 1, 2, 0, 1, 1], np.uint32)
        bindings = {
            2: contracts.buffer(np.zeros((worlds, bodies, 6), np.uint32)),
            3: contracts.buffer(velocities),
            4: contracts.buffer(np.zeros((worlds, dofs), np.float32)),
            5: contracts.buffer(np.zeros((worlds, dofs), np.float32)),
            9: contracts.buffer(contacts),
            10: contracts.buffer(counts),
            11: contracts.buffer(settings),
            12: contracts.buffer(np.array([[1, 0, 0, 0], [2, 0, 0, 0], [awake, 0, 0, 0],
                                           [0, 0, 0, 0], [6, 0, 0, 0]], np.uint32)),
            22: contracts.buffer(np.zeros((worlds, dofs), np.float32)),
            27: contracts.buffer(np.array([[0, dofs, bodies, 0], [2, 0, 0, 0]], np.uint32)),
            28: contracts.buffer(models),
            29: contracts.buffer(np.zeros(worlds, np.uint32)),
            30: contracts.buffer(np.zeros(12, np.uint32)),
            34: contracts.buffer(activity),
            40: contracts.buffer(np.zeros((worlds, dofs), np.float32)),
            42: contracts.buffer(np.tile(np.array([0, -9.81, 0, 0], np.float32), (worlds, 1))),
            60: contracts.buffer(np.ones(worlds, np.uint32)),
        }
        contracts.run("propagate_compact_scene_contact_wakes", '#include "sleep.slang"\n', bindings, worlds=worlds)
        roots = contracts.read(bindings[2]).reshape(worlds, bodies, 6)[:, :, 1]
        states = contracts.read(bindings[34]).reshape(worlds, bodies, 4)
        # Contacts propagate wakes without permanently merging the sleep islands.
        np.testing.assert_array_equal(roots, np.tile(np.arange(bodies), (worlds, 1)))
        np.testing.assert_array_equal(states[:, 1, 2], np.zeros(worlds))
        np.testing.assert_array_equal(states[:, 2, 2], [
            0, any_support, 0, any_support, any_support | sleeping_support, 0, 0, any_support,
        ])
        expected_awake = np.full((worlds, bodies), awake, np.uint32)
        expected_awake[2, 2] = 2
        expected_awake[4, 1:] = (1, 2)
        expected_awake[5, 1] = 1
        np.testing.assert_array_equal(states[:, :, 1], expected_awake)
    finally:
        contracts.close()


@pytest.mark.parametrize("substeps", [1, 2])
def test_sleep_spheres_accept_bounded_translation_but_detect_rotation_and_control(tmp_path, engine, substeps):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds = 4
        groups = np.zeros((worlds, 2, 6), np.uint32)
        groups[:, 1, 1] = 1
        # resolveSceneWake resets both the local and propagated quiet ages.
        groups[:, :, [3, 5]] = 0xffffffff
        activity = np.zeros((worlds, 2, 4), np.uint32)
        activity[:, :, 1] = 0xffffffff
        activity[0, 1, 0] = np.float32(.5).view(np.uint32)
        bodies = np.zeros((2, 40), np.uint32)
        bodies[:, 5] = (2, 1)
        bodies[1, 2] = 1
        bodies[1, 33] = 6
        bodies[1, 36:39] = np.array([.5, .2, .4], np.float32).view(np.uint32)
        controls = np.zeros((worlds, 6), np.float32)
        controls[2, 0] = .001
        positions = np.zeros((worlds, 7), np.float32)
        positions[:, 3] = 1
        clocks = np.full(worlds + (substeps > 1), 8, np.uint32)
        dt = .125 / substeps
        bindings = {slot: contracts.buffer(array) for slot, array in (
            (2, groups), (3, np.zeros_like(controls)), (5, np.zeros_like(controls)),
            (22, np.zeros_like(controls)), (27, np.array([[7, 6, 2, 1], [0, 0, 0, 0]], np.uint32)),
            (28, bodies), (29, clocks), (34, activity),
            (35, np.tile(np.array([.5, .005, substeps, 0], np.float32), (worlds, 1))),
            (36, controls), (37, np.full(worlds, dt, np.float32)), (38, positions),
            (39, np.zeros(12, np.uint32)), (41, np.zeros((worlds, 2, 12), np.float32)),
            (60, np.ones(worlds, np.uint32)),
        )}
        for step in range(4 * substeps + 1):
            # The 3 mm excursion exceeds the radius limit, but fits in a 1.5 mm sphere.
            positions[0, 0] = (-1 if step % 2 else 1) * .0015
            positions[1, [3, 6]] = (np.cos(.16 * dt * step), np.sin(.16 * dt * step))
            positions[3, 0] = .03 * dt * step
            clocks[:worlds] = 8 + step // substeps
            if substeps > 1:
                clocks[-1] = step % substeps
            bindings[2].set_bytes(groups.tobytes())
            bindings[29].set_bytes(clocks.tobytes())
            bindings[38].set_bytes(positions.tobytes())
            contracts.run("update_compact_scene_sleep", '#include "sleep.slang"\n', bindings, worlds=worlds)
            result = contracts.read(bindings[34]).reshape(worlds, 2, 4)
            quiet_group = 1 if dt * step == .5 else 0xffffffff
            np.testing.assert_array_equal(result[:, 1, 1], [quiet_group, 0xffffffff, 0xffffffff, 0xffffffff])
        spheres = contracts.read(bindings[41], np.float32).reshape(worlds, 2, 3, 4)
        np.testing.assert_allclose(spheres[0, 1, :, 3], .0015, atol=1e-7)
    finally:
        contracts.close()


def test_avbd_graph_clear_resets_primal_reject_for_each_attempt(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # One free body, one row of capacity, and three independently selected worlds.
        worlds = 3
        settings = np.array([[1, 1, 1, 2], [1, 6, worlds, 0]], dtype=np.uint32)
        graph_words = (14 + 1 + 2) * 4
        reject = contracts.buffer(np.zeros(worlds, np.uint32))
        selection = contracts.buffer(np.zeros(worlds, np.uint32))
        bindings = {
            0: contracts.buffer(settings),
            2: contracts.buffer(np.zeros(2 * worlds, np.uint32)),
            7: contracts.buffer(np.zeros(worlds * graph_words, np.uint32)),
            8: contracts.buffer(np.zeros((15, 4), np.uint32)),
            9: reject,
            60: selection,
        }
        for enabled in ([1, 0, 0], [0, 1, 1]):
            reject.set_bytes(np.array([1 << 16, 1 << 17, 1 << 18], np.uint32).tobytes())
            selection.set_bytes(np.array(enabled, np.uint32).tobytes())
            contracts.run("clear_avbd_graph", '#include "contact_avbd_graph.slang"\n', bindings, worlds=worlds)
            np.testing.assert_array_equal(contracts.read(reject), [0, 0, 0])
            states = contracts.read(bindings[7]).reshape(worlds, graph_words)[:, 0]
            np.testing.assert_array_equal(states, np.where(enabled, 0, 0xFFFFFFFF))
    finally:
        contracts.close()


def test_avbd_begin_step_initializes_dual_counts_for_accepted_worlds(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds = 4
        invalid = np.uint32(0xFFFFFFFF)
        settings = np.zeros((worlds + 3, 4), np.uint32)
        settings[0] = [1, 1, 1, 2]
        settings[1] = [1, 6, worlds, 0]
        settings[2 + worlds, 1] = 1
        graph = np.zeros((worlds, 14 + 1 + 2, 4), np.uint32)
        graph[1, 0, 0] = invalid
        bindings = {
            0: contracts.buffer(settings),
            1: contracts.buffer(np.tile(np.array([1, 2], np.uint32), worlds)),
            2: contracts.buffer(graph),
            3: contracts.buffer(np.zeros(worlds, np.uint32)),
            4: contracts.buffer(np.array([0, 0, 0, 2], np.uint32)),
            5: contracts.buffer(np.ones(worlds, np.uint32)),
            6: contracts.buffer(np.zeros(worlds, np.uint32)),
            7: contracts.buffer(np.full(worlds, invalid, np.uint32)),
            8: contracts.buffer(np.array([0, 0, 0x20000, 0], np.uint32)),
            9: contracts.buffer(np.full(worlds, 29, np.uint32)),
        }
        source = '#include "contact_avbd_status.slang"\n'
        contracts.run("avbd_begin_step", source, bindings, worlds=worlds)
        np.testing.assert_array_equal(contracts.read(bindings[6]), [0, 0, 0x20008, 1])
        np.testing.assert_array_equal(contracts.read(bindings[7]), [1, invalid, invalid, invalid])
        np.testing.assert_array_equal(contracts.read(bindings[9]), [0, invalid, invalid, invalid])

        bindings[8].set_bytes(np.array([0x40000, 0, 0, 0], np.uint32).tobytes())
        bindings[9].set_bytes(np.array([1, invalid, invalid, invalid], np.uint32).tobytes())
        contracts.run("avbd_check_step", source, bindings, worlds=worlds)
        np.testing.assert_array_equal(contracts.read(bindings[6]), [0x40008, 0, 0x20008, 1])
        np.testing.assert_array_equal(contracts.read(bindings[7]), np.full(worlds, invalid, np.uint32))
        np.testing.assert_array_equal(contracts.read(bindings[9]), [1, invalid, invalid, invalid])
    finally:
        contracts.close()


def test_avbd_incidence_keeps_triplets_and_standalone_rows_across_workgroups(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        pair = list(range(12))
        # A swapped tangent endpoint order still belongs to the same contact.
        triplet = [(0, 3, 0, pair), (6, 3, 1, pair[6:] + pair[:6]), (6, 3, 2, pair)]
        specs = triplet * 32
        # A different endpoint on the last tangent makes all three rows independent.
        third_body = list(range(6)) + list(range(12, 18))
        specs += triplet[:2] + [(6, 3, 2, third_body), (1, 1, 0, []), (2, 1, 0, [15])]
        rows = np.zeros((len(specs), 12), np.uint32)
        columns = []
        for i, (kind, dim, role, dofs) in enumerate(specs):
            rows[i, :4] = (len(columns), len(dofs), 0, role)
            rows[i, 10:] = (kind, dim)
            columns.extend((dof, 0) for dof in dofs)
        counts = np.array([len(rows), len(columns)], np.uint32)
        settings = np.zeros((4, 4), np.uint32)
        settings[0, 2:] = counts
        settings[1, 1:3] = (18, 1)
        refs = 14 + 3  # One world, thirteen color ranges and three bodies.
        bound = {
            0: contracts.buffer(settings), 2: contracts.buffer(counts), 3: contracts.buffer(rows),
            4: contracts.buffer(np.array(columns, np.uint32)),
            7: contracts.buffer(np.zeros((refs + 2 * len(rows), 4), np.uint32)),
            8: contracts.buffer(np.zeros((15, 4), np.uint32)),
        }
        source = '#include "contact_avbd_graph.slang"\n'
        contracts.run("count_avbd_incidence", source, bound, groups=2)
        contracts.run("scan_avbd_incidence", source, bound)
        contracts.run("scatter_avbd_incidence", source, bound, groups=2)
        graph = contracts.read(bound[7]).reshape(-1, 4)
        shared = [(row, 3) for row in range(0, 96, 3)]
        expected = (shared + [(96, 1), (97, 1), (98, 1)], shared + [(96, 1), (97, 1)], [(98, 1), (100, 1)])
        for i, body_rows in enumerate(expected):
            first, count = graph[14 + i, :2]
            actual = sorted(map(tuple, graph[refs + first:refs + first + count, :2]))
            assert actual == body_rows
    finally:
        contracts.close()


def test_avbd_coloring_keeps_sorted_rows_and_only_preceding_neighbors(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    source = '#include "contact_avbd_graph.slang"\n'
    try:
        # Repeated witnesses exercise both the local and high-degree incidence sorts.
        edges = [(0, 1)] * 25 + [(1, 2)] * 2
        bodies = 4
        header = 14
        graph = np.zeros((header + bodies + 2 * len(edges), 4), np.uint32)
        graph[0, 1] = 2 * len(edges)
        per_body = [[] for _ in range(bodies)]
        for row, (a, b) in enumerate(edges):
            per_body[a].append((b, row))
            per_body[b].append((a, row))
        first = 0
        for body, incidences in enumerate(per_body):
            graph[header + body] = (first, len(incidences), 0xffffffff, 0xffffffff)
            for i, (neighbor, row) in enumerate(reversed(incidences)):
                graph[header + bodies + first + i] = (row, 1, 0, neighbor)
            first += len(incidences)
        settings = np.zeros((4, 4), np.uint32)
        settings[0, 2] = len(edges)
        settings[1, 1:3] = (6 * bodies, 1)
        mass = np.zeros((bodies, 21), np.float32)
        mass[:, 0] = (1., 16., 256., 1.)
        bound = {0: contracts.buffer(settings), 5: contracts.buffer(mass), 7: contracts.buffer(graph)}
        contracts.run("sort_avbd_incidence", source, bound)
        sorted_graph = contracts.read(bound[7]).reshape(-1, 4)
        for body, predecessors in enumerate(([], [0], [1])):
            first, count = sorted_graph[header + body, :2]
            rows = sorted_graph[header + bodies + first:header + bodies + first + count]
            np.testing.assert_array_equal(rows[:, 0], [row for _, row in sorted(per_body[body])])
            np.testing.assert_array_equal(rows[:, 1], 1)
            np.testing.assert_array_equal(rows[:len(predecessors), 3] & 0x3fffffff, predecessors)
            assert rows[len(predecessors), 3] == 0xffffffff
        contracts.run("color_avbd_single_world", source, bound)
        np.testing.assert_array_equal(contracts.read(bound[7]).reshape(-1, 4)[header:header + bodies, 2], [0, 1, 2, 13])
        bound[7].set_bytes(sorted_graph.tobytes())
        for _ in range(2):
            contracts.run("color_avbd_to_w", source, bound)
            contracts.run("color_avbd_to_z", source, bound)
        np.testing.assert_array_equal(contracts.read(bound[7]).reshape(-1, 4)[header:header + bodies, 2], [0, 1, 2, 13])

    finally:
        contracts.close()


def test_small_avbd_graph_packs_the_same_color_ranges_at_the_tile_boundary(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    source = '#include "contact_avbd_graph.slang"\n'
    try:
        header = 14
        for bodies in (3, 1023, 1024):
            # Independent pairs, with a dependency across the first and last packed words.
            pairs = [(0, bodies - 1), *[(i, i + 1) for i in range(1, bodies - 2, 2)]]
            graph = np.zeros((header + bodies + 2 * len(pairs), 4), np.uint32)
            graph[0, 1] = 2 * len(pairs)
            for row, (a, b) in enumerate(pairs):
                for lane, body in enumerate((a, b)):
                    first = 2 * row + lane
                    graph[header + body] = (first, 1, 0xffffffff, 0xffffffff)
                    graph[header + bodies + first] = (row, 1, 0, a if lane else 0xffffffff)
            settings = np.zeros((4, 4), np.uint32)
            settings[0, 2] = len(pairs)
            settings[1, 1:3] = (6 * bodies, 1)
            bound = {0: contracts.buffer(settings)}
            for entry in ("color_and_pack_avbd_single_world", "color_and_pack_avbd_single_tile"):
                bound[7] = contracts.buffer(graph)
                bound[8] = contracts.buffer(np.zeros((15, 4), np.uint32))
                contracts.run(entry, source, bound)
                packed = contracts.read(bound[7]).reshape(-1, 4)
                dispatch = contracts.read(bound[8]).reshape(-1, 4)
                for color in range(2):
                    first, count, large, medium = packed[1 + color]
                    assert (count, large, medium) == (len(pairs), 0, 0)
                    assert dispatch[color, 0] == (len(pairs) + 15) // 16
                    # Independent bodies reserve their slots in unspecified order.
                    ids = packed[header + first:header + first + count, 3]
                    np.testing.assert_array_equal(np.sort(ids), sorted(p[color] for p in pairs))
    finally:
        contracts.close()


def test_sweep_emits_the_last_contact_across_uint32_pair_boundary(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        for count in (92682, 92683, 131073):
            # Every projected window intersects. The YZ lattice has a single
            # coincident pair at the end, belonging to the final sorted tile.
            index = np.arange(count, dtype=np.uint32)
            y, z = np.divmod(index, 400)
            bounds = np.zeros((count, 7, 4), np.float32)
            bounds[:, 0, 0] = -(0.06850035 * y + 0.50289226 * z) / 0.86162916
            bounds[:, 0, 1:3] = np.stack((y, z), axis=-1)
            bounds[-1, 0] = bounds[-2, 0]
            bounds[:, 0, 3] = .196
            bounds[:, 1, :3] = bounds[:, 0, :3]
            bounds[:, 2] = (.113, .113, .113, .01)
            bounds.view(np.uint32)[:, 3] = (1, 0, 1, 1)
            keys = np.zeros((count, 2), np.uint32)
            keys[:, 1] = index
            lengths = count - 1 - index.astype(np.int64)
            full_prefix = np.cumsum(lengths)
            starts = np.arange(0, count, 64)
            preceding = np.r_[0, full_prefix[starts[1:] - 1]]
            local_prefix = full_prefix - np.repeat(preceding, 64)[:count]
            tile_prefix = full_prefix[np.minimum(starts + 63, count - 1)]
            total = int(full_prefix[-1])
            wide = total > np.iinfo(np.uint32).max
            workers = (total + 8191) // 8192
            if wide:
                workers = 1 << (workers - 1).bit_length()
                tile_prefix = np.stack((tile_prefix & 0xffffffff, tile_prefix >> 32), axis=1)
            rules = np.zeros((count + 1, 4), np.uint32)
            rules[:count, 0] = index + 1
            rules[:count, 2] = 1
            model = np.zeros(8, np.uint32)
            model[4] = count
            settings = np.array(((workers - 1) // 64 * 64, 8, 6, workers), np.uint32)
            data = {slot: contracts.buffer(value) for slot, value in (
                (0, model), (1, settings), (4, bounds), (5, keys), (7, local_prefix.astype(np.uint32)),
                (9, rules), (10, np.zeros(1, np.uint32)), (11, np.zeros((8, 4), np.uint32)),
                (20 if wide else 12, tile_prefix.astype(np.uint32)))}
            # Advance directly to the one workgroup that owns the sole 3D
            # intersection. Exercise the same narrow and wide kernels as AddSweepCandidates.
            entry = "test_wide_sweep_tail" if wide else "test_prefix_sweep_tail"
            body = "emitSweepPairs64<false>(id);" if wide else "emitSweepPairs<false>(id);"
            source = ('#include "broadphase.slang"\n[shader("compute")] [numthreads(64, 1, 1)]\n'
                      f'void {entry}(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {{\n'
                      f'    id.x += sweepSettings[0].x; {body}\n}}\n')
            contracts.run(entry, source, data)
            assert contracts.read(data[10])[0] == 1
            np.testing.assert_array_equal(contracts.read(data[11])[:2], (count - 2, count - 1))
    finally:
        contracts.close()


def test_avbd_acceleration_history_tracks_accepted_velocity(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        dt = np.float32(.02)
        free, hinge = (0, 0, 0, 1), (3, 7, 6, 2)
        dimensions = np.array([[8, 7, 3, 1], [0, 0, 0, 0]], np.uint32)
        joints = np.zeros((1, 3, 4), np.uint32)
        joints[0, 0] = free
        bodies = np.zeros((3, 9, 4), np.uint32)
        bodies[:, 1, 0] = [0, 1, 2]
        bodies[0, 1, 1] = 3
        bodies[1, 1, 3] = 1  # Freeze world X, clamp the COM and spin speeds.
        bodies.view(np.float32)[1, 4, 0] = .3
        limits = np.zeros((3, 4), np.float32)
        limits[1, 2:] = (1, 2)
        initial = np.array([1, -2, 0, 0, 0, 1, -1], np.float32)
        poses = np.array([0, 0, 0, 1, 0, 0, 0, .1], np.float32)
        displacement = np.zeros((7, 2), np.float32)
        displacement[:6, 0] = [.1, .1, 0, 0, 0, .12]
        buffer = contracts.buffer
        velocity, position, history = buffer(initial), buffer(poses), buffer(np.zeros_like(initial))
        properties = buffer(bodies)
        statuses = buffer(np.zeros(1, np.uint32))
        contracts.run("advance_avbd_scene_contact_position", '#include "euler.slang"\n', {
            0: buffer(dimensions), 1: buffer(joints), 2: buffer(np.array([dt])), 4: velocity,
            5: position, 6: history, 15: statuses, 17: properties, 18: buffer(limits), 26: buffer(displacement),
        })
        def check_history():
            accepted = contracts.read(velocity, np.float32)
            np.testing.assert_allclose(contracts.read(history, np.float32), (accepted-initial)/dt,
                                       rtol=2e-6, atol=2e-5)
            return accepted

        np.testing.assert_allclose(check_history()[5], 2, rtol=2e-6)

        # One free body and one reduced hinge receive a TOI correction in the same substep.
        table = np.zeros((14, 4), np.uint32)
        table[1] = (8, 7, 3, 2)
        table[3, 2] = 8
        table[5:8, :2] = [(0xffffffff, 0xffffffff), (0, 0), (0xffffffff, 6)]
        table[8], table[11] = free, hinge
        motion = np.zeros((3, 4, 4), np.float32)
        motion[:, 0, 3] = 1  # World finished, both bodies received an impact.
        motion[0, 2, 3] = dt
        motion[:, 1, 0] = 1
        motion[1, 2, 0] = -4
        work = np.zeros(8+10*7, np.float32)
        work[8+6] = 3.5
        data = {9: properties, 10: buffer(table), 11: position, 12: velocity, 14: buffer(motion),
                16: statuses, 23: buffer(np.zeros((3, 4), np.uint32)), 30: buffer(work), 36: history}
        for entry in ("publish_scene_ccd", "publish_reduced_scene_ccd"):
            contracts.run(entry, '#include "scene_ccd.slang"\n', data)
        np.testing.assert_array_equal(check_history(), [-4, 0, 0, 0, 0, 0, 3.5])
    finally:
        contracts.close()


def test_avbd_history_only_commits_accepted_fixed_worlds(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds, capacity, joint_slots = 3, 1, 32
        hard = 1 + capacity + _AVBD_HISTORY_WORDS_PER_CONTACT * capacity
        stride = hard + 1 + 3 * joint_slots + 2
        settings = np.zeros((worlds + 4, 4), np.uint32)
        settings[0], settings[1] = (1, capacity, capacity, 1), (1, 6, worlds, 128)
        settings[worlds + 3] = (0, 1, joint_slots, 2)
        rows = np.zeros((worlds, 12), np.uint32)
        rows[:, 10:] = (1, 0x80000000)  # Bilateral hard joint row, persistent slot zero.
        canonical = np.zeros((worlds, stride), np.uint32)
        canonical[:, hard:hard + 2] = 1  # Epoch and its active joint slot.
        canonical.view(np.float32)[:, hard + 2] = [10, 20, 30]
        canonical.view(np.float32)[:, hard + 3] = 100
        stage = np.zeros(worlds * (stride + 1), np.uint32)
        stage[-worlds:] = 97
        gate = np.array([1, 0xffffffff, 1], np.uint32)
        state = np.zeros((worlds, 4), np.float32)
        state[:, 1] = 1
        source = '#include "contact_avbd_dual.slang"\n'
        data = {0: contracts.buffer(settings), 1: contracts.buffer(gate), 2: contracts.buffer(rows),
                3: contracts.buffer(np.zeros((1, 2), np.uint32)), 9: contracts.buffer(np.zeros((1, 2), np.float32)),
                5: contracts.buffer(np.zeros((worlds, 40), np.uint32)), 6: contracts.buffer(state),
                7: contracts.buffer(stage), 8: contracts.buffer(np.zeros((worlds, 16), np.float32)),
                14: contracts.buffer(canonical), 16: contracts.buffer(np.array([32, 0, 0], np.uint32)),
                60: contracts.buffer(np.array([1, 0, 1], np.uint32))}
        data[15] = data[1]

        def run(entry):
            contracts.run("avbd_" + entry, source, data, worlds=worlds)

        def publish(values):
            state[:, 2] = values
            data[6].set_bytes(state.tobytes())
            run("publish_substep_history")
            run("publish_substep_history_header")

        def check_warm(expected):
            state[:, 2] = 0
            data[6].set_bytes(state.tobytes())
            run("warm_substep_contacts")
            forces = contracts.read(data[6], np.float32).reshape(worlds, 4)[:, 2]
            np.testing.assert_allclose(forces, np.asarray(expected) * (.99 * .999), rtol=2e-6)

        run("begin_history")
        check_warm([10, 0, 30])
        publish([11, 99, 31])
        np.testing.assert_array_equal(contracts.read(data[14]).reshape(worlds, stride), canonical)
        check_warm([11, 0, 31])
        run("gate_history_after_ccd")
        publish([12, 99, 32])
        committed = contracts.read(data[14]).reshape(worlds, stride)
        np.testing.assert_array_equal(committed[:2], canonical[:2])
        assert committed[2, hard] == 2
        np.testing.assert_array_equal(contracts.read(data[7])[-worlds:], [1, 97, 2])
        data[1].set_bytes(gate.tobytes())
        run("begin_history")
        check_warm([10, 0, 32])
        publish([13, 99, 33])
        check_warm([13, 0, 33])
        publish([14, 99, 34])
        np.testing.assert_array_equal(contracts.read(data[14]).reshape(worlds, stride)[:, hard], [2, 1, 3])
        run("begin_history")
        check_warm([14, 0, 34])
    finally:
        contracts.close()


def test_avbd_warm_predicts_separation_at_the_contact_witness(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # Gap is sampled after prescribed motion. Columns describe dynamic bodies only.
        # Each case gives (gap, v_relative, n·dx_free, skin, proximity, should_keep).
        cases = [
            (.00006, .003, -.003864, .0001, False, True),  # Gravity overcomes slight opening.
            (.00008, .003, .00006, .0001, False, False),   # Wall, gravity is tangential.
            (.00008, .003, -.001902, .0001, False, True),  # Inclined surface, half gravity along n.
            (-.0004, 1.0, .016076, .0001, False, False),   # Outgoing rebound escapes penetration.
            (0.0, 0.0, .002, .0001, False, False),        # External force separates from rest.
            (.00006, .5, 0.0, .0001, False, True),        # Receding support endpoint still within skin.
            (-.0004, -.5, 0.0, .0001, False, True),       # Advancing support already overlaps.
            (.001, -.5, 0.0, .0001, True, False),        # Advancing support's endpoint still short.
            (.00004, .01, 0.0, .0001, False, True),       # Both bodies share the same free translation.
            (.001, -.02, -.0004, .0001, True, False),     # Speculative endpoint stays separated.
            (.001, -.10, -.002, .0001, True, True),       # Speculative endpoint reaches surface.
            (.00005, 0.0, 0.0, 0.0, False, False),       # Zero-skin material.
            (.00003, 0.0, 0.0, .00003, False, True),     # Narrow material skin, exactly at boundary.
            (.00004, 0.0, 0.0, .00003, False, False),    # Outside this material's skin.
        ]
        count = len(cases)
        settings = np.zeros((count+4, 4), np.uint32)
        settings[0], settings[1] = (2, 1, 1, 2), (0, 2, count, 0)
        settings.view(np.float32)[2:2+count, 0] = .02
        rows = np.zeros((count, 12), np.uint32)
        rows[:, 1], rows[:, 11] = 2, 1
        columns = np.zeros((count, 2, 2), np.uint32)
        columns[:, :, 0] = (0, 1)
        columns.view(np.float32)[:, :, 1] = (-1, 1)
        motion = np.zeros((count, 2, 2), np.float32)
        contacts = np.zeros((count, 40), np.uint32)
        contacts[:, 32:36] = (0, 1, 1, 1)
        contacts[:, 37:] = 0xffffffff
        contacts.view(np.float32)[:, [0, 5, 8, 14]] = 1
        states = np.zeros((count, 4), np.float32)
        states[:, 1] = 100
        frames = np.zeros((count, 2, 4, 4), np.float32)
        frames[:, :, 1:, :3] = np.eye(3)
        source = '#include "contact_avbd_dual.slang"\n'
        data = {slot: contracts.buffer(array) for slot, array in (
            (0, settings), (1, np.ones(count, np.uint32)), (2, rows), (3, columns), (5, contacts), (6, states),
            (7, np.zeros((count, 2 + _AVBD_HISTORY_WORDS_PER_CONTACT + 2 * frames.shape[1]), np.uint32)),
            (8, frames), (9, motion))}
        contracts.run('avbd_warm_contacts', source, data, worlds=count)
        states[:, 2] = 10
        data[6].set_bytes(states.tobytes())
        for entry in ('avbd_publish_history', 'avbd_publish_history_header'):
            contracts.run(entry, source, data, worlds=count)
        states[:, 2] = 0
        for i, (gap, speed, travel, skin, proximity, keep) in enumerate(cases):
            rows.view(np.float32)[i, [4, 6]] = (gap, speed)
            contacts[i, 35] = 5 if proximity else 1
            contacts.view(np.float32)[i, 15] = skin
            # The initial solve iterate is deliberately on the opposite side of the surface.
            motion[i, 1, 0] = 1 if keep else -1
            motion[i, :, 1] = (.001, .001 + travel)
        for slot, array in ((2, rows), (5, contacts), (6, states), (9, motion)):
            data[slot].set_bytes(array.tobytes())
        contracts.run('avbd_warm_contacts', source, data, worlds=count)
        actual = contracts.read(data[6], np.float32).reshape(count, 4)[:, 2]
        np.testing.assert_allclose(actual, [10*.99*.999*case[-1] for case in cases], rtol=2e-6)
    finally:
        contracts.close()


def test_avbd_warm_across_mesh_seams_preserves_exclusive_support(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # Each point specifies mesh leaf, local x, mesh identity, normal and opening gap.
        reference = (7, 1., 1, (0., 1.), 0.)
        seam = (8, 1.01, 1, (0., 1.), 0.)
        worlds = [
            ((seam,), (10.,), False),
            (((8, 1.01, 1, (.04, np.sqrt(1 - .04**2)), 0.),), (0.,), False),
            (((8, 1.01, 2, (0., 1.), 0.),), (0.,), False),
            (((8, 1.01, 1, (0., 1.), .001),), (0.,), False),
            (((8, 1.25, 1, (0., 1.), 0.),), (0.,), False),
            (((7, 1.02, 1, (0., 1.), 0.), seam), (10., 0.), False),
            (((8, 1.02, 1, (0., 1.), 0.), (9, 1.01, 1, (0., 1.), 0.)), (0., 10.), False),
            (((8, 1.01, 1, (0., 1.), 0.), (9, 1.01, 1, (0., 1.), 0.)), (0., 0.), False),
            ((seam,), (0.,), True),
        ]
        n = len(worlds)
        capacity = 2
        settings = np.zeros((n + 4, 4), np.uint32)
        settings[0], settings[1] = (3, capacity, capacity, 2 * capacity), (0, 12, n, 0)
        settings.view(np.float32)[2:2 + n, 0] = .02
        frames = np.zeros((n, 3, 4, 4), np.float32)
        frames[:, :, 1:, :3] = np.eye(3)
        rows = np.zeros((n, capacity, 12), np.uint32)
        columns = np.zeros((n, 2 * capacity, 2), np.uint32)
        columns.view(np.float32)[:, :, 1] = 1.
        columns[-1, 1::2, 0] = 6
        points = np.zeros((n, capacity, 40), np.uint32)
        states = np.zeros((n, capacity, 4), np.float32)
        counts = np.zeros(n, np.uint32)
        motion = np.zeros((n, 12, 2), np.float32)
        acceleration = np.zeros((n, 12), np.float32)
        history = np.zeros((n, 1 + capacity + _AVBD_HISTORY_WORDS_PER_CONTACT * capacity + 2 * 3), np.uint32)
        data = {slot: contracts.buffer(array) for slot, array in (
            (0, settings), (1, counts), (2, rows), (3, columns), (5, points), (6, states),
            (7, history), (8, frames), (9, motion), (17, acceleration), (18, acceleration))}
        source = '#include "contact_avbd_dual.slang"\n'

        def fill(samples, previous):
            rows.fill(0)
            states.fill(0)
            states[:, :, 1] = 100
            points.fill(0)
            for world, (witnesses, _, two_blocks) in enumerate(samples):
                counts[world] = len(witnesses)
                for i, (leaf, x, mesh, normal, gap) in enumerate(witnesses):
                    points[world, i, 32:] = (0, mesh, 1, 1, i, 0xffffffff, 0xffffffff, leaf)
                    points.view(np.float32)[world, i, [0, 4, 5]] = (x, *normal)
                    rows[world, i, :3] = (2 * i, 1 + int(two_blocks), i)
                    rows[world, i, 11] = 1
                    rows.view(np.float32)[world, i, 4] = gap
                    states[world, i, 2] = 10. if previous else 0.
            for slot, array in ((1, counts), (2, rows), (5, points), (6, states)):
                data[slot].set_bytes(array.tobytes())

        fill([((reference,), (), world[2]) for world in worlds], previous=True)
        for entry in ("avbd_publish_history", "avbd_publish_history_header"):
            contracts.run(entry, source, data, worlds=n)
        fill(worlds, previous=False)
        contracts.run("avbd_warm_independent_contacts", source, data, worlds=n)
        output = contracts.read(data[6], np.float32).reshape(n, capacity, 4)
        for i, (witnesses, expected, _) in enumerate(worlds):
            np.testing.assert_array_equal(output[i, :len(witnesses), 2], expected)
    finally:
        contracts.close()


def test_avbd_warm_matches_unique_material_points_across_clipping_order(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        capacity = 16
        row_capacity = 3 * capacity
        settings = np.zeros((5, 4), np.uint32)
        settings[0] = (3, capacity, row_capacity, 0)
        settings[1, 2] = 1
        settings.view(np.float32)[2, 0] = .02
        frames = np.zeros((3, 4, 4), np.float32)
        frames[:, 1:, :3] = np.eye(3)
        rows = np.zeros((row_capacity, 12), np.uint32)
        contacts = np.zeros((capacity, 40), np.uint32)
        state = np.zeros((row_capacity, 4), np.float32)
        data = {slot: contracts.buffer(array) for slot, array in (
            (0, settings), (1, np.zeros(1, np.uint32)), (2, rows), (5, contacts), (6, state),
            (7, np.zeros(1 + row_capacity + _AVBD_HISTORY_WORDS_PER_CONTACT * capacity + 2 * len(frames), np.uint32)),
            (8, frames),
            (3, np.zeros((1, 2), np.uint32)), (9, np.zeros((1, 2), np.float32)))}
        source = '#include "contact_avbd_dual.slang"\n'

        def contact(subshape, point, ordinal=0, dim=1, subshape_a=0, geom_b=1, normal=1, distance=0, gap=0,
                    geom_a=0):
            return subshape, point, ordinal, dim, subshape_a, geom_a, geom_b, normal, distance, gap

        def prepare(points):
            rows.fill(0)
            contacts.fill(0)
            state.fill(0)
            state[:, 1] = 1
            starts = []
            row = 0
            for i, (subshape, x, ordinal, dim, subshape_a, geom_a, geom_b, normal, distance, gap) in enumerate(points):
                starts.append(row)
                # Atomic narrow-phase slots can have any order; rows are sorted by geom, subshape B, ordinal.
                slot = capacity - 1 - i
                c = contacts[slot]
                c[32:] = (geom_a, geom_b, dim, 1, ordinal, 0xffffffff, subshape_a, subshape)
                cf = c.view(np.float32)
                cf[:4], cf[5], cf[8], cf[14], cf[24] = (x, distance / 2, 0, distance), normal, 1, 1, .8
                for lane in range(dim):
                    rows[row, 2:4] = (slot, lane)
                    rows[row, 10:] = (0 if lane == 0 else 6, dim)
                    rows.view(np.float32)[row, 4] = gap
                    row += 1
            for slot, array in ((1, np.array([row], np.uint32)), (2, rows), (5, contacts), (6, state)):
                data[slot].set_bytes(array.tobytes())
            contracts.run("avbd_warm_contacts", source, data)
            return np.asarray(starts, dtype=int)

        old = [contact(1, 1, dim=3), contact(1, -1, 1), contact(2, 1), contact(2, 1.01, 1),
               contact(3, 1), contact(4, 1), contact(5, 1), contact(6, 1), contact(7, 1),
               contact(8, 1), contact(10, 1), contact(11, 1), contact(12, 1)]
        starts = prepare(old)
        state[starts, 2] = np.arange(1, len(old) + 1) * 10
        state[starts, 1] = 200
        state[1:3, 2] = (2, -3)
        data[6].set_bytes(state.tobytes())
        for entry in ("avbd_publish_history", "avbd_publish_history_header"):
            contracts.run(entry, source, data)

        current = [contact(1, -1), contact(1, 1, 1, dim=3),  # Swapped clipping order.
                   contact(2, 1), contact(2, 1.01, 1),      # Two close witnesses each keep their own reaction.
                   contact(3, .99, dim=3), contact(3, 1.01, 1),  # Two equally near points.
                   contact(4, 1, subshape_a=1),
                   contact(5, .999), contact(5, 1.02, 1),   # Only the nearest point keeps the prior reaction.
                   contact(6, 1, normal=-1),
                   contact(7, 1, gap=.1), contact(8, 1, distance=.2),  # Only A still agrees.
                   contact(9, 1), contact(11, 1), contact(12, 1, geom_b=2)]
        starts = prepare(current)
        output = contracts.read(data[6], np.float32).reshape(-1, 4)
        discount = .99 * .999
        expected = np.array([20, 10, 30, 40, 0, 0, 0, 70, 0, 0, 0, 0, 0, 120, 0])
        np.testing.assert_allclose(output[starts, 2], expected * discount, rtol=2e-6)
        np.testing.assert_allclose(output[starts, 1], np.where(expected > 0, 200 * .999, 1), rtol=2e-6)
        np.testing.assert_allclose(output[starts[1]+1:starts[1]+3, 2], np.array([2, -3]) * discount, rtol=2e-6)
        contracts.run("avbd_publish_history", source, data)
        contracts.run("avbd_publish_history_header", source, data)
        prepare([contact(10, 1)])  # The old point was absent from the accepted intervening step.
        assert contracts.read(data[6], np.float32).reshape(-1, 4)[0, 2] == 0

        # Both ranges start valid. A geometry can disappear while its old row is
        # now occupied by another geometry in an equally large publication.
        initial = [contact(1, 1), contact(1, 1, geom_a=1, geom_b=2)]
        for points, forces in ((initial, (14., 23.)), ([contact(1, 1), contact(2, 1)], (31., 47.))):
            prepare(points)
            state[:2, 2] = forces
            data[6].set_bytes(state.tobytes())
            contracts.run("avbd_publish_history", source, data)
            contracts.run("avbd_publish_history_header", source, data)
            prepare(initial)
            last_force = forces[1] if points is initial else 0.
            np.testing.assert_allclose(contracts.read(data[6], np.float32).reshape(-1, 4)[:2, 2],
                                       np.array([forces[0], last_force]) * discount, rtol=2e-6)

        # The clipping point advances by 3 cm each step. Its third sample is
        # still close to the previous witness, but has left the first anchor's
        # matching neighborhood.
        for x, expected_force, stick in ((1., 0., True), (1.03, 37., True), (1.06, 37., False), (1.09, 37., True)):
            prepare([contact(15, x, dim=3)])
            output = contracts.read(data[6], np.float32).reshape(-1, 4)
            np.testing.assert_allclose(output[0, 2], expected_force * discount, rtol=2e-6)
            output[0, 2:4] = (37., float(stick))
            data[6].set_bytes(output.tobytes())
            contracts.run("avbd_publish_history", source, data)
            contracts.run("avbd_publish_history_header", source, data)

        # Keep the whole resting reaction. An impact attenuates both axes by the same factor.
        settings[0, 3], settings[1, 1] = 2, 12
        data[0].set_bytes(settings.tobytes())
        columns = np.zeros((2, 2), np.uint32)
        columns[:, 0] = (1, 7)
        columns.view(np.float32)[:, 1] = (-1., 1.)
        data[3] = contracts.buffer(columns)
        data[9] = contracts.buffer(np.zeros((12, 2), np.float32))
        data[17] = contracts.buffer(np.zeros(12, np.float32))
        acceleration = np.zeros(12, np.float32)
        data[18] = contracts.buffer(acceleration)
        prepare([contact(16, 1., dim=3)])
        rows[0, 1] = 2
        data[2].set_bytes(rows.tobytes())
        reaction = np.array([37., 15., -12.], np.float32)
        state[:3, 2] = reaction
        state[0, 3] = 1.
        data[6].set_bytes(state.tobytes())
        contracts.run("avbd_publish_history", source, data)
        contracts.run("avbd_publish_history_header", source, data)
        for shock, retained in ((0., 1.), (.05, 1. / 1.015), (.5, .4), (1.5, 1. / 14.5)):
            acceleration[7] = shock
            data[18].set_bytes(acceleration.tobytes())
            state.fill(0)
            state[:, 1] = 1.
            data[6].set_bytes(state.tobytes())
            contracts.run("avbd_warm_independent_contacts", source, data)
            warmed = contracts.read(data[6], np.float32).reshape(-1, 4)[:3]
            np.testing.assert_allclose(warmed[:, 2], reaction * retained, rtol=2e-6)
    finally:
        contracts.close()


def test_avbd_sticking_rows_use_material_anchor_velocity_and_lever_arm(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        settings = np.array([(3, 3, 9, 12), (4, 2, 1, 0), (0, 0, 0, 0)], np.uint32)
        settings.view(np.float32)[2, 0] = .02
        topology = np.array([(1, 0xffffffff, 0, 0), (2, 0xffffffff, 0, 0), (3, 0, 0, 0),
                             (0xffffffff, 0, 0, 0), (0, 1, 0, 0), (1, 2, 0, 0), (0xffffffff, 3, 0, 0)],
                            np.uint32)
        columns = np.zeros((12, 2), np.uint32)
        columns[:, 0] = (1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0)
        columns.view(np.float32)[:, 1] = .25
        rows = np.zeros((9, 12), np.uint32)
        rows[:, 0:2] = ((0, 2), (2, 2), (4, 2), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1))
        rows[:, 2] = np.repeat(np.arange(3), 3)
        rows[:, 3] = np.tile((0, 1, 2), 3)
        rows[:, 10] = np.tile((0, 6, 6), 3)
        rows[:, 11] = 3
        rows.view(np.float32)[1::3, 6:8] = (.12, -6.)
        contact = np.zeros((3, 40), np.uint32)
        contact[:, 32:36] = ((0, 1, 3, 1), (0, 2, 3, 1), (0, 2, 3, 1))
        contact.view(np.float32)[:, [4, 9, 14]] = 1
        frames = np.zeros((3, 4, 4), np.float32)
        frames[:, 1:, :3] = np.eye(3)
        dofs = np.zeros((2, 8), np.uint32)
        dofs[:, 1] = 0xffffffff
        centered = np.zeros((2, 8), np.float32)
        centered[:, 2] = 1
        prescribed = np.zeros(12, np.uint32)
        prescribed.view(np.float32)[6] = 2.
        prescribed[11] = 8
        state = np.zeros((9, 4), np.float32)
        state[[0, 3], 3] = 1
        state[4, 0] = .004
        history = np.zeros(1 + 9 + _AVBD_HISTORY_WORDS_PER_CONTACT * 3 + 2 * len(frames), np.float32)
        end = len(history) - 2 * len(frames)
        history[end - 6 * 3:end] = (.05, 0., 0., -.025, .01, 0., .04, 0., 0., .03, -.02, 0.,
                                     .09, 0., 0., .07, .02, 0.)
        data = {slot: contracts.buffer(array) for slot, array in (
            (0, settings), (1, np.array([9], np.uint32)), (4, np.array([.3, -.4], np.float32)),
            (5, contact), (6, state), (7, history), (8, frames), (25, topology), (26, dofs), (27, centered),
            (28, prescribed), (29, np.array([7], np.uint32)), (30, rows), (31, columns),
        )}
        contracts.run("avbd_rebase_prescribed_friction", '#include "contact_avbd_dual.slang"\n', data)
        expected_columns = columns.copy()
        expected_columns.view(np.float32)[[2, 3, 7], 1] += (-.025, -.05, -.04)
        np.testing.assert_allclose(contracts.read(data[31], np.float32).reshape(12, 2)[:, 1],
                                   expected_columns.view(np.float32)[:, 1], atol=1e-7)
        actual = contracts.read(data[30]).reshape(9, 12)
        unaffected = [0, 3, 6, 7, 8]
        np.testing.assert_array_equal(actual[unaffected], rows[unaffected])
        np.testing.assert_array_equal(actual.view(np.float32)[[2, 5], 6:8], np.zeros((2, 2)))
        np.testing.assert_allclose(actual.view(np.float32)[[1, 4], 6:8],
                                   [[.115, -5.75], [.168, -8.4]], atol=1e-6)
        actual_state = contracts.read(data[6], np.float32).reshape(9, 4)
        state[[1, 4], 0] = (.0001, .004948)
        np.testing.assert_allclose(actual_state, state, atol=1e-7)
    finally:
        contracts.close()


_PUBLISH_CONTACT_CONTRACT = '''#include "collision_geometry.slang"
#include "contact_publish.slang"
[[vk::binding(63,0)]] StructuredBuffer<float4> inputs;
[shader("compute")][numthreads(1,1,1)]
void publishContactContract(uint3 id : SV_DispatchThreadID) {
    ContactMaterial m;
    m.parameters=float4(0,.02,1,0); m.reference=float4(.004,1,0,0);
    m.impedance=float4(.93,.97,.001,.5); m.friction=float4(.6,.005,.0001,0);
    m.extra=float4(2,.0001,inputs[0].z,0); m.dimensions=int4(3,0,1,1);
    uint4 pair=uint4(0,1,asuint(-1),NoIndex);
    if(inputs[0].w!=0) { pair=uint4(0,1,asuint(OverlapTrigger),0); m.parameters.y=0; }
    ContactBasis basis={float3(0,1,0),float3(1,0,0),float3(0,0,1)};
    bool emittedSupport = false;
    writeContact(0,pair,0,inputs[0].x,float3(0),basis,m,1,emittedSupport);
}
'''

_EMIT_CONTACT_CONTRACT = '''#include "contact_constraints.slang"
[[vk::binding(63,0)]] RWStructuredBuffer<uint4> contract;
[shader("compute")][numthreads(1,1,1)]
void emitContactContract(uint3 id : SV_DispatchThreadID) {
    Contact c=contacts[0];
    uint2 size=measureContactRows<true>(0,c,true);
    contract[0]=uint4(size,0,0);
    if(size.x!=0) emitContactRows<false>(0,0,uint4(0,size.x,0,size.y),c);
}
'''


def test_scene_speculative_contacts_limit_closing_without_gap_friction(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        settings = np.zeros((5, 4), dtype=np.uint32)
        settings[0] = (2, 1, 3, 18)
        settings[1] = (3, 6, 1, 1 | 16 | 32 | 128)
        settings.view(np.float32)[2] = (.02, 1 / 3, 1.e-6, .01)
        settings.view(np.float32)[3, 3] = .05
        settings.view(np.float32)[4, 0] = 10
        topology = np.zeros((5, 4), dtype=np.uint32)
        topology[0, 0], topology[1, 0] = 1, 2
        topology[2], topology[3] = (0xffffffff, 0, 0, 3), (0xffffffff, 1, 0, 1)
        topology[4] = (5, 2, np.array([1 / .35], np.float32).view(np.uint32)[0], 1)
        dofs = np.zeros((6, 8), dtype=np.uint32)
        dofs[:, 0] = 2
        dofs[:, 1] = [0xffffffff, 0, 1, 2, 3, 4]
        motion = np.zeros((6, 8), dtype=np.float32)
        for axis in range(3):
            motion[axis, 4 + axis] = motion[axis + 3, axis] = 1
        centers = np.zeros((3, 4), dtype=np.float32)
        centers[2, 1] = .115
        activity = np.zeros((3, 4), dtype=np.uint32)
        activity[:, 1] = 0xffffffff
        publish_settings = np.zeros((2, 4), dtype=np.uint32)
        publish_settings[0], publish_settings[1] = (2, 1, 1, 0), (0, 0, 1, 0)
        # Gap, normal velocity, restitution, restitution threshold, trigger, expected rows/reference.
        cases = ((.002, 0, 0, 2, False, 1, -5), (.002, -.2, 0, 2, False, 1, 5),
                 (.002, .2, 0, 2, False, 1, -15), (.019, 0, 0, 2, False, 1, -47.5),
                 (.019, -2.5, .8, 2, False, 1, 225), (.019, -.5, .8, .1, False, 1, -22.5),
                 (-.002, 0, 0, 2, False, 3, .05), (-.002, -5, .8, 2, False, 3, 450),
                 (-.002, 0, 0, 2, True, 0, None), (.002, 0, 0, 2, True, None, None),
                 (.03, 0, 0, 2, False, None, None))
        for gap, velocity, restitution, threshold, trigger, expected_rows, expected_reference in cases:
            publish_settings.view(np.float32)[1, 1] = threshold
            contact = contracts.buffer(np.zeros(40, np.uint32))
            count = contracts.buffer(np.zeros(1, np.uint32))
            contracts.run("publishContactContract", _PUBLISH_CONTACT_CONTRACT, {
                0: contracts.buffer(publish_settings), 6: contact, 7: count,
                63: contracts.buffer(np.array([[gap, velocity, restitution, trigger]], np.float32)),
            })
            assert int(contracts.read(count)[0]) == (expected_rows is not None)
            if expected_rows is None:
                continue
            record = contracts.read(contact)
            assert ((record[35] & 5) == 0) == trigger
            assert bool(record[35] & 8) == (expected_rows == 3)
            assert record[34] == (1 if gap > .0001 and not trigger else 3)
            velocity_vector = np.zeros(6, np.float32)
            velocity_vector[1] = velocity
            rows = contracts.buffer(np.zeros(36, np.uint32))
            span = contracts.buffer(np.zeros(4, np.uint32))
            contracts.run("emitContactContract", _EMIT_CONTACT_CONTRACT, {
                0: contracts.buffer(settings), 1: contact, 3: contracts.buffer(topology),
                4: contracts.buffer(dofs), 7: rows, 8: contracts.buffer(np.zeros(36, np.uint32)),
                9: contracts.buffer(motion), 10: contracts.buffer(centers),
                11: contracts.buffer(velocity_vector), 25: contracts.buffer(activity), 63: span,
            })
            assert int(contracts.read(span)[0]) == expected_rows
            table = contracts.read(rows).reshape(3, 12)
            if expected_reference is not None:
                np.testing.assert_allclose(table.view(np.float32)[0, 7], expected_reference, rtol=2.e-6, atol=1.e-5)
            if expected_rows == 1:
                np.testing.assert_array_equal(table[1:], 0)
    finally:
        contracts.close()


@pytest.mark.parametrize(("joint_kind", "joint_role"), [(1, 0x80000000), (3, 0)])
def test_rigid_contact_columns_match_sparse_columns(tmp_path, engine, joint_kind, joint_role):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds, row_capacity, column_capacity, contact_capacity = 2, 5, 49, 2
        hard_capacity = 11
        pairs = (column_capacity + 1) // 2
        settings = np.zeros((worlds + 5, 4), np.uint32)
        settings[0] = 0, contact_capacity, row_capacity, column_capacity
        settings[1] = 0, 18, worlds, 512
        settings[worlds + 4, 0] = hard_capacity
        counts = np.tile(np.array([5, 47], np.uint32), (worlds, 1))
        rows = np.zeros((worlds, row_capacity, 12), np.uint32)
        rows[:, :, 10:] = ((0, 3), (6, 3), (6, 3), (0, 1), (joint_kind, joint_role))
        packed = np.zeros((worlds, pairs + contact_capacity + hard_capacity, 2), np.uint32)
        expected = np.zeros((worlds, column_capacity, 2), np.uint32)
        for world, endpoints in enumerate(((2, 0, 1), (1, 0, 2))):
            first, second, single = endpoints
            rows[world, :, :4] = ((0, 12, 1, 0), (12, 12, 1, 1), (24, 12, 1, 2), (36, 6, 0, 0), (42, 5, 0, 0))
            packed[world, pairs] = single, np.float32(-1).view(np.uint32)
            packed[world, pairs + 1] = first, np.float32(second).view(np.uint32)
            coefficients = (np.arange(42, dtype=np.float32) - 20) * (world + 1)
            coefficients[0] = -0.0
            values = coefficients.view(np.uint32)
            packed[world, :21] = values.reshape(-1, 2)
            dofs = np.arange(5, -1, -1)
            expected[world, :36, 0] = np.tile(np.r_[6 * first + dofs, 6 * second + dofs], 3)
            expected[world, 36:42, 0] = 6 * single + dofs
            expected[world, :42, 1] = values
            # A joint block crosses the end of its compact world's sparse suffix.
            expected[world, 42:47, 0] = (9, 8, 6, 2, 0)
            expected[world, 42:47, 1] = values[:5]
            suffix = pairs + contact_capacity + (np.arange(42, 47) % hard_capacity)
            packed[world, suffix] = expected[world, 42:47]
        bound = {
            0: contracts.buffer(settings), 2: contracts.buffer(counts), 3: contracts.buffer(rows),
            4: contracts.buffer(packed), 25: contracts.buffer(np.zeros_like(expected)),
        }
        contracts.run("capture_rigid_contact_columns", '#include "constraint_transpose.slang"\n', bound)
        np.testing.assert_array_equal(contracts.read(bound[25]).reshape(expected.shape), expected)

        def dense_rows(config, storage):
            dense = {
                0: contracts.buffer(config), 1: bound[3], 2: storage,
                12: contracts.buffer(np.full(worlds, row_capacity, np.uint32)),
                13: contracts.buffer(np.zeros((worlds, row_capacity, 4), np.uint32)),
                14: contracts.buffer(np.zeros((worlds, row_capacity, 12), np.uint32)),
                20: contracts.buffer(np.zeros((worlds, row_capacity, 4), np.uint32)),
                21: contracts.buffer(np.zeros(worlds, np.uint32)),
            }
            contracts.run("avbd_pack_dense_rows", '#include "contact_avbd_primal.slang"\n', dense, worlds=worlds)
            return (contracts.read(dense[13]), contracts.read(dense[14], dtype=np.float32),
                    contracts.read(dense[21]))

        sparse_settings = settings.copy()
        sparse_settings[1, 3] = 0
        dense = dense_rows(settings, bound[4])
        reference = dense_rows(sparse_settings, bound[25])
        for actual, sparse in zip(dense, reference):
            np.testing.assert_array_equal(actual, sparse)
    finally:
        contracts.close()


def test_tape_transpose_orders_sparse_columns_per_world(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds, dofs, row_capacity, column_capacity = 3, 131, 4, 16
        settings = np.array([[0, 0, row_capacity, column_capacity], [0, dofs, worlds, 0]], np.uint32)
        # Same-DOF coefficients of both signs, explicit zeroes, a tile boundary, and an overflowing world.
        input_rows = [
            [[(130, -2), (0, 3), (130, 1)], [(64, 0), (130, 5)]],
            [[(65, 4), (3, -3)], [(3, 2), (3, 1)], [(3, 0), (64, 7)]],
            [],
        ]
        rows = np.zeros((worlds, row_capacity, 12), np.uint32)
        columns = np.zeros((worlds, column_capacity, 2), np.uint32)
        counts = np.zeros((worlds, 2), np.uint32)
        expected = np.zeros_like(columns)
        addresses = np.zeros((worlds, 2 * dofs + 1), np.uint32)
        for w, source in enumerate(input_rows):
            entries = [[] for _ in range(dofs)]
            at = 0
            for row, terms in enumerate(source):
                rows[w, row, :2] = at, len(terms)
                for dof, value in terms:
                    bits = np.float32(value).view(np.uint32)
                    columns[w, at] = dof, bits
                    at += 1
                    if value:
                        entries[dof].append((row, bits))
            counts[w] = len(source), at
            flat = [item for bucket in entries for item in sorted(bucket)]
            if flat:
                expected[w, :len(flat)] = flat
            end = np.cumsum(list(map(len, entries)), dtype=np.uint32)
            addresses[w, 1:dofs + 1] = addresses[w, dofs + 1:] = end
        counts[-1, 0] = row_capacity + 1
        slots = {0: contracts.buffer(settings), 2: contracts.buffer(counts), 3: contracts.buffer(rows),
                 4: contracts.buffer(columns), 23: contracts.buffer(np.full_like(addresses, 7)),
                 24: contracts.buffer(np.full_like(columns, 7))}
        entries = (("clear", (0, 23, 24), (addresses.size + 63) // 64),
                   ("count", (0, 2, 3, 4, 23), 1), ("prefix", (0, 23), worlds),
                   ("scatter", (0, 2, 3, 4, 23, 24), 1), ("sort", (0, 23, 24), (worlds * dofs + 63) // 64))
        for op, uses, groups in entries:
            contracts.run(op + "_tape_transpose", '#include "constraint_transpose.slang"\n',
                          {k: slots[k] for k in uses}, groups=groups)
        np.testing.assert_array_equal(contracts.read(slots[23]).reshape(addresses.shape), addresses)
        np.testing.assert_array_equal(contracts.read(slots[24]).reshape(expected.shape), expected)
    finally:
        contracts.close()


def test_avbd_separation_clears_sliding_and_angular_reactions(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # One-dimensional, sliding, sticking, torsion-only and rolling-only contacts.
        cases = [(1, 0, 0), (3, .5, .03), (3, .5, .0001), (4, 0, .03), (6, 0, .03)]
        count = sum(dim for dim, _, _ in cases)
        rows = np.zeros((count, 12), np.uint32)
        columns = np.zeros((count, 2), np.uint32)
        blocks = np.zeros((count, 4), np.uint32)
        blocks[:, 1] = 0xffffffff
        jacobians = np.zeros((count, 12), np.float32)
        initial = np.zeros((count, 4), np.float32)
        initial[:, 1] = 1000
        normals = []
        angular = []
        contacts = np.zeros((len(cases), 40), np.uint32)
        leaders = np.zeros((len(cases), 4), np.uint32)
        cursor = 0
        for source, (dim, mu, shear) in enumerate(cases):
            normals.append(cursor)
            leaders[source] = cursor, dim, np.float32(1.e10).view(np.uint32), np.float32(mu).view(np.uint32)
            contacts[source, 32:36] = (0, 1, dim, 1)
            contacts.view(np.float32)[source, [0, 5, 8, 14, 24]] = (1, 1, 1, 1, mu)
            for lane in range(dim):
                row = cursor + lane
                rows[row, :4] = row, 1, source, lane
                rows[row, 10:] = (0 if lane == 0 else 6), dim
                rows.view(np.float32)[row, 9] = mu if 0 < lane <= 2 else (.15 if lane > 2 else 0)
                columns[row, 0] = lane
                columns.view(np.float32)[row, 1] = 1
                jacobians[row, lane] = 1
                if lane > 0:
                    initial[row, 0] = shear if lane <= 2 else .04
                if lane > 2:
                    angular.append(row)
            cursor += dim
        displacement = np.zeros((6, 2), np.float32)
        state = contracts.buffer(initial)
        motion = contracts.buffer(displacement)
        settings = np.zeros((5, 4), np.uint32)
        settings[:2] = ((2, len(cases), count, count), (0, 6, 1, 0))
        frames = np.zeros((2, 4, 4), np.float32)
        frames[:, 1:, :3] = np.eye(3)
        data = {0: contracts.buffer(settings),
                1: contracts.buffer(np.array([count], np.uint32)), 2: contracts.buffer(rows),
                3: contracts.buffer(columns), 5: contracts.buffer(contacts), 6: state,
                7: contracts.buffer(np.zeros(1 + count + _AVBD_HISTORY_WORDS_PER_CONTACT * len(cases) +
                                             2 * len(frames), np.uint32)),
                8: contracts.buffer(frames), 9: motion,
                19: contracts.buffer(blocks), 20: contracts.buffer(jacobians),
                21: contracts.buffer(leaders), 22: contracts.buffer(np.array([len(leaders)], np.uint32))}
        source = '#include "contact_avbd_dual.slang"\n'
        for entry in ("avbd_update_dual", "avbd_update_leader_dual"):
            state.set_bytes(initial.tobytes())
            # Free motion seeds friction on cold contacts, but the primal iterate has separated.
            displacement[0] = (.1, -.01)
            motion.set_bytes(displacement.tobytes())
            contracts.run("avbd_warm_contacts", source, data)
            seeded = contracts.read(state, np.float32).reshape(count, 4)
            np.testing.assert_array_equal(seeded[normals, 2], 0)
            np.testing.assert_allclose(seeded[np.asarray(normals[1:3]) + 1, 3], 5)
            np.testing.assert_allclose(seeded[angular, 3], 1.5)
            contracts.run(entry, source, data)
            np.testing.assert_array_equal(contracts.read(state, np.float32).reshape(count, 4)[:, 2:], 0)

            state.set_bytes(initial.tobytes())
            for travel in (-.01, .1, .002):
                displacement[0, 0] = travel
                motion.set_bytes(displacement.tobytes())
                contracts.run(entry, source, data)
                result = contracts.read(state, np.float32).reshape(count, 4)
                if travel < 0:
                    np.testing.assert_allclose(result[normals, 2], 10)
                    np.testing.assert_allclose(result[angular, 2], -1.5)
                else:
                    np.testing.assert_array_equal(result[:, 2:], 0)
    finally:
        contracts.close()


def test_avbd_position_recovery_respects_scene_penetration_slop(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        count = 8
        settings = np.zeros((3, 4), np.uint32)
        settings[0:2] = ((2, count, count, count), (0, count * 6, 1, 0))
        settings.view(np.float32)[2, [0, 2]] = (.02, .002)
        rows = np.zeros((count, 12), np.uint32)
        rows.view(np.float32)[:, 4] = (.001, -.001, -.006, -.030, -.012, -.010, -.006, 0.)
        rows.view(np.float32)[4, 5] = .002
        rows.view(np.float32)[2:4, 9] = 4000.0
        rows[6:, 10] = (1, 2)  # Equality and limit.
        initial = np.tile(np.array([0., 1000., 2., 0.], np.float32), (count, 1))
        initial[:, 0] = (.001, 0., 0., -.020, -.004, -.025, .05, -.03)
        state = contracts.buffer(initial)
        projection = contracts.buffer(np.zeros_like(initial))
        endpoints = np.full((count, 4), 0xffffffff, np.uint32)
        endpoints[:, 0] = np.arange(count)
        endpoints[2, 1] = 4
        jacobian = np.zeros((count, 12), np.float32)
        jacobian[:, 0] = 1.
        jacobian[2, 6] = -1.
        motion = np.zeros((count, 6), np.float32)
        # Shallow separation, new penetration, old penetration, impact,
        # prescribed endpoint, full separation, equality and open limit.
        motion[:, 0] = (0., -.005, 0., .020, .003, .025, .01, .04)
        bindings = {0: contracts.buffer(settings), 1: contracts.buffer(np.array([count], np.uint32)),
                    2: contracts.buffer(rows), 6: state, 19: contracts.buffer(endpoints),
                    20: contracts.buffer(jacobian), 23: contracts.buffer(motion), 24: projection}
        contracts.run("avbd_stabilize_rows", '#include "contact_avbd_dual.slang"\n', bindings)
        solved = contracts.read(projection, np.float32).reshape(count, 4)
        np.testing.assert_allclose(solved[:, 0], [.003, -.004, -.007, -.008, -.009, .017, 0., .01], atol=1.e-7)
        expected_state = np.tile([1000., 0., 0.], (count, 1))
        expected_state[3, 0] = 4000.0
        np.testing.assert_array_equal(solved[:, 1:], expected_state)
        np.testing.assert_array_equal(contracts.read(state, np.float32).reshape(count, 4), initial)
    finally:
        contracts.close()


def test_avbd_overflow_packs_independent_components_in_body_order(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        for components in (2, 65):
            roots = np.arange(1, components + 1, dtype=np.uint32)
            middle = roots + components
            end = middle + components
            bodies, rows = 3 * components + 2, 3 * components + 1
            stride = 14 + bodies + 2 * rows
            settings = np.array([[bodies + 1, rows, rows, rows], [bodies + 1, 6 * bodies, 1, 0]], np.uint32)
            graph = np.zeros((stride + bodies, 4), np.uint32)
            graph[0, 1] = rows
            graph[14:14 + bodies, 0] = np.arange(bodies)
            graph[14:14 + bodies - 1, 1] = 1
            graph[15:14 + bodies, 2] = 0xffffffff  # Body 0 uses color 0.
            edges = graph[14 + bodies:14 + bodies + rows, 3]
            edges[:] = 0xffffffff
            edges[middle] = 0x80000000 | roots
            edges[roots] = 0x80000000 | end
            edges[end] = 0x80000000  # The color-0 body stays outside the components.
            grids = np.zeros((15, 4), np.uint32)
            parts = {0: contracts.buffer(settings), 7: contracts.buffer(graph), 8: contracts.buffer(grids)}
            contracts.run("pack_avbd_graph", '#include "contact_avbd_graph.slang"\n', parts)
            result = contracts.read(parts[7]).reshape(-1, 4)
            np.testing.assert_array_equal(result[13], [1, components, 0, 0])
            np.testing.assert_array_equal(result[15:15 + components, 3], roots)
            np.testing.assert_array_equal(result[stride + roots, 0], middle)
            np.testing.assert_array_equal(result[stride + middle, 0], end)
            np.testing.assert_array_equal(result[stride + end, 0], 0xffffffff)
            assert contracts.read(parts[8])[4 * 12] == components
    finally:
        contracts.close()


def test_avbd_primal_closing_open_rows_matches_scalar_minimum(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        # A released body starts 2 cm above the plane. Its free-flight target crosses it.
        dt = np.float32(.02)
        stiffness = 50000.
        mass = np.eye(6, dtype=np.float32)[np.tril_indices(6)]
        initial = np.zeros((6, 2), np.float32)
        initial[1] = (.02, -.02)
        for entry, color, count in (("avbd_primal_color", 0, 24), ("avbd_primal_overflow_components", 12, 2048)):
            # The overflow incidences cross the bit mask boundary even at a stride of 64.
            settings = np.zeros((5, 4), np.uint32)
            settings[0] = (2, count, count, 6 * count)
            settings[1] = (2, 6, 1, 0)
            settings[2, 0] = dt.view(np.uint32)
            graph = np.zeros((16 + 2 * count, 4), np.uint32)
            graph[1 + color, 1] = 1
            graph[14, 1] = count
            graph[15:15 + count, 0] = np.arange(count)
            graph[15:15 + count, 1] = 1
            graph[-1, 0] = 0xffffffff  # The single overflow body has no successor.
            blocks = np.zeros((count, 4), np.uint32)
            blocks[::2, 1] = blocks[1::2, 0] = 0xffffffff
            jacobians = np.zeros((count, 12), np.float32)
            jacobians[::2, 1] = jacobians[1::2, 7] = 1
            state = np.zeros((count, 4), np.float32)
            state[:, 1] = stiffness / count
            motion = contracts.buffer(initial)
            bound = {0: contracts.buffer(settings), 3: contracts.buffer(mass), 4: motion,
                     5: contracts.buffer(state), 6: contracts.buffer(graph),
                     10: contracts.buffer(np.array([color, 21, 0, 0], np.uint32)),
                     15: contracts.buffer(blocks), 16: contracts.buffer(jacobians),
                     17: contracts.buffer(np.zeros(1, np.uint32))}
            for kind, gap in ((0, 0.), (2, 0.), (0, .1)):
                blocks[:, 2] = kind  # Contact normals and unilateral joint limits share this energy.
                state[:, 0] = gap
                bound[5].set_bytes(state.tobytes())
                bound[15].set_bytes(blocks.tobytes())
                motion.set_bytes(initial.tobytes())
                contracts.run(entry, '#include "contact_avbd_primal.slang"\n', bound)
                expected = initial.copy()
                expected[1, 0] = initial[1, 1] if gap else initial[1, 1] / (1 + stiffness * dt ** 2)
                np.testing.assert_allclose(contracts.read(motion, np.float32).reshape(6, 2), expected, atol=2e-7)
                np.testing.assert_array_equal(contracts.read(bound[17]), 0)
    finally:
        contracts.close()


def test_avbd_velocity_friction_uses_current_normal_trial(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        settings = np.array([[2, 1, 3, 18], [2, 6, 1, 0], [0, 0, 0, 0]], np.uint32)
        settings.view(np.float32)[2, 0] = .02
        graph = np.zeros((21, 4), np.uint32)
        graph[1, 1] = 1
        blocks = np.array([[0, 0xffffffff, 0, np.float32(.5).view(np.uint32)],
                           [0, 0xffffffff, 6, 1], [0, 0xffffffff, 6, 2]], np.uint32)
        jacobian = np.zeros((3, 12), np.float32)
        jacobian[[0, 1, 2], [1, 0, 2]] = 1.
        state = np.array([[0., 1000., 0., 0.], [0., 1000., 20., 10.], [0., 1000., 0., 10.]], np.float32)
        initial = np.zeros((6, 2), np.float32)
        initial[2, 1] = .001
        mass = np.eye(6, dtype=np.float32)[np.tril_indices(6)]
        data = {slot: contracts.buffer(array) for slot, array in (
            (0, settings), (3, mass), (4, initial), (5, state), (6, graph),
            (10, np.array([0, 21, 0, 0], np.uint32)), (15, blocks), (16, jacobian),
            (17, np.zeros(1, np.uint32)),
        )}
        for contacts_per_incidence in (3, 1):
            graph[14, 1] = 3 // contacts_per_incidence
            graph[15:18, 0] = np.arange(3)
            graph[15:18, 1] = contacts_per_incidence
            data[6].set_bytes(graph.tobytes())
            for gap, stored_cap, recovery, expected_x, expected_z in (
                (.01, 10., 0, 0., .001),
                (-.01, 0., 0, 5. / 2500., 2.5 / 2750.),
                (.01, 10., 1, 10. / 2500., 2.5 / 3000.),
            ):
                state[0, 0] = gap
                state[1:, 3] = stored_cap
                data[4].set_bytes(initial.tobytes())
                data[5].set_bytes(state.tobytes())
                entry = "avbd_project_color" if recovery else "avbd_primal_color"
                contracts.run(entry, '#include "contact_avbd_primal.slang"\n', data)
                solved = contracts.read(data[4], np.float32).reshape(6, 2)
                np.testing.assert_allclose(solved[0, 0], expected_x, atol=1.e-7)
                np.testing.assert_allclose(solved[2, 0], expected_z, atol=1.e-7)
        np.testing.assert_array_equal(contracts.read(data[17]), 0)
    finally:
        contracts.close()


def test_avbd_single_normal_leaves_next_row_untouched(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        row = np.zeros((2, 12), np.uint32)
        row[:, :2] = ((0, 1), (1, 1))
        row[0, 11] = 1  # A speculative, frictionless normal.
        row[1, 10] = 1  # A distinct equality row.
        initial = np.array([[-.01, 1000, 2, 1], [.125, 5, -3, 7]], np.float32)
        state = contracts.buffer(initial)
        data = {0: contracts.buffer(np.array([[0, 0, 2, 2], [0, 6, 1, 128]], np.uint32)),
                1: contracts.buffer(np.array([2], np.uint32)), 2: contracts.buffer(row),
                3: contracts.buffer(np.array([[0, 0x3f800000], [1, 0x3f800000]], np.uint32)),
                6: state, 9: contracts.buffer(np.zeros((6, 2), np.float32))}
        contracts.run("avbd_update_dual", '#include "contact_avbd_dual.slang"\n', data)
        result = contracts.read(state, np.float32).reshape(2, 4)
        np.testing.assert_allclose(result[0, 2], 12.0)
        np.testing.assert_array_equal(result[1], initial[1])
    finally:
        contracts.close()
