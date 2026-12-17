"""Contact Coulomb coordinates must remain an orthonormal world-space frame."""
from pathlib import Path

import numpy as np
import pytest

from infernux.lib import _Infernux
from tests.python.test_inxphygpu_rigid_adjoint import compute_host as compute_host


_BASIS_CONTRACT = '''#include "primitive_contacts.slang"
[[vk::binding(62,0)]] StructuredBuffer<float4> inputNormals;
[[vk::binding(63,0)]] RWStructuredBuffer<float4> outputFrames;
[shader("compute")][numthreads(64,1,1)]
void contactBasisWitness(uint3 id:SV_DispatchThreadID)
{
    uint count,stride;inputNormals.GetDimensions(count,stride);
    if(id.x>=count)return;
    const float3 normal=inputNormals[id.x].xyz;
#ifdef CAPSULE_PLANE_BASIS
    const float3 axis=inputNormals[id.x].w>0.0?float3(1.0,0.0,0.0):normal;
    const ContactBasis frame=planeCapsuleContactBasis(makeBasis(normal),axis);
#else
    const ContactBasis frame=makeBasis(normal);
#endif
    outputFrames[3u*id.x]=float4(frame.normal,0.0);
    outputFrames[3u*id.x+1u]=float4(frame.tangent,0.0);
    outputFrames[3u*id.x+2u]=float4(frame.bitangent,0.0);
}
'''


def _basis_normals():
    # These first normals reproduce distorted Coulomb disks in real settled
    # scene tapes. Ring samples also cover the previous south-pole branch.
    values = [[.00028119254, -.99999863, -.00165394],
              [-.0011861622, -.99999881, -.00099512935],
              [.0048481, -.9999877, -.00105297], [0, 1, 0], [0, -1, 0]]
    for radius in (.1, .01, .002, .0015, .001, .0001, 1.e-6, 1.e-10, 1.e-20):
        for angle in np.linspace(0, 2 * np.pi, 17, endpoint=False):
            values.append([radius * np.cos(angle), -np.sqrt(1-radius*radius), radius * np.sin(angle)])
    for y in (-1.e-6, 0., 1.e-6, .25, .75):
        radius = np.sqrt(1-y*y)
        for angle in np.linspace(0, 2 * np.pi, 17, endpoint=False):
            values.append([radius*np.cos(angle), y, radius*np.sin(angle)])
    return np.c_[np.asarray(values, np.float32), np.zeros(len(values), np.float32)]


def _compile_basis_programs(directory=None, capsule_plane=False):
    directory = directory or Path(__file__).resolve().parents[2] / "cpp/infernux/function/scene/physics/inxphygpu"
    libraries = [("inxphygpu_" + path.stem, str(path), path.read_text(encoding="utf-8"))
                 for path in directory.glob("*.slang")]
    programs = {}
    for target in ("spirv", "wgsl"):
        prefix = "#define INX_SHADER_TARGET_WGSL 1\n" if target == "wgsl" else ""
        if capsule_plane:
            prefix += "#define CAPSULE_PLANE_BASIS 1\n"
        compiled = _Infernux._compile_shader_program(prefix + _BASIS_CONTRACT,
            str(directory / "contact_basis_witness.slang"), "contact_basis_" + target,
            libraries=libraries, targets=[target], entry_point="contactBasisWitness")
        programs[target] = compiled["targets"][0]
    return programs


def _run_basis_contract(host, programs, normals):
    program = programs[host.shader_target]
    entry = program["entries"][0]
    resources = {row["binding"]: row for row in program["resources"]}
    slots = sorted(binding[1] for binding in entry["bindings"])
    kernel = host._create_kernel_from_compiler(entry["code"],
        [(slot, "read_only_storage" if resources[slot]["read_only"] else "storage") for slot in slots],
        entry_point=entry["name"], target=host.shader_target)
    input_buffer = host.create_buffer(normals.size, "float32")
    output_buffer = host.create_buffer(len(normals)*12, "float32")
    input_buffer.set_bytes(normals.tobytes())
    bindings = {62: input_buffer, 63: output_buffer}
    kernel.dispatch([bindings[slot] for slot in slots], group_count_x=(len(normals)+63)//64)
    kernel.wait()
    return np.frombuffer(output_buffer.get_bytes(output_buffer.byte_size), np.float32).copy().reshape(-1,3,4)[:,:,:3]


def _check_basis_frames(normals, frames, shortest_arc=True):
    assert np.isfinite(frames).all()
    gram = frames @ np.swapaxes(frames, 1, 2)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=4.e-6, rtol=0)
    np.testing.assert_allclose(np.cross(frames[:,1], frames[:,2]), frames[:,0], atol=4.e-6, rtol=0)
    # Every direction on the solver's unit friction disk must have the same
    # world-space magnitude, independent of the normal's hemisphere.
    for angle in np.linspace(0, 2*np.pi, 9, endpoint=False):
        world = np.cos(angle)*frames[:,1] + np.sin(angle)*frames[:,2]
        np.testing.assert_allclose(np.linalg.norm(world, axis=1), 1, atol=4.e-6, rtol=0)
    if not shortest_arc:
        return
    # The stable southern expression must retain the same shortest-arc frame,
    # rather than switching the tangent axes at the equator.
    n = normals[:,:3].astype(np.float64)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    radius2 = np.sum(n[:,[0,2]]**2, axis=1)
    regular = radius2 > 1.e-20
    radial = n[regular][:,[0,2]] / np.sqrt(radius2[regular,None])
    scale = 1-n[regular,1]
    expected_t = np.c_[1-scale*radial[:,0]**2, -n[regular,0], -scale*radial[:,0]*radial[:,1]]
    expected_b = np.c_[scale*radial[:,0]*radial[:,1], n[regular,2], scale*radial[:,1]**2-1]
    np.testing.assert_allclose(frames[regular,1], expected_t, atol=4.e-6, rtol=0)
    np.testing.assert_allclose(frames[regular,2], expected_b, atol=4.e-6, rtol=0)


@pytest.mark.parametrize("capsule_plane", (False, True), ids=("contact", "capsule_plane"))
def test_contact_basis_preserves_orthonormal_coulomb_coordinates(compute_host, capsule_plane):
    normals = _basis_normals()
    if capsule_plane:
        normals[::2,3] = 1
    frames = _run_basis_contract(compute_host, _compile_basis_programs(capsule_plane=capsule_plane), normals)
    _check_basis_frames(normals, frames, shortest_arc=not capsule_plane)
