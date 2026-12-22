"""Slang prelude and resource declarations shared by particle stages."""

from __future__ import annotations

import zlib
from typing import Any, Mapping

from infernux.graph.ramp import MAX_RAMP_KEYS
from infernux.graph.types import TypeRef, ValueType

from ._gpu_contact_shader import _contact_bindings_slang


class GpuParticleCompileError(ValueError):
    pass


_COMPUTE_COMMON = """struct InxAtomicUint4 {
    Atomic<uint> x, y, z, w;
    [ForceInline][__ref] uint4 load() { return uint4(x.load(), y.load(), z.load(), w.load()); }
    [ForceInline][__ref] void store(uint4 value) { x.store(value.x); y.store(value.y); z.store(value.z); w.store(value.w); }
};
struct InxColumnMatrix4 {
    column_major float4x4 value;
};
struct InxAtomicKey {
    Atomic<uint> x;
    uint y, z, w;
    [ForceInline][__ref] uint4 load() { return uint4(x.load(), y, z, w); }
    [ForceInline][__ref] void store(uint4 value) { x.store(value.x); y = value.y; z = value.z; w = value.w; }
    [ForceInline][__ref] uint3 load_tail() { return uint3(y, z, w); }
    [ForceInline][__ref] void store_tail(uint3 value) { y = value.x; z = value.y; w = value.z; }
};
struct InxAtomicStatus {
    uint x, y, z;
    Atomic<uint> w;
    [ForceInline][__ref] uint4 load() { return uint4(x, y, z, w.load()); }
    [ForceInline][__ref] void store(uint4 value) { x = value.x; y = value.y; z = value.z; w.store(value.w); }
    [ForceInline][__ref] uint3 load_head() { return uint3(x, y, z); }
    [ForceInline][__ref] void store_head(uint3 value) { x = value.x; y = value.y; z = value.z; }
};
static uint3 inx_dispatch_id;
static uint3 inx_group_thread_id;
static uint inx_group_index;

float3x3 inx_rotation(float4x4 value) {
    float3x3 columns = transpose((float3x3)value);
    return transpose(float3x3(normalize(columns[0]), normalize(columns[1]), normalize(columns[2])));
}

float3x3 inx_inverse3x3(float3x3 value) {
    float3x3 cofactors = float3x3(cross(value[1], value[2]), cross(value[2], value[0]), cross(value[0], value[1]));
    return transpose(cofactors) / dot(value[0], cofactors[0]);
}

// Particle field transforms are affine scene transforms, including scale and shear.
float4x4 inx_inverse_affine(float4x4 value) {
    float3x3 linear = inx_inverse3x3((float3x3)value);
    float3 translation = -mul(linear, float3(value[0][3], value[1][3], value[2][3]));
    return float4x4(float4(linear[0], translation.x), float4(linear[1], translation.y),
                   float4(linear[2], translation.z), float4(0.0, 0.0, 0.0, 1.0));
}

int3 inx_texture_dimensions(Sampler3D<float4> value) {
    uint width, height, depth;
    value.GetDimensions(width, height, depth);
    return int3(width, height, depth);
}

uint inx_buffer_count<T>(StructuredBuffer<T> value) { uint count, stride; value.GetDimensions(count, stride); return count; }
uint inx_buffer_count<T>(RWStructuredBuffer<T> value) { uint count, stride; value.GetDimensions(count, stride); return count; }

uint inx_reserve_active(__ref Atomic<uint> counter, bool active) {
    __target_switch {
    case wgsl:
        return active ? counter.add(1u) : 0u;
    default:
        uint count = WaveActiveCountBits(active);
        uint base = 0u;
        if (WaveIsFirstLane() && count != 0u)
            base = counter.add(count);
        return WaveReadLaneFirst(base) + WavePrefixCountBits(active);
    }
}

uint inx_reserve_visible(__ref Atomic<uint> counter, __ref Atomic<uint> draw_count, bool active, uint capacity) {
    __target_switch {
    case wgsl:
        if (!active) return 0u;
        uint index = counter.add(1u);
        if (index < capacity)
            draw_count.add(1u);
        else
            counter.add(0xffffffffu);
        return index;
    default:
        uint count = WaveActiveCountBits(active);
        uint base = 0u;
        if (WaveIsFirstLane() && count != 0u) {
            base = counter.add(count);
            uint available = base < capacity ? capacity - base : 0u;
            uint committed = min(count, available);
            if (committed != 0u)
                draw_count.add(committed);
        }
        return WaveReadLaneFirst(base) + WavePrefixCountBits(active);
    }
}
"""


def _shader_prelude(
    fields: tuple[tuple[str, TypeRef, str], ...],
    emitter_seed: int,
    data_interface_layout: dict[str, Any],
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
    emitter_index: int,
    *,
    continuation_dispatch: bool = False,
    contact_enabled: bool = False,
) -> str:
    state_fields = "\n".join(
        _storage_declaration(value_type, field)
        for _stable_id, value_type, field in fields
    )
    data_interface_slang = "\n".join(
        part
        for part in (
            _mesh_shape_slang(data_interface_layout),
            _volume_interface_slang(data_interface_layout),
            _texture_parameter_slang(data_interface_layout),
            _external_tensor_interface_slang(data_interface_layout),
        )
        if part
    )
    parameter_slang = (
        "[[vk::binding(2, 3)]] RWStructuredBuffer<uint4> parameter_words;"
        if parameter_slots
        else ""
    )
    perceptual_gradient_slang = (
        _curve_interpolation_slang() + _perceptual_gradient_slang()
    )
    ramp_parameter_slang = _ramp_parameter_slang(parameter_slots)
    contact_slang = _contact_bindings_slang(7) if contact_enabled else ""
    contact_store_call = (
        """inx_store_contact(
            particle_index, contact_hit_order, collider_id, collider.lifetime,
            corrected_world_position,
            world_normal, relative_velocity, penetration, is_trigger,
            collider.material, simulation_scale);
        ++contact_hit_order;"""
        if contact_enabled
        else ""
    )
    push_constants = (
        """struct ParticlePushConstants {
    uint continuation_capacity;
    uint capacity;
    uint continuation_lane_count;
    uint continuation_join_count;
    uint continuation_program_generation;
    uint simulation_step;
    uint continuation_reset_serial;
    uint continuation_reset_requested;
    uint continuation_elapsed_time_low;
    uint continuation_elapsed_time_high;
    uint continuation_record_stride_words;
    uint system_seed;
    float delta_time;
    uint diagnostic_flags;
    uint continuation_reserved0;
    uint continuation_reserved1;
 };
INX_ROOT_CONSTANTS ConstantBuffer<ParticlePushConstants> pc;"""
        if continuation_dispatch
        else """struct ParticlePushConstants {
    uint capacity;
    uint invocation_count;
    uint spawn_base_id;
    uint spawn_generation;
    uint system_seed;
    uint simulation_step;
    float delta_time;
    uint diagnostic_flags;
    uint alive_read_slot;
    uint alive_write_slot;
    uint use_alive_list;
    uint reserved;
 };
INX_ROOT_CONSTANTS ConstantBuffer<ParticlePushConstants> pc;"""
    )
    return (
        _COMPUTE_COMMON
        + f"""



groupshared uint inx_particle_init_old_free_count;
groupshared uint inx_particle_init_accepted_count;

static const uint INX_PARTICLE_ALIVE = 1u;
static const uint INX_PARTICLE_INIT_COMPLETE = 2u;
static const uint INX_PARTICLE_RECYCLE_PENDING = 4u;
static const uint INX_PARTICLE_CONTINUATION_LOCK = 0x80000000u;

struct ParticleState {{
    uint lifecycle_flags;
    uint spawn_generation;
    uint update_resume_step;
    uint rendering_resume_step;
{state_fields}
}};

struct ParticleRenderInstance {{
    float4 position_size;
    float4 color;
    float4 rotation_custom;
    float4 scale_custom;
    uint4 ribbon_data;
    float4 custom_data;
    float4 custom_data1;
    float4 previous_position_history;
}};

struct ParticleVisibilityInstance {{
    float4 position_radius;
}};

[[vk::binding(0, 0)]] RWStructuredBuffer<ParticleState> states;
[[vk::binding(1, 0)]] RWStructuredBuffer<Atomic<uint>> free_slots;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> counters_words;
[[vk::binding(3, 0)]] RWStructuredBuffer<ParticleRenderInstance> instances;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> indirect_args_words;
struct ParticleTransforms {{
    column_major float4x4 emitter_to_world;
    column_major float4x4 world_to_emitter;
    column_major float4x4 simulation_to_world;
    column_major float4x4 world_to_simulation;
 }};
[[vk::binding(5, 0)]] ConstantBuffer<ParticleTransforms> transforms;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> render_indices;
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> alive_indices_a;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> alive_indices_b;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint4> alive_dispatch_args;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> alive_control_words;
[[vk::binding(11, 0)]] RWStructuredBuffer<ParticleVisibilityInstance> visibility;
{parameter_slang}
struct InxParticleAffine {{
    float4 row0;
    float4 row1;
    float4 row2;
}};
struct InxParticleCollider {{
    InxParticleAffine collider_to_world;
    InxParticleAffine world_to_collider;
    InxParticleAffine previous_world_to_collider;
    float4 shape;
    uint4 geometry;
    float4 linear_velocity;
    float4 angular_velocity;
    float4 center_of_mass;
    float4 material;
    float4 world_aabb_min;
    float4 world_aabb_max;
    float4 previous_world_aabb_min;
    float4 previous_world_aabb_max;
    uint4 metadata;
    uint4 identity;
    uint4 lifetime;
}};
struct ParticleCollisionSceneHeader {{
    uint collider_count;
    uint static_collider_count;
    uint collision_scene_revision_low;
    uint collision_scene_revision_high;
    float4 grid_min_inv_cell_size;
    uint4 grid_dimensions;
    uint4 topology;
 }};
[[vk::binding(0, 6)]] StructuredBuffer<ParticleCollisionSceneHeader> inx_collision_scene;
[[vk::binding(1, 6)]] StructuredBuffer<InxParticleCollider> particle_colliders;
[[vk::binding(2, 6)]] StructuredBuffer<uint> particle_collision_grid_offsets;
[[vk::binding(3, 6)]] StructuredBuffer<uint> particle_collision_grid_collider_indices;
[[vk::binding(4, 6)]] StructuredBuffer<uint4> particle_collision_mesh_vertices;
[[vk::binding(5, 6)]] StructuredBuffer<uint> particle_collision_mesh_indices;
// spatial::BvhNode, two uint4 words per node, shared with the ray geometry page.
[[vk::binding(6, 6)]] StructuredBuffer<uint4> particle_collision_mesh_bvh;
struct ParticleSimulationControl {{
    uint any_view_visible;
    uint simulation_allowed;
    uint offscreen_policy;
    uint simulation_control_reserved;
 }};
[[vk::binding(15, 0)]] StructuredBuffer<ParticleSimulationControl> simulation_control;
[[vk::binding(0, 3)]] RWStructuredBuffer<Atomic<uint>> emitter_burst_request_counts;
struct ParticleEmitterSpawnMetadata {{
    uint spawn_count;
    uint spawn_base_id;
    uint spawn_generation;
    uint spawn_overflow_count;
    uint spawn_dispatch_group_count_x;
    uint spawn_dispatch_group_count_y;
    uint spawn_dispatch_group_count_z;
    uint spawn_metadata_reserved;
 }};
[[vk::binding(1, 3)]] StructuredBuffer<ParticleEmitterSpawnMetadata> emitter_spawn;
[[vk::binding(3, 3)]] RWStructuredBuffer<Atomic<uint>> emitter_playing_requests;
[[vk::binding(4, 3)]] StructuredBuffer<uint> emitter_playing_states;
{data_interface_slang}
{push_constants}
{perceptual_gradient_slang}
{ramp_parameter_slang}
{contact_slang}

static const uint INX_EMITTER_SEED = {emitter_seed}u;
static const uint INX_GRAPH_EMITTER_INDEX = {int(emitter_index)}u;
static const uint INX_INVALID_INDEX = 0xffffffffu;

bool inx_current_emitter_playing() {{
    return emitter_playing_states[INX_GRAPH_EMITTER_INDEX] != 0u;
}}

void inx_request_emitter_playing(uint target_emitter_index, bool playing) {{
    emitter_playing_requests[target_emitter_index].exchange(playing ? 2u : 1u);
}}

void inx_enqueue_burst(uint target_emitter_index, uint count) {{
    if (count == 0u) return;
    uint observed = emitter_burst_request_counts[target_emitter_index].add(0u);
    for (;;) {{
        uint desired = observed > 0xffffffffu - count
            ? 0xffffffffu
            : observed + count;
        uint prior = emitter_burst_request_counts[target_emitter_index].compareExchange(observed, desired);
        if (prior == observed) return;
        observed = prior;
    }}
}}

uint inx_pop_free() {{
    uint observed = counters_words[0].add(0u);
    while (observed > 0u) {{
        uint prior = counters_words[0].compareExchange(observed, observed - 1u);
        if (prior == observed) return free_slots[observed - 1u].load();
        observed = prior;
    }}
    return INX_INVALID_INDEX;
}}

uint inx_reserve_free_block(uint requested_count, out uint old_free_count) {{
    old_free_count = 0u;
    old_free_count = 0u;
    if (requested_count == 0u) return 0u;
    uint observed = counters_words[0].add(0u);
    uint attempt_limit = pc.capacity == 0xffffffffu ? 0xffffffffu : pc.capacity + 1u;
    for (uint attempt = 0u; attempt < attempt_limit && observed > 0u; ++attempt) {{
        uint accepted_count = min(requested_count, observed);
        uint prior = counters_words[0].compareExchange(observed, observed - accepted_count);
        if (prior == observed) {{
            old_free_count = observed;
            return accepted_count;
        }}
        observed = prior;
    }}
    return 0u;
}}

void inx_push_free(uint particle_index) {{
    uint destination = counters_words[0].add(1u);
    if (destination < pc.capacity) free_slots[destination].store(particle_index);
    else counters_words[0].add(0xffffffffu);
}}

uint inx_alive_count(uint slot) {{
    return min(alive_control_words[0u + min(slot, 1u)].load(), pc.capacity);
}}

uint inx_alive_index(uint slot, uint index) {{
    return slot == 0u ? alive_indices_a[index].load() : alive_indices_b[index].load();
}}

bool inx_append_alive(uint slot, uint particle_index) {{
    uint destination = alive_control_words[0u + min(slot, 1u)].add(1u);
    if (destination >= pc.capacity) {{
        alive_control_words[0u + min(slot, 1u)].add(0xffffffffu);
        return false;
    }}
    if (slot == 0u) alive_indices_a[destination].store(particle_index);
    else alive_indices_b[destination].store(particle_index);
    return true;
}}

void inx_store_alive(uint slot, uint index, uint particle_index) {{
    if (index >= pc.capacity) return;
    if (slot == 0u) alive_indices_a[index].store(particle_index);
    else alive_indices_b[index].store(particle_index);
}}

uint inx_random_u32(uint node_seed, uint particle_id, uint generation, uint random_slot) {{
    uint value = 0x811c9dc5u;
    value = (value ^ pc.system_seed) * 0x01000193u; value ^= value >> 16;
    value = (value ^ INX_EMITTER_SEED) * 0x01000193u; value ^= value >> 16;
    value = (value ^ node_seed) * 0x01000193u; value ^= value >> 16;
    value = (value ^ particle_id) * 0x01000193u; value ^= value >> 16;
    value = (value ^ generation) * 0x01000193u; value ^= value >> 16;
    value = (value ^ pc.simulation_step) * 0x01000193u; value ^= value >> 16;
    value = (value ^ random_slot) * 0x01000193u; value ^= value >> 16;
    value ^= value >> 16; value *= 0x7feb352du; value ^= value >> 15;
    value *= 0x846ca68bu; value ^= value >> 16;
    return value;
}}

float inx_random01(uint node_seed, uint random_slot, uint particle_id, uint generation) {{
    return float(inx_random_u32(node_seed, particle_id, generation, random_slot) >> 8u) * (1.0 / 16777216.0);
}}

float inx_random_range(float low, float high, uint node_seed, uint random_slot, uint particle_id, uint generation) {{
    return low + inx_random01(node_seed, random_slot, particle_id, generation) * (high - low);
}}

uint inx_noise_hash(uint3 cell, uint seed) {{
    uint value = cell.x * 0x8da6b343u;
    value ^= cell.y * 0xd8163841u;
    value ^= cell.z * 0xcb1ab31fu;
    value ^= seed;
    value ^= value >> 16u; value *= 0x7feb352du; value ^= value >> 15u;
    value *= 0x846ca68bu; value ^= value >> 16u;
    return value;
}}

float inx_noise_corner(int3 cell, uint seed) {{
    return float(inx_noise_hash(uint3(cell), seed) >> 8u) * (1.0 / 16777216.0);
}}

float inx_value_noise_3d(float3 position, float frequency, uint seed) {{
    float3 scaled = position * frequency;
    int3 base = int3(floor(scaled));
    float3 fraction = frac(scaled);
    float3 smooth_value = fraction * fraction * (float3(3.0) - float3(2.0) * fraction);
    float z0y0 = lerp(inx_noise_corner(base + int3(0, 0, 0), seed),
                      inx_noise_corner(base + int3(1, 0, 0), seed), smooth_value.x);
    float z0y1 = lerp(inx_noise_corner(base + int3(0, 1, 0), seed),
                      inx_noise_corner(base + int3(1, 1, 0), seed), smooth_value.x);
    float z1y0 = lerp(inx_noise_corner(base + int3(0, 0, 1), seed),
                      inx_noise_corner(base + int3(1, 0, 1), seed), smooth_value.x);
    float z1y1 = lerp(inx_noise_corner(base + int3(0, 1, 1), seed),
                      inx_noise_corner(base + int3(1, 1, 1), seed), smooth_value.x);
    return lerp(lerp(z0y0, z0y1, smooth_value.y),
               lerp(z1y0, z1y1, smooth_value.y), smooth_value.z);
}}

float3 inx_vector_noise_3d(float3 position, float frequency, uint seed) {{
    return float3(
        inx_value_noise_3d(position, frequency, seed),
        inx_value_noise_3d(position, frequency, seed ^ 0x9e3779b9u),
        inx_value_noise_3d(position, frequency, seed ^ 0x85ebca6bu)
    ) * 2.0 - float3(1.0);
}}

float2 inx_safe_normalize(float2 value) {{ float length_value = length(value); return length_value > 0.0 ? value / length_value : float2(0.0); }}
float3 inx_safe_normalize(float3 value) {{ float length_value = length(value); return length_value > 0.0 ? value / length_value : float3(0.0); }}
float4 inx_safe_normalize(float4 value) {{ float length_value = length(value); return length_value > 0.0 ? value / length_value : float4(0.0); }}

float3 inx_target_position_velocity(
    float3 position,
    float3 velocity,
    float3 target,
    float speed,
    float responsiveness,
    float arrival_radius,
    float delta_time
) {{
    float3 offset = target - position;
    float distance_to_target = length(offset);
    float3 direction = distance_to_target > 0.000001
        ? offset / distance_to_target
        : float3(0.0);
    float arrival = arrival_radius > 0.000001
        ? clamp(distance_to_target / arrival_radius, 0.0, 1.0)
        : 1.0;
    float3 desired_velocity = direction * max(speed, 0.0) * arrival;
    float blend = 1.0 - exp(-max(responsiveness, 0.0) * max(delta_time, 0.0));
    return lerp(velocity, desired_velocity, clamp(blend, 0.0, 1.0));
}}

float3 inx_force_stack_velocity(
    float3 position,
    float3 velocity,
    float3 gravity,
    float drag,
    float3 vortex_axis,
    float vortex_strength,
    float3 attractor_target,
    float attractor_strength,
    float delta_time
) {{
    float dt = max(delta_time, 0.0);
    float3 acc = gravity;
    if (abs(vortex_strength) > 1.0e-6) {{
        float3 axis = inx_safe_normalize(vortex_axis);
        acc += cross(axis, position) * vortex_strength;
    }}
    if (abs(attractor_strength) > 1.0e-6) {{
        float3 diff = attractor_target - position;
        float dist = max(length(diff), 0.05);
        acc += (diff / dist) * attractor_strength;
    }}
    float3 next_vel = velocity + acc * dt;
    if (drag > 0.0) {{
        next_vel *= max(0.0, 1.0 - drag * dt);
    }}
    return next_vel;
}}

float3 inx_collide_plane_position(float3 position, float3 velocity, float3 point, float3 normal,
                                float radius, float restitution, float friction) {{
    float3 n = inx_safe_normalize(normal);
    float penetration = max(radius, 0.0) - dot(position - point, n);
    return penetration > 0.0 ? position + n * penetration : position;
}}

float3 inx_collide_plane_velocity(float3 position, float3 velocity, float3 point, float3 normal,
                                float radius, float restitution, float friction) {{
    float3 n = inx_safe_normalize(normal);
    float normal_speed = dot(velocity, n);
    bool collision = dot(position - point, n) < max(radius, 0.0) && normal_speed < 0.0;
    if (!collision) return velocity;
    float3 tangent_velocity = velocity - n * normal_speed;
    return tangent_velocity * (1.0 - clamp(friction, 0.0, 1.0))
         - n * normal_speed * clamp(restitution, 0.0, 1.0);
}}

float3 inx_sphere_collision_normal(float3 position, float3 velocity, float3 center) {{
    float3 delta = position - center;
    float distance_value = length(delta);
    if (distance_value > 1.0e-6) return delta / distance_value;
    float speed = length(velocity);
    return speed > 1.0e-6 ? -velocity / speed : float3(0.0, 1.0, 0.0);
}}

float3 inx_collide_sphere_position(float3 position, float3 velocity, float3 center,
                                 float sphere_radius, float particle_radius,
                                 float restitution, float friction) {{
    float3 n = inx_sphere_collision_normal(position, velocity, center);
    float combined_radius = max(sphere_radius, 0.0) + max(particle_radius, 0.0);
    float penetration = combined_radius - length(position - center);
    return penetration > 0.0 ? position + n * penetration : position;
}}

float3 inx_collide_sphere_velocity(float3 position, float3 velocity, float3 center,
                                 float sphere_radius, float particle_radius,
                                 float restitution, float friction) {{
    float3 n = inx_sphere_collision_normal(position, velocity, center);
    float normal_speed = dot(velocity, n);
    float combined_radius = max(sphere_radius, 0.0) + max(particle_radius, 0.0);
    bool collision = length(position - center) < combined_radius && normal_speed < 0.0;
    if (!collision) return velocity;
    float3 tangent_velocity = velocity - n * normal_speed;
    return tangent_velocity * (1.0 - clamp(friction, 0.0, 1.0))
         - n * normal_speed * clamp(restitution, 0.0, 1.0);
}}

int3 inx_collision_grid_cell(float3 world_position) {{
    float3 relative = (world_position - inx_collision_scene[0].grid_min_inv_cell_size.xyz)
                  * inx_collision_scene[0].grid_min_inv_cell_size.w;
    return clamp(int3(floor(relative)), int3(0),
                 int3(inx_collision_scene[0].grid_dimensions.xyz) - int3(1));
}}

uint inx_collision_grid_index(int3 cell) {{
    uint3 dimensions = inx_collision_scene[0].grid_dimensions.xyz;
    return uint(cell.x) + dimensions.x * (uint(cell.y) + dimensions.y * uint(cell.z));
}}

float3 inx_particle_affine_point(InxParticleAffine transform_value, float3 point_value) {{
    float4 homogeneous = float4(point_value, 1.0);
    return float3(dot(transform_value.row0, homogeneous),
                dot(transform_value.row1, homogeneous),
                dot(transform_value.row2, homogeneous));
}}

float3x3 inx_particle_affine_linear(InxParticleAffine transform_value) {{
    return transpose(float3x3(float3(transform_value.row0.x, transform_value.row1.x, transform_value.row2.x),
                float3(transform_value.row0.y, transform_value.row1.y, transform_value.row2.y),
                float3(transform_value.row0.z, transform_value.row1.z, transform_value.row2.z)));
}}

float inx_collision_local_radius(InxParticleAffine world_to_collider, float world_radius) {{
    float3x3 linear = inx_particle_affine_linear(world_to_collider);
    float inverse_scale = max(length(linear[0]), max(length(linear[1]), length(linear[2])));
    return max(world_radius, 0.0) * inverse_scale;
}}

float3 inx_collision_world_normal(InxParticleCollider collider, float3 local_normal) {{
    return inx_safe_normalize(
        mul(transpose(inx_particle_affine_linear(collider.world_to_collider)), local_normal));
}}

bool inx_sweep_sphere(float3 start_position, float3 end_position, float radius,
                      out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    float3 displacement = end_position - start_position;
    float radius_squared = radius * radius;
    float start_distance = dot(start_position, start_position) - radius_squared;
    // Initial overlap is handled by the shape's penetration solver. Treating
    // it as a time-zero sweep hit would choose an arbitrary inward normal.
    if (start_distance <= 0.0) return false;
    float displacement_squared = dot(displacement, displacement);
    if (displacement_squared <= 1.0e-12) return false;
    float projected = dot(start_position, displacement);
    if (projected >= 0.0) return false;
    float discriminant = projected * projected - displacement_squared * start_distance;
    if (discriminant < 0.0) return false;
    float candidate = (-projected - sqrt(discriminant)) / displacement_squared;
    if (candidate < 0.0 || candidate > 1.0) return false;
    float3 point = start_position + displacement * candidate;
    hit_time = candidate;
    hit_normal = inx_safe_normalize(point);
    return true;
}}

bool inx_sweep_box(float3 start_position, float3 end_position, float3 half_extent,
                   out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    if (all((abs(start_position) <= half_extent))) return false;
    float3 displacement = end_position - start_position;
    float entry_time = 0.0;
    float exit_time = 1.0;
    float3 entry_normal = float3(0.0);
    for (uint axis = 0u; axis < 3u; ++axis) {{
        if (abs(displacement[axis]) <= 1.0e-7) {{
            if (start_position[axis] < -half_extent[axis] ||
                start_position[axis] > half_extent[axis])
                return false;
            continue;
        }}
        float inverse_direction = 1.0 / displacement[axis];
        float near_time = (-half_extent[axis] - start_position[axis]) * inverse_direction;
        float far_time = (half_extent[axis] - start_position[axis]) * inverse_direction;
        float normal_sign = -1.0;
        if (near_time > far_time) {{
            float temporary = near_time;
            near_time = far_time;
            far_time = temporary;
            normal_sign = 1.0;
        }}
        if (near_time > entry_time) {{
            entry_time = near_time;
            entry_normal = float3(0.0);
            entry_normal[axis] = normal_sign;
        }}
        exit_time = min(exit_time, far_time);
        if (entry_time > exit_time) return false;
    }}
    if (entry_time < 0.0 || entry_time > 1.0 || dot(entry_normal, entry_normal) == 0.0)
        return false;
    hit_time = entry_time;
    hit_normal = entry_normal;
    return true;
}}

bool inx_sweep_capsule(float3 start_position, float3 end_position, uint axis,
                       float half_segment, float radius,
                       out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    float3 segment_start = float3(0.0);
    float3 segment_end = float3(0.0);
    segment_start[axis] = -half_segment;
    segment_end[axis] = half_segment;
    float3 capsule_axis = segment_end - segment_start;
    float axis_length_squared = dot(capsule_axis, capsule_axis);
    if (axis_length_squared <= 1.0e-12)
        return inx_sweep_sphere(start_position, end_position, radius, hit_time, hit_normal);

    float start_axis_fraction = clamp(
        dot(start_position - segment_start, capsule_axis) / axis_length_squared, 0.0, 1.0);
    float3 start_closest = segment_start + capsule_axis * start_axis_fraction;
    if (dot(start_position - start_closest, start_position - start_closest) <= radius * radius)
        return false;

    float3 displacement = end_position - start_position;
    float3 from_segment_start = start_position - segment_start;
    float axis_dot_displacement = dot(capsule_axis, displacement);
    float axis_dot_origin = dot(capsule_axis, from_segment_start);
    float displacement_dot_origin = dot(displacement, from_segment_start);
    float displacement_squared = dot(displacement, displacement);
    float origin_squared = dot(from_segment_start, from_segment_start);
    float cylinder_a = axis_length_squared * displacement_squared
                     - axis_dot_displacement * axis_dot_displacement;
    float cylinder_b = axis_length_squared * displacement_dot_origin
                     - axis_dot_origin * axis_dot_displacement;
    float cylinder_c = axis_length_squared * origin_squared
                     - axis_dot_origin * axis_dot_origin
                     - radius * radius * axis_length_squared;

    bool found = false;
    float earliest = 2.0;
    float3 earliest_normal = float3(0.0);
    float cylinder_discriminant = cylinder_b * cylinder_b - cylinder_a * cylinder_c;
    if (abs(cylinder_a) > 1.0e-12 && cylinder_discriminant >= 0.0) {{
        float candidate = (-cylinder_b - sqrt(cylinder_discriminant)) / cylinder_a;
        float axis_position = axis_dot_origin + candidate * axis_dot_displacement;
        if (candidate >= 0.0 && candidate <= 1.0 &&
            axis_position > 0.0 && axis_position < axis_length_squared) {{
            float3 point = start_position + displacement * candidate;
            float3 axis_point = segment_start + capsule_axis * (axis_position / axis_length_squared);
            earliest = candidate;
            earliest_normal = inx_safe_normalize(point - axis_point);
            found = true;
        }}
    }}

    float cap_time = 0.0;
    float3 cap_normal = float3(0.0);
    if (inx_sweep_sphere(start_position - segment_start, end_position - segment_start,
                         radius, cap_time, cap_normal) && cap_time < earliest) {{
        earliest = cap_time;
        earliest_normal = cap_normal;
        found = true;
    }}
    if (inx_sweep_sphere(start_position - segment_end, end_position - segment_end,
                         radius, cap_time, cap_normal) && cap_time < earliest) {{
        earliest = cap_time;
        earliest_normal = cap_normal;
        found = true;
    }}
    if (!found) return false;
    hit_time = earliest;
    hit_normal = earliest_normal;
    return true;
}}

float3 inx_closest_point_triangle(float3 point_value, float3 a, float3 b, float3 c) {{
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = point_value - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    float3 bp = point_value - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
        return a + ab * (d1 / max(d1 - d3, 1.0e-12));
    float3 cp = point_value - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
        return a + ac * (d2 / max(d2 - d6, 1.0e-12));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0)
        return b + (c - b) * ((d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-12));
    float denominator = max(va + vb + vc, 1.0e-12);
    return a + ab * (vb / denominator) + ac * (vc / denominator);
}}

bool inx_point_in_triangle(float3 point_value, float3 a, float3 b, float3 c, float3 normal_value) {{
    const float epsilon = -1.0e-5;
    return dot(cross(b - a, point_value - a), normal_value) >= epsilon &&
           dot(cross(c - b, point_value - b), normal_value) >= epsilon &&
           dot(cross(a - c, point_value - c), normal_value) >= epsilon;
}}

bool inx_sweep_segment_capsule(float3 start_position, float3 end_position, float3 segment_start,
                               float3 segment_end, float radius,
                               out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    float3 capsule_axis = segment_end - segment_start;
    float axis_length_squared = dot(capsule_axis, capsule_axis);
    if (axis_length_squared <= 1.0e-12)
        return inx_sweep_sphere(start_position - segment_start, end_position - segment_start,
                                radius, hit_time, hit_normal);
    float start_fraction = clamp(dot(start_position - segment_start, capsule_axis) /
                                 axis_length_squared, 0.0, 1.0);
    float3 start_closest = segment_start + capsule_axis * start_fraction;
    if (dot(start_position - start_closest, start_position - start_closest) <= radius * radius)
        return false;

    float3 displacement = end_position - start_position;
    float3 origin = start_position - segment_start;
    float axis_dot_displacement = dot(capsule_axis, displacement);
    float axis_dot_origin = dot(capsule_axis, origin);
    float displacement_dot_origin = dot(displacement, origin);
    float displacement_squared = dot(displacement, displacement);
    float origin_squared = dot(origin, origin);
    float qa = axis_length_squared * displacement_squared - axis_dot_displacement * axis_dot_displacement;
    float qb = axis_length_squared * displacement_dot_origin - axis_dot_origin * axis_dot_displacement;
    float qc = axis_length_squared * origin_squared - axis_dot_origin * axis_dot_origin
             - radius * radius * axis_length_squared;
    bool found = false;
    float earliest = 2.0;
    float3 earliest_normal = float3(0.0);
    float discriminant = qb * qb - qa * qc;
    if (abs(qa) > 1.0e-12 && discriminant >= 0.0) {{
        float candidate = (-qb - sqrt(discriminant)) / qa;
        float axis_position = axis_dot_origin + candidate * axis_dot_displacement;
        if (candidate >= 0.0 && candidate <= 1.0 && axis_position > 0.0 &&
            axis_position < axis_length_squared) {{
            float3 center = start_position + displacement * candidate;
            float3 edge_point = segment_start + capsule_axis * (axis_position / axis_length_squared);
            earliest = candidate;
            earliest_normal = inx_safe_normalize(center - edge_point);
            found = true;
        }}
    }}
    float candidate_time = 0.0;
    float3 candidate_normal = float3(0.0);
    if (inx_sweep_sphere(start_position - segment_start, end_position - segment_start,
                         radius, candidate_time, candidate_normal) && candidate_time < earliest) {{
        earliest = candidate_time;
        earliest_normal = candidate_normal;
        found = true;
    }}
    if (inx_sweep_sphere(start_position - segment_end, end_position - segment_end,
                         radius, candidate_time, candidate_normal) && candidate_time < earliest) {{
        earliest = candidate_time;
        earliest_normal = candidate_normal;
        found = true;
    }}
    if (!found) return false;
    hit_time = earliest;
    hit_normal = earliest_normal;
    return true;
}}

bool inx_sweep_triangle(float3 start_position, float3 end_position, float radius,
                        float3 a, float3 b, float3 c,
                        out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    float3 displacement = end_position - start_position;
    if (dot(displacement, displacement) <= 1.0e-12) return false;
    float3 raw_normal = cross(b - a, c - a);
    float normal_length = length(raw_normal);
    if (normal_length <= 1.0e-8) return false;
    float3 triangle_normal = raw_normal / normal_length;
    float start_distance = dot(start_position - a, triangle_normal);
    float distance_delta = dot(displacement, triangle_normal);
    bool found = false;
    float earliest = 2.0;
    float3 earliest_normal = float3(0.0);
    if (abs(distance_delta) > 1.0e-12) {{
        for (int side = -1; side <= 1; side += 2) {{
            float signed_radius = float(side) * radius;
            float candidate = (signed_radius - start_distance) / distance_delta;
            if (candidate < 0.0 || candidate > 1.0 || candidate >= earliest) continue;
            float3 center = start_position + displacement * candidate;
            float3 contact = center - triangle_normal * signed_radius;
            float3 oriented_normal = triangle_normal * float(side);
            if (inx_point_in_triangle(contact, a, b, c, triangle_normal) &&
                dot(displacement, oriented_normal) < 0.0) {{
                earliest = candidate;
                earliest_normal = oriented_normal;
                found = true;
            }}
        }}
    }}
    float edge_time = 0.0;
    float3 edge_normal = float3(0.0);
    if (inx_sweep_segment_capsule(start_position, end_position, a, b, radius,
                                  edge_time, edge_normal) && edge_time < earliest) {{
        earliest = edge_time; earliest_normal = edge_normal; found = true;
    }}
    if (inx_sweep_segment_capsule(start_position, end_position, b, c, radius,
                                  edge_time, edge_normal) && edge_time < earliest) {{
        earliest = edge_time; earliest_normal = edge_normal; found = true;
    }}
    if (inx_sweep_segment_capsule(start_position, end_position, c, a, radius,
                                  edge_time, edge_normal) && edge_time < earliest) {{
        earliest = edge_time; earliest_normal = edge_normal; found = true;
    }}
    if (!found) return false;
    hit_time = earliest;
    hit_normal = earliest_normal;
    return true;
}}

static const uint inx_bvh_leaf_bit = 0x80000000u;

bool inx_collision_mesh(InxParticleCollider collider, float3 previous_world_position,
                        float3 world_position, float world_radius,
                        out float3 corrected_world_position, out float3 world_normal) {{
    corrected_world_position = float3(0.0);
    world_normal = float3(0.0);
    if (collider.geometry.w == 0u || collider.geometry.z >= inx_collision_scene[0].topology.z)
        return false;
    float3 local_position = inx_particle_affine_point(collider.world_to_collider, world_position);
    float3 local_previous =
        inx_particle_affine_point(collider.previous_world_to_collider, previous_world_position);
    float local_radius = inx_collision_local_radius(collider.world_to_collider, world_radius);
    // A cooked convex hull is a solid, while a triangle mesh is a surface.
    // Its COM is inside every outward face; find the nearest separating plane
    // for particles starting inside, including points far from the surface BVH.
    if ((collider.metadata.z & 4u) != 0u) {{
        uint root_word = collider.geometry.z * 2u;
        float3 root_min = asfloat(particle_collision_mesh_bvh[root_word].xyz);
        float3 root_max = asfloat(particle_collision_mesh_bvh[root_word + 1u].xyz);
        if (all((local_previous >= root_min)) && all((local_previous <= root_max))) {{
            bool start_inside = true;
            bool end_inside = true;
            float nearest_plane = -3.402823e38;
            float3 outward = float3(0.0);
            for (uint triangle = 0u; triangle < collider.geometry.w; ++triangle) {{
                uint first = collider.geometry.y + triangle * 3u;
                float3 a = asfloat(particle_collision_mesh_vertices[particle_collision_mesh_indices[first]]).xyz;
                float3 b = asfloat(particle_collision_mesh_vertices[particle_collision_mesh_indices[first + 1u]]).xyz;
                float3 c = asfloat(particle_collision_mesh_vertices[particle_collision_mesh_indices[first + 2u]]).xyz;
                float3 normal = inx_safe_normalize(cross(b - a, c - a));
                float distance = dot(local_position - a, normal);
                if (dot(local_previous - a, normal) > 0.0) {{ start_inside = false; break; }}
                end_inside = end_inside && distance <= 0.0;
                if (distance > nearest_plane) {{ nearest_plane = distance; outward = normal; }}
            }}
            if (start_inside) {{
                if (!end_inside) return false;
                local_position += outward * (local_radius - nearest_plane);
                corrected_world_position = inx_particle_affine_point(collider.collider_to_world, local_position);
                world_normal = inx_collision_world_normal(collider, outward);
                return true;
            }}
        }}
    }}
    uint stack[64];
    uint stack_size = 1u;
    stack[0] = collider.geometry.z;
    bool found_sweep = false;
    float earliest = 2.0;
    float3 earliest_normal = float3(0.0);
    bool found_overlap = false;
    float closest_distance_squared = local_radius * local_radius;
    float3 closest_normal = float3(0.0);
    float3 closest_surface = float3(0.0);
    float3 swept_min = min(local_previous, local_position) - float3(local_radius);
    float3 swept_max = max(local_previous, local_position) + float3(local_radius);
    while (stack_size > 0u) {{
        uint node_index = stack[--stack_size];
        if (node_index >= inx_collision_scene[0].topology.z) continue;
        uint4 low = particle_collision_mesh_bvh[node_index * 2u];
        uint4 high = particle_collision_mesh_bvh[node_index * 2u + 1u];
        if (any(swept_max < asfloat(low.xyz)) || any(swept_min > asfloat(high.xyz))) continue;
        if ((high.w & inx_bvh_leaf_bit) == 0u) {{
            if (stack_size + 2u > 64u) continue;
            stack[stack_size++] = low.w;
            stack[stack_size++] = high.w;
            continue;
        }}
        uint end_triangle = low.w + (high.w & ~inx_bvh_leaf_bit);
        for (uint triangle = low.w; triangle < end_triangle; ++triangle) {{
            uint first_index = triangle * 3u;
            if (first_index + 2u >= inx_collision_scene[0].topology.y) continue;
            uint ia = particle_collision_mesh_indices[first_index];
            uint ib = particle_collision_mesh_indices[first_index + 1u];
            uint ic = particle_collision_mesh_indices[first_index + 2u];
            if (ia >= inx_collision_scene[0].topology.x || ib >= inx_collision_scene[0].topology.x ||
                ic >= inx_collision_scene[0].topology.x) continue;
            float3 a = asfloat(particle_collision_mesh_vertices[ia]).xyz;
            float3 b = asfloat(particle_collision_mesh_vertices[ib]).xyz;
            float3 c = asfloat(particle_collision_mesh_vertices[ic]).xyz;
            float3 tri_min = min(a, min(b, c));
            float3 tri_max = max(a, max(b, c));
            if (any(swept_max < tri_min) || any(swept_min > tri_max)) continue;
            float candidate_time = 0.0;
            float3 candidate_normal = float3(0.0);
            if (inx_sweep_triangle(local_previous, local_position, local_radius, a, b, c,
                                   candidate_time, candidate_normal) && candidate_time < earliest) {{
                earliest = candidate_time;
                earliest_normal = candidate_normal;
                found_sweep = true;
            }}
            float3 surface = inx_closest_point_triangle(local_position, a, b, c);
            float3 delta = local_position - surface;
            float distance_squared = dot(delta, delta);
            if (distance_squared < closest_distance_squared) {{
                closest_distance_squared = distance_squared;
                closest_surface = surface;
                closest_normal = distance_squared > 1.0e-12
                                     ? delta / sqrt(distance_squared)
                                     : inx_safe_normalize(cross(b - a, c - a));
                found_overlap = true;
            }}
        }}
    }}
    float3 local_normal = float3(0.0);
    if (found_sweep) {{
        local_position = lerp(local_previous, local_position, earliest);
        local_normal = earliest_normal;
    }} else if (found_overlap) {{
        local_normal = dot(closest_normal, closest_normal) > 0.0
                         ? closest_normal : float3(0.0, 1.0, 0.0);
        local_position = closest_surface + local_normal * local_radius;
    }} else {{
        return false;
    }}
    corrected_world_position = inx_particle_affine_point(collider.collider_to_world, local_position);
    world_normal = inx_collision_world_normal(collider, local_normal);
    return true;
}}

// Device collision records share the solver's immutable vertex, face and BVH ranges.
float3 inx_device_collision_vertex(uint base, uint index)
{{
    return asfloat(particle_collision_mesh_vertices[base + index]).xyz;
}}

uint inx_device_face_vertex(uint links, uint element)
{{
    return particle_collision_mesh_vertices[links + element / 4u][element % 4u];
}}

struct InxDeviceMeshContact
{{
    float time;
    float distanceSquared;
    float3 sweepNormal;
    float3 closest;
    float3 overlapNormal;
}};

void inx_device_triangle_contact(float3 previous, float3 end, float radius, float3 low, float3 high,
                                  float3 a, float3 b, float3 c, inout InxDeviceMeshContact contact)
{{
    const float3 triMin = min(a, min(b, c));
    const float3 triMax = max(a, max(b, c));
    if (any(high < triMin) || any(low > triMax)) return;
    const float3 face = cross(b - a, c - a);
    if (all(face == float3(0.0))) return;
    float time;
    float3 normal;
    if (inx_sweep_triangle(previous, end, radius, a, b, c, time, normal) && time < contact.time) {{
        contact.time = time;
        contact.sweepNormal = normal;
    }}
    const float3 surface = inx_closest_point_triangle(end, a, b, c);
    const float3 delta = end - surface;
    const float distanceSquared = dot(delta, delta);
    if (distanceSquared < contact.distanceSquared) {{
        contact.distanceSquared = distanceSquared;
        contact.closest = surface;
        contact.overlapNormal = distanceSquared > 0.0 ? delta / sqrt(distanceSquared) : inx_safe_normalize(face);
    }}
}}

bool inx_collision_device_mesh(InxParticleCollider collider, float3 previousWorld, float3 world, float worldRadius,
                                out float3 correctedWorld, out float3 worldNormal)
{{
    correctedWorld = float3(0.0);
    worldNormal = float3(0.0);
    const float3 p = inx_particle_affine_point(collider.world_to_collider, world);
    const float3 previous = inx_particle_affine_point(collider.previous_world_to_collider, previousWorld);
    const float radius = inx_collision_local_radius(collider.world_to_collider, worldRadius);
    const uint4 ranges = particle_collision_mesh_vertices[2];
    InxDeviceMeshContact contact = {{2.0, radius * radius, float3(0.0), float3(0.0), float3(0.0)}};
    if (collider.metadata.x == 6u) {{
        const uint4 hull = particle_collision_mesh_vertices[ranges.z + collider.geometry.x];
        const uint vertices = ranges.x + collider.geometry.y;
        bool startInside = true, endInside = true;
        float nearest = -3.402823466e38;
        float3 nearestNormal = float3(0.0);
        for (uint face = hull.x; face < hull.y; ++face) {{
            const uint4 entry = particle_collision_mesh_vertices[ranges.z + face];
            const float3 outward = inx_device_collision_vertex(ranges.x, entry.z);
            const uint point = inx_device_face_vertex(ranges.w, entry.x);
            const float3 vertex = inx_device_collision_vertex(vertices, point);
            const float distance = dot(outward, p - vertex);
            startInside = startInside && dot(outward, previous - vertex) <= 0.0;
            endInside = endInside && distance <= 0.0;
            if (distance > nearest) {{ nearest = distance; nearestNormal = outward; }}
        }}
        if (startInside) {{
            if (!endInside) return false;
            correctedWorld = inx_particle_affine_point(collider.collider_to_world,
                                                        p + (radius - nearest) * nearestNormal);
            worldNormal = inx_collision_world_normal(collider, nearestNormal);
            return true;
        }}
        const float3 low = min(p, previous) - radius, high = max(p, previous) + radius;
        for (uint face = hull.x; face < hull.y; ++face) {{
            const uint4 entry = particle_collision_mesh_vertices[ranges.z + face];
            const float3 a = inx_device_collision_vertex(vertices, inx_device_face_vertex(ranges.w, entry.x));
            for (uint corner = 1u; corner + 1u < entry.y; ++corner) {{
                const float3 b = inx_device_collision_vertex(vertices, inx_device_face_vertex(ranges.w, entry.x + corner));
                const float3 c = inx_device_collision_vertex(vertices, inx_device_face_vertex(ranges.w, entry.x + corner + 1u));
                inx_device_triangle_contact(previous, p, radius, low, high, a, b, c, contact);
            }}
        }}
    }} else {{
        const uint base = particle_collision_mesh_vertices[4].x;
        const uint4 tree = particle_collision_mesh_vertices[base + collider.geometry.x];
        const float3 low = min(p, previous) - radius, high = max(p, previous) + radius;
        for (uint node = 0u; node < tree.z;) {{
            const uint address = base + tree.x + 2u * node;
            const uint4 lower = particle_collision_mesh_vertices[address];
            const uint4 upper = particle_collision_mesh_vertices[address + 1u];
            const bool near = all(low <= asfloat(upper.xyz)) && all(high >= asfloat(lower.xyz));
            if ((upper.w & 0x80000000u) == 0u) {{
                node = near ? lower.w : upper.w;
                continue;
            }}
            if (near) {{
                const uint last = lower.w + (upper.w & 0x7fffffffu);
                for (uint row = lower.w; row < last; ++row) {{
                    const uint3 indices = particle_collision_mesh_vertices[base + tree.y + row].xyz;
                    inx_device_triangle_contact(previous, p, radius, low, high,
                        inx_device_collision_vertex(ranges.x, indices.x),
                        inx_device_collision_vertex(ranges.x, indices.y),
                        inx_device_collision_vertex(ranges.x, indices.z), contact);
                }}
            }}
            ++node;
        }}
    }}
    if (contact.time > 1.0 && contact.distanceSquared >= radius * radius) return false;
    const bool swept = contact.time <= 1.0;
    const float3 normal = swept ? contact.sweepNormal : contact.overlapNormal;
    const float3 local = swept ? lerp(previous, p, contact.time) : contact.closest + radius * normal;
    correctedWorld = inx_particle_affine_point(collider.collider_to_world, local);
    worldNormal = inx_collision_world_normal(collider, normal);
    return true;
}}

// Exact signed distance to disk(R) x interval[-H,H]. The convex radius is
// internal to rigid-body support; the native full cylinder is sharp R/H.
float inx_cylinder_distance(float3 point,float radius,float height,out float3 normal)
{{
    float radialScale=max(abs(point.x),abs(point.z));
    float radial=radialScale>0?radialScale*length(point.xz/radialScale):0.0;
    float2 q=float2(radial-radius,abs(point.y)-height),outside=max(q,float2(0));
    float maximum=max(outside.x,outside.y);
    float outerLength=maximum>0?maximum*length(outside/maximum):0.0;
    float2 gradient=outerLength>0?outside/outerLength:(q.x>q.y?float2(1,0):float2(0,1));
    // The exact axis has a nonunique side normal; +X is its coordinate cut.
    float2 radialNormal=radial>0?point.xz/radial:float2(1,0);
    normal=float3(gradient.x*radialNormal.x,gradient.y*(point.y>0?1.0:-1.0),gradient.x*radialNormal.y);
    return outerLength+min(max(q.x,q.y),0.0);
}}

// No fixed time stepping: signed distance of a convex solid restricted to a
// line is convex. Subgradients bracket its minimum; then values bracket entry.
// Every finite binary32 interval in [0,1] becomes adjacent in at most150
// midpoint refinements, including subnormals. The160 bound therefore covers
// representable convergence; it is not an iteration-exhaustion miss rule.
bool inx_sweep_cylinder(float3 start,float3 end,float radius,float height,float particleRadius,
                        float tolerance,out float hitTime,out float3 hitNormal)
{{
    hitTime=0; hitNormal=float3(0);
    float3 unused; float initial=inx_cylinder_distance(start,radius,height,unused)-particleRadius;
    if(initial<=0) return false; // Existing initial-inside penetration policy.
    float3 displacement=end-start;
    if(all(displacement==float3(0))) return false;
    float3 halfExtent=float3(radius+particleRadius,height+particleRadius,radius+particleRadius);
    float lo=0,hi=1;
    for(uint axis=0;axis<3u;++axis) {{
        if(displacement[axis]==0) {{ if(abs(start[axis])>halfExtent[axis]) return false; }}
        else {{
            float a=(-halfExtent[axis]-start[axis])/displacement[axis],b=(halfExtent[axis]-start[axis])/displacement[axis];
            lo=max(lo,min(a,b)); hi=min(hi,max(a,b));
        }}
    }}
    if(lo>hi) return false;
    float3 nLo,nHi;
    float fLo=inx_cylinder_distance(start+lo*displacement,radius,height,nLo)-particleRadius;
    float fHi=inx_cylinder_distance(start+hi*displacement,radius,height,nHi)-particleRadius;
    float minLo=lo,minHi=hi;
    float gLo=dot(nLo,displacement),gHi=dot(nHi,displacement);
    if(gLo>=0 && fLo>0) return false; // Convex lower support proves no later entry.
    if(fLo<=tolerance) {{ hitTime=lo; hitNormal=nLo; return true; }}
    if(gHi>0) {{
        for(uint refine=0;refine<160u;++refine) {{
            float middle=minLo+(minHi-minLo)*.5;
            if(middle==minLo || middle==minHi) break;
            float3 n; inx_cylinder_distance(start+middle*displacement,radius,height,n);
            if(dot(n,displacement)<0) minLo=middle; else minHi=middle;
        }}
    }} else minLo=minHi;
    float3 nA,nB;
    float fA=inx_cylinder_distance(start+minLo*displacement,radius,height,nA)-particleRadius;
    float fB=inx_cylinder_distance(start+minHi*displacement,radius,height,nB)-particleRadius;
    float minimum=fA<fB?minLo:minHi,minimumValue=min(fA,fB);
    float3 minimumNormal=fA<fB?nA:nB;
    if(minimumValue>tolerance) return false;
    // A nonpenetrating tangent/near-tangent has a measured true surface
    // residual <=the explicit world quality budget, not an arbitrary cap hit.
    if(minimumValue>0) {{ hitTime=minimum; hitNormal=minimumNormal; return true; }}
    hi=minimum;
    for(uint refine=0;refine<160u;++refine) {{
        float middle=lo+(hi-lo)*.5;
        if(middle==lo || middle==hi) break;
        float3 n; float value=inx_cylinder_distance(start+middle*displacement,radius,height,n)-particleRadius;
        if(value>0) lo=middle; else hi=middle;
    }}
    hitTime=hi; inx_cylinder_distance(start+hi*displacement,radius,height,hitNormal); return true;
}}

bool inx_collision_cylinder(InxParticleCollider collider,float3 previousWorld,float3 world,float worldRadius,
                            out float3 correctedWorld,out float3 worldNormal)
{{
    correctedWorld=float3(0); worldNormal=float3(0);
    float3 p=inx_particle_affine_point(collider.world_to_collider,world);
    float3 previous=inx_particle_affine_point(collider.previous_world_to_collider,previousWorld);
    float radius=collider.shape.x,height=collider.shape.y;
    float particleRadius=inx_collision_local_radius(collider.world_to_collider,worldRadius);
    float3 localNormal,priorNormal;
    float signedDistance=inx_cylinder_distance(p,radius,height,localNormal)-particleRadius;
    float priorDistance=inx_cylinder_distance(previous,radius,height,priorNormal)-particleRadius;
    float hitTime;
    float tolerance=inx_collision_local_radius(collider.world_to_collider,1e-4);
    if(priorDistance>0 && inx_sweep_cylinder(previous,p,radius,height,particleRadius,tolerance,hitTime,priorNormal)) {{
        p=previous+hitTime*(p-previous); localNormal=priorNormal;
        float residual=inx_cylinder_distance(p,radius,height,priorNormal)-particleRadius;
        p-=residual*localNormal;
    }} else if(signedDistance<=0) p-=signedDistance*localNormal;
    else return false;
    correctedWorld=inx_particle_affine_point(collider.collider_to_world,p);
    worldNormal=inx_collision_world_normal(collider,localNormal); return true;
}}

float inx_rounded_box_distance(float3 point, float3 core, float radius) {{
    float3 signed_face = abs(point) - core;
    float3 outside = max(signed_face, float3(0.0));
    float scale = max(outside.x, max(outside.y, outside.z));
    float distance_value = scale > 0.0 ? scale * length(outside / scale) : 0.0;
    return distance_value + min(max(signed_face.x, max(signed_face.y, signed_face.z)), 0.0) - radius;
}}

float3 inx_rounded_box_normal(float3 point, float3 core) {{
    float3 delta = point - clamp(point, -core, core);
    float scale = max(abs(delta.x), max(abs(delta.y), abs(delta.z)));
    if (scale > 0.0) return normalize(delta / scale);
    float3 slack = core - abs(point);
    uint axis = slack.y < slack.x ? 1u : 0u;
    if (slack.z < slack[axis]) axis = 2u;
    float3 normal = float3(0.0);
    normal[axis] = point[axis] < 0.0 ? -1.0 : 1.0;
    return normal;
}}

bool inx_sweep_rounded_box(float3 start_position, float3 end_position, float3 core, float radius,
                           out float hit_time, out float3 hit_normal) {{
    hit_time = float(0.0);
    hit_normal = float3(0.0);
    // Distance to the finite AABB core is quadratic on each interval between
    // its six slab crossings. Solve those intervals exactly, without time
    // stepping, a parallel epsilon, or a sharp outer-box approximation.
    hit_time = 0.0;
    hit_normal = float3(0.0);
    float scale = max(max(abs(start_position.x), max(abs(start_position.y), abs(start_position.z))),
                      max(max(core.x, max(core.y, core.z)), radius));
    float3 displacement = (end_position - start_position) / scale;
    float3 origin = start_position / scale;
    core /= scale;
    radius /= scale;
    float breaks[8];
    breaks[0] = 0.0;
    breaks[1] = 1.0;
    uint count = 2u;
    for (uint axis = 0u; axis < 3u; ++axis) {{
        if (displacement[axis] == 0.0) continue;
        for (uint side = 0u; side < 2u; ++side) {{
            float plane = side == 0u ? -core[axis] : core[axis];
            float t = (plane - origin[axis]) / displacement[axis];
            if (t > 0.0 && t < 1.0) breaks[count++] = t;
        }}
    }}
    for (uint i = 1u; i < count; ++i) {{
        float value = breaks[i];
        uint j = i;
        while (j > 0u && breaks[j - 1u] > value) {{
            breaks[j] = breaks[j - 1u];
            --j;
        }}
        breaks[j] = value;
    }}
    for (uint interval = 0u; interval + 1u < count; ++interval) {{
        float start = breaks[interval];
        float width = breaks[interval + 1u] - start;
        if (width <= 0.0) continue;
        float3 at_start = origin + start * displacement;
        float3 middle = origin + (start + .5 * width) * displacement;
        float3 offset = float3(0.0);
        float3 velocity = float3(0.0);
        for (uint axis = 0u; axis < 3u; ++axis) {{
            if (middle[axis] < -core[axis] || middle[axis] > core[axis]) {{
                offset[axis] = at_start[axis] - (middle[axis] < 0.0 ? -core[axis] : core[axis]);
                velocity[axis] = displacement[axis];
            }}
        }}
        float root = 0.0;
        float offset_scale = max(max(abs(offset.x), max(abs(offset.y), abs(offset.z))), radius);
        if (offset_scale > 0.0) {{
            float3 scaled_offset = offset / offset_scale;
            float scaled_radius = radius / offset_scale;
            float c = dot(scaled_offset, scaled_offset) - scaled_radius * scaled_radius;
            if (c > 0.0) {{
                float velocity_scale = max(abs(velocity.x), max(abs(velocity.y), abs(velocity.z)));
                if (velocity_scale == 0.0) continue;
                float3 scaled_velocity = velocity / velocity_scale;
                float aa = dot(scaled_velocity, scaled_velocity);
                float bb = dot(scaled_offset, scaled_velocity);
                if (bb >= 0.0) continue;
                float3 perpendicular = scaled_offset - scaled_velocity * (bb / aa);
                float discriminant = aa * (scaled_radius * scaled_radius - dot(perpendicular, perpendicular));
                if (discriminant < 0.0) continue;
                root = (c / (-bb + sqrt(discriminant))) * offset_scale / velocity_scale;
                if (root > width) continue;
            }}
        }}
        hit_time = start + root;
        hit_normal = inx_rounded_box_normal(origin + hit_time * displacement, core);
        return true;
    }}
    return false;
}}

bool inx_collision_box(InxParticleCollider collider, float3 previous_world_position,
                       float3 world_position, float world_radius,
                       out float3 corrected_world_position, out float3 world_normal) {{
    corrected_world_position = float3(0.0);
    world_normal = float3(0.0);
    float3 local_position = inx_particle_affine_point(collider.world_to_collider, world_position);
    float3 local_previous =
        inx_particle_affine_point(collider.previous_world_to_collider, previous_world_position);
    float convex_radius = max(collider.shape.w, 0.0);
    float3 core = max(collider.shape.xyz * .5 - float3(convex_radius), float3(0.0));
    float radius = convex_radius + inx_collision_local_radius(collider.world_to_collider, world_radius);
    float3 local_normal = float3(0.0);
    float hit_time = 0.0;
    bool start_inside = inx_rounded_box_distance(local_previous, core, radius) <= 0.0;
    if (!start_inside && inx_sweep_rounded_box(local_previous, local_position, core, radius,
                                               hit_time, local_normal)) {{
        local_position = lerp(local_previous, local_position, hit_time);
    }} else if (inx_rounded_box_distance(local_position, core, radius) <= 0.0) {{
        local_normal = inx_rounded_box_normal(local_position, core);
        float3 closest = clamp(local_position, -core, core);
        if (any((closest != local_position))) {{
            local_position = closest + radius * local_normal;
        }} else {{
            uint axis = abs(local_normal.y) > 0.0 ? 1u : abs(local_normal.z) > 0.0 ? 2u : 0u;
            local_position[axis] = local_normal[axis] * (core[axis] + radius);
        }}
    }} else {{
        return false;
    }}
    corrected_world_position = inx_particle_affine_point(collider.collider_to_world, local_position);
    world_normal = inx_collision_world_normal(collider, local_normal);
    return true;
}}

bool inx_collision_sphere(InxParticleCollider collider, float3 previous_world_position,
                          float3 world_position, float world_radius,
                          out float3 corrected_world_position, out float3 world_normal) {{
    corrected_world_position = float3(0.0);
    world_normal = float3(0.0);
    float3 local_position = inx_particle_affine_point(collider.world_to_collider, world_position);
    float3 local_previous =
        inx_particle_affine_point(collider.previous_world_to_collider, previous_world_position);
    float combined_radius = max(collider.shape.x, 0.0)
                          + inx_collision_local_radius(collider.world_to_collider, world_radius);
    float distance_value = length(local_position);
    float3 local_normal = float3(0.0);
    float hit_time = 0.0;
    bool start_inside = dot(local_previous, local_previous) <= combined_radius * combined_radius;
    if (!start_inside &&
        inx_sweep_sphere(local_previous, local_position, combined_radius,
                         hit_time, local_normal)) {{
        local_position = lerp(local_previous, local_position, hit_time);
    }} else if (distance_value < combined_radius) {{
        local_normal = distance_value > 1.0e-6
                           ? local_position / distance_value
                           : inx_safe_normalize(local_previous - local_position);
        if (dot(local_normal, local_normal) == 0.0) local_normal = float3(0.0, 1.0, 0.0);
        local_position = local_normal * combined_radius;
    }} else {{
        return false;
    }}
    corrected_world_position = inx_particle_affine_point(collider.collider_to_world, local_position);
    world_normal = inx_collision_world_normal(collider, local_normal);
    return true;
}}

bool inx_collision_capsule(InxParticleCollider collider, float3 previous_world_position,
                           float3 world_position, float world_radius,
                           out float3 corrected_world_position, out float3 world_normal) {{
    corrected_world_position = float3(0.0);
    world_normal = float3(0.0);
    float3 local_position = inx_particle_affine_point(collider.world_to_collider, world_position);
    float3 local_previous =
        inx_particle_affine_point(collider.previous_world_to_collider, previous_world_position);
    uint axis = min(uint(max(collider.shape.z, 0.0)), 2u);
    float radius = max(collider.shape.x, 0.0)
                 + inx_collision_local_radius(collider.world_to_collider, world_radius);
    float half_segment = max(collider.shape.y * 0.5 - collider.shape.x, 0.0);
    float3 closest = float3(0.0);
    closest[axis] = clamp(local_position[axis], -half_segment, half_segment);
    float3 delta = local_position - closest;
    float distance_value = length(delta);
    float3 local_normal = float3(0.0);
    float3 previous_closest = float3(0.0);
    previous_closest[axis] = clamp(local_previous[axis], -half_segment, half_segment);
    bool start_inside = dot(local_previous - previous_closest,
                            local_previous - previous_closest) <= radius * radius;
    float hit_time = 0.0;
    if (!start_inside &&
        inx_sweep_capsule(local_previous, local_position, axis, half_segment, radius,
                          hit_time, local_normal)) {{
        local_position = lerp(local_previous, local_position, hit_time);
    }} else if (distance_value < radius) {{
        local_normal = distance_value > 1.0e-6 ? delta / distance_value : float3(0.0, 1.0, 0.0);
        local_position = closest + local_normal * radius;
    }} else {{
        return false;
    }}
    corrected_world_position = inx_particle_affine_point(collider.collider_to_world, local_position);
    world_normal = inx_collision_world_normal(collider, local_normal);
    return true;
}}

bool inx_collide_scene(uint particle_index, inout float3 simulation_position, inout float3 simulation_velocity,
                       float particle_radius, uint layer_mask, bool include_triggers,
                       float restitution_scale, float friction_scale,
                       out float3 simulation_collision_normal,
                       out float3 simulation_contact_point,
                       out float3 simulation_relative_velocity,
                       out float simulation_penetration,
                       out bool collision_is_trigger,
                       out float4 collision_material,
                       out uint2 collision_collider_id) {{
    simulation_collision_normal = float3(0.0);
    simulation_contact_point = float3(0.0);
    simulation_relative_velocity = float3(0.0);
    simulation_penetration = float(0.0);
    collision_is_trigger = false;
    collision_material = float4(0.0);
    simulation_collision_normal = float3(0.0);
    simulation_contact_point = simulation_position;
    simulation_relative_velocity = float3(0.0);
    simulation_penetration = 0.0;
    collision_is_trigger = false;
    collision_material = float4(0.0);
    collision_collider_id = uint2(0u);
    if (inx_collision_scene[0].collider_count == 0u || layer_mask == 0u) return false;

    float3 world_position = (mul(transforms.simulation_to_world, float4(simulation_position, 1.0))).xyz;
    float3 world_velocity = (mul(transforms.simulation_to_world, float4(simulation_velocity, 0.0))).xyz;
    bool any_hit = false;
    bool primary_contact_set = false;
    uint contact_hit_order = 0u;
    float3 primary_world_normal = float3(0.0, 1.0, 0.0);
    float3 primary_world_point = world_position;
    float3 primary_world_relative_velocity = float3(0.0);
    float primary_world_penetration = 0.0;
    bool primary_is_trigger = false;
    float4 primary_material = float4(0.0);
    uint2 primary_collider_id = uint2(0u);
    uint2 primary_collider_lifetime = uint2(0u);
    float simulation_scale = max(length(transpose(transforms.simulation_to_world)[0].xyz),
                                 max(length(transpose(transforms.simulation_to_world)[1].xyz),
                                     length(transpose(transforms.simulation_to_world)[2].xyz)));
    float world_radius = max(particle_radius, 0.0) * simulation_scale;
    float3 previous_world_position = world_position - world_velocity * pc.delta_time;
    int3 query_min = inx_collision_grid_cell(min(previous_world_position, world_position) - float3(world_radius));
    int3 query_max = inx_collision_grid_cell(max(previous_world_position, world_position) + float3(world_radius));

    // Gather before resolving so response order depends only on stable collider
    // identity, never broadphase cell traversal. The bounded private array is
    // paid only by collision-enabled kernels and does not expand ParticleState.
    const uint candidate_capacity = 16u;
    uint candidate_count = 0u;
    uint candidate_indices[16];

    for (int z = query_min.z; z <= query_max.z; ++z) {{
        for (int y = query_min.y; y <= query_max.y; ++y) {{
            for (int x = query_min.x; x <= query_max.x; ++x) {{
                int3 cell = int3(x, y, z);
                uint cell_index = inx_collision_grid_index(cell);
                uint first = particle_collision_grid_offsets[cell_index];
                uint last = particle_collision_grid_offsets[cell_index + 1u];
                for (uint reference = first; reference < last; ++reference) {{
                    uint collider_index = particle_collision_grid_collider_indices[reference];
                    if (collider_index >= inx_collision_scene[0].collider_count) continue;
                    InxParticleCollider collider = particle_colliders[collider_index];
                    if ((collider.metadata.y & layer_mask) == 0u) continue;
                    if (!include_triggers && (collider.metadata.z & 1u) != 0u) continue;

                    float3 collider_swept_min =
                        min(collider.previous_world_aabb_min.xyz, collider.world_aabb_min.xyz);
                    float3 collider_swept_max =
                        max(collider.previous_world_aabb_max.xyz, collider.world_aabb_max.xyz);
                    int3 collider_min_cell = inx_collision_grid_cell(collider_swept_min);
                    if (any((cell != max(query_min, collider_min_cell)))) continue;
                    float3 particle_swept_min =
                        min(previous_world_position, world_position) - float3(world_radius);
                    float3 particle_swept_max =
                        max(previous_world_position, world_position) + float3(world_radius);
                    if (any((particle_swept_max < collider_swept_min)) ||
                        any((particle_swept_min > collider_swept_max)))
                        continue;

                    uint insertion = candidate_count;
                    bool duplicate = false;
                    for (uint slot = 0u; slot < candidate_count; ++slot) {{
                        uint existing_index = candidate_indices[slot];
                        if (existing_index == collider_index) {{
                            duplicate = true;
                            break;
                        }}
                        uint2 existing_id = particle_colliders[existing_index].identity.xy;
                        uint2 existing_lifetime = particle_colliders[existing_index].lifetime.xy;
                        bool lower_identity = collider.identity.y < existing_id.y ||
                            (collider.identity.y == existing_id.y &&
                             collider.identity.x < existing_id.x) ||
                            (all(collider.identity.xy == existing_id) &&
                             (collider.lifetime.y < existing_lifetime.y ||
                              (collider.lifetime.y == existing_lifetime.y && collider.lifetime.x < existing_lifetime.x)));
                        if (insertion == candidate_count && lower_identity)
                            insertion = slot;
                    }}
                    if (duplicate) continue;
                    if (candidate_count < candidate_capacity) {{
                        for (uint slot = candidate_count; slot > insertion; --slot)
                            candidate_indices[slot] = candidate_indices[slot - 1u];
                        candidate_indices[insertion] = collider_index;
                        ++candidate_count;
                    }} else {{
                        if ((pc.diagnostic_flags & 1u) != 0u)
                            counters_words[12].add(1u);
                        if (insertion < candidate_capacity) {{
                            for (uint slot = candidate_capacity - 1u; slot > insertion; --slot)
                                candidate_indices[slot] = candidate_indices[slot - 1u];
                            candidate_indices[insertion] = collider_index;
                        }}
                    }}
                }}
            }}
        }}
    }}

    // All retained broadphase candidates participate in physical response.
    // The lifecycle stream is deliberately bounded to the first eight actual
    // hits in stable collider-ID order; later hits are reported as dropped.
    for (uint candidate = 0u; candidate < candidate_count; ++candidate) {{
        uint collider_index = candidate_indices[candidate];
        InxParticleCollider collider = particle_colliders[collider_index];

        float3 corrected_world_position = world_position;
        float3 world_normal = float3(0.0, 1.0, 0.0);
        bool hit = collider.metadata.x == 0u
                                   ? inx_collision_box(collider, previous_world_position,
                                                       world_position, world_radius,
                                                       corrected_world_position, world_normal)
                               : collider.metadata.x == 1u
                                   ? inx_collision_sphere(collider, previous_world_position,
                                                          world_position, world_radius,
                                                          corrected_world_position, world_normal)
                               : collider.metadata.x == 2u
                                   ? inx_collision_capsule(collider, previous_world_position,
                                                           world_position, world_radius,
                                                           corrected_world_position, world_normal)
                               : collider.metadata.x == 3u
                                   ? inx_collision_mesh(collider, previous_world_position,
                                                        world_position, world_radius,
                                                        corrected_world_position, world_normal)
                               : collider.metadata.x == 5u
                                   ? inx_collision_cylinder(collider, previous_world_position,
                                                            world_position, world_radius,
                                                            corrected_world_position, world_normal)
                               : (collider.metadata.x == 6u || collider.metadata.x == 7u)
                                   ? inx_collision_device_mesh(collider, previous_world_position,
                                                          world_position, world_radius,
                                                          corrected_world_position, world_normal)
                                   : false;
        if (!hit) continue;

        any_hit = true;
        bool is_trigger = (collider.metadata.z & 1u) != 0u;
        if ((pc.diagnostic_flags & 1u) != 0u) {{
            counters_words[4].add(1u);
            if (is_trigger)
                counters_words[6].add(1u);
            else
                counters_words[5].add(1u);
        }}
        float3 surface_point = corrected_world_position - world_normal * world_radius;
        float3 surface_velocity = collider.linear_velocity.xyz +
            cross(collider.angular_velocity.xyz, surface_point - collider.center_of_mass.xyz);
        float3 relative_velocity = world_velocity - surface_velocity;
        float penetration = length(corrected_world_position - world_position);
        uint2 collider_id = collider.identity.xy;
        bool lower_identity = collider_id.y < primary_collider_id.y ||
            (collider_id.y == primary_collider_id.y &&
             collider_id.x < primary_collider_id.x) ||
            (all(collider_id == primary_collider_id) &&
             (collider.lifetime.y < primary_collider_lifetime.y ||
              (collider.lifetime.y == primary_collider_lifetime.y && collider.lifetime.x < primary_collider_lifetime.x)));
        if (!primary_contact_set || lower_identity) {{
            primary_contact_set = true;
            primary_world_normal = world_normal;
            primary_world_point = corrected_world_position;
            primary_world_relative_velocity = relative_velocity;
            primary_world_penetration = penetration;
            primary_is_trigger = is_trigger;
            primary_material = collider.material;
            primary_collider_id = collider_id;
            primary_collider_lifetime = collider.lifetime.xy;
        }}
        {contact_store_call}
        if (is_trigger) continue;

        world_position = corrected_world_position;
        float normal_speed = dot(relative_velocity, world_normal);
        if (normal_speed < 0.0) {{
            float3 tangent_velocity = relative_velocity - world_normal * normal_speed;
            float friction = clamp(collider.material.x * max(friction_scale, 0.0), 0.0, 1.0);
            float restitution = clamp(collider.material.y * max(restitution_scale, 0.0), 0.0, 1.0);
            relative_velocity = tangent_velocity * (1.0 - friction)
                              - world_normal * normal_speed * restitution;
            world_velocity = relative_velocity + surface_velocity;
            if ((pc.diagnostic_flags & 1u) != 0u) {{
                float outward_speed = max(dot(relative_velocity, world_normal), 0.0);
                float3 response_tangent =
                    relative_velocity - world_normal * dot(relative_velocity, world_normal);
                counters_words[10].max(asuint(outward_speed));
                counters_words[11].max(asuint(length(response_tangent)));
            }}
        }}
    }}
    simulation_position = (mul(transforms.world_to_simulation, float4(world_position, 1.0))).xyz;
    simulation_velocity = (mul(transforms.world_to_simulation, float4(world_velocity, 0.0))).xyz;
    if (primary_contact_set) {{
        float3 transformed_normal =
            mul(transpose(float3x3(transforms.simulation_to_world)), primary_world_normal);
        float normal_length = length(transformed_normal);
        simulation_collision_normal = normal_length > 1.0e-6
                                          ? transformed_normal / normal_length
                                          : float3(0.0, 1.0, 0.0);
        simulation_contact_point =
            (mul(transforms.world_to_simulation, float4(primary_world_point, 1.0))).xyz;
        simulation_relative_velocity =
            (mul(transforms.world_to_simulation, float4(primary_world_relative_velocity, 0.0))).xyz;
        simulation_penetration = primary_world_penetration / max(simulation_scale, 1.0e-6);
        collision_is_trigger = primary_is_trigger;
        collision_material = primary_material;
        collision_collider_id = primary_collider_id;
    }}
    return any_hit;
}}

float3 inx_shape_random(uint3 slots, uint particle_id, uint generation) {{
    return float3(inx_random01(0u, slots.x, particle_id, generation),
                inx_random01(0u, slots.y, particle_id, generation),
                inx_random01(0u, slots.z, particle_id, generation));
}}

float3 inx_shape_direction(uint kind, float angle_degrees, uint3 slots, uint particle_id, uint generation) {{
    if (kind == 0u) return float3(0.0, 0.0, 1.0);
    float3 random_value = inx_shape_random(slots, particle_id, generation);
    float cosine_limit = kind == 3u ? cos(radians(angle_degrees)) : -1.0;
    float z = lerp(cosine_limit, 1.0, random_value.x);
    float phi = random_value.y * 6.283185307179586;
    float radial = sqrt(max(0.0, 1.0 - z * z));
    return float3(cos(phi) * radial, sin(phi) * radial, z);
}}

float3 inx_sample_shape_direction(uint kind, float radius, float angle_degrees, float3 dimensions, uint3 slots, uint particle_id, uint generation) {{
    return inx_shape_direction(kind, angle_degrees, slots, particle_id, generation);
}}

float3 inx_sample_shape_position(uint kind, float radius, float angle_degrees, float3 dimensions, uint3 slots, uint particle_id, uint generation) {{
    float3 random_value = inx_shape_random(slots, particle_id, generation);
    if (kind == 0u) return float3(0.0);
    if (kind == 2u) return (random_value - float3(0.5)) * dimensions;
    if (kind == 3u) {{
        float radial = sqrt(random_value.x) * radius;
        float phi = random_value.y * 6.283185307179586;
        return float3(cos(phi) * radial, sin(phi) * radial, 0.0);
    }}
    return inx_shape_direction(kind, angle_degrees, slots, particle_id, generation) * (pow(random_value.z, 1.0 / 3.0) * radius);
}}

bool inx_finite(float value) {{ return value == value && abs(value) <= 3.402823466e38; }}
bool inx_finite(float2 value) {{ return all((value == value)) && all((abs(value) <= float2(3.402823466e38))); }}
bool inx_finite(float3 value) {{ return all((value == value)) && all((abs(value) <= float3(3.402823466e38))); }}
bool inx_finite(float4 value) {{ return all((value == value)) && all((abs(value) <= float4(3.402823466e38))); }}

"""
    )


def _mesh_shape_slang(layout: dict[str, Any]) -> str:
    interfaces = layout.get("mesh_interfaces", ())
    if not interfaces:
        return ""
    lines = [
        "[[vk::binding(0, 1)]] StructuredBuffer<uint> inx_particle_data_meta;",
        "static const uint INX_MESH_SAMPLE_VERTEX = 0u;",
        "static const uint INX_MESH_SAMPLE_EDGE = 1u;",
        "static const uint INX_MESH_SAMPLE_SURFACE = 2u;",
        "struct InxMeshVertex {",
        "    float4 position; float4 normal; float4 tangent; float4 color; float4 uv;",
        "};",
        "struct InxMeshSkinInfluence { uint4 bones; float4 weights; };",
        "struct InxMeshSample {",
        "    float3 position; float3 normal; float4 tangent; float2 uv; float3 barycentric;",
        "};",
    ]
    for interface in interfaces:
        index = int(interface["interface_index"])
        metadata = int(interface["metadata_offset"])
        vertex_binding = int(interface["vertex_binding"])
        triangle_binding = int(interface["triangle_binding"])
        influence_binding = int(interface["influence_binding"])
        palette_binding = int(interface["palette_binding"])
        lines.extend(
            (
                f"[[vk::binding({vertex_binding}, 1)]] StructuredBuffer<InxMeshVertex> inx_mesh_vertices_{index};",
                f"[[vk::binding({triangle_binding}, 1)]] StructuredBuffer<uint4> inx_mesh_triangles_{index};",
                f"[[vk::binding({influence_binding}, 1)]] StructuredBuffer<InxMeshSkinInfluence> inx_mesh_influences_{index};",
                f"[[vk::binding({palette_binding}, 1)]] StructuredBuffer<InxColumnMatrix4> inx_mesh_palette_{index};",
                f"InxMeshVertex inx_mesh_vertex_{index}(uint vertex_index) {{",
                f"    InxMeshVertex vertex = inx_mesh_vertices_{index}[vertex_index];",
                f"    uint bone_count = inx_particle_data_meta[{metadata + 3}u];",
                "    if (bone_count == 0u) return vertex;",
                f"    InxMeshSkinInfluence influence = inx_mesh_influences_{index}[vertex_index];",
                "    float weight_sum = dot(influence.weights, float4(1.0));",
                "    if (weight_sum <= 1.0e-8) return vertex;",
                "    float4 weights = influence.weights / weight_sum;",
                f"    float4x4 skin = inx_mesh_palette_{index}[min(influence.bones.x, bone_count - 1u)].value * weights.x",
                f"              + inx_mesh_palette_{index}[min(influence.bones.y, bone_count - 1u)].value * weights.y",
                f"              + inx_mesh_palette_{index}[min(influence.bones.z, bone_count - 1u)].value * weights.z",
                f"              + inx_mesh_palette_{index}[min(influence.bones.w, bone_count - 1u)].value * weights.w;",
                "    vertex.position.xyz = (mul(skin, float4(vertex.position.xyz, 1.0))).xyz;",
                "    float3x3 skin_linear = float3x3(skin);",
                "    float skin_determinant = determinant(skin_linear);",
                "    float3x3 skin_normal = abs(skin_determinant) > 1.0e-8 ? transpose(inx_inverse3x3(skin_linear)) : float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);",
                "    vertex.normal.xyz = mul(skin_normal, vertex.normal.xyz);",
                "    vertex.tangent.xyz = mul(skin_linear, vertex.tangent.xyz);",
                "    return vertex;",
                "}",
                f"InxMeshSample inx_sample_mesh_{index}(float3 sample_value, uint mode) {{",
                "    InxMeshSample result;",
                "    sample_value = clamp(sample_value, float3(0.0), float3(0.99999994));",
                f"    uint vertex_count = inx_particle_data_meta[{metadata}u];",
                f"    uint triangle_count = inx_particle_data_meta[{metadata + 1}u];",
                f"    uint edge_count = inx_particle_data_meta[{metadata + 2}u];",
                "    uint triangle_index = 0u;",
                "    uint3 triangle = uint3(0u);",
                "    float3 barycentric = float3(1.0, 0.0, 0.0);",
                "    if (mode == INX_MESH_SAMPLE_VERTEX) {",
                "        uint vertex_index = min(uint(sample_value.x * float(vertex_count)), vertex_count - 1u);",
                "        triangle = uint3(vertex_index);",
                "    } else if (mode == INX_MESH_SAMPLE_EDGE) {",
                "        uint low = 0u;",
                "        uint high = edge_count;",
                "        while (low < high) {",
                "            uint middle = low + (high - low) / 2u;",
                f"            float cdf = asfloat(inx_mesh_triangles_{index}[triangle_count + middle].z);",
                "            if (cdf < sample_value.x) low = middle + 1u; else high = middle;",
                "        }",
                "        uint edge_index = min(low, edge_count - 1u);",
                f"        uint4 edge = inx_mesh_triangles_{index}[triangle_count + edge_index];",
                "        triangle = uint3(edge.x, edge.y, edge.y);",
                "        barycentric = float3(1.0 - sample_value.y, sample_value.y, 0.0);",
                "    } else {",
                "        if (mode == INX_MESH_SAMPLE_SURFACE) {",
                "            uint low = 0u;",
                "            uint high = triangle_count;",
                "            while (low < high) {",
                "                uint middle = low + (high - low) / 2u;",
                f"                float cdf = asfloat(inx_mesh_triangles_{index}[middle].w);",
                "                if (cdf < sample_value.x) low = middle + 1u; else high = middle;",
                "            }",
                "            triangle_index = min(low, triangle_count - 1u);",
                "        }",
                f"        triangle = inx_mesh_triangles_{index}[triangle_index].xyz;",
                "        float root = sqrt(sample_value.y);",
                "        barycentric = float3(1.0 - root, root * (1.0 - sample_value.z), root * sample_value.z);",
                "    }",
                f"    InxMeshVertex a = inx_mesh_vertex_{index}(triangle.x);",
                f"    InxMeshVertex b = inx_mesh_vertex_{index}(triangle.y);",
                f"    InxMeshVertex c = inx_mesh_vertex_{index}(triangle.z);",
                "    float3 local_position = a.position.xyz * barycentric.x + b.position.xyz * barycentric.y + c.position.xyz * barycentric.z;",
                "    float3 local_normal = a.normal.xyz * barycentric.x + b.normal.xyz * barycentric.y + c.normal.xyz * barycentric.z;",
                "    float4 local_tangent = a.tangent * barycentric.x + b.tangent * barycentric.y + c.tangent * barycentric.z;",
                "    float2 local_uv = a.uv.xy * barycentric.x + b.uv.xy * barycentric.y + c.uv.xy * barycentric.z;",
                f"    float4x4 mesh_to_simulation = transpose(float4x4(asfloat(inx_particle_data_meta[{metadata + 4}u]), asfloat(inx_particle_data_meta[{metadata + 5}u]), asfloat(inx_particle_data_meta[{metadata + 6}u]), asfloat(inx_particle_data_meta[{metadata + 7}u]),",
                f"                                    asfloat(inx_particle_data_meta[{metadata + 8}u]), asfloat(inx_particle_data_meta[{metadata + 9}u]), asfloat(inx_particle_data_meta[{metadata + 10}u]), asfloat(inx_particle_data_meta[{metadata + 11}u]),",
                f"                                    asfloat(inx_particle_data_meta[{metadata + 12}u]), asfloat(inx_particle_data_meta[{metadata + 13}u]), asfloat(inx_particle_data_meta[{metadata + 14}u]), asfloat(inx_particle_data_meta[{metadata + 15}u]),",
                f"                                    asfloat(inx_particle_data_meta[{metadata + 16}u]), asfloat(inx_particle_data_meta[{metadata + 17}u]), asfloat(inx_particle_data_meta[{metadata + 18}u]), asfloat(inx_particle_data_meta[{metadata + 19}u])));",
                f"    float3x3 normal_to_simulation = transpose(float3x3(asfloat(inx_particle_data_meta[{metadata + 20}u]), asfloat(inx_particle_data_meta[{metadata + 21}u]), asfloat(inx_particle_data_meta[{metadata + 22}u]),",
                f"                                      asfloat(inx_particle_data_meta[{metadata + 24}u]), asfloat(inx_particle_data_meta[{metadata + 25}u]), asfloat(inx_particle_data_meta[{metadata + 26}u]),",
                f"                                      asfloat(inx_particle_data_meta[{metadata + 28}u]), asfloat(inx_particle_data_meta[{metadata + 29}u]), asfloat(inx_particle_data_meta[{metadata + 30}u])));",
                "    result.position = (mul(mesh_to_simulation, float4(local_position, 1.0))).xyz;",
                "    float3 transformed_normal = mul(normal_to_simulation, local_normal);",
                "    float3 transformed_tangent = mul(float3x3(mesh_to_simulation), local_tangent.xyz);",
                "    result.normal = dot(transformed_normal, transformed_normal) > 1.0e-12 ? normalize(transformed_normal) : float3(0.0, 1.0, 0.0);",
                "    transformed_tangent -= result.normal * dot(result.normal, transformed_tangent);",
                "    float3 tangent_direction = dot(transformed_tangent, transformed_tangent) > 1.0e-12 ? normalize(transformed_tangent) : float3(1.0, 0.0, 0.0);",
                "    float tangent_handedness = (local_tangent.w < 0.0 ? -1.0 : 1.0) * (determinant(float3x3(mesh_to_simulation)) < 0.0 ? -1.0 : 1.0);",
                "    result.tangent = float4(tangent_direction, tangent_handedness);",
                "    result.uv = local_uv;",
                "    result.barycentric = barycentric;",
                "    return result;",
                "}",
            )
        )
        shape_mode = str(interface.get("shape_mode") or "")
        if shape_mode:
            lines.append(
                f"float3 inx_sample_mesh_shape_position(float3 sample_value) {{ return inx_sample_mesh_{index}(sample_value, INX_MESH_SAMPLE_{shape_mode.upper()}).position; }}"
            )
    return "\n".join(lines)


def _volume_interface_slang(layout: dict[str, Any]) -> str:
    interfaces = layout.get("volume_interfaces", ())
    if not interfaces:
        return ""
    stride = int(layout["volume_stride_words"])
    lines = ["[[vk::binding(0, 2)]] StructuredBuffer<uint> inx_volume_meta;"]
    for interface in interfaces:
        index = int(interface["interface_index"])
        base = index * stride
        lines.extend(
            (
                f"[[vk::binding({int(interface['texture_binding'])}, 2)]] Sampler3D<float4> inx_volume_texture_{index};",
                f"float4x4 inx_volume_simulation_to_field_{index}() {{",
                "    return transpose(float4x4(",
                *(
                    "        float4("
                    + ", ".join(
                        f"asfloat(inx_volume_meta[{base + column * 4 + row}u])"
                        for row in range(4)
                    )
                    + (")," if column < 3 else ")")
                    for column in range(4)
                ),
                "    ));",
                "}",
                f"float3x3 inx_volume_direction_to_simulation_{index}() {{",
                "    return transpose(float3x3(",
                *(
                    "        float3("
                    + ", ".join(
                        f"asfloat(inx_volume_meta[{base + 16 + column * 4 + row}u])"
                        for row in range(3)
                    )
                    + (")," if column < 2 else ")")
                    for column in range(3)
                ),
                "    ));",
                "}",
            )
        )
        if interface["kind"] == "vector_field":
            lines.extend(
                (
                    f"float3 inx_sample_vector_field_{index}(float3 simulation_position) {{",
                    f"    float3 uvw = (mul(inx_volume_simulation_to_field_{index}(), float4(simulation_position, 1.0))).xyz;",
                )
            )
            if interface["boundary"] == "zero":
                lines.append(
                    "    if (any((uvw < float3(0.0))) || any((uvw > float3(1.0)))) return float3(0.0);"
                )
            lines.extend(
                (
                    f"    float3 value = inx_volume_texture_{index}.SampleLevel(uvw, 0.0).xyz;",
                    f"    float scale = asfloat(inx_volume_meta[{base + 28}u]);",
                    f"    return mul(inx_volume_direction_to_simulation_{index}(), value) * scale;",
                    "}",
                )
            )
            continue
        lines.extend(
            (
                f"""bool inx_sample_sdf_{index}(float3 simulation_position, bool inverted, out float distance_value, out float3 normal) {{
    distance_value = float(0.0);
    normal = float3(0.0);""",
                f"    float3 field_position = (mul(inx_volume_simulation_to_field_{index}(), float4(simulation_position, 1.0))).xyz;",
                "    float3 uvw = field_position + float3(0.5);",
                "    if (any((uvw < float3(0.0))) || any((uvw > float3(1.0)))) return false;",
                f"    int3 dimensions = inx_texture_dimensions(inx_volume_texture_{index});",
                "    float3 texel = float3(1.0) / float3(dimensions);",
                f"    float dx = inx_volume_texture_{index}.SampleLevel(clamp(uvw + float3(texel.x, 0.0, 0.0), float3(0.0), float3(1.0)), 0.0).r",
                f"             - inx_volume_texture_{index}.SampleLevel(clamp(uvw - float3(texel.x, 0.0, 0.0), float3(0.0), float3(1.0)), 0.0).r;",
                f"    float dy = inx_volume_texture_{index}.SampleLevel(clamp(uvw + float3(0.0, texel.y, 0.0), float3(0.0), float3(1.0)), 0.0).r",
                f"             - inx_volume_texture_{index}.SampleLevel(clamp(uvw - float3(0.0, texel.y, 0.0), float3(0.0), float3(1.0)), 0.0).r;",
                f"    float dz = inx_volume_texture_{index}.SampleLevel(clamp(uvw + float3(0.0, 0.0, texel.z), float3(0.0), float3(1.0)), 0.0).r",
                f"             - inx_volume_texture_{index}.SampleLevel(clamp(uvw - float3(0.0, 0.0, texel.z), float3(0.0), float3(1.0)), 0.0).r;",
                "    float3 field_gradient = float3(dx / (2.0 * texel.x), dy / (2.0 * texel.y), dz / (2.0 * texel.z));",
                f"    float3 transformed = mul(inx_volume_direction_to_simulation_{index}(), field_gradient);",
                "    float normal_length = length(transformed);",
                "    normal = normal_length > 1.0e-6 ? transformed / normal_length : float3(0.0, 1.0, 0.0);",
                f"    distance_value = inx_volume_texture_{index}.SampleLevel(uvw, 0.0).r * asfloat(inx_volume_meta[{base + 28}u]);",
                "    if (inverted) { distance_value = -distance_value; normal = -normal; }",
                "    return true;",
                "}",
                f"float inx_sdf_shape_distance_{index}(float3 field_position) {{",
                "    float3 uvw = clamp(field_position + float3(0.5), float3(0.0), float3(1.0));",
                f"    return inx_volume_texture_{index}.SampleLevel(uvw, 0.0).r * asfloat(inx_volume_meta[{base + 28}u]);",
                "}",
                f"float3 inx_sdf_shape_candidate_{index}(float3 seed, int attempt) {{",
                "    const float3 sequence = float3(0.754877666, 0.569840296, 0.438579021);",
                "    return frac(seed + sequence * float(attempt + 1)) - float3(0.5);",
                "}",
                f"float3 inx_sample_sdf_shape_position_{index}(float3 seed, bool surface) {{",
                f"    float4x4 field_to_simulation = inx_inverse_affine(inx_volume_simulation_to_field_{index}());",
                f"    float3 best_field = inx_sdf_shape_candidate_{index}(seed, 0);",
                f"    float best_distance = inx_sdf_shape_distance_{index}(best_field);",
                "    if (!surface) {",
                "        for (int attempt = 0; attempt < 16; ++attempt) {",
                f"            float3 field_position = inx_sdf_shape_candidate_{index}(seed, attempt);",
                f"            float distance_value = inx_sdf_shape_distance_{index}(field_position);",
                "            if (distance_value <= 0.0)",
                "                return (mul(field_to_simulation, float4(field_position, 1.0))).xyz;",
                "            if (distance_value < best_distance) {",
                "                best_distance = distance_value;",
                "                best_field = field_position;",
                "            }",
                "        }",
                "    } else {",
                "        best_distance = abs(best_distance);",
                "        for (int attempt = 1; attempt < 4; ++attempt) {",
                f"            float3 field_position = inx_sdf_shape_candidate_{index}(seed, attempt);",
                f"            float distance_value = abs(inx_sdf_shape_distance_{index}(field_position));",
                "            if (distance_value < best_distance) {",
                "                best_distance = distance_value;",
                "                best_field = field_position;",
                "            }",
                "        }",
                "    }",
                "    float3 point = (mul(field_to_simulation, float4(best_field, 1.0))).xyz;",
                "    float3 best_point = point;",
                "    float best_absolute_distance = 3.402823466e+38;",
                f"    float distance_scale = abs(asfloat(inx_volume_meta[{base + 28}u]));",
                "    float epsilon = max(1.0e-4, distance_scale * 5.0e-4);",
                "    for (int iteration = 0; iteration < 8; ++iteration) {",
                "        float distance_value;",
                "        float3 normal;",
                f"        if (!inx_sample_sdf_{index}(point, false, distance_value, normal)) break;",
                "        float absolute_distance = abs(distance_value);",
                "        if (absolute_distance < best_absolute_distance) {",
                "            best_absolute_distance = absolute_distance;",
                "            best_point = point;",
                "        }",
                "        if (absolute_distance <= epsilon) break;",
                "        point -= normal * clamp(distance_value, -distance_scale, distance_scale);",
                "    }",
                "    return best_point;",
                "}",
                f"float inx_sample_sdf_distance_{index}(float3 position) {{",
                "    float distance_value = 3.402823466e+38; float3 gradient;",
                f"    inx_sample_sdf_{index}(position, false, distance_value, gradient);",
                "    return distance_value;",
                "}",
                f"float3 inx_sample_sdf_gradient_{index}(float3 position) {{",
                "    float distance_value; float3 gradient = float3(0.0);",
                f"    inx_sample_sdf_{index}(position, false, distance_value, gradient);",
                "    return gradient;",
                "}",
                f"float3 inx_collide_sdf_position_{index}(float3 position, float3 velocity, float radius, float restitution, float friction, bool inverted) {{",
                "    float distance_value; float3 normal;",
                f"    if (!inx_sample_sdf_{index}(position, inverted, distance_value, normal)) return position;",
                "    float penetration = max(radius, 0.0) - distance_value;",
                "    return penetration > 0.0 ? position + normal * penetration : position;",
                "}",
                f"float3 inx_collide_sdf_velocity_{index}(float3 position, float3 velocity, float radius, float restitution, float friction, bool inverted) {{",
                "    float distance_value; float3 normal;",
                f"    if (!inx_sample_sdf_{index}(position, inverted, distance_value, normal)) return velocity;",
                "    float normal_speed = dot(velocity, normal);",
                "    if (distance_value >= max(radius, 0.0) || normal_speed >= 0.0) return velocity;",
                "    float3 tangent = velocity - normal * normal_speed;",
                "    return tangent * (1.0 - clamp(friction, 0.0, 1.0))",
                "         - normal * normal_speed * clamp(restitution, 0.0, 1.0);",
                "}",
            )
        )
    return "\n".join(lines)


def _external_tensor_interface_slang(layout: dict[str, Any]) -> str:
    from .data_interface import ExternalTensorInterface

    raw_items = tuple(layout.get("external_tensor_interfaces", ()))
    if not raw_items:
        return ""
    interfaces = [
        ExternalTensorInterface.from_dict(dict(item)) for item in raw_items
    ]
    parts: list[str] = []
    seen_slots: set[int] = set()
    for iface in interfaces:
        slot = int(iface.binding_slot)
        if slot in seen_slots:
            continue
        seen_slots.add(slot)
        buf = f"inx_external_tensor_{slot}"
        parts.append(
            f"[[vk::binding({slot}, 4)]] StructuredBuffer<float4> {buf};\n"
            f"float4 inx_load_external_buffer_{slot}(int idx) {{\n"
            f"    uint count = 0u, stride = 0u;\n"
            f"    {buf}.GetDimensions(count, stride);\n"
            f"    if (count == 0u) return float4(0.0);\n"
            f"    uint clamped = uint(clamp(idx, 0, int(count) - 1));\n"
            f"    return {buf}[clamped];\n"
            f"}}"
        )
    return "\n".join(parts)


def _texture_parameter_slang(layout: dict[str, Any]) -> str:
    parameters = tuple(layout.get("texture2d_parameters", ()))
    declarations = [
        f"[[vk::binding({int(parameter['texture_binding'])}, 2)]] Sampler2D<float4> inx_parameter_texture_{int(parameter['resource_index'])};"
        for parameter in parameters
    ]
    if not layout.get("texture2d_sampling", False):
        return "\n".join(declarations)
    cases = [
        f"        case {_texture_resource_handle(str(parameter['stable_id']))}u: return inx_parameter_texture_{int(parameter['resource_index'])}.SampleLevel(uv, 0.0);"
        for parameter in parameters
    ]
    return "\n".join(
        (
            *declarations,
            "float4 inx_sample_parameter_texture(uint handle, float2 uv) {",
            "    switch (handle) {",
            *cases,
            "        default: return float4(0.0);",
            "    }",
            "}",
        )
    )


def _texture_resource_handle(stable_id: str) -> int:
    """Return a non-zero handle that survives descriptor-table reorderings."""
    handle = zlib.crc32(str(stable_id).encode("utf-8")) & 0xFFFFFFFF
    return handle or 1


def _ramp_parameter_slang(
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
) -> str:
    kinds = {value_type.value_type for _slot, value_type in parameter_slots.values()}
    parts = []
    if ValueType.CURVE in kinds:
        parts.append(
            f"""
float inx_wrap_curve_parameter_time(float value, float first, float last, uint mode) {{
    float span = last - first;
    if (span <= 0.0 || mode == 0u || mode == 4u) return value;
    float offset = value - first;
    if (mode == 1u || mode == 3u) return first + offset - span * floor(offset / span);
    float period = span * 2.0;
    return first + span - abs(offset - period * floor(offset / period) - span);
}}

float inx_sample_curve_parameter(uint base_slot, float sample_time) {{
    uint4 header = parameter_words[base_slot];
    uint count = min(header.x, {MAX_RAMP_KEYS}u);
    if (count == 0u) return 0.0;
    float4 first_key = asfloat(parameter_words[base_slot + 1u]);
    float4 last_key = asfloat(parameter_words[base_slot + 1u + (count - 1u) * 2u]);
    float time = sample_time;
    if (time < first_key.x)
        time = inx_wrap_curve_parameter_time(time, first_key.x, last_key.x, header.y);
    else if (time >= last_key.x)
        time = inx_wrap_curve_parameter_time(time, first_key.x, last_key.x, header.z);
    if (count == 1u || time < first_key.x) return first_key.y;
    if (time >= last_key.x) return last_key.y;
    if (time == first_key.x && asfloat(parameter_words[base_slot+3u].x) == first_key.x)
        return first_key.y;
    float4 left = first_key;
    for (uint index = 1u; index < {MAX_RAMP_KEYS}u; ++index) {{
        if (index >= count) break;
        float4 right = asfloat(parameter_words[base_slot + 1u + index * 2u]);
        if (time < right.x) {{
            float3 left_weights = asfloat(parameter_words[base_slot + 2u + (index-1u)*2u]).xyz;
            float3 right_weights = asfloat(parameter_words[base_slot + 2u + index*2u]).xyz;
            float inverse_span = asfloat(parameter_words[base_slot + 2u + (index-1u)*2u].w);
            return inx_curve_segment(time, left, right, left_weights, right_weights, inverse_span);
        }}
        left = right;
    }}
    return last_key.y;
}}
"""
        )
    if ValueType.GRADIENT in kinds:
        parts.append(
            f"""
float4 inx_gradient_parameter_key(uint base_slot, uint index) {{
    float4 rgb_time = asfloat(parameter_words[base_slot + 1u + index * 2u]);
    float4 alpha = asfloat(parameter_words[base_slot + 2u + index * 2u]);
    return float4(rgb_time.yzw, alpha.x);
}}

float inx_gradient_parameter_time(uint base_slot, uint index) {{
    return asfloat(parameter_words[base_slot + 1u + index * 2u].x);
}}

float4 inx_sample_gradient_parameter(uint base_slot, float sample_time) {{
    uint4 header = parameter_words[base_slot];
    uint count = clamp(header.x, 1u, {MAX_RAMP_KEYS}u);
    float first_time = inx_gradient_parameter_time(base_slot, 0u);
    float4 first_color = inx_gradient_parameter_key(base_slot, 0u);
    if (count == 1u || sample_time <= first_time) return first_color;
    uint last_index = count - 1u;
    float last_time = inx_gradient_parameter_time(base_slot, last_index);
    float4 last_color = inx_gradient_parameter_key(base_slot, last_index);
    float time = clamp(sample_time, first_time, last_time);
    float left_time = first_time;
    float4 left_color = first_color;
    for (uint index = 1u; index < {MAX_RAMP_KEYS}u; ++index) {{
        if (index >= count) break;
        float right_time = inx_gradient_parameter_time(base_slot, index);
        float4 right_color = inx_gradient_parameter_key(base_slot, index);
        if (time < right_time) {{
            if (header.y == 1u) return left_color;
            float factor = clamp(
                (time - left_time) / max(right_time - left_time, 0.0000001),
                0.0,
                1.0);
            return header.y == 2u
                ? inx_mix_perceptual_gradient(left_color, right_color, factor)
                : lerp(left_color, right_color, factor);
        }}
        left_time = right_time;
        left_color = right_color;
    }}
    return last_color;
}}
"""
        )
    return "\n".join(parts)


def _curve_interpolation_slang() -> str:
    return """
float inx_curve_cube_root(float value) {
    if (value == 0.0) return 0.0;
    precise float logarithm = log(abs(value));
    precise float third = logarithm/3.0;
    precise float residual = fma(-third, 3.0, logarithm)/3.0;
    precise float magnitude = exp(third);
    magnitude = fma(magnitude, residual, magnitude);
    return value < 0.0 ? -magnitude : magnitude;
}
bool inx_curve_parameter_inside(float value) {
    return value >= 0.0 && value <= 1.0;
}
float inx_curve_time_parameter(float time, float first, float second) {
    precise float linear = first*3.0;
    precise float scaled_second = second*3.0;
    precise float cubic = (linear-scaled_second)+1.0;
    precise float quadratic = scaled_second-first*6.0;
    float parameter;
    if (abs(cubic) > 0.001) {
        precise float denominator = cubic*3.0;
        precise float shift = -quadratic/denominator;
        precise float shift2 = shift*shift;
        precise float q = linear/denominator-shift2;
        precise float numerator = linear*quadratic-denominator*(-time);
        precise float r = numerator/((cubic*6.0)*cubic)+shift2*shift;
        precise float q3 = (q*q)*q;
        precise float r2 = r*r;
        precise float discriminant = q3+r2;
        if (discriminant < 0.0) {
            precise float radius = inx_curve_cube_root(sqrt(r2-discriminant))*2.0;
            precise float angle = atan2(sqrt(-discriminant), r)/3.0;
            parameter = radius*cos(angle)+shift;
            if (inx_curve_parameter_inside(parameter)) return parameter;
            parameter = radius*cos(angle+2.094395160675048828125)+shift;
            if (inx_curve_parameter_inside(parameter)) return parameter;
            parameter = radius*cos(angle-2.094395160675048828125)+shift;
        } else {
            precise float radical = sqrt(discriminant);
            precise float first_root = inx_curve_cube_root(radical+r);
            precise float second_root = inx_curve_cube_root(r-radical);
            parameter = (second_root+first_root)+shift;
        }
    } else if (abs(quadratic) > 0.001) {
        precise float radical = sqrt(linear*linear-(quadratic*4.0)*(-time));
        precise float denominator = quadratic+quadratic;
        parameter = (-linear-radical)/denominator;
        if (inx_curve_parameter_inside(parameter)) return parameter;
        parameter = (radical-linear)/denominator;
    } else if (abs(linear) > 0.001) {
        return time/linear;
    } else {
        return 0.0;
    }
    return inx_curve_parameter_inside(parameter) ? parameter : (time < 0.5 ? 0.0 : 1.0);
}
float inx_curve_segment(float time, float4 left, float4 right, float3 lw, float3 rw, float inverse_span) {
    float duration = right.x-left.x;
    if (duration <= 0.0) return right.y;
    if (time >= right.x) return right.y;
    if (isinf(left.w) || isinf(right.z)) {
        float infinity = asfloat(0x7f800000u);
        return left.w == infinity || right.z == infinity ? left.y : right.y;
    }
    bool wo = (uint(lw.z) & 2u) != 0u;
    bool wi = (uint(rw.z) & 1u) != 0u;
    if (!wo && !wi) {
        precise float span = max(duration, 0.0001);
        precise float difference = right.y-left.y;
        precise float inverse = inverse_span;
        precise float inverse2 = inverse*inverse;
        precise float first = left.w*span;
        precise float second = right.z*span;
        precise float cubic = (((first+second)-difference)-difference)*inverse2*inverse;
        precise float quadratic = ((((difference+difference)+difference)-first)-first-second)*inverse2;
        precise float offset = max(time-left.x, 0.0);
        precise float first_product = cubic*offset;
        precise float second_product = (first_product+quadratic)*offset;
        precise float third_product = (second_product+left.w)*offset;
        precise float result = third_product+left.y;
        return result;
    }
    precise float t = (time-left.x)/duration;
    float w0 = wo ? lw.y : 1.0/3.0;
    float w1 = wi ? rw.x : 1.0/3.0;
    if (isinf(w0) || isnan(w0) || isinf(w1) || isnan(w1)) return asfloat(0x7fc00000u);
    precise float u = inx_curve_time_parameter(t,w0,1.0-w1);
    precise float v = 1.0-u;
    precise float u2 = u*u;
    precise float v2 = v*v;
    precise float first_basis = (u*3.0)*v2;
    precise float last_basis = (u2*3.0)*v;
    precise float first_slope = duration*left.w;
    precise float last_slope = duration*right.z;
    precise float first_control = first_slope*w0+left.y;
    precise float last_control = right.y-last_slope*w1;
    precise float first_term = first_control*first_basis;
    precise float start_term = (v2*v)*left.y;
    precise float last_term = last_control*last_basis;
    precise float end_term = (u2*u)*right.y;
    precise float result = ((first_term+start_term)+last_term)+end_term;
    return result;
}
"""


def _perceptual_gradient_slang() -> str:
    return """
float3 inx_linear_rgb_to_oklab(float3 color) {
    float3 lms = mul(transpose(float3x3(
        0.4122214708, 0.2119034982, 0.0883024619,
        0.5363325363, 0.6806995451, 0.2817188376,
        0.0514459929, 0.1073969566, 0.6299787005
    )), color);
    float3 root = sign(lms) * pow(abs(lms), float3(1.0 / 3.0));
    return mul(transpose(float3x3(
        0.2104542553, 1.9779984951, 0.0259040371,
        0.7936177850, -2.4285922050, 0.7827717662,
        -0.0040720468, 0.4505937099, -0.8086757660
    )), root);
}

float3 inx_oklab_to_linear_rgb(float3 color) {
    float3 root = mul(transpose(float3x3(
        1.0, 1.0, 1.0,
        0.3963377774, -0.1055613458, -0.0894841775,
        0.2158037573, -0.0638541728, -1.2914855480
    )), color);
    float3 lms = root * root * root;
    return mul(transpose(float3x3(
        4.0767416621, -1.2684380046, -0.0041960863,
        -3.3077115913, 2.6097574011, -0.7034186147,
        0.2309699292, -0.3413193965, 1.7076147010
    )), lms);
}

float4 inx_mix_perceptual_gradient(float4 left, float4 right, float factor) {
    float3 color = inx_oklab_to_linear_rgb(lerp(
        inx_linear_rgb_to_oklab(left.rgb),
        inx_linear_rgb_to_oklab(right.rgb),
        factor
    ));
    return float4(color, lerp(left.a, right.a, factor));
}
"""


def _storage_type(value_type: TypeRef) -> str:
    return (
        "uint" if value_type.value_type is ValueType.BOOL else _slang_type(value_type)
    )


def _storage_declaration(value_type: TypeRef, name: str) -> str:
    major = (
        "column_major "
        if value_type.value_type in {ValueType.MAT3, ValueType.MAT4}
        else ""
    )
    return f"    {major}{_storage_type(value_type)} {name};"


def _slang_type(value_type: TypeRef | None) -> str:
    if value_type is None:
        raise GpuParticleCompileError("GPU value is missing its type")
    try:
        return {
            ValueType.BOOL: "bool",
            ValueType.I32: "int",
            ValueType.U32: "uint",
            ValueType.F32: "float",
            ValueType.VEC2: "float2",
            ValueType.VEC3: "float3",
            ValueType.VEC4: "float4",
            ValueType.COLOR: "float4",
            ValueType.MAT3: "float3x3",
            ValueType.MAT4: "float4x4",
        }[value_type.value_type]
    except KeyError as exc:
        raise GpuParticleCompileError(
            f"GPU backend does not support {value_type.value_type.value} values"
        ) from exc
