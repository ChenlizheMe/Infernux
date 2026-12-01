#pragma once

#include <string>
#include <string_view>

namespace infernux::particle
{

namespace shader_sources::bounds
{

inline constexpr std::string_view CommonBindings = R"slang(
struct ParticleVisibilityInstance {
    float4 position_radius;
};
[[vk::binding(0, 0)]] StructuredBuffer<ParticleVisibilityInstance> visibility;
struct SourceIndirectArgumentsData {
    uint source_vertex_count;
    uint source_instance_count;
    uint source_first_vertex;
    uint source_first_instance;
};
[[vk::binding(1, 0)]] StructuredBuffer<SourceIndirectArgumentsData> source_indirect_arguments;
struct BoundsData {
    Atomic<uint> min_x;
    Atomic<uint> min_y;
    Atomic<uint> min_z;
    Atomic<uint> max_x;
    Atomic<uint> max_y;
    Atomic<uint> max_z;
    uint bounds_valid;
    uint bounds_reserved;
};
[[vk::binding(2, 0)]] RWStructuredBuffer<BoundsData> bounds;
struct DispatchArgumentsData {
    uint dispatch_group_count_x;
    uint dispatch_group_count_y;
    uint dispatch_group_count_z;
};
[[vk::binding(3, 0)]] RWStructuredBuffer<DispatchArgumentsData> dispatch_arguments;
struct SimulationControlData {
    Atomic<uint> any_view_visible;
    uint simulation_allowed;
    uint offscreen_policy;
    uint simulation_control_reserved;
};
[[vk::binding(4, 0)]] RWStructuredBuffer<SimulationControlData> simulation_control;
[[vk::binding(5, 0)]] StructuredBuffer<uint> source_indices;
struct BoundsConstants {
    float4 manual_lower;
    float4 manual_upper;
    uint capacity;
    uint bounds_mode;
    uint requested_offscreen_policy;
    uint force_simulation;
};
INX_ROOT_CONSTANTS ConstantBuffer<BoundsConstants> pc;
)slang";

inline std::string BuildShader(std::string_view body)
{
    std::string result(CommonBindings);
    result += body;
    return result;
}

} // namespace shader_sources::bounds

struct GpuParticleBoundsShaderSources
{
    [[nodiscard]] static std::string_view Prepare() noexcept;
    [[nodiscard]] static std::string_view Reset() noexcept;
    [[nodiscard]] static std::string_view Reduce() noexcept;
};

inline std::string_view GpuParticleBoundsShaderSources::Prepare() noexcept
{
    static const std::string Source =
        shader_sources::bounds::BuildShader(R"slang([shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    // Always-simulate emitters do not consume visibility feedback. Leaving
    // that word to the graphics culler removes a cross-queue read/write race
    // while async simulation overlaps the previous frame's rendering.
    uint was_visible = pc.requested_offscreen_policy == 0u ? 1u : simulation_control[0].any_view_visible.exchange(0u);
    simulation_control[0].offscreen_policy = pc.requested_offscreen_policy;
    simulation_control[0].simulation_allowed = pc.requested_offscreen_policy == 0u || was_visible != 0u || pc.force_simulation != 0u
                             ? 1u
                             : 0u;
    simulation_control[0].simulation_control_reserved = 0u;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleBoundsShaderSources::Reset() noexcept
{
    static const std::string Source = shader_sources::bounds::BuildShader(R"slang(
uint inx_ordered_float(float value) {
    uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint source_count = min(source_indirect_arguments[0].source_instance_count, pc.capacity);
    if (pc.bounds_mode == 1u) {
        bounds[0].min_x.store(inx_ordered_float(pc.manual_lower.x));
        bounds[0].min_y.store(inx_ordered_float(pc.manual_lower.y));
        bounds[0].min_z.store(inx_ordered_float(pc.manual_lower.z));
        bounds[0].max_x.store(inx_ordered_float(pc.manual_upper.x));
        bounds[0].max_y.store(inx_ordered_float(pc.manual_upper.y));
        bounds[0].max_z.store(inx_ordered_float(pc.manual_upper.z));
        bounds[0].bounds_valid = 1u;
        dispatch_arguments[0].dispatch_group_count_x = 0u;
    } else if (simulation_control[0].simulation_allowed != 0u) {
        bounds[0].min_x.store(0xffffffffu);
        bounds[0].min_y.store(0xffffffffu);
        bounds[0].min_z.store(0xffffffffu);
        bounds[0].max_x.store(0u);
        bounds[0].max_y.store(0u);
        bounds[0].max_z.store(0u);
        bounds[0].bounds_valid = source_count > 0u ? 1u : 0u;
        dispatch_arguments[0].dispatch_group_count_x = (source_count + 255u) / 256u;
    } else {
        dispatch_arguments[0].dispatch_group_count_x = 0u;
    }
    bounds[0].bounds_reserved = 0u;
    dispatch_arguments[0].dispatch_group_count_y = 1u;
    dispatch_arguments[0].dispatch_group_count_z = 1u;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleBoundsShaderSources::Reduce() noexcept
{
    static const std::string Source = shader_sources::bounds::BuildShader(R"slang(
uint inx_ordered_float(float value) {
    uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
bool inx_is_finite(float value) {
    return !isnan(value) && !isinf(value);
}
bool inx_is_finite_vec3(float3 value) {
    return inx_is_finite(value.x) && inx_is_finite(value.y) && inx_is_finite(value.z);
}
groupshared uint3 shared_lower[256];
groupshared uint3 shared_upper[256];
[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint local_index = group_thread_id.x;
    uint3 lower_bits = uint3(0xffffffffu);
    uint3 upper_bits = uint3(0u);
    uint index = dispatch_id.x;
    uint source_count = min(source_indirect_arguments[0].source_instance_count, pc.capacity);
    if (simulation_control[0].simulation_allowed != 0u && index < source_count) {
        uint particle_index = source_indices[index];
        if (particle_index < pc.capacity) {
            ParticleVisibilityInstance instance = visibility[particle_index];
            float3 position = instance.position_radius.xyz;
            float radius = instance.position_radius.w;
            bool valid = inx_is_finite_vec3(position) && inx_is_finite(radius);
            if (valid) {
                valid = radius >= 0.0;
                if (valid) {
                    float3 bounds_lower = position - float3(radius);
                    float3 bounds_upper = position + float3(radius);
                    valid = inx_is_finite_vec3(bounds_lower) && inx_is_finite_vec3(bounds_upper);
                    if (valid) {
                        lower_bits = uint3(inx_ordered_float(bounds_lower.x), inx_ordered_float(bounds_lower.y),
                                           inx_ordered_float(bounds_lower.z));
                        upper_bits = uint3(inx_ordered_float(bounds_upper.x), inx_ordered_float(bounds_upper.y),
                                           inx_ordered_float(bounds_upper.z));
                    }
                }
            }
        }
    }

    shared_lower[local_index] = lower_bits;
    shared_upper[local_index] = upper_bits;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (local_index < stride) {
            shared_lower[local_index] = min(shared_lower[local_index], shared_lower[local_index + stride]);
            shared_upper[local_index] = max(shared_upper[local_index], shared_upper[local_index + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (simulation_control[0].simulation_allowed != 0u && local_index == 0u) {
        bounds[0].min_x.min(shared_lower[0].x);
        bounds[0].min_y.min(shared_lower[0].y);
        bounds[0].min_z.min(shared_lower[0].z);
        bounds[0].max_x.max(shared_upper[0].x);
        bounds[0].max_y.max(shared_upper[0].y);
        bounds[0].max_z.max(shared_upper[0].z);
    }
}
)slang");
    return Source;
}

} // namespace infernux::particle
