#pragma once

#include <string>
#include <string_view>

namespace infernux::particle
{

namespace shader_sources::cull
{

inline constexpr std::string_view CommonBindings = R"slang(
struct ParticleVisibilityInstance {
    float4 position_radius;
};
struct ParticleRenderInstance {
    float4 position_size;
    float4 color;
    float4 rotation_custom;
    float4 scale_custom;
    uint4 ribbon_data;
    float4 custom_data;
    float4 custom_data1;
    float4 previous_position_history;
};
[[vk::binding(0, 0)]] StructuredBuffer<ParticleVisibilityInstance> visibility;
struct SourceIndirectArgumentsData {
    uint source_vertex_count;
    uint source_instance_count;
    uint source_first_vertex;
    uint source_first_instance;
};
[[vk::binding(1, 0)]] StructuredBuffer<SourceIndirectArgumentsData> source_indirect_arguments;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> visible_indices;
struct DrawIndirectArgumentsData {
    uint draw_vertex_count;
    Atomic<uint> draw_instance_count;
    uint draw_first_vertex;
    uint draw_first_instance;
};
[[vk::binding(3, 0)]] RWStructuredBuffer<DrawIndirectArgumentsData> draw_indirect_arguments;
struct SortDispatchArgumentsData {
    uint sort_group_count_x;
    uint sort_group_count_y;
    uint sort_group_count_z;
    uint stats_source_count;
    uint stats_flags;
};
[[vk::binding(4, 0)]] INX_CULL_ARGUMENTS<SortDispatchArgumentsData> sort_dispatch_arguments;
struct BoundsData {
    uint bounds_min_x;
    uint bounds_min_y;
    uint bounds_min_z;
    uint bounds_max_x;
    uint bounds_max_y;
    uint bounds_max_z;
    uint bounds_valid;
    uint bounds_reserved;
};
[[vk::binding(5, 0)]] StructuredBuffer<BoundsData> bounds;
struct SimulationControlData {
    Atomic<uint> any_view_visible;
    uint simulation_allowed;
    uint offscreen_policy;
    uint simulation_control_reserved;
};
[[vk::binding(6, 0)]] RWStructuredBuffer<SimulationControlData> simulation_control;
[[vk::binding(7, 0)]] StructuredBuffer<uint> source_indices;
[[vk::binding(8, 0)]] StructuredBuffer<ParticleRenderInstance> ribbon_instances;
struct CullConstants {
    float4 frustum_planes[6];
    uint capacity;
    uint vertex_count;
    uint mode;
    uint view_enabled;
};
INX_ROOT_CONSTANTS ConstantBuffer<CullConstants> pc;
)slang";

inline std::string BuildShader(std::string_view body, bool writableArguments = true)
{
    std::string result = writableArguments ? "#define INX_CULL_ARGUMENTS RWStructuredBuffer\n"
                                           : "#define INX_CULL_ARGUMENTS StructuredBuffer\n";
    result += CommonBindings;
    result += body;
    return result;
}

} // namespace shader_sources::cull

struct GpuParticleCullShaderSources
{
    [[nodiscard]] static std::string_view Reset() noexcept;
    [[nodiscard]] static std::string_view Cull() noexcept;
    [[nodiscard]] static std::string_view Finalize() noexcept;
};

inline std::string_view GpuParticleCullShaderSources::Reset() noexcept
{
    static const std::string Source =
        shader_sources::cull::BuildShader(R"slang([shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    bool ribbon_segments = (pc.mode & 1u) == 1u;
    draw_indirect_arguments[0].draw_vertex_count = ribbon_segments ? 6u : pc.vertex_count;
    draw_indirect_arguments[0].draw_instance_count.store(0u);
    draw_indirect_arguments[0].draw_first_vertex = source_indirect_arguments[0].source_first_vertex;
    draw_indirect_arguments[0].draw_first_instance = source_indirect_arguments[0].source_first_instance;
    uint source_count = ribbon_segments
        ? min(source_indirect_arguments[0].source_vertex_count / 6u, pc.capacity > 0u ? pc.capacity - 1u : 0u)
        : min(source_indirect_arguments[0].source_instance_count, pc.capacity);
    sort_dispatch_arguments[0].stats_source_count = source_count;
    sort_dispatch_arguments[0].stats_flags = (bounds[0].bounds_valid != 0u ? 1u : 0u) | (ribbon_segments ? 4u : 0u);
    bool bounds_visible = true;
    bool bounds_fully_inside = false;
    if (bounds[0].bounds_valid != 0u) {
        uint ordered_min[3] = {bounds[0].bounds_min_x, bounds[0].bounds_min_y, bounds[0].bounds_min_z};
        uint ordered_max[3] = {bounds[0].bounds_max_x, bounds[0].bounds_max_y, bounds[0].bounds_max_z};
        float3 lower;
        float3 upper;
        for (uint axis = 0u; axis < 3u; ++axis) {
            uint min_bits = (ordered_min[axis] & 0x80000000u) != 0u
                                ? (ordered_min[axis] ^ 0x80000000u)
                                : ~ordered_min[axis];
            uint max_bits = (ordered_max[axis] & 0x80000000u) != 0u
                                ? (ordered_max[axis] ^ 0x80000000u)
                                : ~ordered_max[axis];
            lower[axis] = asfloat(min_bits);
            upper[axis] = asfloat(max_bits);
        }
        bounds_fully_inside = true;
        for (uint plane_index = 0u; plane_index < 6u; ++plane_index) {
            float4 plane = pc.frustum_planes[plane_index];
            float3 positive_vertex = select(plane.xyz >= float3(0.0), upper, lower);
            if (dot(plane.xyz, positive_vertex) + plane.w < 0.0)
                bounds_visible = false;
            float3 negative_vertex = select(plane.xyz < float3(0.0), upper, lower);
            if (dot(plane.xyz, negative_vertex) + plane.w < 0.0)
                bounds_fully_inside = false;
        }
    }
    bool visible_in_view = pc.view_enabled != 0u && (bounds[0].bounds_valid == 0u || bounds_visible);
    if (visible_in_view) sort_dispatch_arguments[0].stats_flags |= 2u;
    // Reset publishes immutable culling flags separately from the counter.
    // All workgroups consume the same flag while atomically appending indices.
    if (bounds_fully_inside) sort_dispatch_arguments[0].stats_flags |= 8u;
    if (visible_in_view) simulation_control[0].any_view_visible.or(1u);
    sort_dispatch_arguments[0].sort_group_count_x = visible_in_view ? (source_count + 255u) / 256u : 0u;
    sort_dispatch_arguments[0].sort_group_count_y = 1u;
    sort_dispatch_arguments[0].sort_group_count_z = 1u;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleCullShaderSources::Cull() noexcept
{
    static const std::string Source = shader_sources::cull::BuildShader(R"slang(
[[vk::binding(9, 0)]] StructuredBuffer<uint> scene_hiz;
groupshared Atomic<uint> local_visible_count;
groupshared uint global_base;

bool inx_visible_sphere(float3 center, float radius) {
    for (uint plane_index = 0u; plane_index < 6u; ++plane_index) {
        float4 plane = pc.frustum_planes[plane_index];
        if (dot(plane.xyz, center) + plane.w < -radius) return false;
    }
    return true;
}

bool inx_occluded_by_hiz(float3 center, float radius) {
    if ((pc.mode & 2u) == 0u) return false;
    uint level_count = scene_hiz[0];
    if (level_count == 0u) return false;
    uint scene_w = scene_hiz[1];
    uint scene_h = scene_hiz[2];
    if (scene_w == 0u || scene_h == 0u) return false;
    float4 vp0 = asfloat(uint4(scene_hiz[56], scene_hiz[57], scene_hiz[58], scene_hiz[59]));
    float4 vp1 = asfloat(uint4(scene_hiz[60], scene_hiz[61], scene_hiz[62], scene_hiz[63]));
    float4 vp2 = asfloat(uint4(scene_hiz[64], scene_hiz[65], scene_hiz[66], scene_hiz[67]));
    float4 vp3 = asfloat(uint4(scene_hiz[68], scene_hiz[69], scene_hiz[70], scene_hiz[71]));
    float4 c_clip = vp0 * center.x + vp1 * center.y + vp2 * center.z + vp3;
    float4 dx = vp0 * radius;
    float4 dy = vp1 * radius;
    float4 dz = vp2 * radius;
    float min_w = c_clip.w - abs(dx.w) - abs(dy.w) - abs(dz.w);
    if (min_w <= 1.0e-4f) return false;
    float2 ndc_min = float2(1.0e30f, 1.0e30f);
    float2 ndc_max = float2(-1.0e30f, -1.0e30f);
    float nearest_z = -1.0e30f;
    [unroll] for (uint corner = 0u; corner < 8u; ++corner) {
        float4 p = c_clip
                 + (((corner & 1u) != 0u) ? dx : -dx)
                 + (((corner & 2u) != 0u) ? dy : -dy)
                 + (((corner & 4u) != 0u) ? dz : -dz);
        float inv_w = 1.0f / p.w;
        float3 ndc = p.xyz * inv_w;
        ndc_min = min(ndc_min, ndc.xy);
        ndc_max = max(ndc_max, ndc.xy);
        nearest_z = max(nearest_z, ndc.z);
    }
    if (nearest_z > 1.0f) return false;
    if (ndc_max.x < -1.0f || ndc_min.x > 1.0f || ndc_max.y < -1.0f || ndc_min.y > 1.0f)
        return false;
    float2 uv_min = saturate(ndc_min * 0.5f + 0.5f);
    float2 uv_max = saturate(ndc_max * 0.5f + 0.5f);
    uint px0 = min(scene_w - 1u, uint(max(0.0f, floor(uv_min.x * float(scene_w) - 0.5f))));
    uint py0 = min(scene_h - 1u, uint(max(0.0f, floor(uv_min.y * float(scene_h) - 0.5f))));
    uint px1 = min(scene_w - 1u, uint(max(0.0f, floor(uv_max.x * float(scene_w) + 0.5f))));
    uint py1 = min(scene_h - 1u, uint(max(0.0f, floor(uv_max.y * float(scene_h) + 0.5f))));
    uint span = max(px1 > px0 ? (px1 - px0) : 0u, py1 > py0 ? (py1 - py0) : 0u);
    uint coarse_mip = min(span > 0u ? firstbithigh(span) : 0u, level_count - 1u);
    uint mip = coarse_mip > 0u ? (coarse_mip - 1u) : 0u;
    uint desc_base = 4u + 4u * mip;
    uint mip_offset = scene_hiz[desc_base];
    uint mip_w = scene_hiz[desc_base + 1u];
    uint mip_h = scene_hiz[desc_base + 2u];
    if (mip_w == 0u || mip_h == 0u) return false;
    uint shift = mip + 1u;
    uint tx0 = min(px0 >> shift, mip_w - 1u);
    uint tx1 = min(px1 >> shift, mip_w - 1u);
    uint ty0 = min(py0 >> shift, mip_h - 1u);
    uint ty1 = min(py1 >> shift, mip_h - 1u);
    float farthest_z = 1.0f;
    for (uint ty = ty0; ty <= ty1; ++ty) {
        uint row = mip_offset + ty * mip_w;
        for (uint tx = tx0; tx <= tx1; ++tx) {
            farthest_z = min(farthest_z, asfloat(scene_hiz[row + tx]));
        }
    }
    return nearest_z + 1.0e-5f < farthest_z;
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    bool bounds_fully_inside = (sort_dispatch_arguments[0].stats_flags & 8u) != 0u;
    if (group_index == 0u) {
        local_visible_count.store(0u);
        global_base = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint source_index = dispatch_id.x;
    bool ribbon_segments = (pc.mode & 1u) == 1u;
    float radius_scale = pc.view_enabled != 0u ? max(1.0f, asfloat(pc.view_enabled)) : 1.0f;
    uint source_count = ribbon_segments
        ? min(source_indirect_arguments[0].source_vertex_count / 6u, pc.capacity > 0u ? pc.capacity - 1u : 0u)
        : min(source_indirect_arguments[0].source_instance_count, pc.capacity);
    bool visible = false;
    uint output_value = 0u;
    if (ribbon_segments) {
        if (source_index < source_count) {
            uint first_index = source_indices[source_index];
            uint second_index = source_indices[source_index + 1u];
            if (first_index < pc.capacity && second_index < pc.capacity) {
                ParticleRenderInstance first_metadata = ribbon_instances[first_index];
                ParticleRenderInstance second_metadata = ribbon_instances[second_index];
                ParticleVisibilityInstance first = visibility[first_index];
                ParticleVisibilityInstance second = visibility[second_index];
                if (first_metadata.ribbon_data.x == second_metadata.ribbon_data.x &&
                    (second_metadata.ribbon_data.z & 1u) == 0u) {
                    float3 seg_center = (first.position_radius.xyz + second.position_radius.xyz) * 0.5;
                    float seg_radius = length(second.position_radius.xyz - first.position_radius.xyz) * 0.5 +
                                       max(abs(first.position_radius.w), abs(second.position_radius.w)) * 0.5;
                    visible = (bounds_fully_inside || inx_visible_sphere(seg_center, seg_radius)) &&
                              !inx_occluded_by_hiz(seg_center, seg_radius);
                    output_value = source_index;
                }
            }
        }
    } else {
        if (source_index < source_count) {
            uint particle_index = source_indices[source_index];
            if (particle_index < pc.capacity) {
                ParticleVisibilityInstance instance = visibility[particle_index];
                float3 center = instance.position_radius.xyz;
                float radius = abs(instance.position_radius.w) * radius_scale;
                visible = (bounds_fully_inside || inx_visible_sphere(center, radius)) &&
                          !inx_occluded_by_hiz(center, radius);
                output_value = particle_index;
            }
        }
    }

    uint local_output_index = 0u;
    if (visible) local_output_index = local_visible_count.add(1u);
    GroupMemoryBarrierWithGroupSync();
    if (group_index == 0u) global_base = draw_indirect_arguments[0].draw_instance_count.add(local_visible_count.load());
    GroupMemoryBarrierWithGroupSync();

    if (visible && global_base < pc.capacity && local_output_index < pc.capacity - global_base) {
        visible_indices[global_base + local_output_index] = output_value;
    }
}
)slang",
                                                                        false);
    return Source;
}

inline std::string_view GpuParticleCullShaderSources::Finalize() noexcept
{
    static const std::string Source =
        shader_sources::cull::BuildShader(R"slang([shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    // A skipped (empty or coarse-rejected) Cull retains Reset's zero count.
    uint visible_count = min(draw_indirect_arguments[0].draw_instance_count.load(), pc.capacity);
    draw_indirect_arguments[0].draw_instance_count.store(visible_count);
    sort_dispatch_arguments[0].sort_group_count_x = (visible_count + 255u) / 256u;
    sort_dispatch_arguments[0].sort_group_count_y = 1u;
    sort_dispatch_arguments[0].sort_group_count_z = 1u;
}
)slang");
    return Source;
}

} // namespace infernux::particle
