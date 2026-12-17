#pragma once

#include "SlangCompiler.h"
#include <core/types/ShaderTypes.h>

namespace infernux
{

// Pure geometry declarations shared by native programs, static Python authors
// and their ShaderLibs. Resource ownership stays in the program, never here.
inline const ShaderSourceModule &GetSlangGeometryModule()
{
    static const ShaderSourceModule module{"inx_geometry", "<infernux/shader/geometry>",
                                           R"slang(import inx_lit_scattering;
[__AttributeUsage(_AttributeTargets.Var)]
public struct InxNonFilteringSamplerAttribute {};
public struct InxFragmentOutput
{
    public float4 color : SV_Target0;
    public float depth : SV_Depth;
};
[ForceInline]
public InxFragmentOutput inx_fragment_output(float4 color, float depth)
{
    InxFragmentOutput result;
    result.color = color;
    result.depth = depth;
    return result;
}
public struct InxVertexInput
{
    // One indexed semantic space preserves the canonical locations on both
    // SPIR-V and WGSL, including targets that allocate mixed HLSL semantics.
    [[vk::location(0)]] public float3 position : TEXCOORD0;
    [[vk::location(1)]] public float3 normal : TEXCOORD1;
    [[vk::location(2)]] public float4 tangent : TEXCOORD2;
    [[vk::location(3)]] public float3 color : TEXCOORD3;
    [[vk::location(4)]] public float2 uv0 : TEXCOORD4;
    [[vk::location(5)]] public uint4 bone_indices : TEXCOORD5;
    [[vk::location(6)]] public float4 bone_weights : TEXCOORD6;
    [[vk::location(7)]] public float2 uv1 : TEXCOORD7;
};
public struct InxVertexData
{
    public float3 position_os;
    public float3 normal_os;
    public float4 tangent_os;
    public float3 color;
    public float2 uv0;
    public float2 uv1;
};
public struct InxVertexContext
{
    public float time;
    public float delta_time;
    public uint2 object_id;
    public uint layer_mask;
    public column_major float4x4 model_matrix;
};
public struct InxProjectionContext
{
    public column_major float4x4 view_matrix;
    public column_major float4x4 projection_matrix;
};
[ForceInline]
public InxVertexData inx_vertex_data(InxVertexInput input)
{
    InxVertexData result;
    result.position_os = input.position;
    result.normal_os = input.normal;
    result.tangent_os = input.tangent;
    result.color = input.color;
    result.uv0 = input.uv0;
    result.uv1 = input.uv1;
    return result;
}
public struct InxEngineGlobals
{
    public float4 time;
    public float4 sin_time;
    public float4 cos_time;
    public float4 screen_params;
    public float4 camera_position;
    public float4 projection_params;
    public float4 depth_params;
    public float4 frame_params;
    public uint4 view_options;
    public float2 raster_jitter_pixels;
};
public struct InxMeshInput
{
    public float4 position : SV_Position;
    public float3 position_ws : TEXCOORD0;
    public float3 normal_ws : TEXCOORD1;
    public float4 tangent_ws : TEXCOORD2;
    public float3 color : TEXCOORD3;
    public float2 uv0 : TEXCOORD4;
    public float2 uv1 : TEXCOORD5;
    public float view_depth : TEXCOORD6;
    public float4 line_color : TEXCOORD7;
    public nointerpolation uint2 object_id : TEXCOORD8;
    public nointerpolation uint object_flags : TEXCOORD9;
    public nointerpolation uint layer_mask : TEXCOORD10;
    // Interpolate clip positions before division. Vertex NDC motion is not affine
    // across perspective triangles, especially when vertices cross the eye plane.
    public float4 motion_current_clip : TEXCOORD13;
    public float4 motion_previous_clip : TEXCOORD14;
    public nointerpolation uint surface_id : TEXCOORD12;
};
public struct InxSurfaceData
{
    public float3 albedo;
    public float3 normal_ws;
    public float metallic;
    public float smoothness;
    public float occlusion;
    public float3 emission;
    public float alpha;
    public float specular_highlights;
    public float shading_param0;
    public float shading_param1;
};
public struct InxShadingContext
{
    public float3 position_ws;
    public float3 geometric_normal_ws;
    public float3 shadow_plane_ws;
    public float view_depth;
    public float2 pixel_position;
    public uint layer_mask;
    public bool receives_shadows;
    public uint light_domain;
    public float normal_variance;
};
public float inx_normal_variance(float3 normal_ws)
{
    float3 n = normalize(normal_ws);
    float3 du = ddx(n);
    float3 dv = ddy(n);
    return 0.25 * (dot(du, du) + dot(dv, dv));
}
public InxShadingContext inx_shading_context(float3 position_ws, float3 geometric_normal_ws,
                                            float view_depth, float2 pixel_position,
                                            uint layer_mask, bool receives_shadows, float normal_variance)
{
    InxShadingContext result;
    result.light_domain = 1u;
    result.position_ws = position_ws;
    result.geometric_normal_ws = geometric_normal_ws;
    result.shadow_plane_ws = geometric_normal_ws;
    result.view_depth = view_depth;
    result.pixel_position = pixel_position;
    result.layer_mask = layer_mask;
    result.receives_shadows = receives_shadows;
    result.normal_variance = normal_variance;
    return result;
}
public InxShadingContext inx_shading_context(float3 position_ws, float3 geometric_normal_ws,
                                            float view_depth, float2 pixel_position,
                                            uint layer_mask, bool receives_shadows)
{
    return inx_shading_context(position_ws, geometric_normal_ws, view_depth, pixel_position,
                               layer_mask, receives_shadows, inx_normal_variance(geometric_normal_ws));
}
public InxShadingContext inx_shading_context(float3 position_ws, float3 geometric_normal_ws, float3 shadow_plane_ws,
                                            float view_depth, float2 pixel_position,
                                            uint layer_mask, bool receives_shadows)
{
    InxShadingContext result = inx_shading_context(position_ws, geometric_normal_ws, view_depth, pixel_position,
                                                  layer_mask, receives_shadows);
    result.shadow_plane_ws = shadow_plane_ws;
    return result;
}
public struct InxLight
{
    public float3 direction;
    public float3 color;
    public float attenuation;
    public float shadow;
};
public InxShadingContext inx_shading_context(InxMeshInput input)
{
    InxShadingContext result;
    result.light_domain = 1u;
    result.position_ws = input.position_ws;
    result.geometric_normal_ws = input.normal_ws;
    result.shadow_plane_ws = cross(ddx(input.position_ws), ddy(input.position_ws));
    result.view_depth = input.view_depth;
    result.pixel_position = input.position.xy;
    result.layer_mask = input.layer_mask;
    result.receives_shadows = (input.object_flags & 2u) == 0u;
    result.normal_variance = inx_normal_variance(input.normal_ws);
    return result;
}
public InxSurfaceData inx_surface_data(float3 albedo, float3 normal_ws, float metallic, float smoothness,
                                      float occlusion, float3 emission, float alpha, float specular_highlights,
                                      float shading_param0, float shading_param1)
{
    InxSurfaceData result;
    result.albedo = albedo;
    result.normal_ws = normal_ws;
    result.metallic = metallic;
    result.smoothness = smoothness;
    result.occlusion = occlusion;
    result.emission = emission;
    result.alpha = alpha;
    result.specular_highlights = specular_highlights;
    result.shading_param0 = shading_param0;
    result.shading_param1 = shading_param1;
    return result;
}
public struct InxCameraData
{
    public column_major float4x4 view_projection;
    public column_major float4x4 view;
    public column_major float4x4 projection;
    public column_major float4x4 previous_view_projection;
    public column_major float4x4 inverse_view_projection;
    public float4 projection_params;
    public float4 depth_params;
};
public struct InxShadowParameters
{
    public float4 light_vector;
    public float4 atlas_viewport;
};
public struct InxModelMatrix { public column_major float4x4 value; };
public struct InxInstanceData
{
    public column_major float4x4 previous_model;
    public uint2 object_id;
    public uint object_flags;
    public uint layer_mask;
    public uint4 pose_indices;
};
public struct InxWorldBounds { public float4 minimum; public float4 maximum; };
public struct InxSkinState
{
    public uint bone_offset;
    public uint bone_count;
    public uint flags;
    public uint previous_bone_offset;
};
public float3 inx_transform_normal(float4x4 matrix, float3 normal)
{
    float3 a = float3(matrix[0][0], matrix[1][0], matrix[2][0]);
    float3 b = float3(matrix[0][1], matrix[1][1], matrix[2][1]);
    float3 c = float3(matrix[0][2], matrix[1][2], matrix[2][2]);
    float3 value = cross(b, c) * normal.x + cross(c, a) * normal.y + cross(a, b) * normal.z;
    return normalize(value * sign(dot(a, cross(b, c))));
}
public InxVertexInput inx_skin_vertex(InxVertexInput input, InxSkinState skin,
                                     StructuredBuffer<InxModelMatrix> bones)
{
    if ((skin.flags & 1u) != 0u && skin.bone_count != 0u && input.bone_indices.w != 0x4C494E45u)
    {
        uint4 index = skin.bone_offset + min(input.bone_indices, skin.bone_count - 1u);
        float4x4 matrix = input.bone_weights.x * bones[index.x].value
                       + input.bone_weights.y * bones[index.y].value
                       + input.bone_weights.z * bones[index.z].value
                       + input.bone_weights.w * bones[index.w].value;
        input.position = mul(matrix, float4(input.position, 1.0)).xyz;
        input.normal = inx_transform_normal(matrix, input.normal);
        input.tangent.xyz = normalize(mul((float3x3)matrix, input.tangent.xyz));
        input.tangent.w *= sign(determinant((float3x3)matrix));
    }
    return input;
}
public InxMeshInput inx_transform_vertex(InxVertexInput input, float4x4 model, float4x4 view, float4x4 projection,
                                        InxInstanceData instance)
{
    InxMeshInput result;
    float4 world = mul(model, float4(input.position, 1.0));
    float3 normal = inx_transform_normal(model, input.normal);
    float3 tangent = normalize(mul((float3x3)model, input.tangent.xyz));
    float tangent_sign = input.tangent.w * sign(determinant((float3x3)model));
    bool line = input.bone_indices.w == 0x4C494E45u;
    if (line)
    {
        float3 right = view[0].xyz;
        float3 up = view[1].xyz;
        float3 facing = input.bone_indices.z == 0u ? -view[2].xyz : normal;
        float3 fallback = right - tangent * dot(right, tangent);
        if (dot(fallback, fallback) < 1.0e-8)
            fallback = up - tangent * dot(up, tangent);
        if (dot(fallback, fallback) < 1.0e-10)
            fallback = abs(tangent.x) < 0.9 ? cross(tangent, float3(1, 0, 0)) : cross(tangent, float3(0, 1, 0));
        fallback = normalize(fallback);
        float3 side = cross(facing, tangent);
        float side_length = length(side);
        if (side_length > 0.20)
            side /= side_length;
        else if (side_length > 1.0e-6)
        {
            side /= side_length;
            if (dot(fallback, side) < 0.0) fallback = -fallback;
            side = normalize(lerp(fallback, side, smoothstep(0.025, 0.20, side_length)));
        }
        else side = fallback;
        world.xyz += side * input.bone_weights.x;
        normal = input.bone_indices.y != 0u ? facing : normal;
        tangent_sign = 1.0;
    }
    result.position_ws = world.xyz;
    result.normal_ws = normal;
    result.tangent_ws = float4(tangent, tangent_sign);
    result.color = input.color;
    result.uv0 = input.uv0;
    result.uv1 = input.uv1;
    float4 view_pos = mul(view, world);
    result.view_depth = view_pos.z;
    result.line_color = line ? float4(input.color, input.bone_weights.y) : float4(1.0);
    result.object_id = instance.object_id;
    result.object_flags = instance.object_flags;
    result.layer_mask = instance.layer_mask;
    result.surface_id = instance.pose_indices.w;
    result.position = mul(projection, view_pos);
    result.motion_current_clip = result.position;
    result.motion_previous_clip = result.position;
    // The existing shared camera buffer stores a Vulkan viewport projection.
    // Return canonical Y-up before the common target compiler's clip lowering.
    result.position.y = -result.position.y;
    return result;
}
[ForceInline]
public InxMeshInput inx_transform_rigid_vertex(InxVertexInput input, float4x4 model, float4x4 view,
                                               float4x4 projection, InxInstanceData instance)
{
    InxMeshInput result;
    float4 world = mul(model, float4(input.position, 1.0));
    float3 normal = inx_transform_normal(model, input.normal);
    float3 tangent = normalize(mul((float3x3)model, input.tangent.xyz));
    float tangent_sign = input.tangent.w * sign(determinant((float3x3)model));
    float4 view_pos = mul(view, world);
    result.position_ws = world.xyz;
    result.normal_ws = normal;
    result.tangent_ws = float4(tangent, tangent_sign);
    result.color = input.color;
    result.uv0 = input.uv0;
    result.uv1 = input.uv1;
    result.view_depth = view_pos.z;
    result.line_color = float4(1.0);
    result.object_id = instance.object_id;
    result.object_flags = instance.object_flags;
    result.layer_mask = instance.layer_mask;
    result.surface_id = instance.pose_indices.w;
    result.position = mul(projection, view_pos);
    result.motion_current_clip = result.position;
    result.motion_previous_clip = result.position;
    result.position.y = -result.position.y;
    return result;
}
public InxSurfaceData inx_prepare_surface(InxSurfaceData surface, InxMeshInput input, bool front_facing)
{
    surface.albedo *= input.line_color.rgb;
    surface.alpha *= input.line_color.a;
    float3 normal = dot(surface.normal_ws, surface.normal_ws) > 1e-8 ? surface.normal_ws : input.normal_ws;
    surface.normal_ws = normalize(normal) * (front_facing ? 1.0 : -1.0);
    return surface;
}
public struct InxGBufferOutput
{
    public float4 albedo_metallic : SV_Target0;
    public float4 oct_normal_roughness_ao : SV_Target1;
    public float4 emission_specular : SV_Target2;
    public uint2 surface : SV_Target3;
};
public static const uint INX_PBR_MODEL_ID =
)slang" + std::to_string(ShadingModelId("PBR")) +
                                               R"slang(u;
public static const uint INX_UNLIT_MODEL_ID = )slang" +
                                               std::to_string(ShadingModelId("Unlit")) + R"slang(u;
public static const uint INX_TOON_MODEL_ID = )slang" +
                                               std::to_string(ShadingModelId("Toon")) + R"slang(u;
[ForceInline]
public float2 inx_encode_surface_normal(float3 normal)
{
    normal /= abs(normal.x) + abs(normal.y) + abs(normal.z);
    float2 sign_xy = float2(normal.x >= 0.0 ? 1.0 : -1.0, normal.y >= 0.0 ? 1.0 : -1.0);
    return normal.z >= 0.0 ? normal.xy : (1.0 - abs(normal.yx)) * sign_xy;
}
public InxGBufferOutput inx_pack_gbuffer<let pbr : bool>(InxSurfaceData surface, uint surface_id)
{
    InxGBufferOutput result;
    float roughness = saturate(1.0 - surface.smoothness);
    // Raster quad helper lanes interpolate this primitive, even at its silhouette.
    // Lighting and sparse ray requests subsequently consume the same filtered footprint.
    if (pbr)
        roughness = saturate(sqrt(inx_footprint_ggx_alpha(roughness, inx_normal_variance(surface.normal_ws))));
    result.albedo_metallic = float4(surface.albedo, saturate(surface.metallic));
    result.oct_normal_roughness_ao = float4(inx_encode_surface_normal(surface.normal_ws),
                                            roughness, saturate(surface.occlusion));
    result.emission_specular = float4(surface.emission, saturate(surface.specular_highlights));
    result.surface = uint2(surface_id, packHalf2x16(float2(surface.shading_param0, surface.shading_param1)));
    return result;
}
// Keep color and coverage lanes independently eliminable in every entry.
[ForceInline]
public float4 inx_make_float4(float v0)
{
    return float4(v0, v0, v0, v0);
}

[ForceInline]
public float4 inx_make_float4(float4 v0)
{
    return float4(v0.x, v0.y, v0.z, v0.w);
}

[ForceInline]
public float4 inx_make_float4(float3 v0, float v1)
{
    return float4(v0.x, v0.y, v0.z, v1);
}

[ForceInline]
public float4 inx_make_float4(float v0, float3 v1)
{
    return float4(v0, v1.x, v1.y, v1.z);
}

[ForceInline]
public float4 inx_make_float4(float2 v0, float2 v1)
{
    return float4(v0.x, v0.y, v1.x, v1.y);
}

[ForceInline]
public float4 inx_make_float4(float2 v0, float v1, float v2)
{
    return float4(v0.x, v0.y, v1, v2);
}

[ForceInline]
public float4 inx_make_float4(float v0, float2 v1, float v2)
{
    return float4(v0, v1.x, v1.y, v2);
}

[ForceInline]
public float4 inx_make_float4(float v0, float v1, float2 v2)
{
    return float4(v0, v1, v2.x, v2.y);
}

[ForceInline]
public float4 inx_make_float4(float v0, float v1, float v2, float v3)
{
    return float4(v0, v1, v2, v3);
}
)slang"};
    return module;
}

} // namespace infernux
