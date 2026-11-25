import inx_builtin_fullscreen_triangle;

struct Region
{
    int4 offset;
};
ConstantBuffer<Region> parameters;

[shader("vertex")]
float4 vertex_main(uint id : SV_VulkanVertexID) : SV_Position
{
    return fullscreen_triangle_position(id);
}

#if INX_REGION_DEPTH
#define REGION_VALUE float
#define REGION_OUTPUT SV_Depth
#if INX_REGION_MULTISAMPLE
DepthTexture2DMS source_texture;
#else
DepthTexture2D source_texture;
#endif
#else
#define REGION_VALUE float4
#define REGION_OUTPUT SV_Target0
#if INX_REGION_MULTISAMPLE
Texture2DMS<float4> source_texture;
#else
Texture2D<float4> source_texture;
#endif
#endif

[shader("fragment")]
#if INX_REGION_MULTISAMPLE
REGION_VALUE fragment_main(float4 position : SV_Position, uint sample_index : SV_SampleIndex) : REGION_OUTPUT
{
    int2 pixel = int2(position.xy) + parameters.offset.xy;
    return source_texture.Load(pixel, int(sample_index));
}
#else
REGION_VALUE fragment_main(float4 position : SV_Position) : REGION_OUTPUT
{
    int2 pixel = int2(position.xy) + parameters.offset.xy;
    return source_texture.Load(int3(pixel, 0));
}
#endif
