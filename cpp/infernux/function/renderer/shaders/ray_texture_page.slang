import inx_builtin_fullscreen_triangle;

struct NormalizeParameters
{
    float4 inverse_size_and_lod;
};
ConstantBuffer<NormalizeParameters> parameters;
Texture2D<float4> source_texture;
SamplerState source_sampler;

[shader("vertex")]
float4 vertex_main(uint id : SV_VulkanVertexID) : SV_Position
{
    return fullscreen_triangle_position(id);
}

[shader("fragment")]
float4 fragment_main(float4 position : SV_Position) : SV_Target0
{
    let sample_parameters = parameters.inverse_size_and_lod;
    return source_texture.SampleLevel(source_sampler, position.xy * sample_parameters.xy, sample_parameters.z);
}
