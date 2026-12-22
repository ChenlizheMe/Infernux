public float4 fullscreen_triangle_position(uint id)
{
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * 2 - 1, 0, 1);
}
