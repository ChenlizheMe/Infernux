
[[vk::binding(0, 0)]] StructuredBuffer<float> tex_hwc;
[[vk::binding(1, 0)]] StructuredBuffer<float> uv_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

int wrap_coord(int c, int sz, int wrap_mode)
{
    if (sz <= 0) return 0;
    if (wrap_mode == 1) {
        int r = c % sz;
        return (r < 0) ? (r + sz) : r;
    }
    return clamp(c, 0, sz - 1);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(6u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    int H = meta_i(1u);
    int W = meta_i(2u);
    uint C = meta_u(3u);
    int align_c = meta_i(4u);
    int wrap_m = meta_i(5u);

    uint c = idx % C;
    uint pt = idx / C;
    float u = uv_buf[pt * 2u];
    float v = uv_buf[pt * 2u + 1u];

    float px = (align_c != 0) ? (u * float(max(W - 1, 0))) : (u * float(W) - 0.5f);
    float py = (align_c != 0) ? (v * float(max(H - 1, 0))) : (v * float(H) - 0.5f);
    int x0 = int(floor(px));
    int y0 = int(floor(py));
    float wx = px - float(x0);
    float wy = py - float(y0);

    int x0c = wrap_coord(x0, W, wrap_m);
    int x1c = wrap_coord(x0 + 1, W, wrap_m);
    int y0c = wrap_coord(y0, H, wrap_m);
    int y1c = wrap_coord(y0 + 1, H, wrap_m);

    float v00 = tex_hwc[(uint(y0c * W + x0c)) * C + c];
    float v10 = tex_hwc[(uint(y0c * W + x1c)) * C + c];
    float v01 = tex_hwc[(uint(y1c * W + x0c)) * C + c];
    float v11 = tex_hwc[(uint(y1c * W + x1c)) * C + c];

    out_buf[idx] = (v00 * (1.0f - wx) + v10 * wx) * (1.0f - wy) + (v01 * (1.0f - wx) + v11 * wx) * wy;
}
