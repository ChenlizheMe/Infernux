
int wrap_coord_b(int c, int sz, int wrap_mode)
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
    uint pt = tid.x + tid.y * meta_u(7u) * 256u;
    uint n_pts = meta_u(0u);
    if (pt >= n_pts) return;

    int H = meta_i(1u);
    int W = meta_i(2u);
    uint C = meta_u(3u);
    int align_c = meta_i(4u);
    int wrap_m = meta_i(5u);
    int flags = meta_i(6u); // bit0=need_dtex, bit1=need_duv

    float u = uv_buf[pt * 2u];
    float v = uv_buf[pt * 2u + 1u];
    float sx = (align_c != 0) ? float(max(W - 1, 0)) : float(W);
    float sy = (align_c != 0) ? float(max(H - 1, 0)) : float(H);
    float px = (align_c != 0) ? (u * sx) : (u * sx - 0.5f);
    float py = (align_c != 0) ? (v * sy) : (v * sy - 0.5f);

    int x0 = int(floor(px));
    int y0 = int(floor(py));
    float wx = px - float(x0);
    float wy = py - float(y0);

    int x0c = wrap_coord_b(x0, W, wrap_m);
    int x1c = wrap_coord_b(x0 + 1, W, wrap_m);
    int y0c = wrap_coord_b(y0, H, wrap_m);
    int y1c = wrap_coord_b(y0 + 1, H, wrap_m);

    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx * wy;

    float du = 0.0f;
    float dv = 0.0f;
    for (uint c = 0u; c < C; ++c) {
        float go = grad_out[pt * C + c];
        uint i00 = uint(y0c * W + x0c) * C + c;
        uint i10 = uint(y0c * W + x1c) * C + c;
        uint i01 = uint(y1c * W + x0c) * C + c;
        uint i11 = uint(y1c * W + x1c) * C + c;
        if ((flags & 1) != 0) {
            atomic_add_d_tex(i00, go * w00);
            atomic_add_d_tex(i10, go * w10);
            atomic_add_d_tex(i01, go * w01);
            atomic_add_d_tex(i11, go * w11);
        }
        if ((flags & 2) != 0) {
            float v00 = tex_hwc[i00];
            float v10 = tex_hwc[i10];
            float v01 = tex_hwc[i01];
            float v11 = tex_hwc[i11];
            du += go * ((v10 - v00) * (1.0f - wy) + (v11 - v01) * wy);
            dv += go * ((v01 - v00) * (1.0f - wx) + (v11 - v10) * wx);
        }
    }
    if ((flags & 2) != 0) {
        d_uv[pt * 2u] = du * sx;
        d_uv[pt * 2u + 1u] = dv * sy;
    }
}
