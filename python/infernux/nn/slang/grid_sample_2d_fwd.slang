
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] StructuredBuffer<float> grid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

float gs2d_fetch(int b, uint c, uint C, int iy, int ix, int IH, int IW, int pad_mode)
{
    if (pad_mode == 1) {
        int yc = clamp(iy, 0, IH - 1);
        int xc = clamp(ix, 0, IW - 1);
        return X[((uint(b) * C + c) * uint(IH) + uint(yc)) * uint(IW) + uint(xc)];
    }
    if (ix < 0 || ix >= IW || iy < 0 || iy >= IH) return 0.0f;
    return X[((uint(b) * C + c) * uint(IH) + uint(iy)) * uint(IW) + uint(ix)];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(9u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint C = meta_u(2u);
    int IH = meta_i(3u), IW = meta_i(4u);
    uint OH = meta_u(5u), OW = meta_u(6u);
    int interp = meta_i(7u);    // 0=nearest, 1=bilinear
    int pad_mode = meta_i(8u);  // 0=zeros, 1=border
    int align_c = meta_i(10u);

    uint oh_ow = OH * OW;
    uint sp = idx % oh_ow;
    uint bc = idx / oh_ow;
    uint c = bc % C;
    int b = int(bc / C);

    uint g_pt = uint(b) * oh_ow + sp;
    float gx = grid[g_pt * 2u];
    float gy = grid[g_pt * 2u + 1u];

    float sx = (align_c != 0) ? (float(IW - 1) * 0.5f) : (float(IW) * 0.5f);
    float sy = (align_c != 0) ? (float(IH - 1) * 0.5f) : (float(IH) * 0.5f);
    float px = gx * sx + float(IW - 1) * 0.5f;
    float py = gy * sy + float(IH - 1) * 0.5f;

    if (interp == 0) {
        int ix = int(round(px));
        int iy = int(round(py));
        out_buf[idx] = gs2d_fetch(b, c, C, iy, ix, IH, IW, pad_mode);
        return;
    }

    int x0 = int(floor(px));
    int y0 = int(floor(py));
    float wx = px - float(x0);
    float wy = py - float(y0);

    float Ia = gs2d_fetch(b, c, C, y0, x0, IH, IW, pad_mode);
    float Ib = gs2d_fetch(b, c, C, y0, x0 + 1, IH, IW, pad_mode);
    float Ic = gs2d_fetch(b, c, C, y0 + 1, x0, IH, IW, pad_mode);
    float Id = gs2d_fetch(b, c, C, y0 + 1, x0 + 1, IH, IW, pad_mode);

    out_buf[idx] = Ia * (1.0f - wx) * (1.0f - wy)
                 + Ib * wx * (1.0f - wy)
                 + Ic * (1.0f - wx) * wy
                 + Id * wx * wy;
}
