
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] StructuredBuffer<float> grid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

float gs3d_fetch(int b, uint c, uint C, int iz, int iy, int ix, int ID, int IH, int IW, int pad_mode)
{
    if (pad_mode == 1) {
        int zc = clamp(iz, 0, ID - 1);
        int yc = clamp(iy, 0, IH - 1);
        int xc = clamp(ix, 0, IW - 1);
        return X[(((uint(b) * C + c) * uint(ID) + uint(zc)) * uint(IH) + uint(yc)) * uint(IW) + uint(xc)];
    }
    if (ix < 0 || ix >= IW || iy < 0 || iy >= IH || iz < 0 || iz >= ID) return 0.0f;
    return X[(((uint(b) * C + c) * uint(ID) + uint(iz)) * uint(IH) + uint(iy)) * uint(IW) + uint(ix)];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(11u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint C = meta_u(2u);
    int ID = meta_i(3u), IH = meta_i(4u), IW = meta_i(5u);
    uint OD = meta_u(6u), OH = meta_u(7u), OW = meta_u(8u);
    int interp = meta_i(9u);
    int pad_mode = meta_i(10u);
    int align_c = meta_i(12u);

    uint out_sp = OD * OH * OW;
    uint sp = idx % out_sp;
    uint bc = idx / out_sp;
    uint c = bc % C;
    int b = int(bc / C);

    uint g_pt = uint(b) * out_sp + sp;
    float gx = grid[g_pt * 3u];
    float gy = grid[g_pt * 3u + 1u];
    float gz = grid[g_pt * 3u + 2u];

    float sx = (align_c != 0) ? (float(IW - 1) * 0.5f) : (float(IW) * 0.5f);
    float sy = (align_c != 0) ? (float(IH - 1) * 0.5f) : (float(IH) * 0.5f);
    float sz = (align_c != 0) ? (float(ID - 1) * 0.5f) : (float(ID) * 0.5f);
    float px = gx * sx + float(IW - 1) * 0.5f;
    float py = gy * sy + float(IH - 1) * 0.5f;
    float pz = gz * sz + float(ID - 1) * 0.5f;

    if (interp == 0) {
        int ix = int(round(px));
        int iy = int(round(py));
        int iz = int(round(pz));
        out_buf[idx] = gs3d_fetch(b, c, C, iz, iy, ix, ID, IH, IW, pad_mode);
        return;
    }

    int x0 = int(floor(px));
    int y0 = int(floor(py));
    int z0 = int(floor(pz));
    float wx = px - float(x0);
    float wy = py - float(y0);
    float wz = pz - float(z0);

    float v000 = gs3d_fetch(b, c, C, z0,     y0,     x0,     ID, IH, IW, pad_mode);
    float v100 = gs3d_fetch(b, c, C, z0,     y0,     x0 + 1, ID, IH, IW, pad_mode);
    float v010 = gs3d_fetch(b, c, C, z0,     y0 + 1, x0,     ID, IH, IW, pad_mode);
    float v110 = gs3d_fetch(b, c, C, z0,     y0 + 1, x0 + 1, ID, IH, IW, pad_mode);
    float v001 = gs3d_fetch(b, c, C, z0 + 1, y0,     x0,     ID, IH, IW, pad_mode);
    float v101 = gs3d_fetch(b, c, C, z0 + 1, y0,     x0 + 1, ID, IH, IW, pad_mode);
    float v011 = gs3d_fetch(b, c, C, z0 + 1, y0 + 1, x0,     ID, IH, IW, pad_mode);
    float v111 = gs3d_fetch(b, c, C, z0 + 1, y0 + 1, x0 + 1, ID, IH, IW, pad_mode);

    float c00 = v000 * (1.0f - wx) + v100 * wx;
    float c10 = v010 * (1.0f - wx) + v110 * wx;
    float c01 = v001 * (1.0f - wx) + v101 * wx;
    float c11 = v011 * (1.0f - wx) + v111 * wx;
    out_buf[idx] = (c00 * (1.0f - wy) + c10 * wy) * (1.0f - wz) + (c01 * (1.0f - wy) + c11 * wy) * wz;
}
