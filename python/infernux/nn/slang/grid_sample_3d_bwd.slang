
float gs3d_bwd_fetch(int b, uint c, uint C, int iz, int iy, int ix, int ID, int IH, int IW, int pad_mode)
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

void gs3d_bwd_scatter(int b, uint c, uint C, int iz, int iy, int ix, int ID, int IH, int IW, int pad_mode, float val)
{
    if (pad_mode == 1) {
        int zc = clamp(iz, 0, ID - 1);
        int yc = clamp(iy, 0, IH - 1);
        int xc = clamp(ix, 0, IW - 1);
        atomic_add_dX((((uint(b) * C + c) * uint(ID) + uint(zc)) * uint(IH) + uint(yc)) * uint(IW) + uint(xc), val);
    } else if (ix >= 0 && ix < IW && iy >= 0 && iy < IH && iz >= 0 && iz < ID) {
        atomic_add_dX((((uint(b) * C + c) * uint(ID) + uint(iz)) * uint(IH) + uint(iy)) * uint(IW) + uint(ix), val);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint pt = tid.x + tid.y * meta_u(11u) * 256u;
    uint n_pts = meta_u(0u);
    if (pt >= n_pts) return;

    uint C = meta_u(2u);
    int ID = meta_i(3u), IH = meta_i(4u), IW = meta_i(5u);
    uint OD = meta_u(6u), OH = meta_u(7u), OW = meta_u(8u);
    int interp = meta_i(9u);
    int pad_mode = meta_i(10u);
    int align_c = meta_i(12u);
    int flags = meta_i(13u);

    uint out_sp = OD * OH * OW;
    uint sp = pt % out_sp;
    int b = int(pt / out_sp);

    float gx = grid[pt * 3u];
    float gy = grid[pt * 3u + 1u];
    float gz = grid[pt * 3u + 2u];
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
        if ((flags & 1) != 0) {
            for (uint c = 0u; c < C; ++c) {
                float go = grad_out[(uint(b) * C + c) * out_sp + sp];
                gs3d_bwd_scatter(b, c, C, iz, iy, ix, ID, IH, IW, pad_mode, go);
            }
        }
        if ((flags & 2) != 0) {
            dGrid[pt * 3u] = 0.0f;
            dGrid[pt * 3u + 1u] = 0.0f;
            dGrid[pt * 3u + 2u] = 0.0f;
        }
        return;
    }

    int x0 = int(floor(px));
    int y0 = int(floor(py));
    int z0 = int(floor(pz));
    float wx = px - float(x0);
    float wy = py - float(y0);
    float wz = pz - float(z0);

    float w000 = (1.0f - wx) * (1.0f - wy) * (1.0f - wz);
    float w100 = wx * (1.0f - wy) * (1.0f - wz);
    float w010 = (1.0f - wx) * wy * (1.0f - wz);
    float w110 = wx * wy * (1.0f - wz);
    float w001 = (1.0f - wx) * (1.0f - wy) * wz;
    float w101 = wx * (1.0f - wy) * wz;
    float w011 = (1.0f - wx) * wy * wz;
    float w111 = wx * wy * wz;

    float dgx = 0.0f;
    float dgy = 0.0f;
    float dgz = 0.0f;
    for (uint c = 0u; c < C; ++c) {
        float go = grad_out[(uint(b) * C + c) * out_sp + sp];
        if ((flags & 1) != 0) {
            gs3d_bwd_scatter(b, c, C, z0,     y0,     x0,     ID, IH, IW, pad_mode, go * w000);
            gs3d_bwd_scatter(b, c, C, z0,     y0,     x0 + 1, ID, IH, IW, pad_mode, go * w100);
            gs3d_bwd_scatter(b, c, C, z0,     y0 + 1, x0,     ID, IH, IW, pad_mode, go * w010);
            gs3d_bwd_scatter(b, c, C, z0,     y0 + 1, x0 + 1, ID, IH, IW, pad_mode, go * w110);
            gs3d_bwd_scatter(b, c, C, z0 + 1, y0,     x0,     ID, IH, IW, pad_mode, go * w001);
            gs3d_bwd_scatter(b, c, C, z0 + 1, y0,     x0 + 1, ID, IH, IW, pad_mode, go * w101);
            gs3d_bwd_scatter(b, c, C, z0 + 1, y0 + 1, x0,     ID, IH, IW, pad_mode, go * w011);
            gs3d_bwd_scatter(b, c, C, z0 + 1, y0 + 1, x0 + 1, ID, IH, IW, pad_mode, go * w111);
        }
        if ((flags & 2) != 0) {
            float v000 = gs3d_bwd_fetch(b, c, C, z0,     y0,     x0,     ID, IH, IW, pad_mode);
            float v100 = gs3d_bwd_fetch(b, c, C, z0,     y0,     x0 + 1, ID, IH, IW, pad_mode);
            float v010 = gs3d_bwd_fetch(b, c, C, z0,     y0 + 1, x0,     ID, IH, IW, pad_mode);
            float v110 = gs3d_bwd_fetch(b, c, C, z0,     y0 + 1, x0 + 1, ID, IH, IW, pad_mode);
            float v001 = gs3d_bwd_fetch(b, c, C, z0 + 1, y0,     x0,     ID, IH, IW, pad_mode);
            float v101 = gs3d_bwd_fetch(b, c, C, z0 + 1, y0,     x0 + 1, ID, IH, IW, pad_mode);
            float v011 = gs3d_bwd_fetch(b, c, C, z0 + 1, y0 + 1, x0,     ID, IH, IW, pad_mode);
            float v111 = gs3d_bwd_fetch(b, c, C, z0 + 1, y0 + 1, x0 + 1, ID, IH, IW, pad_mode);

            dgx += go * (
                ((v100 - v000) * (1.0f - wy) + (v110 - v010) * wy) * (1.0f - wz)
                + ((v101 - v001) * (1.0f - wy) + (v111 - v011) * wy) * wz
            );
            dgy += go * (
                ((v010 - v000) * (1.0f - wx) + (v110 - v100) * wx) * (1.0f - wz)
                + ((v011 - v001) * (1.0f - wx) + (v111 - v101) * wx) * wz
            );
            dgz += go * (
                ((v001 - v000) * (1.0f - wx) + (v101 - v100) * wx) * (1.0f - wy)
                + ((v011 - v010) * (1.0f - wx) + (v111 - v110) * wx) * wy
            );
        }
    }
    if ((flags & 2) != 0) {
        dGrid[pt * 3u] = dgx * sx;
        dGrid[pt * 3u + 1u] = dgy * sy;
        dGrid[pt * 3u + 2u] = dgz * sz;
    }
}
