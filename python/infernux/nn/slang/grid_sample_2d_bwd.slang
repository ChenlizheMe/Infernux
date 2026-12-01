
float gs2d_bwd_fetch(int b, uint c, uint C, int iy, int ix, int IH, int IW, int pad_mode)
{
    if (pad_mode == 1) {
        int yc = clamp(iy, 0, IH - 1);
        int xc = clamp(ix, 0, IW - 1);
        return X[((uint(b) * C + c) * uint(IH) + uint(yc)) * uint(IW) + uint(xc)];
    }
    if (ix < 0 || ix >= IW || iy < 0 || iy >= IH) return 0.0f;
    return X[((uint(b) * C + c) * uint(IH) + uint(iy)) * uint(IW) + uint(ix)];
}

void gs2d_bwd_scatter(int b, uint c, uint C, int iy, int ix, int IH, int IW, int pad_mode, float val)
{
    if (pad_mode == 1) {
        int yc = clamp(iy, 0, IH - 1);
        int xc = clamp(ix, 0, IW - 1);
        atomic_add_dX(((uint(b) * C + c) * uint(IH) + uint(yc)) * uint(IW) + uint(xc), val);
    } else if (ix >= 0 && ix < IW && iy >= 0 && iy < IH) {
        atomic_add_dX(((uint(b) * C + c) * uint(IH) + uint(iy)) * uint(IW) + uint(ix), val);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint pt = tid.x + tid.y * meta_u(9u) * 256u;
    uint n_pts = meta_u(0u);
    if (pt >= n_pts) return;

    uint C = meta_u(2u);
    int IH = meta_i(3u), IW = meta_i(4u);
    uint OH = meta_u(5u), OW = meta_u(6u);
    int interp = meta_i(7u);
    int pad_mode = meta_i(8u);
    int align_c = meta_i(10u);
    int flags = meta_i(11u); // bit0=need_dx, bit1=need_dgrid

    uint oh_ow = OH * OW;
    uint sp = pt % oh_ow;
    int b = int(pt / oh_ow);

    float gx = grid[pt * 2u];
    float gy = grid[pt * 2u + 1u];
    float sx = (align_c != 0) ? (float(IW - 1) * 0.5f) : (float(IW) * 0.5f);
    float sy = (align_c != 0) ? (float(IH - 1) * 0.5f) : (float(IH) * 0.5f);
    float px = gx * sx + float(IW - 1) * 0.5f;
    float py = gy * sy + float(IH - 1) * 0.5f;

    if (interp == 0) {
        int ix = int(round(px));
        int iy = int(round(py));
        if ((flags & 1) != 0) {
            for (uint c = 0u; c < C; ++c) {
                float go = grad_out[(uint(b) * C + c) * oh_ow + sp];
                gs2d_bwd_scatter(b, c, C, iy, ix, IH, IW, pad_mode, go);
            }
        }
        if ((flags & 2) != 0) {
            dGrid[pt * 2u] = 0.0f;
            dGrid[pt * 2u + 1u] = 0.0f;
        }
        return;
    }

    int x0 = int(floor(px));
    int y0 = int(floor(py));
    float wx = px - float(x0);
    float wy = py - float(y0);
    float wa = (1.0f - wx) * (1.0f - wy);
    float wb = wx * (1.0f - wy);
    float wc = (1.0f - wx) * wy;
    float wd = wx * wy;

    float dgx = 0.0f;
    float dgy = 0.0f;
    for (uint c = 0u; c < C; ++c) {
        float go = grad_out[(uint(b) * C + c) * oh_ow + sp];
        if ((flags & 1) != 0) {
            gs2d_bwd_scatter(b, c, C, y0, x0, IH, IW, pad_mode, go * wa);
            gs2d_bwd_scatter(b, c, C, y0, x0 + 1, IH, IW, pad_mode, go * wb);
            gs2d_bwd_scatter(b, c, C, y0 + 1, x0, IH, IW, pad_mode, go * wc);
            gs2d_bwd_scatter(b, c, C, y0 + 1, x0 + 1, IH, IW, pad_mode, go * wd);
        }
        if ((flags & 2) != 0) {
            float Ia = gs2d_bwd_fetch(b, c, C, y0, x0, IH, IW, pad_mode);
            float Ib = gs2d_bwd_fetch(b, c, C, y0, x0 + 1, IH, IW, pad_mode);
            float Ic = gs2d_bwd_fetch(b, c, C, y0 + 1, x0, IH, IW, pad_mode);
            float Id = gs2d_bwd_fetch(b, c, C, y0 + 1, x0 + 1, IH, IW, pad_mode);
            dgx += go * ((Ib - Ia) * (1.0f - wy) + (Id - Ic) * wy);
            dgy += go * ((Ic - Ia) * (1.0f - wx) + (Id - Ib) * wx);
        }
    }
    if ((flags & 2) != 0) {
        dGrid[pt * 2u] = dgx * sx;
        dGrid[pt * 2u + 1u] = dgy * sy;
    }
}
