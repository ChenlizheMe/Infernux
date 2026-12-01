
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint n = tid.x + tid.y * uint(GROUPS_X) * 256u;
    uint n_pts = uint(N_PTS);
    if (n >= n_pts) return;

    uint ci = uint(CI);
    uint ih = uint(IH);
    uint iw = uint(IW);
    uint oh_ow = uint(OH) * uint(OW);
    uint k_pt = n % oh_ow;
    uint b = n / oh_ow;

    float gx = grid_buf[n * 2u];
    float gy = grid_buf[n * 2u + 1u];
    float x_scale = asfloat(uint(XS_BITS));
    float y_scale = asfloat(uint(YS_BITS));
    float x_shift = asfloat(uint(XSH_BITS));
    float y_shift = asfloat(uint(YSH_BITS));
    float x_limit = asfloat(uint(XL_BITS));
    float y_limit = asfloat(uint(YL_BITS));

    float px = (isnan(gx) ? -1.0f : gx) * x_scale + x_shift;
    float py = (isnan(gy) ? -1.0f : gy) * y_scale + y_shift;
    float px_s = isnan(px) ? 0.0f : px;
    float py_s = isnan(py) ? 0.0f : py;

    uint left = uint(int(min(float(IH > 0 ? int(iw) - 1 : 0), max(0.0f, px_s))));
    uint top = uint(int(min(float(IH > 0 ? int(ih) - 1 : 0), max(0.0f, py_s))));
    uint right = min(iw - 1u, left + 1u);
    uint bottom = min(ih - 1u, top + 1u);
    float fx = min(x_limit, max(0.0f, px_s)) - float(left);
    float fy = min(y_limit, max(0.0f, py_s)) - float(top);

    if (INTERP != 0) {
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w10 = fx * (1.0f - fy);
        float w01 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        for (uint c = 0u; c < ci; ++c) {
            float go = dy_buf[(b * ci + c) * oh_ow + k_pt];
            uint base = (b * ci + c) * ih * iw;
            atomic_add_dx_u32(base + top * iw + left, go * w00);
            atomic_add_dx_u32(base + top * iw + right, go * w10);
            atomic_add_dx_u32(base + bottom * iw + left, go * w01);
            atomic_add_dx_u32(base + bottom * iw + right, go * w11);
        }
    } else {
        uint pad_u = uint(PAD);
        uint nx = min(iw - 1u, left + ((fx > 0.5f || (fx == 0.5f && ((left + pad_u) % 2u == 1u))) ? 1u : 0u));
        uint ny = min(ih - 1u, top + ((fy > 0.5f || (fy == 0.5f && ((top + pad_u) % 2u == 1u))) ? 1u : 0u));
        for (uint c = 0u; c < ci; ++c) {
            float go = dy_buf[(b * ci + c) * oh_ow + k_pt];
            uint base = (b * ci + c) * ih * iw;
            atomic_add_dx_u32(base + ny * iw + nx, go);
        }
    }
}
