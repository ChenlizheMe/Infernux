
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> cols;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(8u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint Cin = meta_u(2u);
    uint groups = meta_u(3u);
    uint Cin_g = meta_u(4u);
    uint out_sp = meta_u(5u);
    uint k_sp = meta_u(6u);
    uint k_prod = meta_u(7u);

    uint ID = meta_u(9u), IH = meta_u(10u), IW = meta_u(11u);
    uint OD = meta_u(12u), OH = meta_u(13u), OW = meta_u(14u);
    uint KD = meta_u(15u), KH = meta_u(16u), KW = meta_u(17u);
    uint SD = meta_u(18u), SH = meta_u(19u), SW = meta_u(20u);
    int PD = meta_i(21u), PH = meta_i(22u), PW = meta_i(23u);
    uint DD = meta_u(24u), DH = meta_u(25u), DW = meta_u(26u);

    uint k_linear = idx % k_prod;
    uint tmp0 = idx / k_prod;
    uint osp = tmp0 % out_sp;
    uint tmp1 = tmp0 / out_sp;
    uint grp = tmp1 % groups;
    uint b = tmp1 / groups;

    uint cig = k_linear / k_sp;
    uint kr = k_linear % k_sp;
    uint kw = kr % KW;
    uint kh = (kr / KW) % KH;
    uint kd = kr / (KH * KW);

    uint ow = osp % OW;
    uint oh = (osp / OW) % OH;
    uint od = osp / (OH * OW);

    int id_i = int(od * SD + kd * DD) - PD;
    int ih_i = int(oh * SH + kh * DH) - PH;
    int iw_i = int(ow * SW + kw * DW) - PW;

    float val = 0.0f;
    if (id_i >= 0 && uint(id_i) < ID && ih_i >= 0 && uint(ih_i) < IH && iw_i >= 0 && uint(iw_i) < IW) {
        uint cin = grp * Cin_g + cig;
        uint in_sp = ID * IH * IW;
        val = X[((b * Cin + cin) * in_sp) + (uint(id_i) * IH + uint(ih_i)) * IW + uint(iw_i)];
    }
    cols[idx] = val;
}
