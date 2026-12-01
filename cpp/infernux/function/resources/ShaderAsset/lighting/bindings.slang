import inx_geometry;
import inx_frame;
import inx_lit_scattering;
static const float PI = 3.14159265358979323846;
static const float INV_PI = 0.31830988618379067154;
static const float FLT_MIN = 1.175494351e-38;
static const int MAX_DIRECTIONAL_LIGHTS = 4;
static const int MAX_POINT_LIGHTS = 64;
static const int MAX_SPOT_LIGHTS = 32;
static const int MAX_AREA_LIGHTS = 16;
// Directional softness 1 is the sun's angular radius (radians). Soft shadows search for
// blockers up to this many world units above the receiver; farther ones saturate the penumbra.
static const float SHADOW_SUN_RADIUS = 0.004654;
static const float SHADOW_BLOCKER_REACH = 40.0;
// 32x32 void-and-cluster blue noise, one byte per texel, four texels per word.
static const uint SHADOW_BLUE_NOISE[256] = {
    0xC6593B6Au, 0xA0F04D0Bu, 0x0DC6458Du, 0x07BF22FAu, 0xAE2085CFu, 0x4ABE7997u, 0xE2BB0C5Fu, 0x8D15613Eu,
    0xE6139DF6u, 0x2DCE3D88u, 0x9B17E879u, 0xF45AD86Fu, 0x005D2C6Bu, 0xCA2635F0u, 0x26A23686u, 0x48B0F182u,
    0xA6357AD4u, 0xB55EDB6Bu, 0x82BB5621u, 0x3D8EB32Eu, 0x4691E7A9u, 0xE065A3D8u, 0x4D6CEF1Au, 0x2072C70Eu,
    0xFAC06108u, 0x720E981Cu, 0x623BF8D5u, 0x7F1A4BEFu, 0x71CBBA0Du, 0xB1097F54u, 0xB7CF5899u, 0xE9543090u,
    0x522985B5u, 0x8F49EEAFu, 0xCF8A04A7u, 0xDDC59F0Au, 0xEB1E3351u, 0x8BFCC514u, 0x7C07DC42u, 0x95A3DEFEu,
    0x00D747CBu, 0x2AC83878u, 0xAA6D4EE1u, 0xFE7529E3u, 0x9686A264u, 0x224E39B6u, 0x19AA2F74u, 0x3B105E40u,
    0xA18EF46Cu, 0x16BA66E3u, 0x1EC3347Bu, 0x12955C44u, 0x5BF540CFu, 0x62E5A52Bu, 0x679EF5BDu, 0x2377B9D3u,
    0x573113DDu, 0x5CFF8621u, 0xF992EC9Cu, 0xBE3187B7u, 0xDF6E02ADu, 0x94D17B0Bu, 0x4A84CA03u, 0xABF18B29u,
    0xB2BE6280u, 0xD63C0DD0u, 0x685410B2u, 0x4DF0D205u, 0xC1D4277Du, 0x13F26948u, 0x1BE23757u, 0x4F03C2EAu,
    0xF73E9AC8u, 0x47A7946Eu, 0x80DA2473u, 0x1C6C9C3Eu, 0x99568DE8u, 0xB78920ADu, 0x96B17945u, 0x2D9F5970u,
    0x4C05E116u, 0x04E62C7Du, 0xE930C98Cu, 0x5BDF14B0u, 0x16F936A5u, 0xA231E43Cu, 0x0F63FCDBu, 0xFB42D833u,
    0xECA98A73u, 0xF355C41Du, 0x4DA260B9u, 0x43BB288Au, 0xB87306C7u, 0x6F5BCC7Eu, 0xA9C62618u, 0x64B383EDu,
    0x5F37D225u, 0x3669DA9Eu, 0x08FC197Eu, 0x95F676CDu, 0xE963DB81u, 0xC2F7104Cu, 0x3F8B4E9Bu, 0x941ACD09u,
    0x0EC253EBu, 0x9712B585u, 0xAA7042D1u, 0x0F633856u, 0x9F222EAEu, 0x812BAA90u, 0x6BF1D500u, 0x47BD7855u,
    0xFD76AF08u, 0xAB4F2843u, 0xDC9223E3u, 0xD61FC1EEu, 0xD041FD51u, 0x42D96A09u, 0xA532B861u, 0xA0F72CDDu,
    0x932F67D6u, 0xF874CEE0u, 0x2D66BE01u, 0xA48E7C0Cu, 0x5987BA6Cu, 0xEBB336F2u, 0xC31F7697u, 0x385E8E12u,
    0xBB1F82E6u, 0x338C610Au, 0x9C4A8459u, 0x31E841B4u, 0xC116E101u, 0x521B8D72u, 0x4986FF0Eu, 0x177EB1E7u,
    0x4AA8C59Au, 0xC6159FF4u, 0x15D9A8EAu, 0x4BC55EF5u, 0x28AB7898u, 0xA4C7DC46u, 0x9D5ACB3Au, 0x4FD06904u,
    0x705B0241u, 0x45B3803Au, 0xCC3A781Du, 0xD31B8871u, 0xF9603AF0u, 0x677A059Du, 0xF3712AE1u, 0xFB23BF3Du,
    0xCDEFDE8Au, 0x6BD7E523u, 0x5327FA99u, 0x692AAC07u, 0x83C90BB5u, 0xBD24E850u, 0xD415AC89u, 0x74A63090u,
    0x921933B6u, 0x062E53ACu, 0xE58FB65Cu, 0x7EFE96BFu, 0xD4209155u, 0x435CB134u, 0xB44EED0Bu, 0x11EE5881u,
    0x607DA050u, 0xF189C00Cu, 0x647C11D0u, 0x11D73546u, 0x6AEBA13Fu, 0xCEFB8F11u, 0x21633599u, 0x65CA09E2u,
    0x44D5C327u, 0x4B9E75FFu, 0x1ADD3EA8u, 0xC45DA5EFu, 0x7648B9E4u, 0x7F1EA6C1u, 0xC2A1D96Fu, 0xDC9A4777u,
    0xB06DF73Cu, 0x1CE73925u, 0x9B2FBC6Fu, 0x22750283u, 0xF6062D88u, 0x01E23D58u, 0x3F0FF351u, 0x831BAFFDu,
    0xDF14068Fu, 0x8500CC94u, 0x52FCC85Au, 0xF94CCCB0u, 0xD797AE66u, 0xB9652984u, 0x932687C8u, 0xBCE6326Au,
    0x814CA75Du, 0xDAAD6856u, 0x680A9128u, 0x1393E325u, 0x173855D2u, 0x45A3EAC9u, 0xD35FAE30u, 0x735203A6u,
    0xBD21ECD1u, 0xF6462EF2u, 0x79D63CA1u, 0xA03240BAu, 0x6DF27BC0u, 0x72910AB2u, 0x4BED18DEu, 0x2BF4C47Au,
    0xC9773F96u, 0x7BB8179Du, 0x18EE620Fu, 0xDA6EF58Cu, 0x9A244304u, 0xFD1F5D49u, 0x390C9B7Du, 0xB61888E0u,
    0x6032DB10u, 0xE46E8C08u, 0x49C3B250u, 0x821D57A7u, 0xC4E4AB5Fu, 0xCD39ED80u, 0xB464C051u, 0x68449E24u,
    0xE9AF87A4u, 0xCA37D544u, 0x05842598u, 0xB4C72BEAu, 0x2F0D90FFu, 0x03B7A4D9u, 0xF38BD82Cu, 0xFB58CB71u,
    0x701E4F01u, 0x1C5AA8FEu, 0xD37434F8u, 0x14DF6592u, 0x67755037u, 0x6D895719u, 0x541D4198u, 0x7CE73407u,
    0x93B8E0CEu, 0x02BC7F27u, 0x53ADDE66u, 0x487AA33Bu, 0xD2BCEC9Cu, 0xE512F840u, 0xD177FAACu, 0x2ABFA995u
};
struct InxDirectionalLight {
    float4 direction;
    float4 color;
    float4 shadow_params;
    uint4 metadata;
};
struct InxPointLight {
    float4 position;
    float4 color;
    float4 attenuation;
    float4 shadow_params;
    uint4 metadata;
};
struct InxSpotLight {
    float4 position;
    float4 direction;
    float4 color;
    float4 spot_params;
    float4 attenuation;
    float4 shadow_params;
    uint4 metadata;
};
struct InxAreaLight {
    float4 position_range;
    float4 direction;
    float4 right_width;
    float4 up_height;
    float4 color;
    float4 shadow_params;
    uint4 metadata;
};
struct InxShadowView {
    column_major float4x4 view_projection;
    float4 atlas_scale_offset;
    float4 depth_texel;
    float4 split_data;
    uint4 metadata;
};
struct InxLightingData {
    int4 light_counts;
    float4 ambient_color, ambient_sky_color, ambient_equator_color, ambient_ground_color, camera_pos;
    InxDirectionalLight directional_lights[4];
    InxPointLight point_lights[64];
    InxSpotLight spot_lights[32];
    InxAreaLight area_lights[16];
    uint4 shadow_view_header; // View count, atlas size, generation, screen shadow index + 1.
    InxShadowView shadow_views[64];
    float4 environment_panorama;
    float4 sun_direction_size;
    float4 sun_radiance;
    float4 sky_horizon, sky_zenith, sky_ground, sky_tint;
};
struct InxCanonicalLight {
    float4 position_range, direction_outer_cos, color_intensity, shadow_and_inner_cos, area_right_width, area_up_height;
    uint4 metadata, identity_and_shadow;
};
[[vk::binding(0, 1)]] DepthTexture2D shadow_image;
[__AttributeUsage(_AttributeTargets.Var)]
struct InxUnfilterableTextureAttribute {};
[InxUnfilterableTexture]
[[vk::binding(9, 1)]] Texture2D<float4> environment_panorama_image;
[InxNonFilteringSampler]
[[vk::binding(6, 1)]] SamplerState shadow_sampler;
// Filtered directional visibility and its receiver view depth.
[[vk::binding(8, 1)]] Texture2D<float2> sun_shadow_mask;
[[vk::binding(4, 1)]] ConstantBuffer<InxLightingData> lighting;
[[vk::binding(1, 1)]] ByteAddressBuffer canonical_lights;
[[vk::binding(2, 1)]] StructuredBuffer<uint4> forward_plus_tile_headers;
[[vk::binding(3, 1)]] StructuredBuffer<uint> forward_plus_tile_masks;
uint4 light_counts() { return canonical_lights.Load<uint4>(0); }
uint screen_shadow_directional_index() { return max(lighting.shadow_view_header.w, 1u) - 1u; }
InxCanonicalLight load_light(uint index) { return canonical_lights.Load<InxCanonicalLight>(16 + index * sizeof(InxCanonicalLight)); }
