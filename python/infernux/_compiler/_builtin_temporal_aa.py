"""Private stencil lowering shared by the built-in temporal AA programs."""

from .shader_library import Function


_STENCIL_FUNCTIONS = {
    "_taa_color_stencil": Function(
        "inx_taa_color_stencil", "InxTaaColorStencil", ("InxColor2D", "int2", "int2")
    ),
    "_taa_color_tap": Function(
        "inx_taa_color_tap", "float4", ("InxColor2D", "InxTaaColorStencil", "int2")
    ),
    "_taa_depth_stencil": Function(
        "inx_taa_depth_stencil", "InxTaaDepthStencil", ("InxDepth2D", "int2", "int2")
    ),
    "_taa_depth_tap": Function(
        "inx_taa_depth_tap", "float", ("InxDepth2D", "InxTaaDepthStencil", "int2", "int2")
    ),
}

_PORTABLE = """
struct InxTaaColorStencil { int2 pixel, extent; };
struct InxTaaDepthStencil { int2 pixel, extent; };

InxTaaColorStencil inx_taa_color_stencil(InxColor2D source, int2 pixel, int2 extent)
{
    return {pixel, extent};
}

float4 inx_taa_color_tap(InxColor2D source, InxTaaColorStencil stencil, int2 offset)
{
    int2 pixel = clamp(stencil.pixel + offset, int2(0), stencil.extent - 1);
    return $encode(source.texture.Load(int3(pixel, 0)));
}

InxTaaDepthStencil inx_taa_depth_stencil(InxDepth2D source, int2 pixel, int2 extent)
{
    return {pixel, extent};
}

float inx_taa_depth_tap(InxDepth2D source, InxTaaDepthStencil stencil, int2 pixel, int2 offset)
{
    return source.texture.Load(int3(pixel, 0));
}
"""

_QUAD = """
struct InxTaaColorStencil { int2 pixel, extent; float4 taps[9]; };
struct InxTaaDepthStencil { int2 pixel, extent; float center; float2 low, high; };

float4 inx_taa_load_color(InxColor2D source, int2 pixel, int2 extent)
{
    return $encode(source.texture.Load(int3(clamp(pixel, int2(0), extent - 1), 0)));
}

int2 inx_taa_quad_outward()
{
    uint lane = WaveGetLaneIndex() & 3u;
    return int2(lane & 1u, lane >> 1u) * 2 - 1;
}

InxTaaColorStencil inx_taa_color_stencil(InxColor2D source, int2 pixel, int2 extent)
{
    InxTaaColorStencil stencil = {};
    stencil.pixel = pixel;
    stencil.extent = extent;
    __target_switch
    {
    case spirv:
        // Lane order gives the quad corner independently of framebuffer parity.
        int2 outward = inx_taa_quad_outward();
        bool neg_x = outward.x < 0;
        bool neg_y = outward.y < 0;
        float4 center = inx_taa_load_color(source, pixel, extent);
        float4 outer_x = inx_taa_load_color(source, pixel + int2(outward.x, 0), extent);
        float4 outer_y = inx_taa_load_color(source, pixel + int2(0, outward.y), extent);
        float4 outer_xy = inx_taa_load_color(source, pixel + outward, extent);
        float4 inner_x = QuadReadAcrossX(center);
        float4 inner_y = QuadReadAcrossY(center);
        float4 inner_xy = QuadReadAcrossDiagonal(center);
        float4 outer_x_inner_y = QuadReadAcrossY(outer_x);
        float4 inner_x_outer_y = QuadReadAcrossX(outer_y);
        stencil.taps[0] = select(neg_y, select(neg_x, outer_xy, inner_x_outer_y), select(neg_x, outer_x_inner_y, inner_xy));
        stencil.taps[1] = select(neg_y, outer_y, inner_y);
        stencil.taps[2] = select(neg_y, select(neg_x, inner_x_outer_y, outer_xy), select(neg_x, inner_xy, outer_x_inner_y));
        stencil.taps[3] = select(neg_x, outer_x, inner_x);
        stencil.taps[4] = center;
        stencil.taps[5] = select(neg_x, inner_x, outer_x);
        stencil.taps[6] = select(neg_y, select(neg_x, outer_x_inner_y, inner_xy), select(neg_x, outer_xy, inner_x_outer_y));
        stencil.taps[7] = select(neg_y, inner_y, outer_y);
        stencil.taps[8] = select(neg_y, select(neg_x, inner_xy, outer_x_inner_y), select(neg_x, inner_x_outer_y, outer_xy));
        return stencil;
    default:
        return stencil;
    }
}

float4 inx_taa_color_tap(InxColor2D source, InxTaaColorStencil stencil, int2 offset)
{
    __target_switch
    {
    case spirv:
        return stencil.taps[3 * (offset.y + 1) + offset.x + 1];
    default:
        return inx_taa_load_color(source, stencil.pixel + offset, stencil.extent);
    }
}

InxTaaDepthStencil inx_taa_depth_stencil(InxDepth2D source, int2 pixel, int2 extent)
{
    InxTaaDepthStencil stencil = {};
    stencil.pixel = pixel;
    stencil.extent = extent;
    __target_switch
    {
    case spirv:
        int2 outward = inx_taa_quad_outward();
        int2 outer_x = clamp(pixel + int2(outward.x, 0), int2(0), extent - 1);
        int2 outer_y = clamp(pixel + int2(0, outward.y), int2(0), extent - 1);
        stencil.center = source.texture.Load(int3(clamp(pixel, int2(0), extent - 1), 0));
        float2 outer = float2(source.texture.Load(int3(outer_x, 0)), source.texture.Load(int3(outer_y, 0)));
        float2 inner = float2(QuadReadAcrossX(stencil.center), QuadReadAcrossY(stencil.center));
        stencil.low = select(outward < int2(0), outer, inner);
        stencil.high = select(outward < int2(0), inner, outer);
        return stencil;
    default:
        return stencil;
    }
}

float inx_taa_depth_tap(InxDepth2D source, InxTaaDepthStencil stencil, int2 pixel, int2 offset)
{
    __target_switch
    {
    case spirv:
        if (offset.x != 0)
            return select(offset.x < 0, stencil.low.x, stencil.high.x);
        if (offset.y != 0)
            return select(offset.y < 0, stencil.low.y, stencil.high.y);
        return stencil.center;
    default:
        return source.texture.Load(int3(pixel, 0));
    }
}
"""


def stencil_source(author, *, quad):
    author.functions.update((f"{author.alias}.{name}", function)
                            for name, function in _STENCIL_FUNCTIONS.items())
    encode = author.functions["taa_color_to_ycbcr"].symbol
    return (_QUAD if quad else _PORTABLE).replace("$encode", encode)
