#pragma once

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace infernux
{

struct UIVertexTransform
{
    ImVec2 pivot{};
    float cosAngle = 1.0f;
    float sinAngle = 0.0f;
    bool mirrorH = false;
    bool mirrorV = false;
    bool enabled = false;
};

struct UIScissorRect
{
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

[[nodiscard]] inline float ExtractUIHdrScale(float &r, float &g, float &b) noexcept
{
    const float maxRgb = std::max(r, std::max(g, b));
    if (maxRgb <= 1.0f)
        return 1.0f;
    r /= maxRgb;
    g /= maxRgb;
    b /= maxRgb;
    return maxRgb;
}

template <typename TexId = ImTextureID>
[[nodiscard]] inline TexId MakeUIImTextureId(uint64_t textureId) noexcept
{
    if constexpr (std::is_pointer_v<TexId>)
        return reinterpret_cast<TexId>(static_cast<uintptr_t>(textureId));
    else
        return static_cast<TexId>(textureId);
}

template <typename TexId = ImTextureID>
[[nodiscard]] inline uint64_t UnpackUIImTextureId(TexId textureId) noexcept
{
    if constexpr (std::is_pointer_v<TexId>)
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(textureId));
    else
        return static_cast<uint64_t>(textureId);
}

inline void ResetUIDrawListForFrame(ImDrawList &drawList, uint32_t width, uint32_t height,
                                    bool screenBounded = true)
{
    drawList._ResetForNewFrame();
    drawList.PushTextureID(ImGui::GetIO().Fonts->TexRef);
    if (screenBounded) {
        drawList.PushClipRect(ImVec2(0.0f, 0.0f), ImVec2(static_cast<float>(width), static_cast<float>(height)));
    } else {
        constexpr float kUnbounded = 1.0e20f;
        drawList.PushClipRect(ImVec2(-kUnbounded, -kUnbounded), ImVec2(kUnbounded, kUnbounded));
    }
}

[[nodiscard]] inline float NormalizeUIRotationDegrees(float rotation) noexcept
{
    rotation = std::fmod(rotation, 360.0f);
    if (rotation < 0.0f)
        rotation += 360.0f;
    return rotation;
}

[[nodiscard]] inline UIVertexTransform MakeUIVertexTransform(float minX, float minY, float maxX, float maxY,
                                                             float rotation, bool mirrorH, bool mirrorV) noexcept
{
    constexpr float kRotationEpsilon = 0.001f;
    constexpr float kPi = 3.14159265358979323846f;

    rotation = NormalizeUIRotationDegrees(rotation);
    UIVertexTransform transform{};
    transform.enabled = mirrorH || mirrorV || std::fabs(rotation) >= kRotationEpsilon;
    if (!transform.enabled)
        return transform;

    const float radians = rotation * kPi / 180.0f;
    transform.pivot = ImVec2((minX + maxX) * 0.5f, (minY + maxY) * 0.5f);
    transform.cosAngle = std::cos(radians);
    transform.sinAngle = std::sin(radians);
    transform.mirrorH = mirrorH;
    transform.mirrorV = mirrorV;
    return transform;
}

inline void ApplyUIVertexTransform(ImDrawList &drawList, int vertexStart, const UIVertexTransform &transform) noexcept
{
    if (!transform.enabled)
        return;
    for (int i = vertexStart; i < drawList.VtxBuffer.Size; ++i) {
        ImVec2 local(drawList.VtxBuffer[i].pos.x - transform.pivot.x, drawList.VtxBuffer[i].pos.y - transform.pivot.y);
        if (transform.mirrorH)
            local.x = -local.x;
        if (transform.mirrorV)
            local.y = -local.y;
        const float rx = local.x * transform.cosAngle - local.y * transform.sinAngle;
        const float ry = local.x * transform.sinAngle + local.y * transform.cosAngle;
        drawList.VtxBuffer[i].pos = ImVec2(transform.pivot.x + rx, transform.pivot.y + ry);
    }
}

[[nodiscard]] inline bool ClampUIScissorRect(const ImVec4 &clipRect, uint32_t frameWidth, uint32_t frameHeight,
                                             UIScissorRect &outScissor) noexcept
{
    const int32_t left = std::max(0, static_cast<int32_t>(std::floor(clipRect.x)));
    const int32_t top = std::max(0, static_cast<int32_t>(std::floor(clipRect.y)));
    const int32_t right = std::min(static_cast<int32_t>(frameWidth), static_cast<int32_t>(std::ceil(clipRect.z)));
    const int32_t bottom = std::min(static_cast<int32_t>(frameHeight), static_cast<int32_t>(std::ceil(clipRect.w)));
    if (right <= left || bottom <= top)
        return false;
    outScissor.x = left;
    outScissor.y = top;
    outScissor.width = static_cast<uint32_t>(right - left);
    outScissor.height = static_cast<uint32_t>(bottom - top);
    return true;
}

} // namespace infernux
