#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace infernux::lighting
{

constexpr uint32_t MaxShadowViews = 64;
constexpr uint32_t MaxShadowCullingPlanes = 12;
constexpr uint32_t DirectionalCascadeCount = 4;
// Must cover the transition sampled by directional_view_moments.
constexpr float DirectionalCascadeBlendFraction = 0.1f;

/// Per-pass shader data shared by all raster backends. Keep this declaration
/// in sync with InxShadowParameters in the compiler's geometry module.
struct alignas(16) ShadowPassParameters
{
    glm::vec4 lightVector{};
    glm::vec4 atlasViewport{};
};
static_assert(sizeof(ShadowPassParameters) == 32);

struct ShadowDepthRange
{
    float nearDepth = 0.0f;
    float farDepth = 0.0f;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return std::isfinite(nearDepth) && std::isfinite(farDepth) && nearDepth > 0.0f && farDepth > nearDepth;
    }
};

enum class ShadowViewType : uint32_t
{
    DirectionalCascade,
    Spot,
    PointFace,
    AreaFace,
};

struct ShadowAtlasRect
{
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t size = 0;
    uint32_t guard = 0;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return size > guard * 2u;
    }
    [[nodiscard]] uint32_t InnerSize() const noexcept
    {
        return IsValid() ? size - guard * 2u : 0u;
    }
    [[nodiscard]] glm::vec4 ScaleOffset(uint32_t atlasSize) const noexcept
    {
        if (!IsValid() || atlasSize == 0)
            return {};
        const float inverseAtlas = 1.0f / static_cast<float>(atlasSize);
        return {static_cast<float>(InnerSize()) * inverseAtlas, static_cast<float>(InnerSize()) * inverseAtlas,
                static_cast<float>(x + guard) * inverseAtlas, static_cast<float>(y + guard) * inverseAtlas};
    }
};

class ShadowAtlasAllocator
{
  public:
    explicit ShadowAtlasAllocator(uint32_t atlasSize) : m_atlasSize(atlasSize)
    {
        if (atlasSize > 0)
            m_free.push_back({0, 0, atlasSize, atlasSize});
    }

    [[nodiscard]] std::optional<ShadowAtlasRect> Allocate(uint32_t requestedInnerSize, uint32_t guard = 2)
    {
        if (requestedInnerSize == 0 || m_free.empty())
            return std::nullopt;
        if (requestedInnerSize > m_atlasSize)
            return std::nullopt;
        const uint32_t allocationSize = requestedInnerSize;
        if (allocationSize <= guard * 2u)
            return std::nullopt;

        auto best = m_free.end();
        for (auto it = m_free.begin(); it != m_free.end(); ++it) {
            if (it->width < allocationSize || it->height < allocationSize)
                continue;
            const uint64_t area = static_cast<uint64_t>(it->width) * it->height;
            const uint64_t bestArea = best == m_free.end() ? std::numeric_limits<uint64_t>::max()
                                                           : static_cast<uint64_t>(best->width) * best->height;
            if (area < bestArea || (area == bestArea && std::tie(it->y, it->x) < std::tie(best->y, best->x))) {
                best = it;
            }
        }
        if (best == m_free.end())
            return std::nullopt;

        const FreeRect free = *best;
        m_free.erase(best);
        if (free.width > allocationSize)
            m_free.push_back({free.x + allocationSize, free.y, free.width - allocationSize, allocationSize});
        if (free.height > allocationSize)
            m_free.push_back({free.x, free.y + allocationSize, free.width, free.height - allocationSize});
        return ShadowAtlasRect{free.x, free.y, allocationSize, guard};
    }

    template <size_t Count>
    [[nodiscard]] std::optional<std::array<ShadowAtlasRect, Count>>
    AllocateBatch(const std::array<uint32_t, Count> &requestedInnerSizes, uint32_t guard = 2)
    {
        ShadowAtlasAllocator staged = *this;
        std::array<ShadowAtlasRect, Count> allocations{};
        for (size_t index = 0; index < Count; ++index) {
            const auto allocation = staged.Allocate(requestedInnerSizes[index], guard);
            if (!allocation)
                return std::nullopt;
            allocations[index] = *allocation;
        }
        *this = std::move(staged);
        return allocations;
    }

    template <size_t Count>
    [[nodiscard]] std::optional<std::array<ShadowAtlasRect, Count>>
    AllocateBatchWithFallback(const std::array<uint32_t, Count> &preferredSizes, uint32_t minimumSize,
                              uint32_t guard = 2)
    {
        auto candidateSizes = preferredSizes;
        for (;;) {
            if (const auto allocation = AllocateBatch(candidateSizes, guard))
                return allocation;

            bool reduced = false;
            for (uint32_t &size : candidateSizes) {
                if (size <= minimumSize)
                    continue;
                size = std::max(size / 2u, minimumSize);
                reduced = true;
            }
            if (!reduced)
                return std::nullopt;
        }
    }

    [[nodiscard]] uint32_t AtlasSize() const noexcept
    {
        return m_atlasSize;
    }

  private:
    struct FreeRect
    {
        uint32_t x = 0;
        uint32_t y = 0;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    uint32_t m_atlasSize = 0;
    std::vector<FreeRect> m_free;
};

struct ShadowView
{
    uint64_t lightId = 0;
    ShadowViewType type = ShadowViewType::DirectionalCascade;
    uint32_t subView = 0;
    glm::mat4 viewProjection{1.0f};
    ShadowAtlasRect atlas;
    float nearPlane = 0.1f;
    float farPlane = 1.0f;
    float worldUnitsPerTexel = 1.0f;
    float filterRadiusTexels = 1.5f;
    float splitNear = 0.0f;
    float splitFar = 0.0f;
    // Directional views store a normalized direction toward the light. Local
    // views store the light position and resolve the direction per vertex.
    glm::vec3 lightVector{0.0f, 1.0f, 0.0f};
    bool lightVectorIsPosition = false;
    float depthBiasTexels = 0.0f;
    float normalBiasTexels = 0.0f;
    // Light-space basis of this view (world space). Camera-facing effects
    // (particle billboards) reuse it to face the light in the caster pass.
    glm::vec3 viewRight{1.0f, 0.0f, 0.0f};
    glm::vec3 viewUp{0.0f, 1.0f, 0.0f};
    // Optional tight world-space bounding sphere (xyz = center, w = radius^2; w <= 0 disables).
    glm::vec4 cullingSphere{0.0f};
    // Optional inward half-space planes (xyz = unit inward normal, w = offset: dot(n, p) + w >= 0)
    // enclosing the camera frustum slice extruded upstream toward -rayDirection.
    std::array<glm::vec4, MaxShadowCullingPlanes> cullingPlanes{};
    uint32_t cullingPlaneCount = 0;
    uint32_t cullingMask = 0xffffffffu;

    [[nodiscard]] ShadowPassParameters PassParameters() const noexcept
    {
        const float halfExtent = 0.5f * static_cast<float>(atlas.InnerSize());
        return {glm::vec4(lightVector, lightVectorIsPosition ? 1.0f : 0.0f),
                {halfExtent, halfExtent, static_cast<float>(atlas.x + atlas.guard) + halfExtent,
                 static_cast<float>(atlas.y + atlas.guard) + halfExtent}};
    }
};

struct ShadowLightAssignment
{
    uint64_t lightId = 0;
    uint32_t firstView = 0;
    uint32_t viewCount = 0;
};

struct ShadowFrame
{
    uint32_t atlasSize = 0;
    std::vector<ShadowView> views;
    std::vector<ShadowLightAssignment> assignments;

    [[nodiscard]] const ShadowLightAssignment *Find(uint64_t lightId) const noexcept
    {
        const auto found = std::find_if(assignments.begin(), assignments.end(),
                                        [lightId](const auto &assignment) { return assignment.lightId == lightId; });
        return found == assignments.end() ? nullptr : &*found;
    }
};

struct ShadowCamera
{
    glm::vec3 position{0.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
    float nearClip = 0.1f;
    float farClip = 1000.0f;
    float verticalFovRadians = glm::radians(60.0f);
    float aspect = 16.0f / 9.0f;
    bool orthographic = false;
    float orthographicHalfHeight = 5.0f;
};

[[nodiscard]] inline std::array<float, 5> PracticalCascadeSplits(float nearClip, float farClip, float lambda)
{
    nearClip = std::max(nearClip, 0.001f);
    farClip = std::max(farClip, nearClip + 0.001f);
    lambda = glm::clamp(lambda, 0.0f, 1.0f);
    std::array<float, 5> splits{};
    splits[0] = nearClip;
    for (uint32_t index = 1; index < splits.size(); ++index) {
        const float ratio = static_cast<float>(index) / static_cast<float>(splits.size() - 1u);
        const float logarithmic = nearClip * std::pow(farClip / nearClip, ratio);
        const float uniform = nearClip + (farClip - nearClip) * ratio;
        splits[index] = glm::mix(uniform, logarithmic, lambda);
    }
    splits.back() = farClip;
    return splits;
}

/// Longest camera-space distance four cascades are allowed to span for a
/// scene whose visible content starts near the camera. Beyond this the lit
/// pass fades shadows out instead of stretching the last cascade into
/// meter-sized texels. Scenes viewed from afar scale the cap with the
/// nearest visible receiver so distant-only content keeps its shadows.
constexpr float MaxStableShadowDistance = 200.0f;
/// The first split never starts closer than this. Below about a metre the
/// camera sees a few receivers at most; a logarithmic split that started at
/// the near clip would spend most of cascade 0 on centimetres of empty space.
constexpr float MinShadowCascadeNear = 1.0f;

[[nodiscard]] inline std::array<float, 5> AdaptiveCascadeSplits(float nearClip, const ShadowDepthRange &visibleRange,
                                                                float cameraFarClip)
{
    nearClip = std::max(nearClip, 0.001f);
    cameraFarClip = std::max(cameraFarClip, nearClip + 0.001f);
    const float visibleNear =
        visibleRange.IsValid() ? glm::clamp(visibleRange.nearDepth, nearClip, cameraFarClip) : nearClip;
    const float visibleFar =
        visibleRange.IsValid() ? glm::clamp(visibleRange.farDepth, visibleNear, cameraFarClip) : cameraFarClip;

    // 10% headroom keeps the far-fade band of the last cascade beyond the
    // farthest visible receiver when the range fits the scene tightly.
    const float distanceCap = std::max(MaxStableShadowDistance, visibleNear * 4.0f);
    const float shadowFar = glm::clamp(visibleFar * 1.1f, nearClip + 0.01f, std::min(distanceCap, cameraFarClip));
    // Anchor the first cascade near the closest visible receiver instead of
    // the camera near plane, so an empty foreground does not consume cascade
    // resolution. The 0.5 factor keeps margin for content moving closer.
    const float shadowNear = glm::clamp(std::max(nearClip, visibleNear * 0.5f), nearClip, shadowFar * 0.5f);

    // Aliasing is the ratio between a shadow texel and the screen pixel it
    // lands on. A pixel grows linearly with view depth, and a cascade's texel
    // grows with its far depth, so a split with a constant far/near ratio per
    // cascade (logarithmic) gives every cascade the same worst-case ratio at
    // its near edge. Any uniform blend makes the last cascade far longer than
    // the others: at 200 m it covered 67-200 m and its near receivers saw
    // texels 35-50x a pixel, the distant staircase edges. The pure log split
    // keeps the worst case near 5x across the whole range. Its origin is
    // clamped to MinShadowCascadeNear so the first cascade is not wasted on
    // the few centimetres in front of the lens.
    const float distributionNear =
        glm::clamp(std::max(visibleNear, MinShadowCascadeNear), shadowNear, shadowFar * 0.25f);
    std::array<float, 5> splits{};
    splits[0] = shadowNear;
    for (uint32_t index = 1; index < DirectionalCascadeCount; ++index) {
        const float ratio = static_cast<float>(index) / static_cast<float>(DirectionalCascadeCount);
        const float logarithmic = distributionNear * std::pow(shadowFar / distributionNear, ratio);
        splits[index] = std::max(logarithmic, splits[index - 1] + 0.001f);
    }
    splits.back() = std::max(shadowFar, splits[DirectionalCascadeCount - 1] + 0.001f);
    return splits;
}

[[nodiscard]] inline std::array<glm::vec3, 8> FrustumSliceCorners(const ShadowCamera &camera, float sliceNear,
                                                                  float sliceFar)
{
    const float tangent = std::tan(camera.verticalFovRadians * 0.5f);
    const float nearHalfHeight = camera.orthographic ? camera.orthographicHalfHeight : tangent * sliceNear;
    const float nearHalfWidth = nearHalfHeight * camera.aspect;
    const float farHalfHeight = camera.orthographic ? camera.orthographicHalfHeight : tangent * sliceFar;
    const float farHalfWidth = farHalfHeight * camera.aspect;
    const glm::vec3 nearCenter = camera.position + camera.forward * sliceNear;
    const glm::vec3 farCenter = camera.position + camera.forward * sliceFar;
    return {nearCenter - camera.right * nearHalfWidth - camera.up * nearHalfHeight,
            nearCenter + camera.right * nearHalfWidth - camera.up * nearHalfHeight,
            nearCenter + camera.right * nearHalfWidth + camera.up * nearHalfHeight,
            nearCenter - camera.right * nearHalfWidth + camera.up * nearHalfHeight,
            farCenter - camera.right * farHalfWidth - camera.up * farHalfHeight,
            farCenter + camera.right * farHalfWidth - camera.up * farHalfHeight,
            farCenter + camera.right * farHalfWidth + camera.up * farHalfHeight,
            farCenter - camera.right * farHalfWidth + camera.up * farHalfHeight};
}

[[nodiscard]] inline float DirectionalCascadeCoverageNear(const std::array<float, 5> &splits, uint32_t cascade,
                                                          float projectionNear) noexcept
{
    if (cascade == 0)
        return projectionNear;
    const float previousSpan = splits[cascade] - splits[cascade - 1];
    return std::max(projectionNear,
                    splits[cascade] - std::max(0.0001f, previousSpan * DirectionalCascadeBlendFraction));
}

[[nodiscard]] inline ShadowView BuildStableDirectionalCascade(uint64_t lightId, uint32_t cascade,
                                                              const std::array<glm::vec3, 8> &corners,
                                                              glm::vec3 rayDirection, float splitNear, float splitFar,
                                                              const ShadowAtlasRect &atlas)
{
    rayDirection =
        glm::dot(rayDirection, rayDirection) > 0.0f ? glm::normalize(rayDirection) : glm::vec3(0.0f, -1.0f, 0.0f);
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(glm::dot(rayDirection, up)) > 0.99f)
        up = {0.0f, 0.0f, 1.0f};
    // Fit both light-space axes independently. Stretching the smaller
    // extent to a square wastes texels on that axis. Quantize each extent
    // so small split changes keep the corresponding texel grid stable.
    const glm::mat4 lightRotation = glm::lookAtRH(glm::vec3(0.0f), rayDirection, up);
    glm::vec2 lightMin(std::numeric_limits<float>::max());
    glm::vec2 lightMax(std::numeric_limits<float>::lowest());
    glm::vec3 center(0.0f);
    for (const glm::vec3 &corner : corners) {
        const glm::vec2 light = glm::vec2(lightRotation * glm::vec4(corner, 1.0f));
        lightMin = glm::min(lightMin, light);
        lightMax = glm::max(lightMax, light);
        center += corner;
    }
    center /= static_cast<float>(corners.size());
    float depthRadius = 0.0f;
    float maxAlongRay = 0.0f;
    for (const glm::vec3 &corner : corners) {
        const glm::vec3 offset = corner - center;
        depthRadius = std::max(depthRadius, glm::length(offset));
        maxAlongRay = std::max(maxAlongRay, glm::dot(offset, rayDirection));
    }
    const glm::vec2 halfExtent = 0.5f * (lightMax - lightMin);
    // The texel-snapped center moves by up to half a texel; one texel of margin keeps the
    // slice inside the tile after snapping.
    const float innerTexels = static_cast<float>(std::max(atlas.InnerSize(), 1u));
    const glm::vec2 fitted = glm::max(halfExtent * (1.0f + 2.0f / innerTexels), glm::vec2(0.5f));
    const glm::vec2 radius = glm::exp2(glm::ceil(glm::log2(fitted) * 8.0f) / 8.0f);

    const float casterMargin = std::max(depthRadius, 20.0f);
    const float eyeDistance = depthRadius + casterMargin;
    const glm::vec2 texelWorldSize = radius * (2.0f / innerTexels);
    const float receiverBiasMargin = std::max(1.0f, 16.0f * std::max(texelWorldSize.x, texelWorldSize.y));
    const float downstreamExtent =
        glm::exp2(glm::ceil(glm::log2(std::max(maxAlongRay + receiverBiasMargin, 0.5f)) * 8.0f) / 8.0f);

    // Quantize in an origin-anchored light coordinate system. A look-at view
    // centered on the cascade always transforms its own center to (0, 0), so
    // snapping that value is a no-op and leaves the cascade shimmering.
    glm::vec3 centerInLight = glm::vec3(lightRotation * glm::vec4(center, 1.0f));
    const glm::vec2 snappedCenter = glm::round(0.5f * (lightMin + lightMax) / texelWorldSize) * texelWorldSize;
    centerInLight.x = snappedCenter.x;
    centerInLight.y = snappedCenter.y;
    const glm::vec3 snappedWorldCenter = glm::vec3(glm::inverse(lightRotation) * glm::vec4(centerInLight, 1.0f));
    const glm::mat4 view = glm::lookAtRH(snappedWorldCenter - rayDirection * eyeDistance, snappedWorldCenter, up);

    const float nearPlane = 0.1f;
    const float farPlane = eyeDistance + downstreamExtent;
    const glm::mat4 projection = glm::orthoRH_ZO(-radius.x, radius.x, -radius.y, radius.y, farPlane, nearPlane);
    ShadowView result{};
    result.lightId = lightId;
    result.type = ShadowViewType::DirectionalCascade;
    result.subView = cascade;
    result.viewProjection = projection * view;
    result.atlas = atlas;
    result.nearPlane = nearPlane;
    result.farPlane = farPlane;
    result.worldUnitsPerTexel = std::max(texelWorldSize.x, texelWorldSize.y);
    result.splitNear = splitNear;
    result.splitFar = splitFar;
    result.lightVector = -rayDirection;
    result.viewRight = glm::vec3(view[0][0], view[1][0], view[2][0]);
    result.viewUp = glm::vec3(view[0][1], view[1][1], view[2][1]);

    // Build exact convex hull planes of the camera frustum slice extruded upstream along
    // -rayDirection, inflated by maximum PCSS search footprint + procedural vertex sway margin.
    constexpr std::array<std::array<uint8_t, 4>, 6> kFaces = {{
        {0, 1, 2, 3}, // near
        {4, 7, 6, 5}, // far
        {0, 4, 5, 1}, // bottom
        {2, 6, 7, 3}, // top
        {0, 3, 7, 4}, // left
        {1, 5, 6, 2}, // right
    }};
    struct EdgeAdjacency
    {
        uint8_t v0, v1, faceA, faceB;
    };
    constexpr std::array<EdgeAdjacency, 12> kEdges = {{
        {0, 1, 0, 2},
        {1, 2, 0, 5},
        {2, 3, 0, 3},
        {3, 0, 0, 4},
        {4, 5, 1, 2},
        {5, 6, 1, 5},
        {6, 7, 1, 3},
        {7, 4, 1, 4},
        {0, 4, 2, 4},
        {1, 5, 2, 5},
        {2, 6, 3, 5},
        {3, 7, 3, 4},
    }};

    const float guardWorld = 26.0f * result.worldUnitsPerTexel + 0.5f;
    std::array<glm::vec3, 6> faceNormals{};
    std::array<float, 6> faceOffsets{};
    std::array<bool, 6> faceOpenedUpstream{};
    bool validSlicePolyhedron = true;
    for (size_t f = 0; f < kFaces.size(); ++f) {
        const glm::vec3 &p0 = corners[kFaces[f][0]];
        const glm::vec3 &p1 = corners[kFaces[f][1]];
        const glm::vec3 &p2 = corners[kFaces[f][2]];
        glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
        const float lenSq = glm::dot(n, n);
        if (!(lenSq > 1.0e-12f)) {
            validSlicePolyhedron = false;
            break;
        }
        n *= 1.0f / std::sqrt(lenSq);
        if (glm::dot(n, center - p0) < 0.0f)
            n = -n;
        if (glm::dot(n, center - p0) <= 1.0e-4f) {
            validSlicePolyhedron = false;
            break;
        }
        faceNormals[f] = n;
        faceOffsets[f] = -glm::dot(n, p0) + guardWorld;
        faceOpenedUpstream[f] = glm::dot(n, rayDirection) > 1.0e-6f;
    }
    if (validSlicePolyhedron) {
        for (size_t f = 0; f < kFaces.size(); ++f) {
            if (!faceOpenedUpstream[f] && result.cullingPlaneCount < MaxShadowCullingPlanes) {
                result.cullingPlanes[result.cullingPlaneCount++] = glm::vec4(faceNormals[f], faceOffsets[f]);
            }
        }
        for (const auto &edge : kEdges) {
            if (faceOpenedUpstream[edge.faceA] == faceOpenedUpstream[edge.faceB])
                continue;
            const glm::vec3 &v0 = corners[edge.v0];
            const glm::vec3 e = corners[edge.v1] - v0;
            glm::vec3 n = glm::cross(e, rayDirection);
            const float lenSq = glm::dot(n, n);
            if (!(lenSq > 1.0e-12f))
                continue;
            n *= 1.0f / std::sqrt(lenSq);
            if (glm::dot(n, center - v0) < 0.0f)
                n = -n;
            if (result.cullingPlaneCount < MaxShadowCullingPlanes) {
                result.cullingPlanes[result.cullingPlaneCount++] = glm::vec4(n, -glm::dot(n, v0) + guardWorld);
            }
        }
    }
    return result;
}

[[nodiscard]] inline ShadowView BuildStableDirectionalCascade(uint64_t lightId, uint32_t cascade,
                                                              const ShadowCamera &camera, glm::vec3 rayDirection,
                                                              float splitNear, float splitFar,
                                                              const ShadowAtlasRect &atlas)
{
    return BuildStableDirectionalCascade(lightId, cascade, FrustumSliceCorners(camera, splitNear, splitFar),
                                         rayDirection, splitNear, splitFar, atlas);
}

[[nodiscard]] inline ShadowView BuildSpotShadowView(uint64_t lightId, glm::vec3 position, glm::vec3 rayDirection,
                                                    float outerAngleDegrees, float range, const ShadowAtlasRect &atlas)
{
    rayDirection =
        glm::dot(rayDirection, rayDirection) > 0.0f ? glm::normalize(rayDirection) : glm::vec3(0.0f, 0.0f, -1.0f);
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(glm::dot(rayDirection, up)) > 0.99f)
        up = {0.0f, 0.0f, 1.0f};
    const float nearPlane = std::max(0.01f, range * 0.001f);
    const float farPlane = std::max(range, nearPlane + 0.01f);
    const float fov = glm::radians(glm::clamp(outerAngleDegrees, 1.0f, 179.0f));
    const glm::mat4 view = glm::lookAtRH(position, position + rayDirection, up);
    const glm::mat4 projection = glm::perspectiveRH_ZO(fov, 1.0f, farPlane, nearPlane);
    const float footprint = 2.0f * farPlane * std::tan(fov * 0.5f);
    const float worldUnitsPerTexel = footprint / static_cast<float>(std::max(atlas.InnerSize(), 1u));
    ShadowView result{};
    result.lightId = lightId;
    result.type = ShadowViewType::Spot;
    result.viewProjection = projection * view;
    result.atlas = atlas;
    result.nearPlane = nearPlane;
    result.farPlane = farPlane;
    result.worldUnitsPerTexel = worldUnitsPerTexel;
    result.lightVector = position;
    result.lightVectorIsPosition = true;
    result.viewRight = glm::vec3(view[0][0], view[1][0], view[2][0]);
    result.viewUp = glm::vec3(view[0][1], view[1][1], view[2][1]);
    const float tanHalfFov = std::tan(fov * 0.5f);
    const float cosAlpha = 1.0f / std::sqrt(1.0f + 2.0f * tanHalfFov * tanHalfFov);
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    glm::vec3 sphereCenter = position;
    float sphereRadius = farPlane;
    if (cosAlpha >= kInvSqrt2) {
        const float offset = farPlane / (2.0f * cosAlpha);
        sphereCenter = position + rayDirection * offset;
        sphereRadius = offset;
    } else if (cosAlpha > 0.0f) {
        const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
        sphereCenter = position + rayDirection * (farPlane * cosAlpha);
        sphereRadius = farPlane * sinAlpha;
    }
    result.cullingSphere = glm::vec4(sphereCenter, sphereRadius * sphereRadius * 1.0001f);
    return result;
}

[[nodiscard]] inline std::array<ShadowView, 6> BuildPointShadowViews(uint64_t lightId, glm::vec3 position, float range,
                                                                     const std::array<ShadowAtlasRect, 6> &atlas,
                                                                     ShadowViewType type = ShadowViewType::PointFace)
{
    constexpr std::array<glm::vec3, 6> directions = {glm::vec3(1, 0, 0),  glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0),
                                                     glm::vec3(0, -1, 0), glm::vec3(0, 0, 1),  glm::vec3(0, 0, -1)};
    constexpr std::array<glm::vec3, 6> ups = {glm::vec3(0, -1, 0), glm::vec3(0, -1, 0), glm::vec3(0, 0, 1),
                                              glm::vec3(0, 0, -1), glm::vec3(0, -1, 0), glm::vec3(0, -1, 0)};
    const float nearPlane = std::max(0.01f, range * 0.001f);
    const float farPlane = std::max(range, nearPlane + 0.01f);
    const glm::mat4 projection = glm::perspectiveRH_ZO(glm::half_pi<float>(), 1.0f, farPlane, nearPlane);
    std::array<ShadowView, 6> views{};
    for (uint32_t face = 0; face < views.size(); ++face) {
        const glm::mat4 view = glm::lookAtRH(position, position + directions[face], ups[face]);
        const float worldUnitsPerTexel = (farPlane * 2.0f) / static_cast<float>(std::max(atlas[face].InnerSize(), 1u));
        ShadowView &result = views[face];
        result.lightId = lightId;
        result.type = type;
        result.subView = face;
        result.viewProjection = projection * view;
        result.atlas = atlas[face];
        result.nearPlane = nearPlane;
        result.farPlane = farPlane;
        result.worldUnitsPerTexel = worldUnitsPerTexel;
        result.lightVector = position;
        result.lightVectorIsPosition = true;
        result.viewRight = glm::vec3(view[0][0], view[1][0], view[2][0]);
        result.viewUp = glm::vec3(view[0][1], view[1][1], view[2][1]);
        result.cullingSphere = glm::vec4(position, farPlane * farPlane * 1.0001f);
    }
    return views;
}

} // namespace infernux::lighting
