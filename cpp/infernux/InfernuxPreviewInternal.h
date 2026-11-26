#pragma once
/**
 * @file InfernuxPreviewInternal.h
 * @brief Shared internal data structures and pixel/key helpers for Infernux asset previews.
 */

#include "Infernux.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <function/renderer/gui/MeshPreviewPreparation.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxTexture/TextureDecoder.h>

namespace infernux
{

struct TimelineCubePreviewCandidate
{
    InxMesh mesh{"__timeline_cube__"};
    std::shared_ptr<PreviewGeometryUpload> geometry;
    std::vector<std::shared_ptr<InxMaterial>> materials;
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::vec3 camera{0.0f};
    int size = 0;
    uint64_t hash = 0;
};

struct Infernux::TexturePreviewSource
{
    TextureDecoder::SourcePreviewPlan plan;
    FileInput::Revision revision;
};

struct Infernux::MaterialPreviewRaster
{
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::shared_ptr<const TextureCpuData> pixels;
    PreviewPixelSummary summary;
    std::exception_ptr failure;
    std::atomic<bool> complete{false};
};

namespace preview_detail
{

inline constexpr int kMaterialPreviewSize = 200;
inline constexpr uint64_t kMaterialPreviewRasterBytes = kMaterialPreviewSize * kMaterialPreviewSize * 4;

inline bool ParseModelEmbeddedMaterialSlot(const std::string &path, std::string &outModel, int &outSlot)
{
    constexpr const char kTok[] = "::submat:";
    const size_t pos = path.find(kTok);
    if (pos == std::string::npos)
        return false;
    outModel = path.substr(0, pos);
    const char *begin = path.data() + pos + sizeof(kTok) - 1;
    const char *end = path.data() + path.size();
    const auto parsed = std::from_chars(begin, end, outSlot);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        return false;
    return !outModel.empty() && outSlot >= 0;
}

/// Numeric ImGui handles are frame-scoped observations. Callers retain the stable
/// texture name and re-resolve the currently published descriptor before drawing.
inline ImGuiTexturePublication LiveImGuiTexture(const InxRenderer *renderer, const std::string &texName)
{
    if (!renderer || texName.empty())
        return {};
    return renderer->GetImGuiTexturePublication(texName);
}

inline uint64_t LiveImGuiTextureId(const InxRenderer *renderer, const std::string &texName)
{
    return LiveImGuiTexture(renderer, texName).textureId;
}

// Canonicalize the path portion of a preview cache key so callers that spell the
// same file differently map to one cache entry while preserving UTF-8 bytes.
inline std::string CanonicalizePreviewKey(const std::string &resourceKey)
{
    const size_t bar = resourceKey.find('|');
    const size_t start = (bar == std::string::npos) ? 0 : bar + 1;
    std::string out = resourceKey;
    for (size_t i = start; i < out.size(); ++i) {
        char &c = out[i];
        if (c == '\\') {
            c = '/';
        }
#ifdef _WIN32
        else if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
#endif
    }
    return out;
}

inline bool MaterialPreviewInputsCurrent(const std::vector<std::pair<std::string, uint64_t>> &inputs)
{
    auto &graph = AssetDependencyGraph::Instance();
    return std::all_of(inputs.begin(), inputs.end(),
                       [&](const auto &input) { return graph.GetContentRevision(input.first) == input.second; });
}

inline PreviewPixelSummary SummarizePreviewPixels(const std::vector<unsigned char> &pixels)
{
    if (pixels.empty())
        return {};

    PreviewPixelSummary summary{UINT64_C(1469598103934665603)};
    uint8_t minRgb = 255;
    uint8_t maxRgb = 0;
    for (size_t index = 0; index < pixels.size(); ++index) {
        const uint8_t value = pixels[index];
        summary.hash ^= value;
        summary.hash *= UINT64_C(1099511628211);
        const size_t channel = index & 3u;
        if (channel < 3u) {
            minRgb = (std::min)(minRgb, value);
            maxRgb = (std::max)(maxRgb, value);
        } else if (value != 0) {
            ++summary.nonTransparentPixelCount;
        }
    }
    summary.minRgb = minRgb;
    summary.maxRgb = maxRgb;
    return summary;
}

inline PreviewPixelSummary SummarizePreviewPixels(const TextureCpuData &texture)
{
    if (texture.format != TextureFormat::Rgba32Float)
        return SummarizePreviewPixels(texture.bytes);
    PreviewPixelSummary summary{UINT64_C(1469598103934665603)};
    for (const auto value : texture.bytes) {
        summary.hash ^= value;
        summary.hash *= UINT64_C(1099511628211);
    }
    float low = 1.0f, high = 0.0f;
    for (size_t offset = 0; offset + sizeof(float) * 4 <= texture.bytes.size(); offset += sizeof(float) * 4) {
        std::array<float, 4> rgba;
        std::memcpy(rgba.data(), texture.bytes.data() + offset, sizeof(rgba));
        if (rgba[3] > 0.0f)
            ++summary.nonTransparentPixelCount;
        for (int channel = 0; channel < 3; ++channel) {
            if (std::isfinite(rgba[channel])) {
                low = (std::min)(low, rgba[channel]);
                high = (std::max)(high, rgba[channel]);
            }
        }
    }
    auto displayByte = [](float value) {
        value = std::clamp(value, 0.0f, 1.0f);
        const float srgb = value <= 0.0031308f ? 12.92f * value : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
        return static_cast<uint8_t>(std::lround(srgb * 255.0f));
    };
    summary.minRgb = displayByte(low);
    summary.maxRgb = displayByte(high);
    return summary;
}

} // namespace preview_detail
} // namespace infernux
