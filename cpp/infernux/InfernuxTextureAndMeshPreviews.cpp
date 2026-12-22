/**
 * @file InfernuxTextureAndMeshPreviews.cpp
 * @brief Preview task diagnostics, texture decode/cache pipeline, mesh preview scheduling, and timeline cube preview.
 */

#include "InfernuxPreviewInternal.h"

#include <function/renderer/gui/PreviewImage.h>
#include <function/resources/AssetImporter/PluginPageTextureMetadata.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/AssetRegistry/AssetSource.h>
#include <function/resources/InxFileLoader/InxTextureLoader.hpp>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernux
{
using namespace preview_detail;

static void ApplyLinearToSrgbPreviewInPlace(std::vector<unsigned char> &pixels)
{
    if (pixels.empty())
        return;

    uint8_t lut[256];
    for (int i = 0; i < 256; ++i) {
        const float linear = static_cast<float>(i) / 255.0f;
        const float encoded = linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
        lut[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(encoded * 255.0f + 0.5f), 0, 255));
    }

    for (size_t i = 0; i + 3 < pixels.size(); i += 4) {
        pixels[i + 0] = lut[pixels[i + 0]];
        pixels[i + 1] = lut[pixels[i + 1]];
        pixels[i + 2] = lut[pixels[i + 2]];
    }
}

static void ApplyTextureFormatPreviewInPlace(std::vector<unsigned char> &pixels, const std::string &format)
{
    if (format != "rgba4444")
        return;
    for (unsigned char &value : pixels) {
        const unsigned int nibble = (static_cast<unsigned int>(value) + 8U) / 17U;
        value = static_cast<unsigned char>((std::min)(15U, nibble) * 17U);
    }
}

static void ApplyNormalMapPreviewInPlace(std::vector<unsigned char> &pixels, int width, int height)
{
    if (pixels.empty() || width <= 0 || height <= 0)
        return;

    const std::vector<unsigned char> source = pixels;
    constexpr float kStrength = 2.0f;
    const auto sampleLuminance = [&source, width, height](int x, int y) {
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
        const size_t index = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
        return (static_cast<float>(source[index]) * 0.299f + static_cast<float>(source[index + 1]) * 0.587f +
                static_cast<float>(source[index + 2]) * 0.114f) /
               255.0f;
    };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float nx = (sampleLuminance(x - 1, y) - sampleLuminance(x + 1, y)) * kStrength;
            float ny = (sampleLuminance(x, y - 1) - sampleLuminance(x, y + 1)) * kStrength;
            float nz = 1.0f;
            const float inverseLength = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            nx *= inverseLength;
            ny *= inverseLength;
            nz *= inverseLength;

            const size_t index = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            pixels[index] = static_cast<unsigned char>((nx * 0.5f + 0.5f) * 255.0f);
            pixels[index + 1] = static_cast<unsigned char>((ny * 0.5f + 0.5f) * 255.0f);
            pixels[index + 2] = static_cast<unsigned char>((nz * 0.5f + 0.5f) * 255.0f);
            pixels[index + 3] = 255;
        }
    }
}

std::vector<Infernux::PreviewTaskSnapshot> Infernux::GetPreviewTaskSnapshots() const
{
    std::unordered_map<uint64_t, uint32_t> imguiTextureUseCounts;
    if (const ImDrawData *drawData = ImGui::GetDrawData(); drawData && drawData->Valid) {
        for (int listIndex = 0; listIndex < drawData->CmdListsCount; ++listIndex) {
            const ImDrawList *drawList = drawData->CmdLists[listIndex];
            if (!drawList)
                continue;
            for (const ImDrawCmd &command : drawList->CmdBuffer) {
                const ImTextureID textureId = command.GetTexID();
                uint64_t value = 0;
                static_assert(sizeof(textureId) <= sizeof(value));
                std::memcpy(&value, &textureId, sizeof(textureId));
                if (value != 0)
                    ++imguiTextureUseCounts[value];
            }
        }
    }

    std::vector<PreviewTaskSnapshot> snapshots;
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    snapshots.reserve(m_materialPreviewStates.size() + m_texturePreviewStates.size() + m_meshPreviewStates.size());

    const auto finish = [this, &imguiTextureUseCounts](PreviewTaskSnapshot &snapshot,
                                                       const PreviewPixelSummary *pixels = nullptr) {
        const auto published = LiveImGuiTexture(m_renderer.get(), snapshot.textureName);
        snapshot.textureId = published.textureId;
        snapshot.readyWidth = published.width;
        snapshot.readyHeight = published.height;
        snapshot.publishedUploadVersion = published.uploadVersion;
        snapshot.imguiDrawCommandCount = imguiTextureUseCounts[snapshot.textureId];
        if (m_renderer)
            snapshot.failedUploadVersion = m_renderer->GetFailedImGuiTextureVersion(snapshot.textureName);
        if (!published.textureId)
            snapshot.readyGeneration = 0;
        if (snapshot.readyGeneration && pixels) {
            snapshot.pixelGeneration = snapshot.readyGeneration;
            snapshot.pixelHash = pixels->hash;
            snapshot.nonTransparentPixelCount = pixels->nonTransparentPixelCount;
            snapshot.minRgb = pixels->minRgb;
            snapshot.maxRgb = pixels->maxRgb;
        }
    };

    for (const auto &[key, state] : m_materialPreviewStates) {
        PreviewTaskSnapshot snapshot;
        snapshot.kind = "material";
        snapshot.resourceKey = key;
        snapshot.textureName = state.textureName;
        snapshot.generation = state.generation;
        snapshot.readyGeneration = state.readyGeneration;
        snapshot.pendingUploadVersion = state.upload.version;
        snapshot.pendingPreviewGeneration = state.upload.generation;
        snapshot.inFlight = state.HasPendingWork();
        snapshot.authoring = state.authoring;
        snapshot.hasRenderTicket = static_cast<bool>(state.renderTicket);
        snapshot.renderTicketDone = state.renderTicket && state.renderTicket->IsComplete();
        snapshot.pendingWidth = state.upload.width;
        snapshot.pendingHeight = state.upload.height;
        finish(snapshot, state.readyPixels ? &*state.readyPixels : nullptr);
        snapshots.push_back(std::move(snapshot));
    }

    for (const auto &[key, state] : m_texturePreviewStates) {
        PreviewTaskSnapshot snapshot;
        snapshot.kind = "texture";
        snapshot.resourceKey = key;
        snapshot.textureName = state.textureName;
        snapshot.generation = state.generation;
        snapshot.readyGeneration = state.readyGeneration;
        snapshot.pendingUploadVersion = state.upload.version;
        snapshot.pendingPreviewGeneration = state.upload.generation;
        snapshot.inFlight = state.HasPendingWork();
        snapshot.authoring = state.authoring;
        snapshot.pendingWidth = state.upload.width;
        snapshot.pendingHeight = state.upload.height;
        finish(snapshot, state.readyPixels ? &*state.readyPixels : nullptr);
        snapshots.push_back(std::move(snapshot));
    }

    for (const auto &[key, state] : m_meshPreviewStates) {
        PreviewTaskSnapshot snapshot;
        snapshot.kind = "mesh";
        snapshot.resourceKey = key;
        snapshot.textureName = state.textureName;
        snapshot.generation = state.generation;
        snapshot.readyGeneration = state.readyGeneration;
        snapshot.inFlight = state.pendingGeneration || state.renderTicket;
        snapshot.pendingPreviewGeneration = state.renderGeneration;
        snapshot.hasRenderTicket = static_cast<bool>(state.renderTicket);
        snapshot.renderTicketDone = state.renderTicket && state.renderTicket->IsComplete();
        finish(snapshot);
        snapshots.push_back(std::move(snapshot));
    }

    return snapshots;
}

uint64_t Infernux::GetTexturePreviewTextureId(const std::string &resourceKey) const
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_texturePreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_texturePreviewStates.end())
        return 0;
    return LiveImGuiTextureId(m_renderer.get(), it->second.textureName);
}

uint64_t Infernux::GetMeshPreviewTextureId(const std::string &resourceKey) const
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_meshPreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_meshPreviewStates.end())
        return 0;
    return LiveImGuiTextureId(m_renderer.get(), it->second.textureName);
}

std::pair<int, int> Infernux::GetTexturePreviewSize(const std::string &resourceKey) const
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_texturePreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_texturePreviewStates.end())
        return {0, 0};
    const auto published = LiveImGuiTexture(m_renderer.get(), it->second.textureName);
    return {published.width, published.height};
}

void Infernux::InvalidateMaterialPreviewTask(const std::string &resourceKey)
{
    if (resourceKey.empty())
        return;

    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_materialPreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it != m_materialPreviewStates.end())
        BumpMaterialPreviewGeneration(it->second);
}

void Infernux::InvalidateTexturePreviewTask(const std::string &resourceKey)
{
    if (resourceKey.empty())
        return;

    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_texturePreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_texturePreviewStates.end())
        return;

    // Keep the last imported preview visible while its replacement is prepared.
    it->second.generation++;
    it->second.lastContentStamp = 0;
    RetireTexturePreviewDecode(it->first, it->second);
    it->second.upload = {};
    if (!it->second.importedTextureGuid.empty()) {
        it->second.importedGpuPending = true;
        m_hasPreviewPumpWork.store(true, std::memory_order_release);
        m_renderer->RequestFullSpeedFrame();
    }
}

void Infernux::ReleaseTexturePreviewTask(const std::string &resourceKey)
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    const auto found = m_texturePreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (found == m_texturePreviewStates.end())
        return;
    auto &state = found->second;
    if (state.generation == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("Texture preview generation overflow");
    const uint64_t retiredGeneration = state.generation + 1;
    if (m_renderer && !state.textureName.empty())
        m_renderer->RemoveImGuiTexture(state.textureName);
    // Keep the epoch when a streaming slot is reused. Both an old worker
    // result and an already submitted GPU upload must remain retired.
    RetireTexturePreviewDecode(found->first, state);
    state = TexturePreviewState{};
    state.generation = retiredGeneration;
}

void Infernux::ReleaseMaterialPreviewTask(const std::string &resourceKey)
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    const std::string key = CanonicalizePreviewKey(resourceKey);
    const auto found = m_materialPreviewStates.find(key);
    if (found == m_materialPreviewStates.end())
        return;
    auto &state = found->second;
    if (state.generation == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("Material preview generation overflow");
    const uint64_t retiredGeneration = state.generation + 1;
    if (m_renderer && !state.textureName.empty())
        m_renderer->RemoveImGuiTexture(state.textureName);
    state = MaterialPreviewState{};
    state.generation = retiredGeneration;
    m_materialPreviewRequestQueue.erase(
        std::remove_if(m_materialPreviewRequestQueue.begin(), m_materialPreviewRequestQueue.end(),
                       [&key](const auto &request) { return request.resourceKey == key; }),
        m_materialPreviewRequestQueue.end());
}

void Infernux::ReleaseAssetPreviewTasks(const std::string &assetPath)
{
    if (assetPath.empty())
        return;
    const std::string path = CanonicalizePreviewKey("asset|" + assetPath).substr(6);
    const auto belongsToSource = [&path](const std::string &key) {
        const size_t separator = key.find('|');
        if (separator == std::string::npos)
            return false;
        const size_t start = separator + 1;
        if (key.compare(start, path.size(), path) != 0)
            return false;
        const size_t end = start + path.size();
        return end == key.size() || key.compare(end, 2, "::") == 0;
    };
    std::vector<std::string> materials;
    std::vector<std::string> textures;
    {
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        for (const auto &[key, state] : m_materialPreviewStates) {
            if (belongsToSource(state.latestMatFilePath.empty()
                                    ? key
                                    : CanonicalizePreviewKey("material|" + state.latestMatFilePath)))
                materials.push_back(key);
        }
        for (const auto &[key, state] : m_texturePreviewStates) {
            if (belongsToSource(key))
                textures.push_back(key);
        }
        for (auto &[key, state] : m_meshPreviewStates) {
            if (!belongsToSource(CanonicalizePreviewKey("mesh|" + state.meshFilePath)))
                continue;
            if (state.generation == std::numeric_limits<uint64_t>::max())
                throw std::overflow_error("Mesh preview generation overflow");
            const uint64_t retiredGeneration = state.generation + 1;
            if (m_renderer && !state.textureName.empty())
                m_renderer->RemoveImGuiTexture(state.textureName);
            state = MeshPreviewState{};
            state.generation = retiredGeneration;
        }
        m_meshPreviewRequestQueue.erase(
            std::remove_if(m_meshPreviewRequestQueue.begin(), m_meshPreviewRequestQueue.end(),
                           [this](const auto &request) {
                               const auto state = m_meshPreviewStates.find(request.resourceKey);
                               return state == m_meshPreviewStates.end() ||
                                      state->second.pendingGeneration != request.generation;
                           }),
            m_meshPreviewRequestQueue.end());
    }
    for (const auto &key : materials)
        ReleaseMaterialPreviewTask(key);
    for (const auto &key : textures)
        ReleaseTexturePreviewTask(key);
}

void Infernux::ReleasePreviewAuthoring(const std::string &resourceKey)
{
    if (resourceKey.empty())
        return;

    const std::string key = CanonicalizePreviewKey(resourceKey);
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    if (auto material = m_materialPreviewStates.find(key); material != m_materialPreviewStates.end()) {
        material->second.authoring = false;
        material->second.lastFileMtime = 0;
    }
    if (auto texture = m_texturePreviewStates.find(key); texture != m_texturePreviewStates.end()) {
        texture->second.authoring = false;
        texture->second.lastContentStamp = 0;
    }
}

std::tuple<uint64_t, int, int>
Infernux::QueryOrScheduleTexturePreview(const std::string &resourceKey, const std::string &textureFilePath,
                                        uint64_t contentStampHint, bool nearest, bool srgb, int maxSize,
                                        const std::string &textureFormat, const std::string &textureType,
                                        bool authoring, bool pump, bool useImportedTexture)
{
    if (resourceKey.empty() || textureFilePath.empty())
        return {0, 0, 0};

    if (pump)
        PumpPreviewTasks();

    const std::string key = CanonicalizePreviewKey(resourceKey);

    // Asset texture previews, including sprite slicing, present the
    // final imported GPU publication. This keeps BC formats, sRGB conversion,
    // mip policy and runtime sampling identical across Project, Inspector,
    // sprite authoring and scene rendering.
    // Document illustrations use source pixels, independently of game asset
    // compression, channel conversion and sampler settings.
    if (auto *database = GetAssetDatabase(); useImportedTexture && database && m_renderer) {
        const std::string guid = database->GetGuidFromPath(textureFilePath);
        const auto metadata = guid.empty() ? nullptr : database->GetMetaByGuid(guid);
        // A failed current source owns no preview: never present the previous
        // generation's pixels or texture while the import error is current.
        if (!guid.empty() && !database->GetImportError(guid).empty()) {
            std::lock_guard<std::mutex> lock(m_previewResultMutex);
            auto &state = m_texturePreviewStates[key];
            RetireTexturePreviewDecode(key, state);
            state.textureName.clear();
            state.upload = {};
            return {0, 0, 0};
        }
        // Only documentation-policy imports are faithful source illustrations.
        // Uninstalled packages and images referenced outside plugin_pages use
        // the lossless CPU decoder below, not an arbitrary BC game texture.
        const bool documentPreview = key.compare(0, 9, "document|") == 0;
        if (!guid.empty() &&
            (!documentPreview ||
             (metadata && IsPluginPageTexture(*metadata, textureFilePath, database->GetProjectRoot()) &&
              HasCurrentPluginPageTextureMetadata(*metadata, textureFilePath, database->GetProjectRoot())))) {
            const std::string textureName = BuildTexturePreviewTextureName(key);
            // Queries record demand; the admitted owner action resolves and
            // publishes the imported texture. UI cannot initiate uploads here.
            std::lock_guard<std::mutex> lock(m_previewResultMutex);
            auto &state = m_texturePreviewStates[key];
            const auto published = LiveImGuiTexture(m_renderer.get(), textureName);
            if (!authoring && state.authoring)
                return {published.textureId, published.width, published.height};
            const auto &registry = AssetRegistry::Instance();
            const auto content = registry.GetAssetContentGeneration(guid);
            const auto version = registry.GetAssetVersion(guid);
            const bool differentSource = state.importedTextureGuid != guid;
            state.textureName = textureName;
            const bool changed = differentSource || state.importedContentGeneration != content ||
                                 state.importedRuntimeVersion != version ||
                                 (contentStampHint != 0 && state.lastContentStamp != contentStampHint);
            if (differentSource) {
                ++state.generation;
                RetireTexturePreviewDecode(key, state);
                state.upload = {};
                state.sourcePath.clear();
                state.importedContentGeneration = 0;
                state.importedRuntimeVersion = 0;
            }
            state.importedTextureGuid = guid;
            state.authoring = state.authoring || authoring;
            if (contentStampHint != 0)
                state.lastContentStamp = contentStampHint;
            if (changed || state.importedGpuPending ||
                (!published.textureId && state.failedGeneration != state.generation)) {
                if (!differentSource && !state.importedGpuPending)
                    ++state.generation;
                state.importedGpuPending = true;
                m_hasPreviewPumpWork.store(true, std::memory_order_release);
                m_renderer->RequestFullSpeedFrame();
            }
            return {published.textureId, published.width, published.height};
        }
    }

    std::shared_ptr<const TexturePreviewRequest> request;
    ImGuiTexturePublication published;

    {
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        auto &state = m_texturePreviewStates[key];
        if (state.textureName.empty())
            state.textureName = BuildTexturePreviewTextureName(key);

        published = LiveImGuiTexture(m_renderer.get(), state.textureName);
        if (!authoring && state.authoring)
            return {published.textureId, published.width, published.height};
        state.authoring |= authoring;

        auto sourcePath = CanonicalizePreviewKey(textureFilePath);
        const bool sourceChanged = state.sourcePath != sourcePath;
        const int sanitizedMaxSize = maxSize == 0 ? 65'536 : std::clamp(maxSize, 1, 65'536);
        if (sourceChanged || (contentStampHint && contentStampHint != state.lastContentStamp) ||
            nearest != state.nearest || srgb != state.srgb || sanitizedMaxSize != state.maxSize ||
            textureFormat != state.textureFormat || textureType != state.textureType)
            ++state.generation;
        state.sourcePath = std::move(sourcePath);
        state.importedTextureGuid.clear();
        state.importedGpuPending = false;
        if (sourceChanged || contentStampHint)
            state.lastContentStamp = contentStampHint;
        state.nearest = nearest;
        state.srgb = srgb;
        state.maxSize = sanitizedMaxSize;
        state.textureFormat = textureFormat;
        state.textureType = textureType;
        if (state.decodeGeneration && state.decodeGeneration != state.generation)
            RetireTexturePreviewDecode(key, state);
        const bool upToDate = published.textureId && state.readyGeneration == state.generation;
        if (!upToDate && state.failedGeneration != state.generation && !state.HasPendingWork()) {
            request = std::make_shared<const TexturePreviewRequest>(TexturePreviewRequest{
                key, textureFilePath, state.generation, nearest, srgb, sanitizedMaxSize, textureFormat, textureType});
            state.decodeGeneration = state.generation;
            state.fileRequest = request;
        }
    }

    if (request)
        QueueTextureFilePreview(request);
    return {published.textureId, published.width, published.height};
}

void Infernux::QueueTextureFilePreview(const std::shared_ptr<const TexturePreviewRequest> &request)
{
    constexpr int componentIconSize = 64;
    const auto &key = request->resourceKey;
    const int decodeSize =
        key.compare(0, 9, "compicon|") == 0 ? (std::min)(componentIconSize, request->maxSize) : request->maxSize;
    const bool document = key.compare(0, 9, "document|") == 0;
    const bool fullImage = document || key.compare(0, 11, "spriteedit|") == 0;
    const bool normalMap = !document && request->textureType == "normal_map";
    const std::weak_ptr weak(request);
    EnqueuePreviewTask(
        [this, weak, decodeSize, document, fullImage, normalMap] {
            const auto req = weak.lock();
            if (!req)
                return;
            try {
                TexturePreviewSource preview;
                {
                    AssetSource source(req->textureFilePath);
                    if (source.Size() > static_cast<uint64_t>((std::numeric_limits<int>::max)()))
                        throw std::length_error("texture preview source exceeds decoder limits");
                    preview.revision = source.OpenedFile()->InspectRevision();
                    if (preview.revision.data.size != source.Size())
                        throw std::runtime_error("texture preview source changed before planning");
                    preview.plan = TextureDecoder::PlanSourcePreview(source, fullImage ? 0 : decodeSize, document);
                }
                if (preview.plan.bytes) {
                    const auto transformBytes =
                        normalMap ? uint64_t(preview.plan.previewWidth) * preview.plan.previewHeight * 8 : 0;
                    EnqueuePreviewTask(
                        [this, weak, decodeSize, preview](std::shared_ptr<FrameCpuStorageClaim> storage) {
                            if (auto request = weak.lock()) {
                                const auto input = *request;
                                request.reset();
                                DecodeTextureFilePreview(input, decodeSize, &preview, std::move(storage),
                                                         [&weak] { return weak.expired(); });
                            }
                        },
                        std::max(preview.plan.bytes, transformBytes), weak);
                } else {
                    DecodeTextureFilePreview(*req, decodeSize);
                }
            } catch (const std::exception &error) {
                INXLOG_WARN("Texture preview preparation failed for ", req->textureFilePath, ": ", error.what());
                TexturePreviewCompleted completed;
                completed.resourceKey = req->resourceKey;
                completed.generation = req->generation;
                CompleteTexturePreview(std::move(completed));
            }
        },
        weak);
}

void Infernux::DecodeTextureFilePreview(const TexturePreviewRequest &req, int decodeSize,
                                        const TexturePreviewSource *source,
                                        std::shared_ptr<FrameCpuStorageClaim> storage,
                                        const std::function<bool()> &retired)
{
    TexturePreviewCompleted completed;
    completed.resourceKey = req.resourceKey;
    completed.generation = req.generation;
    completed.nearest = req.nearest;
    completed.displayEncoding = req.resourceKey.compare(0, 9, "document|") == 0;
    completed.storage = std::move(storage);
    try {
        InxTextureData pixels;
        if (source) {
            if (!completed.storage)
                throw std::length_error("texture preview exceeds host CPU storage capacity");
            AssetSource input(req.textureFilePath);
            auto &file = *input.OpenedFile();
            if (input.Size() != source->revision.data.size || !(file.InspectRevision() == source->revision))
                throw std::runtime_error("texture preview source changed before decode");
            pixels = TextureDecoder::DecodeSourcePreview(input, source->plan, retired);
            if (!(file.InspectRevision() == source->revision) ||
                !(FileInput(ToFsPath(req.textureFilePath)).InspectRevision() == source->revision))
                throw std::runtime_error("texture preview source changed during decode");
        }
        if (completed.displayEncoding && !source) {
            InxResourceMeta settings;
            settings.AddMetadata("texture_type", std::string("ui"));
            settings.AddMetadata("texture_compression", std::string("none"));
            settings.AddMetadata("texture_format", std::string("auto"));
            settings.AddMetadata("max_size", 0);
            settings.AddMetadata("srgb", true);
            settings.AddMetadata("generate_mipmaps", false);
            completed.pixels = TextureDecoder::Decode(req.textureFilePath, settings, true);
        } else if (completed.displayEncoding) {
            completed.pixels = TextureDecoder::TakePreview(std::move(pixels), true, source->plan.format);
        } else {
            if (!source) {
                pixels = InxTextureLoader::LoadFromFile(req.textureFilePath, "", decodeSize);
                if (pixels.IsValid() && req.resourceKey.compare(0, 11, "spriteedit|") != 0)
                    TextureDecoder::ResizeRgba8Preview(pixels, static_cast<uint32_t>(decodeSize));
            }
            if (pixels.IsValid()) {
                if (req.textureType == "normal_map")
                    ApplyNormalMapPreviewInPlace(pixels.pixels, pixels.width, pixels.height);
                else if (!req.srgb)
                    ApplyLinearToSrgbPreviewInPlace(pixels.pixels);
                ApplyTextureFormatPreviewInPlace(pixels.pixels, req.textureFormat);
                completed.pixels = TextureDecoder::TakePreview(std::move(pixels), false);
            }
        }
        if (completed.pixels) {
            completed.summary = SummarizePreviewPixels(*completed.pixels);
            if (completed.storage)
                completed.storage->ReduceTo(sizeof(TextureCpuData) + completed.pixels->bytes.capacity() +
                                            completed.pixels->mipLevels.capacity() * sizeof(TextureMipLevel));
        }
    } catch (const std::exception &error) {
        if (!retired || !retired())
            INXLOG_WARN("Texture preview decode failed for ", req.textureFilePath, ": ", error.what());
    }
    CompleteTexturePreview(std::move(completed));
}

void Infernux::CompleteTexturePreview(TexturePreviewCompleted completed)
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    const auto found = m_texturePreviewStates.find(completed.resourceKey);
    if (found == m_texturePreviewStates.end() || found->second.decodeGeneration != completed.generation)
        return;
    m_texturePreviewCompletedQueue.push_back(std::move(completed));
    m_hasPreviewPumpWork.store(true, std::memory_order_release);
}

void Infernux::RetireTexturePreviewDecode(const std::string &key, TexturePreviewState &state)
{
    const auto generation = std::exchange(state.decodeGeneration, 0);
    state.fileRequest.reset();
    if (!generation)
        return;
    auto &completed = m_texturePreviewCompletedQueue;
    completed.erase(std::remove_if(completed.begin(), completed.end(),
                                   [&](const auto &result) {
                                       return result.generation == generation && result.resourceKey == key;
                                   }),
                    completed.end());
}

bool Infernux::ScheduleTexturePreviewFromMemory(const std::string &resourceKey, std::vector<unsigned char> imageData,
                                                uint64_t stamp, bool nearest)
{
    if (resourceKey.empty() || imageData.empty())
        return false;

    const std::string key = CanonicalizePreviewKey(resourceKey);
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        auto &state = m_texturePreviewStates[key];
        if (state.textureName.empty())
            state.textureName = BuildTexturePreviewTextureName(key);

        const bool sameSource = state.sourcePath.empty() && state.importedTextureGuid.empty() &&
                                (!stamp || stamp == state.lastContentStamp) && nearest == state.nearest;
        if (state.decodeGeneration || state.upload.version)
            return sameSource;
        if (!sameSource || !state.generation)
            ++state.generation;
        state.sourcePath.clear();
        state.importedTextureGuid.clear();
        state.importedGpuPending = false;
        if (!sameSource || stamp)
            state.lastContentStamp = stamp;
        state.nearest = nearest;

        if (state.readyGeneration == state.generation && LiveImGuiTextureId(m_renderer.get(), state.textureName))
            return true;
        if (state.failedGeneration == state.generation)
            return false;
        state.decodeGeneration = state.generation;
        gen = state.generation;
    }

    auto dataCopy = std::make_shared<std::vector<unsigned char>>(std::move(imageData));
    const std::string keyCopy = key;
    const uint64_t genCopy = gen;
    const bool nearestCopy = nearest;

    EnqueuePreviewTask([this, keyCopy, dataCopy, genCopy, nearestCopy]() {
        TexturePreviewCompleted completed;
        completed.resourceKey = keyCopy;
        completed.generation = genCopy;
        completed.nearest = nearestCopy;

        try {
            auto texData = InxTextureLoader::LoadFromMemory(dataCopy->data(), dataCopy->size());
            if (texData.IsValid()) {
                completed.pixels = TextureDecoder::TakePreview(std::move(texData), false);
                completed.summary = SummarizePreviewPixels(*completed.pixels);
            }
        } catch (const std::exception &error) {
            INXLOG_WARN("In-memory texture preview decode failed: ", error.what());
        }

        CompleteTexturePreview(std::move(completed));
    });

    return true;
}

uint64_t Infernux::GetPreviewDependencyRevision(const std::string &path) const
{
    const auto *database = GetAssetDatabase();
    if (!database || path.empty())
        return 0;
    // Catalog paths avoid filesystem IO in the GUI. Embedded previews follow the source model.
    const auto guid = database->GetGuidFromCatalogPath(path.substr(0, path.find("::")));
    return guid.empty() ? 0 : AssetDependencyGraph::Instance().GetContentRevision(guid);
}

uint64_t Infernux::QueryOrScheduleMeshPreview(const std::string &resourceKey, const std::string &meshFilePath,
                                              uint64_t fileMtimeHint)
{
    if (resourceKey.empty() || meshFilePath.empty())
        return 0;

    const std::string key = CanonicalizePreviewKey(resourceKey);
    const auto dependencyRevision = GetPreviewDependencyRevision(meshFilePath);
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto &state = m_meshPreviewStates[key];
    if (state.textureName.empty())
        state.textureName = BuildMeshPreviewTextureName(key);

    const bool sourceChanged = state.meshFilePath != meshFilePath &&
                               CanonicalizePreviewKey(state.meshFilePath) != CanonicalizePreviewKey(meshFilePath);
    if (sourceChanged || dependencyRevision != state.lastDependencyRevision ||
        (fileMtimeHint != 0 && fileMtimeHint != state.lastFileMtime)) {
        if (sourceChanged)
            state.meshFilePath = meshFilePath;
        state.lastFileMtime = fileMtimeHint;
        state.lastDependencyRevision = dependencyRevision;
        ++state.generation;
    }

    // ── Already up-to-date? ─────────────────────────────────────
    const auto textureId = LiveImGuiTextureId(m_renderer.get(), state.textureName);
    if (state.readyGeneration == state.generation && textureId != 0)
        return textureId;
    if (state.failedGeneration == state.generation)
        return textureId;
    if (state.readyGeneration == state.generation)
        state.readyGeneration = 0;

    // ── Schedule render if not already in flight ────────────────
    ScheduleDirtyMeshPreview(key, state);

    // Stale-return: keep showing old preview while new one renders (no flicker).
    return textureId;
}

void Infernux::ScheduleDirtyMeshPreview(const std::string &key, MeshPreviewState &state)
{
    if (state.pendingGeneration || state.renderGeneration == state.generation ||
        state.readyGeneration >= state.generation || state.failedGeneration == state.generation)
        return;
    m_meshPreviewRequestQueue.push_back({key, state.meshFilePath, state.generation});
    state.pendingGeneration = state.generation;
    m_hasPreviewPumpWork.store(true, std::memory_order_release);
    if (m_renderer)
        m_renderer->RequestFullSpeedFrame();
}

bool Infernux::PumpTimelineCubePreviewIfDirty()
{
    if (!m_renderer || !m_timelineCubeDirty)
        return false;
    if (m_pendingCubePreviewHash == m_lastCubePreviewHash) {
        m_timelineCubeDirty = false;
        return true;
    }
    // Keep the latest request dirty while the GPU preview submission is still
    // in flight. The pending fields are overwritten by newer UI samples, so
    // completion naturally renders the newest state without building a queue.
    bool progressed = false;
    const bool submitted = ExecuteTimelineCubePreviewRender(
        m_pendingCubePx, m_pendingCubePy, m_pendingCubePz, m_pendingCubeRx, m_pendingCubeRy, m_pendingCubeRz,
        m_pendingCubeSx, m_pendingCubeSy, m_pendingCubeSz, m_pendingCubeCamYaw, m_pendingCubeCamPitch,
        m_pendingCubeCamDist, m_pendingCubeSize, m_pendingCubePreviewHash, progressed);
    m_timelineCubeDirty = !submitted || m_pendingCubePreviewHash != m_lastCubePreviewHash;
    return progressed;
}

uint64_t Infernux::RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &mesh, const std::string &take,
                                               float seconds, int size, uint64_t dependencyRevision)
{
    return m_renderer ? m_renderer->RenderModelAnimationPreview(mesh, take, seconds, size, dependencyRevision) : 0;
}

bool Infernux::ExecuteTimelineCubePreviewRender(float px, float py, float pz, float rx, float ry, float rz, float sx,
                                                float sy, float sz, float camYaw, float camPitch, float camDistance,
                                                int size, uint64_t hash, bool &progressed)
{
    if (!m_renderer || size <= 0)
        return false;

    // ── Build the transformed cube + a fullscreen grid quad as one mesh ──
    if (!m_cubePreviewCandidate) {
        // Freeze a complete request while its geometry uploads. New UI samples
        // cannot relabel or restart this accepted continuation.
        auto makeVert = [](const glm::vec3 &p, const glm::vec3 &n) {
            Vertex v{};
            v.pos = p;
            v.normal = n;
            v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            v.color = glm::vec3(1.0f);
            v.texCoord = glm::vec2(0.0f);
            return v;
        };

        // Persistent dedicated preview materials (built once → cached pipeline reused).
        auto &registry = AssetRegistry::Instance();
        if (!m_cubePreviewCubeMat) {
            auto defaultLit = registry.GetBuiltinMaterial("DefaultLit");
            if (!defaultLit)
                return false;
            m_cubePreviewCubeMat = defaultLit->Clone();
            if (!m_cubePreviewCubeMat)
                return false;
            m_cubePreviewCubeMat->SetColor("base_color", glm::vec4(0.62f, 0.63f, 0.66f, 1.0f));
            m_cubePreviewCubeMat->SetFloat("metallic", 0.0f);
            m_cubePreviewCubeMat->SetFloat("smoothness", 0.35f);
        }
        if (!m_cubePreviewFloorMat) {
            auto floorSrc = registry.GetBuiltinMaterial("DefaultLit");
            if (floorSrc) {
                m_cubePreviewFloorMat = floorSrc->Clone();
                if (m_cubePreviewFloorMat)
                    m_cubePreviewFloorMat->SetColor("base_color", glm::vec4(0.20f, 0.21f, 0.23f, 1.0f));
            }
        }
        auto cubeMat = m_cubePreviewCubeMat;
        auto floorMat = m_cubePreviewFloorMat;

        std::vector<Vertex> verts;
        std::vector<uint32_t> indices;
        std::vector<SubMesh> subs;
        std::vector<std::shared_ptr<InxMaterial>> materials;

        // Cube (slot 0, drawn first / opaque): unit cube with the transform baked in.
        {
            const glm::quat q = glm::quat(glm::vec3(glm::radians(rx), glm::radians(ry), glm::radians(rz)));
            const glm::mat3 R = glm::mat3_cast(q);
            const glm::vec3 scl(sx, sy, sz);
            const glm::vec3 off(px, 0.5f * sy + py, pz);

            struct Face
            {
                glm::vec3 n;
                glm::vec3 p[4];
            };
            const Face faces[6] = {
                {{0, 0, 1}, {{-0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}}},
                {{0, 0, -1}, {{0.5f, -0.5f, -0.5f}, {-0.5f, -0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f}, {0.5f, 0.5f, -0.5f}}},
                {{1, 0, 0}, {{0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}}},
                {{-1, 0, 0}, {{-0.5f, -0.5f, -0.5f}, {-0.5f, -0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, -0.5f}}},
                {{0, 1, 0}, {{-0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f}}},
                {{0, -1, 0}, {{-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, 0.5f}, {-0.5f, -0.5f, 0.5f}}},
            };
            const uint32_t cubeIdxStart = static_cast<uint32_t>(indices.size());
            for (const auto &f : faces) {
                const glm::vec3 nW = glm::normalize(R * f.n);
                const uint32_t base = static_cast<uint32_t>(verts.size());
                for (int k = 0; k < 4; ++k)
                    verts.push_back(makeVert(R * (f.p[k] * scl) + off, nW));
                const uint32_t fi[6] = {base, base + 1, base + 2, base, base + 2, base + 3};
                for (uint32_t i : fi)
                    indices.push_back(i);
            }
            SubMesh sm;
            sm.indexStart = cubeIdxStart;
            sm.indexCount = static_cast<uint32_t>(indices.size()) - cubeIdxStart;
            sm.vertexStart = 0;
            sm.vertexCount = static_cast<uint32_t>(verts.size());
            sm.materialSlot = 0;
            subs.push_back(sm);
            materials.push_back(cubeMat);
        }

        // Simple floor plane (DefaultLit) — avoids the fullscreen GridMaterial pass
        // which is far too heavy for a per-frame interactive preview.
        if (floorMat) {
            if (!m_cubePreviewFloorBuilt) {
                const glm::vec3 n(0.0f, 1.0f, 0.0f);
                const float half = 12.0f;
                m_cubePreviewFloorVerts.clear();
                m_cubePreviewFloorIndices.clear();
                m_cubePreviewFloorVerts.push_back(makeVert({-half, 0.0f, -half}, n));
                m_cubePreviewFloorVerts.push_back(makeVert({half, 0.0f, -half}, n));
                m_cubePreviewFloorVerts.push_back(makeVert({half, 0.0f, half}, n));
                m_cubePreviewFloorVerts.push_back(makeVert({-half, 0.0f, half}, n));
                m_cubePreviewFloorIndices = {0, 1, 2, 0, 2, 3};
                m_cubePreviewFloorBuilt = true;
            }
            const uint32_t fBase = static_cast<uint32_t>(verts.size());
            const uint32_t fIdxStart = static_cast<uint32_t>(indices.size());
            verts.insert(verts.end(), m_cubePreviewFloorVerts.begin(), m_cubePreviewFloorVerts.end());
            for (uint32_t fi : m_cubePreviewFloorIndices)
                indices.push_back(fi + fBase);
            SubMesh sm;
            sm.indexStart = fIdxStart;
            sm.indexCount = static_cast<uint32_t>(m_cubePreviewFloorIndices.size());
            sm.vertexStart = fBase;
            sm.vertexCount = static_cast<uint32_t>(m_cubePreviewFloorVerts.size());
            sm.materialSlot = 1;
            subs.push_back(sm);
            materials.push_back(floorMat);
        }

        auto candidate = std::make_unique<TimelineCubePreviewCandidate>();
        candidate->mesh.SetData(std::move(verts), std::move(indices), std::move(subs));

        const glm::vec3 target(0.0f, 0.35f, 0.0f);
        const float dist = std::max(1.5f, camDistance);
        const float cp = glm::cos(camPitch);
        const glm::vec3 dir(cp * glm::sin(camYaw), glm::sin(camPitch), cp * glm::cos(camYaw));
        const glm::vec3 camPos = target + dir * dist;
        glm::mat4 view = glm::lookAt(camPos, target, glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 proj = glm::perspective(glm::radians(35.0f), 1.0f, 100.0f, 0.05f);
        proj[1][1] *= -1.0f;

        candidate->materials = std::move(materials);
        candidate->view = view;
        candidate->projection = proj;
        candidate->camera = camPos;
        candidate->size = size;
        candidate->hash = hash;
        m_cubePreviewCandidate = std::move(candidate);
        progressed = true;
    }
    auto &candidate = *m_cubePreviewCandidate;
    const uint64_t texId = m_renderer->RenderMeshPreviewGPUImGuiCamera(
        candidate.mesh, candidate.materials, candidate.size, candidate.view, candidate.projection, candidate.camera,
        candidate.geometry, progressed, false);
    if (texId != 0) {
        m_cubePreviewTexId = texId;
        m_lastCubePreviewHash = candidate.hash;
        m_cubePreviewCandidate.reset();
    }
    return texId != 0;
}

uint64_t Infernux::RenderTimelineCubePreview(float px, float py, float pz, float rx, float ry, float rz, float sx,
                                             float sy, float sz, float camYaw, float camPitch, float camDistance,
                                             int size)
{
    if (!m_renderer || size <= 0)
        return m_cubePreviewTexId;

    auto qi = [](float f) -> long long { return static_cast<long long>(f * 1000.0f + (f >= 0.0f ? 0.5f : -0.5f)); };
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](long long v) { hash = (hash ^ static_cast<uint64_t>(v)) * 1099511628211ull; };
    mix(qi(px));
    mix(qi(py));
    mix(qi(pz));
    mix(qi(rx));
    mix(qi(ry));
    mix(qi(rz));
    mix(qi(sx));
    mix(qi(sy));
    mix(qi(sz));
    mix(qi(camYaw));
    mix(qi(camPitch));
    mix(qi(camDistance));
    mix(size);

    // The shared GPUMeshPreview recreates its display target on size/format
    // changes (e.g. another preview consumer requested a different size), which
    // invalidates every previously returned descriptor id. Never hand a stale
    // id back to the UI — it would be bound as a freed VkDescriptorSet.
    if (m_cubePreviewTexId != 0 && m_cubePreviewTexId != m_renderer->GetMeshPreviewDisplayTextureId()) {
        m_cubePreviewTexId = 0;
        m_lastCubePreviewHash = 0;
    }

    m_pendingCubePx = px;
    m_pendingCubePy = py;
    m_pendingCubePz = pz;
    m_pendingCubeRx = rx;
    m_pendingCubeRy = ry;
    m_pendingCubeRz = rz;
    m_pendingCubeSx = sx;
    m_pendingCubeSy = sy;
    m_pendingCubeSz = sz;
    m_pendingCubeCamYaw = camYaw;
    m_pendingCubeCamPitch = camPitch;
    m_pendingCubeCamDist = camDistance;
    m_pendingCubeSize = size;
    m_pendingCubePreviewHash = hash;
    m_timelineCubeDirty = m_cubePreviewTexId == 0 || hash != m_lastCubePreviewHash;
    if (!m_timelineCubeDirty)
        m_cubePreviewCandidate.reset();

    return m_cubePreviewTexId;
}

} // namespace infernux
