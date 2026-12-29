/**
 * @file InxScreenUIRenderer.cpp
 * @brief Implementation of GPU-based 2D screen-space UI renderer
 *
 * Records ImGui draw lists and uses the common UI raster layout with Vulkan
 * descriptors and push constants in the scene render graph.
 *
 * Screen Overlay encodes linear sampled colors; Camera and World UI stay
 * linear until the graph's display-encoding
 * pass.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <core/log/InxLog.h>
#include <cstring>
#include <function/renderer/gui/BuiltinUIProgram.h>
#include <function/renderer/gui/ImageFillDraw.h>
#include <function/renderer/gui/InxScreenUIRenderer.h>
#include <function/renderer/gui/InxTextGeometry.h>
#include <function/renderer/gui/InxTextLayout.h>
#include <function/renderer/gui/UIGeometryHelpers.h>
#include <function/renderer/gui/UIMaterialValues.h>
#include <function/renderer/gui/WorldUIDrawOrder.h>
#include <function/renderer/shader/DeviceShaderProgram.h>
#include <function/renderer/shader/MaterialUniformLayout.h>
#include <function/renderer/vk/RhiVulkanTypes.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/scene/GameObject.h>
#include <function/scene/SceneManager.h>
#include <function/scene/WorldUIProjection.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui_internal.h> // for ImGui::GetDrawListSharedData()
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernux
{

namespace
{
void ReleaseRetiringBuffer(rhi::Device &device, rhi::BufferHandle handle, GpuRetirementQueue *deletionQueue) noexcept
{
    if (!handle.IsValid())
        return;
    if (auto *vkDevice = dynamic_cast<vk::VulkanRhiDevice *>(&device)) {
        vkDevice->Release(handle, deletionQueue);
        return;
    }
    if (deletionQueue) {
        deletionQueue->Retire([&device, handle] { device.Release(handle); });
        return;
    }
    device.Release(handle);
}

void ReleaseRetiringPipeline(rhi::Device &device, rhi::GraphicsPipelineHandle handle,
                             GpuRetirementQueue *deletionQueue) noexcept
{
    if (!handle.IsValid())
        return;
    if (auto *vkDevice = dynamic_cast<vk::VulkanRhiDevice *>(&device)) {
        vkDevice->Release(handle, deletionQueue);
        return;
    }
    if (deletionQueue) {
        deletionQueue->Retire([&device, handle] { device.Release(handle); });
        return;
    }
    device.Release(handle);
}

constexpr uint32_t kFontTextureBinding = 0;
constexpr uint32_t kUIMaterialTextureCapacity = 12;
constexpr float kWorldUILogicalPixelsPerUnit = 100.0f;
constexpr auto kWorldUIPlacement = [](const auto &element) {
    return WorldUIElementPlacement{glm::vec3(element.localToWorld[3]), element.layerMask, element.alwaysOnTop};
};

void WorldElementBoundaryCallback(const ImDrawList *, const ImDrawCmd *)
{
}

using VertexTransform = UIVertexTransform;

float ResolveFontSize(float fontSize)
{
    return textlayout::ResolveFontSize(fontSize);
}

float ExtractHDRScale(float &r, float &g, float &b)
{
    return ExtractUIHdrScale(r, g, b);
}

ImTextureID ToImTextureID(uint64_t textureId)
{
    return MakeUIImTextureId(textureId);
}

void ResetDrawListForFrame(ImDrawList &drawList, uint32_t width, uint32_t height, bool screenBounded = true)
{
    ResetUIDrawListForFrame(drawList, width, height, screenBounded);
}

VertexTransform MakeVertexTransform(float minX, float minY, float maxX, float maxY, float rotation, bool mirrorH,
                                    bool mirrorV)
{
    return MakeUIVertexTransform(minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
}

void ApplyVertexTransform(ImDrawList &drawList, int vertexStart, const VertexTransform &transform)
{
    ApplyUIVertexTransform(drawList, vertexStart, transform);
}

bool RefreshFontTextureId(uint64_t &textureId)
{
    const ImTextureID texId = ImGui::GetIO().Fonts->TexRef.GetTexID();
    if (texId == 0) {
        return false;
    }

    textureId = static_cast<uint64_t>(texId);
    return true;
}

bool MakeClampedScissor(const ImDrawCmd &cmd, float frameWidth, float frameHeight, VkRect2D &outScissor)
{
    const float clipMinX = std::clamp(cmd.ClipRect.x, 0.0f, frameWidth);
    const float clipMinY = std::clamp(cmd.ClipRect.y, 0.0f, frameHeight);
    const float clipMaxX = std::clamp(cmd.ClipRect.z, 0.0f, frameWidth);
    const float clipMaxY = std::clamp(cmd.ClipRect.w, 0.0f, frameHeight);
    if (clipMaxX <= clipMinX || clipMaxY <= clipMinY) {
        return false;
    }

    outScissor.offset.x = static_cast<int32_t>(clipMinX);
    outScissor.offset.y = static_cast<int32_t>(clipMinY);
    outScissor.extent.width = static_cast<uint32_t>(clipMaxX - clipMinX);
    outScissor.extent.height = static_cast<uint32_t>(clipMaxY - clipMinY);
    return true;
}

constexpr auto kUIRootStages = rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment;
constexpr auto kUIIndexFormat = sizeof(ImDrawIdx) == 2 ? rhi::IndexFormat::Uint16 : rhi::IndexFormat::Uint32;

} // namespace

struct InxScreenUIRenderer::UIMaterialDescriptor
{
    rhi::BindGroupHandle group;
    rhi::BufferHandle uniform;
    std::vector<rhi::MaterialTextureResolution> textures;
    std::vector<std::pair<std::string, uint64_t>> textureVersions;
    ShaderProgramKey program;
    uint64_t generation = 0;
    uint64_t validatedRender = 0;
    bool retired = false;
};

struct InxScreenUIRenderer::CommandPacket::Data
{
    struct List
    {
        bool used = false;
        bool hasVertexOffsets = false;
        std::vector<ImDrawVert> vertices;
        std::vector<ImDrawIdx> indices;
        std::vector<ImDrawCmd> commands;
        std::vector<UIShaderMaterialBinding> bindings;
        std::vector<InxScreenUIRenderer::CommandBindingEvent> bindingEvents;
        std::vector<HDRColorRange> hdr;
    };
    std::array<List, 3> lists;
    std::vector<WorldElementSpan> worlds;
    std::vector<ScreenElementSpan> screens;
    TexturePublications textures;
};

// Completed UI snapshots own their upload storage while their GPU draws can
// still read it. Returned pairs are available only after submission retirement.
class InxScreenUIRenderer::SnapshotBufferPool
{
  public:
    SnapshotBufferPool(rhi::Device &device, size_t pairsPerList)
        : m_device(device), m_pairsPerList(std::max<size_t>(pairsPerList, 1))
    {
        for (auto &list : m_available)
            list.reserve(m_pairsPerList);
    }

    ~SnapshotBufferPool()
    {
        for (const auto &list : m_available)
            for (const auto &pair : list)
                Release(pair);
    }

    ListBuffers Take(int index, uint64_t vertexBytes, uint64_t indexBytes)
    {
        auto &list = m_available[index];
        const auto found = std::find_if(list.begin(), list.end(), [&](const ListBuffers &pair) {
            return pair.vertexBufferSize >= vertexBytes && pair.indexBufferSize >= indexBytes;
        });
        if (found == list.end())
            return {};
        const auto pair = *found;
        list.erase(found);
        return pair;
    }

    void Recycle(int index, ListBuffers pair)
    {
        if (!pair.vertexBuffer.IsValid() || !pair.indexBuffer.IsValid()) {
            Release(pair);
            return;
        }
        auto &list = m_available[index];
        if (list.size() == m_pairsPerList) {
            Release(list.front());
            list.erase(list.begin());
        }
        pair.uploadedRevision = 0;
        pair.pendingPoseStart = pair.pendingPoseEnd = 0;
        list.push_back(pair);
    }

  private:
    void Release(const ListBuffers &pair)
    {
        if (pair.vertexBuffer.IsValid())
            m_device.Release(pair.vertexBuffer);
        if (pair.indexBuffer.IsValid())
            m_device.Release(pair.indexBuffer);
    }

    rhi::Device &m_device;
    size_t m_pairsPerList;
    std::array<std::vector<ListBuffers>, 3> m_available;
};

// A retained UI publication owns its values and upload buffers. Scoped
// selection shares the native draw path with the editor's live data.
struct InxScreenUIRenderer::CompletedSnapshot::Data
{
    InxScreenUIRenderer::TexturePublications textures;
    InxScreenUIRenderer *renderer = nullptr;
    std::array<ImDrawList *, 3> lists{};
    std::array<std::vector<UIShaderMaterialBinding>, 3> bindings;
    std::array<std::vector<size_t>, 3> pipelineCommands;
    std::array<std::vector<InxScreenUIRenderer::HDRColorRange>, 3> hdr;
    std::vector<InxScreenUIRenderer::WorldElementSpan> worlds;
    std::vector<InxScreenUIRenderer::ScreenElementSpan> screens;
    bool selective = false;
    bool enabled = true;
    bool empty = false;
    bool commandCacheValid = false;
    uint32_t width = 0, height = 0;
    std::array<uint64_t, 3> revisions{1, 1, 1};
    std::array<uint64_t, 3> prepared{};
    std::array<std::vector<InxScreenUIRenderer::GPUVertex>, 2> screenVertices;
    std::array<std::vector<ImVec2>, 2> screenLocalPositions;
    std::vector<InxScreenUIRenderer::WorldGPUVertex> worldVertices;
    std::array<InxScreenUIRenderer::ListBuffers, 3> geometry{};
    std::unordered_map<std::string, InxScreenUIRenderer::ResolvedMaterialProgram> programs;
    std::unordered_map<std::string, std::shared_ptr<InxScreenUIRenderer::UIMaterialDescriptor>> descriptors;
    std::unordered_set<ShaderProgramKey, ShaderProgramKeyHash> ownedPrograms;
    std::unordered_map<std::string, std::array<InxScreenUIRenderer::RejectedMaterial, 2>> rejected;
    std::unordered_map<uint64_t, std::shared_ptr<rhi::RenderTexture>> renderTextures;
    std::unordered_map<rhi::RenderTexture *, std::shared_ptr<const rhi::RenderTextureGeneration>> generations;
    std::function<void(Data &)> retire;

    ~Data()
    {
        auto release = std::move(retire);
        if (release)
            release(*this);
        for (auto *list : lists)
            IM_DELETE(list);
    }
};

InxScreenUIRenderer::CompletedSnapshot::CompletedSnapshot(std::shared_ptr<const RenderWorldFrame> world)
    : CompletedUISnapshot(std::move(world)), m_data(std::make_unique<Data>())
{
}
InxScreenUIRenderer::CompletedSnapshot::~CompletedSnapshot() = default;

class InxScreenUIRenderer::SnapshotScope
{
  public:
    SnapshotScope(InxScreenUIRenderer &renderer, const Snapshot &snapshot) : m_renderer(renderer), m_owner(snapshot)
    {
        if (!snapshot)
            return;
        m_data = static_cast<const CompletedSnapshot &>(*snapshot).m_data.get();
        if (m_data->renderer != &renderer || renderer.m_selectedSnapshot)
            throw std::logic_error("Completed UI snapshot belongs to a retired renderer or a nested consumer");
        Swap();
        renderer.m_selectedSnapshot = m_data;
    }
    ~SnapshotScope()
    {
        if (m_data) {
            m_renderer.m_selectedSnapshot = nullptr;
            Swap();
        }
    }
    SnapshotScope(const SnapshotScope &) = delete;
    SnapshotScope &operator=(const SnapshotScope &) = delete;

  private:
    void Swap() noexcept
    {
        using std::swap;
        swap(m_renderer.m_cameraDrawList, m_data->lists[0]);
        swap(m_renderer.m_overlayDrawList, m_data->lists[1]);
        swap(m_renderer.m_worldDrawList, m_data->lists[2]);
        swap(m_renderer.m_commandBindings, m_data->bindings);
        swap(m_renderer.m_texturePublications, m_data->textures);
        swap(m_renderer.m_cameraHDRRanges, m_data->hdr[0]);
        swap(m_renderer.m_overlayHDRRanges, m_data->hdr[1]);
        swap(m_renderer.m_worldHDRRanges, m_data->hdr[2]);
        swap(m_renderer.m_worldElementSpans, m_data->worlds);
        swap(m_renderer.m_screenElementSpans, m_data->screens);
        swap(m_renderer.m_hasSelectiveWorldOcclusion, m_data->selective);
        swap(m_renderer.m_enabled, m_data->enabled);
        swap(m_renderer.m_cachedWidth, m_data->width);
        swap(m_renderer.m_cachedHeight, m_data->height);
        swap(m_renderer.m_commandCacheValid, m_data->commandCacheValid);
        swap(m_renderer.m_geometryRevision, m_data->revisions);
        swap(m_renderer.m_preparedRevision, m_data->prepared);
        swap(m_renderer.m_screenVertices, m_data->screenVertices);
        swap(m_renderer.m_screenLocalPositions, m_data->screenLocalPositions);
        swap(m_renderer.m_worldVertices, m_data->worldVertices);
        swap(m_renderer.m_resolvedMaterialPrograms, m_data->programs);
        swap(m_renderer.m_materialDescriptors, m_data->descriptors);
        swap(m_renderer.m_ownedMaterialPrograms, m_data->ownedPrograms);
        swap(m_renderer.m_rejectedMaterialGenerations, m_data->rejected);
    }
    InxScreenUIRenderer &m_renderer;
    Snapshot m_owner;
    CompletedSnapshot::Data *m_data = nullptr;
};

InxScreenUIRenderer::Snapshot InxScreenUIRenderer::CaptureCompletedWorld(std::shared_ptr<const RenderWorldFrame> world)
{
    auto snapshot = CaptureWorldCommands(std::move(world));
    return snapshot && PrepareSnapshot(snapshot) ? snapshot : Snapshot{};
}

InxScreenUIRenderer::Snapshot InxScreenUIRenderer::CaptureWorldCommands(std::shared_ptr<const RenderWorldFrame> world)
{
    if (!world || !m_initialized || m_recordingPacket || m_worldElementStart >= 0 || m_selectedSnapshot)
        throw std::logic_error("Completed UI capture requires a sealed native command submission");
    if (SceneManager::Instance().CurrentWorld().id != world->WorldId())
        throw std::logic_error("Completed UI capture requires its actual World execution owner");
    if (!m_deletionQueue)
        throw std::logic_error("Completed UI capture requires existing GPU resource owners");
    if (m_fontTexturePublisher)
        m_fontTexturePublisher();
    auto snapshot = std::make_shared<CompletedSnapshot>(std::move(world));
    auto &data = *snapshot->m_data;
    data.renderer = this;
    data.retire = [this](auto &resources) { RetireCompletedSnapshot(resources); };
    data.width = m_cachedWidth;
    data.height = m_cachedHeight;
    data.enabled = m_enabled;
    data.selective = m_hasSelectiveWorldOcclusion;
    data.bindings = m_commandBindings;
    // Keep draw order and per-command constants intact. A sealed list only
    // needs to prepare a material once, including the built-in pipeline.
    for (size_t index = 0; index < data.bindings.size(); ++index) {
        const auto &list = data.bindings[index];
        std::unordered_map<std::string_view, size_t> first;
        bool hasBuiltin = false;
        for (size_t i = 0; i < list.size(); ++i) {
            const auto &binding = list[i];
            if (binding.materialGuid.empty()) {
                if (hasBuiltin)
                    continue;
                hasBuiltin = true;
            } else {
                const auto [it, inserted] = first.try_emplace(binding.materialGuid, i);
                if (inserted) {
                    SceneManager::Instance().ObservePresentationAsset(binding.materialGuid);
                } else {
                    // Preserve conflicting generations and invalid bindings for validation.
                    const auto &prior = list[it->second];
                    if (prior.generation == binding.generation && prior.pipelineKey == binding.pipelineKey)
                        continue;
                }
            }
            data.pipelineCommands[index].push_back(i);
        }
    }
    data.textures = m_texturePublications;
    data.hdr = {m_cameraHDRRanges, m_overlayHDRRanges, m_worldHDRRanges};
    data.worlds = m_worldElementSpans;
    data.screens = m_screenElementSpans;
    for (int index = 0; index < 3; ++index) {
        const auto list = index == 0 ? ScreenUIList::Camera : index == 1 ? ScreenUIList::Overlay : ScreenUIList::World;
        const auto *drawList = GetDrawList(list);
        if (drawList->IdxBuffer.empty())
            continue;
        data.lists[index] = drawList->CloneOutput();
        for (auto &command : data.lists[index]->CmdBuffer) {
            command.TexRef = ImTextureRef(command.GetTexID());
            const auto retained = data.textures.find(static_cast<uint64_t>(command.GetTexID()));
            if (command.ElemCount && !command.UserCallback && retained != data.textures.end()) {
                const auto &publication = retained->second;
                if (!publication->allocation || !publication->allocation->IsAlive())
                    return {}; // Producer teardown invalidated this old CPU packet.
                if (publication->renderTexture) {
                    data.generations.try_emplace(publication->renderTexture.get(),
                                                 publication->renderTextureGeneration);
                    data.renderTextures.emplace(publication->textureId, publication->renderTexture);
                }
            }
        }
    }
    for (auto &span : data.worlds) {
        ResolveWorldPose(span);
        span.transform = {}; // Completed consumers have no ECS lookup capability.
    }
    for (auto &span : data.screens) {
        ResolveScreenPose(span);
        span.transform = {};
    }

    if (m_completedSnapshots.size() >= 16) {
        m_completedSnapshots.erase(std::remove_if(m_completedSnapshots.begin(), m_completedSnapshots.end(),
                                                  [](const auto &weak) { return weak.expired(); }),
                                   m_completedSnapshots.end());
    }
    m_completedSnapshots.push_back(snapshot);
    return snapshot;
}

InxScreenUIRenderer::Snapshot
InxScreenUIRenderer::CaptureEmptyWorldCommands(std::shared_ptr<const RenderWorldFrame> world, uint32_t width,
                                               uint32_t height)
{
    if (!world || !m_initialized || m_recordingPacket || m_worldElementStart >= 0 || m_selectedSnapshot)
        throw std::logic_error("Completed UI capture requires a sealed native command submission");
    if (SceneManager::Instance().CurrentWorld().id != world->WorldId())
        throw std::logic_error("Completed UI capture requires its actual World execution owner");
    if (!m_deletionQueue)
        throw std::logic_error("Completed UI capture requires existing GPU resource owners");
    auto snapshot = std::make_shared<CompletedSnapshot>(std::move(world));
    auto &data = *snapshot->m_data;
    data.renderer = this;
    data.retire = [this](auto &resources) { RetireCompletedSnapshot(resources); };
    data.width = width;
    data.height = height;
    data.enabled = m_enabled;
    data.empty = true;
    for (auto &bindings : data.bindings)
        bindings.push_back({});

    if (m_completedSnapshots.size() >= 16) {
        m_completedSnapshots.erase(std::remove_if(m_completedSnapshots.begin(), m_completedSnapshots.end(),
                                                  [](const auto &weak) { return weak.expired(); }),
                                   m_completedSnapshots.end());
    }
    m_completedSnapshots.push_back(snapshot);
    return snapshot;
}

bool InxScreenUIRenderer::PrepareSnapshot(const Snapshot &snapshot)
{
    if (!snapshot || static_cast<const CompletedSnapshot &>(*snapshot).m_data->renderer != this || m_selectedSnapshot)
        throw std::logic_error("UI preparation requires its actual retained renderer owner");
    auto &data = *static_cast<const CompletedSnapshot &>(*snapshot).m_data;
    if (data.empty)
        return true;
    ++m_materialRenderSerial;
    // Resolve each selected material against the renderer's persistent program
    // and immutable descriptor caches while source assets still belong to F,
    // then retain independent shared leases inside this snapshot publication.
    for (size_t index = 0; index < data.bindings.size(); ++index) {
        const auto domain = index == 2 ? ShaderProgramDomain::WorldUI : ShaderProgramDomain::ScreenUI;
        const size_t domainIndex = index == 2 ? 1 : 0;
        for (const size_t command : data.pipelineCommands[index]) {
            const auto &binding = data.bindings[index][command];
            if (binding.materialGuid.empty())
                continue;
            const auto snapRejected = data.rejected.find(binding.materialGuid);
            if (snapRejected != data.rejected.end() &&
                snapRejected->second[domainIndex].generation == binding.generation)
                continue;
            const auto liveRejected = m_rejectedMaterialGenerations.find(binding.materialGuid);
            if (liveRejected != m_rejectedMaterialGenerations.end()) {
                const auto &failure = liveRejected->second[domainIndex];
                if (failure.generation == binding.generation &&
                    (failure.textureGuid.empty() || !m_materialTextureGenerationResolver ||
                     m_materialTextureGenerationResolver(failure.textureGuid) == failure.textureGeneration)) {
                    data.rejected[binding.materialGuid][domainIndex] = failure;
                    continue;
                }
            }
            try {
                const auto alreadySealed = data.programs.find(binding.materialGuid);
                if (alreadySealed != data.programs.end()) {
                    if (alreadySealed->second.generation != binding.generation ||
                        (alreadySealed->second.artifact && alreadySealed->second.artifact->domain != domain))
                        throw UIShaderMaterialError(
                            "Completed UI snapshot contains conflicting material generations or domains");
                    continue;
                }

                auto found = m_resolvedMaterialPrograms.find(binding.materialGuid);
                if (found != m_resolvedMaterialPrograms.end() && found->second.generation != binding.generation) {
                    RetireMaterialDescriptor(binding.materialGuid);
                    const ShaderProgramKey previousKey =
                        found->second.artifact ? found->second.artifact->key : ShaderProgramKey{};
                    m_resolvedMaterialPrograms.erase(found);
                    const bool stillReferenced = std::any_of(
                        m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(), [&](const auto &entry) {
                            return entry.second.artifact && entry.second.artifact->key == previousKey;
                        });
                    if (previousKey.IsValid() && !stillReferenced)
                        RetireMaterialPipelineVariants(previousKey);
                    found = m_resolvedMaterialPrograms.end();
                }
                if (found != m_resolvedMaterialPrograms.end() && m_materialIdentityValidator &&
                    found->second.validatedRender != m_materialRenderSerial) {
                    if (!m_materialIdentityValidator(binding.materialGuid, binding.generation)) {
                        RetireMaterialDescriptor(binding.materialGuid);
                        const ShaderProgramKey staleKey =
                            found->second.artifact ? found->second.artifact->key : ShaderProgramKey{};
                        m_resolvedMaterialPrograms.erase(found);
                        const bool stillReferenced =
                            std::any_of(m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(),
                                        [&](const auto &entry) {
                                            return entry.second.artifact && entry.second.artifact->key == staleKey;
                                        });
                        if (staleKey.IsValid() && !stillReferenced)
                            RetireMaterialPipelineVariants(staleKey);
                        throw UIShaderMaterialError(
                            "UI material GUID is missing or its retained generation is stale: " + binding.materialGuid);
                    }
                    found->second.validatedRender = m_materialRenderSerial;
                }
                if (found == m_resolvedMaterialPrograms.end()) {
                    auto artifact = m_materialProgramResolver(binding.materialGuid, binding.generation, domain);
                    if (artifact &&
                        (!artifact->IsValid() || artifact->domain != domain || artifact->usesBindlessTextureABI))
                        throw UIShaderMaterialError("Completed UI material has an incompatible shader artifact");
                    found = m_resolvedMaterialPrograms
                                .emplace(binding.materialGuid,
                                         ResolvedMaterialProgram{binding.generation, m_materialRenderSerial,
                                                                 std::move(artifact)})
                                .first;
                    if (found->second.artifact && m_ownedMaterialPrograms.insert(found->second.artifact->key).second &&
                        m_materialProgramAcquire) {
                        try {
                            m_materialProgramAcquire(found->second.artifact->key);
                        } catch (...) {
                            m_ownedMaterialPrograms.erase(found->second.artifact->key);
                            throw;
                        }
                    }
                } else if (found->second.artifact &&
                           (!found->second.artifact->IsValid() || found->second.artifact->domain != domain ||
                            found->second.artifact->usesBindlessTextureABI)) {
                    throw UIShaderMaterialError("Completed UI material has an incompatible shader artifact");
                }

                if (found->second.artifact && !found->second.artifact->properties.empty()) {
                    if (!GetMaterialDescriptor(binding, *found->second.artifact).IsValid())
                        return false; // Retain commands while this exact snapshot awaits its texture.
                    data.descriptors[binding.materialGuid] = m_materialDescriptors.at(binding.materialGuid);
                }
                data.programs.emplace(binding.materialGuid, found->second);
                if (found->second.artifact && data.ownedPrograms.insert(found->second.artifact->key).second &&
                    m_materialProgramAcquire) {
                    try {
                        m_materialProgramAcquire(found->second.artifact->key);
                    } catch (...) {
                        data.ownedPrograms.erase(found->second.artifact->key);
                        throw;
                    }
                }
            } catch (const UIShaderMaterialError &error) {
                const RejectedMaterial failure{binding.generation, error.textureGuid, error.textureGeneration};
                m_rejectedMaterialGenerations[binding.materialGuid][domainIndex] = failure;
                data.rejected[binding.materialGuid][domainIndex] = failure;
                INXLOG_ERROR(error.what(), ". This completed UI draw is disabled until a new World publication.");
            }
        }
    }
    return true;
}

void InxScreenUIRenderer::WarmMaterials(const std::vector<UIShaderMaterialBinding> &screenMaterials,
                                        const std::vector<UIShaderMaterialBinding> &worldMaterials)
{
    if (!m_initialized)
        return;
    if (m_fontTexturePublisher)
        m_fontTexturePublisher();
    ++m_materialRenderSerial;
    const auto screenTarget = DefaultTarget(false);
    const auto worldTarget = DefaultTarget(true);
    const auto warmOne = [&](const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                             const rhi::GraphicsRenderingSignature &target, bool bothDepthModes) {
        if (binding.materialGuid.empty())
            return;
        if (m_materialIdentityValidator && !m_materialIdentityValidator(binding.materialGuid, binding.generation))
            return;
        try {
            (void)GetMaterialPipeline(binding, domain, &target, false, false);
            if (bothDepthModes)
                (void)GetMaterialPipeline(binding, domain, &target, true, false);
            const auto found = m_resolvedMaterialPrograms.find(binding.materialGuid);
            if (found != m_resolvedMaterialPrograms.end() && found->second.artifact &&
                !found->second.artifact->properties.empty()) {
                (void)GetMaterialDescriptor(binding, *found->second.artifact);
            }
        } catch (const UIShaderMaterialError &) {
        }
    };
    for (const auto &binding : screenMaterials)
        warmOne(binding, ShaderProgramDomain::ScreenUI, screenTarget, false);
    for (const auto &binding : worldMaterials)
        warmOne(binding, ShaderProgramDomain::WorldUI, worldTarget, true);
}

void InxScreenUIRenderer::SetAuthoringScreenMaterials(const std::vector<UIShaderMaterialBinding> &materials)
{
    m_authoringScreenMaterials = materials;
    m_preparedAuthoringScreenTargets.clear();
    ++m_materialBindingsRevision;
}

bool InxScreenUIRenderer::PrepareScreenPipelines(ScreenUIList list, const rhi::GraphicsRenderingSignature &target,
                                                 const Snapshot &snapshot, bool includeAuthoring, bool preparesDraw)
{
    const auto prepare = [&](const UIShaderMaterialBinding &binding) {
        return PrepareMaterialPipeline(binding, ShaderProgramDomain::ScreenUI, target, false);
    };
    if (includeAuthoring && std::find(m_preparedAuthoringScreenTargets.begin(), m_preparedAuthoringScreenTargets.end(),
                                      target) == m_preparedAuthoringScreenTargets.end()) {
        bool ready = true;
        for (const auto &binding : m_authoringScreenMaterials) {
            if (!m_materialIdentityValidator || m_materialIdentityValidator(binding.materialGuid, binding.generation))
                ready &= prepare(binding);
        }
        if (ready)
            m_preparedAuthoringScreenTargets.push_back(target);
    }
    if (!preparesDraw)
        return true;
    if (!snapshot && m_fontTexturePublisher)
        m_fontTexturePublisher();
    SnapshotScope selected(*this, snapshot);
    bool ready = true;
    const auto index = ListIndex(list);
    const auto &bindings = m_commandBindings[index];
    if (m_selectedSnapshot) {
        for (const size_t command : m_selectedSnapshot->pipelineCommands[index])
            ready &= prepare(bindings[command]);
    } else {
        for (const auto &binding : bindings)
            ready &= prepare(binding);
    }
    return ready;
}

bool InxScreenUIRenderer::PrepareMaterialPipeline(const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                                                  const rhi::GraphicsRenderingSignature &target, bool alwaysOnTop)
{
    const size_t domainIndex = domain == ShaderProgramDomain::ScreenUI ? 0 : 1;
    const auto rejected = m_rejectedMaterialGenerations.find(binding.materialGuid);
    if (rejected != m_rejectedMaterialGenerations.end()) {
        const auto &failure = rejected->second[domainIndex];
        if (failure.generation == binding.generation &&
            (m_selectedSnapshot || failure.textureGuid.empty() ||
             m_materialTextureGenerationResolver(failure.textureGuid) == failure.textureGeneration))
            return true;
    }
    try {
        return GetMaterialPipeline(binding, domain, &target, alwaysOnTop, true).IsValid();
    } catch (const UIShaderMaterialError &error) {
        if (binding.materialGuid.empty())
            throw;
        m_rejectedMaterialGenerations[binding.materialGuid][domainIndex] = {binding.generation, error.textureGuid,
                                                                            error.textureGeneration};
        INXLOG_ERROR(error.what(), ". This UI shader could not be prepared.");
        return true;
    }
}

void InxScreenUIRenderer::AdoptCompletedSnapshots(InxScreenUIRenderer &previous)
{
    if (m_rhiDevice != previous.m_rhiDevice || m_frameBuffers.size() != previous.m_frameBuffers.size() ||
        m_selectedSnapshot || previous.m_selectedSnapshot)
        throw std::logic_error("UI snapshot adoption requires the same existing device and frame slots");
    for (const auto &weak : previous.m_completedSnapshots) {
        if (const auto snapshot = weak.lock()) {
            auto &data = *snapshot->m_data;
            data.renderer = this;
            data.retire = [this](auto &resources) { RetireCompletedSnapshot(resources); };
            m_completedSnapshots.push_back(snapshot);
        }
    }
    previous.m_completedSnapshots.clear();
}

void InxScreenUIRenderer::RetireCompletedSnapshot(CompletedSnapshot::Data &data)
{
    // Destruction is tied to the renderer's submission retirement serial.
    // Destroy() drains this registry before device/descriptor-manager teardown;
    // retained CPU values can then outlive the original native renderer.
    auto geometry = std::exchange(data.geometry, {});
    for (auto &[guid, descriptor] : data.descriptors)
        RetireMaterialResources(std::move(descriptor));
    data.descriptors.clear();
    for (const auto &key : data.ownedPrograms)
        m_materialProgramRelease(key);
    data.ownedPrograms.clear();
    data.programs.clear();
    auto generations = std::move(data.generations);
    auto publications = std::move(data.textures);
    auto textures = std::move(data.renderTextures);
    const bool hasGeometry = std::any_of(geometry.begin(), geometry.end(), [](const ListBuffers &pair) {
        return pair.vertexBuffer.IsValid() || pair.indexBuffer.IsValid();
    });
    if (hasGeometry || !generations.empty() || !textures.empty() || !publications.empty()) {
        m_deletionQueue->Retire([pool = std::weak_ptr<SnapshotBufferPool>(m_snapshotBufferPool), device = m_rhiDevice,
                                 geometry, generations = std::move(generations), textures = std::move(textures),
                                 publications = std::move(publications)] {
            if (const auto available = pool.lock()) {
                for (int index = 0; index < 3; ++index)
                    available->Recycle(index, geometry[index]);
            } else {
                for (const auto &pair : geometry) {
                    if (pair.vertexBuffer.IsValid())
                        device->Release(pair.vertexBuffer);
                    if (pair.indexBuffer.IsValid())
                        device->Release(pair.indexBuffer);
                }
            }
        });
    }
    data.renderer = nullptr;
    data.retire = {};
}

InxScreenUIRenderer::CommandPacket::CommandPacket() : m_data(std::make_unique<Data>())
{
}
InxScreenUIRenderer::CommandPacket::~CommandPacket() = default;

std::array<uint64_t, 3> InxScreenUIRenderer::GetCommandPacketEpoch() const
{
    return {textlayout::FontCacheGeneration(), static_cast<uint64_t>(ImGui::GetIO().Fonts->TexRef.GetTexID()),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ImGui::GetFont()))};
}

void InxScreenUIRenderer::SetMaterialBinding(ScreenUIList list, const std::string &materialGuid, uint64_t generation,
                                             const std::string &pipelineKey)
{
    SetMaterialBinding(list, materialGuid, generation, pipelineKey, std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f}, false,
                       0.0f);
}

void InxScreenUIRenderer::SetMaterialBinding(ScreenUIList list, const std::string &materialGuid, uint64_t generation,
                                             const std::string &pipelineKey, const std::array<float, 4> &baseColor,
                                             bool alphaClipEnabled, float alphaClipThreshold)
{
    if (!m_recordingPacket)
        throw std::logic_error("UI material binding requires an active command packet");
    const bool clearBinding = materialGuid.empty() && generation == 0 && pipelineKey.empty();
    if (!clearBinding && (materialGuid.empty() || generation == 0 || pipelineKey.empty()))
        throw std::invalid_argument("UI material binding requires GUID, generation, and pipeline key");
    const int index = ListIndex(list);
    auto *drawList = GetDrawList(list);
    if (!drawList)
        throw std::logic_error("UI material binding list is not initialized");
    if (drawList->CmdBuffer.empty())
        drawList->AddDrawCmd();
    if (drawList->CmdBuffer.back().ElemCount != 0)
        drawList->AddDrawCmd();
    const int commandIndex = drawList->CmdBuffer.Size - 1;
    auto &events = m_recordingPacket->m_data->lists[index].bindingEvents;
    UIShaderMaterialBinding binding{};
    binding.materialGuid = materialGuid;
    binding.generation = generation;
    binding.pipelineKey = pipelineKey;
    binding.baseColor = baseColor;
    binding.alphaClipEnabled = alphaClipEnabled;
    binding.alphaClipThreshold = std::clamp(alphaClipThreshold, 0.0f, 1.0f);
    if (!events.empty() && events.back().commandIndex == commandIndex && events.back().binding == binding)
        return;
    events.push_back({commandIndex, binding});
}

const std::vector<UIShaderMaterialBinding> &InxScreenUIRenderer::GetCommandBindings(ScreenUIList list) const
{
    return m_commandBindings[ListIndex(list)];
}

void InxScreenUIRenderer::BeginCommandPacket()
{
    if (!m_initialized || m_recordingPacket || m_worldElementStart >= 0)
        throw std::logic_error("UI packet capture requires an initialized renderer outside another element");
    m_packetGlyphsIncomplete = false;
    m_recordingPacket = std::make_shared<CommandPacket>();
}

void InxScreenUIRenderer::AbortCommandPacket()
{
    m_commandCacheValid = false;
    m_packetGlyphsIncomplete = false;
    m_recordingPacket.reset();
    m_worldElementStart = -1;
    m_pendingWorldElement = {};
}

std::shared_ptr<InxScreenUIRenderer::CommandPacket> InxScreenUIRenderer::EndCommandPacket()
{
    if (!m_recordingPacket || m_worldElementStart >= 0)
        throw std::logic_error("UI packet capture must close all world elements before publication");
    for (size_t index = 0; index < 3; ++index) {
        auto &output = m_recordingPacket->m_data->lists[index];
        if (!output.used)
            continue;
        const auto &source = *m_packetDrawLists[index];
        output.vertices.assign(source.VtxBuffer.begin(), source.VtxBuffer.end());
        output.indices.assign(source.IdxBuffer.begin(), source.IdxBuffer.end());
        output.commands.assign(source.CmdBuffer.begin(), source.CmdBuffer.end());
        while (!output.commands.empty() && !output.commands.back().ElemCount && !output.commands.back().UserCallback)
            output.commands.pop_back();
        // Publish a newly created atlas immediately so its descriptor and
        // allocation lease exist when sealing this packet; incremental pixel
        // updates to an already-published atlas batch once at frame capture.
        for (auto &command : output.commands) {
            const auto *texture = command.TexRef._TexData;
            if (m_fontTexturePublisher && texture &&
                (texture->Status == ImTextureStatus_WantCreate || texture->GetTexID() == 0))
                m_fontTexturePublisher();
            const auto textureId = command.TexRef.GetTexID();
            if (texture && textureId == 0 && command.ElemCount != 0)
                throw std::logic_error("UI command packet atlas texture was not published before sealing");
            command.TexRef = ImTextureRef(textureId);
            if (command.ElemCount && !command.UserCallback)
                RetainTexturePublication(static_cast<uint64_t>(textureId));
            output.hasVertexOffsets |= command.VtxOffset != 0;
        }
        output.bindings.assign(output.commands.size(), {});
        for (const auto &event : output.bindingEvents) {
            if (event.commandIndex >= 0 && static_cast<size_t>(event.commandIndex) < output.bindings.size())
                output.bindings[static_cast<size_t>(event.commandIndex)] = event.binding;
        }
        ++m_geometryStats[index].packetCaptures;
    }
    return std::exchange(m_recordingPacket, {});
}

void InxScreenUIRenderer::AppendCommandPackets(const std::vector<std::shared_ptr<CommandPacket>> &packets,
                                               const std::vector<float> &opacities)
{
    if (!m_initialized || m_recordingPacket || m_worldElementStart >= 0)
        throw std::logic_error("UI packets require an initialized renderer outside element capture");
    if (!opacities.empty() && opacities.size() != packets.size())
        throw std::invalid_argument("UI packet opacities must match the packet count");
    ++m_materialBindingsRevision;
    for (size_t packetIndex = 0; packetIndex < packets.size(); ++packetIndex) {
        const auto &packet = packets[packetIndex];
        if (!packet)
            throw std::invalid_argument("UI command packets must not be null");
        const float opacity = opacities.empty() ? 1.0f : opacities[packetIndex];
        if (opacity <= 0.0f)
            continue;
        for (const auto &[textureId, publication] : packet->m_data->textures)
            m_texturePublications.emplace(textureId, publication);
        for (int index = 0; index < 3; ++index) {
            const auto &source = packet->m_data->lists[index];
            if (source.vertices.empty())
                continue;
            const auto list =
                index == 0 ? ScreenUIList::Camera : (index == 1 ? ScreenUIList::Overlay : ScreenUIList::World);
            auto &destination = *GetDrawList(list);
            const int vertexStart = destination.VtxBuffer.Size;
            const int indexStart = destination.IdxBuffer.Size;
            // Keep small adjacent packets in the same 16-bit vertex bucket,
            // so retaining elements does not turn one texture batch into N draws.
            const uint64_t indexLimit = uint64_t{1} << (sizeof(ImDrawIdx) * 8);
            const bool sameBucket =
                !source.hasVertexOffsets && source.vertices.size() + destination._VtxCurrentIdx < indexLimit;
            const unsigned int bias = sameBucket ? destination._VtxCurrentIdx : 0;
            const unsigned int base = sameBucket ? destination._CmdHeader.VtxOffset : vertexStart;
            destination.VtxBuffer.resize(vertexStart + static_cast<int>(source.vertices.size()));
            std::memcpy(destination.VtxBuffer.Data + vertexStart, source.vertices.data(),
                        source.vertices.size() * sizeof(ImDrawVert));
            if (opacity < 1.0f) {
                for (auto *vertex = destination.VtxBuffer.Data + vertexStart; vertex != destination.VtxBuffer.end();
                     ++vertex) {
                    const auto alpha =
                        static_cast<ImU32>(((vertex->col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT) * opacity + 0.5f);
                    vertex->col = (vertex->col & ~IM_COL32_A_MASK) | (alpha << IM_COL32_A_SHIFT);
                }
            }
            destination.IdxBuffer.resize(indexStart + static_cast<int>(source.indices.size()));
            for (size_t i = 0; i < source.indices.size(); ++i)
                destination.IdxBuffer.Data[indexStart + i] = static_cast<ImDrawIdx>(source.indices[i] + bias);
            if (!destination.CmdBuffer.empty() && !destination.CmdBuffer.back().ElemCount &&
                !destination.CmdBuffer.back().UserCallback) {
                destination.CmdBuffer.pop_back();
                if (m_commandBindings[index].size() > static_cast<size_t>(destination.CmdBuffer.Size))
                    m_commandBindings[index].pop_back();
            }
            const int commandStart = destination.CmdBuffer.Size;
            unsigned int lastBase = base;
            for (size_t sourceIndex = 0; sourceIndex < source.commands.size(); ++sourceIndex) {
                auto command = source.commands[sourceIndex];
                const auto sourceBinding =
                    sourceIndex < source.bindings.size() ? source.bindings[sourceIndex] : UIShaderMaterialBinding{};
                command.IdxOffset += indexStart;
                command.VtxOffset += base;
                lastBase = command.VtxOffset;
                if (index != 2 && !destination.CmdBuffer.empty()) {
                    auto &previous = destination.CmdBuffer.back();
                    const auto previousBinding =
                        m_commandBindings[index].size() > static_cast<size_t>(destination.CmdBuffer.Size - 1)
                            ? m_commandBindings[index][static_cast<size_t>(destination.CmdBuffer.Size - 1)]
                            : UIShaderMaterialBinding{};
                    if (!previous.UserCallback && !command.UserCallback &&
                        previous.IdxOffset + previous.ElemCount == command.IdxOffset &&
                        previous.VtxOffset == command.VtxOffset && previous.GetTexID() == command.GetTexID() &&
                        std::memcmp(&previous.ClipRect, &command.ClipRect, sizeof(ImVec4)) == 0 &&
                        previousBinding == sourceBinding) {
                        previous.ElemCount += command.ElemCount;
                        continue;
                    }
                }
                destination.CmdBuffer.push_back(command);
                m_commandBindings[index].push_back(sourceBinding);
            }
            for (auto range : source.hdr) {
                range.vertexStart += vertexStart;
                range.vertexEnd += vertexStart;
                GetHDRRanges(list).push_back(range);
            }
            if (index == 2) {
                for (auto span : packet->m_data->worlds) {
                    ResolveWorldPose(span);
                    span.vertexStart += vertexStart;
                    span.vertexEnd += vertexStart;
                    span.commandStart += commandStart;
                    span.commandEnd += commandStart;
                    m_hasSelectiveWorldOcclusion |= span.ignoredOccluderId != 0 && !span.alwaysOnTop;
                    m_worldElementSpans.push_back(std::move(span));
                }
            } else {
                for (auto span : packet->m_data->screens) {
                    if (span.list != list)
                        continue;
                    span.vertexStart += vertexStart;
                    span.vertexEnd += vertexStart;
                    m_screenElementSpans.push_back(span);
                }
            }
            destination._CmdHeader.VtxOffset = lastBase;
            destination._VtxCurrentIdx = destination.VtxBuffer.Size - lastBase;
            destination._VtxWritePtr = destination.VtxBuffer.end();
            destination._IdxWritePtr = destination.IdxBuffer.end();
            destination.AddDrawCmd();
            m_commandBindings[index].push_back({});
            ++m_geometryRevision[index];
            ++m_geometryStats[index].packetAppends;
        }
    }
}

// ============================================================================
// Constructor / Destructor
// ============================================================================

InxScreenUIRenderer::InxScreenUIRenderer() = default;

InxScreenUIRenderer::~InxScreenUIRenderer()
{
    Destroy();
}

// ============================================================================
// Initialization
// ============================================================================

bool InxScreenUIRenderer::Initialize(rhi::Device &device, rhi::PixelFormat colorFormat, rhi::PixelFormat depthFormat,
                                     rhi::SampleCount msaaSamples, uint32_t frameCount,
                                     const std::array<rhi::BindingLayoutHandle, 2> &viewLayouts)
{
    if (m_initialized)
        return true;

    m_rhiDevice = &device;
    m_colorFormat = colorFormat;
    m_depthFormat = depthFormat;
    m_msaaSamples = msaaSamples;
    m_frameBuffers.resize(frameCount);
    if (!CreatePipelines(viewLayouts)) {
        INXLOG_ERROR("InxScreenUIRenderer: Failed to create screen/world pipeline");
        return false;
    }
    m_snapshotBufferPool = std::make_shared<SnapshotBufferPool>(device, frameCount);

    // Create standalone ImDrawList instances (not attached to any ImGui window)
    ImDrawListSharedData *sharedData = ImGui::GetDrawListSharedData();
    m_cameraDrawList = IM_NEW(ImDrawList)(sharedData);
    m_overlayDrawList = IM_NEW(ImDrawList)(sharedData);
    m_worldDrawList = IM_NEW(ImDrawList)(sharedData);

    m_initialized = true;
    return true;
}

void InxScreenUIRenderer::Destroy()
{
    if (m_selectedSnapshot)
        throw std::logic_error("UI renderer cannot be destroyed during a completed snapshot draw");
    m_snapshotBufferPool.reset();
    for (const auto &weak : m_completedSnapshots) {
        if (const auto snapshot = weak.lock())
            RetireCompletedSnapshot(*snapshot->m_data);
    }
    m_completedSnapshots.clear();
    m_commandCacheValid = false;
    AbortCommandPacket();
    m_worldElementSpans.clear();
    m_hasSelectiveWorldOcclusion = false;
    for (auto &drawList : m_packetDrawLists) {
        if (drawList)
            IM_DELETE(drawList);
        drawList = nullptr;
    }
    if (m_cameraDrawList) {
        IM_DELETE(m_cameraDrawList);
        m_cameraDrawList = nullptr;
    }
    if (m_overlayDrawList) {
        IM_DELETE(m_overlayDrawList);
        m_overlayDrawList = nullptr;
    }
    if (m_worldDrawList) {
        IM_DELETE(m_worldDrawList);
        m_worldDrawList = nullptr;
    }

    // The renderer can be replaced while VkCore stays alive (notably on an
    // MSAA change). Release every distinct UI shader owner even if no pipeline
    // was built for its resolved artifact; the GPU pipelines retire by serial.
    std::vector<ShaderProgramKey> ownedPrograms(m_ownedMaterialPrograms.begin(), m_ownedMaterialPrograms.end());
    for (const auto &key : ownedPrograms)
        RetireMaterialPipelineVariants(key);
    m_resolvedMaterialPrograms.clear();
    m_rejectedMaterialGenerations.clear();
    for (auto &[guid, descriptor] : m_materialDescriptors)
        RetireMaterialResources(std::move(descriptor));
    m_materialDescriptors.clear();

    if (m_rhiDevice) {
        for (const auto &frame : m_frameBuffers) {
            for (const auto &buf : frame) {
                ReleaseRetiringBuffer(*m_rhiDevice, buf.vertexBuffer, m_deletionQueue);
                ReleaseRetiringBuffer(*m_rhiDevice, buf.indexBuffer, m_deletionQueue);
            }
        }
        m_rhiDevice->Release(m_pipeline);
        for (auto &[key, variant] : m_materialPipelineVariants)
            ReleaseMaterialPipeline(variant);
        m_materialPipelineVariants.clear();
        m_preparedAuthoringScreenTargets.clear();
        for (auto &variant : m_worldPipelineVariants)
            ReleaseMaterialPipeline(variant.pipeline);
        m_worldPipelineVariants.clear();
        for (const auto &variant : m_screenPipelineVariants)
            m_rhiDevice->Release(variant.pipeline.handle);
        m_screenPipelineVariants.clear();
        m_rhiDevice->Release(m_worldPipeline);
        m_rhiDevice->Release(m_worldTopPipeline);
        m_screenProgram.reset();
        m_worldProgram.reset();
        m_devicePrograms.clear();
        for (auto layout : m_ownedLayouts)
            m_rhiDevice->Release(layout);
        m_ownedLayouts = {};
        m_uiLayouts.clear();
    }

    m_frameBuffers.clear();
    m_preparedRevision = {};
    m_geometryStats = {};
    m_screenVertices = {};
    m_worldVertices.clear();
    m_commandBindings = {};
    m_texturePublications.clear();
    m_pipeline = {};
    m_worldPipeline = {};
    m_worldTopPipeline = {};
    m_fontTextureId = 0;
    m_rhiDevice = nullptr;
    m_initialized = false;
}

// ============================================================================
// Per-Frame Command Accumulation
// ============================================================================

void InxScreenUIRenderer::BeginFrame(uint32_t width, uint32_t height)
{
    if (!m_initialized)
        return;
    if (m_recordingPacket)
        throw std::logic_error("UI packet capture must finish before beginning a frame");
    ++m_materialBindingsRevision;
    m_cachedWidth = width;
    m_cachedHeight = height;
    m_texturePublications.clear();

    m_cameraHDRRanges.clear();
    m_overlayHDRRanges.clear();
    m_worldHDRRanges.clear();
    m_worldElementSpans.clear();
    m_hasSelectiveWorldOcclusion = false;
    m_screenElementSpans.clear();
    m_worldElementStart = -1;
    m_commandCacheValid = false;

    for (auto &bindings : m_commandBindings)
        bindings.clear();

    for (auto &revision : m_geometryRevision)
        ++revision;
    ResetDrawListForFrame(*m_cameraDrawList, width, height);
    ResetDrawListForFrame(*m_overlayDrawList, width, height);
    ResetDrawListForFrame(*m_worldDrawList, width, height, false);
    for (auto &bindings : m_commandBindings)
        bindings.push_back({}); // ImDrawList starts with one empty command.
}

bool InxScreenUIRenderer::BeginFrameCached(uint32_t width, uint32_t height, uint64_t contentRevision)
{
    if (!m_initialized)
        return false;

    const auto packetEpoch = GetCommandPacketEpoch();
    if (m_commandCacheValid && m_cachedWidth == width && m_cachedHeight == height &&
        m_cachedContentRevision == contentRevision && m_cachedPacketEpoch == packetEpoch) {
        return true;
    }

    BeginFrame(width, height);
    m_cachedWidth = width;
    m_cachedHeight = height;
    m_cachedContentRevision = contentRevision;
    m_cachedPacketEpoch = packetEpoch;
    m_commandCacheValid = true;
    return false;
}

void InxScreenUIRenderer::PushClipRect(ScreenUIList list, float minX, float minY, float maxX, float maxY)
{
    if (ImDrawList *drawList = GetDrawList(list))
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);
}

void InxScreenUIRenderer::PopClipRect(ScreenUIList list)
{
    if (ImDrawList *drawList = GetDrawList(list))
        drawList->PopClipRect();
}

void InxScreenUIRenderer::BeginWorldElement(const std::array<float, 16> &localToWorld, float pivotX, float pivotY,
                                            uint32_t layerMask, bool alwaysOnTop, bool billboard,
                                            bool constantScreenSize)
{
    auto *drawList = GetDrawList(ScreenUIList::World);
    if (m_worldElementStart >= 0)
        throw std::logic_error("World UI elements cannot be nested");
    if (!drawList)
        throw std::logic_error("World UI renderer is not initialized");

    // Each element is a transparency-sorting unit. Keep a hard command
    // boundary so one ImDrawCmd can never contain geometry from two world
    // objects, even when both use the same texture and clip rectangle.
    if (drawList->CmdBuffer.empty())
        throw std::logic_error("World UI draw list has no active command");
    if (drawList->CmdBuffer.back().ElemCount != 0)
        drawList->AddDrawCmd();

    m_worldElementStart = drawList->VtxBuffer.Size;
    m_pendingWorldElement.commandStart = drawList->CmdBuffer.Size - 1;
    std::memcpy(glm::value_ptr(m_pendingWorldElement.localToWorld), localToWorld.data(), sizeof(float) * 16);
    m_pendingWorldElement.pivotX = pivotX;
    m_pendingWorldElement.pivotY = pivotY;
    m_pendingWorldElement.layerMask = layerMask;
    m_pendingWorldElement.alwaysOnTop = alwaysOnTop;
    m_pendingWorldElement.billboard = billboard;
    m_pendingWorldElement.constantScreenSize = constantScreenSize;
    m_pendingWorldElement.ignoredOccluderId = 0;
    m_pendingWorldElement.vertexDepths.clear();
}

void InxScreenUIRenderer::ResolveWorldPose(WorldElementSpan &span)
{
    std::optional<PhysicsPresentationPoseReadScope> prepared;
    if (m_preparedPoseReads)
        prepared.emplace();
    if (!span.transform.IsValid())
        return; // Explicit-matrix commands do not bind a scene object.
    auto &store = TransformECSStore::Instance();
    if (!store.IsValid(span.transform))
        throw std::runtime_error("World UI packet outlived its Transform; rebuild membership");
    auto *transform = store.GetOwner(span.transform);
    // World UI owns its logical pixel size. The scene pose is world position
    // and world rotation; authored Transform scale is intentionally excluded
    // so text size remains governed by UIText font/layout settings. The
    // editor Gizmo uses this same pose contract.
    span.localToWorld = glm::mat4_cast(transform->GetWorldRotation());
    span.localToWorld[3] = glm::vec4(transform->GetWorldPosition(), 1.0f);
    span.layerMask = uint32_t(1) << transform->GetGameObject()->GetLayer();
}

void InxScreenUIRenderer::BeginWorldObject(GameObject *object, float pivotX, float pivotY, bool alwaysOnTop,
                                           bool billboard, bool constantScreenSize, uint64_t ignoredOccluderId)
{
    if (!object)
        throw std::invalid_argument("World UI geometry requires a scene object");
    BeginWorldElement({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, pivotX, pivotY, 0xffffffffu, alwaysOnTop,
                      billboard, constantScreenSize);
    m_pendingWorldElement.transform = object->GetTransform()->GetECSHandle();
    m_pendingWorldElement.ignoredOccluderId = ignoredOccluderId;
    ResolveWorldPose(m_pendingWorldElement);
}

bool InxScreenUIRenderer::ResolveScreenPose(ScreenElementSpan &span)
{
    std::optional<PhysicsPresentationPoseReadScope> prepared;
    if (m_preparedPoseReads)
        prepared.emplace();
    if (!span.transform.IsValid())
        return false;
    auto &store = TransformECSStore::Instance();
    if (!store.IsValid(span.transform))
        throw std::runtime_error("Screen UI packet outlived its Transform; rebuild membership");
    auto *transform = store.GetOwner(span.transform);
    // Screen-space UI is laid out in the Canvas' viewport coordinates.  A
    // Canvas (or any other scene parent) must not inject its world pose into
    // that layout; only the element's own local pose is meaningful here.
    // This also keeps the native pose path consistent with
    // UITransformDependencies and the Python screen-layout contract.
    const auto position = transform->GetLocalPosition();
    const auto angles = transform->GetLocalEulerAngles();
    const auto transformScale = transform->GetLocalScale();
    const glm::vec3 nextDelta{(position.x - span.position.x) * span.scaleX,
                              -(position.y - span.position.y) * span.scaleY, 0.0f};
    const float nextDeltaRotation = glm::radians(angles.z - span.rotation);
    // Packet vertices contain unscaled layout, even when recorded at scale 0.
    const float nextScaleX = transformScale.x;
    const float nextScaleY = transformScale.y;
    const bool changed =
        glm::length(nextDelta - span.delta) > 1.0e-6f || std::fabs(nextDeltaRotation - span.deltaRotation) > 1.0e-6f ||
        std::fabs(nextScaleX - span.currentScaleX) > 1.0e-6f || std::fabs(nextScaleY - span.currentScaleY) > 1.0e-6f;
    span.delta = nextDelta;
    span.deltaRotation = nextDeltaRotation;
    span.currentScaleX = nextScaleX;
    span.currentScaleY = nextScaleY;
    return changed;
}

void InxScreenUIRenderer::ApplyScreenPose(const ScreenElementSpan &span, const ImVec2 &source,
                                          std::array<float, 2> &target)
{
    if (span.currentScaleX == 1.0f && span.currentScaleY == 1.0f) {
        // R(current) * I * inverse(R(capture)) is the existing delta rotation.
        const float cs = std::cos(span.deltaRotation), sn = std::sin(span.deltaRotation);
        const float x = source.x - span.pivotX, y = source.y - span.pivotY;
        target = {span.pivotX + x * cs - y * sn + span.delta.x, span.pivotY + x * sn + y * cs + span.delta.y};
        return;
    }
    // Source vertices already include capture rotation. Undo that rotation
    // before nonuniform local scale, then apply the actual current rotation.
    const float captured = glm::radians(span.rotation);
    const float oldCos = std::cos(captured), oldSin = std::sin(captured);
    const float dx = source.x - span.pivotX, dy = source.y - span.pivotY;
    const float x = (dx * oldCos + dy * oldSin) * span.currentScaleX;
    const float y = (-dx * oldSin + dy * oldCos) * span.currentScaleY;
    const float current = captured + span.deltaRotation;
    const float cs = std::cos(current), sn = std::sin(current);
    target = {span.pivotX + x * cs - y * sn + span.delta.x, span.pivotY + x * sn + y * cs + span.delta.y};
}

void InxScreenUIRenderer::BeginScreenObject(GameObject *object, ScreenUIList list, float pivotX, float pivotY,
                                            float scaleX, float scaleY)
{
    if (!object || !m_recordingPacket)
        throw std::logic_error("Screen UI object binding requires an active packet and scene object");
    auto *drawList = GetDrawList(list);
    if (!drawList)
        throw std::logic_error("Screen UI renderer is not initialized");
    ScreenElementSpan span;
    span.vertexStart = drawList->VtxBuffer.Size;
    span.list = list;
    span.transform = object->GetTransform()->GetECSHandle();
    std::optional<PhysicsPresentationPoseReadScope> prepared;
    if (m_preparedPoseReads)
        prepared.emplace();
    // Capture the local screen pose.  Using world values here makes moving or
    // scaling a Canvas move all of its children in screen space.
    const auto position = object->GetTransform()->GetLocalPosition();
    span.position = position;
    span.rotation = object->GetTransform()->GetLocalEulerAngles().z;
    span.pivotX = pivotX;
    span.pivotY = pivotY;
    span.scaleX = scaleX;
    span.scaleY = scaleY;
    m_recordingPacket->m_data->screens.push_back(span);
}

void InxScreenUIRenderer::EndScreenObject()
{
    if (!m_recordingPacket || m_recordingPacket->m_data->screens.empty())
        throw std::logic_error("Screen UI object binding requires BeginScreenObject");
    auto &span = m_recordingPacket->m_data->screens.back();
    auto *drawList = GetDrawList(span.list);
    span.vertexEnd = drawList->VtxBuffer.Size;
    if (span.vertexEnd == span.vertexStart)
        m_recordingPacket->m_data->screens.pop_back();
}

void InxScreenUIRenderer::EndWorldElement()
{
    auto *drawList = GetDrawList(ScreenUIList::World);
    if (m_worldElementStart < 0)
        throw std::logic_error("EndWorldElement requires a matching BeginWorldElement");
    m_pendingWorldElement.vertexStart = m_worldElementStart;
    m_pendingWorldElement.vertexEnd = drawList->VtxBuffer.Size;
    m_pendingWorldElement.vertexDepths.resize(m_pendingWorldElement.vertexEnd - m_worldElementStart, 0.0f);
    m_pendingWorldElement.commandEnd = drawList->CmdBuffer.Size;
    while (m_pendingWorldElement.commandEnd > m_pendingWorldElement.commandStart &&
           drawList->CmdBuffer[m_pendingWorldElement.commandEnd - 1].ElemCount == 0)
        --m_pendingWorldElement.commandEnd;
    if (m_pendingWorldElement.vertexEnd > m_pendingWorldElement.vertexStart) {
        if (m_pendingWorldElement.commandEnd <= m_pendingWorldElement.commandStart)
            throw std::logic_error("World UI element produced vertices without a draw command");
        auto &spans = m_recordingPacket ? m_recordingPacket->m_data->worlds : m_worldElementSpans;
        if (!m_recordingPacket)
            m_hasSelectiveWorldOcclusion |=
                m_pendingWorldElement.ignoredOccluderId != 0 && !m_pendingWorldElement.alwaysOnTop;
        spans.push_back(std::move(m_pendingWorldElement));
        // Texture/clip changes may merge an empty ImDrawCmd with the previous
        // one. A callback command is the explicit, non-mergeable separator
        // between independently sorted world elements. RenderWorld consumes
        // only the recorded element command spans, so the marker is never
        // submitted to Vulkan.
        drawList->AddCallback(WorldElementBoundaryCallback, nullptr);
    }
    m_worldElementStart = -1;
    m_pendingWorldElement = {};
}

void InxScreenUIRenderer::AddFilledRect(ScreenUIList list, float minX, float minY, float maxX, float maxY, float r,
                                        float g, float b, float a, float rounding, float rotation, bool mirrorH,
                                        bool mirrorV)
{
    ImDrawList *dl = GetDrawList(list);
    if (!dl)
        return;
    const int vtxStart = dl->VtxBuffer.Size;
    const float hdrScale = ExtractHDRScale(r, g, b);
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    const VertexTransform transform = MakeVertexTransform(minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
    dl->AddRectFilled(ImVec2(minX, minY), ImVec2(maxX, maxY), col, rounding);
    ApplyVertexTransform(*dl, vtxStart, transform);
    TrackHDRColorRange(list, vtxStart, dl->VtxBuffer.Size, hdrScale);
}

void InxScreenUIRenderer::AddImage(ScreenUIList list, uint64_t textureId, float minX, float minY, float maxX,
                                   float maxY, float uv0X, float uv0Y, float uv1X, float uv1Y, float r, float g,
                                   float b, float a, float rotation, bool mirrorH, bool mirrorV, float rounding)
{
    ImDrawList *dl = GetDrawList(list);
    if (!dl || textureId == 0)
        return;
    RetainTexturePublication(textureId);

    const int vtxStart = dl->VtxBuffer.Size;
    const float hdrScale = ExtractHDRScale(r, g, b);
    ImU32 tint = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    const VertexTransform transform = MakeVertexTransform(minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
    if (rounding > 0.5f)
        dl->AddImageRounded(ToImTextureID(textureId), ImVec2(minX, minY), ImVec2(maxX, maxY), ImVec2(uv0X, uv0Y),
                            ImVec2(uv1X, uv1Y), tint, rounding);
    else
        dl->AddImage(ToImTextureID(textureId), ImVec2(minX, minY), ImVec2(maxX, maxY), ImVec2(uv0X, uv0Y),
                     ImVec2(uv1X, uv1Y), tint);

    ApplyVertexTransform(*dl, vtxStart, transform);
    TrackHDRColorRange(list, vtxStart, dl->VtxBuffer.Size, hdrScale);
}

void InxScreenUIRenderer::AddFilledImage(ScreenUIList list, uint64_t textureId, float minX, float minY, float maxX,
                                         float maxY, float u0, float v0, float u1, float v1, float r, float g, float b,
                                         float a, float amount, int method, int origin, bool clockwise, float rotation,
                                         bool mirrorH, bool mirrorV)
{
    auto *draw = GetDrawList(list);
    if (!draw)
        return;
    RetainTexturePublication(textureId);
    const int first = draw->VtxBuffer.Size;
    const float hdrScale = ExtractHDRScale(r, g, b);
    AppendFilledImage(*draw, ToImTextureID(textureId), minX, minY, maxX, maxY, u0, v0, u1, v1,
                      ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a)), amount, method, origin, clockwise, rotation,
                      mirrorH, mirrorV);
    TrackHDRColorRange(list, first, draw->VtxBuffer.Size, hdrScale);
}

void InxScreenUIRenderer::AddText(ScreenUIList list, float minX, float minY, float maxX, float maxY,
                                  const std::string &text, float r, float g, float b, float a, float alignX,
                                  float alignY, float fontSize, float wrapWidth, float rotation, bool mirrorH,
                                  bool mirrorV, const std::string &fontPath, float lineHeight, float letterSpacing,
                                  bool clip, const std::vector<std::string> &fallbackFontPaths)
{
    ImDrawList *dl = GetDrawList(list);
    if (!dl || text.empty())
        return;

    const textlayout::TextLayoutResult &layout = textlayout::LayoutTextCached(
        {text, fontPath, ResolveFontSize(fontSize), wrapWidth, lineHeight, letterSpacing, fallbackFontPaths});
    if (m_recordingPacket && layout.font != nullptr && !layout.GlyphsReady())
        m_packetGlyphsIncomplete = true;

    const float hdrScale = ExtractHDRScale(r, g, b);
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    const int vtxStart = dl->VtxBuffer.Size;
    const VertexTransform transform = MakeVertexTransform(minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
    const bool scissorClip = clip && (rotation != 0.0f || mirrorH || mirrorV);
    const ImVec4 textClip(minX, minY, maxX, maxY);
    if (scissorClip)
        dl->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);
    dl->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    textlayout::RenderTextBox(dl, minX, minY, maxX, maxY, layout, col, alignX, alignY,
                              clip && !scissorClip ? &textClip : nullptr);
    dl->PopTextureID();
    if (scissorClip)
        dl->PopClipRect();

    ApplyVertexTransform(*dl, vtxStart, transform);
    TrackHDRColorRange(list, vtxStart, dl->VtxBuffer.Size, hdrScale);
}

void InxScreenUIRenderer::AddTextGeometry(ScreenUIList list, float minX, float minY, float maxX, float maxY,
                                          textlayout::TextGeometry &geometry, float r, float g, float b, float a,
                                          float alignX, float alignY, float scale, float rotation, bool mirrorH,
                                          bool mirrorV, bool clip, float opacity)
{
    ImDrawList *draw = GetDrawList(list);
    if (!draw)
        return;
    geometry.Prepare(scale);
    const int firstVertex = draw->VtxBuffer.Size;
    const bool world = list == ScreenUIList::World;
    if (world && m_worldElementStart < 0)
        throw std::logic_error("World text requires an active world element");
    draw->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    const float hdrScale = geometry.Render(
        *draw, minX, minY, maxX, maxY, {r, g, b, a}, alignX, alignY, scale, rotation, mirrorH, mirrorV, true, clip,
        world ? &m_pendingWorldElement.vertexDepths : nullptr, world ? m_worldElementStart : 0, opacity);
    draw->PopTextureID();
    if (m_recordingPacket && geometry.GetLayout()->font != nullptr && !geometry.IsReadyForScale(scale))
        m_packetGlyphsIncomplete = true;
    TrackHDRColorRange(list, firstVertex, draw->VtxBuffer.Size, hdrScale);
}

std::pair<float, float> InxScreenUIRenderer::MeasureText(const std::string &text, float fontSize, float wrapWidth,
                                                         const std::string &fontPath, float lineHeight,
                                                         float letterSpacing,
                                                         const std::vector<std::string> &fallbackFontPaths) const
{
    const textlayout::TextLayoutResult &layout = textlayout::LayoutTextCached(
        {text, fontPath, ResolveFontSize(fontSize), wrapWidth, lineHeight, letterSpacing, fallbackFontPaths});
    return {layout.totalWidth, layout.totalHeight};
}

bool InxScreenUIRenderer::HasCommands(ScreenUIList list) const
{
    const ImDrawList *dl = GetDrawList(list);
    return dl && dl->CmdBuffer.Size > 0 && dl->VtxBuffer.Size > 0;
}

bool InxScreenUIRenderer::HasSnapshotCommands(ScreenUIList list, const Snapshot &snapshot) const
{
    const auto &data = *static_cast<const CompletedSnapshot &>(*snapshot).m_data;
    const auto *draw = data.lists[ListIndex(list)];
    return data.enabled && draw && draw->IdxBuffer.Size != 0 && draw->VtxBuffer.Size != 0;
}

void InxScreenUIRenderer::TrackHDRColorRange(ScreenUIList list, int vertexStart, int vertexEnd, float rgbScale)
{
    if (vertexEnd > vertexStart) {
        ++m_geometryRevision[ListIndex(list)];
        // Immediate native command authors share the same producer ownership
        // contract as retained packets. Capture sources when commands are
        // emitted, before a later atlas/source replacement can detach them.
        if (!m_recordingPacket && m_texturePublicationAcquire) {
            for (auto &command : GetDrawList(list)->CmdBuffer) {
                const auto *texture = command.TexRef._TexData;
                if (m_fontTexturePublisher && texture &&
                    (texture->Status == ImTextureStatus_WantCreate || texture->GetTexID() == 0))
                    m_fontTexturePublisher();
                if (command.ElemCount && !command.UserCallback) {
                    RetainTexturePublication(static_cast<uint64_t>(command.GetTexID()));
                    command.TexRef = ImTextureRef(command.GetTexID());
                }
            }
        }
    }
    if (rgbScale <= 1.0f || vertexEnd <= vertexStart) {
        return;
    }

    auto &ranges = GetHDRRanges(list);
    ranges.push_back({vertexStart, vertexEnd, rgbScale});
}

std::vector<InxScreenUIRenderer::HDRColorRange> &InxScreenUIRenderer::GetHDRRanges(ScreenUIList list)
{
    if (m_recordingPacket)
        return m_recordingPacket->m_data->lists[ListIndex(list)].hdr;
    if (list == ScreenUIList::Camera)
        return m_cameraHDRRanges;
    if (list == ScreenUIList::Overlay)
        return m_overlayHDRRanges;
    return m_worldHDRRanges;
}

const std::vector<InxScreenUIRenderer::HDRColorRange> &InxScreenUIRenderer::GetHDRRanges(ScreenUIList list) const
{
    if (list == ScreenUIList::Camera)
        return m_cameraHDRRanges;
    if (list == ScreenUIList::Overlay)
        return m_overlayHDRRanges;
    return m_worldHDRRanges;
}

// ============================================================================
// Rendering
// ============================================================================

void InxScreenUIRenderer::RetainTexturePublication(uint64_t textureId)
{
    auto &textures = m_recordingPacket ? m_recordingPacket->m_data->textures : m_texturePublications;
    if (!textureId || textures.find(textureId) != textures.end() || !m_texturePublicationAcquire)
        return;
    if (auto publication = m_texturePublicationAcquire(textureId))
        textures.emplace(textureId, std::move(publication));
}

bool InxScreenUIRenderer::ValidateTextureUsage(uint64_t textureId) const
{
    const auto retained = m_texturePublications.find(textureId);
    if (retained != m_texturePublications.end())
        return retained->second->allocation && retained->second->allocation->IsAlive();
    if (!m_selectedSnapshot && textureId == m_fontTextureId)
        return true;
    return !m_textureUsageValidator || m_textureUsageValidator(textureId);
}

bool InxScreenUIRenderer::TextureNeedsDisplayEncoding(uint64_t textureId) const
{
    const auto retained = m_texturePublications.find(textureId);
    return retained != m_texturePublications.end() ? retained->second->requiresDisplayEncoding
                                                   : m_textureColorSpaceQuery && m_textureColorSpaceQuery(textureId);
}

bool InxScreenUIRenderer::UploadGeometry(ListBuffers &buf, ScreenUIList list, const void *vertices, size_t vertexBytes)
{
    const int index = ListIndex(list);
    if (buf.uploadedRevision == m_geometryRevision[index])
        return true;
    const auto &indices = GetDrawList(list)->IdxBuffer;
    const size_t indexBytes = static_cast<size_t>(indices.Size) * sizeof(ImDrawIdx);
    if (m_selectedSnapshot && !buf.vertexBuffer.IsValid() && !buf.indexBuffer.IsValid())
        buf = m_snapshotBufferPool->Take(index, vertexBytes, indexBytes);
    if (!EnsureBuffers(buf, vertexBytes, indexBytes) ||
        !m_rhiDevice->WriteBuffer(buf.vertexBuffer, 0, vertices, vertexBytes) ||
        !m_rhiDevice->WriteBuffer(buf.indexBuffer, 0, indices.Data, indexBytes)) {
        INXLOG_ERROR("InxScreenUIRenderer: Failed to upload UI geometry");
        return false;
    }
    buf.uploadedRevision = m_geometryRevision[index];
    buf.pendingPoseStart = buf.pendingPoseEnd = 0;
    ++m_geometryStats[index].uploads;
    m_geometryStats[index].uploadedBytes += vertexBytes + indexBytes;
    return true;
}

void InxScreenUIRenderer::Render(rhi::CommandRecordingHandle command, ScreenUIList list, uint32_t width,
                                 uint32_t height, uint32_t frameSlot,
                                 const std::array<rhi::BindGroupHandle, 2> &viewGroups, const Snapshot &snapshot,
                                 const rhi::GraphicsRenderingSignature *target)
{
    const auto cmdBuf = static_cast<VkCommandBuffer>(command.native);
    SnapshotScope selected(*this, snapshot);
    if (list == ScreenUIList::World)
        throw std::invalid_argument("World UI requires RenderWorld with the active camera matrix");
    const int listIndex = ListIndex(list);
    m_lastSubmittedDrawCounts[listIndex] = 0;
    m_lastSubmittedIndexCounts[listIndex] = 0;
    PruneUnusedMaterialPrograms();
    if (!m_initialized || !m_pipeline.IsValid() || width == 0 || height == 0 || !m_enabled || cmdBuf == VK_NULL_HANDLE)
        return;
    ++m_materialRenderSerial;

    ImDrawList *dl = GetDrawList(list);
    if (!dl || dl->VtxBuffer.Size == 0 || dl->IdxBuffer.Size == 0)
        return;

    // With ImGui 1.92+ dynamic font atlas, the texture may be recreated
    // at any time. Always pull the current descriptor set before drawing.
    if (!m_selectedSnapshot && !RefreshFontTextureId(m_fontTextureId)) {
        return;
    }

    auto &gpuVertices = m_screenVertices[listIndex];
    const bool geometryPrepared = m_preparedRevision[listIndex] != m_geometryRevision[listIndex];
    if (geometryPrepared) {
        gpuVertices.resize(static_cast<size_t>(dl->VtxBuffer.Size));
        auto &localPositions = m_screenLocalPositions[listIndex];
        localPositions.resize(static_cast<size_t>(dl->VtxBuffer.Size));

        const auto &hdrRanges = GetHDRRanges(list);
        size_t rangeIndex = 0;
        for (int i = 0; i < dl->VtxBuffer.Size; ++i) {
            while (rangeIndex < hdrRanges.size() && i >= hdrRanges[rangeIndex].vertexEnd) {
                ++rangeIndex;
            }

            float rgbScale = 1.0f;
            if (rangeIndex < hdrRanges.size()) {
                const HDRColorRange &range = hdrRanges[rangeIndex];
                if (i >= range.vertexStart && i < range.vertexEnd) {
                    rgbScale = range.rgbScale;
                }
            }

            const ImDrawVert &src = dl->VtxBuffer[i];
            localPositions[static_cast<size_t>(i)] = src.pos;
            GPUVertex &dst = gpuVertices[static_cast<size_t>(i)];
            dst.position = {src.pos.x, src.pos.y};
            dst.uv = {src.uv.x, src.uv.y};

            const ImVec4 unpacked = ImGui::ColorConvertU32ToFloat4(src.col);
            dst.color[0] = unpacked.x * rgbScale;
            dst.color[1] = unpacked.y * rgbScale;
            dst.color[2] = unpacked.z * rgbScale;
            dst.color[3] = unpacked.w;
        }
        m_preparedRevision[listIndex] = m_geometryRevision[listIndex];
        ++m_geometryStats[listIndex].preparations;
    }

    // Pose-only updates stay on the native side. Re-read the immutable local
    // vertex positions and apply each bound Transform delta without invoking
    // Python extraction or rebuilding text/image geometry.
    int poseMinVertex = static_cast<int>(gpuVertices.size());
    int poseMaxVertex = 0;
    if (geometryPrepared || !m_selectedSnapshot) {
        for (auto &span : m_screenElementSpans) {
            if (span.list != list)
                continue;
            const bool spanDirty = !m_selectedSnapshot && ResolveScreenPose(span);
            if (spanDirty) {
                poseMinVertex = std::min(poseMinVertex, std::max(0, span.vertexStart));
                poseMaxVertex = std::max(poseMaxVertex, std::min(span.vertexEnd, static_cast<int>(gpuVertices.size())));
            }
            if (geometryPrepared || spanDirty) {
                const auto &localPositions = m_screenLocalPositions[listIndex];
                const int end = std::min(span.vertexEnd, static_cast<int>(gpuVertices.size()));
                for (int i = std::max(0, span.vertexStart); i < end; ++i) {
                    if (i < static_cast<int>(localPositions.size()))
                        ApplyScreenPose(span, localPositions[static_cast<size_t>(i)],
                                        gpuVertices[static_cast<size_t>(i)].position);
                }
            }
        }
    }

    // ResolveScreenPose observes a shared CPU pose only once. Retain its dirty
    // range independently for every slot until that slot can safely upload it.
    // Never write another slot's buffer while its commands may be in flight.
    if (poseMaxVertex > poseMinVertex) {
        for (auto &frame : m_frameBuffers) {
            auto &pending = frame[listIndex];
            if (pending.uploadedRevision != m_geometryRevision[listIndex])
                continue; // This slot will receive the entire current geometry.
            pending.pendingPoseStart = pending.pendingPoseEnd > pending.pendingPoseStart
                                           ? std::min(pending.pendingPoseStart, poseMinVertex)
                                           : poseMinVertex;
            pending.pendingPoseEnd = std::max(pending.pendingPoseEnd, poseMaxVertex);
        }
    }
    const VkDeviceSize vtxSize = gpuVertices.size() * sizeof(GPUVertex);
    ListBuffers &buf = GeometryBuffers(list, frameSlot);
    const bool geometryDirty = buf.uploadedRevision != m_geometryRevision[listIndex];
    if (!geometryDirty && buf.pendingPoseEnd > buf.pendingPoseStart) {
        const size_t firstByte = static_cast<size_t>(buf.pendingPoseStart) * sizeof(GPUVertex);
        const size_t rangeBytes = static_cast<size_t>(buf.pendingPoseEnd - buf.pendingPoseStart) * sizeof(GPUVertex);
        if (!m_rhiDevice->WriteBuffer(buf.vertexBuffer, firstByte, gpuVertices.data() + buf.pendingPoseStart,
                                      rangeBytes)) {
            INXLOG_ERROR("InxScreenUIRenderer: Failed to upload screen UI pose range");
            return;
        }
        ++m_geometryStats[listIndex].uploads;
        m_geometryStats[listIndex].uploadedBytes += rangeBytes;
        buf.pendingPoseStart = buf.pendingPoseEnd = 0;
    }
    if (!UploadGeometry(buf, list, gpuVertices.data(), static_cast<size_t>(vtxSize)))
        return;

    // The program is selected per command because a retained packet may
    // interleave several authored materials and default text geometry.
    auto *vkDevice = static_cast<vk::VulkanRhiDevice *>(m_rhiDevice);
    vk::VulkanGraphicsCommandContext recording;
    const auto commands = vkDevice->MakeGraphicsCommandEncoder(recording, cmdBuf);
    rhi::GraphicsPipelineHandle lastPipeline;

    // ---- Bind vertex/index buffers ----
    commands.BindVertexBuffer(0, buf.vertexBuffer);
    commands.BindIndexBuffer(buf.indexBuffer, kUIIndexFormat);

    const ScreenUIPushConstants projection = MakeOrthoPushConstants(width, height);
    VkDescriptorSet lastBoundDescSet = VK_NULL_HANDLE;
    rhi::BindGroupHandle lastMaterialDescSet;
    VkDescriptorSet checkedTexture = VK_NULL_HANDLE;
    const UIShaderMaterialBinding emptyBinding{};
    const UIShaderMaterialBinding *resolvedBinding = nullptr;
    rhi::GraphicsPipelineHandle pipeline;
    rhi::BindGroupHandle materialDescSet;
    float encodeSample = 0.0f;
    ScreenUIPushConstants lastConstants{};
    VkRect2D lastScissor{};
    bool constantsSet = false, scissorSet = false;

    // ---- Issue draw commands ----
    const float frameWidth = static_cast<float>(width);
    const float frameHeight = static_cast<float>(height);

    uint32_t submittedDraws = 0;
    uint64_t submittedIndices = 0;
    for (int cmdI = 0; cmdI < dl->CmdBuffer.Size; cmdI++) {
        const ImDrawCmd &cmd = dl->CmdBuffer[cmdI];

        if (cmd.UserCallback != nullptr || cmd.ElemCount == 0) {
            // User callbacks are not supported in scene render passes
            continue;
        }
        VkRect2D scissor{};
        if (!MakeClampedScissor(cmd, frameWidth, frameHeight, scissor))
            continue;
        const auto &binding = (static_cast<size_t>(cmdI) < m_commandBindings[listIndex].size())
                                  ? m_commandBindings[listIndex][static_cast<size_t>(cmdI)]
                                  : emptyBinding;
        if (!resolvedBinding || binding != *resolvedBinding) {
            if (!TryResolveMaterial(binding, ShaderProgramDomain::ScreenUI, pipeline, materialDescSet, target)) {
                resolvedBinding = nullptr;
                continue;
            }
            resolvedBinding = &binding;
        }
        if (pipeline != lastPipeline) {
            commands.BindPipeline(pipeline);
            if (!lastPipeline.IsValid()) {
                commands.BindGroup(pipeline, 1, viewGroups[0]);
                commands.BindGroup(pipeline, 2, viewGroups[1]);
            }
            lastPipeline = pipeline;
        }

        // Per-command texture (usually font atlas)
        VkDescriptorSet texDescSet = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(cmd.GetTexID()));
        if (texDescSet == VK_NULL_HANDLE) {
            m_commandCacheValid = false;
            continue;
        }
        if (texDescSet != checkedTexture) {
            const uint64_t textureId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(texDescSet));
            if (!ValidateTextureUsage(textureId)) {
                m_commandCacheValid = false;
                continue;
            }
            checkedTexture = texDescSet;
            encodeSample = list == ScreenUIList::Overlay && TextureNeedsDisplayEncoding(textureId) ? 1.0f : 0.0f;
        }
        if (texDescSet != lastBoundDescSet) {
            vkDevice->BindExternalGraphicsGroup(recording, 3, texDescSet);
            lastBoundDescSet = texDescSet;
        }
        if (materialDescSet.IsValid() && materialDescSet != lastMaterialDescSet) {
            commands.BindGroup(pipeline, 0, materialDescSet);
            lastMaterialDescSet = materialDescSet;
        }

        if (!scissorSet || std::memcmp(&scissor, &lastScissor, sizeof(scissor)) != 0) {
            commands.SetScissor(static_cast<uint32_t>(scissor.offset.x), static_cast<uint32_t>(scissor.offset.y),
                                scissor.extent.width, scissor.extent.height);
            lastScissor = scissor;
            scissorSet = true;
        }

        ScreenUIPushConstants pushConstants = projection;
        pushConstants.materialColor = binding.baseColor;
        pushConstants.alphaClipEnabled = binding.alphaClipEnabled ? 1.0f : 0.0f;
        pushConstants.alphaClipThreshold = binding.alphaClipThreshold;
        pushConstants.encodeSample = encodeSample;
        if (!constantsSet || pushConstants.materialColor != lastConstants.materialColor ||
            pushConstants.alphaClipEnabled != lastConstants.alphaClipEnabled ||
            pushConstants.alphaClipThreshold != lastConstants.alphaClipThreshold ||
            pushConstants.encodeSample != lastConstants.encodeSample) {
            commands.PushConstants(pipeline, kUIRootStages, sizeof(pushConstants), &pushConstants);
            lastConstants = pushConstants;
            constantsSet = true;
        }

        commands.DrawIndexed(cmd.ElemCount, 1, cmd.IdxOffset, static_cast<int32_t>(cmd.VtxOffset));
        ++submittedDraws;
        submittedIndices += cmd.ElemCount;
    }

    if (!m_reportedFirstDraw && submittedDraws > 0) {
        m_reportedFirstDraw = true;
        INXLOG_INFO("INFERNUX_SCREEN_UI_READY list=", list == ScreenUIList::Camera ? "camera" : "overlay",
                    " width=", width, " height=", height, " vertices=", dl->VtxBuffer.Size,
                    " indices=", submittedIndices, " draws=", submittedDraws);
    }
    m_lastSubmittedDrawCounts[listIndex] = submittedDraws;
    m_lastSubmittedIndexCounts[listIndex] = submittedIndices;
}

// ============================================================================
// Pipeline Creation
// ============================================================================

bool InxScreenUIRenderer::CreatePipelines(const std::array<rhi::BindingLayoutHandle, 2> &viewLayouts)
{
    if (m_depthFormat == rhi::PixelFormat::Undefined)
        return false;

    rhi::BindingLayoutDesc imageLayout;
    imageLayout.entries[imageLayout.entryCount++] = {kFontTextureBinding, rhi::BindingType::CombinedTextureSampler,
                                                     rhi::ShaderStage::Fragment};
    rhi::BindingLayoutDesc materialLayout;
    materialLayout.entries[materialLayout.entryCount++] = {0, rhi::BindingType::UniformBuffer, kUIRootStages};
    for (uint32_t slot = 0; slot < kUIMaterialTextureCapacity; ++slot) {
        materialLayout.entries[materialLayout.entryCount++] = {1 + 2 * slot, rhi::BindingType::SampledTexture,
                                                               rhi::ShaderStage::Fragment};
        materialLayout.entries[materialLayout.entryCount++] = {2 + 2 * slot, rhi::BindingType::Sampler,
                                                               rhi::ShaderStage::Fragment};
    }
    m_ownedLayouts = {m_rhiDevice->CreateBindingLayout(materialLayout), m_rhiDevice->CreateBindingLayout(imageLayout)};
    m_uiLayouts = {m_ownedLayouts[0], viewLayouts[0], viewLayouts[1], m_ownedLayouts[1]};
    if (std::any_of(m_uiLayouts.begin(), m_uiLayouts.end(), [](auto layout) { return !layout.IsValid(); }))
        return false;

    const auto screen = LoadBuiltinUIProgram(BuiltinUIProgram::Screen);
    const auto world = LoadBuiltinUIProgram(BuiltinUIProgram::World);
    m_screenProgram =
        std::make_unique<DeviceShaderProgram>(*m_rhiDevice, SelectGraphicsShaderEntries(screen), m_uiLayouts);
    m_worldProgram =
        std::make_unique<DeviceShaderProgram>(*m_rhiDevice, SelectGraphicsShaderEntries(world), m_uiLayouts);

    m_pipeline = CreateRasterPipeline(*m_screenProgram, DefaultTarget(false), false);
    m_worldPipeline = CreateRasterPipeline(*m_worldProgram, DefaultTarget(true), true);
    m_worldTopPipeline = CreateRasterPipeline(*m_worldProgram, DefaultTarget(true), true, true);
    return m_pipeline.IsValid() && m_worldPipeline.IsValid() && m_worldTopPipeline.IsValid();
}

rhi::GraphicsRenderingSignature InxScreenUIRenderer::DefaultTarget(bool world) const
{
    rhi::GraphicsRenderingSignature target;
    target.colorFormatCount = 1;
    target.colorFormats[0] = m_colorFormat;
    target.depthFormat = world ? m_depthFormat : rhi::PixelFormat::Undefined;
    target.samples = m_msaaSamples;
    return target;
}

rhi::GraphicsPipelineDesc InxScreenUIRenderer::DescribeRasterPipeline(const DeviceShaderProgram &program,
                                                                      const rhi::GraphicsRenderingSignature &target,
                                                                      bool world, bool alwaysOnTop) const
{
    auto desc = DescribeUIRasterPipeline(target, world, alwaysOnTop);
    program.Apply(desc);
    const auto abiBytes = world ? sizeof(WorldUIPushConstants) : sizeof(ScreenUIPushConstants);
    if (desc.pushConstantBytes > abiBytes)
        throw UIShaderMaterialError("UI shader root constants exceed the raster ABI");
    // Include any unused slots and the host block's trailing padding so all
    // variants of a UI pass remain compatible when switching materials.
    desc.bindingLayoutCount = static_cast<uint32_t>(m_uiLayouts.size());
    std::copy(m_uiLayouts.begin(), m_uiLayouts.end(), desc.bindingLayouts.begin());
    desc.pushConstantBytes = static_cast<uint32_t>(abiBytes);
    desc.pushConstantStages = kUIRootStages;
    return desc;
}

rhi::GraphicsPipelineHandle InxScreenUIRenderer::CreateRasterPipeline(const DeviceShaderProgram &program,
                                                                      const rhi::GraphicsRenderingSignature &target,
                                                                      bool world, bool alwaysOnTop)
{
    return m_rhiDevice->CreateGraphicsPipeline(DescribeRasterPipeline(program, target, world, alwaysOnTop));
}

rhi::GraphicsPipelineHandle InxScreenUIRenderer::GetScreenPipeline(const rhi::GraphicsRenderingSignature *target)
{
    if (!target || *target == DefaultTarget(false))
        return m_pipeline;
    for (const auto &variant : m_screenPipelineVariants)
        if (variant.target == *target)
            return variant.pipeline.handle;
    const auto pipeline = CreateRasterPipeline(*m_screenProgram, *target, false);
    if (!pipeline.IsValid())
        throw std::runtime_error("Failed to create Screen UI pipeline for the actual target attachments");
    m_screenPipelineVariants.push_back({*target, false, {pipeline, {}}});
    return pipeline;
}

rhi::GraphicsPipelineHandle InxScreenUIRenderer::GetWorldPipeline(const rhi::GraphicsRenderingSignature &target,
                                                                  bool alwaysOnTop, bool prepare)
{
    if (target.colorFormatCount != 1 || target.depthFormat == rhi::PixelFormat::Undefined)
        throw std::invalid_argument("World UI needs one color and one depth attachment");
    if (target == DefaultTarget(true))
        return alwaysOnTop ? m_worldTopPipeline : m_worldPipeline;
    auto variant = std::find_if(m_worldPipelineVariants.begin(), m_worldPipelineVariants.end(), [&](const auto &entry) {
        return entry.target == target && entry.alwaysOnTop == alwaysOnTop;
    });
    if (variant != m_worldPipelineVariants.end() && variant->pipeline.handle.IsValid())
        return variant->pipeline.handle;
    if (!prepare)
        throw std::logic_error("World UI pipeline was not prepared before recording");
    if (variant == m_worldPipelineVariants.end()) {
        const auto descriptor = DescribeRasterPipeline(*m_worldProgram, target, true, alwaysOnTop);
        auto preparation = m_rhiDevice->PrepareGraphicsPipeline(descriptor);
        if (!preparation.publish)
            throw std::runtime_error("Failed to prepare World UI pipeline for the actual target attachments");
        variant = m_worldPipelineVariants.insert(m_worldPipelineVariants.end(),
                                                 {target, alwaysOnTop, {{}, std::move(preparation)}});
    }
    auto &pipeline = variant->pipeline;
    if (!pipeline.preparation.IsReady())
        return {};
    auto prepared = std::exchange(pipeline.preparation, {});
    pipeline.handle = prepared.publish();
    if (!pipeline.handle.IsValid())
        throw std::runtime_error("Failed to create World UI pipeline for the actual target attachments");
    return pipeline.handle;
}

size_t InxScreenUIRenderer::MaterialPipelineKeyHash::operator()(const MaterialPipelineKey &value) const noexcept
{
    size_t hash = ShaderProgramKeyHash{}(value.key);
    const auto mix = [&](size_t part) { hash ^= part + size_t{0x9e3779b9} + (hash << 6) + (hash >> 2); };
    mix(static_cast<size_t>(value.domain));
    mix(static_cast<size_t>(value.alwaysOnTop));
    mix(value.target.colorFormatCount);
    for (const auto format : value.target.colorFormats)
        mix(static_cast<size_t>(format));
    mix(static_cast<size_t>(value.target.depthFormat));
    mix(static_cast<size_t>(value.target.stencilFormat));
    mix(static_cast<size_t>(value.target.samples));
    mix(value.target.viewMask);
    return hash;
}

void InxScreenUIRenderer::ReleaseMaterialPipeline(MaterialPipeline &pipeline) noexcept
{
    auto &completion = pipeline.preparation.completion;
    if (completion.IsValid() && !completion.IsComplete()) {
        completion.Cancel();
        JobSystem::Get().WaitPassiveCompletion(completion);
    }
    ReleaseRetiringPipeline(*m_rhiDevice, pipeline.handle, m_deletionQueue);
}

void InxScreenUIRenderer::RetireMaterialPipelineVariants(const ShaderProgramKey &key)
{
    if (!m_deletionQueue)
        throw std::logic_error("UI shader pipeline retirement requires a GPU submission queue");
    for (auto it = m_materialPipelineVariants.begin(); it != m_materialPipelineVariants.end();) {
        if (it->first.key != key) {
            ++it;
            continue;
        }
        ReleaseMaterialPipeline(it->second);
        it = m_materialPipelineVariants.erase(it);
    }
    m_devicePrograms.erase(key);
    if (m_ownedMaterialPrograms.erase(key) != 0 && m_materialProgramRelease)
        m_materialProgramRelease(key);
}

void InxScreenUIRenderer::RetireMaterialDescriptor(const std::string &guid)
{
    const auto found = m_materialDescriptors.find(guid);
    if (found == m_materialDescriptors.end())
        return;
    auto resource = std::move(found->second);
    m_materialDescriptors.erase(found);
    RetireMaterialResources(std::move(resource));
}

void InxScreenUIRenderer::RetireMaterialResources(std::shared_ptr<UIMaterialDescriptor> resource)
{
    if (!resource || resource->retired || resource.use_count() > 1)
        return;
    resource->retired = true;
    m_rhiDevice->Release(resource->group);
    ReleaseRetiringBuffer(*m_rhiDevice, resource->uniform, m_deletionQueue);
    m_deletionQueue->Retire([resource = std::move(resource)] {});
}

void InxScreenUIRenderer::InvalidateMaterialRejection(const std::string &materialGuid)
{
    m_rejectedMaterialGenerations.erase(materialGuid);
}

void InxScreenUIRenderer::InvalidateMaterialProgram(const ShaderStagePair &stages)
{
    m_preparedAuthoringScreenTargets.clear();
    m_rejectedMaterialGenerations.clear();
    for (auto it = m_resolvedMaterialPrograms.begin(); it != m_resolvedMaterialPrograms.end();) {
        if (!it->second.artifact || it->second.artifact->key.stages == stages) {
            RetireMaterialDescriptor(it->first);
            it = m_resolvedMaterialPrograms.erase(it);
        } else
            ++it;
    }
    std::vector<ShaderProgramKey> staleKeys;
    for (const auto &key : m_ownedMaterialPrograms) {
        if (key.stages == stages)
            staleKeys.push_back(key);
    }
    for (const auto &[pipelineKey, pipeline] : m_materialPipelineVariants) {
        if (pipelineKey.key.stages == stages &&
            std::find(staleKeys.begin(), staleKeys.end(), pipelineKey.key) == staleKeys.end())
            staleKeys.push_back(pipelineKey.key);
    }
    for (const auto &key : staleKeys)
        RetireMaterialPipelineVariants(key);
}

void InxScreenUIRenderer::PruneUnusedMaterialPrograms()
{
    if (m_selectedSnapshot)
        return;
    if (m_materialProgramReleaseSweep)
        m_materialProgramReleaseSweep();
    if (m_prunedMaterialBindingsRevision == m_materialBindingsRevision)
        return;
    m_prunedMaterialBindingsRevision = m_materialBindingsRevision;
    std::unordered_set<std::string> activeGuids;
    for (const auto &binding : m_authoringScreenMaterials)
        activeGuids.insert(binding.materialGuid);
    for (const auto &bindings : m_commandBindings) {
        for (const auto &binding : bindings) {
            if (!binding.materialGuid.empty())
                activeGuids.insert(binding.materialGuid);
        }
    }
    for (const auto &weak : m_completedSnapshots) {
        if (const auto snapshot = weak.lock()) {
            for (const auto &bindings : snapshot->m_data->bindings) {
                for (const auto &binding : bindings) {
                    if (!binding.materialGuid.empty())
                        activeGuids.insert(binding.materialGuid);
                }
            }
        }
    }
    std::vector<ShaderProgramKey> removedKeys;
    for (auto it = m_rejectedMaterialGenerations.begin(); it != m_rejectedMaterialGenerations.end();) {
        if (activeGuids.find(it->first) == activeGuids.end())
            it = m_rejectedMaterialGenerations.erase(it);
        else
            ++it;
    }
    for (auto it = m_resolvedMaterialPrograms.begin(); it != m_resolvedMaterialPrograms.end();) {
        if (activeGuids.find(it->first) != activeGuids.end()) {
            ++it;
            continue;
        }
        if (it->second.artifact)
            removedKeys.push_back(it->second.artifact->key);
        RetireMaterialDescriptor(it->first);
        it = m_resolvedMaterialPrograms.erase(it);
    }
    for (const auto &key : removedKeys) {
        const bool retained =
            std::any_of(m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(),
                        [&](const auto &entry) { return entry.second.artifact && entry.second.artifact->key == key; });
        if (!retained)
            RetireMaterialPipelineVariants(key);
    }
}

bool InxScreenUIRenderer::TryResolveMaterial(const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                                             rhi::GraphicsPipelineHandle &pipeline, rhi::BindGroupHandle &descriptor,
                                             const rhi::GraphicsRenderingSignature *target, bool alwaysOnTop)
{
    const size_t domainIndex = domain == ShaderProgramDomain::ScreenUI ? 0 : 1;
    const auto rejected = m_rejectedMaterialGenerations.find(binding.materialGuid);
    if (rejected != m_rejectedMaterialGenerations.end()) {
        const auto &failure = rejected->second[domainIndex];
        if (failure.generation == binding.generation &&
            (m_selectedSnapshot || failure.textureGuid.empty() ||
             m_materialTextureGenerationResolver(failure.textureGuid) == failure.textureGeneration))
            return false;
    }
    try {
        pipeline = GetMaterialPipeline(binding, domain, target, alwaysOnTop);
        descriptor = {};
        if (!binding.materialGuid.empty()) {
            const auto &artifact = m_resolvedMaterialPrograms.at(binding.materialGuid).artifact;
            if (artifact && !artifact->properties.empty()) {
                descriptor = GetMaterialDescriptor(binding, *artifact);
                if (!descriptor.IsValid())
                    return false;
            }
        }
        return true;
    } catch (const UIShaderMaterialError &error) {
        m_rejectedMaterialGenerations[binding.materialGuid][domainIndex] = {binding.generation, error.textureGuid,
                                                                            error.textureGeneration};
        INXLOG_ERROR(error.what(), ". This UI draw is disabled until the affected asset changes.");
        return false;
    }
}

rhi::GraphicsPipelineHandle InxScreenUIRenderer::GetMaterialPipeline(const UIShaderMaterialBinding &binding,
                                                                     ShaderProgramDomain domain,
                                                                     const rhi::GraphicsRenderingSignature *target,
                                                                     bool alwaysOnTop, bool prepareAsync)
{
    if (binding.materialGuid.empty())
        return domain == ShaderProgramDomain::ScreenUI ? GetScreenPipeline(target)
                                                       : GetWorldPipeline(*target, alwaysOnTop, prepareAsync);
    if (!binding.IsValid() || !m_materialProgramResolver)
        throw std::runtime_error("UI material binding has no valid GUID, generation or shader resolver");

    const auto resolveForDomain = [&] {
        auto artifact = m_materialProgramResolver(binding.materialGuid, binding.generation, domain);
        if (artifact && !artifact->IsValid())
            throw UIShaderMaterialError("UI material shader program is invalid for GUID " + binding.materialGuid);
        if (artifact && artifact->domain != domain)
            throw UIShaderMaterialError("UI material shader domain mismatch for GUID " + binding.materialGuid +
                                        ": expected " + ShaderProgramDomainName(domain) + ", got " +
                                        ShaderProgramDomainName(artifact->domain));
        if (artifact && artifact->usesBindlessTextureABI)
            throw UIShaderMaterialError("UI material shader cannot use the scene bindless texture ABI");
        return artifact;
    };

    // A retained draw command repeats across cameras and frames. Resolve its
    // immutable artifact once per material generation, not once per draw.
    auto cached = m_resolvedMaterialPrograms.find(binding.materialGuid);
    if (m_selectedSnapshot &&
        (cached == m_resolvedMaterialPrograms.end() || cached->second.generation != binding.generation))
        throw std::logic_error("Completed UI material was not sealed with its shader artifact");
    if (cached != m_resolvedMaterialPrograms.end() && cached->second.generation != binding.generation) {
        RetireMaterialDescriptor(binding.materialGuid);
        const ShaderProgramKey previousKey =
            cached->second.artifact ? cached->second.artifact->key : ShaderProgramKey{};
        m_resolvedMaterialPrograms.erase(cached);
        std::shared_ptr<const ShaderProgramArtifact> replacement;
        try {
            replacement = resolveForDomain();
        } catch (...) {
            const bool stillReferenced = std::any_of(
                m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(),
                [&](const auto &entry) { return entry.second.artifact && entry.second.artifact->key == previousKey; });
            if (previousKey.IsValid() && !stillReferenced)
                RetireMaterialPipelineVariants(previousKey);
            throw;
        }
        cached = m_resolvedMaterialPrograms
                     .emplace(binding.materialGuid, ResolvedMaterialProgram{binding.generation, m_materialRenderSerial,
                                                                            std::move(replacement)})
                     .first;
        const bool stillReferenced =
            std::any_of(m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(), [&](const auto &entry) {
                return entry.second.artifact && entry.second.artifact->key == previousKey;
            });
        if (previousKey.IsValid() && !stillReferenced)
            RetireMaterialPipelineVariants(previousKey);
    }
    if (cached == m_resolvedMaterialPrograms.end()) {
        auto artifact = resolveForDomain();
        cached = m_resolvedMaterialPrograms
                     .emplace(binding.materialGuid,
                              ResolvedMaterialProgram{binding.generation, m_materialRenderSerial, std::move(artifact)})
                     .first;
    }
    if (!m_selectedSnapshot && m_materialIdentityValidator &&
        cached->second.validatedRender != m_materialRenderSerial) {
        if (!m_materialIdentityValidator(binding.materialGuid, binding.generation)) {
            RetireMaterialDescriptor(binding.materialGuid);
            const ShaderProgramKey staleKey =
                cached->second.artifact ? cached->second.artifact->key : ShaderProgramKey{};
            m_resolvedMaterialPrograms.erase(cached);
            const bool stillReferenced = std::any_of(
                m_resolvedMaterialPrograms.begin(), m_resolvedMaterialPrograms.end(),
                [&](const auto &entry) { return entry.second.artifact && entry.second.artifact->key == staleKey; });
            if (staleKey.IsValid() && !stillReferenced)
                RetireMaterialPipelineVariants(staleKey);
            throw UIShaderMaterialError("UI material GUID was deleted or changed during retained rendering: " +
                                        binding.materialGuid);
        }
        cached->second.validatedRender = m_materialRenderSerial;
    }
    const auto &artifact = cached->second.artifact;
    if (!artifact)
        return domain == ShaderProgramDomain::ScreenUI ? GetScreenPipeline(target)
                                                       : GetWorldPipeline(*target, alwaysOnTop, prepareAsync);
    if (artifact->domain != domain)
        throw UIShaderMaterialError("UI material shader domain mismatch for GUID " + binding.materialGuid +
                                    ": expected " + ShaderProgramDomainName(domain) + ", got " +
                                    ShaderProgramDomainName(artifact->domain));
    if (artifact->usesBindlessTextureABI)
        throw UIShaderMaterialError("UI material shader cannot use the scene bindless texture ABI");
    if (m_ownedMaterialPrograms.insert(artifact->key).second && m_materialProgramAcquire) {
        try {
            m_materialProgramAcquire(artifact->key);
        } catch (...) {
            m_ownedMaterialPrograms.erase(artifact->key);
            throw;
        }
    }
    const bool world = domain == ShaderProgramDomain::WorldUI;
    MaterialPipelineKey pipelineKey{};
    pipelineKey.key = artifact->key;
    pipelineKey.domain = domain;
    pipelineKey.alwaysOnTop = alwaysOnTop;
    pipelineKey.target = target ? *target : DefaultTarget(world);
    auto &variant = m_materialPipelineVariants[pipelineKey];
    if (variant.handle.IsValid())
        return variant.handle;
    if (world && !prepareAsync)
        throw std::logic_error("World UI material pipeline was not prepared before recording");
    auto &preparation = variant.preparation;
    if (!preparation.publish) {
        auto &program = m_devicePrograms[artifact->key];
        if (!program) {
            const auto stages =
                SelectMaterialShaderEntries(*artifact, ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV);
            program = std::make_unique<DeviceShaderProgram>(*m_rhiDevice, stages, m_uiLayouts);
        }
        const auto descriptor = DescribeRasterPipeline(*program, pipelineKey.target, world, alwaysOnTop);
        if (prepareAsync) {
            preparation = m_rhiDevice->PrepareGraphicsPipeline(descriptor);
            if (!preparation.publish)
                throw UIShaderMaterialError("Vulkan rejected UI material pipeline preparation for GUID " +
                                            binding.materialGuid);
        } else {
            variant.handle = m_rhiDevice->CreateGraphicsPipeline(descriptor);
        }
    }
    if (preparation.publish) {
        if (!preparation.IsReady()) {
            if (prepareAsync)
                return {};
            JobSystem::Get().WaitPassiveCompletion(preparation.completion);
        }
        auto publish = std::exchange(preparation.publish, {});
        preparation.completion = {};
        variant.handle = publish();
    }
    if (!variant.handle.IsValid())
        throw UIShaderMaterialError("Vulkan rejected UI material shader pipeline for GUID " + binding.materialGuid);
    return variant.handle;
}

rhi::BindGroupHandle InxScreenUIRenderer::GetMaterialDescriptor(const UIShaderMaterialBinding &binding,
                                                                const ShaderProgramArtifact &artifact)
{
    if (artifact.properties.empty())
        return {};
    if (!m_materialAssetResolver || !m_materialTextureResolver || !m_materialTextureGenerationResolver ||
        !m_deletionQueue)
        throw std::logic_error("UI material descriptors require GUID asset, texture, and GPU retirement owners");
    const auto previous = m_materialDescriptors.find(binding.materialGuid);
    if (previous != m_materialDescriptors.end() && previous->second->generation == binding.generation &&
        previous->second->program == artifact.key) {
        auto &cached = *previous->second;
        if (m_selectedSnapshot || cached.validatedRender == m_materialRenderSerial)
            return cached.group;
        const bool texturesUnchanged =
            std::all_of(cached.textureVersions.begin(), cached.textureVersions.end(), [&](const auto &entry) {
                return entry.second != 0 && m_materialTextureGenerationResolver(entry.first) == entry.second;
            });
        if (texturesUnchanged) {
            cached.validatedRender = m_materialRenderSerial;
            return cached.group;
        }
    }

    const auto material = m_materialAssetResolver(binding.materialGuid, binding.generation);
    if (!material || material->IsDeleted() || material->GetVersion() != binding.generation)
        throw UIShaderMaterialError("UI material generation changed before descriptor publication: " +
                                    binding.materialGuid);
    InxMaterial values(*material);
    // Shader defaults belong to the draw snapshot, not to the authored asset generation.
    PrepareUIMaterialValues(values, artifact);

    uint32_t textureCount = 0;
    for (const auto &property : artifact.properties)
        if (property.textureSlot)
            textureCount = std::max(textureCount, *property.textureSlot + 1);
    if (textureCount > kUIMaterialTextureCapacity)
        throw UIShaderMaterialError("UI material exceeds the fixed texture descriptor capacity");
    std::vector<rhi::MaterialTextureResolution> textures(textureCount);
    std::vector<std::pair<std::string, uint64_t>> textureVersions;
    textureVersions.reserve(textureCount);
    for (const auto &property : artifact.properties) {
        if (!property.textureSlot)
            continue;
        const auto textureGuid = ResolveUIMaterialTextureGuid(values, property.name);
        auto resolved =
            m_materialTextureResolver(textureGuid, property.name, material->GetTextureSampler(property.name));
        if (resolved.status == rhi::MaterialTextureStatus::Pending) {
            m_commandCacheValid = false;
            if (previous != m_materialDescriptors.end() && previous->second->generation == binding.generation &&
                previous->second->program == artifact.key) {
                previous->second->validatedRender = m_materialRenderSerial;
                return previous->second->group;
            }
            return {};
        }
        if (resolved.status != rhi::MaterialTextureStatus::Ready || !resolved.gpuView ||
            !resolved.gpuView->GetView().IsValid() || !resolved.gpuView->GetSampler().IsValid())
            throw UIShaderMaterialError("UI material texture GUID did not publish a GPU image: " + textureGuid,
                                        textureGuid, m_materialTextureGenerationResolver(textureGuid));
        const uint64_t textureVersion = m_materialTextureGenerationResolver(textureGuid);
        if (textureVersion == 0)
            throw UIShaderMaterialError("UI material texture GUID has no published asset generation: " + textureGuid,
                                        textureGuid, 0);
        textures[*property.textureSlot] = std::move(resolved);
        textureVersions.emplace_back(textureGuid, textureVersion);
    }

    if (previous != m_materialDescriptors.end()) {
        auto &resource = *previous->second;
        bool sameTextures = resource.textures.size() == textures.size();
        if (sameTextures)
            for (size_t slot = 0; slot < textures.size(); ++slot) {
                const auto &a = resource.textures[slot].gpuView;
                const auto &b = textures[slot].gpuView;
                sameTextures = sameTextures && a == b &&
                               (!a || (a->GetView() == b->GetView() && a->GetSampler() == b->GetSampler()));
            }
        if (resource.generation == binding.generation && resource.program == artifact.key && sameTextures) {
            resource.textureVersions = std::move(textureVersions);
            resource.validatedRender = m_materialRenderSerial;
            return resource.group;
        }
    }

    auto resource = std::make_shared<UIMaterialDescriptor>();
    resource->generation = binding.generation;
    resource->program = artifact.key;
    resource->validatedRender = m_materialRenderSerial;
    resource->textures = std::move(textures);
    resource->textureVersions = std::move(textureVersions);
    rhi::BindGroupDesc group;
    group.layout = m_uiLayouts.front();
    if (artifact.materialBufferSize) {
        const auto linked = LinkShaderStages(
            SelectMaterialShaderEntries(artifact, ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV));
        const auto uniform = std::find_if(linked.resources.begin(), linked.resources.end(), [](const auto &entry) {
            return entry.set == 0 && entry.binding.binding == 0 &&
                   entry.binding.type == rhi::BindingType::UniformBuffer;
        });
        if (uniform != linked.resources.end()) {
            const uint64_t byteSize = (uniform->value.byteSize + 15u) & ~uint64_t{15u};
            std::vector<std::byte> bytes(byteSize);
            MaterialUniformLayout(uniform->value.fields).Write(bytes.data(), values);
            resource->uniform = m_rhiDevice->CreateBuffer(
                {byteSize, rhi::BufferUsageFlags::Uniform, rhi::BufferMemory::Upload, bytes.data(), byteSize});
            if (!resource->uniform.IsValid())
                throw std::runtime_error("UI material uniform buffer allocation failed");
            group.buffers[group.bufferCount++] = {0, rhi::BindingType::UniformBuffer, resource->uniform, 0, byteSize};
        }
    }

    for (uint32_t slot = 0; slot < resource->textures.size(); ++slot) {
        const auto &view = resource->textures[slot].gpuView;
        if (!view)
            continue;
        group.textures[group.textureCount++] = {1 + 2 * slot, rhi::BindingType::SampledTexture, view->GetView(), {}};
        group.textures[group.textureCount++] = {2 + 2 * slot, rhi::BindingType::Sampler, {}, view->GetSampler()};
    }
    resource->group = m_rhiDevice->CreateBindGroup(group);
    if (!resource->group.IsValid()) {
        ReleaseRetiringBuffer(*m_rhiDevice, resource->uniform, m_deletionQueue);
        throw std::runtime_error("UI material resource binding failed");
    }
    if (previous != m_materialDescriptors.end())
        RetireMaterialDescriptor(binding.materialGuid);
    const auto result = resource->group;
    m_materialDescriptors.emplace(binding.materialGuid, std::move(resource));
    return result;
}

// ============================================================================
// Buffer Management
// ============================================================================

InxScreenUIRenderer::ListBuffers &InxScreenUIRenderer::GeometryBuffers(ScreenUIList list, uint32_t frameSlot)
{
    const int index = ListIndex(list);
    // Capture freezes all poses. Completed geometry is written once and may
    // then be read concurrently by any slot.
    return m_selectedSnapshot ? m_selectedSnapshot->geometry[index] : m_frameBuffers[frameSlot][index];
}

bool InxScreenUIRenderer::EnsureBuffers(ListBuffers &buf, uint64_t vertexSize, uint64_t indexSize)
{
    const auto ensure = [this](rhi::BufferHandle &buffer, uint64_t &capacity, uint64_t required,
                               rhi::BufferUsageFlags usage) {
        if (required <= capacity)
            return true;
        const uint64_t byteSize = required + (required >> 1);
        const auto replacement = m_rhiDevice->CreateBuffer({byteSize, usage, rhi::BufferMemory::Upload});
        if (!replacement.IsValid())
            return false;
        ReleaseRetiringBuffer(*m_rhiDevice, buffer, m_deletionQueue);
        buffer = replacement;
        capacity = byteSize;
        return true;
    };
    return ensure(buf.vertexBuffer, buf.vertexBufferSize, vertexSize, rhi::BufferUsageFlags::Vertex) &&
           ensure(buf.indexBuffer, buf.indexBufferSize, indexSize, rhi::BufferUsageFlags::Index);
}

// ============================================================================
// Helpers
// ============================================================================

ImDrawList *InxScreenUIRenderer::GetDrawList(ScreenUIList list)
{
    if (m_recordingPacket) {
        const int index = ListIndex(list);
        auto &output = m_recordingPacket->m_data->lists[index];
        auto *&drawList = m_packetDrawLists[index];
        if (!output.used) {
            if (!drawList)
                drawList = IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData());
            ResetDrawListForFrame(*drawList, m_cachedWidth, m_cachedHeight, list != ScreenUIList::World);
            output.used = true;
        }
        return drawList;
    }
    if (list == ScreenUIList::Camera)
        return m_cameraDrawList;
    if (list == ScreenUIList::Overlay)
        return m_overlayDrawList;
    return m_worldDrawList;
}

bool InxScreenUIRenderer::HasSelectiveWorldOcclusion(uint32_t cullingMask, const Snapshot &snapshot) const
{
    SnapshotScope selected(*const_cast<InxScreenUIRenderer *>(this), snapshot);
    if (!m_initialized || !m_hasSelectiveWorldOcclusion)
        return false;
    return std::any_of(m_worldElementSpans.begin(), m_worldElementSpans.end(), [cullingMask](const auto &element) {
        return element.ignoredOccluderId != 0 && !element.alwaysOnTop && (element.layerMask & cullingMask) != 0;
    });
}

std::vector<InxScreenUIRenderer::WorldDepthRun>
InxScreenUIRenderer::GetWorldDepthRuns(const glm::mat4 &view, uint32_t cullingMask, const Snapshot &snapshot) const
{
    SnapshotScope selected(*const_cast<InxScreenUIRenderer *>(this), snapshot);
    const auto order = OrderWorldUIElements(m_worldElementSpans, view, cullingMask, kWorldUIPlacement);
    std::vector<WorldUIOcclusionPolicy> policies;
    policies.reserve(order.size());
    for (const auto &entry : order) {
        const auto &element = m_worldElementSpans[entry.index];
        policies.push_back({element.ignoredOccluderId, element.alwaysOnTop});
    }
    return BuildWorldUIOcclusionPlan(policies).runs;
}

bool InxScreenUIRenderer::PrepareWorldPipelines(const rhi::GraphicsRenderingSignature &target, const glm::mat4 &view,
                                                uint32_t cullingMask, uint32_t firstOrdinal, uint32_t endOrdinal,
                                                const Snapshot &snapshot)
{
    const auto &worldElements =
        snapshot ? static_cast<const CompletedSnapshot &>(*snapshot).m_data->worlds : m_worldElementSpans;
    if (!m_initialized || worldElements.empty())
        return true;
    if (!snapshot && m_fontTexturePublisher)
        m_fontTexturePublisher();
    SnapshotScope selected(*this, snapshot);
    if (!m_enabled || !HasCommands(ScreenUIList::World))
        return true;
    const auto order = OrderWorldUIElements(m_worldElementSpans, view, cullingMask, kWorldUIPlacement);
    const size_t end = std::min<size_t>(endOrdinal, order.size());
    if (firstOrdinal >= end)
        return true;
    bool ready = GetWorldPipeline(target, false, true).IsValid();
    const auto &bindings = m_commandBindings[ListIndex(ScreenUIList::World)];
    for (size_t ordinal = firstOrdinal; ordinal < end; ++ordinal) {
        const auto &element = m_worldElementSpans[order[ordinal].index];
        if (element.alwaysOnTop)
            ready &= GetWorldPipeline(target, true, true).IsValid();
        for (int index = element.commandStart; index < element.commandEnd; ++index) {
            if (static_cast<size_t>(index) >= bindings.size())
                continue;
            const auto &command = m_worldDrawList->CmdBuffer[index];
            if (!bindings[index].materialGuid.empty() && !command.UserCallback && command.ElemCount &&
                command.GetTexID())
                ready &=
                    PrepareMaterialPipeline(bindings[index], ShaderProgramDomain::WorldUI, target, element.alwaysOnTop);
        }
    }
    return ready;
}

void InxScreenUIRenderer::RenderWorld(rhi::CommandRecordingHandle command, uint32_t width, uint32_t height,
                                      const glm::mat4 &viewProjection, const rhi::GraphicsRenderingSignature &target,
                                      uint32_t frameSlot, uint32_t cullingMask,
                                      const std::array<rhi::BindGroupHandle, 2> &viewGroups, const glm::mat4 &view,
                                      const glm::mat4 &projection, const glm::mat4 &billboardView,
                                      uint32_t firstOrdinal, uint32_t endOrdinal, const Snapshot &snapshot)
{
    const auto cmdBuf = static_cast<VkCommandBuffer>(command.native);
    SnapshotScope selected(*this, snapshot);
    constexpr ScreenUIList list = ScreenUIList::World;
    constexpr int listIndex = 2;
    if (firstOrdinal == 0) {
        m_lastSubmittedDrawCounts[listIndex] = 0;
        m_lastSubmittedIndexCounts[listIndex] = 0;
    }
    if (!m_initialized || !m_worldPipeline.IsValid() || width == 0 || height == 0 || !m_enabled ||
        cmdBuf == VK_NULL_HANDLE)
        return;
    PruneUnusedMaterialPrograms();
    ++m_materialRenderSerial;
    if (m_worldElementStart >= 0)
        throw std::logic_error("World UI element submission was not closed before rendering");

    ImDrawList *drawList = m_worldDrawList;
    if (!drawList || drawList->VtxBuffer.Size == 0 || drawList->IdxBuffer.Size == 0)
        return;
    const auto order = OrderWorldUIElements(m_worldElementSpans, view, cullingMask, kWorldUIPlacement);
    const size_t first = std::min<size_t>(firstOrdinal, order.size());
    const size_t end = std::min<size_t>(endOrdinal, order.size());
    if (first >= end)
        return;
    const auto firstElement = order.begin() + first;
    const auto endElement = order.begin() + end;
    if (!m_selectedSnapshot && !RefreshFontTextureId(m_fontTextureId))
        return;
    auto &vertices = m_worldVertices;
    if (m_preparedRevision[listIndex] != m_geometryRevision[listIndex]) {
        if (m_worldElementSpans.empty() || m_worldElementSpans.front().vertexStart != 0 ||
            m_worldElementSpans.back().vertexEnd != drawList->VtxBuffer.Size) {
            throw std::logic_error("World UI vertices must belong to one explicit element");
        }
        for (size_t index = 1; index < m_worldElementSpans.size(); ++index) {
            if (m_worldElementSpans[index - 1].vertexEnd != m_worldElementSpans[index].vertexStart)
                throw std::logic_error("World UI element spans must be contiguous");
        }
        vertices.resize(static_cast<size_t>(drawList->VtxBuffer.Size));
        const auto &hdrRanges = m_worldHDRRanges;
        size_t hdrIndex = 0;
        size_t elementIndex = 0;
        for (int vertexIndex = 0; vertexIndex < drawList->VtxBuffer.Size; ++vertexIndex) {
            while (hdrIndex < hdrRanges.size() && vertexIndex >= hdrRanges[hdrIndex].vertexEnd)
                ++hdrIndex;
            while (elementIndex + 1 < m_worldElementSpans.size() &&
                   vertexIndex >= m_worldElementSpans[elementIndex].vertexEnd)
                ++elementIndex;

            float rgbScale = 1.0f;
            if (hdrIndex < hdrRanges.size() && vertexIndex >= hdrRanges[hdrIndex].vertexStart)
                rgbScale = hdrRanges[hdrIndex].rgbScale;

            const ImDrawVert &source = drawList->VtxBuffer[vertexIndex];
            const WorldElementSpan &element = m_worldElementSpans[elementIndex];
            // UI +X follows Transform +X; UI +Y points down while the world +Y
            // axis points up. This keeps world UI manipulation identical to
            // ordinary scene objects without introducing a second pose.
            const size_t elementVertex = static_cast<size_t>(vertexIndex - element.vertexStart);
            const float depth = element.vertexDepths[elementVertex];
            const glm::vec4 local((source.pos.x - element.pivotX) / kWorldUILogicalPixelsPerUnit,
                                  -(source.pos.y - element.pivotY) / kWorldUILogicalPixelsPerUnit,
                                  depth / kWorldUILogicalPixelsPerUnit, 1.0f);
            const glm::vec4 world = element.localToWorld * local;
            WorldGPUVertex &vertex = vertices[static_cast<size_t>(vertexIndex)];
            vertex.position = {world.x, world.y, world.z};
            const glm::vec3 anchor = glm::vec3(element.localToWorld[3]);
            vertex.anchor[0] = anchor.x;
            vertex.anchor[1] = anchor.y;
            vertex.anchor[2] = anchor.z;
            vertex.localOffset = {local.x, local.y, local.z};
            vertex.policy = float((element.billboard ? WorldUIBillboard : 0u) |
                                  (element.constantScreenSize ? WorldUIConstantScreenSize : 0u));
            vertex.uv = {source.uv.x, source.uv.y};
            vertex.localPosition = {source.pos.x, source.pos.y};
            const ImVec4 color = ImGui::ColorConvertU32ToFloat4(source.col);
            vertex.color[0] = color.x * rgbScale;
            vertex.color[1] = color.y * rgbScale;
            vertex.color[2] = color.z * rgbScale;
            vertex.color[3] = color.w;
        }
        m_preparedRevision[listIndex] = m_geometryRevision[listIndex];
        ++m_geometryStats[listIndex].preparations;
    }

    const VkDeviceSize vertexBytes = vertices.size() * sizeof(WorldGPUVertex);
    ListBuffers &buffers = GeometryBuffers(list, frameSlot);
    if (!UploadGeometry(buffers, list, vertices.data(), static_cast<size_t>(vertexBytes)))
        return;

    const auto depthPipeline = GetWorldPipeline(target, false);
    const bool hasTopElement =
        std::any_of(firstElement, endElement, [](const auto &entry) { return entry.alwaysOnTop; });
    const auto topPipeline = hasTopElement ? GetWorldPipeline(target, true) : rhi::GraphicsPipelineHandle{};
    auto *vkDevice = static_cast<vk::VulkanRhiDevice *>(m_rhiDevice);
    vk::VulkanGraphicsCommandContext recording;
    const auto commands = vkDevice->MakeGraphicsCommandEncoder(recording, cmdBuf);
    rhi::GraphicsPipelineHandle lastPipeline;
    commands.BindVertexBuffer(0, buffers.vertexBuffer);
    commands.BindIndexBuffer(buffers.indexBuffer, kUIIndexFormat);
    commands.SetScissor(0, 0, width, height);
    VkDescriptorSet lastDescriptor = VK_NULL_HANDLE;
    rhi::BindGroupHandle lastMaterialDescriptor;
    uint32_t submittedDraws = 0;
    uint64_t submittedIndices = 0;

    // The camera matrix is shared by every draw, while authored material
    // values are command-local.  Push the complete block for each draw so
    // World UI consumes the same material contract as Screen UI.
    const bool hasBillboard = std::any_of(
        firstElement, endElement, [&](const auto &entry) { return m_worldElementSpans[entry.index].billboard; });
    const bool hasConstantSize = std::any_of(firstElement, endElement, [&](const auto &entry) {
        return m_worldElementSpans[entry.index].constantScreenSize;
    });
    const glm::mat4 cameraToWorld = hasBillboard ? glm::inverse(billboardView) : glm::mat4(1.0f);
    const glm::vec4 cameraRight(glm::vec3(cameraToWorld[0]), 0.0f);
    const glm::vec4 cameraUp(glm::vec3(cameraToWorld[1]), 0.0f);
    const float screenPixelScale =
        hasConstantSize ? 2.0f / (std::max(std::abs(projection[1][1]), 1e-6f) * float(height)) : 0.0f;
    const auto drawCommand = [&](const ImDrawCmd &command, int commandIndex, bool alwaysOnTop) {
        if (command.ElemCount == 0)
            return;
        VkDescriptorSet descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(command.GetTexID()));
        if (descriptor == VK_NULL_HANDLE)
            return;
        const auto binding = (commandIndex >= 0 && static_cast<size_t>(commandIndex) <
                                                       m_commandBindings[ListIndex(ScreenUIList::World)].size())
                                 ? m_commandBindings[ListIndex(ScreenUIList::World)][static_cast<size_t>(commandIndex)]
                                 : UIShaderMaterialBinding{};
        auto pipeline = alwaysOnTop ? topPipeline : depthPipeline;
        rhi::BindGroupHandle materialDescriptor;
        if (!binding.materialGuid.empty() && !TryResolveMaterial(binding, ShaderProgramDomain::WorldUI, pipeline,
                                                                 materialDescriptor, &target, alwaysOnTop))
            return;
        if (pipeline != lastPipeline) {
            commands.BindPipeline(pipeline);
            if (!lastPipeline.IsValid()) {
                commands.BindGroup(pipeline, 1, viewGroups[0]);
                commands.BindGroup(pipeline, 2, viewGroups[1]);
            }
            lastPipeline = pipeline;
        }
        if (!ValidateTextureUsage(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(descriptor))))
            return;
        if (descriptor != lastDescriptor) {
            vkDevice->BindExternalGraphicsGroup(recording, 3, descriptor);
            lastDescriptor = descriptor;
        }
        if (materialDescriptor.IsValid() && materialDescriptor != lastMaterialDescriptor) {
            commands.BindGroup(pipeline, 0, materialDescriptor);
            lastMaterialDescriptor = materialDescriptor;
        }
        WorldUIPushConstants constants{};
        constants.viewProjection = viewProjection;
        constants.materialColor =
            glm::vec4(binding.baseColor[0], binding.baseColor[1], binding.baseColor[2], binding.baseColor[3]);
        constants.alphaClipEnabled = binding.alphaClipEnabled ? 1.0f : 0.0f;
        constants.alphaClipThreshold = binding.alphaClipThreshold;
        constants.cameraRight = cameraRight;
        constants.cameraUp = cameraUp;
        constants.screenScale[0] = screenPixelScale;
        commands.PushConstants(pipeline, kUIRootStages, sizeof(constants), &constants);
        commands.DrawIndexed(command.ElemCount, 1, command.IdxOffset, static_cast<int32_t>(command.VtxOffset));
        ++submittedDraws;
        submittedIndices += command.ElemCount;
    };
    // Merge only consecutive index ranges after spatial sorting. Texture and
    // base vertex remain identical; primitive/blend order is preserved. World
    // UI ignores canvas clips, so ClipRect cannot be a batch boundary here.
    ImDrawCmd pending{};
    int pendingCommandIndex = -1;
    UIShaderMaterialBinding pendingBinding{};
    bool pendingAlwaysOnTop = false;
    for (auto entry = firstElement; entry != endElement; ++entry) {
        const WorldElementSpan &element = m_worldElementSpans[entry->index];
        if (element.commandStart < 0 || element.commandEnd > drawList->CmdBuffer.Size)
            throw std::logic_error("World UI element command span is invalid");
        for (int commandIndex = element.commandStart; commandIndex < element.commandEnd; ++commandIndex) {
            const auto &command = drawList->CmdBuffer[commandIndex];
            if (command.UserCallback || !command.ElemCount)
                continue;
            const auto binding =
                static_cast<size_t>(commandIndex) < m_commandBindings[ListIndex(ScreenUIList::World)].size()
                    ? m_commandBindings[ListIndex(ScreenUIList::World)][static_cast<size_t>(commandIndex)]
                    : UIShaderMaterialBinding{};
            if (pending.ElemCount && pending.IdxOffset + pending.ElemCount == command.IdxOffset &&
                pending.VtxOffset == command.VtxOffset && pending.GetTexID() == command.GetTexID() &&
                pendingBinding == binding && pendingAlwaysOnTop == element.alwaysOnTop) {
                pending.ElemCount += command.ElemCount;
            } else {
                drawCommand(pending, pendingCommandIndex, pendingAlwaysOnTop);
                pending = command;
                pendingCommandIndex = commandIndex;
                pendingBinding = binding;
                pendingAlwaysOnTop = element.alwaysOnTop;
            }
        }
    }
    drawCommand(pending, pendingCommandIndex, pendingAlwaysOnTop);
    m_lastSubmittedDrawCounts[listIndex] += submittedDraws;
    m_lastSubmittedIndexCounts[listIndex] += submittedIndices;
}

std::vector<std::shared_ptr<rhi::RenderTexture>>
InxScreenUIRenderer::GetRenderTextureReads(ScreenUIList list, uint32_t cullingMask, const Snapshot &snapshot) const
{
    SnapshotScope selected(*const_cast<InxScreenUIRenderer *>(this), snapshot);
    std::vector<std::shared_ptr<rhi::RenderTexture>> reads;
    const auto *drawList = GetDrawList(list);
    if (!m_enabled || !drawList || !m_renderTextureResolver ||
        (m_selectedSnapshot && m_selectedSnapshot->renderTextures.empty()))
        return reads;
    const auto add = [&](int index) {
        const auto &command = drawList->CmdBuffer[index];
        if (!command.ElemCount || command.UserCallback)
            return;
        const auto textureId = static_cast<uint64_t>(command.GetTexID());
        const auto retained = m_selectedSnapshot ? m_selectedSnapshot->renderTextures.find(textureId)
                                                 : decltype(m_selectedSnapshot->renderTextures)::const_iterator{};
        auto texture = m_selectedSnapshot
                           ? (retained == m_selectedSnapshot->renderTextures.end() ? nullptr : retained->second)
                           : m_renderTextureResolver(textureId);
        if (texture && std::find(reads.begin(), reads.end(), texture) == reads.end())
            reads.push_back(std::move(texture));
    };
    if (list == ScreenUIList::World) {
        for (const auto &element : m_worldElementSpans) {
            if ((element.layerMask & cullingMask) != 0) {
                for (int index = element.commandStart; index < element.commandEnd; ++index)
                    add(index);
            }
        }
    } else {
        for (int index = 0; index < drawList->CmdBuffer.Size; ++index)
            add(index);
    }
    return reads;
}

std::shared_ptr<const rhi::RenderTextureGeneration>
InxScreenUIRenderer::GetRenderTextureReadGeneration(const std::shared_ptr<rhi::RenderTexture> &texture,
                                                    const Snapshot &snapshot) const
{
    if (!snapshot)
        return texture->Acquire();
    const auto &generations = static_cast<const CompletedSnapshot &>(*snapshot).m_data->generations;
    const auto found = generations.find(texture.get());
    if (found == generations.end())
        throw std::logic_error("UI texture dependency is absent from its completed publication");
    return found->second;
}

const ImDrawList *InxScreenUIRenderer::GetDrawList(ScreenUIList list) const
{
    if (list == ScreenUIList::Camera)
        return m_cameraDrawList;
    if (list == ScreenUIList::Overlay)
        return m_overlayDrawList;
    return m_worldDrawList;
}

} // namespace infernux
