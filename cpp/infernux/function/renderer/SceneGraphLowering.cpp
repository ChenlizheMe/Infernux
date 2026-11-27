#include "SceneRenderGraph.h"

#include "Frustum.h"
#include "FullscreenRenderer.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderGraphFullscreen.h"
#include "RenderGraphTransfer.h"
#include "RenderSurfaceRecords.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneRenderTarget.h"
#include "VkSceneMeshVisibility.h"
#include "gui/InxScreenUIRenderer.h"
#include "gui/WorldUIDepthReplay.h"
#include "particle/ParticleGpuBounds.h"
#include "particle/ParticleGpuCuller.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "particle/ParticleGpuSorter.h"
#include "raytracing/RayWorldMaterials.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkRenderUtils.h"
#include "vk/VulkanRhiDevice.h"

#include <algorithm>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/error/InxError.h>
#include <cstring>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/scene/Camera.h>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

void SceneRenderGraph::ValidateFullscreenHistories(const FullscreenProgram &program,
                                                   const FullscreenParameters &parameters,
                                                   const GraphCommandDesc &command, const GraphPassDesc &pass,
                                                   const RenderGraphDescription &graph)
{
    if (parameters.histories.empty())
        return;
    const auto schema = nlohmann::json::parse(program.schema);
    std::vector<std::string> inputNames;
    for (const auto &input : schema.at("inputs"))
        inputNames.push_back(input.at("name").get<std::string>());
    ResolveGraphFullscreenSources(graph, pass, command, inputNames, parameters);
}

// ---------------------------------------------------------------------------
// BuildRenderGraph helpers
// ---------------------------------------------------------------------------

bool SceneRenderGraph::RegisterGraphTextures(uint32_t width, uint32_t height,
                                             const std::vector<GraphAssetTexture> &assetTextures,
                                             std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles)
{
    // Camera post processing uses viewport-local images. Overlay UI and its
    // following display-space effects operate on the composited full output.
    // Allocate a tail-only intermediate in that domain from its first writer,
    // rather than stretching a small camera texture over the screen later.
    std::unordered_set<std::string> screenTextures;
    if (m_viewportGeneration && m_screenUIOutput) {
        std::unordered_set<std::string> writtenTextures;
        bool screenDomain = false;
        for (const auto &pass : m_pythonGraphDesc.passes) {
            const auto *command = pass.PrimaryCommand();
            if (command && command->type == GraphCommandType::DrawScreenUI && command->screenUIList != 0)
                screenDomain = true;
            const auto rememberWrite = [&](const std::string &name) {
                if (!name.empty() && writtenTextures.insert(name).second && screenDomain)
                    screenTextures.insert(name);
            };
            for (const auto &[slot, name] : pass.writeColors)
                rememberWrite(name);
            rememberWrite(pass.writeDepth);
            rememberWrite(pass.resolveColor);
            if (command && command->CopiesToTexture())
                rememberWrite(command->destinationResource);
        }
    }
    std::unordered_map<std::string, ImportedTextureBinding> bindings;
    m_drawTextureInputs.clear();
    for (const auto &tex : m_pythonGraphDesc.textures) {
        if (tex.role != GraphTextureRole::Persistent)
            continue;
        const auto generation = tex.AcquireRenderTextureGeneration();
        const auto attachments = m_renderGraph->ImportRenderTexture(tex.name, generation);
        const auto *image = ResolveGraphTextureAttachment(*generation, tex.attachment);
        const auto handle = tex.attachment == GraphTextureAttachment::Depth ? attachments.depth
                            : tex.attachment == GraphTextureAttachment::Resolve && attachments.resolve.IsValid()
                                ? attachments.resolve
                                : attachments.color;
        customRTHandles[tex.name] = handle;
        bindings.emplace(tex.name, ImportedTextureBinding{image->GetTexture(), image->GetSampler(), image->GetFormat(),
                                                          generation->revision, 0, image, image->GetView(), generation});
    }
    const auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    m_graphTexturePublications.reserve(assetTextures.size());
    for (const auto &[descriptor, publication, contentGeneration] : assetTextures) {
        const auto &tex = *descriptor;
        if (!publication || !publication->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' (GUID ", tex.assetGuid,
                         ") could not be resolved");
            return false;
        }
        if (publication->GetViewDesc().dimension != tex.SampledViewDimension()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name,
                         "' changed dimension after the graph was authored");
            return false;
        }
        rhi::TextureDesc description;
        if (!device.GetTextureDesc(publication->GetTexture(), description)) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' has no resident description");
            return false;
        }
        const auto handle = m_renderGraph->ImportTexture(tex.name, publication->GetTexture(), publication->GetView(),
                                                         rhi::ToVkFormat(description.format), description.width,
                                                         description.height, rhi::ToVkSampleCount(description.samples),
                                                         description.depthOrLayers, tex.isVolume);
        if (!handle.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' could not be imported");
            return false;
        }
        m_graphTexturePublications.push_back(publication);
        m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                               rhi::PipelineStage::FragmentShader);
        customRTHandles[tex.name] = handle;
        bindings.emplace(tex.name, ImportedTextureBinding{publication->GetTexture(), publication->GetSampler(),
                                                          publication->GetFormat(), publication->GetRevision(),
                                                          contentGeneration, nullptr, publication->GetView(),
                                                          publication});
    }
    const bool sourceReplaced = std::any_of(bindings.begin(), bindings.end(), [&](const auto &entry) {
        const auto previous = m_importedTextureBindings.find(entry.first);
        return previous != m_importedTextureBindings.end() && previous->second != entry.second;
    });
    // A pending file or upload leaves the previously bound history untouched.
    if (sourceReplaced)
        InvalidateTemporalHistory();
    m_importedTextureBindings = std::move(bindings);
    for (const auto &read : m_materialTextureReads) {
        m_drawTextureInputs[read.passName].push_back(read.generation);
    }
    // Camera depth belongs to the view. The graph allocates frame-local textures
    // after scheduling their uses.
    for (const auto &tex : m_pythonGraphDesc.textures) {
        if (tex.IsViewDepth()) {
            customRTHandles[tex.name] = m_importedDepthTarget;
        } else if (tex.role == GraphTextureRole::Transient) {
            const bool screenDomain = screenTextures.find(tex.name) != screenTextures.end();
            const auto [texW, texH] =
                tex.ResolveExtent(screenDomain ? m_viewport.Output()->description.width : width,
                                  screenDomain ? m_viewport.Output()->description.height : height);
            const uint32_t requestedSamples =
                tex.samples == 0 ? static_cast<uint32_t>(m_sceneTarget->GetMsaaSampleCount()) : tex.samples;
            vk::ResourceHandle handle = m_renderGraph->RegisterTransientTexture(
                tex.name, texW, texH, rhi::ToVkFormat(tex.format),
                rhi::ToVkSampleCount(ToRhiSampleCount(static_cast<int>(requestedSamples))), true);
            customRTHandles[tex.name] = handle;
        }
    }
    return true;
}

void SceneRenderGraph::PrepareFullscreenPasses()
{
    auto view = m_renderView;
    view.samples = rhi::FromVkSampleCount(m_sceneTarget->GetMsaaSampleCount());
    const auto &passes = m_pythonGraphDesc.passes;
    if (m_fullscreenPassPipelines.size() == passes.size() && m_fullscreenPipelineView.samples == view.samples &&
        m_fullscreenPipelineView.colorFormat == view.colorFormat &&
        m_fullscreenPipelineView.depthFormat == view.depthFormat)
        return;

    const auto cache = m_vkCore->GetFullscreenPipelineCache();
    std::vector<std::shared_ptr<FullscreenPipeline>> prepared(passes.size());
    for (size_t index = 0; index < passes.size(); ++index) {
        const auto &pass = passes[index];
        const auto *command = pass.PrimaryCommand();
        if (pass.type != GraphPassType::Raster || !command || command->type != GraphCommandType::FullscreenQuad)
            continue;
        const auto attachments = ResolveMaterialPass(m_pythonGraphDesc, pass, view);
        prepared[index] =
            cache->PreparePipeline(GraphFullscreenPipelineKey(pass, *command, attachments, command->fullscreenProgram));
    }
    m_fullscreenPipelineView = view;
    m_fullscreenPassPipelines = std::move(prepared);
}

void SceneRenderGraph::BuildRenderGraph(bool buffersPrepared, const std::vector<GraphAssetTexture> &assetTextures)
{
    if (m_hasPythonGraph && !m_pythonGraphValid) {
        m_graphBuilt = false;
        return;
    }
    if (!m_renderGraph || !m_sceneTarget || !m_vkCore) {
        INXLOG_WARN("SceneRenderGraph::BuildRenderGraph - Missing required components");
        return;
    }

    RetireImportedTextureAssets();
    m_sceneDepthResolver.RetireBindings(m_vkCore->GetRetirementQueue());
    m_renderGraph->Reset();
    m_pendingFullscreenPipelines.clear();
    m_particlePipelinePasses.clear();
    m_graphBuilt = false;
    m_authorPassIndices.clear();
    m_graphWorkTransientTextures.clear();
    m_authorShaderGuids.clear();
    m_executedEventPasses.clear();
    m_graphBufferImports.clear();
    m_materialBufferImports.clear();
    if (!ProveGraphBufferContents())
        return;
    if (!buffersPrepared && !PrepareGraphBuffers()) {
        if (m_graphStorageDeferred)
            RetireWorkInstances();
        return;
    }
    DeclareMeshVisibility();
    m_committedShadowContentSignature = 0;
    m_pendingShadowContentSignature = 0;
    m_shadowAtlasValid = false;
    m_shadowAtlasUpdateRequired = true;
    m_renderView.color = {};
    m_renderView.depth = {};
    m_renderView.motion = {};
    // The renderer has waited only for the current frame slot. Clear both
    // geometry and particle views for that slot before retiring graph-owned
    // shadow images; the other slot is republished after its own fence.
    const uint32_t currentFrame = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &currentViewFrame = m_perViewFrames[currentFrame];
    if (currentViewFrame.GeometrySet() != VK_NULL_HANDLE)
        m_vkCore->ClearPerViewShadowMap(currentViewFrame.GeometrySet());
    if (currentViewFrame.ParticleSet() != VK_NULL_HANDLE)
        m_vkCore->ClearPerViewShadowMap(currentViewFrame.ParticleSet());
    if (currentViewFrame.EditorOverlaySet() != VK_NULL_HANDLE)
        m_vkCore->ClearPerViewShadowMap(currentViewFrame.EditorOverlaySet());
    currentViewFrame.shadowBinding = {};

    // Graph topology and material pipeline compatibility are independent.
    // Effect-stack edits commonly rebuild transient graph resources while the
    // attachment formats and sample count remain unchanged. Material pass
    // descriptors already key their cache by compile target, formats, samples
    // and render state; invalidating every material here discarded valid GPU
    // pipelines and made a runtime effect/pipeline switch compile the whole
    // scene again. True compatibility changes (currently MSAA publication)
    // are handled transactionally by MaterialPipelineManager itself.

    m_graphBuilt = false;
    m_shadowMapInputHandle = {};
    m_visibleRendererList = {};
    m_shadowRendererList = {};

    const auto retireCuller = [this](std::shared_ptr<particle::ParticleGpuCuller> culler) {
        if (!culler)
            return;
        m_vkCore->GetRetirementQueue().Retire([culler = std::move(culler)]() mutable { culler.reset(); });
    };
    const auto retireSorter = [this](std::shared_ptr<particle::ParticleGpuSorter> sorter) {
        if (sorter)
            m_vkCore->GetRetirementQueue().Retire([sorter = std::move(sorter)]() mutable { sorter.reset(); });
    };
    particle::ParticleGpuDrawRegistry::SnapshotHandle particleSnapshot;
    if (m_particleDrawRegistry) {
        particleSnapshot = m_particleDrawRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(),
                                                                  std::numeric_limits<int32_t>::max());
    }
    const particle::ParticleGpuDrawRegistry::SnapshotEntries emptyParticleEntries;
    const auto &particleEntries = particleSnapshot ? *particleSnapshot : emptyParticleEntries;
    std::unordered_set<uint64_t> activeCullers;
    activeCullers.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        if (!entry.cullProgram || !entry.cullProgram->IsValid())
            continue;
        activeCullers.insert(entry.id);
        auto existing = m_particleCullers.find(entry.id);
        if (existing != m_particleCullers.end() && existing->second && existing->second->Capacity() == entry.capacity &&
            existing->second->VertexCount() == entry.renderer->VertexCount() &&
            existing->second->VisibilityBuffer() == entry.visibility &&
            existing->second->SourceIndirectBuffer() == entry.indirectArguments &&
            existing->second->SourceIndexBuffer() == entry.renderIndices &&
            existing->second->BoundsBuffer() == entry.bounds &&
            existing->second->SimulationControlBuffer() == entry.simulationControl &&
            existing->second->Mode() == entry.cullMode) {
            continue;
        }

        auto culler = std::make_shared<particle::ParticleGpuCuller>();
        particle::GpuParticleCullerDesc desc;
        desc.capacity = entry.capacity;
        desc.vertexCount = entry.renderer->VertexCount();
        desc.visibility = entry.visibility;
        desc.ribbonInstances = entry.instances;
        desc.sourceIndirectArguments = entry.indirectArguments;
        desc.sourceIndices = entry.renderIndices;
        desc.bounds = entry.bounds;
        desc.simulationControl = entry.simulationControl;
        desc.mode = entry.cullMode;
        desc.program = entry.cullProgram->View();
        desc.programCache = entry.computePrograms.get();
        if (!culler->Create(m_vkCore->GetDeviceContext().GetRhiDevice(), desc)) {
            INXLOG_ERROR("SceneRenderGraph: failed to create per-view culler for GPU particle output ", entry.id);
            activeCullers.erase(entry.id);
            continue;
        }
        if (existing != m_particleCullers.end()) {
            retireCuller(std::move(existing->second));
            existing->second = std::move(culler);
        } else {
            m_particleCullers.emplace(entry.id, std::move(culler));
        }
    }
    for (auto it = m_particleCullers.begin(); it != m_particleCullers.end();) {
        if (activeCullers.find(it->first) != activeCullers.end()) {
            ++it;
            continue;
        }
        retireCuller(std::move(it->second));
        it = m_particleCullers.erase(it);
    }

    std::unordered_set<uint64_t> activeSorters;
    activeSorters.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        if (entry.semantics.sortMode == particle::ParticleSortMode::None)
            continue;
        const auto cullerIt = m_particleCullers.find(entry.id);
        if (cullerIt == m_particleCullers.end() || !cullerIt->second || !cullerIt->second->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: sorted GPU particle output ", entry.id, " has no valid per-view culler");
            continue;
        }
        if (!entry.sortProgram || !entry.sortProgram->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: sorted GPU particle output ", entry.id, " has no valid sorting program");
            continue;
        }
        const auto &culler = cullerIt->second;
        activeSorters.insert(entry.id);
        auto existing = m_particleSorters.find(entry.id);
        if (existing != m_particleSorters.end() && existing->second && existing->second->Capacity() == entry.capacity &&
            existing->second->VisibilityBuffer() == entry.visibility &&
            existing->second->IndirectBuffer() == culler->DrawIndirectBuffer() &&
            existing->second->SourceIndexBuffer() == culler->VisibleIndexBuffer() &&
            existing->second->DispatchBuffer() == culler->SortDispatchBuffer()) {
            continue;
        }

        auto sorter = std::make_shared<particle::ParticleGpuSorter>();
        particle::GpuParticleSorterDesc desc;
        desc.capacity = entry.capacity;
        desc.visibility = entry.visibility;
        desc.indirectArguments = culler->DrawIndirectBuffer();
        desc.sourceIndices = culler->VisibleIndexBuffer();
        desc.dispatchArguments = culler->SortDispatchBuffer();
        desc.program = entry.sortProgram->View();
        desc.programCache = entry.computePrograms.get();
        if (!sorter->Create(m_vkCore->GetDeviceContext().GetRhiDevice(), desc)) {
            INXLOG_ERROR("SceneRenderGraph: failed to create per-view sorter for GPU particle output ", entry.id);
            activeSorters.erase(entry.id);
            continue;
        }
        if (existing != m_particleSorters.end()) {
            retireSorter(std::move(existing->second));
            existing->second = std::move(sorter);
        } else {
            m_particleSorters.emplace(entry.id, std::move(sorter));
        }
    }
    for (auto it = m_particleSorters.begin(); it != m_particleSorters.end();) {
        if (activeSorters.find(it->first) != activeSorters.end()) {
            ++it;
            continue;
        }
        retireSorter(std::move(it->second));
        it = m_particleSorters.erase(it);
    }

    // All outputs participate, including shadow draws using their source
    // indices. A view owns the globals shared by every frame and light face.
    std::unordered_set<uint64_t> activeOutputs;
    activeOutputs.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        activeOutputs.insert(entry.id);
        const auto culler = m_particleCullers.find(entry.id);
        const auto sorter = m_particleSorters.find(entry.id);
        const auto indices = sorter != m_particleSorters.end()   ? sorter->second->SortedIndices()
                             : culler != m_particleCullers.end() ? culler->second->VisibleIndexBuffer()
                                                                 : entry.renderIndices;
        auto [binding, inserted] =
            m_particleViewBindings.try_emplace(entry.id, ParticleViewBinding{entry.renderer, indices});
        if (!inserted && (binding->second.renderer != entry.renderer || binding->second.indices != indices)) {
            ReleaseParticleView(binding->second.renderer);
            binding->second = {entry.renderer, indices};
        }
    }
    for (auto binding = m_particleViewBindings.begin(); binding != m_particleViewBindings.end();) {
        if (activeOutputs.find(binding->first) != activeOutputs.end()) {
            ++binding;
        } else {
            ReleaseParticleView(binding->second.renderer);
            binding = m_particleViewBindings.erase(binding);
        }
    }

    m_backbufferDirtySinceResolve = true;
    if (!m_hasPythonGraph) {
        return;
    }

    ImportSceneTargetResources();
    m_visibleRendererList = m_renderGraph->ImportRendererList("VisibleRenderers", &m_cachedRenderers);
    m_shadowRendererList = m_renderGraph->ImportRendererList("ShadowRenderers", &m_cachedShadowRenderers);

    std::unordered_map<std::string, vk::ResourceHandle> customRTHandles;
    std::unordered_map<std::string, vk::ResourceHandle> bufferHandles;
    struct FrameBufferBinding
    {
        std::array<vk::ResourceHandle, EngineConfig::kFrameSlotCapacity> handles{};
        uint64_t byteSize = 0;
    };
    std::array<FrameBufferBinding, static_cast<size_t>(GraphFrameBuffer::Count)> frameBufferBindings;
    if (!m_pythonGraphDesc.passes.empty() && !RegisterGraphTextures(m_width, m_height, assetTextures, customRTHandles))
        return;
    ImportTemporalHistoryResources(customRTHandles);
    if (!m_pythonGraphDesc.passes.empty()) {
        std::unordered_map<std::string, const GraphTextureDesc *> texDescMap;
        for (const auto &tex : m_pythonGraphDesc.textures) {
            texDescMap[tex.name] = &tex;
        }

        const auto importFrameBuffer = [&](FrameBufferBinding &binding, uint32_t frameIndex, const std::string &name,
                                           rhi::BufferHandle buffer, uint64_t byteSize) {
            binding.byteSize = std::max(binding.byteSize, byteSize);
            m_renderGraph->AddComputePass(name, [&, frameIndex, name, buffer, byteSize](vk::PassBuilder &builder) {
                const auto handle = builder.ImportBuffer(name, buffer, byteSize);
                binding.handles[frameIndex] = handle;
                m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::HostWrite,
                                                       rhi::PipelineStage::Host);
                builder.ReadStorageBuffer(handle, rhi::PipelineStage::FragmentShader);
                return [](vk::RenderContext &) {};
            });
        };
        m_worldSurfaceBuffer.reset();
        m_worldSurfaceHandle = {};
        m_worldRayHandles = {};
        for (const auto &description : m_pythonGraphDesc.buffers) {
            if (!description.HasFrameBuffer())
                continue;
            auto &binding = frameBufferBindings[static_cast<size_t>(description.frameBuffer)];
            if (description.frameBuffer == GraphFrameBuffer::ViewLights) {
                for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
                    const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
                    importFrameBuffer(binding, frameIndex, "View/LightList/Frame" + std::to_string(frameIndex),
                                      lights.buffer, lights.capacityBytes);
                }
            } else if (description.frameBuffer == GraphFrameBuffer::WorldRayGeometry ||
                       description.frameBuffer == GraphFrameBuffer::WorldRayMeshes) {
                const auto index = description.frameBuffer == GraphFrameBuffer::WorldRayMeshes ? 1u : 0u;
                const auto &page = m_worldRayBuffers[index];
                if (!page)
                    throw std::logic_error("A World ray geometry view must bind its frozen input before graph build");
                importFrameBuffer(binding, 0, description.name, page->GetBuffer(), page->GetByteSize());
                m_worldRayHandles[index] = binding.handles[0];
            } else if (description.frameBuffer == GraphFrameBuffer::WorldRayLitMaterials) {
                const auto &table = m_worldRayMaterial->materials;
                importFrameBuffer(binding, 0, description.name, table->GetBuffer(), table->GetByteSize());
            } else {
                if (!m_worldSurfaceRecords)
                    throw std::runtime_error("Surface records require an acquired RenderWorld");
                m_worldSurfaceBuffer = m_worldSurfaceRecords->Acquire(m_vkCore->GetDeviceContext().GetRhiDevice());
                importFrameBuffer(binding, 0, "World/SurfaceRecords", m_worldSurfaceBuffer->GetBuffer(),
                                  m_worldSurfaceBuffer->GetByteSize());
                m_worldSurfaceHandle = binding.handles[0];
            }
        }

        const auto &sortedPasses = m_pythonGraphDesc.passes;

        const uint32_t cameraWorldUIMask = m_cachedCameraView.cullingMask;
        std::unordered_map<std::string, WorldUIDepthReplay> worldUIOpaqueSources;
        for (const auto &candidate : sortedPasses) {
            const auto *candidateCommand = candidate.PrimaryCommand();
            if (!candidateCommand || candidateCommand->type != GraphCommandType::DrawWorldUI || !m_screenUIRenderer ||
                !m_screenUIRenderer->HasSelectiveWorldOcclusion(cameraWorldUIMask & candidateCommand->worldUILayerMask,
                                                                m_worldUISnapshot))
                continue;
            auto source = BuildWorldUIDepthReplay(m_pythonGraphDesc, m_cameraClearFlags == CameraClearFlags::DontClear,
                                                  candidate.name);
            if (!source) {
                INXLOG_ERROR("Selective World UI occlusion requires one cleared Forward scene-depth writer; "
                             "pass '",
                             candidate.name, "' or camera depth-preservation policy cannot be replayed exactly");
                return;
            }
            worldUIOpaqueSources.emplace(candidate.name, std::move(*source));
        }

        uint32_t width = m_width;
        uint32_t height = m_height;
        VkFormat depthFormat = m_sceneTarget->GetDepthFormat();
        VkSampleCountFlagBits msaaSamples = m_sceneTarget->GetMsaaSampleCount();

        // Capture vkCore for pass lambdas (avoids capturing 'this')
        InxVkCoreModular *vkCore = m_vkCore;

        // All camera graphs targeting this output import the same persistent
        // depth attachment. The first camera normally clears it; later
        // cameras may clear or preserve it through their clear flags.
        vk::ResourceHandle sharedDepth = m_importedDepthTarget;

        for (size_t index = 0; index < m_pythonGraphDesc.buffers.size(); ++index) {
            const auto &buffer = m_pythonGraphDesc.buffers[index];
            if (buffer.HasFrameBuffer()) {
                bufferHandles[buffer.name] = frameBufferBindings[static_cast<size_t>(buffer.frameBuffer)].handles[0];
                continue;
            }
            if (const auto owner = ResolveGraphBufferOwner(buffer)) {
                const auto &allocation = m_computeBufferReads.at(owner.get());
                if (allocation->GetBuffer().Device() != m_renderView.device) {
                    INXLOG_ERROR("SceneRenderGraph: imported buffer '", buffer.name, "' belongs to another device");
                    return;
                }
                const bool graphLocal = allocation->IsGraphWritable() && !owner->IsFrozen();
                const auto handle = m_renderGraph->ImportBuffer(buffer.name, allocation->GetBuffer(),
                                                                allocation->GetByteSize(), graphLocal);
                if (!handle.IsValid()) {
                    INXLOG_ERROR("SceneRenderGraph: imported buffer '", buffer.name, "' is unavailable");
                    return;
                }
                bufferHandles[buffer.name] = handle;
                m_graphBufferImports.emplace_back(handle, index);
                m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::Undefined,
                                                       rhi::Access::MemoryRead | rhi::Access::MemoryWrite,
                                                       rhi::PipelineStage::AllCommands, GraphBufferWriter(*allocation));
            } else {
                bufferHandles[buffer.name] = m_renderGraph->RegisterTransientBuffer(
                    buffer.name, buffer.byteSize, static_cast<GraphBufferUsage>(buffer.usage));
            }
        }

        struct ParticleGraphResources
        {
            vk::ResourceHandle instances;
            vk::ResourceHandle visibility;
            vk::ResourceHandle sourceIndirectArguments;
            vk::ResourceHandle sourceRenderIndices;
            vk::ResourceHandle bounds;
            vk::ResourceHandle simulationControl;
            vk::ResourceHandle renderIndices;
            vk::ResourceHandle indirectArguments;
            vk::ResourceHandle sortDispatchArguments;
            std::array<vk::ResourceHandle, 2> keys;
            std::array<vk::ResourceHandle, 2> indices;
            vk::ResourceHandle histogram;
            vk::ResourceHandle blockOffsets;
            vk::ResourceHandle globalOffsets;
            rhi::BufferHandle drawRenderIndices;
        };
        std::unordered_map<uint64_t, ParticleGraphResources> particleGraphResources;
        particleGraphResources.reserve(m_particleCullers.size());
        for (const auto &entry : particleEntries) {
            const auto cullerIt = m_particleCullers.find(entry.id);
            if (cullerIt == m_particleCullers.end() || !cullerIt->second || !cullerIt->second->IsValid())
                continue;

            auto culler = cullerIt->second;
            ParticleGraphResources resources;
            resources.drawRenderIndices = culler->VisibleIndexBuffer();
            const std::string prefix = "GpuParticleCull/" + std::to_string(entry.id);
            m_renderGraph->AddComputePass(prefix + "/Reset", [&, culler, entry, prefix](vk::PassBuilder &builder) {
                const uint64_t elementBytes = static_cast<uint64_t>(entry.capacity) * sizeof(uint32_t);
                resources.instances = builder.ImportBuffer(prefix + "/Instances", entry.instances,
                                                           static_cast<uint64_t>(entry.capacity) *
                                                               particle::ParticleGpuRuntime::RenderInstanceStride);
                resources.visibility = builder.ImportBuffer(prefix + "/Visibility", entry.visibility,
                                                            static_cast<uint64_t>(entry.capacity) *
                                                                particle::ParticleGpuRuntime::VisibilityInstanceStride);
                resources.sourceIndirectArguments =
                    builder.ImportBuffer(prefix + "/SourceIndirect", entry.indirectArguments, 16);
                resources.sourceRenderIndices =
                    builder.ImportBuffer(prefix + "/SourceIndices", entry.renderIndices, elementBytes);
                resources.bounds = builder.ImportBuffer(prefix + "/Bounds", entry.bounds,
                                                        particle::ParticleGpuBounds::BoundsBufferBytes);
                resources.simulationControl =
                    builder.ImportBuffer(prefix + "/SimulationControl", entry.simulationControl,
                                         sizeof(particle::GpuParticleSimulationControl));
                resources.renderIndices =
                    builder.ImportBuffer(prefix + "/VisibleIndices", culler->VisibleIndexBuffer(), elementBytes);
                resources.indirectArguments =
                    builder.ImportBuffer(prefix + "/DrawIndirect", culler->DrawIndirectBuffer(), 16);
                resources.sortDispatchArguments =
                    builder.ImportBuffer(prefix + "/SortDispatch", culler->SortDispatchBuffer(),
                                         sizeof(particle::GpuParticleCullDispatchState));

                m_renderGraph->SetResourceInitialState(resources.instances, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                m_renderGraph->SetResourceInitialState(resources.visibility, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                m_renderGraph->SetResourceInitialState(resources.sourceIndirectArguments, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                m_renderGraph->SetResourceInitialState(resources.sourceRenderIndices, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                m_renderGraph->SetResourceInitialState(resources.bounds, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                m_renderGraph->SetResourceInitialState(resources.simulationControl, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader,
                                                       rhi::QueueRole::Compute);
                const auto visibleIndexLastStage = entry.semantics.sortMode == particle::ParticleSortMode::None
                                                       ? rhi::PipelineStage::VertexShader
                                                       : rhi::PipelineStage::ComputeShader;
                const auto visibleIndexLastQueue = entry.semantics.sortMode == particle::ParticleSortMode::None
                                                       ? rhi::QueueRole::Graphics
                                                       : rhi::QueueRole::Compute;
                m_renderGraph->SetResourceInitialState(resources.renderIndices, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, visibleIndexLastStage,
                                                       visibleIndexLastQueue);
                m_renderGraph->SetResourceInitialState(resources.indirectArguments, rhi::TextureLayout::Undefined,
                                                       rhi::Access::IndirectRead, rhi::PipelineStage::DrawIndirect,
                                                       rhi::QueueRole::Graphics);
                const auto sortDispatchLastAccess = entry.semantics.sortMode == particle::ParticleSortMode::None
                                                        ? rhi::Access::ShaderWrite
                                                        : rhi::Access::IndirectRead;
                const auto sortDispatchLastStage = entry.semantics.sortMode == particle::ParticleSortMode::None
                                                       ? rhi::PipelineStage::ComputeShader
                                                       : rhi::PipelineStage::DrawIndirect;
                m_renderGraph->SetResourceInitialState(resources.sortDispatchArguments, rhi::TextureLayout::Undefined,
                                                       sortDispatchLastAccess, sortDispatchLastStage,
                                                       rhi::QueueRole::Compute);
                builder.ReadStorageBuffer(resources.sourceIndirectArguments);
                builder.ReadStorageBuffer(resources.bounds);
                resources.simulationControl =
                    builder.ReadWrite(resources.simulationControl, rhi::PipelineStage::ComputeShader);
                resources.indirectArguments = builder.WriteStorageBuffer(resources.indirectArguments);
                resources.sortDispatchArguments = builder.WriteStorageBuffer(resources.sortDispatchArguments);
                return [this, culler, ownerLayerMask = entry.ownerLayerMask](vk::RenderContext &ctx) {
                    const uint32_t cameraMask = m_cachedCameraView.cullingMask;
                    // Keep each view's indirect output and visibility feedback
                    // consistent. A masked view must not keep offscreen
                    // simulation awake for other cameras.
                    culler->RecordReset(ctx.GetComputeCommandEncoder(), m_particleFrustumPlanes,
                                        (ownerLayerMask & cameraMask) != 0);
                    ctx.RecordComputeDispatch(1, 1, 1, culler->Capacity(), false);
                };
            });
            m_renderGraph->AddComputePass(prefix + "/Cull", [&, culler](vk::PassBuilder &builder) {
                builder.ReadStorageBuffer(resources.visibility);
                builder.ReadStorageBuffer(resources.instances);
                builder.ReadStorageBuffer(resources.sourceIndirectArguments);
                builder.ReadStorageBuffer(resources.sourceRenderIndices);
                builder.ReadIndirectBuffer(resources.sortDispatchArguments);
                builder.ReadStorageBuffer(resources.sortDispatchArguments);
                resources.renderIndices = builder.WriteStorageBuffer(resources.renderIndices);
                resources.indirectArguments =
                    builder.ReadWrite(resources.indirectArguments, rhi::PipelineStage::ComputeShader);
                return [this, culler](vk::RenderContext &ctx) {
                    culler->RecordCull(ctx.GetComputeCommandEncoder(), m_particleFrustumPlanes);
                    ctx.RecordComputeDispatch(0, 0, 0, culler->Capacity(), true);
                };
            });
            m_renderGraph->AddComputePass(prefix + "/Finalize", [&, culler](vk::PassBuilder &builder) {
                resources.indirectArguments =
                    builder.ReadWrite(resources.indirectArguments, rhi::PipelineStage::ComputeShader);
                resources.sortDispatchArguments = builder.WriteStorageBuffer(resources.sortDispatchArguments);
                return [culler](vk::RenderContext &ctx) {
                    culler->RecordFinalize(ctx.GetComputeCommandEncoder());
                    ctx.RecordComputeDispatch(1, 1, 1, culler->Capacity(), false);
                };
            });
            if (resources.instances.IsValid() && resources.visibility.IsValid() && resources.bounds.IsValid() &&
                resources.simulationControl.IsValid() && resources.renderIndices.IsValid() &&
                resources.indirectArguments.IsValid() && resources.sortDispatchArguments.IsValid()) {
                particleGraphResources.emplace(entry.id, resources);
            }
        }

        for (const auto &entry : particleEntries) {
            if (entry.semantics.sortMode == particle::ParticleSortMode::None)
                continue;
            auto resourcesIt = particleGraphResources.find(entry.id);
            if (resourcesIt == particleGraphResources.end())
                continue;
            const auto sorterIt = m_particleSorters.find(entry.id);
            if (sorterIt == m_particleSorters.end() || !sorterIt->second || !sorterIt->second->IsValid())
                continue;

            auto sorter = sorterIt->second;
            auto &resources = resourcesIt->second;
            const std::string prefix = "GpuParticleSort/" + std::to_string(entry.id);
            if (sorter->UsesSmallSort()) {
                m_renderGraph->AddComputePass(prefix + "/Small", [&, sorter, entry, prefix](vk::PassBuilder &builder) {
                    const uint64_t elementBytes = static_cast<uint64_t>(entry.capacity) * sizeof(uint32_t);
                    resources.indices[0] =
                        builder.ImportBuffer(prefix + "/Indices0", sorter->IndexBuffer(0), elementBytes);
                    m_renderGraph->SetResourceInitialState(resources.indices[0], rhi::TextureLayout::Undefined,
                                                           rhi::Access::ShaderRead, rhi::PipelineStage::VertexShader);

                    builder.ReadStorageBuffer(resources.visibility);
                    builder.ReadStorageBuffer(resources.indirectArguments);
                    builder.ReadStorageBuffer(resources.renderIndices);
                    // Finalize publishes the current visible count and this
                    // indirect token. Keep the direct small-sort dispatch
                    // ordered after it just like the radix path.
                    builder.ReadIndirectBuffer(resources.sortDispatchArguments);
                    resources.indices[0] = builder.WriteStorageBuffer(resources.indices[0]);

                    const auto mode = entry.semantics.sortMode;
                    return [this, sorter, mode](vk::RenderContext &ctx) {
                        std::array<float, 16> view{};
                        std::memcpy(view.data(), &m_cachedView[0][0], sizeof(m_cachedView));
                        sorter->RecordSmall(ctx.GetComputeCommandEncoder(), view, mode);
                        ctx.RecordComputeDispatch(1, 1, 1, sorter->Capacity(), false);
                    };
                });
                resources.renderIndices = resources.indices[0];
                resources.drawRenderIndices = sorter->SortedIndices();
                continue;
            }
            m_renderGraph->AddComputePass(prefix + "/Generate", [&, sorter, entry, prefix](vk::PassBuilder &builder) {
                const uint64_t elementBytes = static_cast<uint64_t>(entry.capacity) * sizeof(uint32_t);
                const uint64_t keyBytes =
                    static_cast<uint64_t>(entry.capacity) * particle::ParticleGpuSorter::PackedKeyStride;
                const uint64_t blockBytes =
                    static_cast<uint64_t>(sorter->BlockCount()) * particle::ParticleGpuSorter::Radix * sizeof(uint32_t);
                resources.keys = {
                    builder.ImportBuffer(prefix + "/Keys0", sorter->KeyBuffer(0), keyBytes),
                    builder.ImportBuffer(prefix + "/Keys1", sorter->KeyBuffer(1), keyBytes),
                };
                resources.indices = {
                    builder.ImportBuffer(prefix + "/Indices0", sorter->IndexBuffer(0), elementBytes),
                    builder.ImportBuffer(prefix + "/Indices1", sorter->IndexBuffer(1), elementBytes),
                };
                resources.histogram =
                    builder.ImportBuffer(prefix + "/Histogram", sorter->HistogramBuffer(), blockBytes);
                resources.blockOffsets =
                    builder.ImportBuffer(prefix + "/BlockOffsets", sorter->BlockOffsetBuffer(), blockBytes);
                resources.globalOffsets = builder.ImportBuffer(prefix + "/GlobalOffsets", sorter->GlobalOffsetBuffer(),
                                                               particle::ParticleGpuSorter::Radix * sizeof(uint32_t));

                m_renderGraph->SetResourceInitialState(resources.keys[0], rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader);
                m_renderGraph->SetResourceInitialState(resources.keys[1], rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);
                m_renderGraph->SetResourceInitialState(resources.indices[0], rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::VertexShader);
                m_renderGraph->SetResourceInitialState(resources.indices[1], rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);
                m_renderGraph->SetResourceInitialState(resources.histogram, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);
                m_renderGraph->SetResourceInitialState(resources.blockOffsets, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);
                m_renderGraph->SetResourceInitialState(resources.globalOffsets, rhi::TextureLayout::Undefined,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);

                builder.ReadStorageBuffer(resources.visibility);
                builder.ReadStorageBuffer(resources.indirectArguments);
                builder.ReadStorageBuffer(resources.renderIndices);
                builder.ReadIndirectBuffer(resources.sortDispatchArguments);
                resources.keys[0] = builder.WriteStorageBuffer(resources.keys[0]);
                resources.indices[0] = builder.WriteStorageBuffer(resources.indices[0]);

                const auto mode = entry.semantics.sortMode;
                return [this, sorter, mode](vk::RenderContext &ctx) {
                    std::array<float, 16> view{};
                    std::memcpy(view.data(), &m_cachedView[0][0], sizeof(m_cachedView));
                    sorter->RecordGenerate(ctx.GetComputeCommandEncoder(), view, mode);
                    ctx.RecordComputeDispatch(0, 0, 0, sorter->Capacity(), true);
                };
            });
            for (uint32_t passIndex = 0; passIndex < particle::ParticleGpuSorter::PassCount; ++passIndex) {
                const uint32_t input = passIndex % 2u;
                const uint32_t output = 1u - input;
                const std::string radixPrefix = prefix + "/Radix" + std::to_string(passIndex);
                m_renderGraph->AddComputePass(
                    radixPrefix + "/Histogram", [&, sorter, passIndex, input](vk::PassBuilder &builder) {
                        builder.ReadStorageBuffer(resources.indirectArguments);
                        builder.ReadStorageBuffer(resources.keys[input]);
                        builder.ReadIndirectBuffer(resources.sortDispatchArguments);
                        resources.histogram = builder.WriteStorageBuffer(resources.histogram);
                        return [sorter, passIndex](vk::RenderContext &ctx) {
                            sorter->RecordHistogram(ctx.GetComputeCommandEncoder(), passIndex);
                            ctx.RecordComputeDispatch(0, 0, 0, sorter->Capacity(), true);
                        };
                    });
                m_renderGraph->AddComputePass(radixPrefix + "/Scan", [&, sorter, passIndex](vk::PassBuilder &builder) {
                    builder.ReadStorageBuffer(resources.histogram);
                    builder.ReadStorageBuffer(resources.sortDispatchArguments);
                    resources.blockOffsets = builder.WriteStorageBuffer(resources.blockOffsets);
                    resources.globalOffsets = builder.WriteStorageBuffer(resources.globalOffsets);
                    return [sorter, passIndex](vk::RenderContext &ctx) {
                        sorter->RecordScan(ctx.GetComputeCommandEncoder(), passIndex);
                        ctx.RecordComputeDispatch(1, 1, 1, sorter->BlockCount(), false);
                    };
                });
                m_renderGraph->AddComputePass(
                    radixPrefix + "/Scatter", [&, sorter, passIndex, input, output](vk::PassBuilder &builder) {
                        builder.ReadStorageBuffer(resources.indirectArguments);
                        builder.ReadStorageBuffer(resources.keys[input]);
                        builder.ReadStorageBuffer(resources.indices[input]);
                        builder.ReadStorageBuffer(resources.blockOffsets);
                        builder.ReadStorageBuffer(resources.globalOffsets);
                        builder.ReadIndirectBuffer(resources.sortDispatchArguments);
                        resources.keys[output] = builder.WriteStorageBuffer(resources.keys[output]);
                        resources.indices[output] = builder.WriteStorageBuffer(resources.indices[output]);
                        return [sorter, passIndex](vk::RenderContext &ctx) {
                            sorter->RecordScatter(ctx.GetComputeCommandEncoder(), passIndex);
                            ctx.RecordComputeDispatch(0, 0, 0, sorter->Capacity(), true);
                        };
                    });
            }
            resources.renderIndices = resources.indices[0];
            resources.drawRenderIndices = sorter->SortedIndices();
        }

        auto publishResourceVersion = [&](vk::ResourceHandle handle) {
            if (!handle.IsValid())
                return;
            if (m_importedColorTarget.IsValid() && handle.id == m_importedColorTarget.id) {
                m_importedColorTarget = handle;
            }
            if (m_importedResolveTarget.IsValid() && handle.id == m_importedResolveTarget.id) {
                m_importedResolveTarget = handle;
            }
            for (auto &[name, current] : customRTHandles) {
                if (current.id == handle.id) {
                    current = handle;
                }
            }
            for (auto &[name, current] : bufferHandles) {
                if (current.id == handle.id) {
                    current = handle;
                }
            }
        };

        // Track whether the multisampled backbuffer has been written since the
        // last explicit resolve. FullscreenQuad passes that sample the backbuffer
        // must resolve it again whenever a preceding pass wrote new MSAA data.
        bool backbufferDirtySinceResolve = false;
        uint32_t msaaResolvePassCounter = 0;
        uint32_t depthResolvePassCounter = 0;
        vk::ResourceHandle resolvedParticleSceneDepth;
        vk::ResourceHandle resolvedParticleDepthSource;

        struct ForwardPlusGraphResources
        {
            vk::ResourceHandle canonicalLights;
            vk::ResourceHandle headers;
            vk::ResourceHandle lightMasks;
        };
        std::array<ForwardPlusGraphResources, EngineConfig::kFrameSlotCapacity> forwardPlusResources{};
        std::array<ForwardPlusGraphResources, EngineConfig::kFrameSlotCapacity> particleForwardPlusResources{};
        if (UsesForwardPlus()) {
            for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
                const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
                const auto &gridFrame = m_forwardPlusGeometryGrid.Frame(frameIndex);
                if (!lights.buffer.IsValid() || !gridFrame.config.IsValid())
                    continue;
                const std::string prefix = "ForwardPlus/Geometry/Frame" + std::to_string(frameIndex);
                m_renderGraph->AddComputePass(prefix + "/Build", [&, frameIndex, prefix](vk::PassBuilder &builder) {
                    auto &resources = forwardPlusResources[frameIndex];
                    resources.canonicalLights =
                        builder.ImportBuffer(prefix + "/CanonicalLights", lights.buffer, lights.capacityBytes);
                    resources.headers =
                        builder.ImportBuffer(prefix + "/TileHeaders", gridFrame.headers, gridFrame.headerCapacityBytes);
                    resources.lightMasks = builder.ImportBuffer(prefix + "/TileLightMasks", gridFrame.lightMasks,
                                                                gridFrame.maskCapacityBytes);
                    m_renderGraph->SetResourceInitialState(resources.canonicalLights, rhi::TextureLayout::Undefined,
                                                           rhi::Access::HostWrite, rhi::PipelineStage::Host);
                    m_renderGraph->SetResourceInitialState(resources.headers, rhi::TextureLayout::Undefined,
                                                           rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader);
                    m_renderGraph->SetResourceInitialState(resources.lightMasks, rhi::TextureLayout::Undefined,
                                                           rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader);
                    builder.ReadStorageBuffer(resources.canonicalLights);
                    resources.headers = builder.WriteStorageBuffer(resources.headers);
                    resources.lightMasks = builder.WriteStorageBuffer(resources.lightMasks);
                    return [this, frameIndex](vk::RenderContext &ctx) {
                        const uint32_t activeFrame = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                        if (activeFrame != frameIndex)
                            return;
                        lighting::ForwardPlusGridConstants constants{};
                        const glm::mat4 viewProjection = m_cachedProj * m_cachedView;
                        std::memcpy(constants.viewProjection, &viewProjection[0][0], sizeof(viewProjection));
                        constants.viewportAndProjectionScale[2] = std::abs(m_cachedProj[0][0]);
                        constants.viewportAndProjectionScale[3] = std::abs(m_cachedProj[1][1]);
                        m_forwardPlusGeometryGrid.Record(frameIndex, ctx.GetComputeCommandEncoder(), constants);
                    };
                });
            }
            if (m_forwardPlusParticlesRequired) {
                for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
                    const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
                    const auto &gridFrame = m_forwardPlusParticleGrid.Frame(frameIndex);
                    if (!lights.buffer.IsValid() || !gridFrame.config.IsValid())
                        continue;
                    const std::string prefix = "ForwardPlus/Particles/Frame" + std::to_string(frameIndex);
                    m_renderGraph->AddComputePass(prefix + "/Build", [&, frameIndex, prefix](vk::PassBuilder &builder) {
                        auto &resources = particleForwardPlusResources[frameIndex];
                        resources.canonicalLights =
                            builder.ImportBuffer(prefix + "/CanonicalLights", lights.buffer, lights.capacityBytes);
                        resources.headers = builder.ImportBuffer(prefix + "/TileHeaders", gridFrame.headers,
                                                                 gridFrame.headerCapacityBytes);
                        resources.lightMasks = builder.ImportBuffer(prefix + "/TileLightMasks", gridFrame.lightMasks,
                                                                    gridFrame.maskCapacityBytes);
                        m_renderGraph->SetResourceInitialState(resources.canonicalLights, rhi::TextureLayout::Undefined,
                                                               rhi::Access::HostWrite, rhi::PipelineStage::Host);
                        m_renderGraph->SetResourceInitialState(resources.headers, rhi::TextureLayout::Undefined,
                                                               rhi::Access::ShaderRead,
                                                               rhi::PipelineStage::FragmentShader);
                        m_renderGraph->SetResourceInitialState(resources.lightMasks, rhi::TextureLayout::Undefined,
                                                               rhi::Access::ShaderRead,
                                                               rhi::PipelineStage::FragmentShader);
                        builder.ReadStorageBuffer(resources.canonicalLights);
                        resources.headers = builder.WriteStorageBuffer(resources.headers);
                        resources.lightMasks = builder.WriteStorageBuffer(resources.lightMasks);
                        return [this, frameIndex](vk::RenderContext &ctx) {
                            const uint32_t activeFrame =
                                m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                            if (activeFrame != frameIndex)
                                return;
                            lighting::ForwardPlusGridConstants constants{};
                            const glm::mat4 viewProjection = m_cachedProj * m_cachedView;
                            std::memcpy(constants.viewProjection, &viewProjection[0][0], sizeof(viewProjection));
                            constants.viewportAndProjectionScale[2] = std::abs(m_cachedProj[0][0]);
                            constants.viewportAndProjectionScale[3] = std::abs(m_cachedProj[1][1]);
                            m_forwardPlusParticleGrid.Record(frameIndex, ctx.GetComputeCommandEncoder(), constants);
                        };
                    });
                }
            }
        }

        // Camera clear settings remain active across frames. Consumption is
        // local to this graph build so only the first color-clearing pass is
        // overridden without disabling later per-frame color updates.
        const auto cameraClearOverride = ResolveCameraClearOverride();
        const auto sunMasks = ResolveGraphSunShadowMasks(m_pythonGraphDesc);
        m_mainClearPassName.clear();

        const bool trackInputs = std::any_of(m_pythonGraphDesc.buffers.begin(), m_pythonGraphDesc.buffers.end(),
                                             [](const auto &buffer) { return buffer.input != nullptr; });
        const bool trackPersistentTextures =
            std::any_of(m_pythonGraphDesc.textures.begin(), m_pythonGraphDesc.textures.end(),
                        [](const auto &texture) { return texture.role == GraphTextureRole::Persistent; });
        const bool trackMaterialTextures = !m_materialTextureReads.empty();
        const auto passTouchesBackbuffer = [&](const GraphPassDesc &candidate) -> bool {
            if (m_pythonCallbacks.find(candidate.name) == m_pythonCallbacks.end())
                return false;
            const GraphCommandDesc *cmd = candidate.PrimaryCommand();
            if (candidate.type == GraphPassType::Copy) {
                if (!cmd || !cmd->CopiesToTexture())
                    return false;
                const auto it = texDescMap.find(cmd->destinationResource);
                return it != texDescMap.end() && it->second->IsViewColor();
            }
            if (candidate.type == GraphPassType::Compute || candidate.type == GraphPassType::Present)
                return false;
            for (const auto &[slot, texName] : candidate.writeColors) {
                (void)slot;
                if (texName.empty())
                    continue;
                const auto it = texDescMap.find(texName);
                if (it != texDescMap.end() && it->second->IsViewColor())
                    return true;
            }
            const bool shadowAction = cmd && cmd->type == GraphCommandType::DrawShadowCasters;
            const bool depthOnlyMat = cmd && cmd->type == GraphCommandType::DrawRenderers &&
                                      (cmd->shaderTarget == ShaderCompileTarget::Depth ||
                                       cmd->shaderTarget == ShaderCompileTarget::Shadow);
            return candidate.writeColors.empty() && candidate.writeDepth.empty() && !shadowAction && !depthOnlyMat;
        };
        std::optional<size_t> lastBackbufferWriterPassIndex;
        if (m_renderView.kind != rhi::RenderViewKind::Scene && !m_viewportGeneration &&
            m_sceneTarget->IsMsaaEnabled() && m_importedColorTarget.IsValid() && m_importedResolveTarget.IsValid()) {
            for (size_t candidateIndex = 0; candidateIndex < sortedPasses.size(); ++candidateIndex) {
                if (passTouchesBackbuffer(sortedPasses[candidateIndex]))
                    lastBackbufferWriterPassIndex = candidateIndex;
            }
        }
        for (size_t passIndex = 0; passIndex < sortedPasses.size(); ++passIndex) {
            const auto &passDesc = sortedPasses[passIndex];
            const auto trackAuthorPass = [&](vk::PassHandle pass, std::optional<size_t> dispatch = std::nullopt) {
                if (dispatch || trackInputs || trackPersistentTextures || trackMaterialTextures ||
                    !passDesc.events.empty())
                    m_authorPassIndices.emplace(pass.id, AuthorPass{passIndex, dispatch});
            };
            const GraphCommandDesc *command = passDesc.PrimaryCommand();
            const auto viewShadowInput = m_viewShadowAtlas && command && ReadsViewShadow(*command)
                                             ? customRTHandles.at(m_viewShadowAtlas->name)
                                             : vk::ResourceHandle{};
            if (viewShadowInput.IsValid())
                m_shadowMapInputHandle = viewShadowInput;
            if (m_viewportGeneration && m_screenUIOutput && !m_viewportColorPublished && command &&
                command->type == GraphCommandType::DrawScreenUI && command->screenUIList != 0) {
                // Finish the camera's display-encoded rectangle first. Overlay
                // coordinates and subsequent display-space effects belong to
                // the full output, including pixels outside this camera.
                m_importedColorTarget = CopyViewportRegion("__ViewportComposeBeforeOverlay", m_importedColorTarget,
                                                           m_viewportOutputRaster, rhi::TextureAspect::Color, false);
                m_importedDepthTarget = CopyViewportRegion("__ViewportDepthBeforeOverlay", m_importedDepthTarget,
                                                           m_viewportOutputDepth, rhi::TextureAspect::Depth, false);
                sharedDepth = m_importedDepthTarget;
                for (const auto &texture : m_pythonGraphDesc.textures) {
                    if (texture.IsViewDepth())
                        customRTHandles[texture.name] = sharedDepth;
                }
                m_importedResolveTarget = m_sceneTarget->IsMsaaEnabled() ? m_viewportOutputColor : vk::ResourceHandle{};
                m_renderGraph->SetBackbuffer(m_importedColorTarget);
                m_viewportColorPublished = true;
                width = m_viewport.Output()->description.width;
                height = m_viewport.Output()->description.height;
                backbufferDirtySinceResolve = true;
            }
            const auto isPersistent = [&](const std::string &name) {
                const auto texture = texDescMap.find(name);
                return texture != texDescMap.end() && texture->second->role == GraphTextureRole::Persistent;
            };
            const bool writesPersistent =
                isPersistent(passDesc.writeDepth) || isPersistent(passDesc.resolveColor) ||
                std::any_of(passDesc.writeColors.begin(), passDesc.writeColors.end(),
                            [&](const auto &output) { return isPersistent(output.second); }) ||
                (command && command->CopiesToTexture() && isPersistent(command->destinationResource));
            static const std::vector<std::pair<std::string, std::string>> kNoInputBindings;
            const auto &commandInputBindings = command ? command->inputBindings : kNoInputBindings;
            // Look up render callback from the Python callbacks map
            auto callbackIt = m_pythonCallbacks.find(passDesc.name);
            if (callbackIt == m_pythonCallbacks.end()) {
                INXLOG_WARN("SceneRenderGraph: Pass '", passDesc.name,
                            "' has no render callback — skipping. "
                            "This usually means ApplyPythonGraph() was not called or validation failed.");
                continue;
            }
            auto callback = callbackIt->second;
            std::vector<particle::GpuParticleDrawEntry> particleEntries;
            MaterialPassPipelineDescriptor particlePass;
            const bool particleSurfacePass = command && !command->rendererSelection &&
                                             command->type == GraphCommandType::DrawRenderers &&
                                             (command->shaderTarget == ShaderCompileTarget::Forward ||
                                              IsForwardPlusMaterialPass(command->shaderTarget) ||
                                              command->shaderTarget == ShaderCompileTarget::Motion);
            const bool particleShadowPass = command && command->type == GraphCommandType::DrawShadowCasters &&
                                            command->shaderTarget == ShaderCompileTarget::Shadow;
            if (m_particleDrawRegistry && (particleSurfacePass || particleShadowPass)) {
                const auto particlePassIt = m_pythonMaterialPasses.find(passDesc.name);
                if (particlePassIt != m_pythonMaterialPasses.end()) {
                    particlePass = particlePassIt->second;
                    const auto snapshot = m_particleDrawRegistry->SnapshotShared(command->queueMin, command->queueMax);
                    particleEntries.reserve(snapshot->size());
                    std::copy_if(snapshot->begin(), snapshot->end(), std::back_inserter(particleEntries),
                                 [&](const auto &entry) {
                                     if (particleShadowPass)
                                         return entry.semantics.castShadows && entry.renderer->CanCastShadows();
                                     return entry.semantics.sortMode == particle::ParticleSortMode::None ||
                                            particleGraphResources.find(entry.id) != particleGraphResources.end();
                                 });
                }
            }

            auto resolveTextureHandle = [&](const std::string &name) -> vk::ResourceHandle {
                const auto texture = texDescMap.find(name);
                if (texture == texDescMap.end())
                    return {};
                if (texture->second->IsViewColor())
                    return m_importedColorTarget;
                const auto custom = customRTHandles.find(name);
                if (custom != customRTHandles.end())
                    return custom->second;
                return {};
            };
            const auto sunMaskInput =
                sunMasks[passIndex].empty() ? vk::ResourceHandle{} : resolveTextureHandle(sunMasks[passIndex]);
            if (passDesc.type == GraphPassType::Copy && command) {
                auto transferView = m_renderView;
                transferView.width = width;
                transferView.height = height;
                const auto transfer = PrepareGraphTransfer(m_pythonGraphDesc, *command, transferView);
                const auto graphHandle = [&](const std::string &name, bool texture) {
                    return texture ? resolveTextureHandle(name) : bufferHandles.at(name);
                };
                const auto source = graphHandle(command->sourceResource, transfer.ReadsTexture());
                const auto destination = graphHandle(command->destinationResource, transfer.WritesTexture());
                vk::ResourceHandle written;
                const auto pass = m_renderGraph->AddTransferPass(passDesc.name, [&](vk::PassBuilder &builder) {
                    // Scene copies sit between dependent draws. Keep them on
                    // Graphics to avoid unnecessary queue ownership handoffs.
                    builder.SetQueueRole(rhi::QueueRole::Graphics);
                    builder.TransferRead(source);
                    written = builder.TransferWrite(destination, !transfer.overwritesDestination);
                    builder.SetSideEffect(passDesc.sideEffect || writesPersistent);
                    return [source, written, transfer](vk::RenderContext &ctx) {
                        const auto resource = [&](vk::ResourceHandle handle, bool texture) -> GraphTransferResource {
                            if (texture)
                                return ctx.GetTextureHandle(handle);
                            return ctx.GetBufferHandle(handle);
                        };
                        if (!transfer.Record(ctx.GetTransferCommandEncoder(), resource(source, transfer.ReadsTexture()),
                                             resource(written, transfer.WritesTexture())))
                            throw std::runtime_error("Prepared graph texture-buffer transfer could not record");
                    };
                });
                trackAuthorPass(pass);
                publishResourceVersion(written);
                continue;
            }

            if (passDesc.type == GraphPassType::Compute && command) {
                const auto &dispatches = *m_graphWork.passUses.at(passDesc.name);
                using Access = GraphWorkBufferAccess;
                for (size_t index = 0; index < dispatches.size(); ++index) {
                    const auto &dispatch = dispatches[index];
                    std::vector<vk::ResourceHandle> written;
                    const auto pass = m_renderGraph->AddComputePass(
                        passDesc.name + "/" + std::to_string(index), [&](vk::PassBuilder &builder) {
                            builder.SetQueueRole(rhi::QueueRole::Graphics);
                            for (const auto &use : dispatch.buffers) {
                                const auto handle = bufferHandles.at(use.resource);
                                if (use.Has(Access::UniformRead))
                                    builder.ReadUniformBuffer(handle);
                                if (use.Has(Access::StorageRead))
                                    builder.ReadStorageBuffer(handle, rhi::PipelineStage::ComputeShader);
                                if (use.Has(Access::IndirectRead))
                                    builder.ReadIndirectBuffer(handle);
                                if (use.Has(Access::StorageWrite) &&
                                    std::none_of(written.begin(), written.end(),
                                                 [&](const auto &output) { return output.id == handle.id; }))
                                    written.push_back(builder.WriteStorageBuffer(handle));
                            }
                            for (const auto &texture : dispatch.textures) {
                                const auto handle = resolveTextureHandle(texture.resource);
                                if (texture.storageRead)
                                    builder.ReadStorageTexture(handle);
                                else if (texture.Reads())
                                    builder.Read(handle, rhi::PipelineStage::ComputeShader);
                                if (texture.storageWrite)
                                    written.push_back(builder.WriteStorageTexture(handle));
                                if (texDescMap.at(texture.resource)->role == GraphTextureRole::Transient)
                                    m_graphWorkTransientTextures.try_emplace(texture.resource, handle);
                            }
                            builder.SetSideEffect(passDesc.sideEffect);
                            return [this, passName = passDesc.name, index](vk::RenderContext &ctx) {
                                const auto &current = *m_graphWork.passInstances.at(passName).current;
                                const auto &dispatch = current.GetDispatch(static_cast<uint32_t>(index));
                                if (!dispatch.RecordOne(ctx.GetComputeCommandEncoder()))
                                    throw std::runtime_error("Prepared common graph work could not record");
                                if (dispatch.IsIndirect())
                                    ctx.RecordComputeDispatch(0, 0, 0, 0, true);
                                else {
                                    const auto [x, y, z] = dispatch.GetGroupCounts();
                                    ctx.RecordComputeDispatch(x, y, z, 0, false);
                                }
                            };
                        });
                    trackAuthorPass(pass, index);
                    for (const auto handle : written)
                        publishResourceVersion(handle);
                }
                continue;
            }

            if (passDesc.type == GraphPassType::Present && command) {
                const auto source = resolveTextureHandle(command->sourceResource);
                if (!source.IsValid())
                    continue;
                const auto pass = m_renderGraph->AddPresentPass(passDesc.name, [&](vk::PassBuilder &builder) {
                    builder.Read(source, rhi::PipelineStage::FragmentShader);
                    builder.SetSideEffect();
                    return [](vk::RenderContext &) {};
                });
                trackAuthorPass(pass);
                continue;
            }

            // Determine color targets (MRT support).
            // Build a map of slot → ResourceHandle for all declared color outputs.
            // Slot 0 defaults to the MSAA backbuffer if not specified.
            std::map<int, vk::ResourceHandle> colorTargets;
            for (const auto &[slot, texName] : passDesc.writeColors) {
                if (texName.empty()) {
                    continue;
                }
                auto texIt = texDescMap.find(texName);
                if (texIt != texDescMap.end() && texIt->second->IsViewColor()) {
                    colorTargets[slot] = m_importedColorTarget;
                } else {
                    // Non-backbuffer texture: look up pre-registered transient handle
                    auto rtIt = customRTHandles.find(texName);
                    if (rtIt != customRTHandles.end()) {
                        colorTargets[slot] = rtIt->second;
                    }
                }
            }
            // Default: if no color outputs declared and not a depth-only pass,
            // write to MSAA backbuffer at slot 0.
            // Shadow and semantic Depth passes have no color attachments.
            bool isShadowPassAction = command && command->type == GraphCommandType::DrawShadowCasters;
            const bool isDepthOnlyMaterialPass = command && command->type == GraphCommandType::DrawRenderers &&
                                                 (command->shaderTarget == ShaderCompileTarget::Depth ||
                                                  command->shaderTarget == ShaderCompileTarget::Shadow);
            if (colorTargets.empty() && passDesc.writeDepth.empty() && !isShadowPassAction &&
                !isDepthOnlyMaterialPass) {
                colorTargets[0] = m_importedColorTarget;
            }
            // Primary color target (slot 0) — used for MSAA resolve and compute fallback
            vk::ResourceHandle primaryColorTarget = colorTargets.count(0) ? colorTargets[0] : vk::ResourceHandle{};
            const bool writesBackbuffer = primaryColorTarget.IsValid() && m_importedColorTarget.IsValid() &&
                                          primaryColorTarget.id == m_importedColorTarget.id;

            // Collect non-depth read texture handles for builder.Read()
            // This creates proper DAG edges and Vulkan barriers for
            // color texture dependencies between passes.
            std::vector<vk::ResourceHandle> colorReadHandles;
            const auto *readOnlyDepth = ResolveGraphReadOnlyDepth(m_pythonGraphDesc, passDesc);
            const auto declaredReadOnlyDepth =
                readOnlyDepth ? resolveTextureHandle(readOnlyDepth->name) : vk::ResourceHandle{};
            for (const auto &readTex : passDesc.readTextures) {
                auto texIt = texDescMap.find(readTex);
                if (texIt != texDescMap.end()) {
                    if (!texIt->second->IsDepth() && !texIt->second->IsViewColor()) {
                        // Non-depth, non-backbuffer read: look up custom RT handle
                        auto rtIt = customRTHandles.find(readTex);
                        if (rtIt != customRTHandles.end()) {
                            colorReadHandles.push_back(rtIt->second);
                        }
                    }
                }
            }

            // Build input binding handles: map sampler name → ResourceHandle
            // so the execute lambda can resolve VkImageViews at runtime.
            struct InputBindingHandle
            {
                std::string samplerName;
                vk::ResourceHandle handle;
                bool isDepth = false;
            };
            std::vector<InputBindingHandle> inputBindingHandles;
            for (const auto &[samplerName, textureName] : commandInputBindings) {
                if (command && command->type == GraphCommandType::FullscreenQuad &&
                    bufferHandles.find(textureName) != bufferHandles.end())
                    continue;
                auto texIt = texDescMap.find(textureName);
                if (texIt != texDescMap.end() && texIt->second->IsViewColor()) {
                    // Backbuffer texture — use the imported color target
                    inputBindingHandles.push_back({samplerName, m_importedColorTarget, false});
                } else {
                    auto rtIt = customRTHandles.find(textureName);
                    if (rtIt != customRTHandles.end()) {
                        bool isDepthInput = texIt != texDescMap.end() && texIt->second->IsDepth();
                        inputBindingHandles.push_back({samplerName, rtIt->second, isDepthInput});
                    } else {
                        INXLOG_WARN("SceneRenderGraph: Input binding '", samplerName, "' references unknown texture '",
                                    textureName, "'");
                    }
                }
            }

            // Determine depth relationship
            bool writesDepth = !passDesc.writeDepth.empty();

            // Read clear values from the Python graph description, but
            // allow camera ClearFlags to override the first color-clearing pass.
            bool clearColor = passDesc.clearColor;
            bool clearDepth = passDesc.clearDepth;
            float clearColorR = passDesc.clearColorR;
            float clearColorG = passDesc.clearColorG;
            float clearColorB = passDesc.clearColorB;
            float clearColorA = passDesc.clearColorA;
            float clearDepthVal = passDesc.clearDepthValue;

            // Persistent outputs have their own producer clear contract. Camera
            // background/accumulation settings belong to its view, not those outputs.
            if (cameraClearOverride && cameraClearOverride->name == passDesc.name) {
                clearColor = cameraClearOverride->clearColor;
                clearDepth = cameraClearOverride->clearDepth;
                clearColorR = cameraClearOverride->clearColorR;
                clearColorG = cameraClearOverride->clearColorG;
                clearColorB = cameraClearOverride->clearColorB;
                clearColorA = cameraClearOverride->clearColorA;
                // Record the pass name for per-frame clear-value updates.
                // Execute() uses this to update clear values without
                // rebuilding the graph.
                m_mainClearPassName = passDesc.name;
            }

            // Capture depth state for the lambda (by value — sharedDepth
            // is updated between iterations so we capture the CURRENT value)
            vk::ResourceHandle depthForThisPass = declaredReadOnlyDepth.IsValid() ? declaredReadOnlyDepth : sharedDepth;
            bool needsCreateDepth = writesDepth && !sharedDepth.IsValid();
            const bool passReadsDepth = readOnlyDepth != nullptr;
            vk::ResourceHandle particleSceneDepth;
            bool particleSceneDepthIsDepth = true;
            const bool hasSoftParticleOutputs =
                std::any_of(particleEntries.begin(), particleEntries.end(),
                            [](const auto &entry) { return entry.semantics.softParticles; });
            if (hasSoftParticleOutputs) {
                const bool hasDepthContract = passReadsDepth && depthForThisPass.IsValid() &&
                                              particlePass.depthFormat != rhi::PixelFormat::Undefined;
                if (hasDepthContract && msaaSamples == VK_SAMPLE_COUNT_1_BIT) {
                    particleSceneDepth = depthForThisPass;
                } else if (hasDepthContract && m_sceneDepthResolver.IsValid()) {
                    if (!resolvedParticleSceneDepth.IsValid() || resolvedParticleDepthSource != depthForThisPass) {
                        const auto sourceDepth = depthForThisPass;
                        const std::string resolvePassName =
                            "_SceneDepthResolve/" + std::to_string(depthResolvePassCounter++);
                        m_renderGraph->AddComputePass(resolvePassName, [&, sourceDepth](vk::PassBuilder &builder) {
                            // Immediate raster dependency; no asynchronous overlap to gain.
                            builder.SetQueueRole(rhi::QueueRole::Graphics);
                            builder.ReadSampledDepth(sourceDepth, rhi::PipelineStage::ComputeShader);
                            auto target = builder.CreateTexture("SceneDepthResolved", width, height,
                                                                VK_FORMAT_R32_SFLOAT, VK_SAMPLE_COUNT_1_BIT);
                            resolvedParticleSceneDepth = builder.WriteStorageTexture(target);
                            const auto outputDepth = resolvedParticleSceneDepth;
                            return [this, sourceDepth, outputDepth, width, height,
                                    sampleCount = static_cast<uint32_t>(msaaSamples)](vk::RenderContext &ctx) {
                                m_sceneDepthResolver.Record(
                                    ctx.GetComputeCommandEncoder(), ctx.GetTextureView(sourceDepth),
                                    ctx.GetTextureView(outputDepth), width, height, sampleCount);
                            };
                        });
                        resolvedParticleDepthSource = sourceDepth;
                    }
                    particleSceneDepth = resolvedParticleSceneDepth;
                    particleSceneDepthIsDepth = false;
                } else {
                    if (hasDepthContract && msaaSamples != VK_SAMPLE_COUNT_1_BIT && !m_sceneDepthResolver.IsValid()) {
                        INXLOG_ERROR("SceneRenderGraph: soft particle depth resolve is unavailable for pass '",
                                     passDesc.name, "'");
                    }
                    // A queue range may deliberately overlap multiple surface
                    // passes. Soft particles can only run after opaque depth is
                    // complete, so an earlier pass is an ineligible route, not
                    // a graph failure. Leave the entries for a later pass whose
                    // contract reads the scene depth.
                    particleEntries.erase(
                        std::remove_if(particleEntries.begin(), particleEntries.end(),
                                       [](const auto &entry) { return entry.semantics.softParticles; }),
                        particleEntries.end());
                }
            }

            vk::ResourceHandle resolveTarget;
            if (!passDesc.resolveColor.empty()) {
                const auto resolveIt = customRTHandles.find(passDesc.resolveColor);
                if (resolveIt != customRTHandles.end())
                    resolveTarget = resolveIt->second;
            }

            // =================================================================
            // FullscreenQuad passes: fullscreen triangle with named shader,
            // push constants, and input texture sampling.
            // Uses FullscreenRenderer to manage pipeline cache + draw.
            //
            // MSAA handling:
            //   - Reading the MSAA backbuffer: a multisample image cannot be
            //     sampled by a regular sampler2D.  When MSAA is active, an
            //     automatic transfer pass resolves the backbuffer to the 1x
            //     resolve target before the first FullscreenQuad that reads
            //     it.  Subsequent reads reference the 1x resolve target.
            //   - Writing to the MSAA backbuffer: the pipeline sample count
            //     must match the render pass attachment. We propagate the
            //     actual MSAA sample count into the FullscreenPipelineKey.
            // =================================================================
            if (command && command->type == GraphCommandType::FullscreenQuad) {

                // Reflect once when building this graph, never in the frame loop.
                // Texture2DMS retains sample identity; Texture2D consumes resolved data.
                const auto authorProgram = command->fullscreenProgram;
                if (!authorProgram)
                    return;
                m_authorShaderGuids.insert(authorProgram->assetGuid);
                FullscreenParameters authorParameters;
                std::vector<GraphFullscreenInput> declaredInputs;
                try {
                    authorParameters = FullscreenRenderer::PrepareParameters(*authorProgram, command->parameters);
                    declaredInputs = PrepareGraphFullscreenInputs(m_pythonGraphDesc, passDesc, *command, *authorProgram,
                                                                  authorParameters);
                } catch (const std::invalid_argument &error) {
                    INXLOG_ERROR("SceneRenderGraph: fullscreen program rejected: ", error.what());
                    m_rejectedFullscreenSourceRevision = m_pythonGraphSourceRevision;
                    m_needsRebuild = false;
                    m_needsCompile = false;
                    return;
                }
                struct FullscreenReadResource
                {
                    vk::ResourceHandle handle;
                    std::array<vk::ResourceHandle, EngineConfig::kFrameSlotCapacity> frameHandles{};
                    rhi::PixelFormat format = rhi::PixelFormat::Undefined;
                    bool depthRead = false;
                    bool storageBuffer = false;
                    bool frameLocal = false;
                    // Map nodes remain owned by this graph across frame rotation and camera cuts.
                    const bool *historyValidity = nullptr;
                    uint64_t byteOffset = 0;
                    uint64_t byteSize = 0;
                    uint32_t dataByteOffset = 0;
                    rhi::SamplerHandle sampler;
                };
                std::vector<FullscreenReadResource> fsReadInputs;
                fsReadInputs.reserve(declaredInputs.size());
                for (const auto &reflected : declaredInputs) {
                    const auto &shaderBinding = reflected.resource->binding;
                    if (const auto *description = reflected.buffer) {
                        const auto &frameBinding = frameBufferBindings[static_cast<size_t>(description->frameBuffer)];
                        const uint64_t inputByteSize =
                            description->HasFrameBuffer() ? frameBinding.byteSize : description->byteSize;
                        const auto &capabilities = m_vkCore->GetDeviceContext().GetRhiDevice().GetCapabilities();
                        const auto range = reflected.bufferLayout.BindRange(*description, inputByteSize, capabilities);
                        FullscreenReadResource input{};
                        input.handle = bufferHandles.at(description->name);
                        input.format = rhi::PixelFormat::Undefined;
                        input.storageBuffer = true;
                        input.byteOffset = range.offset;
                        input.byteSize = range.size;
                        input.dataByteOffset = range.dataOffset;
                        input.frameLocal = description->frameBuffer == GraphFrameBuffer::ViewLights;
                        if (input.frameLocal)
                            input.frameHandles = frameBinding.handles;
                        fsReadInputs.push_back(input);
                        continue;
                    }
                    const auto &texture = *reflected.texture;
                    const auto &name = texture.name;
                    const bool historyInput = reflected.history;
                    const uint32_t samples = texture.EffectiveSamples(static_cast<uint32_t>(msaaSamples));
                    auto source = texture.IsViewColor() ? m_importedColorTarget : customRTHandles.at(name);
                    auto format = texture.EffectiveFormat(m_renderView);
                    rhi::SamplerHandle sampler;
                    if (texture.IsSampledImport() || texture.role == GraphTextureRole::Persistent) {
                        const auto &imported = m_importedTextureBindings.at(name);
                        format = imported.format;
                        sampler = imported.sampler;
                    }
                    bool needsResolve;
                    try {
                        texture.ValidateSampledInput(shaderBinding, format, reflected.resource->name);
                        needsResolve = texture.NeedsSampleResolve(static_cast<uint32_t>(msaaSamples),
                                                                  shaderBinding.multisampled, format);
                    } catch (const std::invalid_argument &error) {
                        throw std::invalid_argument("Fullscreen pass '" + passDesc.name + "': " + error.what());
                    }
                    if (!needsResolve) {
                        FullscreenReadResource input{};
                        if (historyInput)
                            input.historyValidity = &m_temporalHistories.at(texture.temporalKey).valid;
                        input.handle = source;
                        input.format = format;
                        input.depthRead = texture.IsDepth();
                        input.sampler = sampler;
                        fsReadInputs.push_back(input);
                        continue;
                    }
                    const auto inputExtent = texture.ResolveExtent(width, height);
                    const auto inputWidth = inputExtent.first;
                    const auto inputHeight = inputExtent.second;
                    if (texture.IsDepth()) {
                        if (!m_sceneDepthResolver.IsValid()) {
                            INXLOG_ERROR("SceneRenderGraph: sampled MSAA depth resolve is unavailable for pass '",
                                         passDesc.name, "'");
                            return;
                        }
                        if (!resolvedParticleSceneDepth.IsValid() || resolvedParticleDepthSource != source) {
                            const auto resolveName = "_SceneDepthResolve/" + std::to_string(depthResolvePassCounter++);
                            m_renderGraph->AddComputePass(resolveName, [&](vk::PassBuilder &builder) {
                                builder.SetQueueRole(rhi::QueueRole::Graphics);
                                builder.ReadSampledDepth(source, rhi::PipelineStage::ComputeShader);
                                const auto target = builder.CreateTexture("SceneDepthResolved", inputWidth, inputHeight,
                                                                          VK_FORMAT_R32_SFLOAT, VK_SAMPLE_COUNT_1_BIT);
                                resolvedParticleSceneDepth = builder.WriteStorageTexture(target);
                                const auto outputDepth = resolvedParticleSceneDepth;
                                return [this, source, outputDepth, inputWidth, inputHeight,
                                        samples](vk::RenderContext &ctx) {
                                    m_sceneDepthResolver.Record(
                                        ctx.GetComputeCommandEncoder(), ctx.GetTextureView(source),
                                        ctx.GetTextureView(outputDepth), inputWidth, inputHeight, samples);
                                };
                            });
                            resolvedParticleDepthSource = source;
                        }
                        FullscreenReadResource input{};
                        input.handle = resolvedParticleSceneDepth;
                        input.format = rhi::PixelFormat::R32SFloat;
                        fsReadInputs.push_back(input);
                        continue;
                    }
                    // Camera color shares its existing resolve; transient MSAA color
                    // resolves at the consuming version, never by averaging owner IDs
                    // explicitly declared Texture2DMS in the shader.
                    vk::ResourceHandle resolved =
                        texture.IsViewColor() ? m_importedResolveTarget : vk::ResourceHandle{};
                    if (!texture.IsViewColor() || backbufferDirtySinceResolve) {
                        const auto resolveName = "__MSAA_resolve_pre_fs_" + std::to_string(msaaResolvePassCounter++);
                        m_renderGraph->AddTransferPass(resolveName, [&](vk::PassBuilder &builder) {
                            builder.SetQueueRole(rhi::QueueRole::Graphics);
                            builder.TransferRead(source);
                            if (!resolved.IsValid())
                                resolved = builder.CreateTexture("FullscreenColorResolved", inputWidth, inputHeight,
                                                                 rhi::ToVkFormat(format), VK_SAMPLE_COUNT_1_BIT);
                            resolved = builder.TransferWrite(resolved);
                            builder.SetRenderArea(inputWidth, inputHeight);
                            return [source, resolved, inputWidth, inputHeight](vk::RenderContext &ctx) {
                                ctx.GetTransferCommandEncoder().ResolveTexture(
                                    ctx.GetTextureHandle(source), ctx.GetTextureHandle(resolved),
                                    {rhi::TextureAspect::Color, 0, 0, 0, 0, inputWidth, inputHeight, 1});
                            };
                        });
                        if (texture.IsViewColor()) {
                            publishResourceVersion(resolved);
                            backbufferDirtySinceResolve = false;
                        }
                    }
                    FullscreenReadResource input{};
                    input.handle = resolved;
                    input.format = format;
                    fsReadInputs.push_back(input);
                }

                // Capture references for the execute lambda
                FullscreenRenderer *fsRenderer = &m_fullscreenRenderer;
                std::string shaderName = command->shaderName;
                std::string parameterBlock = command->parameterBlock;
                const bool fsDepthTest = command->depthTest;
                const bool fsAlphaBlend = command->alphaBlend;
                std::vector<vk::ResourceHandle> fsWrittenVersions(colorTargets.size());
                vk::ResourceHandle fsDepthTarget;
                vk::ResourceHandle fsReadOnlyDepth;
                vk::ResourceHandle fsWrittenDepthVersion;
                if (!passDesc.writeDepth.empty())
                    fsDepthTarget = customRTHandles.at(passDesc.writeDepth);
                else if (const auto *depth = ResolveGraphReadOnlyDepth(m_pythonGraphDesc, passDesc))
                    fsReadOnlyDepth = customRTHandles.at(depth->name);

                const auto fsPassExtent = ResolveGraphPassExtent(m_pythonGraphDesc, passDesc, width, height);
                const auto fsPassWidth = fsPassExtent.first;
                const auto fsPassHeight = fsPassExtent.second;

                bool fusedFinalBackbufferResolve = false;
                if (!resolveTarget.IsValid() && lastBackbufferWriterPassIndex == passIndex && writesBackbuffer &&
                    colorTargets.size() == 1 && colorTargets.count(0) == 1 && fsPassWidth == width &&
                    fsPassHeight == height && m_importedResolveTarget.IsValid() &&
                    std::none_of(fsReadInputs.begin(), fsReadInputs.end(), [&](const auto &input) {
                        return !input.storageBuffer && input.handle.id == m_importedResolveTarget.id;
                    })) {
                    resolveTarget = m_importedResolveTarget;
                    fusedFinalBackbufferResolve = true;
                }

                vk::ResourceHandle fsResolvedVersion;
                const auto fullscreenPipeline = m_fullscreenPassPipelines[passIndex];
                if (!fullscreenPipeline->Entry().pipeline.IsValid())
                    m_pendingFullscreenPipelines.push_back(fullscreenPipeline);
                const auto pass =
                    m_renderGraph->AddPass(passDesc.name, [=, &fsWrittenVersions, &fsResolvedVersion,
                                                           &fsWrittenDepthVersion](vk::PassBuilder &builder) {
                        builder.SetSideEffect(passDesc.sideEffect || writesPersistent);
                        // Declare read dependencies for DAG edges + barriers
                        for (const auto &input : fsReadInputs) {
                            if (input.storageBuffer) {
                                if (input.frameLocal) {
                                    for (const auto handle : input.frameHandles) {
                                        if (handle.IsValid())
                                            builder.ReadStorageBuffer(handle, rhi::PipelineStage::FragmentShader);
                                    }
                                } else {
                                    builder.ReadStorageBuffer(input.handle, rhi::PipelineStage::FragmentShader);
                                }
                            } else if (input.depthRead) {
                                builder.ReadSampledDepth(input.handle);
                            } else {
                                builder.Read(input.handle);
                            }
                        }
                        if (viewShadowInput.IsValid() &&
                            std::none_of(fsReadInputs.begin(), fsReadInputs.end(),
                                         [&](const auto &input) { return input.handle == viewShadowInput; })) {
                            builder.ReadSampledDepth(viewShadowInput);
                        }
                        if (sunMaskInput.IsValid() &&
                            std::none_of(fsReadInputs.begin(), fsReadInputs.end(),
                                         [&](const auto &input) { return input.handle == sunMaskInput; }))
                            builder.Read(sunMaskInput);
                        if (authorProgram->UsesViewBinding(2) || authorProgram->UsesViewBinding(3)) {
                            for (const auto &resources : forwardPlusResources) {
                                if (!resources.canonicalLights.IsValid() || !resources.headers.IsValid() ||
                                    !resources.lightMasks.IsValid()) {
                                    continue;
                                }
                                builder.ReadStorageBuffer(resources.canonicalLights,
                                                          rhi::PipelineStage::FragmentShader);
                                builder.ReadStorageBuffer(resources.headers, rhi::PipelineStage::FragmentShader);
                                builder.ReadStorageBuffer(resources.lightMasks, rhi::PipelineStage::FragmentShader);
                            }
                        }
                        for (const auto &[slot, target] : colorTargets)
                            fsWrittenVersions[slot] = builder.WriteColor(target, slot);
                        if (resolveTarget.IsValid())
                            fsResolvedVersion = builder.WriteResolve(resolveTarget);
                        if (fsDepthTarget.IsValid())
                            fsWrittenDepthVersion = builder.WriteDepth(fsDepthTarget);
                        else if (fsReadOnlyDepth.IsValid())
                            builder.ReadDepth(fsReadOnlyDepth);
                        builder.SetDepthTest(fsDepthTest);
                        // Replacement passes fully define color. Partial coverage
                        // and blending load the preceding graph version unless the
                        // author explicitly clears it; never load a new transient.
                        if (clearColor)
                            builder.SetClearColor(clearColorR, clearColorG, clearColorB, clearColorA);
                        else if (GraphFullscreenReplacesColor(command))
                            builder.SetClearColor(0.0F, 0.0F, 0.0F, 0.0F);
                        if (clearDepth && fsDepthTarget.IsValid())
                            builder.SetClearDepth(clearDepthVal, 0);
                        builder.SetRenderArea(fsPassWidth, fsPassHeight);
                        return [=](vk::RenderContext &ctx) {
                            // Resolve input texture views using a stack path for the common case.
                            FullscreenResourceInput inputsStack[8] = {};
                            std::vector<FullscreenResourceInput> inputsHeap;
                            FullscreenResourceInput *inputs = inputsStack;
                            if (fsReadInputs.size() > 8) {
                                inputsHeap.resize(fsReadInputs.size());
                                inputs = inputsHeap.data();
                            }
                            const uint32_t inputCount = static_cast<uint32_t>(fsReadInputs.size());
                            for (uint32_t i = 0; i < inputCount; ++i) {
                                const auto &input = fsReadInputs[i];
                                if (input.storageBuffer) {
                                    auto resource = input.handle;
                                    auto byteSize = input.byteSize;
                                    if (input.frameLocal) {
                                        const auto slot =
                                            m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                                        resource = input.frameHandles[slot];
                                        byteSize = m_cameraCanonicalLights.Frame(slot).capacityBytes;
                                    }
                                    inputs[i].buffer = ctx.GetBufferHandle(resource);
                                    inputs[i].byteOffset = input.byteOffset;
                                    inputs[i].byteSize = byteSize;
                                    inputs[i].dataByteOffset = input.dataByteOffset;
                                    if (!inputs[i].buffer.IsValid()) {
                                        INXLOG_ERROR("FullscreenQuad '", shaderName,
                                                     "': input buffer is unavailable at binding ", i);
                                        return;
                                    }
                                    continue;
                                }
                                inputs[i].view = ctx.GetTextureView(input.handle);
                                inputs[i].sampler = input.sampler;
                                inputs[i].format = input.format;
                                inputs[i].depthRead = input.depthRead;
                                inputs[i].historyValid = input.historyValidity && *input.historyValidity;
                                if (!inputs[i].view.IsValid()) {
                                    INXLOG_ERROR("FullscreenQuad '", shaderName,
                                                 "': input texture view is unavailable at binding ", i);
                                    return;
                                }
                            }

                            const auto &entry = fullscreenPipeline->Entry();

                            const auto *values = parameterBlock.empty()
                                                     ? nullptr
                                                     : m_submittedParameterBlocks.at(parameterBlock).values->data();
                            const auto &frame = m_perViewFrames[m_vkCore->GetCurrentFrameSlot()];
                            const auto *perView = &frame.fullscreenBindings;
                            FullscreenViewBindings passBindings;
                            if (sunMaskInput.IsValid()) {
                                passBindings = *perView;
                                passBindings.textures[kSunShadowMaskViewBinding] =
                                    SunShadowMaskBinding(ctx.GetTextureView(sunMaskInput));
                                perView = &passBindings;
                            }
                            const FullscreenViewResources viewResources{
                                {0, rhi::BindingType::UniformBuffer, frame.globals.buffer, 0, sizeof(EngineGlobalsUBO)},
                                perView,
                            };
                            fsRenderer->DrawProgram(ctx.GetGraphicsCommandEncoder(), entry, inputs, authorParameters,
                                                    values, viewResources);
                        };
                    });
                trackAuthorPass(pass);
                for (const auto version : fsWrittenVersions)
                    publishResourceVersion(version);
                publishResourceVersion(fsResolvedVersion);
                publishResourceVersion(fsWrittenDepthVersion);
                if (sharedDepth.IsValid() && sharedDepth.id == fsWrittenDepthVersion.id) {
                    sharedDepth = fsWrittenDepthVersion;
                    m_importedDepthTarget = sharedDepth;
                }

                if (writesBackbuffer) {
                    backbufferDirtySinceResolve = !fusedFinalBackbufferResolve;
                }
                continue;
            }

            // Resolve the sample at this pass's position, after earlier writers
            // published their SSA versions. An upfront handle would read v0.
            std::vector<vk::ResourceHandle> drawTextureReads;
            if (const auto inputs = m_drawTextureInputs.find(passDesc.name); inputs != m_drawTextureInputs.end()) {
                for (const auto &generation : inputs->second) {
                    const auto resources = m_renderGraph->ImportRenderTexture(
                        "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
                    drawTextureReads.push_back(generation->multisampleColor ? resources.resolve : resources.color);
                }
            }
            std::vector<vk::ResourceHandle> writtenColorVersions;
            vk::ResourceHandle writtenDepthVersion;
            vk::ResourceHandle writtenResolveVersion;
            const bool usesShadowRendererList = command && command->type == GraphCommandType::DrawShadowCasters;
            const bool usesMeshVisibility =
                command && UsesUnorderedSceneMeshBatches(*command) && m_meshVisibility && m_meshVisibility->active;
            const bool usesVisibleRendererList = command && (command->type == GraphCommandType::DrawRenderers ||
                                                             command->type == GraphCommandType::DrawSkybox);
            VkFormat shadowDepthFormat = VK_FORMAT_D32_SFLOAT;
            if (usesShadowRendererList && !passDesc.writeDepth.empty()) {
                const auto shadowDepthIt = texDescMap.find(passDesc.writeDepth);
                if (shadowDepthIt != texDescMap.end())
                    shadowDepthFormat = rhi::ToVkFormat(shadowDepthIt->second->format);
            }
            const int shadowQueueMin = command ? command->queueMin : 0;
            const int shadowQueueMax = command ? command->queueMax : 2999;
            const int shadowLightIndex = command ? command->lightIndex : 0;
            const vk::ResourceHandle rendererListHandle =
                usesShadowRendererList ? m_shadowRendererList
                                       : (usesVisibleRendererList ? m_visibleRendererList : vk::ResourceHandle{});
            const auto selectiveSource = worldUIOpaqueSources.find(passDesc.name);
            if (selectiveSource != worldUIOpaqueSources.end()) {
                if (!primaryColorTarget.IsValid() || !sharedDepth.IsValid() || colorTargets.size() != 1 ||
                    colorTargets.begin()->first != 0) {
                    INXLOG_ERROR("Selective World UI requires one existing color target and scene depth");
                    return;
                }
                const auto &worldUIOpaqueSource = selectiveSource->second;
                const auto worldUIDepthRuns = m_screenUIRenderer->GetWorldDepthRuns(
                    m_drawView, cameraWorldUIMask & command->worldUILayerMask, m_worldUISnapshot);
                const auto opaqueCommand = worldUIOpaqueSource.draw;
                auto replayPipeline = m_pythonMaterialPasses.at(worldUIOpaqueSource.passName);
                const auto uiMaterialPass = m_pythonMaterialPasses.at(passDesc.name);
                const uint32_t worldUILayerMask = command->worldUILayerMask;
                replayPipeline.target = ShaderCompileTarget::Depth;
                replayPipeline.colorFormats.clear();
                replayPipeline.depthReadOnly = false;
                std::vector<vk::ResourceHandle> replayTextureReads;
                if (const auto inputs = m_drawTextureInputs.find(worldUIOpaqueSource.passName);
                    inputs != m_drawTextureInputs.end()) {
                    for (const auto &generation : inputs->second) {
                        const auto resources = m_renderGraph->ImportRenderTexture(
                            "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
                        replayTextureReads.push_back(generation->multisampleColor ? resources.resolve
                                                                                  : resources.color);
                    }
                }
                std::unordered_map<uint64_t, vk::ResourceHandle> alternateDepths;
                for (const auto &run : worldUIDepthRuns) {
                    const uint64_t excludedId = run.ignoredOccluderId;
                    if (!excludedId || alternateDepths.count(excludedId))
                        continue;
                    const std::string replayName = passDesc.name + "/Exclude/" + std::to_string(excludedId);
                    auto alternateDepth = m_renderGraph->RegisterTransientTexture(replayName + "/Depth", width, height,
                                                                                  depthFormat, msaaSamples);
                    vk::ResourceHandle writtenAlternateDepth;
                    m_renderGraph->AddPass(replayName, [=, &writtenAlternateDepth](vk::PassBuilder &builder) {
                        builder.ReadRendererList(m_visibleRendererList);
                        DeclareMaterialBufferReads(builder, worldUIOpaqueSource.passName);
                        for (const auto texture : replayTextureReads)
                            builder.Read(texture,
                                         rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader);
                        writtenAlternateDepth = builder.WriteDepth(alternateDepth);
                        builder.SetRenderArea(width, height);
                        builder.SetClearDepth(0.0f, 0);
                        return [this, vkCore, opaqueCommand, replayPipeline, excludedId, width,
                                height](vk::RenderContext &ctx) {
                            const auto *list = ctx.GetRendererList(m_visibleRendererList);
                            const auto *draws = list ? &list->DrawCalls() : nullptr;
                            if (!vkCore->UsesDrawCalls(draws))
                                vkCore->SetDrawCalls(draws);
                            vkCore->DrawSceneFiltered(
                                ctx.GetCommandBuffer(), width, height, GetPerViewBindGroup(), GetViewGlobalsBinding(),
                                m_drawView, RenderDrawSet::Scene, opaqueCommand.queueMin, opaqueCommand.queueMax,
                                opaqueCommand.sortMode, "", opaqueCommand.passTag, &replayPipeline,
                                opaqueCommand.materialFilter, nullptr, excludedId, true);
                        };
                    });
                    alternateDepths.emplace(excludedId, writtenAlternateDepth);
                }

                vk::ResourceHandle currentColor = primaryColorTarget;
                for (size_t runIndex = 0; runIndex < worldUIDepthRuns.size(); ++runIndex) {
                    const auto run = worldUIDepthRuns[runIndex];
                    const auto runDepth =
                        run.ignoredOccluderId ? alternateDepths.at(run.ignoredOccluderId) : sharedDepth;
                    const std::string runName = passDesc.name + "/Run/" + std::to_string(runIndex);
                    const bool lastRun = runIndex + 1 == worldUIDepthRuns.size();
                    vk::ResourceHandle writtenColor;
                    vk::ResourceHandle writtenResolve;
                    const auto pass =
                        m_renderGraph->AddPass(runName, [=, &writtenColor, &writtenResolve](vk::PassBuilder &builder) {
                            builder.SetSideEffect(passDesc.sideEffect || writesPersistent);
                            builder.ReadDepth(runDepth);
                            for (const auto texture : drawTextureReads)
                                builder.Read(texture,
                                             rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader);
                            writtenColor = builder.WriteColor(currentColor, 0);
                            if (lastRun && resolveTarget.IsValid())
                                writtenResolve = builder.WriteResolve(resolveTarget);
                            builder.SetRenderArea(width, height);
                            return [this, vkCore, uiMaterialPass, worldUILayerMask, run, width,
                                    height](vk::RenderContext &ctx) {
                                m_screenUIRenderer->RenderWorld(
                                    ctx.GetCommandBuffer(), width, height, m_cachedProj * m_drawView,
                                    uiMaterialPass.RenderingSignature(), vkCore->GetCurrentFrameSlot(),
                                    worldUILayerMask & (m_cachedCameraView.cullingMask),
                                    {GetPerViewBindGroup(), vkCore->ResolveViewGlobalsBinding(GetViewGlobalsBinding())},
                                    m_drawView, m_cachedProj, m_hasBillboardView ? m_billboardView : m_drawView,
                                    run.firstOrdinal, run.endOrdinal, m_worldUISnapshot);
                            };
                        });
                    trackAuthorPass(pass);
                    currentColor = writtenColor;
                    publishResourceVersion(writtenColor);
                    publishResourceVersion(writtenResolve);
                }
                if (writesBackbuffer)
                    backbufferDirtySinceResolve = true;
                continue;
            }
            const auto prePassExtent = ResolveGraphPassExtent(m_pythonGraphDesc, passDesc, width, height);
            bool fusedFinalBackbufferResolve = false;
            if (!resolveTarget.IsValid() && lastBackbufferWriterPassIndex == passIndex && writesBackbuffer &&
                colorTargets.size() == 1 && colorTargets.count(0) == 1 && prePassExtent.first == width &&
                prePassExtent.second == height && !rendererListHandle.IsValid() &&
                !(command && command->type == GraphCommandType::DrawShadowCasters) &&
                m_importedResolveTarget.IsValid() &&
                std::none_of(colorReadHandles.begin(), colorReadHandles.end(),
                             [&](const auto &h) { return h.id == m_importedResolveTarget.id; }) &&
                std::none_of(drawTextureReads.begin(), drawTextureReads.end(),
                             [&](const auto &h) { return h.id == m_importedResolveTarget.id; }) &&
                std::none_of(inputBindingHandles.begin(), inputBindingHandles.end(),
                             [&](const auto &b) { return b.handle.id == m_importedResolveTarget.id; })) {
                resolveTarget = m_importedResolveTarget;
                fusedFinalBackbufferResolve = true;
            }
            const auto pass = m_renderGraph->AddPass(passDesc.name, [=, &sharedDepth, &writtenColorVersions,
                                                                     &writtenDepthVersion,
                                                                     &writtenResolveVersion](vk::PassBuilder &builder) {
                builder.SetSideEffect(passDesc.sideEffect || writesPersistent);
                // Local alias to make vkCore capturable by nested lambdas (MSVC C3481)
                InxVkCoreModular *localVkCore = vkCore;
                DeclareMaterialBufferReads(builder, passDesc.name);
                if (usesMeshVisibility) {
                    builder.ReadVertexBuffer(m_meshVisibility->visible);
                    builder.ReadIndirectBuffer(m_meshVisibility->arguments);
                    for (const auto stream : m_meshVisibility->instanceStreams)
                        builder.ReadStorageBuffer(stream, rhi::PipelineStage::AllGraphics);
                }

                struct ParticlePacket
                {
                    std::shared_ptr<particle::ParticleGpuOutputRenderer> renderer;
                    vk::ResourceHandle instances;
                    vk::ResourceHandle renderIndices;
                    vk::ResourceHandle indirectArguments;
                    rhi::BufferHandle drawRenderIndices;
                    uint32_t ownerLayerMask = 1u;
                };
                std::vector<ParticlePacket> particlePackets;
                particlePackets.reserve(particleEntries.size());

                if (command && command->type == GraphCommandType::DrawRenderers &&
                    IsForwardPlusMaterialPass(command->shaderTarget)) {
                    for (const auto &resources : forwardPlusResources) {
                        if (!resources.canonicalLights.IsValid() || !resources.headers.IsValid() ||
                            !resources.lightMasks.IsValid()) {
                            continue;
                        }
                        builder.ReadStorageBuffer(resources.canonicalLights, rhi::PipelineStage::FragmentShader);
                        builder.ReadStorageBuffer(resources.headers, rhi::PipelineStage::FragmentShader);
                        builder.ReadStorageBuffer(resources.lightMasks, rhi::PipelineStage::FragmentShader);
                    }
                    const bool hasLitParticles =
                        std::any_of(particleEntries.begin(), particleEntries.end(),
                                    [](const auto &entry) { return entry.semantics.receiveSceneLighting; });
                    if (hasLitParticles) {
                        for (const auto &resources : particleForwardPlusResources) {
                            if (!resources.canonicalLights.IsValid() || !resources.headers.IsValid() ||
                                !resources.lightMasks.IsValid()) {
                                continue;
                            }
                            builder.ReadStorageBuffer(resources.canonicalLights, rhi::PipelineStage::FragmentShader);
                            builder.ReadStorageBuffer(resources.headers, rhi::PipelineStage::FragmentShader);
                            builder.ReadStorageBuffer(resources.lightMasks, rhi::PipelineStage::FragmentShader);
                        }
                    }
                }
                for (const auto &entry : particleEntries) {
                    vk::ResourceHandle instances;
                    vk::ResourceHandle renderIndices;
                    vk::ResourceHandle indirectArguments;
                    rhi::BufferHandle drawRenderIndices = entry.renderIndices;
                    const auto sorted = particleGraphResources.find(entry.id);
                    if (!usesShadowRendererList && sorted != particleGraphResources.end()) {
                        instances = sorted->second.instances;
                        renderIndices = sorted->second.renderIndices;
                        indirectArguments = sorted->second.indirectArguments;
                        drawRenderIndices = sorted->second.drawRenderIndices;
                    } else {
                        const std::string prefix = "GpuParticle/" + std::to_string(entry.id);
                        instances = builder.ImportBuffer(prefix + "/Instances", entry.instances,
                                                         static_cast<uint64_t>(entry.capacity) *
                                                             particle::ParticleGpuRuntime::RenderInstanceStride);
                        renderIndices = builder.ImportBuffer(prefix + "/RenderIndices", entry.renderIndices,
                                                             static_cast<uint64_t>(entry.capacity) * sizeof(uint32_t));
                        indirectArguments = builder.ImportBuffer(prefix + "/Indirect", entry.indirectArguments, 16);
                        m_renderGraph->SetResourceInitialState(
                            instances, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
                        m_renderGraph->SetResourceInitialState(
                            indirectArguments, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
                        m_renderGraph->SetResourceInitialState(
                            renderIndices, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
                    }
                    if (!instances.IsValid() || !renderIndices.IsValid() || !indirectArguments.IsValid())
                        continue;
                    builder.ReadStorageBuffer(instances, rhi::PipelineStage::VertexShader);
                    builder.ReadStorageBuffer(renderIndices, rhi::PipelineStage::VertexShader);
                    if (entry.cullMode == particle::GpuParticleCullMode::RibbonSegments &&
                        sorted != particleGraphResources.end() && sorted->second.sourceRenderIndices.IsValid() &&
                        sorted->second.sourceRenderIndices.id != renderIndices.id) {
                        builder.ReadStorageBuffer(sorted->second.sourceRenderIndices, rhi::PipelineStage::VertexShader);
                    }
                    uint32_t staticBufferIndex = 0;
                    for (const auto &staticBuffer : entry.renderer->StaticVertexStorageBuffers()) {
                        const std::string name = "GpuParticle/" + std::to_string(entry.id) + "/StaticVertex" +
                                                 std::to_string(staticBufferIndex++);
                        const auto handle = builder.ImportBuffer(name, staticBuffer.buffer, staticBuffer.byteSize);
                        if (!handle.IsValid())
                            continue;
                        m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::Undefined,
                                                               rhi::Access::TransferWrite,
                                                               rhi::PipelineStage::Transfer);
                        builder.ReadStorageBuffer(handle, rhi::PipelineStage::VertexShader);
                    }
                    builder.ReadIndirectBuffer(indirectArguments);
                    particlePackets.push_back({entry.renderer, instances, renderIndices, indirectArguments,
                                               drawRenderIndices, entry.ownerLayerMask});
                }

                if (rendererListHandle.IsValid()) {
                    builder.ReadRendererList(rendererListHandle);
                    // A shadow pass with no casters must still clear a
                    // previously populated persistent atlas.
                    builder.SkipCallbackWhenRendererListsEmpty(!usesShadowRendererList && !usesMeshVisibility &&
                                                               particlePackets.empty());
                }

                const auto passExtent = ResolveGraphPassExtent(m_pythonGraphDesc, passDesc, width, height);
                const auto passWidth = passExtent.first;
                const auto passHeight = passExtent.second;
                const bool isShadowPass = command && command->type == GraphCommandType::DrawShadowCasters;
                if (isShadowPass)
                    builder.SetDrawCondition([this] { return m_shadowAtlasUpdateRequired; });

                // ----- Depth -----
                vk::ResourceHandle depth;
                if (!passDesc.writeDepth.empty()) {
                    // Every declared attachment has already been registered.
                    auto rtIt = customRTHandles.find(passDesc.writeDepth);
                    if (rtIt != customRTHandles.end()) {
                        depth = rtIt->second;
                        writtenDepthVersion = builder.WriteDepth(depth);
                        depth = writtenDepthVersion;
                    }
                }
                if (!depth.IsValid() && needsCreateDepth) {
                    // First pass that writes depth: create the shared resource
                    depth = builder.CreateDepthStencil("SceneDepth", width, height, depthFormat, msaaSamples);
                    writtenDepthVersion = builder.WriteDepth(depth);
                    depth = writtenDepthVersion;
                    // Store for subsequent passes (captured by ref)
                    sharedDepth = depth;
                } else if (!depth.IsValid() && writesDepth && depthForThisPass.IsValid()) {
                    // Later pass that also writes depth (rare)
                    writtenDepthVersion = builder.WriteDepth(depthForThisPass);
                } else if (!depth.IsValid() && passReadsDepth && depthForThisPass.IsValid()) {
                    // Pass reads depth (e.g., skybox, transparent) — attach as read-only
                    builder.ReadDepth(depthForThisPass);
                }
                if (particleSceneDepth.IsValid()) {
                    if (particleSceneDepthIsDepth)
                        builder.ReadSampledDepth(particleSceneDepth, rhi::PipelineStage::FragmentShader);
                    else
                        builder.Read(particleSceneDepth, rhi::PipelineStage::FragmentShader);
                }

                // Scene-sized depth textures are pre-registered in customRTHandles,
                // so later writers commonly take the first branch above. Keep the
                // shared read-only alias on the same SSA version; otherwise skybox
                // and editor passes keep reading the initial depth after it has been
                // overwritten, which creates a real physical-resource scheduling
                // cycle in the versioned RenderGraph.
                if (sharedDepth.IsValid() && writtenDepthVersion.IsValid() &&
                    sharedDepth.id == writtenDepthVersion.id) {
                    sharedDepth = writtenDepthVersion;
                }

                // ----- Color reads (non-depth textures) -----
                // Declare Read() for each color texture this pass reads.
                // This creates proper DAG edges and Vulkan barriers.
                for (const auto &readHandle : colorReadHandles) {
                    builder.Read(readHandle);
                }
                if (sunMaskInput.IsValid() &&
                    std::find(colorReadHandles.begin(), colorReadHandles.end(), sunMaskInput) == colorReadHandles.end())
                    builder.Read(sunMaskInput);
                for (const auto handle : drawTextureReads)
                    builder.Read(handle, rhi::RenderTextureSampleStages);

                // ----- Input binding reads (sampled textures, e.g. shadow map) -----
                // Input bindings reference textures by name for descriptor
                // binding at draw time. We also need DAG edges here so that:
                //   1. The writer pass is not dead-pass-culled.
                //   2. Vulkan barriers transition the texture for shader read.
                for (const auto &binding : inputBindingHandles) {
                    if (binding.isDepth) {
                        builder.ReadSampledDepth(binding.handle);
                    } else {
                        builder.Read(binding.handle);
                    }
                }
                if (viewShadowInput.IsValid() &&
                    std::none_of(inputBindingHandles.begin(), inputBindingHandles.end(),
                                 [&](const auto &input) { return input.handle == viewShadowInput; }))
                    builder.ReadSampledDepth(viewShadowInput);

                // ----- Color outputs (MRT) -----
                // Write all declared color targets at their respective slots.
                for (const auto &[slot, handle] : colorTargets) {
                    auto written = builder.WriteColor(handle, slot);
                    if (written.IsValid())
                        writtenColorVersions.push_back(written);
                }

                // ----- MSAA Resolve (only on the last backbuffer pass) -----
                if (resolveTarget.IsValid()) {
                    writtenResolveVersion = builder.WriteResolve(resolveTarget);
                }

                // ----- Render area -----
                builder.SetRenderArea(passWidth, passHeight);
                // ----- Clear values -----
                if (clearColor) {
                    builder.SetClearColor(clearColorR, clearColorG, clearColorB, clearColorA);
                }
                if (clearDepth && !isShadowPass) {
                    builder.SetClearDepth(clearDepthVal, 0);
                }

                return [this, callback, passWidth, passHeight, inputBindingHandles, isShadowPass, rendererListHandle,
                        usesShadowRendererList, shadowDepthFormat, localVkCore, particlePackets, particlePass,
                        particleSceneDepth, particleSceneDepthIsDepth, sunMaskInput, shadowQueueMin, shadowQueueMax,
                        shadowLightIndex](vk::RenderContext &ctx) {
                    if (rendererListHandle.IsValid()) {
                        const RendererList *rendererList = ctx.GetRendererList(rendererListHandle);
                        if (usesShadowRendererList) {
                            localVkCore->SetShadowDrawCalls(rendererList ? &rendererList->DrawCalls() : nullptr);
                        } else {
                            const auto *drawCalls = rendererList ? &rendererList->DrawCalls() : nullptr;
                            if (!localVkCore->UsesDrawCalls(drawCalls))
                                localVkCore->SetDrawCalls(drawCalls);
                        }
                    }
                    if (isShadowPass) {
                        VkClearAttachment clearAttachment{};
                        clearAttachment.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                        clearAttachment.clearValue.depthStencil = {0.0f, 0};
                        VkClearRect clearRect{};
                        clearRect.rect.offset = {0, 0};
                        clearRect.rect.extent = {passWidth, passHeight};
                        clearRect.baseArrayLayer = 0;
                        clearRect.layerCount = 1;
                        vkCmdClearAttachments(ctx.GetCommandBuffer(), 1, &clearAttachment, 1, &clearRect);
                        auto &encoder = ctx.GetGraphicsCommandEncoder();
                        localVkCore->DrawShadowCasters(
                            ctx.GetCommandBuffer(), passWidth, passHeight, shadowQueueMin, shadowQueueMax,
                            m_shadowCameraResourceId, GetViewGlobalsBinding().buffer,
                            m_viewLighting.Lights().GetShadowFrame(), shadowLightIndex, shadowDepthFormat,
                            [&](uint32_t, const lighting::ShadowView &activeShadowView,
                                const ShaderViewBindings &shadowBindings) {
                                particle::GpuParticleViewConstants shadowView;
                                // Particle billboards expand along these axes in
                                // the vertex shader; the caster pass must face
                                // the light, not the camera, or the quads
                                // collapse into degenerate shadow silhouettes.
                                shadowView.cameraRight = {
                                    activeShadowView.viewRight.x,
                                    activeShadowView.viewRight.y,
                                    activeShadowView.viewRight.z,
                                    0.0f,
                                };
                                shadowView.cameraUp = {
                                    activeShadowView.viewUp.x,
                                    activeShadowView.viewUp.y,
                                    activeShadowView.viewUp.z,
                                    0.0f,
                                };
                                for (const auto &packet : particlePackets) {
                                    shadowView.objectData[2] = packet.ownerLayerMask;
                                    if (packet.renderer->RecordDraw(
                                            encoder, particlePass, ctx.GetBufferHandle(packet.indirectArguments),
                                            shadowView, shadowBindings, packet.drawRenderIndices))
                                        ctx.RecordParticleDraw(true);
                                }
                            });
                        CommitShadowAtlasUpdate();
                        return;
                    }
                    const auto sunMask =
                        sunMaskInput.IsValid() ? ctx.GetTextureView(sunMaskInput) : rhi::TextureViewHandle{};
                    if (callback)
                        callback(ctx, passWidth, passHeight, GetSunMaskViewGroup(sunMask, false));
                    if (!particlePackets.empty()) {
                        particle::GpuParticleViewConstants view;
                        const glm::mat4 inverseView = glm::inverse(m_cachedView);
                        std::memcpy(view.cameraRight.data(), &inverseView[0][0], sizeof(glm::vec4));
                        std::memcpy(view.cameraUp.data(), &inverseView[1][0], sizeof(glm::vec4));
                        std::memcpy(view.alignmentReference.data(), &inverseView[3][0], sizeof(glm::vec4));
                        view.depthReconstruct = {m_cachedProj[2][2], m_cachedProj[3][2], m_cachedProj[2][3],
                                                 m_cachedProj[3][3]};
                        auto &encoder = ctx.GetGraphicsCommandEncoder();
                        const auto sceneDepth = particleSceneDepth.IsValid() ? ctx.GetTextureView(particleSceneDepth)
                                                                             : rhi::TextureViewHandle{};
                        const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                        const auto &viewFrame = m_perViewFrames[frameIndex];
                        const ShaderViewBindings particlePerView{m_perViewLayout, GetSunMaskViewGroup(sunMask, true),
                                                                 viewFrame.globals.buffer};
                        for (const auto &packet : particlePackets) {
                            const uint32_t cameraMask = m_cachedCameraView.cullingMask;
                            if ((packet.ownerLayerMask & cameraMask) == 0)
                                continue;
                            auto packetView = view;
                            packetView.objectData[2] = packet.ownerLayerMask;
                            if (packet.renderer->RecordDraw(
                                    encoder, particlePass, ctx.GetBufferHandle(packet.indirectArguments), packetView,
                                    particlePerView, packet.drawRenderIndices,
                                    packet.renderer->RequiresSceneDepth() ? sceneDepth : rhi::TextureViewHandle{},
                                    particleSceneDepthIsDepth))
                                ctx.RecordParticleDraw(true);
                        }
                    }
                };
            });

            trackAuthorPass(pass);
            if (!particleEntries.empty()) {
                ParticlePipelinePass pipelines{particlePass, {}, particleSceneDepthIsDepth, particleShadowPass};
                pipelines.outputs.reserve(particleEntries.size());
                for (const auto &entry : particleEntries)
                    pipelines.outputs.emplace_back(entry.ownerLayerMask, entry.renderer);
                m_particlePipelinePasses.emplace(pass.id, std::move(pipelines));
            }
            for (const auto &written : writtenColorVersions)
                publishResourceVersion(written);
            publishResourceVersion(writtenDepthVersion);
            publishResourceVersion(writtenResolveVersion);

            if (sharedDepth.IsValid()) {
                m_importedDepthTarget = sharedDepth;
            }

            if (writesBackbuffer) {
                backbufferDirtySinceResolve = !fusedFinalBackbufferResolve;
            }
        }
        m_backbufferDirtySinceResolve = backbufferDirtySinceResolve || m_renderView.kind == rhi::RenderViewKind::Scene;

        // ====================================================================
        // Persistent outputs remain observable even when not used by the screen.
        struct SampledExportTexture
        {
            vk::ResourceHandle output;
            bool isDepth = false;
            rhi::PipelineStage stages = rhi::RenderTextureSampleStages;
        };
        std::vector<SampledExportTexture> sampledExportTextures;
        std::vector<vk::ResourceHandle> exportBuffers;
        for (const auto &texture : m_pythonGraphDesc.textures) {
            if (texture.role != GraphTextureRole::Persistent && texture.role != GraphTextureRole::TemporalRead &&
                texture.role != GraphTextureRole::TemporalWrite)
                continue;
            // Every imported attachment leaves the graph in its declared
            // handoff layout, including unsampleable MSAA/depth attachments.
            const bool sampleable =
                texture.samples == 1 &&
                (!texture.IsDepth() || texture.AcquireRenderTextureGeneration()->description.sampledDepth);
            const auto output = customRTHandles.at(texture.name);
            if (!sampleable) {
                m_renderGraph->AddPass("__Export/" + texture.name,
                                       [output, isDepth = texture.IsDepth()](vk::PassBuilder &builder) {
                                           if (isDepth)
                                               builder.PrepareDepthStencilAttachment(output);
                                           else
                                               builder.PrepareColorAttachment(output);
                                           builder.SetSideEffect();
                                           return [](vk::RenderContext &) {};
                                       });
                continue;
            }
            const auto stages = texture.IsTemporalHistory() ? m_temporalHistories.at(texture.temporalKey).sampleStages
                                                            : rhi::RenderTextureSampleStages;
            sampledExportTextures.push_back({output, texture.IsDepth(), stages});
        }

        for (const auto &buffer : m_pythonGraphDesc.buffers) {
            if (buffer.exportLayout)
                exportBuffers.push_back(bufferHandles.at(buffer.name));
        }

        if (!sampledExportTextures.empty() || !exportBuffers.empty()) {
            m_renderGraph->AddPass("__ExportResources",
                                   [sampledExportTextures = std::move(sampledExportTextures),
                                    exportBuffers = std::move(exportBuffers)](vk::PassBuilder &builder) {
                                       for (const auto &tex : sampledExportTextures) {
                                           if (tex.isDepth)
                                               builder.ReadSampledDepth(tex.output, tex.stages);
                                           else
                                               builder.Read(tex.output, tex.stages);
                                       }
                                       for (const auto &value : exportBuffers)
                                           builder.ReadStorageBuffer(value, rhi::PipelineStage::AllCommands);
                                       builder.SetSideEffect();
                                       return [](vk::RenderContext &) {};
                                   });
        }

        // Terminal Scene raster stage. Only resolve and publication follow.
        if (m_renderView.kind == rhi::RenderViewKind::Scene) {
            const auto overlayDepth = AppendEditorOverlayDepth(sharedDepth, width, height);
            auto color = AppendGizmoPass("_ComponentGizmos", m_importedColorTarget, overlayDepth, 10000, 20000);
            color = AppendGizmoPass("_EditorGizmos", color, overlayDepth, 20001, 25000);
            color = AppendEditorOutline(color);
            publishResourceVersion(AppendGizmoPass("_EditorTools", color, overlayDepth, 25001, 30000, "preserve"));
        }
    }

    // Set output for proper resource tracking and dead-pass culling.
    FinalizeGraphOutput(customRTHandles);

    ++m_graphBuildRevision;
    m_particleDrawRegistryRevision = m_particleDrawRegistry ? m_particleDrawRegistry->Revision() : 0;
    m_graphBuilt = true;
}

} // namespace infernux
