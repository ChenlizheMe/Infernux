#include "FullscreenRenderer.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "SceneDrawRouting.h"
#include "SceneRenderGraphBackend.h"
#include "SceneRenderTarget.h"
#include "VkSceneMeshVisibility.h"
#include "raytracing/RayWorldGeometry.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkPipelineManager.h"
#include "vk/VulkanRhiDevice.h"
#include <algorithm>
#include <core/error/InxError.h>
#include <functional>
#include <stdexcept>

namespace infernux
{

bool SceneRenderGraph::ApplyPythonGraph(const RenderGraphDescription &desc)
{
    if (desc.sourceRevision != 0 && m_rejectedGraphSourceRevision == desc.sourceRevision)
        return false;
    if (!m_backend->vkCore || !m_sceneTarget) {
        INXLOG_ERROR("SceneRenderGraph::ApplyPythonGraph: Not initialized");
        return false;
    }

    const auto rejectGraph = [&](RenderGraphDescription attempted) {
        m_graphResults.Cancel("render graph was rejected");
        RetireWorkInstances();
        if (m_backend->graphBindings)
            m_backend->graphBindings->Reset();
        m_pendingFullscreenPipelines.clear();
        m_particlePipelinePasses.clear();
        m_particlePipelinesPending = false;
        m_fullscreenPassPipelines.clear();
        m_liveBufferInputs.clear();
        m_pythonGraphDesc = std::move(attempted);
        m_worldRayRequested = false;
        m_worldRayPending = false;
        m_backend->worldRayHandles = {};
        m_worldRayPublication.reset();
        m_worldRayBuffers = {};
        SetRayLitProgram({});
        m_hasPythonGraph = true;
        m_pythonGraphValid = false;
        m_graphBuilt = false;
        m_needsRebuild = true;
        m_pythonGraphSourceRevision = 0;
        m_backend->pythonCallbacks.clear();
        m_pythonMaterialPasses.clear();
        m_materialTextureReads.clear();
        m_materialBufferReads.clear();
        m_viewShadowAtlas = nullptr;
        m_parameterBlocks.clear();
        m_submittedParameterBlocks.clear();
        ++m_resourceAccessRevision;
        return false;
    };
    RenderGraphDescription normalizedDesc;
    try {
        normalizedDesc = NormalizeRenderGraphForOutput(
            desc, HasOutputTexture(), m_renderView.samples, m_renderView.colorFormat,
            [this](const auto &name) { return m_backend->vkCore->AcquireFullscreenProgram(name); },
            /*forwardTemporalColor=*/true);
        SetRayLitProgram(ResolveGraphRayLitProgram(normalizedDesc));
        for (auto &pass : normalizedDesc.passes) {
            for (auto &command : pass.commands) {
                if (command.type != GraphCommandType::FullscreenQuad)
                    continue;
                if (const auto &program = command.fullscreenProgram) {
                    m_graphShaderIdentifiers.insert(program->assetGuid);
                    const auto prepared = FullscreenRenderer::PrepareParameters(*program, command.parameters);
                    ValidateFullscreenHistories(*program, prepared, command, pass, normalizedDesc);
                    for (size_t index = 0; index < command.parameters.size(); ++index)
                        command.parameters[index].second = prepared.values[index];
                }
            }
        }
    } catch (const std::invalid_argument &error) {
        INXLOG_ERROR("SceneRenderGraph::ApplyPythonGraph: ", error.what());
        m_rejectedGraphSourceRevision = desc.sourceRevision;
        return rejectGraph(desc);
    }
    m_needsRebuild = m_needsRebuild || m_rejectedGraphSourceRevision.has_value();
    m_rejectedGraphSourceRevision.reset();
    for (auto &buffer : normalizedDesc.buffers)
        if (buffer.input)
            buffer.computeBuffer = buffer.input->GetValue();
    const auto callbackTarget = GetEditorOverlayMaterialPass().RenderingSignature();
    const bool topologyChanged = !m_pythonGraphValid || !RenderGraphTopologyEquals(normalizedDesc, m_pythonGraphDesc);
    const bool callbackContractChanged =
        m_pythonCallbackTarget != callbackTarget || m_pythonCallbackInvertCulling != m_cameraInvertCulling;
    const auto publishParameterValues = [&] {
        std::vector<GraphParameterBlockUpdate> updates;
        for (const auto &pass : normalizedDesc.passes) {
            const auto *command = pass.PrimaryCommand();
            if (command && !command->parameterBlock.empty())
                updates.push_back({command->parameterBlock, 0, command->parameters});
        }
        UpdateParameterBlocks(updates);
    };
    if (!normalizedDesc.RenderTextureLayoutsCurrent()) {
        INXLOG_ERROR("SceneRenderGraph::ApplyPythonGraph: RenderTexture attachment layout changed");
        return rejectGraph(std::move(normalizedDesc));
    }
    if (!ValidateOutputTextureAliases(normalizedDesc))
        return rejectGraph(std::move(normalizedDesc));
    if (topologyChanged || callbackContractChanged ||
        (desc.sourceRevision != 0 && desc.sourceRevision != m_pythonGraphSourceRevision)) {
        m_rejectedWorldUIDepth.reset();
        m_graphResults.Reset("render graph definition changed");
    }
    if (!topologyChanged && !callbackContractChanged) {
        // Logical topology is unchanged. Completed-World resource values
        // replace only their publication; Work instances retain private state.
        m_pythonGraphDesc.buffers = std::move(normalizedDesc.buffers);
        m_pythonGraphDesc.workBindings = std::move(normalizedDesc.workBindings);
        for (size_t index = 0; index < normalizedDesc.textures.size(); ++index)
            m_pythonGraphDesc.textures[index].renderTextureGeneration =
                std::move(normalizedDesc.textures[index].renderTextureGeneration);
        CacheLiveAuthorPasses();
        for (size_t pass = 0; pass < normalizedDesc.passes.size(); ++pass)
            for (size_t command = 0; command < normalizedDesc.passes[pass].commands.size(); ++command) {
                auto &destination = m_pythonGraphDesc.passes[pass].commands[command];
                auto &source = normalizedDesc.passes[pass].commands[command];
                if (destination.fullscreenProgram != source.fullscreenProgram) {
                    m_fullscreenPassPipelines.clear();
                    m_needsRebuild = true;
                }
                destination.fullscreenProgram = std::move(source.fullscreenProgram);
                destination.rendererSelection = std::move(source.rendererSelection);
                destination.overrideMaterialValue = std::move(source.overrideMaterialValue);
            }
        // Replaying an already-applied description must not clobber live
        // parameter blocks: effect edits arrive through UpdateParameterBlocks
        // *after* the description was built, so its parameter values
        // are only authoritative when a genuinely new Python build
        // (fresh source revision) is being applied.
        if (desc.sourceRevision == 0 || desc.sourceRevision != m_pythonGraphSourceRevision) {
            publishParameterValues();
        }
        if (desc.sourceRevision != 0) {
            m_pythonGraphSourceRevision = desc.sourceRevision;
            m_pythonGraphDesc.sourceRevision = desc.sourceRevision;
        }
        return true;
    }

    if (!ValidateRenderGraphDescription(normalizedDesc, m_renderView)) {
        return rejectGraph(std::move(normalizedDesc));
    }

    // A cold asset can postpone the replacement graph's build.
    m_graphBuilt = false;
    m_fullscreenPassPipelines.clear();
    RetireWorkInstances();
    m_backend->graphBindings->Reset();

    if (topologyChanged) {
        ++m_resourceAccessRevision;
        std::unordered_map<std::string, RuntimeParameterBlock> blocks;
        for (const auto &pass : normalizedDesc.passes) {
            const GraphCommandDesc *command = pass.PrimaryCommand();
            if (!command || command->parameterBlock.empty())
                continue;
            RuntimeParameterBlock block;
            auto values = std::make_shared<std::vector<ShaderParameterValue>>();
            block.names.reserve(command->parameters.size());
            values->reserve(command->parameters.size());
            for (size_t i = 0; i < command->parameters.size(); ++i) {
                block.names.push_back(command->parameters[i].first);
                values->push_back(command->parameters[i].second);
            }
            block.values = std::move(values);
            blocks.emplace(command->parameterBlock, std::move(block));
        }
        m_parameterBlocks = std::move(blocks);
        ++m_parameterBlockGeneration;
    } else if (desc.sourceRevision != m_pythonGraphSourceRevision) {
        publishParameterValues();
    }

    m_backend->pythonCallbacks.clear();
    m_pythonMaterialPasses.clear();

    InxVkCoreModular *vkCore = m_backend->vkCore;
    for (const auto &passDesc : normalizedDesc.passes) {
        const GraphCommandDesc *command = passDesc.PrimaryCommand();
        if (!command) {
            m_backend->pythonCallbacks[passDesc.name] = [](vk::RenderContext &, uint32_t, uint32_t,
                                                           rhi::BindGroupHandle) {};
            continue;
        }
        if (passDesc.type != GraphPassType::Raster) {
            m_backend->pythonCallbacks[passDesc.name] = [](vk::RenderContext &, uint32_t, uint32_t,
                                                           rhi::BindGroupHandle) {};
            continue;
        }
        const auto commandType = command->type;
        const int queueMin = command->queueMin;
        const int queueMax = command->queueMax;
        const int screenUIListIndex = command->screenUIList;
        const auto worldUILayerMask = command->worldUILayerMask;
        const int lightIndex = command->lightIndex;
        const std::string sortMode = command->sortMode;
        const std::string overrideMaterial = command->overrideMaterial;
        const std::string passTag = command->passTag;
        const GraphMaterialFilter materialFilter = command->materialFilter;
        MaterialPassPipelineDescriptor materialPass;
        if (commandType == GraphCommandType::DrawRenderers || commandType == GraphCommandType::DrawShadowCasters ||
            commandType == GraphCommandType::DrawSkybox || commandType == GraphCommandType::DrawWorldUI ||
            commandType == GraphCommandType::DrawScreenUI) {
            materialPass = ResolveMaterialPass(normalizedDesc, passDesc, m_renderView, m_cameraInvertCulling);
            m_pythonMaterialPasses[passDesc.name] = materialPass;
        }

        m_backend->pythonCallbacks[passDesc.name] = [this, vkCore, commandType, queueMin, queueMax, screenUIListIndex,
                                                     worldUILayerMask, lightIndex, sortMode, overrideMaterial, command,
                                                     passTag, materialFilter,
                                                     materialPass](vk::RenderContext &ctx, uint32_t w, uint32_t h,
                                                                   rhi::BindGroupHandle viewGroup) {
            switch (commandType) {
            case GraphCommandType::DrawRenderers:
                vkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), w, h, viewGroup, m_backend->GetViewGlobalsBinding(),
                                          m_drawView, RenderDrawSet::Scene, queueMin, queueMax, sortMode,
                                          overrideMaterial, passTag, &materialPass, materialFilter,
                                          command->rendererSelection.get(), 0, false,
                                          UsesInstanceMotion(materialPass.target) ? &m_motionHistory : nullptr,
                                          command->overrideMaterialValue,
                                          UsesUnorderedSceneMeshBatches(*command) && m_backend->meshVisibility &&
                                                  m_backend->meshVisibility->active
                                              ? m_backend->meshVisibility.get()
                                              : nullptr);
                break;
            case GraphCommandType::DrawSkybox: {
                const int32_t skyboxQueue = EngineConfig::Get().skyboxQueue;
                vkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), w, h, GetPerViewBindGroup(),
                                          m_backend->GetViewGlobalsBinding(), m_drawView, RenderDrawSet::Skybox,
                                          skyboxQueue, skyboxQueue, "", "", "", &materialPass);
                break;
            }
            case GraphCommandType::DrawShadowCasters:
                vkCore->DrawShadowCasters(ctx.GetCommandBuffer(), w, h, queueMin, queueMax, m_shadowCameraResourceId,
                                          m_backend->GetViewGlobalsBinding().buffer,
                                          m_viewLighting.Lights().GetShadowFrame(), lightIndex);
                break;
            case GraphCommandType::DrawWorldUI:
                // World text is composited after temporal resolve. Sample offsets
                // belong to scene geometry, not the final positions of glyphs.
                if (m_screenUIRenderer)
                    m_screenUIRenderer->RenderWorld(
                        rhi::CommandRecordingHandle{ctx.GetCommandBuffer()}, w, h, m_cachedUnjitteredProj * m_drawView,
                        materialPass.RenderingSignature(), vkCore->GetCurrentFrameSlot(),
                        worldUILayerMask & (m_cachedCameraView.cullingMask),
                        {GetPerViewBindGroup(), vkCore->ResolveViewGlobalsBinding(m_backend->GetViewGlobalsBinding())},
                        m_drawView, m_cachedUnjitteredProj, m_hasBillboardView ? m_billboardView : m_drawView, 0,
                        0xffffffffu, m_worldUISnapshot);
                break;
            case GraphCommandType::DrawScreenUI:
                if (m_screenUIRenderer && m_screenUIOutput && m_renderView.kind != rhi::RenderViewKind::Scene) {
                    auto list = (screenUIListIndex == 0) ? ScreenUIList::Camera : ScreenUIList::Overlay;
                    const auto target = materialPass.RenderingSignature();
                    m_screenUIRenderer->Render(
                        rhi::CommandRecordingHandle{ctx.GetCommandBuffer()}, list, w, h, vkCore->GetCurrentFrameSlot(),
                        {GetPerViewBindGroup(), vkCore->ResolveViewGlobalsBinding(m_backend->GetViewGlobalsBinding())},
                        m_screenUISnapshot, &target);
                }
                break;
            case GraphCommandType::FullscreenQuad:
                // FullscreenQuad passes are handled entirely inside
                // BuildRenderGraph's execute lambda — the callback is a
                // no-op placeholder so the pass entry exists in m_backend->pythonCallbacks.
                break;
            default:
                break;
            }
        };
    }

    // Rebuilt callbacks borrow commands from normalizedDesc. Retain that
    // storage even when only the target signature changed, so those commands
    // cannot expire when this call returns.
    if (topologyChanged) {
        m_liveBufferInputs.clear();
        m_importedTextureBindings.clear();
        m_deferredFallbackInputs = {};
        m_emptyDeferredFallbackPasses.clear();
        m_depthPrepassDeferredFallbackPasses.clear();
    }
    m_pythonGraphDesc = std::move(normalizedDesc);
    m_backend->viewGraph.ConfigureScreenDirectionalShadow(m_pythonGraphDesc);
    m_viewShadowAtlas = FindViewShadowAtlas(m_pythonGraphDesc);
    m_worldRayRequested =
        std::any_of(m_pythonGraphDesc.buffers.begin(), m_pythonGraphDesc.buffers.end(), [](const auto &buffer) {
            return buffer.frameBuffer == GraphFrameBuffer::WorldRayGeometry ||
                   buffer.frameBuffer == GraphFrameBuffer::WorldRayMeshes;
        });
    if (!m_worldRayRequested) {
        // A view can toggle GI without changing its World. Keep its finished
        // geometry so re-enabling GI only rebuilds the graph. Acquire checks
        // the full World revision before reusing the publication.
        if (!raytracing::IsRayGeometryReady(m_worldRayPublication))
            m_worldRayPublication.reset();
        m_worldRayPending = false;
        m_backend->worldRayHandles = {};
        m_worldRayBuffers = {};
    }
    m_hasPythonGraph = true;
    m_pythonGraphValid = true;
    m_pythonGraphSourceRevision = desc.sourceRevision;
    m_pythonCallbackTarget = callbackTarget;
    m_pythonCallbackInvertCulling = m_cameraInvertCulling;
    if (topologyChanged || callbackContractChanged) {
        InvalidateTemporalHistory();
        m_needsRebuild = true;
    }
    return true;
}

void SceneRenderGraph::UpdateParameterBlocks(const std::vector<GraphParameterBlockUpdate> &updates)
{
    for (const auto &update : updates) {
        auto blockIt = m_parameterBlocks.find(update.id);
        if (blockIt == m_parameterBlocks.end())
            throw std::invalid_argument("Parameter block is not declared by this graph: " + update.id);

        RuntimeParameterBlock &block = blockIt->second;
        if (update.revision != 0 && update.revision == block.revision)
            continue;
        if (update.values.size() != block.names.size())
            throw std::invalid_argument("Parameter block '" + update.id + "' has a different compiled value count");

        auto values = std::make_shared<std::vector<ShaderParameterValue>>();
        values->reserve(update.values.size());
        for (size_t i = 0; i < update.values.size(); ++i) {
            if (update.values[i].first != block.names[i])
                throw std::invalid_argument("Parameter block '" + update.id + "' has different compiled names");
            const auto &value = update.values[i].second;
            values->push_back(value.ConvertTo((*block.values)[i].Kind()));
        }
        block.values = std::move(values);
        block.revision = update.revision;
        ++m_parameterBlockGeneration;
    }
}

void SceneRenderGraph::CaptureParameterBlocksForSubmission()
{
    if (m_submittedParameterBlockGeneration == m_parameterBlockGeneration)
        return;
    m_submittedParameterBlocks = m_parameterBlocks;
    m_submittedParameterBlockGeneration = m_parameterBlockGeneration;
}

bool SceneRenderGraph::IsPythonGraphCurrent(uint64_t sourceRevision) const
{
    return sourceRevision != 0 && m_pythonGraphValid && m_pythonGraphSourceRevision == sourceRevision &&
           m_backend->vkCore && m_pythonCallbackTarget.colorFormats[0] == m_renderView.colorFormat &&
           m_pythonCallbackTarget.depthFormat == m_renderView.depthFormat &&
           m_pythonCallbackTarget.samples == m_renderView.samples &&
           m_pythonCallbackInvertCulling == m_cameraInvertCulling && m_pythonGraphDesc.RenderTextureLayoutsCurrent();
}

} // namespace infernux
