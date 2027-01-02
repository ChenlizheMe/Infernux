#include "SceneRenderGraphBackend.h"

#include "InxVkCoreModular.h"
#include "OutlineRenderer.h"
#include "RenderWorld.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneMaterialResourceVisits.h"
#include "SceneRenderTarget.h"
#include "SceneShadowMeshDemand.h"
#include "ScriptableRenderContext.h"
#include "VkSceneMeshVisibility.h"
#include "gui/InxScreenUIRenderer.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "raytracing/RayWorldGeometry.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"

#include <algorithm>
#include <core/log/InxLog.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace infernux
{

uint64_t SceneRenderGraph::GetGeometryResidencyIdentity() const noexcept
{
    if (m_appliedPlan && m_appliedPlan->world && m_appliedPlan->draws.empty() && m_appliedPlan->commands.empty() &&
        m_renderView.kind != rhi::RenderViewKind::Scene && m_objectBindingIdentity != 0 &&
        !m_appliedPlan->world->HasForcedBufferUpdate() && m_appliedPlan->world->MeshBufferIdentity() != 0) {
        return m_appliedPlan->world->MeshBufferIdentity() ^
               (m_appliedPlan->world->StructuralRevision() * 1099511628211ULL) ^
               (m_appliedPlan->world->WorldId() * 1469598103934665603ULL);
    }
    return m_objectBindingIdentity;
}

void SceneRenderGraph::KeepGeometryResident() const
{
    if (m_appliedPlan && m_appliedPlan->world && m_appliedPlan->draws.empty() && m_appliedPlan->commands.empty() &&
        m_renderView.kind != rhi::RenderViewKind::Scene) {
        const auto &worldDraws = m_appliedPlan->world->DrawCalls().drawCalls;
        const auto &currentDraws = GetCachedDrawCalls();
        m_backend->vkCore->KeepObjectBuffers(worldDraws);
        if (&worldDraws != &currentDraws)
            m_backend->vkCore->KeepObjectBuffers(currentDraws);
        return;
    }
    m_backend->vkCore->KeepObjectBuffers(GetCachedDrawCalls());
    const auto &shadows = m_viewLighting.Lights().GetShadowFrame();
    if (!shadows.views.empty()) {
        const SceneShadowMeshDemand demand(shadows);
        m_backend->vkCore->KeepObjectBuffers(GetCachedShadowDrawCalls(), &demand);
    }
}

void SceneRenderGraph::RefreshDeferredFallbackPasses()
{
    const auto *plan = m_appliedPlan.get();
    const auto *world = plan ? plan->world.get() : nullptr;
    // Scene editor appenders and explicitly submitted lists can supply draws
    // outside the frozen World list.
    const bool worldDrawsOnly = world && plan->draws.empty() && plan->commands.empty() &&
                                m_renderView.kind != rhi::RenderViewKind::Scene &&
                                m_sceneTarget->GetMsaaSamples() == rhi::SampleCount::One;
    auto &core = *m_backend->vkCore;
    auto &materials = core.GetMaterialPipelineManager();
    const std::array<uint64_t, 8> inputs{worldDrawsOnly ? world->WorldId() : 0,
                                         worldDrawsOnly ? world->StructuralRevision() : 0,
                                         worldDrawsOnly ? world->MeshMaterialRevision() : 0,
                                         m_pythonGraphSourceRevision,
                                         m_particleDrawRegistry ? m_particleDrawRegistry->Revision() : 0,
                                         materials.GetPipelinePublicationGeneration(),
                                         InxMaterial::GetRoutingPublicationRevision(),
                                         core.GetShaderCache().GetRenderMetaRevision()};
    if (inputs == m_deferredFallbackInputs)
        return;
    m_deferredFallbackInputs = inputs;

    std::vector<size_t> emptyPasses;
    std::vector<size_t> depthPrepassPasses;
    if (worldDrawsOnly) {
        const auto &draws = world->DrawCalls().drawCalls;
        const auto &passes = m_pythonGraphDesc.passes;
        const auto &textures = m_pythonGraphDesc.textures;
        const auto isViewAttachment = [&](const std::string &name, bool depth) {
            return std::any_of(textures.begin(), textures.end(), [&](const auto &texture) {
                return texture.name == name && (depth ? texture.IsViewDepth() : texture.IsViewColor());
            });
        };
        for (size_t index = 0; index < passes.size(); ++index) {
            const auto &pass = passes[index];
            const auto *command = pass.PrimaryCommand();
            if (pass.type != GraphPassType::Raster || pass.commands.size() != 1 || !command ||
                !UsesUnorderedSceneMeshBatches(*command) ||
                command->materialFilter != GraphMaterialFilter::DeferredUnsupported || pass.clearColor ||
                pass.clearDepth || pass.sideEffect || !pass.events.empty() || !pass.resolveColor.empty() ||
                !pass.bufferAccesses.empty() || pass.writeColors.size() != 1 || pass.writeDepth.empty())
                continue;
            const bool viewAttachments =
                isViewAttachment(pass.writeColors.front().second, false) && isViewAttachment(pass.writeDepth, true);
            const bool hasParticles =
                m_particleDrawRegistry &&
                !m_particleDrawRegistry->SnapshotShared(command->queueMin, command->queueMax)->empty();
            const auto needsFallback = [&](const DrawCall &draw) {
                if (DrawSetForDomain(draw.identity.domain) != RenderDrawSet::Scene)
                    return false;
                const auto &material = draw.material;
                if (!material)
                    return true;
                if (!SceneDrawMatchesSource(material->GetRenderQueue(), material->GetPassTag(), command->queueMin,
                                            command->queueMax, command->passTag, false))
                    return false;
                if (!material->IsRenderPublication() ||
                    SceneDrawMatchesMaterial(command->materialFilter, material->GetSelectedShaderArtifact().get()))
                    return true;
                const auto *committed = materials.GetRenderData(material->GetMaterialKey());
                return committed && SceneDrawMatchesMaterial(command->materialFilter, committed->shaderArtifact.get());
            };
            size_t fallbackCount = 0;
            bool allHaveDepthVariant = true;
            for (const auto &draw : draws) {
                if (!needsFallback(draw))
                    continue;
                ++fallbackCount;
                if (!allHaveDepthVariant)
                    continue;
                const auto &material = draw.material;
                const ShaderProgramArtifact *artifact = nullptr;
                if (material) {
                    artifact = material->GetSelectedShaderArtifact().get();
                    if (!artifact && !material->IsRenderPublication()) {
                        const auto *committed = materials.GetRenderData(material->GetMaterialKey());
                        artifact = committed ? committed->shaderArtifact.get() : nullptr;
                    }
                }
                if (!artifact || !artifact->FindVariant(ShaderCompileTarget::Depth))
                    allHaveDepthVariant = false;
            }
            if (fallbackCount == 0 && viewAttachments && !hasParticles)
                emptyPasses.push_back(index);
            else if (allHaveDepthVariant && fallbackCount >= 4)
                depthPrepassPasses.push_back(index);
        }
    }
    if (emptyPasses != m_emptyDeferredFallbackPasses || depthPrepassPasses != m_depthPrepassDeferredFallbackPasses) {
        m_emptyDeferredFallbackPasses = std::move(emptyPasses);
        m_depthPrepassDeferredFallbackPasses = std::move(depthPrepassPasses);
        m_needsRebuild = true;
        m_graphBuilt = false;
    }
}

bool SceneRenderGraph::PrepareMeshPipelines()
{
    // Uploaded geometry decides whether a draw uses a direct or GPU-visible
    // vertex entry. Kick off worker compilation while geometry uploads so the
    // first ready mesh frame already has its material and shadow pipelines.
    const bool uploadingGeometry = m_hasCachedDrawCalls && m_cachedObjectBufferRevision == 0;

    auto &core = *m_backend->vkCore;
    const auto *meshes = m_backend->meshVisibility.get();
    const bool useShadows = !m_viewLighting.Lights().GetShadowFrame().views.empty();
    const bool stableWorldDraws = m_cachedCameraView.cullingMask != 0 && m_appliedPlan && m_appliedPlan->world &&
                                  m_appliedPlan->draws.empty() && m_appliedPlan->commands.empty();
    uint64_t pipelineSubmissionKey =
        stableWorldDraws ? (m_appliedPlan->world->MeshMaterialRevision() ^
                            (m_appliedPlan->world->StructuralRevision() * 1099511628211ULL) ^ m_objectBindingIdentity ^
                            (m_appliedPlan->world->WorldId() * 1469598103934665603ULL))
                         : m_cachedSubmissionSignature;
    if (stableWorldDraws) {
        const auto &lighting = m_appliedPlan->world->Lighting();
        if (lighting && lighting->skyboxMaterial)
            pipelineSubmissionKey ^= std::hash<std::string>{}(lighting->skyboxMaterial->GetMaterialKey());
    }
    const std::array inputs{pipelineSubmissionKey,
                            m_resourceAccessRevision,
                            core.GetMaterialPipelineManager().GetPipelinePublicationGeneration(),
                            InxMaterial::GetRoutingPublicationRevision(),
                            meshes && meshes->active ? meshes->geometryRevision : uint64_t{0},
                            useShadows ? core.GetObjectBufferRevision() : uint64_t{0},
                            (uint64_t(m_cachedCameraView.cullingMask) << 1) | uint64_t(useShadows)};
    if (!uploadingGeometry && m_meshMaterialHints.empty() && m_preparedMeshPipelineInputs == inputs)
        return true;

    // A live preview material requests its default Forward pipeline immediately.
    // Prefetch the same immutable publication a draw would use instead, so only
    // matching pass variants are scheduled and the render thread never has to
    // build an unused preview pipeline for a disabled component.
    std::vector<std::shared_ptr<InxMaterial>> hints;
    hints.reserve(m_meshMaterialHints.size());
    for (const auto &weak : m_meshMaterialHints) {
        if (auto source = weak.lock()) {
            core.PrepareMaterialAuthoring(source);
            hints.push_back(source->CaptureRenderPublication());
        }
    }
    InxVkCoreModular::PreparedMeshMaterials prepared;
    if (stableWorldDraws && m_cachedMaterialResourceScan.valid)
        prepared.reserve(m_cachedMaterialResourceScan.uniqueMaterials.size());
    const auto &pipelineManager = core.GetMaterialPipelineManager();
    bool ready = true;
    const auto &draws = GetCachedDrawCalls();
    for (size_t passIndex = 0; passIndex < m_pythonGraphDesc.passes.size(); ++passIndex) {
        const auto &pass = m_pythonGraphDesc.passes[passIndex];
        const auto *command = pass.PrimaryCommand();
        if (!command)
            continue;
        const bool shadow = command->type == GraphCommandType::DrawShadowCasters;
        if (shadow ? !useShadows
                   : command->type != GraphCommandType::DrawRenderers && command->type != GraphCommandType::DrawSkybox)
            continue;
        const auto &scope = m_backend->deferredColorScope;
        const bool joinedSky = scope && scope->skyAuthorPass && scope->transparentAuthorPass &&
                               &pass == &m_pythonGraphDesc.passes[*scope->skyAuthorPass];
        const auto &nativePassName =
            joinedSky ? m_pythonGraphDesc.passes[*scope->transparentAuthorPass].name : pass.name;
        const auto contract = m_backend->viewGraph.PassRenderingContract(nativePassName);
        if (!contract.found || contract.culled)
            continue;
        if (shadow) {
            const auto &shadowDraws = HasCachedShadowDrawCalls() ? GetCachedShadowDrawCalls() : draws;
            ready &= core.PrepareShadowCasterPipelines(shadowDraws, command->queueMin, command->queueMax,
                                                       rhi::ToVkFormat(contract.attachments.depthFormat), prepared,
                                                       passIndex + 1);
            continue;
        }
        const auto descriptor = m_pythonMaterialPasses.find(pass.name);
        if (descriptor == m_pythonMaterialPasses.end())
            continue;
        MaterialPassPipelineDescriptor activeDescriptor = descriptor->second;
        const bool hasDepthPrepass = std::binary_search(m_depthPrepassDeferredFallbackPasses.begin(),
                                                        m_depthPrepassDeferredFallbackPasses.end(), passIndex);
        MaterialPassPipelineDescriptor depthPrepassDescriptor;
        if (hasDepthPrepass) {
            activeDescriptor.depthReadOnly = true;
            activeDescriptor.depthPrepassCompleted = true;
            depthPrepassDescriptor.target = ShaderCompileTarget::Depth;
            depthPrepassDescriptor.depthFormat = activeDescriptor.depthFormat;
            depthPrepassDescriptor.samples = activeDescriptor.samples;
            depthPrepassDescriptor.invertCulling = activeDescriptor.invertCulling;
        }

        const bool sky = command->type == GraphCommandType::DrawSkybox;
        const auto drawSet = sky ? RenderDrawSet::Skybox : RenderDrawSet::Scene;
        const bool usesUnorderedVisible = UsesUnorderedSceneMeshBatches(*command);
        const auto *instances =
            !uploadingGeometry && usesUnorderedVisible && meshes && meshes->active ? meshes : nullptr;
        auto overrideMaterial =
            command->rendererSelection ? command->rendererSelection->Material() : command->overrideMaterialValue;
        if (!overrideMaterial && !command->overrideMaterial.empty()) {
            auto &assets = AssetRegistry::Instance();
            overrideMaterial = assets.GetBuiltinMaterial(command->overrideMaterial);
            if (!overrideMaterial)
                overrideMaterial = assets.LoadAsset<InxMaterial>(command->overrideMaterial, ResourceType::Material);
        }

        const auto prepareVariant = [&](const std::shared_ptr<InxMaterial> &material, bool visible,
                                        InxVkCoreModular::PreparedMeshMaterial &entry) {
            if (!entry.Resolve(core, material))
                return true;
            bool available = core.PrepareMeshPassPipeline(*material, *entry.forward, entry.hash, activeDescriptor,
                                                          visible, command->materialFilter);
            if (hasDepthPrepass && material->GetRenderState().depthWriteEnable)
                available &= core.PrepareMeshPassPipeline(*material, *entry.forward, entry.hash, depthPrepassDescriptor,
                                                          visible, command->materialFilter);
            return available;
        };
        const InxMaterial *previousMaterial = nullptr;
        InxVkCoreModular::PreparedMeshMaterial *previousEntry = nullptr;
        const auto prepare = [&](const std::shared_ptr<InxMaterial> &material, bool visible) {
            if (!material)
                return;
            if (previousMaterial != material.get()) {
                previousMaterial = material.get();
                previousEntry = &prepared[material];
            }
            auto &entry = *previousEntry;
            if (entry.visited[visible] == passIndex + 1)
                return;
            entry.visited[visible] = passIndex + 1;
            ready &= prepareVariant(material, visible, entry);
            // The dedicated sky draw cannot use a placeholder descriptor.
            // Keep preparing only while its first texture is in flight.
            // A failed import must not hold the view open indefinitely.
            if (sky) {
                const auto &key = material->GetMaterialKey();
                if (pipelineManager.HasUnresolvedExplicitTextureProperties(key) &&
                    pipelineManager.HasPendingTextureProperties(key))
                    ready = false;
            }
        };
        // A disabled pool can become an instanced batch on its first frame.
        // Warm the same variants as a live draw, without gating publication
        // or marking a real draw as already checked.
        if (!sky && !overrideMaterial && !command->rendererSelection) {
            for (const auto &material : hints) {
                if (!SceneDrawMatchesSource(material->GetRenderQueue(), material->GetPassTag(), command->queueMin,
                                            command->queueMax, command->passTag, false))
                    continue;
                InxVkCoreModular::PreparedMeshMaterial hint;
                (void)prepareVariant(material, false, hint);
                if (usesUnorderedVisible)
                    (void)prepareVariant(material, true, hint);
            }
        }
        // Sky draws are appended by the view, outside the World's mesh list.
        // Their first pipeline must be ready before this view can publish.
        const auto &passDraws = stableWorldDraws && !sky ? m_appliedPlan->world->DrawCalls().drawCalls : draws;
        for (size_t index = 0; index < passDraws.size(); ++index) {
            const auto &draw = passDraws[index];
            if ((!stableWorldDraws && !draw.frustumVisible) || DrawSetForDomain(draw.identity.domain) != drawSet ||
                (instances && instances->ContainsInstance(passDraws, index, draw.identity)))
                continue;
            const auto &source = core.GetDrawMaterial(draw);
            if (!sky && !SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), command->queueMin,
                                                command->queueMax, command->passTag, overrideMaterial != nullptr))
                continue;
            const auto binding =
                ResolveSceneDrawMaterial(draw, source, command->rendererSelection.get(), overrideMaterial);
            if (binding.material) {
                prepare(*binding.material, false);
                if (usesUnorderedVisible && !overrideMaterial && !command->rendererSelection &&
                    (!draw.skinBoneMatrices || draw.skinBoneMatrices->empty()))
                    prepare(*binding.material, true);
            }
        }
        if (instances)
            for (const auto &head : instances->heads) {
                if (!instances->IntersectsCameraLayers(head))
                    continue;
                const auto &source = *instances->sources[head.firstInstance].materialOwner;
                if (SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), command->queueMin,
                                           command->queueMax, command->passTag, false))
                    prepare(source, true);
            }
    }
    if (!m_worldUIDepthPipelinePasses.empty()) {
        const auto &depthDraws = stableWorldDraws ? m_appliedPlan->world->DrawCalls().drawCalls : draws;
        const auto *instances = !uploadingGeometry && meshes && meshes->active ? meshes : nullptr;
        size_t visit = m_pythonGraphDesc.passes.size();
        for (const auto id : m_backend->viewGraph.CompiledPassOrder()) {
            const auto found = m_worldUIDepthPipelinePasses.find(id);
            if (found == m_worldUIDepthPipelinePasses.end())
                continue;
            const auto &replay = found->second;
            const bool usesVisiblePrepass = replay.excludedObjectId == 0 && UsesUnorderedSceneMeshBatches(replay.draw);
            ++visit;
            for (const auto &draw : depthDraws) {
                if ((!stableWorldDraws && !draw.frustumVisible) || draw.objectId == replay.excludedObjectId ||
                    DrawSetForDomain(draw.identity.domain) != RenderDrawSet::Scene)
                    continue;
                const auto &material = core.GetDrawMaterial(draw);
                if (!material->GetRenderState().depthWriteEnable ||
                    !SceneDrawMatchesSource(material->GetRenderQueue(), material->GetPassTag(), replay.draw.queueMin,
                                            replay.draw.queueMax, replay.draw.passTag, false))
                    continue;
                // Both variants have the same eligibility in a replay. The
                // visible variant remains conditional on its instance stream.
                auto &entry = prepared[material];
                if (entry.visited[0] == visit)
                    continue;
                entry.visited[0] = visit;
                const auto prepareDepth = [&](bool visible) {
                    if (auto *forward = entry.Resolve(core, material))
                        ready &= core.PrepareMeshPassPipeline(*material, *forward, entry.hash, replay.target, visible,
                                                              replay.draw.materialFilter);
                };
                prepareDepth(false);
                if (usesVisiblePrepass && (uploadingGeometry || instances))
                    prepareDepth(true);
            }
        }
    }
    m_meshMaterialHints.clear();
    if (uploadingGeometry)
        return true;
    if (ready)
        m_preparedMeshPipelineInputs = inputs;
    return ready;
}

void SceneRenderGraph::RefreshMaterialTextureReads()
{
    if (m_hasPythonGraph && !m_pythonGraphValid)
        return;
    std::vector<MaterialTextureRead> reads;
    std::vector<MaterialBufferRead> bufferReads;

    const bool hasStableWorldPlan = m_hasCachedDrawCalls && m_appliedPlan && m_appliedPlan->world &&
                                    m_appliedPlan->draws.empty() && m_appliedPlan->commands.empty() &&
                                    m_objectBindingIdentity != 0;
    const auto *skyboxMaterial =
        hasStableWorldPlan && m_cachedRenderers.ContainsDomain(RenderDomain::Skybox) && m_appliedPlan->world->Lighting()
            ? m_appliedPlan->world->Lighting()->skyboxMaterial.get()
            : nullptr;
    bool reusedCachedResourceDraws = false;
    std::vector<const DrawCall *> resourceDraws;
    const auto *meshes = m_backend->meshVisibility.get();
    const bool hasIndirectBuffers = meshes && meshes->active && !meshes->bufferHeads.empty();
    if (hasStableWorldPlan && !m_outlinePassesEnabled && m_cachedMaterialResourceScan.valid &&
        m_cachedMaterialResourceScan.worldId == m_appliedPlan->world->WorldId() &&
        m_cachedMaterialResourceScan.structuralRevision == m_appliedPlan->world->StructuralRevision() &&
        m_cachedMaterialResourceScan.meshMaterialRevision == m_appliedPlan->world->MeshMaterialRevision() &&
        m_cachedMaterialResourceScan.objectBindingIdentity == m_objectBindingIdentity &&
        m_cachedMaterialResourceScan.shadowMeshIdentity == m_cachedShadowMeshIdentity &&
        m_cachedMaterialResourceScan.cameraMask == m_cachedCameraView.cullingMask &&
        m_cachedMaterialResourceScan.skyboxMaterial == skyboxMaterial &&
        !m_cachedMaterialResourceScan.hasParameterBuffers) {
        bool anyMaterialResources = false;
        // Texture asset publication can change membership before the next
        // immutable World snapshot adopts the material's new version.
        bool materialVersionsMatch = m_cachedMaterialResourceScan.uniqueMaterials.size() ==
                                     m_cachedMaterialResourceScan.uniqueMaterialVersions.size();
        for (size_t index = 0; index < m_cachedMaterialResourceScan.uniqueMaterials.size(); ++index) {
            const auto &mat = m_cachedMaterialResourceScan.uniqueMaterials[index];
            m_backend->vkCore->PrepareMaterialTextureAssets(mat);
            materialVersionsMatch &=
                index < m_cachedMaterialResourceScan.uniqueMaterialVersions.size() &&
                mat->GetResourceVersion() == m_cachedMaterialResourceScan.uniqueMaterialVersions[index];
            if (!mat->GetRenderTextures().empty() || !mat->GetBuffers().empty())
                anyMaterialResources = true;
        }
        if (materialVersionsMatch && !anyMaterialResources && !hasIndirectBuffers) {
            bool anyOverrideResources = false;
            for (const auto &pass : m_pythonGraphDesc.passes) {
                const auto *command = pass.PrimaryCommand();
                if (!command)
                    continue;
                if (m_screenUIRenderer && (command->type == GraphCommandType::DrawWorldUI ||
                                           (command->type == GraphCommandType::DrawScreenUI && m_screenUIOutput &&
                                            m_renderView.kind != rhi::RenderViewKind::Scene))) {
                    const auto list = command->type == GraphCommandType::DrawWorldUI
                                          ? ScreenUIList::World
                                          : (command->screenUIList == 0 ? ScreenUIList::Camera : ScreenUIList::Overlay);
                    auto mask = m_cachedCameraView.cullingMask;
                    if (command->type == GraphCommandType::DrawWorldUI)
                        mask &= command->worldUILayerMask;
                    const auto &uiSnap = list == ScreenUIList::World ? m_worldUISnapshot : m_screenUISnapshot;
                    for (const auto &texture : m_screenUIRenderer->GetRenderTextureReads(list, mask, uiSnap))
                        reads.push_back(
                            {pass.name, texture, m_screenUIRenderer->GetRenderTextureReadGeneration(texture, uiSnap)});
                    continue;
                }
                if (command->type != GraphCommandType::DrawRenderers && command->type != GraphCommandType::DrawSkybox)
                    continue;
                std::shared_ptr<InxMaterial> overrideMaterial;
                if (command->rendererSelection) {
                    overrideMaterial = command->rendererSelection->Material();
                    m_backend->vkCore->PrepareMaterialTextureAssets(overrideMaterial);
                    anyOverrideResources = true;
                    break;
                } else if (command->type != GraphCommandType::DrawSkybox) {
                    overrideMaterial = command->overrideMaterialValue;
                }
                if (overrideMaterial &&
                    (!overrideMaterial->GetRenderTextures().empty() || !overrideMaterial->GetBuffers().empty())) {
                    anyOverrideResources = true;
                    break;
                }
            }
            if (!anyOverrideResources) {
                if (!reads.empty())
                    CanonicalizeMaterialTextureReads(reads);
                const bool bufferSourcesChanged = !m_materialBufferReads.empty();
                if (reads != m_materialTextureReads || bufferSourcesChanged) {
                    if (bufferSourcesChanged ||
                        (m_graphBuilt && std::any_of(reads.begin(), reads.end(), [this](const auto &read) {
                             const auto bound = m_drawTextureInputs.find(read.passName);
                             return bound == m_drawTextureInputs.end() ||
                                    std::find(bound->second.begin(), bound->second.end(), read.generation) ==
                                        bound->second.end();
                         })))
                        m_graphBuilt = false;
                    m_materialTextureReads = std::move(reads);
                    m_materialBufferReads.clear();
                    m_needsRebuild = true;
                    ++m_resourceAccessRevision;
                }
                return;
            }
        } else if (materialVersionsMatch) {
            const auto &viewDraws = GetCachedDrawCalls();
            const auto &indices = m_cachedMaterialResourceScan.viewResourceDrawIndices;
            SceneMaterialResourceVisits visits;
            resourceDraws.reserve((std::min)(m_cachedMaterialResourceScan.uniqueMaterials.size(), indices.size()));
            for (const size_t idx : indices) {
                if (idx >= viewDraws.size())
                    continue;
                const auto &draw = viewDraws[idx];
                if (draw.frustumVisible && draw.material && visits.For(*draw.material).IncludeDirect(draw))
                    resourceDraws.push_back(&draw);
            }
            reusedCachedResourceDraws = true;
        }
    }

    if (!reusedCachedResourceDraws) {
        SceneMaterialResourceVisits visits;
        std::vector<std::shared_ptr<InxMaterial>> uniqueMats;
        std::vector<size_t> viewResourceIndices;
        bool sawParameterBuffers = false;
        bool sawShadowMaterialResources = false;
        // World draw metadata is camera-independent. Only the submitted list
        // owns this view's layer filtering and its appended skybox draws.
        const auto &scanDraws = GetCachedDrawCalls();
        for (size_t drawIdx = 0; drawIdx < scanDraws.size(); ++drawIdx) {
            const auto &draw = scanDraws[drawIdx];
            if (!hasStableWorldPlan && !draw.frustumVisible)
                continue;
            const bool hasRendererBuffers = draw.parameterBlock && !draw.parameterBlock->buffers.empty();
            sawParameterBuffers |= hasRendererBuffers;
            if (!draw.material)
                continue;
            auto &entry = visits.For(*draw.material);
            if (!entry.prepared) {
                m_backend->vkCore->PrepareMaterialTextureAssets(draw.material);
                entry.prepared = true;
                if (hasStableWorldPlan)
                    uniqueMats.push_back(draw.material);
            }
            const bool hasResources =
                !draw.material->GetRenderTextures().empty() || !draw.material->GetBuffers().empty();
            // Keep every candidate index. Visibility can change without a
            // material revision, so only compact the current frame's reads.
            if (hasStableWorldPlan && hasResources)
                viewResourceIndices.push_back(drawIdx);
            if ((hasResources || hasRendererBuffers) && entry.IncludeDirect(draw))
                resourceDraws.push_back(&draw);
        }
        if (hasStableWorldPlan) {
            for (const auto &draw : GetCachedShadowDrawCalls()) {
                if (!draw.castsShadows)
                    continue;
                if (draw.parameterBlock && !draw.parameterBlock->buffers.empty())
                    sawParameterBuffers = true;
                if (!draw.material)
                    continue;
                auto &entry = visits.For(*draw.material);
                if (entry.shadowChecked)
                    continue;
                entry.shadowChecked = true;
                if (!entry.prepared)
                    uniqueMats.push_back(draw.material);
                // This is only a negative cache. Once a pass scan is needed,
                // leave reflection and binding preparation to that scan.
                const auto &textures = draw.material->GetRenderTextures();
                const auto &buffers = draw.material->GetBuffers();
                if (sawParameterBuffers || sawShadowMaterialResources || (textures.empty() && buffers.empty()))
                    continue;
                const auto *material = m_backend->vkCore->ResolveMeshMaterial(draw.material);
                const auto program = material ? material->shaderArtifact : nullptr;
                const auto readsResource = [&](const auto &resource) {
                    return SceneMaterialPassReadsResource(*program, ShaderCompileTarget::Shadow,
                                                          ShaderCodeTarget::SpirV, resource.first);
                };
                sawShadowMaterialResources = !program || std::any_of(textures.begin(), textures.end(), readsResource) ||
                                             std::any_of(buffers.begin(), buffers.end(), readsResource);
            }
            m_cachedMaterialResourceScan.worldId = m_appliedPlan->world->WorldId();
            m_cachedMaterialResourceScan.structuralRevision = m_appliedPlan->world->StructuralRevision();
            m_cachedMaterialResourceScan.meshMaterialRevision = m_appliedPlan->world->MeshMaterialRevision();
            m_cachedMaterialResourceScan.objectBindingIdentity = m_objectBindingIdentity;
            m_cachedMaterialResourceScan.shadowMeshIdentity = m_cachedShadowMeshIdentity;
            m_cachedMaterialResourceScan.cameraMask = m_cachedCameraView.cullingMask;
            m_cachedMaterialResourceScan.skyboxMaterial = skyboxMaterial;
            m_cachedMaterialResourceScan.hasParameterBuffers = sawParameterBuffers;
            m_cachedMaterialResourceScan.hasShadowMaterialResources = sawShadowMaterialResources;
            m_cachedMaterialResourceScan.uniqueMaterials = std::move(uniqueMats);
            m_cachedMaterialResourceScan.uniqueMaterialVersions.clear();
            for (const auto &material : m_cachedMaterialResourceScan.uniqueMaterials)
                m_cachedMaterialResourceScan.uniqueMaterialVersions.push_back(material->GetResourceVersion());
            m_cachedMaterialResourceScan.viewResourceDrawIndices = std::move(viewResourceIndices);
            m_cachedMaterialResourceScan.valid = true;
        } else {
            m_cachedMaterialResourceScan = {};
        }
    }
    const auto readBuffers = [&](const std::string &pass, const DrawCall &draw, bool parameters) {
        if (draw.material)
            for (const auto &[name, buffer] : draw.material->GetBuffers())
                if (buffer)
                    bufferReads.push_back({pass, buffer});
        if (parameters && draw.parameterBlock)
            for (const auto &[name, buffer] : draw.parameterBlock->buffers)
                if (buffer)
                    bufferReads.push_back({pass, buffer});
    };
    if (m_outlinePassesEnabled && m_outlineRenderer)
        for (const auto &draw : GetCachedDrawCalls())
            if (m_outlineRenderer->IsOutlinedObject(draw.objectId))
                readBuffers("__EditorOutlineMask", draw, true);
    for (const auto &pass : m_pythonGraphDesc.passes) {
        const auto *command = pass.PrimaryCommand();
        if (command && command->type == GraphCommandType::DrawShadowCasters) {
            if (hasStableWorldPlan && !m_cachedMaterialResourceScan.hasParameterBuffers &&
                !m_cachedMaterialResourceScan.hasShadowMaterialResources)
                continue;
            const auto &shadowViews = m_viewLighting.Lights().GetShadowFrame().views;
            if (shadowViews.empty())
                continue;
            uint32_t shadowLayers = 0;
            for (const auto &view : shadowViews)
                shadowLayers |= view.cullingMask;
            std::unordered_set<const InxMaterial *> shadowMaterials;
            for (const auto &draw : GetCachedShadowDrawCalls()) {
                if (draw.castsShadows && (draw.layerMask & shadowLayers) && draw.material) {
                    const bool hasParameterBuffers = draw.parameterBlock && !draw.parameterBlock->buffers.empty();
                    if (draw.material->GetRenderQueue() < command->queueMin ||
                        draw.material->GetRenderQueue() > command->queueMax)
                        continue;
                    const auto &textures = draw.material->GetRenderTextures();
                    const auto &buffers = draw.material->GetBuffers();
                    if (!hasParameterBuffers &&
                        ((textures.empty() && buffers.empty()) || !shadowMaterials.insert(draw.material.get()).second))
                        continue;
                    const auto *material = m_backend->vkCore->ResolveMeshMaterial(draw.material);
                    const auto program = material ? material->shaderArtifact : nullptr;
                    if (!program)
                        continue;
                    for (const auto &[name, texture] : textures)
                        if (SceneMaterialPassReadsResource(*program, ShaderCompileTarget::Shadow,
                                                           ShaderCodeTarget::SpirV, name))
                            reads.push_back({pass.name, texture, draw.material->GetRenderTextureGeneration(name)});
                    for (const auto &[name, buffer] : buffers)
                        if (buffer && (!hasParameterBuffers || !draw.parameterBlock->buffers.count(name)) &&
                            SceneMaterialPassReadsResource(*program, ShaderCompileTarget::Shadow,
                                                           ShaderCodeTarget::SpirV, name))
                            bufferReads.push_back({pass.name, buffer});
                    if (hasParameterBuffers)
                        for (const auto &[name, buffer] : draw.parameterBlock->buffers)
                            if (buffer && SceneMaterialPassReadsResource(*program, ShaderCompileTarget::Shadow,
                                                                         ShaderCodeTarget::SpirV, name))
                                bufferReads.push_back({pass.name, buffer});
                }
            }
            continue;
        }
        if (command && m_screenUIRenderer &&
            (command->type == GraphCommandType::DrawWorldUI ||
             (command->type == GraphCommandType::DrawScreenUI && m_screenUIOutput &&
              m_renderView.kind != rhi::RenderViewKind::Scene))) {
            const auto list = command->type == GraphCommandType::DrawWorldUI
                                  ? ScreenUIList::World
                                  : (command->screenUIList == 0 ? ScreenUIList::Camera : ScreenUIList::Overlay);
            auto mask = m_cachedCameraView.cullingMask;
            if (command->type == GraphCommandType::DrawWorldUI)
                mask &= command->worldUILayerMask;
            for (const auto &texture : m_screenUIRenderer->GetRenderTextureReads(
                     list, mask, list == ScreenUIList::World ? m_worldUISnapshot : m_screenUISnapshot))
                reads.push_back({pass.name, texture,
                                 m_screenUIRenderer->GetRenderTextureReadGeneration(
                                     texture, list == ScreenUIList::World ? m_worldUISnapshot : m_screenUISnapshot)});
            continue;
        }
        if (!command ||
            (command->type != GraphCommandType::DrawRenderers && command->type != GraphCommandType::DrawSkybox))
            continue;
        const bool skybox = command->type == GraphCommandType::DrawSkybox;
        std::shared_ptr<InxMaterial> overrideMaterial;
        if (command->rendererSelection) {
            overrideMaterial = command->rendererSelection->Material();
            m_backend->vkCore->PrepareMaterialTextureAssets(overrideMaterial);
        } else if (!skybox) {
            overrideMaterial = command->overrideMaterialValue;
        }
        const int minimum = skybox ? EngineConfig::Get().skyboxQueue : command->queueMin;
        const int maximum = skybox ? minimum : command->queueMax;
        const auto drawSet = skybox ? RenderDrawSet::Skybox : RenderDrawSet::Scene;
        std::unordered_set<const InxMaterial *> visitedMaterials;
        const auto visit = [&](const DrawCall &draw, bool indirect = false) {
            if (!indirect && (!draw.frustumVisible || DrawSetForDomain(draw.identity.domain) != drawSet))
                return;
            const auto binding =
                ResolveSceneDrawMaterial(draw, draw.material, command->rendererSelection.get(), overrideMaterial);
            if (!binding.material)
                return;
            const auto &material = *binding.material;
            const auto *parameters = binding.parameters;
            const bool hasParameterBuffers = parameters && *parameters && !(*parameters)->buffers.empty();
            if (!material ||
                (material->GetRenderTextures().empty() && material->GetBuffers().empty() && !hasParameterBuffers))
                return;
            const auto &source = draw.material ? draw.material : material;
            if (!skybox && !SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), minimum, maximum,
                                                   command->passTag, overrideMaterial != nullptr))
                return;
            // Direct draws and indirect heads can reference the same immutable
            // material hundreds of times. Only renderer buffers vary per draw.
            // Apply the source filter first, since several sources can use one override.
            if (!hasParameterBuffers && !visitedMaterials.insert(material.get()).second)
                return;
            if (command->materialFilter != GraphMaterialFilter::All) {
                const auto *committed = m_backend->vkCore->ResolveMeshMaterial(material);
                const auto artifact = committed ? committed->shaderArtifact : nullptr;
                if (!SceneDrawMatchesMaterial(command->materialFilter, artifact.get()))
                    return;
            }
            for (const auto &[name, texture] : material->GetRenderTextures())
                reads.push_back({pass.name, texture, material->GetRenderTextureGeneration(name)});
            for (const auto &[name, buffer] : material->GetBuffers()) {
                if (buffer)
                    bufferReads.push_back({pass.name, buffer});
            }
            if (parameters && *parameters) {
                for (const auto &[name, buffer] : (*parameters)->buffers) {
                    if (buffer)
                        bufferReads.push_back({pass.name, buffer});
                }
            }
        };
        if (overrideMaterial) {
            if (!overrideMaterial->GetRenderTextures().empty() || !overrideMaterial->GetBuffers().empty() ||
                command->rendererSelection) {
                for (const auto &draw : GetCachedDrawCalls())
                    visit(draw);
            }
        } else {
            for (const auto *draw : resourceDraws)
                visit(*draw);
            // Indirect batches come from the World, not the CPU-visible list.
            // Match recording's camera mask and pass before importing their reads.
            if (hasIndirectBuffers && UsesUnorderedSceneMeshBatches(*command)) {
                for (const auto index : meshes->bufferHeads) {
                    const auto &head = meshes->heads[index];
                    if (meshes->IntersectsCameraLayers(head))
                        visit(*meshes->sources[head.firstInstance].dc, true);
                }
            }
        }
    }
    CanonicalizeMaterialTextureReads(reads);
    std::sort(bufferReads.begin(), bufferReads.end(), [](const auto &a, const auto &b) {
        if (a.passName != b.passName)
            return a.passName < b.passName;
        return std::less<const rhi::ComputeBuffer *>{}(a.buffer.get(), b.buffer.get());
    });
    bufferReads.erase(std::unique(bufferReads.begin(), bufferReads.end()), bufferReads.end());
    const bool bufferSourcesChanged = bufferReads != m_materialBufferReads;
    // Frozen material buffers change owner whenever a new value is published.
    // The sorted pass slots still identify the same graph reads. Require a
    // rebind before drawing, even if two passes merely exchanged buffers.
    // RebindImportedBuffers checks storage layout, aliases and queue ownership.
    if (bufferSourcesChanged && m_graphBuilt && !m_needsRebuild && reads == m_materialTextureReads &&
        std::equal(bufferReads.begin(), bufferReads.end(), m_materialBufferReads.begin(), m_materialBufferReads.end(),
                   [](const auto &a, const auto &b) { return a.passName == b.passName; })) {
        m_materialBufferReads = std::move(bufferReads);
        m_graphBuilt = false;
        ++m_resourceAccessRevision;
        return;
    }
    if (reads != m_materialTextureReads || bufferSourcesChanged) {
        // A pending asset can leave the old compiled graph in service. It can
        // keep running only while it covers every current sampled allocation.
        if (bufferSourcesChanged || (m_graphBuilt && std::any_of(reads.begin(), reads.end(), [this](const auto &read) {
                                         const auto bound = m_drawTextureInputs.find(read.passName);
                                         return bound == m_drawTextureInputs.end() ||
                                                std::find(bound->second.begin(), bound->second.end(),
                                                          read.generation) == bound->second.end();
                                     })))
            m_graphBuilt = false;
        m_materialTextureReads = std::move(reads);
        m_materialBufferReads = std::move(bufferReads);
        m_needsRebuild = true;
        ++m_resourceAccessRevision;
    }
}

void SceneRenderGraph::RetireComputeBufferBindings()
{
    if (m_computeBufferReads.empty())
        return;
    auto retired = std::move(m_computeBufferReads);
    if (m_backend->vkCore)
        m_backend->vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.clear(); });
}

rhi::QueueRole SceneRenderGraph::GraphBufferWriter(const rhi::ComputeBufferAllocation &allocation)
{
    return allocation.GetLastWriteSubmission().IsValid() ? allocation.GetLastWriterQueue() : rhi::QueueRole::Graphics;
}

void SceneRenderGraph::BackendState::DeclareMaterialBufferReads(vk::PassBuilder &builder, const std::string &passName)
{
    for (size_t index = 0; index < owner.m_materialBufferReads.size(); ++index) {
        const auto &read = owner.m_materialBufferReads[index];
        if (read.passName != passName)
            continue;
        const auto &allocation = owner.m_computeBufferReads.at(read.buffer.get());
        const auto handle =
            builder.ImportBuffer("__MaterialBuffer/" + passName, allocation->GetBuffer(), allocation->GetByteSize());
        if (!handle.IsValid())
            throw std::runtime_error("Material storage buffer could not be imported into the render graph");
        materialBufferImports.emplace_back(handle, index);
        graphBindings->SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::MemoryWrite,
                                               rhi::PipelineStage::AllCommands, GraphBufferWriter(*allocation));
        builder.ReadStorageBuffer(handle, rhi::PipelineStage::AllGraphics);
    }
}

rhi::ComputeBufferBindings SceneRenderGraph::CaptureComputeBufferReads() const
{
    rhi::ComputeBufferBindings reads;
    const auto include = [&](const std::shared_ptr<rhi::ComputeBuffer> &buffer) {
        if (buffer)
            reads.emplace(buffer.get(), buffer->GetAllocation());
    };
    for (const auto &read : m_materialBufferReads)
        include(read.buffer);
    for (const auto &buffer : m_pythonGraphDesc.buffers)
        include(buffer.computeBuffer);
    for (const auto &[name, owner] : m_graphWork.buffers)
        include(owner);
    for (const auto &binding : m_pythonGraphDesc.workBindings)
        for (const auto &buffer : binding.externalInputs)
            include(buffer);
    return reads;
}

bool SceneRenderGraph::RefreshComputeBufferBindings(bool &prepared)
{
    bool inputChanged = false;
    for (auto &buffer : m_pythonGraphDesc.buffers) {
        if (buffer.input && buffer.computeBuffer != buffer.input->GetValue()) {
            buffer.computeBuffer = buffer.input->GetValue();
            inputChanged = true;
        }
    }
    // Static graph validation checks layout. Every actual frame checks its
    // captured external value, including unchanged graph descriptions.
    for (const auto &buffer : m_pythonGraphDesc.buffers) {
        if (!buffer.computeBuffer)
            continue;
        const auto allocation = buffer.computeBuffer->GetAllocation();
        const auto producer = allocation->GetLastWriteSubmission();
        // Typed compute allocations support ordinary graph reads. Indirect
        // commands additionally require that capability on the actual value.
        const bool indirect = (buffer.usage & static_cast<uint32_t>(GraphBufferUsage::Indirect)) != 0;
        if (!producer.IsValid() || producer.device != allocation->GetBuffer().Device() ||
            !allocation->HasInitializedRange(buffer.byteOffset, buffer.byteSize) ||
            (indirect && !rhi::HasBufferUsage(allocation->GetStorageDesc().usage, rhi::BufferUsageFlags::Indirect))) {
            INXLOG_ERROR("Graph buffer '", buffer.name, "' lacks an accepted range or the required indirect usage");
            m_graphBuilt = false;
            m_needsRebuild = true;
            return false;
        }
    }

    const bool writesPinned =
        std::any_of(m_graphBufferWrites.begin(), m_graphBufferWrites.end(), [this](const auto &name) {
            const auto owner = m_graphWork.buffers.find(name);
            return owner != m_graphWork.buffers.end() && owner->second->GetAllocation()->IsReadProtected();
        });
    if (m_graphBuilt && !inputChanged && !writesPinned && CaptureComputeBufferReads() == m_computeBufferReads)
        return true;

    m_graphBuilt = false;
    if (m_needsRebuild)
        return true;
    if (!PrepareGraphBuffers())
        return false;
    prepared = true;

    std::vector<vk::VulkanGraphBindings::ImportedBufferBinding> bindings;
    bindings.reserve(m_backend->graphBufferImports.size() + m_backend->materialBufferImports.size());
    const auto bind = [&](vk::ResourceHandle handle, const rhi::ComputeBuffer &owner, bool graphLocal) {
        const auto &allocation = m_computeBufferReads.at(&owner);
        bindings.push_back({handle, allocation->GetBuffer(), GraphBufferWriter(*allocation), graphLocal});
    };
    for (const auto &[handle, index] : m_backend->graphBufferImports) {
        const auto owner = ResolveGraphBufferOwner(m_pythonGraphDesc.buffers[index]);
        bind(handle, *owner, owner->GetAllocation()->IsGraphWritable() && !owner->IsFrozen());
    }
    for (const auto &[handle, index] : m_backend->materialBufferImports)
        bind(handle, *m_materialBufferReads[index].buffer, false);
    m_graphBuilt = m_backend->graphBindings->RebindImportedBuffers(bindings);
    m_needsRebuild = !m_graphBuilt;
    return true;
}

std::shared_ptr<void> SceneRenderGraph::AcquireComputeReadValues() const
{
    const bool rayRead = m_worldRayBuffers[0] && m_backend->graphBindings &&
                         m_backend->graphBindings->GetImportedBufferAccessStages(m_worldRayBuffers[0]->GetBuffer()) !=
                             rhi::PipelineStage::None;
    if (m_computeBufferReads.empty() && !rayRead)
        return {};
    struct ReadValues
    {
        std::vector<std::shared_ptr<rhi::ComputeBufferState>> buffers;
        std::shared_ptr<const raytracing::RayWorldGeometryPublication> rays;
    };
    auto values = std::make_shared<ReadValues>();
    if (rayRead)
        values->rays = m_worldRayPublication;
    std::unordered_set<const rhi::ComputeBufferAllocation *> included;
    const auto include = [&](const std::shared_ptr<rhi::ComputeBuffer> &buffer) {
        const auto &allocation = m_computeBufferReads.at(buffer.get());
        if (m_backend->graphBindings->GetImportedBufferAccessStages(allocation->GetBuffer()) !=
                rhi::PipelineStage::None &&
            included.insert(allocation.get()).second)
            values->buffers.push_back(std::make_shared<rhi::ComputeBufferState>(buffer->GetDesc(), allocation, true));
    };
    for (const auto &read : m_materialBufferReads)
        include(read.buffer);
    for (const auto &buffer : m_pythonGraphDesc.buffers)
        if (buffer.computeBuffer)
            include(buffer.computeBuffer);
    for (const auto &[name, instance] : m_graphWork.instances) {
        const auto &slots = instance->GetRecipe().GetSlots();
        for (size_t index = 0; index < slots.size(); ++index)
            if (slots[index].external)
                include(instance->GetBuffers()[index]);
    }
    return values->buffers.empty() && !values->rays ? nullptr : values;
}

std::vector<rhi::SubmissionDependency> SceneRenderGraph::GetBufferReadDependencies(uint32_t batch) const
{
    std::vector<rhi::SubmissionDependency> dependencies;
    if (m_hasPythonGraph && !m_pythonGraphValid)
        return dependencies;
    const auto queue = GetCompiledSubmissionPlan()->batches[batch].queue;
    const auto accessStages = [&](rhi::BufferHandle buffer) {
        return m_backend->graphBindings->GetImportedBufferBatchAccessStages(buffer, batch);
    };
    const auto add = [&](rhi::SubmissionTicket ticket, rhi::PipelineStage stages) {
        if (ticket.IsValid() && stages != rhi::PipelineStage::None)
            dependencies.push_back({ticket, stages, queue});
    };
    for (const auto &[owner, allocation] : m_computeBufferReads) {
        const auto ticket = allocation->GetLastWriteSubmission();
        if (ticket.IsValid())
            add(ticket, accessStages(allocation->GetBuffer()));
    }
    if (m_backend->meshVisibility && m_backend->meshVisibility->active) {
        const auto &visibility = *m_backend->meshVisibility;
        auto poseStages = rhi::PipelineStage::None;
        for (const auto &bounds : visibility.active->PoseInputs()) {
            const auto stages = accessStages(bounds->GetBuffer());
            if (visibility.hasExplicitPoseBoundsProducers)
                poseStages = poseStages | stages;
            else
                add(bounds->GetLastWriteSubmission(), stages);
        }
        if (poseStages != rhi::PipelineStage::None)
            for (const auto &ticket : visibility.activePoseBoundsProducers)
                add(ticket, poseStages);
    }
    const auto rayProducer = raytracing::RayGeometryProducer(m_worldRayPublication);
    if (rayProducer.IsValid() && (m_worldRayBuffers[0] || m_worldRayBuffers[1])) {
        auto stages = m_worldRayBuffers[0] ? accessStages(m_worldRayBuffers[0]->GetBuffer()) : rhi::PipelineStage::None;
        if (m_worldRayBuffers[1])
            stages = stages | accessStages(m_worldRayBuffers[1]->GetBuffer());
        add(rayProducer, stages);
    }
    return dependencies;
}

} // namespace infernux
