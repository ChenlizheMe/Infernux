#include "SceneRenderGraph.h"

#include "InxVkCoreModular.h"
#include "OutlineRenderer.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneShadowMeshDemand.h"
#include "VkSceneMeshVisibility.h"
#include "gui/InxScreenUIRenderer.h"
#include "raytracing/RayWorldGeometry.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"

#include <algorithm>
#include <core/log/InxLog.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

void SceneRenderGraph::KeepGeometryResident() const
{
    m_vkCore->KeepObjectBuffers(GetCachedDrawCalls());
    const auto &shadows = m_viewLighting.Lights().GetShadowFrame();
    if (!shadows.views.empty()) {
        const SceneShadowMeshDemand demand(shadows);
        m_vkCore->KeepObjectBuffers(GetCachedShadowDrawCalls(), &demand);
    }
}

void SceneRenderGraph::RefreshMaterialTextureReads()
{
    if (m_hasPythonGraph && !m_pythonGraphValid)
        return;
    std::vector<MaterialTextureRead> reads;
    std::vector<MaterialBufferRead> bufferReads;
    std::vector<const DrawCall *> resourceDraws;
    for (const auto &draw : GetCachedDrawCalls()) {
        if (draw.frustumVisible)
            m_vkCore->PrepareMaterialTextureAssets(draw.material);
        const bool hasMaterialResources =
            draw.material && (!draw.material->GetRenderTextures().empty() || !draw.material->GetBuffers().empty());
        const bool hasRendererBuffers = draw.parameterBlock && !draw.parameterBlock->buffers.empty();
        if (draw.frustumVisible && (hasMaterialResources || hasRendererBuffers))
            resourceDraws.push_back(&draw);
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
            const auto &shadowViews = m_viewLighting.Lights().GetShadowFrame().views;
            if (shadowViews.empty())
                continue;
            uint32_t shadowLayers = 0;
            for (const auto &view : shadowViews)
                shadowLayers |= view.cullingMask;
            for (const auto &draw : GetCachedShadowDrawCalls()) {
                if (draw.castsShadows && (draw.layerMask & shadowLayers) && draw.material &&
                    draw.material->GetRenderQueue() >= command->queueMin &&
                    draw.material->GetRenderQueue() <= command->queueMax) {
                    const auto &textures = draw.material->GetRenderTextures();
                    if (!textures.empty()) {
                        const auto *material = m_vkCore->ResolveMeshMaterial(draw.material);
                        const auto program = material ? material->shaderArtifact : nullptr;
                        if (program && program->FindVariant(ShaderCompileTarget::Shadow))
                            for (const auto &binding : program->properties) {
                                if (!binding.IsTexture())
                                    continue;
                                if (const auto texture = textures.find(binding.name); texture != textures.end())
                                    reads.push_back({pass.name, texture->second,
                                                     draw.material->GetRenderTextureGeneration(binding.name)});
                            }
                    }
                    readBuffers(pass.name, draw, false);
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
            m_vkCore->PrepareMaterialTextureAssets(overrideMaterial);
        } else if (!skybox) {
            overrideMaterial = command->overrideMaterialValue;
        }
        const int minimum = skybox ? EngineConfig::Get().skyboxQueue : command->queueMin;
        const int maximum = skybox ? minimum : command->queueMax;
        const auto drawSet = skybox ? RenderDrawSet::Skybox : RenderDrawSet::Scene;
        const auto visit = [&](const DrawCall &draw) {
            if (!draw.frustumVisible || DrawSetForDomain(draw.identity.domain) != drawSet)
                return;
            const auto binding = ResolveSceneDrawMaterial(draw, draw.material, command->rendererSelection.get(),
                                                          overrideMaterial);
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
            if (command->materialFilter != GraphMaterialFilter::All) {
                const auto *committed = m_vkCore->ResolveMeshMaterial(material);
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
    if (m_vkCore)
        m_vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.clear(); });
}

rhi::QueueRole SceneRenderGraph::GraphBufferWriter(const rhi::ComputeBufferAllocation &allocation)
{
    return allocation.GetLastWriteSubmission().IsValid() ? allocation.GetLastWriterQueue() : rhi::QueueRole::Graphics;
}

void SceneRenderGraph::DeclareMaterialBufferReads(vk::PassBuilder &builder, const std::string &passName)
{
    for (const auto &read : m_materialBufferReads) {
        if (read.passName != passName)
            continue;
        const auto &allocation = m_computeBufferReads.at(read.buffer.get());
        const auto handle =
            builder.ImportBuffer("__MaterialBuffer/" + passName, allocation->GetBuffer(), allocation->GetByteSize());
        if (!handle.IsValid())
            throw std::runtime_error("Material storage buffer could not be imported into the render graph");
        m_materialBufferImports.emplace_back(handle, read.buffer.get());
        m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::MemoryWrite,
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

    std::vector<vk::RenderGraph::ImportedBufferBinding> bindings;
    bindings.reserve(m_graphBufferImports.size() + m_materialBufferImports.size());
    const auto bind = [&](vk::ResourceHandle handle, const rhi::ComputeBuffer &owner, bool graphLocal) {
        const auto &allocation = m_computeBufferReads.at(&owner);
        bindings.push_back({handle, allocation->GetBuffer(), GraphBufferWriter(*allocation), graphLocal});
    };
    for (const auto &[handle, index] : m_graphBufferImports) {
        const auto owner = ResolveGraphBufferOwner(m_pythonGraphDesc.buffers[index]);
        bind(handle, *owner, owner->GetAllocation()->IsGraphWritable() && !owner->IsFrozen());
    }
    for (const auto &[handle, owner] : m_materialBufferImports)
        bind(handle, *owner, false);
    m_graphBuilt = m_renderGraph->RebindImportedBuffers(bindings);
    m_needsRebuild = !m_graphBuilt;
    return true;
}

std::shared_ptr<void> SceneRenderGraph::AcquireComputeReadValues() const
{
    const bool rayRead =
        m_worldRayBuffers[0] && m_renderGraph &&
        m_renderGraph->GetImportedBufferAccessStages(m_worldRayBuffers[0]->GetBuffer()) != rhi::PipelineStage::None;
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
        if (m_renderGraph->GetImportedBufferAccessStages(allocation->GetBuffer()) != rhi::PipelineStage::None &&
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

std::vector<rhi::SubmissionDependency> SceneRenderGraph::GetBufferReadDependencies() const
{
    std::vector<rhi::SubmissionDependency> dependencies;
    if (!m_graphBuilt || !m_renderGraph || (m_hasPythonGraph && !m_pythonGraphValid))
        return dependencies;
    for (const auto &[owner, allocation] : m_computeBufferReads) {
        const auto ticket = allocation->GetLastWriteSubmission();
        if (!ticket.IsValid())
            continue;
        for (const auto queue : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer}) {
            const auto stages = m_renderGraph->GetImportedBufferAccessStages(allocation->GetBuffer(), queue);
            if (stages != rhi::PipelineStage::None)
                dependencies.push_back({ticket, stages, queue});
        }
    }
    if (m_meshVisibility && m_meshVisibility->active)
        for (const auto &bounds : m_meshVisibility->active->PoseInputs())
            dependencies.push_back({bounds->GetLastWriteSubmission(), rhi::PipelineStage::ComputeShader,
                                    rhi::QueueRole::Graphics});
    const auto rayProducer = raytracing::RayGeometryProducer(m_worldRayPublication);
    if (rayProducer.IsValid() && m_worldRayBuffers[0]) {
        for (const auto queue : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer}) {
            const auto stages = m_renderGraph->GetImportedBufferAccessStages(m_worldRayBuffers[0]->GetBuffer(), queue);
            if (stages != rhi::PipelineStage::None)
                dependencies.push_back({rayProducer, stages, queue});
        }
    }
    return dependencies;
}

} // namespace infernux
