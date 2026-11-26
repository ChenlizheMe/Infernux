#include "VkSceneMeshVisibility.h"

#include "Frustum.h"
#include "RenderWorld.h"
#include "SceneDrawRouting.h"
#include "SceneMeshStatistics.h"
#include "SceneRenderGraph.h"
#include "ScriptableRenderContext.h"
#include "rhi/RhiBuffer.h"
#include "shader/BuiltinSceneProgram.h"
#include "vk/RenderStatisticsScope.h"
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SceneRenderer.h>

#include <algorithm>

namespace infernux
{

void InxVkCoreModular::PrepareMeshVisibility(VkSceneMeshVisibility &output, const std::vector<DrawCall> &draws,
                                             const RenderViewData &camera, const RenderInstanceHistory &history,
                                             bool frustumCulling)
{
    output.active = nullptr;
    const bool reuseInputs = output.drawOwner && &output.drawOwner->DrawCalls().drawCalls == &draws &&
                             output.geometryRevision == m_objectBufferRevision && output.historySource == &history &&
                             output.historyRevision == history.AcceptedRevision() &&
                             output.renderMetaRevision == m_shaderCache.GetRenderMetaRevision() &&
                             output.materialRoutingRevision == InxMaterial::GetRoutingPublicationRevision();
    if (!reuseInputs) {
        output.plan.Clear();
        output.sources.clear();
        output.resolvedPreviousPoses.clear();
        output.heads.clear();
        output.ClearInstances(draws);
        output.sources.reserve(draws.size());
        output.resolvedPreviousPoses.reserve(draws.size());

        const bool canUseCachedDrawMetadata = m_drawListMetadataSource == &draws &&
                                              m_drawListMetadata.size() == draws.size() &&
                                              m_drawListBufferRevision == m_objectBufferRevision;

        struct PendingVisibilityDraw
        {
            size_t drawIndex;
            SceneMeshBatchKey key;
            SortableDrawCall source;
            const void *previous;
        };
        std::vector<PendingVisibilityDraw> pending;
        pending.reserve(draws.size());

        for (size_t drawIndex = 0; drawIndex < draws.size(); ++drawIndex) {
            const auto &draw = draws[drawIndex];
            if (!draw.material || !draw.indexCount || draw.skinBoneMatrices ||
                !IsSceneMeshVisibilityMaterial(*draw.material)) {
                continue;
            }

            VkBuffer vertex = VK_NULL_HANDLE;
            VkBuffer index = VK_NULL_HANDLE;
            MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
            rhi::SubmissionTicket vertexUpload{};
            rhi::SubmissionTicket indexUpload{};
            if (canUseCachedDrawMetadata) {
                const auto &meta = m_drawListMetadata[drawIndex];
                if (!meta.requestedGeometryReady || !meta.HasVertexBuffer() || !meta.indexBuffer ||
                    uint64_t(draw.indexStart) + draw.indexCount > meta.indexCapacity) {
                    continue;
                }
                vertex = meta.GetVertexHandle();
                index = meta.indexBuffer->GetBuffer();
                indexFormat = meta.indexFormat;
                vertexUpload = meta.GetVertexUpload();
                indexUpload = meta.indexBuffer->GetUploadSubmission();
            } else {
                const auto found = m_perObjectBuffers.find(draw.objectId);
                if (found == m_perObjectBuffers.end() || !found->second.requestedGeometryReady ||
                    !found->second.HasVertexBuffer() || !found->second.indexBuffer ||
                    uint64_t(draw.indexStart) + draw.indexCount > found->second.indexCount) {
                    continue;
                }
                const auto &geometry = found->second;
                vertex = geometry.GetVertexHandle();
                index = geometry.indexBuffer->GetBuffer();
                indexFormat = geometry.indexFormat;
                vertexUpload = geometry.residentVertexHandle ? rhi::SubmissionTicket{}
                                                             : geometry.vertexBuffer->GetUploadSubmission();
                indexUpload = geometry.indexBuffer->GetUploadSubmission();
            }

            const auto *previous = history.Previous(draw.identity, draw.skinContinuity, draw.devicePose);
            const auto &previousPose = previous ? previous->devicePose : draw.devicePose;
            const SceneMeshBatchKey key{draw.material.get(),
                                        draw.parameterBlock.get(),
                                        PoseAllocations(draw.devicePose, previousPose),
                                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vertex)),
                                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(index)),
                                        indexFormat,
                                        draw.indexCount,
                                        draw.indexStart,
                                        draw.vertexStart};
            const SortableDrawCall source{&draw,
                                          0.f,
                                          std::hash<const InxMaterial *>{}(draw.material.get()),
                                          vertex,
                                          index,
                                          &draw.material,
                                          draw.material.get(),
                                          0,
                                          &draw.parameterBlock,
                                          indexFormat,
                                          vertexUpload,
                                          indexUpload};
            pending.push_back({drawIndex, key, source, previous});
        }

        // Coalesce unordered visibility draws sharing identical batch state so
        // interleaved material rows emit one indirect draw per unique batch.
        const auto batchKeyLess = [](const PendingVisibilityDraw &lhs, const PendingVisibilityDraw &rhs) noexcept {
            const auto &a = lhs.key;
            const auto &b = rhs.key;
            if (a.material != b.material)
                return std::less<const InxMaterial *>{}(a.material, b.material);
            if (a.parameters != b.parameters)
                return std::less<const RendererParameterBlock *>{}(a.parameters, b.parameters);
            if (a.vertices != b.vertices)
                return a.vertices < b.vertices;
            if (a.indices != b.indices)
                return a.indices < b.indices;
            if (a.indexFormat != b.indexFormat)
                return static_cast<uint32_t>(a.indexFormat) < static_cast<uint32_t>(b.indexFormat);
            if (a.indexCount != b.indexCount)
                return a.indexCount < b.indexCount;
            if (a.firstIndex != b.firstIndex)
                return a.firstIndex < b.firstIndex;
            if (a.baseVertex != b.baseVertex)
                return a.baseVertex < b.baseVertex;
            if (a.pose.models != b.pose.models)
                return SceneMeshBufferKey(a.pose.models) < SceneMeshBufferKey(b.pose.models);
            if (a.pose.previousModels != b.pose.previousModels)
                return SceneMeshBufferKey(a.pose.previousModels) < SceneMeshBufferKey(b.pose.previousModels);
            return SceneMeshBufferKey(a.pose.bounds) < SceneMeshBufferKey(b.pose.bounds);
        };
        if (!std::is_sorted(pending.begin(), pending.end(), batchKeyLess))
            std::stable_sort(pending.begin(), pending.end(), batchKeyLess);

        for (const auto &item : pending) {
            const auto &draw = *item.source.dc;
            const auto instance = static_cast<uint32_t>(output.sources.size());
            const auto location = output.plan.Add(draw, instance, item.key);
            output.sources.push_back(item.source);
            output.resolvedPreviousPoses.push_back(item.previous);
            output.InsertInstance(item.drawIndex, draw.identity);
            if (location.head)
                output.heads.push_back({instance, location.batch});
        }
        output.seeds.clear();
        output.seeds.reserve(output.sources.size());
        for (size_t i = 0; i < output.sources.size(); ++i)
            output.seeds.push_back(
                MakeSceneMeshInstanceSeedFromPrevious(*output.sources[i].dc, output.resolvedPreviousPoses[i]));
        // History's table can move while passes record this execution. No cached
        // input may retain a pointer into that table after seed packing.
        output.resolvedPreviousPoses.clear();
        output.geometryRevision = m_objectBufferRevision;
        output.historySource = &history;
        output.historyRevision = history.AcceptedRevision();
        output.renderMetaRevision = m_shaderCache.GetRenderMetaRevision();
        output.materialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
        ++output.inputRevision;
    }
    auto &device = GetDeviceContext().GetRhiDevice();
    if (output.heads.empty() || !output.plan.FitsDevice(device.GetCapabilities()))
        return;

    auto &frame = output.frames[GetCurrentFrameSlot() % output.frames.size()];
    if (!m_meshVisibilityProgram)
        m_meshVisibilityProgram = std::make_shared<SceneMeshVisibilityProgram>(
            device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
    if (!frame)
        frame = std::make_unique<SceneMeshVisibilityFrame>(m_meshVisibilityProgram);
    Frustum frustum;
    frustum.ExtractFromMatrix(camera.viewProjection);
    frame->Prepare(output.plan.candidates, output.plan.batches, frustum, camera.cullingMask,
                   frustumCulling ? (1u << Frustum::Count) - 1u : 0u, output.plan.batchBounds, output.seeds,
                   output.inputRevision);
    output.active = frame.get();
}

void SceneRenderGraph::RecordMeshStatistics(VkCommandBuffer commandBuffer, GameScreenStatisticsCapture &capture)
{
    if (m_appliedPlan && m_appliedPlan->world) {
        capture.totals->cpuMeshCandidates += m_appliedPlan->world->DrawCalls().drawCalls.size();
        capture.totals->cpuMeshVisible += m_appliedPlan->culling.visibleObjectCount();
    }
    if (!m_meshVisibility || m_meshVisibility->submittedBatches.empty())
        return;
    auto &visibility = *m_meshVisibility;
    auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    const uint64_t bytes = visibility.plan.batches.size() * SceneMeshVisibilityFrame::ArgumentStride;
    const auto readback =
        device.CreateBuffer({bytes, rhi::BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback});
    if (!readback.IsValid()) {
        capture.totals->meshCountsComplete = false;
        return;
    }
    capture.meshReadbacks.push_back({std::make_shared<rhi::BufferResource>(device, readback, bytes),
                                     std::move(visibility.submittedBatches), visibility.plan.candidates.size()});

    const auto source = device.Resolve(visibility.active->Arguments());
    const auto destination = device.Resolve(readback);
    const auto barrier = [commandBuffer, bytes](VkBuffer buffer, VkPipelineStageFlags from, VkAccessFlags writes,
                                                VkPipelineStageFlags to, VkAccessFlags reads) {
        VkBufferMemoryBarrier access{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        access.srcAccessMask = writes;
        access.dstAccessMask = reads;
        access.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        access.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        access.buffer = buffer;
        access.size = bytes;
        vkCmdPipelineBarrier(commandBuffer, from, to, 0, 0, nullptr, 1, &access, 0, nullptr);
    };
    barrier(source, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy{0, 0, bytes};
    vkCmdCopyBuffer(commandBuffer, source, destination, 1, &copy);
    barrier(destination, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
}

void GameScreenStatisticsCapture::ResolveMeshReadbacks(rhi::Device &device)
{
    static_assert(sizeof(VkDrawIndexedIndirectCommand) == SceneMeshVisibilityFrame::ArgumentStride);
    std::vector<VkDrawIndexedIndirectCommand> arguments;
    for (const auto &readback : meshReadbacks) {
        const auto bytes = readback.arguments->GetByteSize();
        arguments.resize(bytes / sizeof(VkDrawIndexedIndirectCommand));
        if (!device.ReadBuffer(readback.arguments->GetBuffer(), 0, arguments.data(), bytes)) {
            totals->meshCountsComplete = false;
            continue;
        }
        totals->gpuMeshCandidates += readback.candidates;
        for (const auto &draw : arguments)
            totals->gpuMeshVisible += draw.instanceCount;
        // A batch can be replayed by several passes. Count each submitted draw
        // in the mesh totals, but count its visibility result once per camera.
        for (const auto batch : readback.submittedBatches) {
            const auto &draw = arguments[batch];
            totals->meshIndices += uint64_t(draw.indexCount) * draw.instanceCount;
            totals->meshTriangles += uint64_t(draw.indexCount / 3u) * draw.instanceCount;
            if (draw.instanceCount)
                totals->savedMeshDrawCalls += draw.instanceCount - 1u;
        }
    }
    meshReadbacks.clear();
}

void SceneRenderGraph::PrepareMeshVisibility()
{
    const bool usesMeshes =
        m_appliedPlan && m_appliedPlan->world &&
        std::any_of(m_pythonGraphDesc.passes.begin(), m_pythonGraphDesc.passes.end(), [](const auto &pass) {
            const auto *command = pass.PrimaryCommand();
            return command && UsesUnorderedSceneMeshBatches(*command);
        });
    if (usesMeshes) {
        if (!m_meshVisibility)
            m_meshVisibility = std::make_unique<VkSceneMeshVisibility>();
        const bool frustumCulling = SceneRenderBridge::Instance().GetSceneRenderer().IsFrustumCullingEnabled();
        m_vkCore->PrepareMeshVisibility(*m_meshVisibility, m_appliedPlan->world->DrawCalls().drawCalls,
                                        m_cachedCameraView, m_motionHistory, frustumCulling);
        m_meshVisibility->drawOwner = m_appliedPlan->world;
    } else if (m_meshVisibility) {
        ReleaseMeshVisibilitySource();
        m_meshVisibility->active = nullptr;
    }

    if (!m_meshVisibility)
        return;
    auto &meshes = *m_meshVisibility;
    if (bool(meshes.active) != meshes.imports[0].IsValid())
        m_needsRebuild = true;
    if (meshes.active && meshes.active->PoseInputs().size() != meshes.poseImports.size())
        m_needsRebuild = true;
    if (m_needsRebuild || !m_graphBuilt || !meshes.active)
        return;

    std::vector<vk::RenderGraph::ImportedBufferBinding> bindings;
    const auto &poseInputs = meshes.active->PoseInputs();
    bindings.reserve(meshes.imports.size() + poseInputs.size());
    for (uint32_t slot = 0; slot < meshes.imports.size(); ++slot) {
        const auto handle = meshes.active->GetBuffer(static_cast<visibility::Buffer>(slot));
        if (meshes.bindings[slot] != handle)
            bindings.push_back({meshes.imports[slot], handle, rhi::QueueRole::Graphics, true});
    }
    for (size_t index = 0; index < poseInputs.size(); ++index) {
        const auto &pose = poseInputs[index];
        const auto &current = meshes.poseImports[index];
        const auto writer = pose->GetAllocation()->GetLastWriterQueue();
        if (current.source != pose->GetBuffer() || current.writer != writer)
            bindings.push_back({current.resource, pose->GetBuffer(), writer, false});
    }
    if (!bindings.empty()) {
        if (!m_renderGraph->RebindImportedBuffers(bindings))
            m_needsRebuild = true;
        else {
            for (uint32_t slot = 0; slot < meshes.imports.size(); ++slot)
                meshes.bindings[slot] = meshes.active->GetBuffer(static_cast<visibility::Buffer>(slot));
            for (size_t index = 0; index < poseInputs.size(); ++index) {
                meshes.poseImports[index].source = poseInputs[index]->GetBuffer();
                meshes.poseImports[index].writer = poseInputs[index]->GetAllocation()->GetLastWriterQueue();
            }
        }
    }
}

void SceneRenderGraph::ReleaseMeshVisibilitySource() noexcept
{
    if (m_meshVisibility)
        m_meshVisibility->drawOwner.reset();
}

void SceneRenderGraph::DeclareMeshVisibility()
{
    if (!m_meshVisibility)
        return;
    using namespace visibility;
    auto &meshes = *m_meshVisibility;
    meshes.imports = {};
    meshes.bindings = {};
    meshes.poseImports.clear();
    meshes.visible = {};
    meshes.arguments = {};
    meshes.instanceStreams = {};
    if (!meshes.active)
        return;

    constexpr const char *names[]{
        "MeshVisibility/View",          "MeshVisibility/Candidates",    "MeshVisibility/Batches",
        "MeshVisibility/Tiles",         "MeshVisibility/Ranks",         "MeshVisibility/TileVisibility",
        "MeshVisibility/Visible",       "MeshVisibility/Arguments",     "MeshVisibility/PoseRanges",
        "MeshVisibility/PoseBounds",    "MeshVisibility/InstanceSeeds", "MeshVisibility/InstanceModels",
        "MeshVisibility/InstanceSkins", "MeshVisibility/InstanceAux"};
    auto &buffers = meshes.imports;
    for (uint32_t slot = 0; slot < buffers.size(); ++slot) {
        const auto buffer = static_cast<visibility::Buffer>(slot);
        meshes.bindings[slot] = meshes.active->GetBuffer(buffer);
        if (!meshes.bindings[slot].IsValid())
            continue;
        buffers[slot] =
            m_renderGraph->ImportBuffer(names[slot], meshes.bindings[slot], meshes.active->GetBufferSize(buffer), true);
        if (slot < Ranks || slot == PoseRanges || slot == InstanceSeeds)
            m_renderGraph->SetResourceInitialState(buffers[slot], rhi::TextureLayout::Undefined, rhi::Access::HostWrite,
                                                   rhi::PipelineStage::Host);
    }
    for (const auto &pose : meshes.active->PoseInputs()) {
        const auto writer = pose->GetAllocation()->GetLastWriterQueue();
        const auto input =
            m_renderGraph->ImportBuffer("MeshVisibility/PoseBounds", pose->GetBuffer(), pose->GetByteSize());
        m_renderGraph->SetResourceInitialState(input, rhi::TextureLayout::Undefined, rhi::Access::MemoryWrite,
                                               rhi::PipelineStage::AllCommands, writer);
        meshes.poseImports.push_back({input, pose->GetBuffer(), writer, false});
    }

    m_renderGraph->AddComputePass("MeshVisibility/InitializeInstances", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.ReadUniformBuffer(buffers[View]);
        builder.ReadStorageBuffer(buffers[InstanceSeeds]);
        for (uint32_t index = 0; index < meshes.instanceStreams.size(); ++index)
            meshes.instanceStreams[index] = builder.WriteStorageBuffer(buffers[InstanceModels + index]);
        return [this](vk::RenderContext &context) {
            m_meshVisibility->active->Record(SceneVisibilityStage::InitializeInstances,
                                             context.GetComputeCommandEncoder());
        };
    });
    vk::ResourceHandle ranks, tileCounts, tileOffsets;
    m_renderGraph->AddComputePass("MeshVisibility/Classify", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.ReadUniformBuffer(buffers[View]);
        builder.ReadStorageBuffer(buffers[Candidates]);
        builder.ReadStorageBuffer(buffers[Tiles]);
        if (buffers[PoseRanges].IsValid())
            builder.ReadStorageBuffer(buffers[PoseRanges]);
        for (const auto &pose : meshes.poseImports)
            builder.ReadStorageBuffer(pose.resource);
        ranks = builder.WriteStorageBuffer(buffers[Ranks]);
        tileCounts = builder.WriteStorageBuffer(buffers[TileVisibility]);
        return [this](vk::RenderContext &context) {
            auto &view = *m_meshVisibility;
            if (auto *stats = vk::RenderStatisticsScope::Current(context.GetCommandBuffer()))
                stats->sceneMeshUploadBytes += view.active->UploadBytes();
            view.active->Record(SceneVisibilityStage::Classify, context.GetComputeCommandEncoder());
        };
    });
    m_renderGraph->AddComputePass("MeshVisibility/PrepareDraws", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.ReadUniformBuffer(buffers[View]);
        builder.ReadStorageBuffer(buffers[Batches]);
        tileOffsets = builder.ReadWrite(tileCounts, rhi::PipelineStage::ComputeShader);
        meshes.arguments = builder.WriteStorageBuffer(buffers[IndirectArguments]);
        return [this](vk::RenderContext &context) {
            m_meshVisibility->active->Record(SceneVisibilityStage::PrepareDraws, context.GetComputeCommandEncoder());
        };
    });
    m_renderGraph->AddComputePass("MeshVisibility/Scatter", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.ReadUniformBuffer(buffers[View]);
        builder.ReadStorageBuffer(buffers[Candidates]);
        builder.ReadStorageBuffer(buffers[Tiles]);
        builder.ReadStorageBuffer(ranks);
        builder.ReadStorageBuffer(tileOffsets);
        meshes.visible = builder.WriteStorageBuffer(buffers[Visible]);
        return [this](vk::RenderContext &context) {
            m_meshVisibility->active->Record(SceneVisibilityStage::Scatter, context.GetComputeCommandEncoder());
        };
    });
}

} // namespace infernux
