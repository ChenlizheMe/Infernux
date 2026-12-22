#include "RhiParticleViewExecutor.h"

#include "ParticleGpuCuller.h"
#include "ParticleGpuSorter.h"
#include "RhiParticleSystemManager.h"

#include <function/renderer/Frustum.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/RhiRenderGraph.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace infernux::particle
{
namespace
{

bool g_reportedWebParticleDraw = false;

bool DrawsParticle(const GpuParticleDrawEntry &entry, uint32_t layerMask, bool shadow)
{
    return entry.renderer && (entry.ownerLayerMask & layerMask) != 0 &&
           (!shadow || (entry.semantics.castShadows && entry.renderer->CanCastShadows()));
}

std::array<float, ParticleGpuCuller::PlaneCount * 4> ExtractFrustumPlanes(const glm::mat4 &viewProjection)
{
    Frustum frustum;
    frustum.ExtractFromMatrix(viewProjection);
    std::array<float, ParticleGpuCuller::PlaneCount * 4> planes{};
    for (uint32_t index = 0; index < ParticleGpuCuller::PlaneCount; ++index) {
        const auto &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(index));
        planes[index * 4 + 0] = plane.normal.x;
        planes[index * 4 + 1] = plane.normal.y;
        planes[index * 4 + 2] = plane.normal.z;
        planes[index * 4 + 3] = plane.distance;
    }
    return planes;
}

} // namespace

struct RhiParticleViewExecutor::Impl
{
    struct OutputWorkspace
    {
        std::shared_ptr<ParticleGpuOutputRenderer> renderer;
        std::shared_ptr<ParticleGpuCuller> culler;
        std::shared_ptr<ParticleGpuSorter> sorter;

        void ReleaseBindings() noexcept
        {
            if (!renderer)
                return;
            if (culler && culler->VisibleIndexBuffer().IsValid())
                renderer->ReleaseViewBinding(culler->VisibleIndexBuffer());
            if (sorter && sorter->SortedIndices().IsValid())
                renderer->ReleaseViewBinding(sorter->SortedIndices());
        }
    };

    rhi::Device &device;
    const ParticleGpuDrawRegistry &registry;
    const RhiParticleSystemManager *manager = nullptr;
    bool isWebBackend = false;
    std::unordered_map<uint64_t, OutputWorkspace> workspaces;
    ParticleGpuDrawRegistry::SnapshotHandle workEntries;
    std::shared_ptr<const ParticleViewGraphEmitters> graphEmitters;

    Impl(rhi::Device &dev, const ParticleGpuDrawRegistry &reg, const RhiParticleSystemManager *mgr)
        : device(dev), registry(reg), manager(mgr), isWebBackend(dev.GetCapabilities().BackendName() == "webgpu")
    {
    }

    ~Impl()
    {
        Clear();
    }

    void Clear() noexcept
    {
        graphEmitters.reset();
        workEntries.reset();
        for (auto &[_, workspace] : workspaces)
            workspace.ReleaseBindings();
        workspaces.clear();
    }

    OutputWorkspace *EnsureWorkspace(const GpuParticleDrawEntry &entry)
    {
        if (!entry.renderer || !entry.cullProgram || !entry.cullProgram->IsValid())
            return nullptr;
        const uint32_t vertexCount = entry.renderer->VertexCount();
        const bool wantsSort =
            entry.semantics.sortMode != ParticleSortMode::None && entry.sortProgram && entry.sortProgram->IsValid();

        auto &workspace = workspaces[entry.id];
        const bool cullerMatches =
            workspace.culler && workspace.culler->IsValid() && workspace.culler->Capacity() == entry.capacity &&
            workspace.culler->VertexCount() == vertexCount &&
            workspace.culler->VisibilityBuffer() == entry.visibility &&
            workspace.culler->SourceIndirectBuffer() == entry.indirectArguments &&
            workspace.culler->SourceIndexBuffer() == entry.renderIndices &&
            workspace.culler->Mode() == entry.cullMode && workspace.culler->BoundsBuffer() == entry.bounds &&
            workspace.culler->SimulationControlBuffer() == entry.simulationControl;
        if (!cullerMatches) {
            workspace.ReleaseBindings();
            workspace.sorter.reset();
            workspace.culler = std::make_shared<ParticleGpuCuller>();
            GpuParticleCullerDesc cullDesc;
            cullDesc.capacity = entry.capacity;
            cullDesc.vertexCount = vertexCount;
            cullDesc.visibility = entry.visibility;
            cullDesc.ribbonInstances = entry.instances;
            cullDesc.sourceIndirectArguments = entry.indirectArguments;
            cullDesc.sourceIndices = entry.renderIndices;
            cullDesc.bounds = entry.bounds;
            cullDesc.simulationControl = entry.simulationControl;
            cullDesc.mode = entry.cullMode;
            cullDesc.program = entry.cullProgram->View();
            cullDesc.programCache = entry.computePrograms.get();
            if (!workspace.culler->Create(device, cullDesc)) {
                workspaces.erase(entry.id);
                return nullptr;
            }
        }

        workspace.renderer = entry.renderer;
        if (!wantsSort) {
            if (workspace.sorter) {
                if (workspace.sorter->SortedIndices().IsValid())
                    entry.renderer->ReleaseViewBinding(workspace.sorter->SortedIndices());
                workspace.sorter.reset();
            }
            return &workspace;
        }

        const bool sorterMatches = workspace.sorter && workspace.sorter->IsValid() &&
                                   workspace.sorter->Capacity() == entry.capacity &&
                                   workspace.sorter->VisibilityBuffer() == entry.visibility &&
                                   workspace.sorter->IndirectBuffer() == workspace.culler->DrawIndirectBuffer() &&
                                   workspace.sorter->SourceIndexBuffer() == workspace.culler->VisibleIndexBuffer() &&
                                   workspace.sorter->DispatchBuffer() == workspace.culler->SortDispatchBuffer();
        if (!sorterMatches) {
            if (workspace.sorter && workspace.sorter->SortedIndices().IsValid())
                entry.renderer->ReleaseViewBinding(workspace.sorter->SortedIndices());
            workspace.sorter = std::make_shared<ParticleGpuSorter>();
            GpuParticleSorterDesc sortDesc;
            sortDesc.capacity = entry.capacity;
            sortDesc.visibility = entry.visibility;
            sortDesc.indirectArguments = workspace.culler->DrawIndirectBuffer();
            sortDesc.sourceIndices = workspace.culler->VisibleIndexBuffer();
            sortDesc.dispatchArguments = workspace.culler->SortDispatchBuffer();
            sortDesc.program = entry.sortProgram->View();
            sortDesc.programCache = entry.computePrograms.get();
            if (!workspace.sorter->Create(device, sortDesc))
                workspace.sorter.reset();
        }
        return &workspace;
    }
};

RhiParticleViewExecutor::RhiParticleViewExecutor(rhi::Device &device, const ParticleGpuDrawRegistry &registry,
                                                 const RhiParticleSystemManager *manager)
    : m_impl(std::make_unique<Impl>(device, registry, manager))
{
}

RhiParticleViewExecutor::~RhiParticleViewExecutor() = default;

bool RhiParticleViewExecutor::PreparePipelines(const RhiRenderGraph &graph, const RenderViewData &view,
                                               rhi::BindingLayoutHandle viewLayout)
{
    if (m_impl->registry.Size() == 0)
        return true;

    bool ready = true;
    for (const auto index : graph.ExecutionOrder()) {
        const auto &target = graph.GetMaterialPass(index);
        const bool color = target.target == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(target.target);
        const bool motion = target.target == ShaderCompileTarget::Motion;
        const bool shadow = target.target == ShaderCompileTarget::Shadow;
        if (!color && !motion && !shadow)
            continue;
        const auto *depth = graph.GetParticleDepth(index);
        const bool depthIsDepth = depth && rhi::IsDepthFormat(depth->GetFormat());
        for (const auto &command : graph.Description().passes[index].commands) {
            if (command.type != GraphCommandType::DrawShadowCasters &&
                (command.type != GraphCommandType::DrawRenderers || command.rendererSelection ||
                 command.overrideMaterialValue))
                continue;
            const auto entries = m_impl->registry.SnapshotShared(command.queueMin, command.queueMax);
            if (!entries)
                continue;
            for (const auto &entry : *entries) {
                if (DrawsParticle(entry, view.cullingMask, shadow) &&
                    (!color || depth || !entry.renderer->RequiresSceneDepth()))
                    ready &= entry.renderer->PrepareDrawPipeline(target, viewLayout, depthIsDepth);
            }
        }
    }
    return ready;
}

void RhiParticleViewExecutor::Clear() noexcept
{
    m_impl->Clear();
}

std::shared_ptr<const ParticleViewGraphEmitters> RhiParticleViewExecutor::PrepareGraphWork()
{
    auto &state = *m_impl;
    const auto entries =
        state.registry.SnapshotShared(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
    if (entries == state.workEntries)
        return state.graphEmitters;
    if (entries->empty()) {
        state.Clear();
        state.workEntries = entries;
        return {};
    }

    std::unordered_set<uint64_t> liveIds;
    liveIds.reserve(entries->size());
    for (const auto &entry : *entries)
        liveIds.insert(entry.id);
    for (auto it = state.workspaces.begin(); it != state.workspaces.end();) {
        if (liveIds.count(it->first) == 0) {
            it->second.ReleaseBindings();
            it = state.workspaces.erase(it);
        } else {
            ++it;
        }
    }

    auto work = std::make_shared<ParticleViewGraphEmitters>();
    work->reserve(entries->size());
    bool ready = true;
    for (const auto &entry : *entries) {
        const auto *workspace = state.EnsureWorkspace(entry);
        ready &= (!entry.cullProgram || workspace) &&
                 (!entry.sortProgram || entry.semantics.sortMode == ParticleSortMode::None ||
                  (workspace && workspace->sorter));
        work->push_back(MakeParticleViewGraphEmitter(entry, workspace ? workspace->culler : nullptr,
                                                     workspace ? workspace->sorter : nullptr));
    }
    state.workEntries = ready ? entries : nullptr;
    state.graphEmitters = std::move(work);
    return state.graphEmitters;
}

std::optional<ParticleViewFrame> RhiParticleViewExecutor::GraphFrame(const RenderViewData &view) const
{
    if (!m_impl->graphEmitters)
        return std::nullopt;
    ParticleViewFrame frame{ExtractFrustumPlanes(view.projection * view.view), {}, view.cullingMask};
    std::memcpy(frame.view.data(), &view.view[0][0], sizeof(frame.view));
    return frame;
}

bool RhiParticleViewExecutor::RecordDraw(const rhi::GraphicsCommandEncoder &encoder, const RenderViewData &view,
                                         const ShaderViewBindings &bindings,
                                         const MaterialPassPipelineDescriptor &target, int32_t queueMin,
                                         int32_t queueMax, bool hasPreviousViewSample,
                                         rhi::TextureViewHandle sceneDepth, bool sceneDepthIsDepth)
{
    const bool color = target.target == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(target.target);
    const bool motion = target.target == ShaderCompileTarget::Motion;
    const bool shadow = target.target == ShaderCompileTarget::Shadow;
    if (!encoder.IsValid() || (!color && !motion && !shadow))
        return false;

    const auto &entries = m_impl->graphEmitters;
    if (!entries || entries->empty())
        return false;

    const glm::mat4 cameraToWorld = glm::inverse(view.view);
    const glm::vec3 right = glm::normalize(glm::vec3(cameraToWorld[0]));
    const glm::vec3 up = glm::normalize(glm::vec3(cameraToWorld[1]));
    GpuParticleViewConstants constants;
    constants.cameraRight = {right.x, right.y, right.z, 0.0f};
    constants.cameraUp = {up.x, up.y, up.z, 0.0f};
    const auto &projection = view.projection;
    constants.depthReconstruct = {projection[2][2], projection[3][2], projection[2][3], projection[3][3]};
    constants.alignmentReference = {view.position.x, view.position.y, view.position.z, 0.0f};
    const uint32_t baseMotionFlags = motion && !hasPreviousViewSample ? GpuParticleViewConstants::MotionReset : 0u;

    bool drew = false;
    std::unordered_set<uint64_t> activeEmitters;
    const auto first = std::lower_bound(entries->begin(), entries->end(), queueMin,
                                        [](const auto &emitter, int32_t queue) { return emitter.renderQueue < queue; });
    for (auto current = first; current != entries->end() && current->renderQueue <= queueMax; ++current) {
        const auto &emitter = *current;
        const auto &entry = emitter.entry;
        if (!DrawsParticle(entry, view.cullingMask, shadow))
            continue;
        constants.objectData[2] = entry.ownerLayerMask;
        constants.objectData[3] = baseMotionFlags;
        if (motion && m_impl->manager && !m_impl->manager->WasEmitterExportedThisFrame(entry.emitterId))
            constants.objectData[3] |= GpuParticleViewConstants::MotionUseCurrentPosition;

        const auto indirectBuffer = emitter.buffers[static_cast<size_t>(emitter.IndirectArguments(!shadow))].handle;
        const auto renderIndices = emitter.buffers[static_cast<size_t>(emitter.RenderIndices(!shadow))].handle;
        const auto depth = color && entry.renderer->RequiresSceneDepth() ? sceneDepth : rhi::TextureViewHandle{};
        if (entry.renderer->RecordDraw(encoder, target, indirectBuffer, constants, bindings, renderIndices, depth,
                                       sceneDepthIsDepth)) {
            drew = true;
            activeEmitters.insert(entry.emitterId);
        }
    }

    if (drew && m_impl->isWebBackend && !g_reportedWebParticleDraw) {
        std::printf("INFERNUX_WEBGPU_PARTICLE_DRAW_READY emitters=%zu\n", activeEmitters.size());
        g_reportedWebParticleDraw = true;
    }
    return drew;
}

} // namespace infernux::particle
