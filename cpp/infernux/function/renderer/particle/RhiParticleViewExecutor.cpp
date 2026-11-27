#include "RhiParticleViewExecutor.h"

#include "ParticleGpuCuller.h"
#include "ParticleGpuSorter.h"
#include "RhiParticleSystemManager.h"

#include <function/renderer/Frustum.h>
#include <function/renderer/RenderWorld.h>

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
        std::unique_ptr<ParticleGpuCuller> culler;
        std::unique_ptr<ParticleGpuSorter> sorter;
        ParticleSortMode sortMode = ParticleSortMode::None;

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
        for (auto &[_, workspace] : workspaces)
            workspace.ReleaseBindings();
        workspaces.clear();
    }

    OutputWorkspace *EnsureWorkspace(const GpuParticleDrawEntry &entry)
    {
        if (!entry.renderer || !entry.cullProgram || !entry.cullProgram->IsValid())
            return nullptr;
        const uint32_t vertexCount = entry.renderer->VertexCount();
        const bool wantsSort = entry.semantics.sortMode != ParticleSortMode::None && entry.sortProgram &&
                               entry.sortProgram->IsValid();

        auto &workspace = workspaces[entry.id];
        const bool cullerMatches =
            workspace.culler && workspace.culler->IsValid() && workspace.culler->Capacity() == entry.capacity &&
            workspace.culler->VertexCount() == vertexCount && workspace.culler->VisibilityBuffer() == entry.visibility &&
            workspace.culler->SourceIndirectBuffer() == entry.indirectArguments &&
            workspace.culler->SourceIndexBuffer() == entry.renderIndices && workspace.culler->Mode() == entry.cullMode &&
            workspace.culler->BoundsBuffer() == entry.bounds &&
            workspace.culler->SimulationControlBuffer() == entry.simulationControl;
        if (!cullerMatches) {
            workspace.ReleaseBindings();
            workspace.sorter.reset();
            workspace.culler = std::make_unique<ParticleGpuCuller>();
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
        workspace.sortMode = wantsSort ? entry.semantics.sortMode : ParticleSortMode::None;
        if (!wantsSort) {
            if (workspace.sorter) {
                if (workspace.sorter->SortedIndices().IsValid())
                    entry.renderer->ReleaseViewBinding(workspace.sorter->SortedIndices());
                workspace.sorter.reset();
            }
            return &workspace;
        }

        const bool sorterMatches =
            workspace.sorter && workspace.sorter->IsValid() && workspace.sorter->Capacity() == entry.capacity &&
            workspace.sorter->VisibilityBuffer() == entry.visibility &&
            workspace.sorter->IndirectBuffer() == workspace.culler->DrawIndirectBuffer() &&
            workspace.sorter->SourceIndexBuffer() == workspace.culler->VisibleIndexBuffer() &&
            workspace.sorter->DispatchBuffer() == workspace.culler->SortDispatchBuffer();
        if (!sorterMatches) {
            if (workspace.sorter && workspace.sorter->SortedIndices().IsValid())
                entry.renderer->ReleaseViewBinding(workspace.sorter->SortedIndices());
            workspace.sorter = std::make_unique<ParticleGpuSorter>();
            GpuParticleSorterDesc sortDesc;
            sortDesc.capacity = entry.capacity;
            sortDesc.visibility = entry.visibility;
            sortDesc.indirectArguments = workspace.culler->DrawIndirectBuffer();
            sortDesc.sourceIndices = workspace.culler->VisibleIndexBuffer();
            sortDesc.dispatchArguments = workspace.culler->SortDispatchBuffer();
            sortDesc.program = entry.sortProgram->View();
            sortDesc.programCache = entry.computePrograms.get();
            if (!workspace.sorter->Create(device, sortDesc)) {
                workspace.sorter.reset();
                workspace.sortMode = ParticleSortMode::None;
            }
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

void RhiParticleViewExecutor::Clear() noexcept
{
    m_impl->Clear();
}

void RhiParticleViewExecutor::RecordPreparation(const rhi::CommandEncoder &encoder, const RenderViewData &view)
{
    if (!encoder.IsValid())
        return;
    const auto entries =
        m_impl->registry.SnapshotShared(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
    if (!entries || entries->empty()) {
        m_impl->Clear();
        return;
    }

    std::unordered_set<uint64_t> liveIds;
    liveIds.reserve(entries->size());
    for (const auto &entry : *entries)
        liveIds.insert(entry.id);
    for (auto it = m_impl->workspaces.begin(); it != m_impl->workspaces.end();) {
        if (liveIds.count(it->first) == 0) {
            it->second.ReleaseBindings();
            it = m_impl->workspaces.erase(it);
        } else {
            ++it;
        }
    }

    const auto frustumPlanes = ExtractFrustumPlanes(view.projection * view.view);
    std::array<float, 16> viewMatrix{};
    std::memcpy(viewMatrix.data(), &view.view[0][0], sizeof(viewMatrix));

    for (const auto &entry : *entries) {
        auto *workspace = m_impl->EnsureWorkspace(entry);
        if (!workspace || !workspace->culler)
            continue;
        const bool viewEnabled = (entry.ownerLayerMask & view.cullingMask) != 0;
        encoder.ComputePass("ParticleCullReset", [&](const rhi::ComputeCommandEncoder &commands) {
            workspace->culler->RecordReset(commands, frustumPlanes, viewEnabled);
        });
        if (!viewEnabled)
            continue;
        encoder.ComputePass("ParticleCull", [&](const rhi::ComputeCommandEncoder &commands) {
            workspace->culler->RecordCull(commands, frustumPlanes);
        });
        encoder.ComputePass(
            "ParticleCullFinalize",
            [&](const rhi::ComputeCommandEncoder &commands) { workspace->culler->RecordFinalize(commands); });

        if (workspace->sorter && workspace->sortMode != ParticleSortMode::None) {
            const auto mode = workspace->sortMode;
            if (workspace->sorter->UsesSmallSort()) {
                encoder.ComputePass("ParticleSortSmall", [&](const rhi::ComputeCommandEncoder &commands) {
                    workspace->sorter->RecordSmall(commands, viewMatrix, mode);
                });
            } else {
                encoder.ComputePass("ParticleSortGenerate", [&](const rhi::ComputeCommandEncoder &commands) {
                    workspace->sorter->RecordGenerate(commands, viewMatrix, mode);
                });
                for (uint32_t pass = 0; pass < ParticleGpuSorter::PassCount; ++pass) {
                    encoder.ComputePass("ParticleSortHistogram", [&](const rhi::ComputeCommandEncoder &commands) {
                        workspace->sorter->RecordHistogram(commands, pass);
                    });
                    encoder.ComputePass("ParticleSortScan", [&](const rhi::ComputeCommandEncoder &commands) {
                        workspace->sorter->RecordScan(commands, pass);
                    });
                    encoder.ComputePass("ParticleSortScatter", [&](const rhi::ComputeCommandEncoder &commands) {
                        workspace->sorter->RecordScatter(commands, pass);
                    });
                }
            }
        }
    }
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

    const auto entries = m_impl->registry.SnapshotShared(queueMin, queueMax);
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
    const uint32_t baseMotionFlags =
        motion && !hasPreviousViewSample ? GpuParticleViewConstants::MotionReset : 0u;

    bool drew = false;
    std::unordered_set<uint64_t> activeEmitters;
    for (const auto &entry : *entries) {
        if ((entry.ownerLayerMask & view.cullingMask) == 0 || !entry.renderer)
            continue;
        if (shadow && (!entry.semantics.castShadows || !entry.renderer->CanCastShadows()))
            continue;
        constants.objectData[2] = entry.ownerLayerMask;
        constants.objectData[3] = baseMotionFlags;
        if (motion && m_impl->manager && !m_impl->manager->WasEmitterExportedThisFrame(entry.emitterId))
            constants.objectData[3] |= GpuParticleViewConstants::MotionUseCurrentPosition;

        rhi::BufferHandle indirectBuffer = entry.indirectArguments;
        rhi::BufferHandle renderIndices = entry.renderIndices;
        if (const auto wsIt = m_impl->workspaces.find(entry.id); wsIt != m_impl->workspaces.end() && wsIt->second.culler) {
            indirectBuffer = wsIt->second.culler->DrawIndirectBuffer();
            renderIndices = wsIt->second.sorter && wsIt->second.sortMode != ParticleSortMode::None
                                ? wsIt->second.sorter->SortedIndices()
                                : wsIt->second.culler->VisibleIndexBuffer();
        }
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
