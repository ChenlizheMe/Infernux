#pragma once

#include "ParticleGpuDrawRegistry.h"
#include "ParticleGpuSorter.h"

#include <function/renderer/RhiRenderGraphProgram.h>
#include <function/renderer/rhi/ComputePassContext.h>

#include <array>
#include <stdexcept>
#include <vector>

namespace infernux::particle
{

enum class ParticleViewBuffer : uint32_t
{
    Instances,
    Visibility,
    SourceIndirect,
    SourceIndices,
    Bounds,
    SimulationControl,
    VisibleIndices,
    DrawIndirect,
    SortDispatch,
    Key0,
    Key1,
    Index0,
    Index1,
    Histogram,
    BlockOffsets,
    GlobalOffsets,
    Count
};

constexpr uint32_t ParticleViewBit(ParticleViewBuffer buffer) noexcept
{
    return 1u << static_cast<uint32_t>(buffer);
}

struct ParticleViewBufferBinding
{
    const char *name = nullptr;
    rhi::BufferHandle handle;
    uint64_t bytes = 0;
    rhi::Access initialAccess = rhi::Access::None;
    rhi::PipelineStage initialStage = rhi::PipelineStage::None;
    rhi::QueueRole initialQueue = rhi::QueueRole::Count;
    bool graphLocal = false;
};

struct ParticleViewStage
{
    enum class Operation
    {
        Reset,
        Cull,
        Finalize,
        Small,
        Generate,
        Histogram,
        Scan,
        Scatter
    };
    Operation operation;
    std::string name;
    uint32_t reads;
    uint32_t writes;
    uint32_t indirectReads = 0;
    uint32_t radixPass = 0;

    template <typename Visit> void VisitBuffers(const Visit &visit) const
    {
        for (uint32_t index = 0; index < static_cast<uint32_t>(ParticleViewBuffer::Count); ++index) {
            const auto buffer = static_cast<ParticleViewBuffer>(index);
            const auto bit = ParticleViewBit(buffer);
            if ((reads | writes | indirectReads) & bit)
                visit(buffer, bool(reads & bit), bool(writes & bit), bool(indirectReads & bit));
        }
    }

    void Record(rhi::ComputePassContext &commands, const ParticleGpuCuller &culler, const ParticleGpuSorter *sorter,
                ParticleSortMode sortMode, const std::array<float, ParticleGpuCuller::PlaneCount * 4> &planes,
                const std::array<float, 16> &view, bool enabled, rhi::BufferHandle sceneHiZ = {}) const;
};

struct ParticleViewGraphEmitter
{
    using Bindings = std::array<ParticleViewBufferBinding, static_cast<size_t>(ParticleViewBuffer::Count)>;
    GpuParticleDrawEntry entry;
    int32_t renderQueue;
    std::shared_ptr<const ParticleGpuCuller> culler;
    std::shared_ptr<const ParticleGpuSorter> sorter;
    Bindings buffers;
    std::vector<ParticleViewStage> stages;

    [[nodiscard]] ParticleViewBuffer RenderIndices(bool prepared) const noexcept;
    [[nodiscard]] ParticleViewBuffer IndirectArguments(bool prepared) const noexcept;
};

[[nodiscard]] ParticleViewGraphEmitter MakeParticleViewGraphEmitter(const GpuParticleDrawEntry &entry,
                                                                    std::shared_ptr<const ParticleGpuCuller> culler,
                                                                    std::shared_ptr<const ParticleGpuSorter> sorter);

using ParticleViewGraphEmitters = std::vector<ParticleViewGraphEmitter>;

struct ParticleViewFrame
{
    std::array<float, ParticleGpuCuller::PlaneCount * 4> planes;
    std::array<float, 16> view;
    uint32_t cullingMask;
    rhi::BufferHandle sceneHiZ{};
};

/// The adapters import physical buffers and supply current view constants.
/// Resource versions and all particle work belong to the shared graph.
template <typename ImportBuffer, typename AddPass, typename LayerMask, typename DescribeFrame>
auto DeclareParticleViewGraph(RhiRenderGraphProgram &program, std::shared_ptr<const ParticleViewGraphEmitter> emitter,
                              const ImportBuffer &importBuffer, const AddPass &addPass, const LayerMask &layerMask,
                              const DescribeFrame &frame, GraphResourceHandle sceneHiZ = {})
{
    std::array<GraphResourceHandle, static_cast<size_t>(ParticleViewBuffer::Count)> versions{};
    const std::string prefix = "GpuParticle/" + std::to_string(emitter->entry.id) + "/";
    for (size_t index = 0; index < versions.size(); ++index) {
        const auto &binding = emitter->buffers[index];
        if (binding.handle.IsValid())
            versions[index] = importBuffer(prefix, static_cast<ParticleViewBuffer>(index), binding);
    }
    using Access = rhi::Access;
    using Stage = rhi::PipelineStage;
    using Usage = GraphResourceUsage;
    const uint32_t layers = emitter->entry.ownerLayerMask;
    auto &resources = program.ResourceVersions();
    for (size_t stageIndex = 0; stageIndex < emitter->stages.size(); ++stageIndex) {
        const auto &stage = emitter->stages[stageIndex];
        const uint32_t pass = addPass(stage.name);
        auto &node = program.Declarations()[pass];
        stage.VisitBuffers([&](ParticleViewBuffer buffer, bool reads, bool writes, bool indirect) {
            const auto index = static_cast<size_t>(buffer);
            auto &output = versions[index];
            const auto input = resources.Latest(output);
            if (!input.IsValid())
                throw std::invalid_argument("Missing buffer for particle view pass: " + stage.name);
            if (indirect)
                DeclareGraphBufferRead(node,
                                       DescribeGraphBufferAccess(input, Access::IndirectRead, Stage::DrawIndirect));
            if (reads)
                DeclareGraphBufferRead(node,
                                       DescribeGraphBufferAccess(input, Access::ShaderRead, Stage::ComputeShader));
            if (writes) {
                const bool local = emitter->buffers[index].graphLocal;
                if (!reads && !indirect && local)
                    node.reads.emplace_back(input, Usage::Read | Usage::VersionDependency);
                output = resources.Advance(input);
                node.writes.push_back(
                    DescribeGraphBufferAccess(output, Access::ShaderWrite, Stage::ComputeShader, true));
                node.externalWrite |= !local;
            }
        });
        if (stage.operation == ParticleViewStage::Operation::Cull && sceneHiZ.IsValid()) {
            const auto latestHiZ = resources.Latest(sceneHiZ);
            if (latestHiZ.IsValid())
                DeclareGraphBufferRead(node,
                                       DescribeGraphBufferAccess(latestHiZ, Access::ShaderRead, Stage::ComputeShader));
        }
        auto &work = program.DeclarePassWork(pass);
        if (stage.operation != ParticleViewStage::Operation::Reset)
            work.executionGate = [layerMask, layers](const void *adapter) {
                return (layerMask(adapter) & layers) != 0;
            };
        work.commands = GraphPassWork::AdapterComputeCommands(
            [emitter, stageIndex, frame, layers](rhi::ComputePassContext &commands, const void *adapter) {
                const auto &current = emitter->stages[stageIndex];
                const auto &constants = frame(adapter, current.operation);
                current.Record(commands, *emitter->culler, emitter->sorter.get(), emitter->entry.semantics.sortMode,
                               constants.planes, constants.view, (layers & constants.cullingMask) != 0,
                               constants.sceneHiZ);
            });
    }
    for (auto &version : versions)
        version = resources.Latest(version);
    return versions;
}

} // namespace infernux::particle
