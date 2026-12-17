#include "ParticleViewGraph.h"

#include "ParticleGpuBounds.h"
#include "ParticleGpuRuntime.h"

namespace infernux::particle
{

ParticleViewBuffer ParticleViewGraphEmitter::RenderIndices(bool prepared) const noexcept
{
    if (!prepared || !culler)
        return ParticleViewBuffer::SourceIndices;
    return sorter ? ParticleViewBuffer::Index0 : ParticleViewBuffer::VisibleIndices;
}

ParticleViewBuffer ParticleViewGraphEmitter::IndirectArguments(bool prepared) const noexcept
{
    return prepared && culler ? ParticleViewBuffer::DrawIndirect : ParticleViewBuffer::SourceIndirect;
}

ParticleViewGraphEmitter MakeParticleViewGraphEmitter(const GpuParticleDrawEntry &entry,
                                                      std::shared_ptr<const ParticleGpuCuller> culler,
                                                      std::shared_ptr<const ParticleGpuSorter> sorter)
{
    using B = ParticleViewBuffer;
    using Op = ParticleViewStage::Operation;
    using A = rhi::Access;
    using S = rhi::PipelineStage;
    using Q = rhi::QueueRole;
    ParticleViewGraphEmitter result{entry, entry.renderer->RenderQueue(), std::move(culler), std::move(sorter), {}, {}};
    const uint64_t elementBytes = uint64_t(entry.capacity) * sizeof(uint32_t);
    const auto external = [&](B slot, const char *name, rhi::BufferHandle handle, uint64_t bytes,
                              A access = A::ShaderWrite) {
        result.buffers[static_cast<size_t>(slot)] = {name, handle, bytes, access, S::ComputeShader, Q::Compute, false};
    };
    const auto local = [&](B slot, const char *name, rhi::BufferHandle handle, uint64_t bytes,
                           A access = A::ShaderRead, S stage = S::ComputeShader, Q queue = Q::Count) {
        result.buffers[static_cast<size_t>(slot)] = {name, handle, bytes, access, stage, queue, true};
    };
    constexpr auto bit = ParticleViewBit;
    external(B::Instances, "Instances", entry.instances, uint64_t(entry.capacity) * ParticleGpuRuntime::RenderInstanceStride);
    external(B::SourceIndices, "SourceIndices", entry.renderIndices, elementBytes);
    external(B::SourceIndirect, "SourceIndirect", entry.indirectArguments, 16);
    if (!result.culler)
        return result;

    external(B::Visibility, "Visibility", entry.visibility,
             uint64_t(entry.capacity) * ParticleGpuRuntime::VisibilityInstanceStride, A::ShaderRead);
    external(B::Bounds, "Bounds", entry.bounds, ParticleGpuBounds::BoundsBufferBytes);
    external(B::SimulationControl, "SimulationControl", entry.simulationControl, sizeof(GpuParticleSimulationControl));
    local(B::VisibleIndices, "VisibleIndices", result.culler->VisibleIndexBuffer(), elementBytes, A::ShaderRead,
          result.sorter ? S::ComputeShader : S::VertexShader, result.sorter ? Q::Compute : Q::Graphics);
    local(B::DrawIndirect, "DrawIndirect", result.culler->DrawIndirectBuffer(), 16, A::IndirectRead, S::DrawIndirect,
          Q::Graphics);
    local(B::SortDispatch, "SortDispatch", result.culler->SortDispatchBuffer(), sizeof(GpuParticleCullDispatchState),
          result.sorter ? A::IndirectRead : A::ShaderWrite, result.sorter ? S::DrawIndirect : S::ComputeShader,
          Q::Compute);
    const auto cullPrefix = "GpuParticleCull/" + std::to_string(entry.id);
    const uint32_t drawOutputs = bit(B::DrawIndirect) | bit(B::SortDispatch);
    result.stages = {
        {Op::Reset, cullPrefix + "/Reset", bit(B::SourceIndirect) | bit(B::Bounds) | bit(B::SimulationControl),
         bit(B::SimulationControl) | drawOutputs},
        {Op::Cull, cullPrefix + "/Cull", bit(B::Visibility) | bit(B::Instances) | bit(B::SourceIndirect) |
         bit(B::SourceIndices) | bit(B::SortDispatch) | bit(B::DrawIndirect), bit(B::VisibleIndices) | bit(B::DrawIndirect),
         bit(B::SortDispatch)},
        {Op::Finalize, cullPrefix + "/Finalize", bit(B::DrawIndirect), drawOutputs},
    };
    if (!result.sorter)
        return result;

    const auto &sort = *result.sorter;
    const auto sortPrefix = "GpuParticleSort/" + std::to_string(entry.id);
    const uint32_t sortInputs = bit(B::Visibility) | bit(B::DrawIndirect) | bit(B::VisibleIndices);
    local(B::Index0, "Indices0", sort.IndexBuffer(0), elementBytes, A::ShaderRead, S::VertexShader);
    if (sort.UsesSmallSort()) {
        result.stages.push_back({Op::Small, sortPrefix + "/Small", sortInputs, bit(B::Index0)});
        return result;
    }

    const uint64_t keyBytes = uint64_t(entry.capacity) * ParticleGpuSorter::PackedKeyStride;
    const uint64_t blockBytes = uint64_t(sort.BlockCount()) * ParticleGpuSorter::Radix * sizeof(uint32_t);
    local(B::Key0, "Keys0", sort.KeyBuffer(0), keyBytes, A::ShaderWrite);
    local(B::Key1, "Keys1", sort.KeyBuffer(1), keyBytes);
    local(B::Index1, "Indices1", sort.IndexBuffer(1), elementBytes);
    local(B::Histogram, "Histogram", sort.HistogramBuffer(), blockBytes);
    local(B::BlockOffsets, "BlockOffsets", sort.BlockOffsetBuffer(), blockBytes);
    local(B::GlobalOffsets, "GlobalOffsets", sort.GlobalOffsetBuffer(), ParticleGpuSorter::Radix * sizeof(uint32_t));
    result.stages.push_back({Op::Generate, sortPrefix + "/Generate", sortInputs, bit(B::Key0) | bit(B::Index0),
                             bit(B::SortDispatch)});
    constexpr std::array keys{B::Key0, B::Key1};
    constexpr std::array indices{B::Index0, B::Index1};
    const uint32_t offsets = bit(B::BlockOffsets) | bit(B::GlobalOffsets);
    for (uint32_t pass = 0; pass < ParticleGpuSorter::PassCount; ++pass) {
        const auto prefix = sortPrefix + "/Radix" + std::to_string(pass);
        const uint32_t input = pass % 2u;
        const uint32_t histogramInputs = bit(B::DrawIndirect) | bit(keys[input]);
        result.stages.push_back({Op::Histogram, prefix + "/Histogram", histogramInputs, bit(B::Histogram),
                                 bit(B::SortDispatch), pass});
        result.stages.push_back({Op::Scan, prefix + "/Scan", bit(B::Histogram) | bit(B::SortDispatch), offsets, 0, pass});
        result.stages.push_back({Op::Scatter, prefix + "/Scatter", histogramInputs | bit(indices[input]) | offsets,
                                 bit(keys[1 - input]) | bit(indices[1 - input]), bit(B::SortDispatch), pass});
    }
    return result;
}

void ParticleViewStage::Record(rhi::ComputePassContext &context, const ParticleGpuCuller &culler,
                               const ParticleGpuSorter *sorter, ParticleSortMode sortMode,
                               const std::array<float, ParticleGpuCuller::PlaneCount * 4> &planes,
                               const std::array<float, 16> &view, bool enabled, rhi::BufferHandle sceneHiZ) const
{
    auto &commands = context.GetComputeCommandEncoder();
    const auto direct = [&](uint64_t inputs) { context.RecordComputeDispatch(1, 1, 1, inputs, false); };
    const auto indirect = [&](uint64_t inputs) { context.RecordComputeDispatch(0, 0, 0, inputs, true); };
    switch (operation) {
    case Operation::Reset:
        culler.RecordReset(commands, planes, enabled);
        direct(culler.Capacity());
        break;
    case Operation::Cull:
        culler.RecordCull(commands, planes, sceneHiZ);
        indirect(culler.Capacity());
        break;
    case Operation::Finalize:
        culler.RecordFinalize(commands);
        direct(culler.Capacity());
        break;
    case Operation::Small:
        sorter->RecordSmall(commands, view, sortMode);
        direct(sorter->Capacity());
        break;
    case Operation::Generate:
        sorter->RecordGenerate(commands, view, sortMode);
        indirect(sorter->Capacity());
        break;
    case Operation::Histogram:
        sorter->RecordHistogram(commands, radixPass);
        indirect(sorter->Capacity());
        break;
    case Operation::Scan:
        sorter->RecordScan(commands, radixPass);
        direct(sorter->BlockCount());
        break;
    case Operation::Scatter:
        sorter->RecordScatter(commands, radixPass);
        indirect(sorter->Capacity());
        break;
    }
}

} // namespace infernux::particle
