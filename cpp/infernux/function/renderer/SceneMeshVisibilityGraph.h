#pragma once

#include "RhiRenderGraphProgram.h"
#include "SceneMeshVisibility.h"

namespace infernux::visibility
{

using GraphBuffers = std::array<GraphResourceHandle, BufferCount>;

template <typename AddPass, typename ResolveFrame, typename ObserveUpload>
void DeclareBuild(RhiRenderGraphProgram &program, GraphBuffers &buffers,
                  const std::vector<GraphResourceHandle> &poseInputs, const AddPass &addPass,
                  const ResolveFrame &resolveFrame, const ObserveUpload &observeUpload)
{
    using rhi::Access;
    using rhi::PipelineStage;
    constexpr auto compute = PipelineStage::ComputeShader;
    auto &versions = program.ResourceVersions();
    for (const auto &stage : GraphStages) {
        const auto pass = addPass(stage.name);
        auto &node = program.Declarations()[pass];
        stage.VisitBuffers([&](Buffer slot, bool reads, bool writes) {
            if (slot == PoseBounds) {
                for (auto pose : poseInputs)
                    DeclareGraphBufferRead(node, DescribeGraphBufferAccess(pose, Access::ShaderRead, compute));
                return;
            }
            auto &buffer = buffers[slot];
            if (!buffer.IsValid())
                return;
            const auto readAccess = slot == View ? Access::UniformRead : Access::ShaderRead;
            if (reads)
                DeclareGraphBufferRead(node, DescribeGraphBufferAccess(buffer, readAccess, compute));
            if (writes) {
                if (!reads)
                    node.reads.emplace_back(buffer, GraphResourceUsage::Read | GraphResourceUsage::VersionDependency);
                buffer = versions.Advance(buffer);
                node.writes.push_back(DescribeGraphBufferAccess(
                    buffer, Access::ShaderWrite | (reads ? readAccess : Access::None), compute, true));
            }
        });
        auto &work = program.DeclarePassWork(pass);
        work.executionGate = [resolveFrame, kind = stage.stage](const void *adapter) {
            const auto *frame = resolveFrame(adapter);
            return frame && frame->HasWork(kind);
        };
        work.commands = GraphPassWork::AdapterComputeCommands(
            [resolveFrame, observeUpload, kind = stage.stage](rhi::ComputePassContext &commands, const void *adapter) {
                const auto &frame = *resolveFrame(adapter);
                if (kind == SceneVisibilityStage::Classify)
                    observeUpload(adapter, frame.UploadBytes());
                frame.Record(kind, commands.GetComputeCommandEncoder());
            });
    }
}

inline void DeclareDrawReads(GraphSchedulePass &pass, const GraphBuffers &buffers,
                             const GraphBuffers &physicalBindings = {})
{
    using rhi::Access;
    using rhi::PipelineStage;
    const auto read = [&](Buffer slot, Access access, PipelineStage stages) {
        if (!buffers[slot].IsValid())
            return;
        auto scope = DescribeGraphBufferAccess(buffers[slot], access, stages);
        scope.binding = physicalBindings[slot].id;
        DeclareGraphBufferRead(pass, scope);
    };
    read(Visible, Access::VertexRead, PipelineStage::VertexInput);
    read(IndirectArguments, Access::IndirectRead, PipelineStage::DrawIndirect);
    for (uint32_t slot = InstanceModels; slot <= InstanceAux; ++slot)
        read(static_cast<Buffer>(slot), Access::ShaderRead, PipelineStage::AllGraphics);
}

} // namespace infernux::visibility
