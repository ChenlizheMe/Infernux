#pragma once

#include "ForwardPlusLightGrid.h"
#include <function/renderer/RhiRenderGraphProgram.h>

namespace infernux::lighting
{

using ForwardPlusGraphResources = std::array<GraphResourceHandle, ForwardPlusGraphBuffers.size()>;

// One build per lighting domain. The import adapter can bind the whole view's
// frame ring or supply a single set of slots resolved when the view is recorded.
template <size_t FrameCount, typename ResolveWork>
void DeclareForwardPlusBuild(RhiRenderGraphProgram &program, uint32_t pass,
                             std::array<ForwardPlusGraphResources, FrameCount> &frames,
                             const ResolveWork &resolveWork)
{
    auto &node = program.Declarations()[pass];
    auto &versions = program.ResourceVersions();
    using rhi::PipelineStage;
    using Usage = GraphResourceUsage;
    for (auto &frame : frames) {
        for (size_t index = 0; index < frame.size(); ++index) {
            auto &buffer = frame[index];
            if (!buffer.IsValid())
                throw std::invalid_argument("Missing buffer for Forward+ light grid");
            const auto &use = ForwardPlusGraphBuffers[index];
            buffer = versions.Latest(buffer);
            if (use.writes) {
                node.reads.emplace_back(buffer, Usage::Read | Usage::VersionDependency);
                buffer = versions.Advance(buffer);
                node.writes.push_back(DescribeGraphBufferAccess(buffer, use.computeAccess, PipelineStage::ComputeShader,
                                                                true));
            } else {
                DeclareGraphBufferRead(node, DescribeGraphBufferAccess(buffer, use.computeAccess,
                                                                      PipelineStage::ComputeShader));
            }
        }
    }
    program.DeclarePassWork(pass).commands = GraphPassWork::AdapterComputeCommands(
        [resolveWork](rhi::ComputePassContext &commands, const void *adapter) {
            const auto work = resolveWork(adapter);
            if (!work.grid)
                throw std::logic_error("Forward+ graph pass requires the current view's light grid");
            work.grid->Record(work.frameIndex, commands.GetComputeCommandEncoder(), work.constants);
        });
}

template <size_t FrameCount>
void DeclareForwardPlusRead(GraphSchedulePass &pass, const std::array<ForwardPlusGraphResources, FrameCount> &frames)
{
    for (const auto &frame : frames)
        for (size_t index = 0; index < frame.size(); ++index)
            if (ForwardPlusGraphBuffers[index].rasterReads && frame[index].IsValid())
                DeclareGraphBufferRead(pass, DescribeGraphBufferAccess(frame[index], rhi::Access::ShaderRead,
                                                                      rhi::PipelineStage::FragmentShader));
}

} // namespace infernux::lighting
