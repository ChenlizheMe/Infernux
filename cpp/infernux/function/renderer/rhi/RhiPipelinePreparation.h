#pragma once

#include "RhiHandles.h"
#include <core/threading/JobSystem.h>
#include <functional>

namespace infernux::rhi
{
template <typename Handle> struct PipelinePreparation
{
    JobHandle completion;
    // Make the finished pipeline visible to RHI consumers on the owner thread.
    std::function<Handle()> publish;
    // Event-loop backends publish after their nonblocking completion callback.
    std::function<bool()> ready;
    std::function<void()> wait;

    [[nodiscard]] bool IsReady() const
    {
        return (!completion.IsValid() || completion.IsComplete()) && (!ready || ready());
    }
};
using GraphicsPipelinePreparation = PipelinePreparation<GraphicsPipelineHandle>;
using ComputePipelinePreparation = PipelinePreparation<ComputePipelineHandle>;
} // namespace infernux::rhi
