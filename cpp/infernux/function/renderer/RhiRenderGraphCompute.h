#pragma once

#include "RenderGraphSchedule.h"
#include "RhiRenderGraph.h"
#include "RhiRenderGraphProgram.h"

namespace infernux
{

struct RhiRenderGraph::ComputeGraph
{
    explicit ComputeGraph(rhi::DeviceId id) : device(id)
    {
    }
    [[nodiscard]] GraphQueueResourceBinding Resolve(uint32_t id) const
    {
        return {buffers[id], ~uint64_t{0}};
    }

    rhi::DeviceId device;
    std::vector<rhi::BufferHandle> buffers;
    std::vector<bool> validPasses;
};

} // namespace infernux
