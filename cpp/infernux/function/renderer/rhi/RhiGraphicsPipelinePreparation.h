#pragma once

#include "RhiHandles.h"
#include <core/threading/JobSystem.h>
#include <functional>

namespace infernux::rhi
{
struct GraphicsPipelineDesc;

struct GraphicsPipelinePreparation
{
    JobHandle completion;
    // Make the finished pipeline visible to RHI consumers on the owner thread.
    std::function<GraphicsPipelineHandle()> publish;
};

using GraphicsPipelinePreparer = std::function<GraphicsPipelinePreparation(const GraphicsPipelineDesc &)>;
} // namespace infernux::rhi
