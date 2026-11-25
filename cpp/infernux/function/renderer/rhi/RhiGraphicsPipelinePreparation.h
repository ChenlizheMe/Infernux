#pragma once

#include "RhiHandles.h"
#include <core/threading/JobSystem.h>
#include <functional>

namespace infernux::rhi
{
struct GraphicsPipelinePreparation
{
    JobHandle completion;
    // Make the finished pipeline visible to RHI consumers on the owner thread.
    std::function<GraphicsPipelineHandle()> publish;
};
} // namespace infernux::rhi
