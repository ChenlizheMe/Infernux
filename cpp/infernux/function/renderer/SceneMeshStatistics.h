#pragma once

#include "rhi/RenderStatistics.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace infernux
{
namespace rhi
{
class BufferResource;
class Device;
} // namespace rhi

/// The readbacks belong to one completed Game screen, including its stacked cameras.
struct GameScreenStatisticsCapture
{
    struct MeshReadback
    {
        std::shared_ptr<rhi::BufferResource> arguments;
        std::vector<uint32_t> submittedBatches;
        std::size_t candidates = 0;
    };

    std::shared_ptr<rhi::RenderStatistics> totals = std::make_shared<rhi::RenderStatistics>();
    std::vector<MeshReadback> meshReadbacks;

    void ResolveMeshReadbacks(rhi::Device &device);
};
} // namespace infernux
