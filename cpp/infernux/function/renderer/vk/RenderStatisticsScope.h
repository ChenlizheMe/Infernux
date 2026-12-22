#pragma once

#include "VulkanBackendApi.h"
#include <function/renderer/rhi/RenderStatistics.h>
#include <vulkan/vulkan.h>

namespace infernux::vk
{
/// Counts one screen stack while its render-graph batches are recorded.
class RenderStatisticsScope
{
  public:
    INFERNUX_VULKAN_BACKEND_API RenderStatisticsScope(VkCommandBuffer commands, rhi::RenderStatistics *stats) noexcept;
    INFERNUX_VULKAN_BACKEND_API ~RenderStatisticsScope();
    RenderStatisticsScope(const RenderStatisticsScope &) = delete;
    RenderStatisticsScope &operator=(const RenderStatisticsScope &) = delete;

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API static rhi::RenderStatistics *Current(VkCommandBuffer commands) noexcept;

    static void Draw(VkCommandBuffer commands, uint32_t indirectCommands = 0) noexcept
    {
        if (auto *stats = Current(commands)) {
            ++stats->drawCalls;
            stats->indirectDrawCalls += indirectCommands;
        }
    }

    static void BindGraphicsPipeline(VkCommandBuffer commands, VkPipeline pipeline) noexcept
    {
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        if (auto *stats = Current(commands))
            ++stats->graphicsPipelineBinds;
    }

    static void MeshDraw(VkCommandBuffer commands, uint32_t indices, uint32_t instances, bool shadow = false) noexcept
    {
        if (auto *stats = Current(commands)) {
            ++stats->drawCalls;
            stats->shadowDrawCalls += shadow;
            stats->savedMeshDrawCalls += instances - 1u;
            const uint64_t triangles = uint64_t(indices / 3u) * instances;
            stats->meshTriangles += triangles;
            if (shadow)
                stats->shadowMeshTriangles += triangles;
            stats->meshIndices += uint64_t(indices) * instances;
        }
    }

  private:
    RenderStatisticsScope *m_previous;
    VkCommandBuffer m_commands;
    rhi::RenderStatistics *m_stats;
};
} // namespace infernux::vk
