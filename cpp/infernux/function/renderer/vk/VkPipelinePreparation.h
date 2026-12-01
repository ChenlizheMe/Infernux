#pragma once

#include <core/threading/JobSystem.h>
#include <functional>
#include <vulkan/vulkan.h>

namespace infernux::vk
{
struct NativeGraphicsPipelinePreparation
{
    JobHandle completion;
    std::function<VkPipeline()> publish;
};
} // namespace infernux::vk
