#pragma once

#include "InxVkCoreModular.h"
#include "SceneMeshVisibility.h"
#include "vk/RenderGraph.h"
#include <core/config/EngineConfig.h>

namespace infernux
{

/// Geometry publication for one native view. GPU buffers are fenced per frame
/// slot while the source rows and batch heads are used only for recording.
struct VkSceneMeshVisibility
{
    struct Head
    {
        size_t firstInstance;
        uint32_t batch;
    };

    SceneMeshVisibilityPlan plan;
    std::vector<InxVkCoreModular::SortableDrawCall> sources;
    std::vector<SceneMeshInstanceSeed> seeds;
    std::vector<Head> heads;
    std::vector<uint32_t> submittedBatches;
    std::unordered_set<RenderDrawIdentity, RenderDrawIdentityHash> instances;
    std::array<std::unique_ptr<SceneMeshVisibilityFrame>, EngineConfig::kFrameSlotCapacity> frames;
    std::array<vk::ResourceHandle, visibility::BufferCount> imports;
    std::array<rhi::BufferHandle, visibility::BufferCount> bindings;
    std::vector<vk::RenderGraph::ImportedBufferBinding> poseImports;
    SceneMeshVisibilityFrame *active = nullptr;
    vk::ResourceHandle visible;
    vk::ResourceHandle arguments;
    std::array<vk::ResourceHandle, 3> instanceStreams;
};

} // namespace infernux
