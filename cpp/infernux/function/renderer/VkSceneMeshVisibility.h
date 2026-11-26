#pragma once

#include "InxVkCoreModular.h"
#include "SceneMeshVisibility.h"
#include "vk/RenderGraph.h"
#include <core/config/EngineConfig.h>

namespace infernux
{
class RenderWorldFrame;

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
    std::vector<const void *> resolvedPreviousPoses;
    std::vector<SceneMeshInstanceSeed> seeds;
    std::vector<Head> heads;
    std::vector<uint32_t> submittedBatches;
    const DrawCall *sourceDrawsData = nullptr;
    size_t sourceDrawsSize = 0;
    std::vector<uint8_t> includedBySourceIndex;
    std::vector<RenderDrawIdentity> instanceSlots;
    std::vector<uint8_t> instanceSlotUsed;
    // Retaining the immutable publication makes vector identity safe even when
    // the extraction pool recycles older RenderWorldFrame allocations.
    std::shared_ptr<const RenderWorldFrame> drawOwner;
    const RenderInstanceHistory *historySource = nullptr;
    uint64_t geometryRevision = 0;
    uint64_t historyRevision = 0;
    uint64_t renderMetaRevision = 0;
    uint64_t materialRoutingRevision = 0;
    uint64_t inputRevision = 0;

    void ClearInstances(const std::vector<DrawCall> &draws)
    {
        sourceDrawsData = draws.data();
        sourceDrawsSize = draws.size();
        includedBySourceIndex.assign(draws.size(), 0u);
        size_t cap = 256;
        while (cap < draws.size() * 2)
            cap <<= 1;
        instanceSlots.resize(cap);
        instanceSlotUsed.assign(cap, 0u);
    }

    void InsertInstance(size_t drawIndex, const RenderDrawIdentity &identity)
    {
        includedBySourceIndex[drawIndex] = 1u;
        const size_t mask = instanceSlots.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(identity) & mask;
        while (instanceSlotUsed[slot] != 0u) {
            if (instanceSlots[slot] == identity)
                return;
            slot = (slot + 1) & mask;
        }
        instanceSlots[slot] = identity;
        instanceSlotUsed[slot] = 1u;
    }

    [[nodiscard]] bool ContainsInstance(const std::vector<DrawCall> &activeDraws, size_t index,
                                        const RenderDrawIdentity &identity) const noexcept
    {
        if (activeDraws.data() == sourceDrawsData && activeDraws.size() == sourceDrawsSize)
            return index < includedBySourceIndex.size() && includedBySourceIndex[index] != 0u;
        if (instanceSlots.empty())
            return false;
        const size_t mask = instanceSlots.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(identity) & mask;
        while (instanceSlotUsed[slot] != 0u) {
            if (instanceSlots[slot] == identity)
                return true;
            slot = (slot + 1) & mask;
        }
        return false;
    }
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
