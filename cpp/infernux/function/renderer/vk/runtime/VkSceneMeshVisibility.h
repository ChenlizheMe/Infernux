#pragma once

#include "InxVkCoreModular.h"
#include <core/config/EngineConfig.h>
#include <function/renderer/SceneMeshVisibility.h>
#include <function/renderer/vk/VulkanGraphBindings.h>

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
        bool stationaryCameraMotion = false;
    };

    SceneMeshVisibilityPlan plan;
    std::vector<InxVkCoreModular::SortableDrawCall> sources;
    std::vector<const void *> resolvedPreviousPoses;
    std::vector<SceneMeshInstanceSeed> seeds;
    std::vector<Head> heads;
    // Material inputs are bound once per indirect batch, even if GPU culling
    // eventually writes an instance count of zero.
    std::vector<size_t> bufferHeads;
    std::vector<int> headQueueValues;
    uint32_t cameraLayerMask = UINT32_MAX;

    // A single indirect command can instance the same mesh on several
    // layers. The GPU filters individual instances, but recording even an
    // empty command would bind its material against the current view.
    [[nodiscard]] bool IntersectsCameraLayers(const Head &head) const noexcept
    {
        if (cameraLayerMask == UINT32_MAX)
            return true;
        const size_t end = head.firstInstance + plan.batches[head.batch].instanceCount;
        for (size_t index = head.firstInstance; index < end; ++index)
            if ((plan.candidates[index].layers & cameraLayerMask) != 0)
                return true;
        return false;
    }

    std::vector<uint32_t> submittedBatches;
    const DrawCall *sourceDrawsData = nullptr;
    size_t sourceDrawsSize = 0;
    std::vector<RenderDrawIdentity> sourceIdentities;
    std::vector<size_t> sourceDrawIndices;
    std::vector<uint8_t> includedBySourceIndex;
    std::vector<RenderDrawIdentity> instanceSlots;
    std::vector<uint8_t> instanceSlotUsed;
    // Retaining the immutable publication makes vector identity safe even when
    // the extraction pool recycles older RenderWorldFrame allocations.
    std::shared_ptr<const RenderWorldFrame> drawOwner;
    const RenderInstanceHistory *historySource = nullptr;
    uint64_t structuralWorldId = 0;
    uint64_t structuralRevision = 0;
    uint64_t contentRevision = 0;
    uint64_t transformRevision = 0;
    uint64_t poseRevision = 0;
    uint64_t poseBindingRevision = 0;
    bool allSourcesSynchronized = false;
    uint64_t geometryRevision = 0;
    uint64_t historyRevision = 0;
    uint64_t renderMetaRevision = 0;
    uint64_t materialRoutingRevision = 0;
    uint64_t inputRevision = 0;
    uint64_t topologyRevision = 0;
    uint64_t stationaryMotionInputRevision = 0;
    uint64_t stationaryMotionPublicationGeneration = 0;
    bool uniformDevicePoseOffsets = false;
    rhi::BufferHandle sharedPoseModelsBuffer{};
    rhi::BufferHandle sharedPoseBoundsBuffer{};
    uint64_t sharedPoseContinuity = 0;
    SceneVisibilityPoseOffsets activePoseOffsets{};
    bool hasExplicitPoseBoundsProducers = false;
    std::vector<rhi::SubmissionTicket> activePoseBoundsProducers;
    uint64_t historyRehashGeneration = 0;
    std::vector<size_t> historyTableSlots;
    std::vector<size_t> excludedDrawIndices;
    std::vector<RenderDrawIdentity> excludedSlots;
    std::vector<uint8_t> excludedSlotUsed;
    std::vector<size_t> nonPoseInstanceIndices;

    void ClearInstances(const std::vector<DrawCall> &draws)
    {
        sourceDrawsData = draws.data();
        sourceDrawsSize = draws.size();
        sourceIdentities.resize(draws.size());
        for (size_t i = 0; i < draws.size(); ++i)
            sourceIdentities[i] = draws[i].identity;
        includedBySourceIndex.assign(draws.size(), 0u);
        excludedDrawIndices.clear();
        excludedSlots.clear();
        excludedSlotUsed.clear();
        nonPoseInstanceIndices.clear();
        allSourcesSynchronized = false;
        size_t cap = 256;
        while (cap < draws.size() * 2)
            cap <<= 1;
        instanceSlots.resize(cap);
        instanceSlotUsed.assign(cap, 0u);
    }

    void FinalizeInstances()
    {
        excludedDrawIndices.clear();
        for (size_t i = 0; i < includedBySourceIndex.size(); ++i) {
            if (includedBySourceIndex[i] == 0u)
                excludedDrawIndices.push_back(i);
        }
        excludedSlots.clear();
        excludedSlotUsed.clear();
        if (!excludedDrawIndices.empty() && excludedDrawIndices.size() * 2 < sourceIdentities.size()) {
            size_t cap = 16;
            while (cap < excludedDrawIndices.size() * 2)
                cap <<= 1;
            excludedSlots.resize(cap);
            excludedSlotUsed.assign(cap, 0u);
            const size_t mask = cap - 1;
            for (const size_t idx : excludedDrawIndices) {
                const auto &id = sourceIdentities[idx];
                size_t slot = RenderDrawIdentityHash{}(id)&mask;
                while (excludedSlotUsed[slot] != 0u) {
                    if (excludedSlots[slot] == id)
                        break;
                    slot = (slot + 1) & mask;
                }
                excludedSlots[slot] = id;
                excludedSlotUsed[slot] = 1u;
            }
        }
    }

    void InsertInstance(size_t drawIndex, const RenderDrawIdentity &identity)
    {
        includedBySourceIndex[drawIndex] = 1u;
        const size_t mask = instanceSlots.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(identity)&mask;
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
        if (index < sourceIdentities.size() && sourceIdentities[index] == identity)
            return includedBySourceIndex[index] != 0u;
        if (!excludedSlots.empty()) {
            const size_t mask = excludedSlots.size() - 1;
            size_t slot = RenderDrawIdentityHash{}(identity)&mask;
            while (excludedSlotUsed[slot] != 0u) {
                if (excludedSlots[slot] == identity)
                    return false;
                slot = (slot + 1) & mask;
            }
            return true;
        }
        if (instanceSlots.empty())
            return false;
        const size_t mask = instanceSlots.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(identity)&mask;
        while (instanceSlotUsed[slot] != 0u) {
            if (instanceSlots[slot] == identity)
                return true;
            slot = (slot + 1) & mask;
        }
        return false;
    }
    std::shared_ptr<SceneMeshVisibilityCapacity> capacity = std::make_shared<SceneMeshVisibilityCapacity>();
    std::array<std::unique_ptr<SceneMeshVisibilityFrame>, EngineConfig::kFrameSlotCapacity> frames;
    std::array<vk::ResourceHandle, visibility::BufferCount> imports;
    std::array<rhi::BufferHandle, visibility::BufferCount> bindings;
    std::vector<vk::VulkanGraphBindings::ImportedBufferBinding> poseImports;
    SceneMeshVisibilityFrame *active = nullptr;
    std::array<vk::ResourceHandle, visibility::BufferCount> drawResources;
};

} // namespace infernux
