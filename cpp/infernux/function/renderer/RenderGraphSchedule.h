#pragma once

#include "RenderGraphIdentity.h"
#include "rhi/RenderCoreApi.h"

#include <array>
#include <utility>
#include <vector>

namespace infernux
{

enum class GraphPassRetention
{
    Unreachable,
    GraphOutput,
    SideEffect,
    ExternalWrite,
    Dependency
};

struct GraphScheduleRead
{
    GraphResourceHandle resource;
    // A complete attachment clear orders previous users without retaining
    // the contents produced by the previous version.
    bool retainProducer = true;
};

struct GraphSchedulePass
{
    std::vector<GraphScheduleRead> reads;
    std::vector<GraphResourceHandle> writes;
    bool sideEffect = false;
    bool externalWrite = false;
    uint8_t queue = 0;
};

struct RenderGraphSchedule
{
    std::vector<uint32_t> order;
    std::vector<std::vector<uint32_t>> dependencies;
    std::vector<GraphPassRetention> retention;
    std::vector<uint32_t> references;
    std::vector<uint32_t> unresolved;
};

struct GraphResourceLifetime
{
    uint32_t first = UINT32_MAX;
    uint32_t last = 0;
    bool firstUseReadsContents = false;
};

/// Attachment loads and partial writes keep the preceding contents live.
inline bool GraphOverwritesAttachment(bool replacesContents, std::pair<uint32_t, uint32_t> renderArea,
                                      std::pair<uint32_t, uint32_t> attachmentExtent) noexcept
{
    return replacesContents && renderArea == attachmentExtent;
}

inline bool GraphCanDiscardAttachmentStore(uint32_t first, uint32_t last, uint32_t pass,
                                           bool fullyOverwritten, bool graphOwned) noexcept
{
    return graphOwned && fullyOverwritten && first == pass && last == pass;
}

struct GraphTransientAllocation
{
    uint32_t resource;
    uint32_t first;
    uint32_t last;
    // The backend supplies an exact storage compatibility key.
    std::array<uint64_t, 5> allocationClass;
};

[[nodiscard]] INFERNUX_RENDER_CORE_API std::vector<GraphResourceLifetime>
FindRenderGraphLifetimes(const std::vector<GraphSchedulePass> &passes, const std::vector<uint32_t> &order,
                         size_t resourceCount);

/// Returns the logical owner for each allocation. Candidates must start with a
/// discard. On parallel queues, a reuse also needs a proven execution order.
[[nodiscard]] INFERNUX_RENDER_CORE_API std::vector<uint32_t>
PlanRenderGraphTransientAllocations(std::vector<GraphTransientAllocation> candidates, size_t resourceCount,
                                    const std::function<bool(uint32_t, uint32_t)> &ordered = {});

/// Compile versioned data dependencies once, independently of the device.
/// Both graphics backends consume the same live-pass order. Resource versions
/// that share storage also induce read-before-overwrite dependencies.
[[nodiscard]] INFERNUX_RENDER_CORE_API RenderGraphSchedule
CompileRenderGraphSchedule(const std::vector<GraphSchedulePass> &passes, GraphResourceHandle output,
                           const std::vector<std::pair<uint32_t, uint32_t>> &explicitDependencies = {});

} // namespace infernux
