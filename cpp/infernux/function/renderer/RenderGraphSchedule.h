#pragma once

#include "RenderGraphIdentity.h"
#include "rhi/RenderCoreApi.h"
#include "rhi/RenderSubmissionPlan.h"
#include "rhi/RhiDescriptors.h"

#include <array>
#include <functional>
#include <memory>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace infernux
{

/// Assigns resource versions within one graph declaration epoch. Imports that
/// share storage reuse the same id. Reads can address older versions while a
/// writer must advance the latest version.
class GraphResourceVersions
{
  public:
    [[nodiscard]] RenderGraphScopeId Scope() const noexcept
    {
        return m_identity.Current();
    }
    [[nodiscard]] size_t Size() const noexcept
    {
        return m_versions.size();
    }

    [[nodiscard]] GraphResourceHandle Add()
    {
        const auto id = static_cast<uint32_t>(m_versions.size());
        m_versions.push_back(0);
        return {Scope(), id, 0};
    }

    [[nodiscard]] GraphResourceHandle Latest(uint32_t id) const noexcept
    {
        return {Scope(), id, m_versions[id]};
    }

    [[nodiscard]] GraphResourceHandle Latest(GraphResourceHandle handle) const noexcept
    {
        return Owns(handle) ? Latest(handle.id) : GraphResourceHandle{};
    }

    [[nodiscard]] bool Owns(GraphResourceHandle handle) const noexcept
    {
        return handle.scope == Scope() && handle.id < m_versions.size() && handle.version <= m_versions[handle.id];
    }

    [[nodiscard]] GraphResourceHandle Advance(GraphResourceHandle handle) noexcept
    {
        if (!Owns(handle) || handle.version != m_versions[handle.id] || handle.version == UINT32_MAX)
            return {};
        handle.version = ++m_versions[handle.id];
        return handle;
    }

    void Reset() noexcept
    {
        m_versions.clear();
        m_identity.AdvanceEpoch();
    }

  private:
    RenderGraphIdentitySource m_identity;
    std::vector<uint32_t> m_versions;
};

enum class GraphPassRetention
{
    Unreachable,
    GraphOutput,
    SideEffect,
    ExternalWrite,
    Dependency
};

enum class GraphResourceUsage : uint16_t
{
    None = 0,
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    ColorOutput = 1 << 2,
    DepthOutput = 1 << 3,
    ShaderRead = 1 << 4,
    Transfer = 1 << 5,
    DepthRead = 1 << 6,
    IndirectArgument = 1 << 7,
    VersionDependency = 1 << 8,
    Present = 1 << 9,
    RendererListRead = 1 << 10,
    Storage = 1 << 11,
    Discard = 1 << 12,
    AttachmentDependency = 1 << 13,
    HandoffIfUsed = 1 << 14,
};

constexpr GraphResourceUsage operator|(GraphResourceUsage a, GraphResourceUsage b) noexcept
{
    return static_cast<GraphResourceUsage>(static_cast<uint16_t>(a) | static_cast<uint16_t>(b));
}

constexpr GraphResourceUsage operator&(GraphResourceUsage a, GraphResourceUsage b) noexcept
{
    return static_cast<GraphResourceUsage>(static_cast<uint16_t>(a) & static_cast<uint16_t>(b));
}

/// One versioned declaration serves both scheduling and physical access lowering.
struct GraphScheduleAccess
{
    GraphScheduleAccess() = default;
    GraphScheduleAccess(GraphResourceHandle resource, bool retain = true) noexcept
        : resource(resource), retainProducer(retain)
    {
    }
    GraphScheduleAccess(GraphResourceHandle resource, GraphResourceUsage usage,
                        rhi::PipelineStage stages = rhi::PipelineStage::None, rhi::Access access = rhi::Access::None,
                        rhi::TextureLayout layout = rhi::TextureLayout::Undefined) noexcept
        : resource(resource), usage(usage), stages(stages), access(access), layout(layout)
    {
    }

    GraphResourceHandle resource;
    GraphResourceUsage usage = GraphResourceUsage::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    rhi::Access access = rhi::Access::None;
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    // A complete attachment clear orders previous users without retaining
    // the contents produced by the previous version.
    bool retainProducer = true;
    // Some dynamic draws conditionally bind a different view of the same dependency.
    uint32_t binding = UINT32_MAX;
};

struct GraphSchedulePass
{
    std::vector<GraphScheduleAccess> reads;
    std::vector<GraphScheduleAccess> writes;
    bool sideEffect = false;
    bool externalWrite = false;
    uint8_t queue = 0;
    bool submissionBoundary = false;
    bool writesObservableResource = false;

    [[nodiscard]] bool HasExternalWrite() const noexcept
    {
        return externalWrite || writesObservableResource;
    }

    template <typename Visitor> void VisitAccesses(Visitor visit) const
    {
        for (const auto &read : reads)
            visit(read, false);
        for (const auto &write : writes)
            visit(write, true);
    }
};

[[nodiscard]] inline GraphScheduleAccess
DescribeGraphSampledRead(GraphResourceHandle resource, bool depth,
                         rhi::PipelineStage stages = rhi::PipelineStage::FragmentShader) noexcept
{
    using Usage = GraphResourceUsage;
    const auto usage = Usage::Read | Usage::ShaderRead | (depth ? Usage::DepthRead : Usage::None);
    const auto layout = depth ? rhi::TextureLayout::DepthStencilReadOnly : rhi::TextureLayout::ShaderReadOnly;
    return {resource, usage, stages, rhi::Access::ShaderRead, layout};
}

[[nodiscard]] inline GraphScheduleAccess DescribeGraphBufferAccess(GraphResourceHandle resource, rhi::Access access,
                                                                   rhi::PipelineStage stages,
                                                                   bool write = false) noexcept
{
    using Usage = GraphResourceUsage;
    using rhi::Access;
    auto usage = write ? Usage::Write : Usage::Read;
    if (rhi::HasAny(access, Access::ShaderRead | Access::UniformRead))
        usage = usage | Usage::ShaderRead;
    if (rhi::HasAny(access, Access::IndirectRead))
        usage = usage | Usage::IndirectArgument;
    if (rhi::HasAny(access, Access::TransferRead | Access::TransferWrite))
        usage = usage | Usage::Transfer;
    return {resource, usage, stages, access};
}

inline void DeclareGraphBufferRead(GraphSchedulePass &pass, GraphScheduleAccess access)
{
    // Preserve every scope when one buffer serves several shader or draw inputs.
    for (auto &read : pass.reads) {
        if (read.resource == access.resource && read.layout == rhi::TextureLayout::Undefined &&
            (read.usage & GraphResourceUsage::VersionDependency) == GraphResourceUsage::None) {
            read.usage = read.usage | access.usage;
            read.stages = read.stages | access.stages;
            read.access = read.access | access.access;
            return;
        }
    }
    pass.reads.push_back(access);
}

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

struct RenderGraphStructure
{
    RenderGraphSchedule schedule;
    std::vector<GraphResourceLifetime> lifetimes;
    std::vector<rhi::QueueRole> queues;
    // Schedule position and logical resource id for each contents access.
    std::vector<std::pair<uint32_t, uint32_t>> resourceUses;
};

struct GraphSubmissionPass
{
    std::string_view name;
    rhi::DeviceId device;
    rhi::QueueRole queue;
    rhi::SubmissionDomain domain;
    rhi::RenderViewId view;
    rhi::PipelineStage waitStages;
    bool forceBatchBoundary = false;

    // A caller may record consecutive dispatches inside one compute scope.
    // Only passes with this same tag are candidates for sharing that scope.
    uint32_t computeScope = UINT32_MAX;
};

struct GraphRecordingRange
{
    size_t begin;
    size_t end;
};

struct GraphRecordingRanges
{
    // A range is keyed by the id of its first scheduled pass. Ungrouped
    // passes keep their original ids for barriers and ownership transfers.
    std::vector<GraphRecordingRange> byPass;
    std::vector<uint32_t> passAtPosition;
};

struct GraphResourceAccessSummary
{
    rhi::TextureUsageFlags textureUsage = rhi::TextureUsageFlags::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    std::array<rhi::PipelineStage, static_cast<size_t>(rhi::QueueRole::Count)> queueStages{};
    bool written = false;
};

INFERNUX_RENDER_CORE_API void SummarizeRenderGraphAccesses(const std::vector<GraphSchedulePass> &passes,
                                                           const RenderGraphSchedule &schedule,
                                                           const rhi::SubmissionPlan &plan,
                                                           const GraphRecordingRanges &ranges, size_t resourceCount,
                                                           std::vector<GraphResourceAccessSummary> &summary);

[[nodiscard]] INFERNUX_RENDER_CORE_API bool
CompileRenderGraphSubmissions(const RenderGraphSchedule &schedule, size_t resourceCount,
                              const std::vector<GraphSubmissionPass> &passes,
                              const std::vector<GraphSchedulePass> *accesses, GraphRecordingRanges &ranges,
                              rhi::SubmissionPlan &output, std::string &error);

/// Retains dependency analysis and lifetimes across rebuilds of the same
/// graph topology. Allocation handles and drawing commands are supplied by
/// each new graph instance.
class RenderGraphStructureCompiler
{
  public:
    [[nodiscard]] INFERNUX_RENDER_CORE_API const RenderGraphStructure &
    Compile(const std::vector<GraphSchedulePass> &passes, GraphResourceHandle output, size_t resourceCount,
            const std::vector<std::pair<uint32_t, uint32_t>> &explicitDependencies = {});
    [[nodiscard]] const RenderGraphStructure &Result() const noexcept
    {
        static const RenderGraphStructure empty;
        return m_result ? *m_result : empty;
    }
    void Reset() noexcept
    {
        m_result.reset();
    }
    [[nodiscard]] uint64_t Hits() const noexcept
    {
        return m_hits;
    }
    [[nodiscard]] uint64_t Misses() const noexcept
    {
        return m_misses;
    }
    [[nodiscard]] size_t CacheSize() const noexcept
    {
        return m_cache.size();
    }

  private:
    struct Entry
    {
        std::vector<uint64_t> signature;
        std::shared_ptr<const RenderGraphStructure> result;
    };
    std::shared_ptr<const RenderGraphStructure> m_result;
    std::vector<Entry> m_cache;
    uint64_t m_hits = 0;
    uint64_t m_misses = 0;
};

/// Attachment loads and partial writes keep the preceding contents live.
inline bool GraphOverwritesAttachment(bool replacesContents, std::pair<uint32_t, uint32_t> renderArea,
                                      std::pair<uint32_t, uint32_t> attachmentExtent) noexcept
{
    return replacesContents && renderArea == attachmentExtent;
}

inline bool GraphCanDiscardAttachmentStore(uint32_t first, uint32_t last, uint32_t pass, bool fullyOverwritten,
                                           bool graphOwned) noexcept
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

/// A graph-owned resource described before any physical bindings are made.
struct GraphTransientStorage
{
    uint32_t resource;
    std::variant<rhi::TextureDesc, rhi::BufferDesc> description;
    bool allowAliasing = true; // The first pass guarantees a complete overwrite.
    bool keepWithoutPass = false;
    bool resident = false; // Keep an existing physical allocation on recompile.
};

struct GraphTransientPlan
{
    std::vector<uint32_t> owners;
    std::vector<GraphTransientStorage> allocations;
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
