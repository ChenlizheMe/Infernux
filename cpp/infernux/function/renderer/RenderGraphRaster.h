#pragma once

#include "RenderGraphIdentity.h"
#include "rhi/ComputePassContext.h"
#include "rhi/RhiRasterPass.h"

#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace infernux
{

struct GraphRasterTextureRead
{
    std::string name;
    bool depth;
};

struct GraphRasterBufferAccess
{
    std::string name;
    rhi::Access access;
    rhi::PipelineStage stages;
    bool write = false;
};

/// Logical raster attachments and resource dependencies compiled from the
/// authored graph. Backends supply the image views for the current versions.
struct GraphRasterPassPlan
{
    rhi::RasterPassDescription attachments;
    std::array<std::string, rhi::RasterPassDescription::MaxColorTargets> colorOutputs;
    std::string colorResolve;
    std::string depth;
    // Shader reads only. Attachment loads and read-only depth are described
    // by the attachment fields, and get separate access at those stages.
    std::vector<GraphRasterTextureRead> textureReads;
    std::vector<GraphRasterBufferAccess> bufferAccesses;
    std::string viewShadow;
    std::string sunShadowMask;
    bool implicitViewColor = false;
};

struct GraphRasterTarget
{
    GraphResourceHandle resource;
    // Several logical bindings can refer to different views of one allocation.
    uint32_t binding = UINT32_MAX;
    std::pair<uint32_t, uint32_t> extent;
};

enum class GraphRasterAccess
{
    Color,
    Resolve,
    Depth,
    ReadOnlyDepth,
};

/// Versioned attachments after resolving author-facing names or builder handles.
struct GraphRasterDeclaration
{
    rhi::RasterPassDescription description;
    std::vector<GraphRasterTarget> colors;
    GraphRasterTarget depthInput;
    GraphRasterTarget depthOutput;
    GraphRasterTarget resolveOutput;

    [[nodiscard]] const GraphRasterTarget &Depth() const noexcept
    {
        return depthOutput.resource.IsValid() ? depthOutput : depthInput;
    }

    [[nodiscard]] bool DepthReadOnly() const noexcept
    {
        return depthInput.resource.IsValid() && !depthOutput.resource.IsValid();
    }

    template <typename Visit> void VisitAttachments(const Visit &visit) const
    {
        for (const auto &color : colors)
            if (color.resource.IsValid())
                visit(color, GraphRasterAccess::Color);
        if (resolveOutput.resource.IsValid())
            visit(resolveOutput, GraphRasterAccess::Resolve);
        if (const auto &target = Depth(); target.resource.IsValid())
            visit(target, DepthReadOnly() ? GraphRasterAccess::ReadOnlyDepth : GraphRasterAccess::Depth);
    }

    template <typename Matches>
    [[nodiscard]] bool OverwritesContents(const Matches &matches, bool includeResolve) const
    {
        bool found = false;
        bool full = true;
        const std::pair area{description.width, description.height};
        const auto visit = [&](const GraphRasterTarget &target, bool replacesContents) {
            if (target.resource.IsValid() && matches(target.resource)) {
                found = true;
                full &= replacesContents && area == target.extent;
            }
        };
        visit(depthOutput, description.depth.load == rhi::AttachmentLoad::Clear);
        for (size_t index = 0; index < colors.size() && index < description.colors.size(); ++index)
            visit(colors[index], description.colors[index].load != rhi::AttachmentLoad::Load);
        if (includeResolve)
            visit(resolveOutput, true);
        return found && full;
    }
};

/// Physical image metadata supplied by the resource binding adapter.
struct GraphRasterImage
{
    uint32_t resource = UINT32_MAX;
    rhi::TextureViewHandle view;
    rhi::PixelFormat format = rhi::PixelFormat::Undefined;
    rhi::SampleCount samples = rhi::SampleCount::One;
    uint32_t width = 0;
    uint32_t height = 0;
    bool transient = false;
    uint32_t binding = UINT32_MAX;
};

struct GraphRasterAttachmentUse
{
    enum class Kind
    {
        Color,
        Resolve,
        Depth
    };

    uint32_t pass;
    uint32_t slot;
    Kind kind;

    void SetView(rhi::RasterPassDescription &description, rhi::TextureViewHandle view) const noexcept
    {
        switch (kind) {
        case Kind::Color:
            description.colors[slot].view = view;
            break;
        case Kind::Resolve:
            description.colors[slot].resolve = view;
            break;
        case Kind::Depth:
            description.depth.view = view;
            break;
        }
    }
};

struct GraphCompiledRasterPass
{
    rhi::RasterPassDescription description;
    rhi::GraphicsRenderingSignature signature;
};

struct GraphPassReplay
{
    const char *name;
    const rhi::RasterPassDescription *raster = nullptr;
    bool recordCommands = false;
};

/// An attachment operation can keep a raster scope live even when its draw list is empty.
[[nodiscard]] inline GraphPassReplay PrepareGraphPassReplay(const char *name, const rhi::RasterPassDescription *raster,
                                                           bool enabled, bool hasCommands) noexcept
{
    if (!enabled)
        return {name};
    if (raster && !hasCommands) {
        bool writesAttachment = raster->depth.view.IsValid() && !raster->depth.readOnly &&
                                raster->depth.load == rhi::AttachmentLoad::Clear;
        for (uint32_t index = 0; index < raster->colorCount && !writesAttachment; ++index) {
            const auto &color = raster->colors[index];
            writesAttachment = color.load == rhi::AttachmentLoad::Clear || color.resolve.IsValid();
        }
        if (!writesAttachment)
            raster = nullptr;
    }
    return {name, raster, hasCommands};
}

/// Open the attachment scope for both graph recording paths.
template <typename Record>
void ReplayGraphPass(const rhi::CommandEncoder &encoder, const GraphPassReplay &pass, const Record &record)
{
    if (pass.raster) {
        encoder.RasterPass(*pass.raster, pass.name, [&](const rhi::GraphicsCommandEncoder &commands) {
            record(commands, pass.recordCommands);
        });
    } else if (pass.recordCommands) {
        record({}, true);
    }
}

/// Prepared work for a graph pass. Backends adapt their native recording
/// context at declaration time and provide it only when replaying that work.
struct GraphPassCommandsContext
{
    const rhi::CommandEncoder &encoder;
    const rhi::GraphicsCommandEncoder &graphics;
    void *adapter;
};

struct GraphPassWork
{
    using AdapterCommands = std::function<void(const GraphPassCommandsContext &)>;
    using AdapterComputeCommands = std::function<void(rhi::ComputePassContext &, const void *)>;
    using Commands = std::function<void(const rhi::CommandEncoder &)>;

    std::variant<AdapterCommands, rhi::ComputePassExecuteCallback, AdapterComputeCommands, Commands> commands;
    std::function<bool(const void *)> executionGate;
    std::function<bool()> drawCondition;

    [[nodiscard]] bool Enabled(const void *adapter = nullptr) const { return !executionGate || executionGate(adapter); }
    [[nodiscard]] bool HasCommands() const
    {
        return std::visit([](const auto &callback) { return bool(callback); }, commands);
    }

    template <typename HasDraws>
    [[nodiscard]] GraphPassReplay Prepare(const char *name, const rhi::RasterPassDescription *raster, bool enabled,
                                          const HasDraws &hasDraws) const
    {
        const bool record = enabled && HasCommands() && (!drawCondition || drawCondition()) && hasDraws();
        return PrepareGraphPassReplay(name, raster, enabled, record);
    }

    void Record(const rhi::CommandEncoder &encoder, const char *name, void *adapter = nullptr,
                rhi::TransferCommandEncoder transfer = {},
                const rhi::ComputePassContext::DispatchObserver &observe = {},
                const rhi::GraphicsCommandEncoder &graphics = {}) const
    {
        if (const auto *adapted = std::get_if<AdapterCommands>(&commands))
            (*adapted)({encoder, graphics, adapter});
        else if (const auto *compute = std::get_if<rhi::ComputePassExecuteCallback>(&commands))
            rhi::RecordComputePass(encoder, name, *compute, transfer, observe);
        else if (const auto *adaptedCompute = std::get_if<AdapterComputeCommands>(&commands))
            rhi::RecordComputePass(encoder, name,
                                   [&](rhi::ComputePassContext &context) { (*adaptedCompute)(context, adapter); },
                                   transfer, observe);
        else
            std::get<Commands>(commands)(encoder);
    }
};

} // namespace infernux
