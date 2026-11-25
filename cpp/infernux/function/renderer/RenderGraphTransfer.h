#pragma once

#include "RenderGraphDescription.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiCommand.h"

#include <algorithm>
#include <stdexcept>
#include <variant>

namespace infernux
{

inline rhi::BufferCopyRegion GraphBufferCopyRegion(const GraphCommandDesc &command, const GraphBufferDesc &from,
                                                   const GraphBufferDesc &to)
{
    return {from.byteOffset, to.byteOffset,
            command.copyBytes ? command.copyBytes : std::min(from.byteSize, to.byteSize)};
}

inline bool GraphCopyOverwritesBuffer(const rhi::BufferCopyRegion &region, const GraphBufferDesc &destination)
{
    // A Work port can be a subrange of a larger shared allocation even at offset zero.
    return destination.workBinding.empty() && region.destinationOffset == 0 && region.byteSize == destination.byteSize;
}

inline rhi::TextureCopyRegion GraphTextureCopyRegion(const GraphTextureDesc &from, const GraphTextureDesc &to,
                                                     const rhi::RenderViewContext &view)
{
    const auto [fromWidth, fromHeight] = from.ResolveExtent(view.width, view.height);
    const auto [toWidth, toHeight] = to.ResolveExtent(view.width, view.height);
    return {rhi::TextureBufferCopyRegion::AspectFor(from.EffectiveFormat(view)),
            0,
            0,
            0,
            0,
            std::min(fromWidth, toWidth),
            std::min(fromHeight, toHeight),
            1};
}

inline bool GraphCopyOverwritesTexture(const rhi::TextureCopyRegion &region, const GraphTextureDesc &destination,
                                       const rhi::RenderViewContext &view)
{
    const auto [width, height] = destination.ResolveExtent(view.width, view.height);
    return region.width == width && region.height == height &&
           !rhi::IsStencilFormat(destination.EffectiveFormat(view));
}

inline rhi::TextureBufferCopyRegion GraphTextureBufferCopyRegion(const GraphCommandDesc &command,
                                                                 const GraphTextureDesc &texture,
                                                                 const GraphBufferDesc &buffer,
                                                                 const rhi::RenderViewContext &view)
{
    const bool toBuffer = command.type == GraphCommandType::CopyTextureToBuffer;
    const auto [width, height] = texture.ResolveExtent(view.width, view.height);
    return {rhi::TextureBufferCopyRegion::AspectFor(texture.EffectiveFormat(view)),
            0,
            0,
            toBuffer ? command.copyWidth : width,
            toBuffer ? command.copyHeight : height,
            buffer.byteOffset + command.copyBufferOffset};
}

inline bool GraphCopyOverwritesBuffer(const rhi::TextureBufferCopyRegion &region, rhi::PixelFormat format,
                                      const GraphBufferDesc &destination)
{
    return destination.workBinding.empty() && region.bufferOffset == 0 &&
           rhi::TextureBufferCopyRegion::ByteSize(format, region.width, region.height) == destination.byteSize;
}

using GraphTransferResource = std::variant<rhi::BufferHandle, rhi::TextureHandle>;

struct GraphTransferPlan
{
    GraphCommandType type;
    std::variant<rhi::BufferCopyRegion, rhi::TextureCopyRegion, rhi::TextureBufferCopyRegion> region;
    bool overwritesDestination;
    rhi::SampleCount textureSamples = rhi::SampleCount::One;

    [[nodiscard]] bool ReadsTexture() const noexcept
    {
        return type == GraphCommandType::CopyTexture || type == GraphCommandType::CopyTextureToBuffer;
    }

    [[nodiscard]] bool WritesTexture() const noexcept
    {
        return type == GraphCommandType::CopyTexture || type == GraphCommandType::CopyBufferToTexture;
    }

    [[nodiscard]] bool Record(const rhi::TransferCommandEncoder &encoder, GraphTransferResource source,
                              GraphTransferResource destination) const
    {
        using rhi::BufferHandle;
        using rhi::TextureHandle;
        switch (type) {
        case GraphCommandType::CopyBuffer:
            encoder.CopyBuffer(std::get<BufferHandle>(source), std::get<BufferHandle>(destination),
                               std::get<rhi::BufferCopyRegion>(region));
            return true;
        case GraphCommandType::CopyTexture:
            encoder.CopyTexture(std::get<TextureHandle>(source), std::get<TextureHandle>(destination),
                                std::get<rhi::TextureCopyRegion>(region));
            return true;
        case GraphCommandType::CopyTextureToBuffer:
            return encoder.CopyTextureToBuffer(std::get<TextureHandle>(source), std::get<BufferHandle>(destination),
                                               std::get<rhi::TextureBufferCopyRegion>(region));
        case GraphCommandType::CopyBufferToTexture:
            return encoder.CopyBufferToTexture(std::get<BufferHandle>(source), std::get<TextureHandle>(destination),
                                               std::get<rhi::TextureBufferCopyRegion>(region));
        default:
            throw std::logic_error("Unexpected command in a graph transfer plan");
        }
    }
};

/// Resolve a validated author's copy once per graph and viewport. The same
/// region drives version dependencies and the encoded operation.
inline GraphTransferPlan PrepareGraphTransfer(const RenderGraphDescription &graph, const GraphCommandDesc &command,
                                              const rhi::RenderViewContext &view)
{
    const auto resource = [](const auto &descriptions, const std::string &name) -> const auto & {
        return *std::find_if(descriptions.begin(), descriptions.end(),
                             [&](const auto &item) { return item.name == name; });
    };
    switch (command.type) {
    case GraphCommandType::CopyBuffer: {
        const auto &from = resource(graph.buffers, command.sourceResource);
        const auto &to = resource(graph.buffers, command.destinationResource);
        const auto region = GraphBufferCopyRegion(command, from, to);
        return {command.type, region, GraphCopyOverwritesBuffer(region, to)};
    }
    case GraphCommandType::CopyTexture: {
        const auto &from = resource(graph.textures, command.sourceResource);
        const auto &to = resource(graph.textures, command.destinationResource);
        const auto region = GraphTextureCopyRegion(from, to, view);
        return {command.type, region, GraphCopyOverwritesTexture(region, to, view),
                static_cast<rhi::SampleCount>(from.EffectiveSamples(static_cast<uint32_t>(view.samples)))};
    }
    case GraphCommandType::CopyTextureToBuffer:
    case GraphCommandType::CopyBufferToTexture: {
        const bool toBuffer = command.type == GraphCommandType::CopyTextureToBuffer;
        const auto &texture = resource(graph.textures, toBuffer ? command.sourceResource : command.destinationResource);
        const auto &buffer = resource(graph.buffers, toBuffer ? command.destinationResource : command.sourceResource);
        const auto region = GraphTextureBufferCopyRegion(command, texture, buffer, view);
        const auto format = texture.EffectiveFormat(view);
        return {command.type, region, toBuffer ? GraphCopyOverwritesBuffer(region, format, buffer)
                                                : !rhi::IsStencilFormat(format)};
    }
    default:
        throw std::logic_error("Unexpected command in a graph copy pass");
    }
}

} // namespace infernux
