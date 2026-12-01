#include "RenderGraphTransfer.h"
#include "RhiRenderGraphProgram.h"

namespace infernux
{

GraphResourceHandle DeclareGraphTransfer(RhiRenderGraphProgram &program, uint32_t passId,
                                          const GraphTransferPlan &transfer, GraphResourceHandle source,
                                          GraphResourceHandle destination, GraphTransferEncoding encoding)
{
    using Usage = GraphResourceUsage;
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    auto &versions = program.ResourceVersions();
    if (!versions.Owns(source) || !versions.Owns(destination) || versions.Latest(destination.id) != destination)
        throw std::invalid_argument("Graph transfer requires valid source and current destination versions");

    auto &pass = program.Declarations()[passId];
    pass.queue = static_cast<uint8_t>(rhi::QueueRole::Graphics);
    const auto output = versions.Advance(destination);
    auto &previous = pass.reads.emplace_back(destination, Usage::Read | Usage::VersionDependency);
    previous.retainProducer = !transfer.overwritesDestination || program.Resource(destination.id).graphLocalBuffer;
    const auto write = Usage::Write | (transfer.overwritesDestination ? Usage::Discard : Usage::None);
    if (encoding == GraphTransferEncoding::RasterRegion) {
        const bool depth = rhi::IsDepthFormat(program.Resource(destination.id).texture.format);
        pass.reads.emplace_back(source, Usage::Read | Usage::ShaderRead | (depth ? Usage::DepthRead : Usage::None),
                                PipelineStage::FragmentShader, Access::ShaderRead,
                                depth ? TextureLayout::DepthStencilReadOnly : TextureLayout::ShaderReadOnly);
        pass.writes.emplace_back(
            output, write | (depth ? Usage::DepthOutput : Usage::ColorOutput),
            depth ? PipelineStage::EarlyDepth | PipelineStage::LateDepth : PipelineStage::ColorOutput,
            depth ? Access::DepthRead | Access::DepthWrite : Access::ColorRead | Access::ColorWrite,
            depth ? TextureLayout::DepthStencilAttachment : TextureLayout::ColorAttachment);
    } else {
        pass.reads.emplace_back(source, Usage::Read | Usage::Transfer, PipelineStage::Transfer, Access::TransferRead,
                                transfer.ReadsTexture() ? TextureLayout::TransferSource : TextureLayout::Undefined);
        pass.writes.emplace_back(output, write | Usage::Transfer, PipelineStage::Transfer, Access::TransferWrite,
                                 transfer.WritesTexture() ? TextureLayout::TransferDestination
                                                          : TextureLayout::Undefined);
    }
    return output;
}

std::function<void(const rhi::CommandEncoder &)>
MakeGraphTransferCommands(GraphTransferPlan transfer, GraphResourceHandle source, GraphResourceHandle destination,
                          ResolveGraphTransferResource resolve, std::function<rhi::TextureCopyRegion()> currentRegion)
{
    return [transfer = std::move(transfer), source, destination,
            resolve = std::move(resolve), currentRegion = std::move(currentRegion)](const rhi::CommandEncoder &encoder) {
        const auto from = resolve(source, transfer.ReadsTexture());
        const auto to = resolve(destination, transfer.WritesTexture());
        encoder.Transfer([&](const rhi::TransferCommandEncoder &commands) {
            if (currentRegion) {
                commands.CopyTexture(std::get<rhi::TextureHandle>(from), std::get<rhi::TextureHandle>(to),
                                     currentRegion());
                return;
            }
            if (!transfer.Record(commands, from, to))
                throw std::runtime_error("Graph copy failed: " + transfer.source + " -> " + transfer.destination);
        });
    };
}

} // namespace infernux
