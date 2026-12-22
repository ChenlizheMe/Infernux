#include "RenderGraphRegionCopy.h"

#include "shader/BuiltinSceneProgram.h"

namespace infernux
{

void RenderGraphRegionCopier::ClearBindings()
{
    for (auto &[key, renderer] : m_regionRenderers)
        renderer->ClearBindings();
}

bool RenderGraphRegionCopier::CanTransferRegion(rhi::PixelFormat source, rhi::PixelFormat destination,
                                                rhi::SampleCount samples) noexcept
{
    return !rhi::IsDepthFormat(destination) && samples == rhi::SampleCount::One && source == destination;
}

void RenderGraphRegionCopier::PrepareRegionCopy(const Texture &source, const Texture &destination,
                                                rhi::SampleCount samples)
{
    const auto format = destination->GetFormat();
    const auto key = RegionPipelineKey(format, samples);
    if (CanTransferRegion(source->GetFormat(), format, samples) || m_regionRenderers.count(key))
        return;
    m_regionRenderers.emplace(key, std::make_unique<TextureRegionRenderer>(
                                       *m_device, LoadBuiltinTextureRegionProgram(format, samples), format, samples));
}

void RenderGraphRegionCopier::CopyRegion(const rhi::CommandEncoder &encoder, const Texture &source,
                                         const Texture &destination, const rhi::TextureCopyRegion &region,
                                         rhi::SampleCount samples)
{
    if (source == destination)
        return;
    const auto format = destination->GetFormat();
    if (CanTransferRegion(source->GetFormat(), format, samples)) {
        encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
            transfer.CopyTexture(source->GetTexture(), destination->GetTexture(), region);
        });
        return;
    }
    const auto &renderer = m_regionRenderers.at(RegionPipelineKey(format, samples));
    rhi::RasterPassDescription description{};
    description.width = region.destinationX + region.width;
    description.height = region.destinationY + region.height;
    if (rhi::IsDepthFormat(format)) {
        description.depth.view = destination->GetView();
        description.depth.format = format;
    } else {
        description.colorCount = 1;
        description.colors[0].view = destination->GetView();
        description.colors[0].format = format;
    }
    encoder.RasterPass(description, "RegionCopy", [&](const rhi::GraphicsCommandEncoder &commands) {
        commands.SetViewport(static_cast<float>(region.destinationX), static_cast<float>(region.destinationY),
                             static_cast<float>(region.width), static_cast<float>(region.height), 0.0f, 1.0f);
        commands.SetScissor(region.destinationX, region.destinationY, region.width, region.height);
        renderer->Record(commands, source, static_cast<int32_t>(region.sourceX), static_cast<int32_t>(region.sourceY),
                         static_cast<int32_t>(region.destinationX), static_cast<int32_t>(region.destinationY));
    });
}

} // namespace infernux
