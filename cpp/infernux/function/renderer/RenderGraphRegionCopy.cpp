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

void RenderGraphRegionCopier::PrepareViewportCopies(
    const rhi::CameraViewportTarget &viewport,
    const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget, const Texture &finalColor)
{
    const auto &output = viewport.Output();
    if (!output)
        return;
    PrepareRegionCopy(finalColor, output->color, rhi::SampleCount::One);
    if (!viewport.IsPartial())
        return;
    if (output->multisampleColor)
        PrepareRegionCopy(cameraTarget->multisampleColor, output->multisampleColor, output->description.samples);
    if (output->depth)
        PrepareRegionCopy(cameraTarget->depth, output->depth, output->description.samples);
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

void RenderGraphRegionCopier::CopyRegion(const rhi::CommandEncoder &encoder, const Texture &source,
                                         const Texture &destination, uint32_t sourceX, uint32_t sourceY,
                                         uint32_t destinationX, uint32_t destinationY, uint32_t copyWidth,
                                         uint32_t copyHeight, rhi::SampleCount samples)
{
    rhi::TextureCopyRegion region{rhi::TextureBufferCopyRegion::AspectFor(destination->GetFormat()),
                                  0,
                                  0,
                                  0,
                                  0,
                                  copyWidth,
                                  copyHeight};
    region.sourceX = sourceX;
    region.sourceY = sourceY;
    region.destinationX = destinationX;
    region.destinationY = destinationY;
    CopyRegion(encoder, source, destination, region, samples);
}

void RenderGraphRegionCopier::RestoreViewport(const rhi::CommandEncoder &encoder,
                                              const rhi::CameraViewportTarget &viewport,
                                              const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget,
                                              const std::optional<GraphPassDesc> &cameraClear, uint32_t width,
                                              uint32_t height)
{
    if (!viewport.IsPartial())
        return;
    const auto &destination = *cameraTarget;
    const auto &source = *viewport.Output();
    if (!cameraClear || !cameraClear->clearColor) {
        CopyRegion(encoder, Texture(viewport.Output(), &source.ColorAttachment()),
                   Texture(cameraTarget, &destination.ColorAttachment()), viewport.X(), viewport.Y(), 0, 0, width,
                   height, destination.description.samples);
    }
    if ((!cameraClear || !cameraClear->clearDepth) && destination.depth) {
        CopyRegion(encoder, source.depth, destination.depth, viewport.X(), viewport.Y(), 0, 0, width, height,
                   destination.description.samples);
    }
}

void RenderGraphRegionCopier::PublishOutput(const rhi::CommandEncoder &encoder,
                                            const rhi::CameraViewportTarget &viewport,
                                            const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget,
                                            const Texture &finalColor, uint32_t width, uint32_t height)
{
    const auto &output = viewport.Output();
    if (!output)
        return;
    CopyRegion(encoder, finalColor, output->color, 0, 0, viewport.X(), viewport.Y(), width, height,
               rhi::SampleCount::One);
    if (!viewport.IsPartial())
        return;
    if (output->multisampleColor) {
        CopyRegion(encoder, cameraTarget->multisampleColor, output->multisampleColor, 0, 0, viewport.X(), viewport.Y(),
                   width, height, output->description.samples);
    }
    if (output->depth) {
        CopyRegion(encoder, cameraTarget->depth, output->depth, 0, 0, viewport.X(), viewport.Y(), width, height,
                   output->description.samples);
    }
}

} // namespace infernux
