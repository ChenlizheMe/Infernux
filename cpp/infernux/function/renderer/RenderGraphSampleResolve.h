#pragma once

#include "RhiRenderGraphProgram.h"
#include "SceneDepthResolver.h"

#include <unordered_map>

namespace infernux
{

enum class GraphResolveEncoding
{
    ColorAttachment,
    ColorTransfer,
    DepthCompute,
};

[[nodiscard]] constexpr GraphPassType ResolvePassType(GraphResolveEncoding encoding) noexcept
{
    switch (encoding) {
    case GraphResolveEncoding::ColorAttachment:
        return GraphPassType::Raster;
    case GraphResolveEncoding::ColorTransfer:
        return GraphPassType::Copy;
    case GraphResolveEncoding::DepthCompute:
        return GraphPassType::Compute;
    }
    std::terminate();
}

struct GraphSampleResolveImage
{
    rhi::TextureHandle texture;
    rhi::TextureViewHandle view;
};

struct GraphResolvedSample
{
    GraphRasterTarget output;
    uint32_t pass = UINT32_MAX;
};

/// Attach a late color resolve to its producing raster scope when it can write the entire target.
inline std::optional<GraphResolvedSample> FoldGraphColorResolve(RhiRenderGraphProgram &program, uint32_t producer,
                                                                GraphRasterTarget source, GraphRasterTarget target)
{
    const auto *raster = program.FindRasterDeclaration(producer);
    if (!raster || raster->colors.size() != 1 || raster->colors.front().resource != source.resource ||
        raster->resolveOutput.resource.IsValid() || source.resource.id == target.resource.id ||
        raster->colors.front().extent != target.extent ||
        std::pair{raster->description.width, raster->description.height} != target.extent)
        return {};

    const auto &input = program.Resource(source.resource.id).texture;
    const auto &output = program.Resource(target.resource.id).texture;
    if (input.samples == rhi::SampleCount::One || output.samples != rhi::SampleCount::One ||
        input.format != output.format || input.width != output.width || input.height != output.height)
        return {};

    // Moving the resolve earlier must preserve every prior observation of its destination.
    const auto &passes = program.Declarations();
    const auto usesTarget = [&](const auto &access) { return access.resource.id == target.resource.id; };
    if (std::any_of(passes.begin() + producer, passes.end(), [&](const auto &pass) {
            return std::any_of(pass.reads.begin(), pass.reads.end(), usesTarget) ||
                   std::any_of(pass.writes.begin(), pass.writes.end(), usesTarget);
        }))
        return {};

    const auto previous = target.resource;
    target.resource = program.ResourceVersions().Advance(previous);
    program.DeclareRasterAttachmentWrite(producer, previous, target.resource, GraphRasterAccess::Resolve);
    program.DeclareRasterPass(producer).resolveOutput = target;
    return GraphResolvedSample{target, producer};
}

/// One sampled image per source binding. A new input version advances the
/// output version so the scheduler orders reads before storage is overwritten.
class GraphSampleResolves
{
  public:
    template <typename Declare>
    GraphResolvedSample Get(uint32_t binding, GraphResourceHandle source, GraphRasterTarget target,
                            const Declare &declare)
    {
        auto &entry = m_entries[binding];
        if (entry.source == source && entry.sample.output.resource.IsValid() &&
            (!target.resource.IsValid() || target.resource == entry.sample.output.resource))
            return entry.sample;
        if (!target.resource.IsValid())
            target = entry.sample.output;
        entry = {source, declare(target)};
        return entry.sample;
    }

  private:
    struct Entry
    {
        GraphResourceHandle source;
        GraphResolvedSample sample;
    };
    std::unordered_map<uint32_t, Entry> m_entries;
};

/// Build the same versioned resolve and borrowed RHI commands for both scene
/// paths. The adapter supplies storage and selects transfer or attachment resolve.
template <typename ResolveImage>
GraphResolvedSample DeclareGraphSampleResolve(RhiRenderGraphProgram &program, uint32_t pass,
                                              GraphResolveEncoding encoding, GraphRasterTarget source,
                                              GraphRasterTarget target, uint32_t samples,
                                              SceneDepthResolver &depthResolver, ResolveImage resolveImage)
{
    const auto previous = target.resource;
    target.resource = program.ResourceVersions().Advance(previous);
    auto &node = program.Declarations()[pass];
    auto &work = program.PassWork(pass);
    using Access = rhi::Access;
    using Stage = rhi::PipelineStage;
    using Layout = rhi::TextureLayout;
    using Usage = GraphResourceUsage;
    const auto [width, height] = source.extent;
    switch (encoding) {
    case GraphResolveEncoding::DepthCompute:
        program.Pass(pass).sceneDepthResolve = true;
        node.reads.push_back(DescribeGraphSampledRead(source.resource, true, Stage::ComputeShader));
        node.writes.emplace_back(target.resource, Usage::Write | Usage::Storage | Usage::Discard, Stage::ComputeShader,
                                 Access::ShaderWrite, Layout::General);
        work.commands = rhi::ComputePassExecuteCallback([=, &depthResolver](rhi::ComputePassContext &context) {
            depthResolver.Record(context.GetComputeCommandEncoder(), resolveImage(source.resource, false).view,
                                 resolveImage(target.resource, true).view, width, height, samples);
        });
        break;
    case GraphResolveEncoding::ColorTransfer:
        node.reads.emplace_back(source.resource, Usage::Read | Usage::Transfer, Stage::Transfer, Access::TransferRead,
                                Layout::TransferSource);
        node.writes.emplace_back(target.resource, Usage::Write | Usage::Transfer | Usage::Discard, Stage::Transfer,
                                 Access::TransferWrite, Layout::TransferDestination);
        work.commands = GraphPassWork::Commands([=](const rhi::CommandEncoder &encoder) {
            encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
                transfer.ResolveTexture(resolveImage(source.resource, false).texture,
                                        resolveImage(target.resource, true).texture,
                                        {rhi::TextureAspect::Color, 0, 0, 0, 0, width, height, 1});
            });
        });
        break;
    case GraphResolveEncoding::ColorAttachment: {
        node.reads.emplace_back(source.resource, Usage::Read | Usage::ColorOutput, Stage::ColorOutput,
                                Access::ColorRead, Layout::ColorAttachment);
        program.DeclareRasterAttachmentWrite(pass, previous, target.resource, GraphRasterAccess::Resolve);
        auto &raster = program.DeclareRasterPass(pass);
        raster.description.width = width;
        raster.description.height = height;
        raster.description.colors[0].load = rhi::AttachmentLoad::Load;
        raster.colors.push_back(source);
        raster.resolveOutput = target;
        break;
    }
    }
    return {target, pass};
}

} // namespace infernux
