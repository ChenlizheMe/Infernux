#pragma once

#include "FullscreenRenderer.h"
#include "RenderGraphDescription.h"

namespace infernux
{

inline rhi::AttachmentLoad GraphColorAttachmentLoad(bool clear, const GraphCommandDesc *command) noexcept
{
    if (clear)
        return rhi::AttachmentLoad::Clear;
    if (!GraphFullscreenReplacesColor(command))
        return rhi::AttachmentLoad::Load;
    return command->fullscreenProgram && command->fullscreenProgram->coversEverySample
               ? rhi::AttachmentLoad::Discard
               : rhi::AttachmentLoad::Clear;
}

/// A declared shader input paired with its graph source before either backend
/// assigns physical image views, buffers or resource dependencies.
struct GraphFullscreenInput
{
    const ShaderResourceLayout *resource;
    const GraphTextureDesc *texture = nullptr;
    const GraphBufferDesc *buffer = nullptr;
    FullscreenBufferLayout bufferLayout{};
    bool history = false;
};

/// Compiled passes outlive a same-topology replacement of the graph's resource
/// values. Retain the logical slot, never an address into that publication.
struct GraphFullscreenBufferSource
{
    uint32_t index;

    [[nodiscard]] const GraphBufferDesc &Resolve(const RenderGraphDescription &graph) const noexcept
    {
        return graph.buffers[index];
    }
};

enum class GraphSampleResolve
{
    None,
    Color,
    Depth,
};

struct GraphFullscreenTextureUse
{
    rhi::PixelFormat sampledFormat;
    uint32_t sourceSamples;
    GraphSampleResolve resolve;
};

[[nodiscard]] GraphFullscreenTextureUse ResolveGraphFullscreenTexture(const GraphFullscreenInput &input,
                                                                        rhi::PixelFormat format,
                                                                        uint32_t frameSamples);

struct GraphFullscreenBindings
{
    FullscreenParameters parameters;
    std::vector<GraphFullscreenInput> inputs;
};

[[nodiscard]] GraphFullscreenBindings PrepareGraphFullscreenBindings(const RenderGraphDescription &graph,
                                                                      const GraphPassDesc &pass,
                                                                      const GraphCommandDesc &command,
                                                                      const FullscreenProgram &program);

[[nodiscard]] FullscreenPipelineKey GraphFullscreenPipelineKey(const GraphPassDesc &pass,
                                                               const GraphCommandDesc &command,
                                                               const MaterialPassPipelineDescriptor &attachments,
                                                               std::shared_ptr<const FullscreenProgram> program);

} // namespace infernux
