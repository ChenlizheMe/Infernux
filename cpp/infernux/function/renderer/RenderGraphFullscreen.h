#pragma once

#include "FullscreenRenderer.h"
#include "RenderGraphDescription.h"

namespace infernux
{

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

[[nodiscard]] std::vector<GraphFullscreenInput>
PrepareGraphFullscreenInputs(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                             const GraphCommandDesc &command, const FullscreenProgram &program,
                             const FullscreenParameters &parameters);

[[nodiscard]] FullscreenPipelineKey GraphFullscreenPipelineKey(const GraphPassDesc &pass,
                                                               const GraphCommandDesc &command,
                                                               const MaterialPassPipelineDescriptor &attachments,
                                                               std::shared_ptr<const FullscreenProgram> program);

} // namespace infernux
