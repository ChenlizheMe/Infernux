#pragma once

#include "RenderGraphSchedule.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace infernux
{

struct GraphTextureHandoff
{
    std::string name;
    rhi::TextureLayout layout;
    rhi::PipelineStage shaderStages;
    bool temporal = false;
};

/// Resources handed back to a later view, frame or graph event.
struct GraphResourceHandoffs
{
    std::vector<GraphTextureHandoff> textures;
    std::vector<std::string> buffers;
};

/// A publication consumes the last version and declares its next layout.
inline void DeclareGraphTextureHandoff(GraphSchedulePass &pass, GraphResourceHandle texture,
                                       rhi::TextureLayout layout, rhi::PipelineStage shaderStages,
                                       bool onlyIfUsed = false)
{
    if (!texture.IsValid())
        return;
    using Access = rhi::Access;
    using Layout = rhi::TextureLayout;
    using Stage = rhi::PipelineStage;
    using Usage = GraphResourceUsage;
    switch (layout) {
    case Layout::ShaderReadOnly:
    case Layout::DepthStencilReadOnly:
        pass.reads.push_back(DescribeGraphSampledRead(texture, layout == Layout::DepthStencilReadOnly, shaderStages));
        break;
    case Layout::ColorAttachment:
        pass.reads.emplace_back(texture, Usage::Read, Stage::ColorOutput, Access::ColorRead, layout);
        break;
    case Layout::DepthStencilAttachment:
        pass.reads.emplace_back(texture, Usage::Read, Stage::EarlyDepth | Stage::LateDepth, Access::DepthRead, layout);
        break;
    case Layout::Present:
        pass.reads.emplace_back(texture, Usage::Read | Usage::Present, Stage::Bottom, Access::MemoryRead, layout);
        break;
    default:
        throw std::logic_error("Invalid image layout in a render graph handoff");
    }
    if (onlyIfUsed) {
        // Returning an imported image to its canonical layout is not a consumer.
        auto &read = pass.reads.back();
        read.usage = read.usage | Usage::HandoffIfUsed;
        read.retainProducer = false;
    }
}

inline void DeclareGraphBufferHandoff(GraphSchedulePass &pass, GraphResourceHandle buffer)
{
    pass.reads.push_back(DescribeGraphBufferAccess(buffer, rhi::Access::ShaderRead, rhi::PipelineStage::AllCommands));
}

template <typename ResolveTexture, typename ResolveBuffer>
void DeclareGraphResourceHandoffs(GraphSchedulePass &pass, const GraphResourceHandoffs &handoffs,
                                   const ResolveTexture &texture, const ResolveBuffer &buffer)
{
    for (const auto &handoff : handoffs.textures)
        DeclareGraphTextureHandoff(pass, texture(handoff.name), handoff.layout, handoff.shaderStages, true);
    for (const auto &name : handoffs.buffers)
        DeclareGraphBufferHandoff(pass, buffer(name));
}

} // namespace infernux
