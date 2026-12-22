/**
 * @file RenderGraphCompile.cpp
 * @brief Vulkan resource and queue bindings for the shared RHI graph compiler.
 */

#include "VkDeviceContext.h"
#include "VulkanGraphBindings.h"

namespace infernux
{
namespace vk
{

GraphQueueResourceBinding VulkanGraphBindings::ResolveQueueResourceBinding(uint32_t id) const
{
    const auto &resource = m_resourceBindings[id];
    const auto &declaration = m_program->Resource(id);
    const auto &texture = declaration.texture;
    const uint32_t layers = texture.dimension == rhi::TextureDimension::Texture3D ? 1 : texture.depthOrLayers;
    return {resource.rhiBuffer,
            declaration.buffer.byteSize,
            resource.rhiTexture,
            declaration.aspect,
            texture.mipLevels,
            layers,
            declaration.concurrentQueueSharing,
            declaration.imported};
}

GraphPreparedBindings VulkanGraphBindings::PrepareCompilation()
{
    GraphPreparedBindings bindings;
    bindings.rasterAttachmentBindings = m_resourceBindings.size();
    bindings.allocate = [this] { return AllocateResources(); };
    bindings.rasterImage = [this](const GraphRasterTarget &target) {
        const auto id = target.resource.id;
        const auto &resource = m_program->Resource(id);
        const auto &texture = resource.texture;
        const bool owned = !resource.imported && id != m_output.id && id != m_backbuffer.id;
        return GraphRasterImage{id,
                                m_resourceBindings[id].rhiView,
                                texture.format,
                                texture.samples,
                                texture.width,
                                texture.height,
                                owned && resource.transientAttachment,
                                resource.imported ? id : UINT32_MAX};
    };
    bindings.bindRaster = [this](uint32_t pass, const GraphCompiledRasterPass &raster) {
        if (!m_rhiDevice || !m_rhiDevice->SupportsDynamicRendering())
            return false;
        m_rhiDevice->PrepareRasterPass(raster.description, m_passBindings[pass].rasterPass);
        return true;
    };
    bindings.storage = [this](uint32_t binding) {
        if (binding >= m_resourceBindings.size())
            return UINT32_MAX;
        const auto resource = ResourceStateIndex(binding);
        return m_program->Resource(resource).type == ResourceType::RendererList ? UINT32_MAX : resource;
    };
    if (m_context)
        bindings.supportsStages = [this](uint32_t family, rhi::PipelineStage stages) {
            return m_context->SupportsQueueStages(family, stages);
        };

    return bindings;
}

} // namespace vk
} // namespace infernux
