#pragma once

#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/host/RendererBackendHost.h>
#include <function/renderer/vk/VulkanGraphBindings.h>

#include <stdexcept>

namespace infernux::test
{

class PreparedVulkanGraph : public vk::VulkanGraphBindings
{
  public:
    explicit PreparedVulkanGraph(RhiRenderGraph &graph) : vk::VulkanGraphBindings(graph.PreparedProgram()), m_graph(&graph) {}

    [[nodiscard]] RhiRenderGraph &CompiledGraph() const noexcept { return *m_graph; }

    bool Compile()
    {
        std::string error;
        return m_graph->CompilePrepared(GetDeviceId(), CompilationOutput(), PrepareCompilation(), error);
    }

  private:
    RhiRenderGraph *m_graph;
};

inline void RecordPreparedGraph(RhiRenderGraph &graph, vk::VulkanGraphBindings &bindings, VkCommandBuffer native,
                                rhi::QueueRole queue = rhi::QueueRole::Graphics)
{
    vk::GraphRecording recording(bindings, {native}, true);
    const auto &encoder = recording.Encoder();
    if (!encoder.IsValid() || queue == rhi::QueueRole::Count)
        throw std::logic_error("Render graph fixture requires compiled bindings and an active command buffer");
    rhi::RenderTextureInitializations images;
    bindings.CollectPersistentImageInitializations(images);
    if (!images.empty()) {
        if (queue != rhi::QueueRole::Graphics)
            throw std::logic_error("Persistent images require a graphics encoder");
        rhi::RecordRenderTextureInitializations(encoder, images);
        rhi::AcceptRenderTextureInitializations(images);
    }
    graph.RecordPreparedOnQueue(recording, queue);
}

} // namespace infernux::test
