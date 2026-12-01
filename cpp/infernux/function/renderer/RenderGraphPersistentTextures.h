#pragma once

#include "RenderGraphIdentity.h"
#include "RenderGraphQueueOwnership.h"
#include "RenderGraphSchedule.h"
#include "rhi/RhiRenderTexture.h"

namespace infernux
{

[[nodiscard]] inline bool SameGraphRenderTextureLayout(const rhi::RenderTextureGeneration &previous,
                                                        const rhi::RenderTextureGeneration &next) noexcept
{
    const auto &a = previous.description;
    const auto &b = next.description;
    return previous.width == next.width && previous.height == next.height && a.colorFormat == b.colorFormat &&
           a.depthFormat == b.depthFormat && a.samples == b.samples && a.sampledDepth == b.sampledDepth &&
           a.storage == b.storage && a.filter == b.filter;
}

struct GraphPersistentTextureImport
{
    std::shared_ptr<const rhi::RenderTextureGeneration> generation;
    GraphTextureAttachment attachment = GraphTextureAttachment::Color;

    [[nodiscard]] static const rhi::TextureResource *ResolveAttachment(const rhi::RenderTextureGeneration &generation,
                                                                      GraphTextureAttachment attachment) noexcept
    {
        switch (attachment) {
        case GraphTextureAttachment::Color:
            return &generation.ColorAttachment();
        case GraphTextureAttachment::Depth:
            return generation.depth.get();
        case GraphTextureAttachment::Resolve:
            return generation.color.get();
        }
        return nullptr;
    }

    [[nodiscard]] const rhi::TextureResource *Image() const noexcept
    {
        return ResolveAttachment(*generation, attachment);
    }

    [[nodiscard]] rhi::SampleCount Samples() const noexcept
    {
        return attachment == GraphTextureAttachment::Resolve ? rhi::SampleCount::One : generation->description.samples;
    }

    [[nodiscard]] GraphResourceState InitialState() const noexcept
    {
        using rhi::Access;
        using rhi::PipelineStage;
        using rhi::TextureLayout;
        GraphResourceState state;
        state.layout = rhi::RenderTextureHandoffLayout(Image()->GetFormat(), Samples(),
                                                       generation->description.sampledDepth);
        switch (state.layout) {
        case TextureLayout::DepthStencilAttachment:
            state.accessMask = Access::DepthRead | Access::DepthWrite;
            state.stages = PipelineStage::EarlyDepth | PipelineStage::LateDepth;
            break;
        case TextureLayout::ColorAttachment:
            state.accessMask = Access::ColorWrite;
            state.stages = PipelineStage::ColorOutput;
            break;
        default:
            state.accessMask = Access::ShaderRead;
            state.stages = rhi::RenderTextureSampleStages;
            break;
        }
        return state;
    }

    [[nodiscard]] bool CanRebind(const GraphPersistentTextureImport &next, rhi::DeviceId device) const noexcept
    {
        const auto *image = next.generation ? next.Image() : nullptr;
        return image && image->IsValid() && image->GetTexture().Device() == device &&
               SameGraphRenderTextureLayout(*generation, *next.generation) &&
               Image()->GetFormat() == image->GetFormat() && Samples() == next.Samples() &&
               InitialState().layout == next.InitialState().layout;
    }
};

/// The graph retains generation ownership and the attachment that each slot
/// represents. Backends bind the image and view for that same slot.
class GraphPersistentTextureImports
{
  public:
    [[nodiscard]] const GraphPersistentTextureImport *Find(uint32_t resource) const noexcept
    {
        return resource < m_slots.size() && m_slots[resource].generation ? &m_slots[resource] : nullptr;
    }

    [[nodiscard]] uint32_t FindResource(const GraphPersistentTextureImport &binding) const noexcept
    {
        const auto *image = binding.Image();
        for (const auto resource : m_boundResources) {
            const auto &slot = m_slots[resource];
            if (slot.generation == binding.generation && slot.Image() == image)
                return resource;
        }
        return GraphResourceHandle::InvalidId;
    }

    void Bind(uint32_t resource, GraphPersistentTextureImport binding)
    {
        if (resource >= m_slots.size())
            m_slots.resize(static_cast<size_t>(resource) + 1);
        if (!m_slots[resource].generation)
            m_boundResources.push_back(resource);
        m_slots[resource] = std::move(binding);
    }

    [[nodiscard]] const std::vector<uint32_t> &BoundResources() const noexcept { return m_boundResources; }

    void CollectInitializations(const std::vector<GraphResourceLifetime> &lifetimes,
                                rhi::RenderTextureInitializations &initializations) const
    {
        for (const auto resource : m_boundResources)
            if (lifetimes[resource].first != UINT32_MAX)
                rhi::CollectRenderTextureInitialization(initializations, m_slots[resource].generation);
    }

    void Clear() noexcept
    {
        m_slots.clear();
        m_boundResources.clear();
    }

  private:
    std::vector<GraphPersistentTextureImport> m_slots;
    std::vector<uint32_t> m_boundResources;
};

} // namespace infernux
