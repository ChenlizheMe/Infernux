#pragma once

#include "RenderGraphQueueOwnership.h"
#include "rhi/RhiTexture.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernux
{

struct SampledTransientTexture
{
    rhi::TextureViewHandle view;
    rhi::SamplerHandle sampler;
    rhi::PixelFormat format;
    rhi::SampleCount samples;
    rhi::TextureUsageFlags usage;
    std::array<uint32_t, 3> extent;
    std::shared_ptr<const rhi::TextureResource> owner;
};

struct GraphTransientImage
{
    rhi::TextureDesc description;
    std::shared_ptr<const rhi::TextureResource> texture;
    std::shared_ptr<const SampledTransientTexture> sampled;

    [[nodiscard]] std::shared_ptr<const SampledTransientTexture> Sample(rhi::Device &device, const std::string &name)
    {
        if (sampled)
            return sampled;
        auto view = texture->GetView();
        const auto format = description.format;
        const bool separateDepthView = texture->GetViewDesc().aspect == rhi::TextureAspect::DepthStencil;
        if (separateDepthView) {
            rhi::TextureViewDesc depth;
            depth.texture = texture->GetTexture();
            depth.format = format;
            depth.aspect = rhi::TextureAspect::Depth;
            depth.usage = rhi::TextureUsageFlags::Sampled;
            view = device.CreateTextureView(depth);
            if (!view.IsValid())
                throw std::runtime_error("Could not create a sampled depth view for '" + name + "'");
        }

        rhi::SamplerDesc sampling;
        sampling.addressU = sampling.addressV = sampling.addressW = rhi::AddressMode::ClampToEdge;
        if (rhi::IsDepthFormat(format) ||
            !device.GetCapabilities().CheckFormat(format, rhi::FormatFeature::FilterLinear).IsSupported())
            sampling.minFilter = sampling.magFilter = sampling.mipFilter = rhi::FilterMode::Nearest;
        const auto sampler = device.CreateSampler(sampling);
        if (!sampler.IsValid()) {
            if (separateDepthView)
                device.Release(view);
            throw std::runtime_error("Could not create a graph sampler for '" + name + "'");
        }

        const auto release = [&device, lifetime = device.GetLifetime(),
                              separateDepthView](const SampledTransientTexture *publication) {
            const std::unique_ptr<const SampledTransientTexture> owned(publication);
            const auto releaseHandles = [&] {
                device.Release(publication->sampler);
                if (separateDepthView)
                    device.Release(publication->view);
            };
            if (lifetime) {
                std::shared_lock lock(lifetime->gate);
                if (lifetime->alive.load(std::memory_order_acquire))
                    releaseHandles();
            } else {
                releaseHandles();
            }
            // The publication drops the image owner after releasing the lifetime lock.
        };
        const auto usage = separateDepthView ? rhi::TextureUsageFlags::Sampled : description.usage;
        sampled = {
            new SampledTransientTexture{
                view, sampler, format, description.samples, usage, {description.width, description.height, 1}, texture},
            release};
        return sampled;
    }
};

/// One physical image per allocation owner, regardless of logical aliases.
/// Generations may hand off storage only within the same graphics lane.
class GraphTransientImages
{
  public:
    void Bind(uint32_t owner, GraphTransientImage image)
    {
        if (m_live.size() <= owner)
            m_live.resize(static_cast<size_t>(owner) + 1);
        m_live[owner] = std::move(image);
    }

    [[nodiscard]] const GraphTransientImage *Find(uint32_t owner) const noexcept
    {
        return owner < m_live.size() && m_live[owner].texture ? &m_live[owner] : nullptr;
    }
    [[nodiscard]] GraphTransientImage *Find(uint32_t owner) noexcept
    {
        return const_cast<GraphTransientImage *>(static_cast<const GraphTransientImages &>(*this).Find(owner));
    }

    void RetainGraphics(const std::vector<GraphResourceState> &states, uint32_t graphicsLane)
    {
        if (graphicsLane == UINT32_MAX)
            return;
        for (size_t owner = 0; owner < m_live.size(); ++owner) {
            auto &image = m_live[owner];
            const auto lastLane = owner < states.size() ? states[owner].nativeQueueLane : UINT32_MAX;
            if (image.texture && (lastLane == UINT32_MAX || lastLane == graphicsLane))
                m_reusable.push_back({std::move(image), graphicsLane});
        }
    }

    [[nodiscard]] bool Claim(uint32_t owner, const rhi::TextureDesc &description, uint32_t lane)
    {
        const auto storageClass = rhi::Texture2DAliasClass(description);
        const auto match = std::find_if(m_reusable.begin(), m_reusable.end(), [&](const Reusable &entry) {
            const auto &previous = entry.image.description;
            return entry.lane == lane && previous.dimension == description.dimension &&
                   previous.mipLevels == description.mipLevels && previous.depthOrLayers == description.depthOrLayers &&
                   previous.cubeCompatible == description.cubeCompatible &&
                   previous.mutableFormat == description.mutableFormat &&
                   rhi::Texture2DAliasClass(previous) == storageClass;
        });
        if (match == m_reusable.end())
            return false;
        Bind(owner, std::move(match->image));
        if (match != m_reusable.end() - 1)
            *match = std::move(m_reusable.back());
        m_reusable.pop_back();
        return true;
    }

    void TakeReusableFrom(GraphTransientImages &previous) noexcept
    {
        m_reusable.swap(previous.m_reusable);
    }
    void ClearLive() noexcept
    {
        m_live.clear();
    }
    void ClearReusable() noexcept
    {
        m_reusable.clear();
    }
    [[nodiscard]] bool HasReusable() const noexcept
    {
        return !m_reusable.empty();
    }

    [[nodiscard]] size_t LiveCount() const noexcept
    {
        return std::count_if(m_live.begin(), m_live.end(), [](const auto &image) { return image.texture != nullptr; });
    }
    [[nodiscard]] size_t Count() const noexcept
    {
        return LiveCount() + m_reusable.size();
    }

    [[nodiscard]] uint64_t ResidentBytes() const noexcept
    {
        uint64_t bytes = 0;
        for (const auto &image : m_live)
            if (image.texture)
                bytes += image.texture->GetResidentBytes();
        for (const auto &entry : m_reusable)
            bytes += entry.image.texture->GetResidentBytes();
        return bytes;
    }

  private:
    struct Reusable
    {
        GraphTransientImage image;
        uint32_t lane;
    };
    std::vector<GraphTransientImage> m_live;
    std::vector<Reusable> m_reusable;
};

} // namespace infernux
