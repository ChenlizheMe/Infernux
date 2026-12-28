#pragma once

#include "RhiDevice.h"
#include "RhiResourceIndex.h"
#include "RhiSubmission.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace infernux::rhi
{

/// Render graph attachments span the complete image, including array layers.
[[nodiscard]] inline TextureViewDesc WholeTexture2DView(const TextureDesc &desc, TextureAspect aspect) noexcept
{
    TextureViewDesc view;
    view.dimension = desc.depthOrLayers == 1 ? TextureViewDimension::Texture2D : TextureViewDimension::Texture2DArray;
    view.format = desc.format;
    view.aspect = aspect;
    view.mipCount = desc.mipLevels;
    view.layerCount = desc.depthOrLayers;
    return view;
}

template <typename CreateImage>
[[nodiscard]] TextureAllocation CreateTextureWithView(Device &device, const TextureDesc &desc, TextureViewDesc &view,
                                                      const CreateImage &createImage)
{
    view.texture = createImage(desc);
    if (!view.texture.IsValid())
        return {};
    const auto handle = device.CreateTextureView(view);
    if (!handle.IsValid()) {
        device.Release(view.texture);
        view.texture = {};
        return {};
    }
    return {view.texture, handle};
}

/// Only complete single-mip, single-layer 2D images enter the graph alias planner.
[[nodiscard]] inline std::array<uint64_t, 5> Texture2DAliasClass(const TextureDesc &desc) noexcept
{
    return {static_cast<uint64_t>(desc.format), desc.width, desc.height, static_cast<uint64_t>(desc.samples),
            static_cast<uint64_t>(desc.usage)};
}

class TextureResource final
{
  public:
    TextureResource(Device &device, TextureHandle texture, TextureViewHandle view, SamplerHandle sampler,
                    uint64_t residentBytes, PixelFormat format = PixelFormat::Undefined,
                    TextureViewDesc viewDesc = {}) noexcept
        : m_device(&device), m_lifetime(device.GetLifetime()), m_texture(texture), m_view(view), m_sampler(sampler),
          m_format(format), m_viewDesc(viewDesc), m_residentBytes(residentBytes)
    {
        m_viewDesc.texture = texture;
    }

    /// Adopt a graph attachment whose backend owns the submission retirement policy.
    template <typename Retire>
    [[nodiscard]] static std::shared_ptr<TextureResource> AdoptAttachment(Device &device, TextureAllocation allocation,
                                                                          uint64_t residentBytes,
                                                                          TextureViewDesc viewDesc, Retire retire)
    {
        auto release = [retire](TextureResource *resource) {
            const std::unique_ptr<TextureResource> owned(resource);
            resource->m_device = nullptr;
            const TextureAllocation storage{resource->m_texture, resource->m_view};
            if (const auto &lifetime = resource->m_lifetime) {
                std::shared_lock lock(lifetime->gate);
                if (lifetime->alive.load(std::memory_order_acquire))
                    retire(storage);
            } else {
                retire(storage);
            }
        };
        auto *resource = new TextureResource(device, allocation.texture, allocation.view, {}, residentBytes,
                                             viewDesc.format, viewDesc);
        return {resource, std::move(release)};
    }

    ~TextureResource()
    {
        Reset();
    }

    TextureResource(const TextureResource &) = delete;
    TextureResource &operator=(const TextureResource &) = delete;
    TextureResource(TextureResource &&) = delete;
    TextureResource &operator=(TextureResource &&) = delete;

    [[nodiscard]] bool IsValid() const noexcept
    {
        // Attachment-only images (including MSAA/depth) do not own a sampler.
        // A sampled publication separately requires one in TextureGpuView.
        return m_device && (!m_lifetime || m_lifetime->alive.load(std::memory_order_acquire)) && m_texture.IsValid() &&
               m_view.IsValid() && m_residentBytes > 0;
    }
    [[nodiscard]] TextureHandle GetTexture() const noexcept
    {
        return m_texture;
    }
    [[nodiscard]] TextureViewHandle GetView() const noexcept
    {
        return m_view;
    }
    [[nodiscard]] PixelFormat GetFormat() const noexcept
    {
        return m_format;
    }
    [[nodiscard]] SamplerHandle GetSampler() const noexcept
    {
        return m_sampler;
    }
    [[nodiscard]] const TextureViewDesc &GetViewDesc() const noexcept
    {
        return m_viewDesc;
    }
    [[nodiscard]] uint64_t GetResidentBytes() const noexcept
    {
        return m_residentBytes;
    }
    /// Set by the uploader before the image allocation is published.
    void SetUploadSubmission(SubmissionTicket submission) noexcept
    {
        m_uploadSubmission = submission;
    }
    [[nodiscard]] SubmissionTicket GetUploadSubmission() const noexcept
    {
        return m_uploadSubmission;
    }

  private:
    void Reset() noexcept
    {
        if (!m_device)
            return;
        if (m_lifetime) {
            std::shared_lock lock(m_lifetime->gate);
            if (m_lifetime->alive.load(std::memory_order_acquire)) {
                m_device->Release(m_sampler);
                m_device->Release(m_view);
                m_device->Release(m_texture);
            }
        } else {
            m_device->Release(m_sampler);
            m_device->Release(m_view);
            m_device->Release(m_texture);
        }
        m_device = nullptr;
        m_lifetime.reset();
        m_texture = {};
        m_view = {};
        m_format = PixelFormat::Undefined;
        m_viewDesc = {};
        m_sampler = {};
        m_residentBytes = 0;
    }

    Device *m_device = nullptr;
    std::shared_ptr<DeviceLifetime> m_lifetime;
    TextureHandle m_texture;
    TextureViewHandle m_view;
    SamplerHandle m_sampler;
    PixelFormat m_format = PixelFormat::Undefined;
    TextureViewDesc m_viewDesc{};
    uint64_t m_residentBytes = 0;
    SubmissionTicket m_uploadSubmission;
};

/// Immutable revisioned publication of one resident GPU texture. Consumers
/// retain this object rather than caching independent handles and querying the
/// asset registry again for a revision. Replacing a texture publishes a new
/// object; the previous resource remains alive until every consumer releases
/// its publication.
class TextureGpuView final
{
  public:
    TextureGpuView(std::string sourceId, uint64_t revision, std::shared_ptr<TextureResource> resource)
        : m_sourceId(std::move(sourceId)), m_revision(revision),
          m_texture(resource ? resource->GetTexture() : TextureHandle{}),
          m_view(resource ? resource->GetView() : TextureViewHandle{}),
          m_sampler(resource ? resource->GetSampler() : SamplerHandle{}),
          m_format(resource ? resource->GetFormat() : PixelFormat::Undefined),
          m_viewDesc(resource ? resource->GetViewDesc() : TextureViewDesc{}),
          m_residentBytes(resource ? resource->GetResidentBytes() : 0),
          m_uploadSubmission(resource ? resource->GetUploadSubmission() : SubmissionTicket{}),
          m_owner(std::move(resource))
    {
    }

    TextureGpuView(std::string sourceId, uint64_t revision, TextureHandle texture, TextureViewHandle view,
                   SamplerHandle sampler, uint64_t residentBytes, std::shared_ptr<const void> owner,
                   PixelFormat format = PixelFormat::Undefined, TextureViewDesc viewDesc = {},
                   SubmissionTicket upload = {})
        : m_sourceId(std::move(sourceId)), m_revision(revision), m_texture(texture), m_view(view), m_sampler(sampler),
          m_format(format), m_viewDesc(viewDesc), m_residentBytes(residentBytes), m_uploadSubmission(upload),
          m_owner(std::move(owner))
    {
        m_viewDesc.texture = texture;
    }

    [[nodiscard]] bool IsValid() const noexcept
    {
        return !m_sourceId.empty() && m_revision != 0 && m_view.IsValid() && m_sampler.IsValid() && m_owner;
    }
    [[nodiscard]] const std::string &GetSourceId() const noexcept
    {
        return m_sourceId;
    }
    [[nodiscard]] uint64_t GetRevision() const noexcept
    {
        return m_revision;
    }
    [[nodiscard]] TextureHandle GetTexture() const noexcept
    {
        return m_texture;
    }
    [[nodiscard]] TextureViewHandle GetView() const noexcept
    {
        return m_view;
    }
    [[nodiscard]] PixelFormat GetFormat() const noexcept
    {
        return m_format;
    }
    [[nodiscard]] SamplerHandle GetSampler() const noexcept
    {
        return m_sampler;
    }
    [[nodiscard]] const TextureViewDesc &GetViewDesc() const noexcept
    {
        return m_viewDesc;
    }
    [[nodiscard]] uint64_t GetResidentBytes() const noexcept
    {
        return m_residentBytes;
    }
    [[nodiscard]] const std::shared_ptr<const void> &GetOwner() const noexcept
    {
        return m_owner;
    }
    [[nodiscard]] SubmissionTicket GetUploadSubmission() const noexcept
    {
        return m_uploadSubmission;
    }

    /// Auxiliary device-global residency metadata for this immutable GPU
    /// publication. The texture handles and revision remain immutable; the
    /// backend may assign this slot after the view is published.
    [[nodiscard]] ResourceIndex GetBindlessResourceIndex(uint64_t tableEpoch) const noexcept
    {
        if (tableEpoch == 0)
            return {};
        std::lock_guard lock(m_bindlessMutex);
        return m_bindlessTableEpoch == tableEpoch ? m_bindlessIndex : ResourceIndex{};
    }

    /// Publish the current table slot. Repeating the same assignment is
    /// harmless. A different slot is allowed when a new device/table is being
    /// brought up; the immutable handles still belong to this view, while the
    /// index is only device-local residency metadata.
    bool SetBindlessResourceIndex(uint64_t tableEpoch, ResourceIndex resource) const noexcept
    {
        if (tableEpoch == 0 || !resource.IsValid())
            return false;
        std::lock_guard lock(m_bindlessMutex);
        m_bindlessTableEpoch = tableEpoch;
        m_bindlessIndex = resource;
        return true;
    }

  private:
    std::string m_sourceId;
    uint64_t m_revision = 0;
    TextureHandle m_texture;
    TextureViewHandle m_view;
    SamplerHandle m_sampler;
    PixelFormat m_format = PixelFormat::Undefined;
    TextureViewDesc m_viewDesc{};
    uint64_t m_residentBytes = 0;
    SubmissionTicket m_uploadSubmission;
    std::shared_ptr<const void> m_owner;
    mutable std::mutex m_bindlessMutex;
    mutable uint64_t m_bindlessTableEpoch = 0;
    mutable ResourceIndex m_bindlessIndex{};
};

/// A material sampler override retains the same image publication. It never
/// duplicates or reuploads the texture, and retires its sampler with consumers.
[[nodiscard]] inline std::shared_ptr<const TextureGpuView>
WithTextureSampler(Device &device, std::shared_ptr<const TextureGpuView> source, const SamplerDesc &desc)
{
    struct Owner
    {
        Device &device;
        std::shared_ptr<DeviceLifetime> lifetime;
        std::shared_ptr<const TextureGpuView> source;
        SamplerHandle sampler;

        Owner(Device &ownerDevice, std::shared_ptr<const TextureGpuView> ownerSource)
            : device(ownerDevice), lifetime(ownerDevice.GetLifetime()), source(std::move(ownerSource))
        {
        }
        ~Owner()
        {
            if (lifetime) {
                std::shared_lock lock(lifetime->gate);
                if (lifetime->alive.load(std::memory_order_acquire))
                    device.Release(sampler);
            } else {
                device.Release(sampler);
            }
        }
    };
    auto owner = std::make_shared<Owner>(device, source);
    owner->sampler = device.CreateSampler(desc);
    if (!owner->sampler.IsValid())
        return {};
    const auto sampler = owner->sampler;
    return std::make_shared<const TextureGpuView>(source->GetSourceId(), source->GetRevision(), source->GetTexture(),
                                                  source->GetView(), sampler, source->GetResidentBytes(),
                                                  std::move(owner), source->GetFormat(), source->GetViewDesc(),
                                                  source->GetUploadSubmission());
}

/// Stable indirection owned by the residency cache and consumers. Asset reload
/// publishes a complete TextureGpuView atomically; readers never query an
/// unrelated version source and never observe handles from different revisions.
class TextureGpuViewSlot final
{
  public:
    explicit TextureGpuViewSlot(std::string key) : m_key(std::move(key))
    {
    }

    [[nodiscard]] const std::string &GetKey() const noexcept
    {
        return m_key;
    }

    [[nodiscard]] std::shared_ptr<const TextureGpuView> Acquire() const noexcept
    {
        std::lock_guard lock(m_publicationMutex);
        return m_current;
    }

    /// A descriptor already pins its view. Compare identity without taking
    /// ownership again, even when a reload reuses the same asset revision.
    [[nodiscard]] bool IsCurrent(const std::shared_ptr<const TextureGpuView> &view) const noexcept
    {
        return m_identity.load(std::memory_order_acquire) == view.get();
    }

    void RequestRevision(uint64_t revision) noexcept
    {
        uint64_t current = m_requestedRevision.load(std::memory_order_relaxed);
        while (current < revision && !m_requestedRevision.compare_exchange_weak(
                                         current, revision, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    [[nodiscard]] uint64_t GetRequestedRevision() const noexcept
    {
        return m_requestedRevision.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool NeedsRefresh() const noexcept
    {
        const uint64_t requested = GetRequestedRevision();
        if (requested == 0)
            return false;
        std::lock_guard lock(m_publicationMutex);
        return !m_current || m_current->GetRevision() < requested;
    }

    [[nodiscard]] bool TryPublish(std::shared_ptr<const TextureGpuView> next,
                                  std::shared_ptr<const TextureGpuView> *previous = nullptr)
    {
        if (!next || !next->IsValid())
            return false;
        RequestRevision(next->GetRevision());
        {
            std::lock_guard lock(m_publicationMutex);
            if (m_current && next->GetRevision() < m_current->GetRevision())
                return false;
            m_current.swap(next);
            m_identity.store(m_current.get(), std::memory_order_release);
        }
        // Release the displaced view (and potentially its device resources)
        // only after dropping the slot lock.
        if (previous)
            *previous = std::move(next);
        return true;
    }

  private:
    std::string m_key;
    mutable std::mutex m_publicationMutex;
    std::shared_ptr<const TextureGpuView> m_current;
    std::atomic<const TextureGpuView *> m_identity{nullptr}; // Comparison only. Acquire pins the object.
    std::atomic<uint64_t> m_requestedRevision{0};
};

} // namespace infernux::rhi
