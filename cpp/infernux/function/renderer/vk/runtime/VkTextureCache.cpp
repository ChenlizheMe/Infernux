/**
 * @file VkTextureCache.cpp
 * @brief Implementation of VkTextureCache — simple GPU texture CRUD.
 */

#include "VkTextureCache.h"
#include "InxError.h"
#include "TextureUploadBuilder.h"
#include "vk/VkResourceManager.h"

#include <function/resources/InxTexture/TextureDecoder.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernux
{

// ============================================================================
// Simple Loaders
// ============================================================================

void VkTextureCache::CreateDefaultWhiteTexture(const std::string &name, vk::VkResourceManager &rm)
{
    CreateSolidColorTexture(name, 255, 255, 255, 255, rm);
    INXLOG_INFO("VkTextureCache: created default white texture: ", name);
}

void VkTextureCache::CreateSolidColorTexture(const std::string &name, uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                             vk::VkResourceManager &rm)
{
    const uint8_t pixel[] = {r, g, b, a};
    const auto cpuData = TextureDecoder::CreateRgba8(pixel, sizeof(pixel), 1, 1, false);
    rhi::SamplerDesc sampler;
    TextureUploadBatch upload(*cpuData, sampler);
    auto ticket = rm.BeginTextureUpload(upload.GetRequest());
    if (!rm.TryPublishTextureUpload(ticket)) {
        rm.DrainBufferUploads();
        if (!rm.TryPublishTextureUpload(ticket))
            throw std::runtime_error("bootstrap RHI texture upload did not complete");
    }
    (void)Insert(name, ticket->GetTexture(), 0, true, {}, 0, 0);
}

// ============================================================================
// Cache Operations
// ============================================================================

std::shared_ptr<rhi::TextureGpuViewSlot> VkTextureCache::Insert(const std::string &key,
                                                                std::shared_ptr<rhi::TextureResource> texture,
                                                                uint64_t lastUsedFrame, bool permanentlyPinned,
                                                                std::string assetGuid, uint64_t runtimeVersion,
                                                                uint64_t contentGeneration)
{
    if (key.empty() || !texture || !texture->IsValid() || texture->GetResidentBytes() == 0)
        throw std::invalid_argument("VkTextureCache requires a valid keyed texture with resident bytes");
    if (assetGuid.empty() != (runtimeVersion == 0))
        throw std::invalid_argument("GPU texture asset identity requires GUID and runtime version together");
    const std::string sourceId = assetGuid.empty() ? key : assetGuid;
    const uint64_t revision = runtimeVersion == 0 ? 1 : runtimeVersion;
    auto publication = std::make_shared<const rhi::TextureGpuView>(sourceId, revision, std::move(texture));
    if (!publication->IsValid())
        throw std::invalid_argument("VkTextureCache failed to create a valid GPU texture publication");
    std::shared_ptr<rhi::TextureGpuViewSlot> slot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        SweepRetiredLeasesLocked();
        auto existing = m_textures.find(key);
        if (existing != m_textures.end() && existing->second.assetGuid != assetGuid) {
            Entry retired = std::move(existing->second);
            m_textures.erase(existing);
            RetireEntryLocked(std::move(retired));
            existing = m_textures.end();
        }
        const uint64_t residentBytes = publication->GetResidentBytes();
        if (residentBytes > std::numeric_limits<uint64_t>::max() - m_residentBytes)
            throw std::overflow_error("GPU texture residency byte counter overflow");
        if (existing != m_textures.end()) {
            slot = existing->second.slot;
            std::shared_ptr<const rhi::TextureGpuView> previous;
            if (!slot->TryPublish(publication, &previous))
                return slot;
            if (!previous)
                throw std::logic_error("GPU texture slot rejected a valid publication");
            RetirePublicationLocked(std::move(previous), existing->second.residentBytes);
            existing->second.residentBytes = residentBytes;
            existing->second.lastUsedFrame = lastUsedFrame;
            existing->second.permanentlyPinned = permanentlyPinned;
            existing->second.runtimeVersion = runtimeVersion;
            existing->second.contentGeneration = contentGeneration;
        } else {
            slot = std::make_shared<rhi::TextureGpuViewSlot>(key);
            std::shared_ptr<const rhi::TextureGpuView> previous;
            if (!slot->TryPublish(publication, &previous) || previous)
                throw std::logic_error("new GPU texture slot rejected its initial publication");
            m_textures.emplace(key, Entry{slot, residentBytes, lastUsedFrame, permanentlyPinned, std::move(assetGuid),
                                          runtimeVersion, contentGeneration});
        }
        m_residentBytes += residentBytes;
        m_latestFrame = (std::max)(m_latestFrame, lastUsedFrame);
    }
    (void)TrimToBudget();
    return slot;
}

std::shared_ptr<rhi::TextureGpuViewSlot> VkTextureCache::FindAsset(const std::string &key, const std::string &assetGuid,
                                                                   uint64_t runtimeVersion, uint64_t contentGeneration,
                                                                   uint64_t frame)
{
    if (assetGuid.empty() || runtimeVersion == 0)
        throw std::invalid_argument("GPU texture lookup requires a published asset identity");
    std::lock_guard<std::mutex> lock(m_mutex);
    auto entry = m_textures.find(key);
    if (entry == m_textures.end()) {
        // Removing the lookup entry does not free an image still referenced by UI.
        // Transfer its existing byte charge back to the live slot without uploading it again.
        for (auto lease = m_retiredLeases.begin(); lease != m_retiredLeases.end(); ++lease) {
            if (lease->reusableKey.empty() || lease->reusableKey != key || lease->contentGeneration != contentGeneration)
                continue;
            auto view = lease->publication.lock();
            if (!view || view->GetSourceId() != assetGuid || view->GetRevision() != runtimeVersion)
                continue;
            auto slot = std::make_shared<rhi::TextureGpuViewSlot>(key);
            if (!slot->TryPublish(std::move(view)))
                throw std::logic_error("GPU texture slot rejected a retained publication");
            m_textures.emplace(key, Entry{slot, lease->residentBytes, frame, false, assetGuid, runtimeVersion,
                                          contentGeneration});
            m_retiredLeases.erase(lease);
            m_latestFrame = (std::max)(m_latestFrame, frame);
            return slot;
        }
        return {};
    }
    if (entry->second.assetGuid != assetGuid || entry->second.runtimeVersion != runtimeVersion ||
        entry->second.contentGeneration != contentGeneration || !entry->second.slot ||
        entry->second.slot->NeedsRefresh()) {
        return {};
    }
    entry->second.lastUsedFrame = frame;
    m_latestFrame = (std::max)(m_latestFrame, frame);
    return entry->second.slot;
}

std::shared_ptr<rhi::TextureGpuViewSlot> VkTextureCache::Find(const std::string &key, uint64_t frame)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_textures.find(key);
    if (it == m_textures.end() || !it->second.slot || !it->second.slot->Acquire())
        return {};
    it->second.lastUsedFrame = frame;
    m_latestFrame = (std::max)(m_latestFrame, frame);
    return it->second.slot;
}

void VkTextureCache::AdvanceFrame(uint64_t frame)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_latestFrame = (std::max)(m_latestFrame, frame);
}

size_t VkTextureCache::RequestAssetRevision(const std::string &assetGuid, uint64_t runtimeVersion)
{
    if (assetGuid.empty() || runtimeVersion == 0)
        throw std::invalid_argument("GPU texture revision request requires an asset GUID and runtime version");
    std::lock_guard<std::mutex> lock(m_mutex);
    for (auto &lease : m_retiredLeases) {
        if (lease.reusableKey.empty())
            continue;
        const auto view = lease.publication.lock();
        if (view && view->GetSourceId() == assetGuid && view->GetRevision() < runtimeVersion)
            lease.reusableKey.clear();
    }
    size_t requested = 0;
    for (auto &[key, entry] : m_textures) {
        (void)key;
        if (entry.assetGuid != assetGuid || !entry.slot)
            continue;
        entry.slot->RequestRevision(runtimeVersion);
        ++requested;
    }
    return requested;
}

size_t VkTextureCache::EvictByPrefix(const std::string &prefix)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    SweepRetiredLeasesLocked();
    const auto namespaced = prefix + "::";
    for (auto &lease : m_retiredLeases) {
        if (lease.reusableKey == prefix || lease.reusableKey.rfind(namespaced, 0) == 0)
            lease.reusableKey.clear();
    }
    std::vector<std::string> keysToRemove;
    for (const auto &[key, entry] : m_textures) {
        (void)entry;
        if (key == prefix || key.rfind(namespaced, 0) == 0) {
            keysToRemove.push_back(key);
        }
    }
    for (const auto &key : keysToRemove) {
        const auto found = m_textures.find(key);
        Entry retired = std::move(found->second);
        m_textures.erase(found);
        RetireEntryLocked(std::move(retired));
        ++m_evictionCount;
    }
    return keysToRemove.size();
}

void VkTextureCache::Clear()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    for (auto &[key, entry] : m_textures) {
        (void)key;
        RetireEntryLocked(std::move(entry));
    }
    m_textures.clear();
    SweepRetiredLeasesLocked();
    for (auto &lease : m_retiredLeases)
        lease.reusableKey.clear();
}

void VkTextureCache::SetBudgetBytes(uint64_t bytes)
{
    if (bytes == 0)
        throw std::invalid_argument("GPU texture budget must be greater than zero");
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_budgetBytes = bytes;
    }
    (void)TrimToBudget();
}

size_t VkTextureCache::TrimToBudget()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    SweepRetiredLeasesLocked();
    size_t evicted = 0;
    // Keep physical residency visible until the final draw releases its view.
    // Retired views have already left the lookup table. Charging them again
    // here can evict the entire next scene on every upload.
    uint64_t projected = m_residentBytes;
    for (const auto &lease : m_retiredLeases)
        projected -= lease.residentBytes;
    while (projected > m_budgetBytes) {
        auto candidate = m_textures.end();
        for (auto entry = m_textures.begin(); entry != m_textures.end(); ++entry) {
            if (entry->second.permanentlyPinned || !entry->second.slot || entry->second.slot.use_count() != 1 ||
                (m_latestFrame != 0 && entry->second.lastUsedFrame >= m_latestFrame))
                continue;
            if (candidate == m_textures.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
                candidate = entry;
        }
        if (candidate == m_textures.end())
            break;
        projected -= candidate->second.residentBytes;
        Entry retired = std::move(candidate->second);
        m_textures.erase(candidate);
        RetireEntryLocked(std::move(retired), true);
        ++evicted;
        ++m_evictionCount;
    }
    return evicted;
}

uint64_t VkTextureCache::GetBudgetBytes() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_budgetBytes;
}

uint64_t VkTextureCache::GetResidentBytes() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    SweepRetiredLeasesLocked();
    return m_residentBytes;
}

size_t VkTextureCache::GetEntryCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_textures.size();
}

size_t VkTextureCache::GetRetiredLeaseCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    SweepRetiredLeasesLocked();
    return m_retiredLeases.size();
}

uint64_t VkTextureCache::GetEvictionCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_evictionCount;
}

uint64_t VkTextureCache::GetRetiredLeaseBytes() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    SweepRetiredLeasesLocked();
    uint64_t bytes = 0;
    for (const auto &lease : m_retiredLeases)
        bytes += lease.residentBytes;
    return bytes;
}

GpuEvictionCandidate VkTextureCache::PeekOldestEvictable() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    auto candidate = m_textures.end();
    for (auto entry = m_textures.begin(); entry != m_textures.end(); ++entry) {
        if (entry->second.permanentlyPinned || !entry->second.slot || entry->second.slot.use_count() != 1 ||
            (m_latestFrame != 0 && entry->second.lastUsedFrame >= m_latestFrame))
            continue;
        if (candidate == m_textures.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_textures.end())
        return {};
    return {candidate->second.lastUsedFrame, candidate->second.residentBytes, true};
}

uint64_t VkTextureCache::EvictOldest()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    auto candidate = m_textures.end();
    for (auto entry = m_textures.begin(); entry != m_textures.end(); ++entry) {
        if (entry->second.permanentlyPinned || !entry->second.slot || entry->second.slot.use_count() != 1 ||
            (m_latestFrame != 0 && entry->second.lastUsedFrame >= m_latestFrame))
            continue;
        if (candidate == m_textures.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_textures.end())
        return 0;
    const uint64_t bytes = candidate->second.residentBytes;
    Entry retired = std::move(candidate->second);
    m_textures.erase(candidate);
    RetireEntryLocked(std::move(retired), true);
    ++m_evictionCount;
    return bytes;
}

std::vector<GpuAssetResidencyRecord> VkTextureCache::GetAssetResidency() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    std::vector<GpuAssetResidencyRecord> records;
    records.reserve(m_textures.size());
    for (const auto &[key, entry] : m_textures) {
        (void)key;
        if (entry.assetGuid.empty())
            continue;
        records.push_back({entry.assetGuid, entry.runtimeVersion, GpuAssetDomain::Texture, entry.residentBytes,
                           entry.lastUsedFrame, false, entry.permanentlyPinned || entry.slot.use_count() != 1});
    }
    return records;
}

void VkTextureCache::RetireEntryLocked(Entry entry, bool budgetEviction)
{
    if (!entry.slot)
        throw std::logic_error("VkTextureCache cannot retire an empty entry");
    if (entry.residentBytes > m_residentBytes)
        throw std::logic_error("GPU texture residency byte counter underflow");
    auto publication = entry.slot->Acquire();
    if (!publication)
        throw std::logic_error("VkTextureCache cannot retire an unpublished slot");
    if (entry.slot.use_count() == 1 && publication.use_count() == 2) {
        m_residentBytes -= entry.residentBytes;
        return;
    }
    const bool reusable = budgetEviction && !entry.assetGuid.empty() && !entry.slot->NeedsRefresh();
    m_retiredLeases.push_back({publication, entry.residentBytes, reusable ? entry.slot->GetKey() : std::string{},
                               entry.contentGeneration});
}

void VkTextureCache::RetirePublicationLocked(std::shared_ptr<const rhi::TextureGpuView> publication,
                                             uint64_t residentBytes)
{
    if (!publication || residentBytes > m_residentBytes)
        throw std::logic_error("VkTextureCache cannot retire an invalid publication");
    if (publication.use_count() == 1) {
        m_residentBytes -= residentBytes;
        return;
    }
    m_retiredLeases.push_back({publication, residentBytes, {}, 0});
}

void VkTextureCache::SweepRetiredLeasesLocked() const
{
    size_t writeIndex = 0;
    for (size_t index = 0; index < m_retiredLeases.size(); ++index) {
        if (m_retiredLeases[index].publication.expired()) {
            if (m_retiredLeases[index].residentBytes > m_residentBytes)
                throw std::logic_error("GPU texture residency byte counter underflow");
            m_residentBytes -= m_retiredLeases[index].residentBytes;
            continue;
        }
        if (writeIndex != index)
            m_retiredLeases[writeIndex] = std::move(m_retiredLeases[index]);
        ++writeIndex;
    }
    m_retiredLeases.resize(writeIndex);
}

} // namespace infernux
