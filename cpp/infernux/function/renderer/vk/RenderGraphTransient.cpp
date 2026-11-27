#include "RenderGraph.h"
#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"

#include <SDL3/SDL.h>
#include <core/error/InxError.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernux::vk
{

// ============================================================================
// Transient Resource Allocation
// ============================================================================

namespace
{
VkImageUsageFlags ImageUsage(const ResourceData &resource)
{
    using Usage = rhi::TextureUsageFlags;
    const bool depth = resource.type == ResourceType::DepthStencil;
    const bool depthFormat = rhi::ToVkImageAspectMask(resource.textureDesc.format) != VK_IMAGE_ASPECT_COLOR_BIT;
    const auto attachment = depth || depthFormat ? Usage::DepthStencilAttachment : Usage::ColorAttachment;
    auto usage = resource.textureAccessUsage | attachment;
    if (!depth)
        usage = usage | Usage::Sampled;
    return rhi::ToVkTextureUsage(usage);
}
} // namespace

uint32_t RenderGraph::ResourceStateIndex(uint32_t id) const
{
    const auto owner = m_resources[id].transientOwner;
    return owner == UINT32_MAX ? id : owner;
}

void RenderGraph::PlanTransientAliases()
{
    // Each coordinate records the last known pass on one native queue. An
    // alias may inherit a slot only when the graph already orders its users.
    constexpr size_t queueCount = static_cast<size_t>(rhi::QueueRole::Count);
    using Clock = std::array<uint32_t, queueCount>;
    Clock lanes{};
    for (uint32_t role = 0; role < queueCount; ++role) {
        lanes[role] = role;
        for (uint32_t previous = 0; previous < role; ++previous)
            if (m_queueTopology[role].IsValid() && m_queueTopology[role].lane == m_queueTopology[previous].lane) {
                lanes[role] = lanes[previous];
                break;
            }
    }

    std::vector<bool> repeatable(m_passes.size());
    for (const auto &region : m_computeRegions)
        for (const auto pass : region.workItems)
            repeatable[pass] = true;
    std::vector<bool> rescheduled(m_resources.size());
    std::vector<Clock> uses(m_resources.size());
    std::vector<Clock> clocks(m_executionOrder.size());
    std::vector<uint32_t> positions(m_passes.size());
    Clock lastOnLane{};
    const auto laneFor = [&](uint32_t pass) { return lanes[static_cast<size_t>(m_passes[pass].queue)]; };
    for (uint32_t position = 0; position < m_executionOrder.size(); ++position) {
        const auto id = m_executionOrder[position];
        const auto lane = laneFor(id);
        auto &clock = clocks[position];
        if (lastOnLane[lane])
            clock = clocks[lastOnLane[lane] - 1];
        for (const auto prerequisite : m_passes[id].dependsOn) {
            const auto &previous = clocks[positions[prerequisite]];
            for (size_t index = 0; index < queueCount; ++index)
                clock[index] = std::max(clock[index], previous[index]);
        }
        clock[lane] = lastOnLane[lane] = position + 1;
        positions[id] = position;
        const auto record = [&](const ResourceAccess &access) {
            if ((access.usage & ResourceUsage::VersionDependency) != ResourceUsage::None)
                return;
            uses[access.handle.id][lane] = position + 1;
            rescheduled[access.handle.id] = rescheduled[access.handle.id] || repeatable[id];
        };
        for (const auto &read : m_passes[id].reads)
            record(read);
        for (const auto &write : m_passes[id].writes)
            record(write);
    }

    std::vector<GraphTransientAllocation> candidates;
    for (uint32_t id = 0; id < m_resources.size(); ++id) {
        const auto &resource = m_resources[id];
        if (resource.isExternal || !resource.refCount || rescheduled[id] ||
            (m_output.IsValid() && m_output.id == id) || (m_backbuffer.IsValid() && m_backbuffer.id == id))
            continue;
        const auto &clock = clocks[resource.lastPass];
        if (!std::equal(uses[id].begin(), uses[id].end(), clock.begin(), std::less_equal<uint32_t>{}))
            continue;
        const auto &first = m_passes[m_executionOrder[resource.firstPass]];
        if (first.executionGate)
            continue;
        const auto matches = [id](ResourceHandle output) { return output.IsValid() && output.id == id; };
        const bool buffer = resource.type == ResourceType::Buffer;
        const bool readsContents = std::any_of(first.reads.begin(), first.reads.end(), [&](const auto &read) {
            return matches(read.handle) &&
                   (buffer || (read.usage & ResourceUsage::VersionDependency) == ResourceUsage::None);
        });
        if (readsContents)
            continue;
        if (buffer) {
            const auto &desc = resource.bufferDesc;
            const bool discard = std::any_of(first.writes.begin(), first.writes.end(), [&](const auto &write) {
                return matches(write.handle) && (write.usage & ResourceUsage::Discard) != ResourceUsage::None;
            });
            if (discard && desc.memory == rhi::BufferMemory::DeviceLocal && !desc.initialDataBytes)
                candidates.push_back({id, resource.firstPass, resource.lastPass,
                                      {UINT64_MAX, desc.byteSize, uint64_t(desc.usage), uint64_t(desc.queueAccess), 0}});
        } else if (resource.type == ResourceType::Texture2D || resource.type == ResourceType::DepthStencil) {
            const auto &desc = resource.textureDesc;
            const bool discard = (first.clearColorEnabled &&
                                  std::any_of(first.colorOutputs.begin(), first.colorOutputs.end(), matches)) ||
                                 (first.clearDepthEnabled && matches(first.depthOutput));
            if (desc.isTransient && desc.mipLevels == 1 && desc.arrayLayers == 1 &&
                GraphOverwritesAttachment(discard, {first.renderArea.width, first.renderArea.height},
                                          {desc.width, desc.height}))
                candidates.push_back({id, resource.firstPass, resource.lastPass,
                                      {uint32_t(desc.format), desc.width, desc.height, uint32_t(desc.samples),
                                       ImageUsage(resource)}});
        }
    }

    const auto owners = PlanRenderGraphTransientAllocations(std::move(candidates), m_resources.size(),
        [&](uint32_t prior, uint32_t next) { return clocks[next][laneFor(m_executionOrder[prior])] > prior; });
    for (uint32_t id = 0; id < owners.size(); ++id) {
        auto &resource = m_resources[id];
        // A recompile keeps owned storage resident. An alias whose interval
        // changed needs fresh registrations before attachment compilation.
        const bool ownsStorage = resource.transientTexture.texture.IsValid() ||
                                 (resource.transientOwner == UINT32_MAX && resource.rhiBuffer.IsValid());
        const auto next = owners[id] == id || ownsStorage ? UINT32_MAX : owners[id];
        if (resource.transientOwner != UINT32_MAX && resource.transientOwner != next) {
            m_rhiDevice->Release({std::exchange(resource.rhiTexture, {}), std::exchange(resource.rhiView, {})}, nullptr);
            m_rhiDevice->Release(std::exchange(resource.rhiBuffer, {}));
            resource.nativeBuffer = VK_NULL_HANDLE;
        }
        resource.transientOwner = next;
    }
}

bool RenderGraph::AllocateResources()
{
    if (!m_context) {
        return false;
    }

    PlanTransientAliases();
    for (uint32_t ri = 0; ri < static_cast<uint32_t>(m_resources.size()); ++ri) {
        auto &resource = m_resources[ri];

        // Skip external, unreferenced, or already-allocated resources
        if (resource.isExternal || resource.refCount == 0 || resource.transientOwner != UINT32_MAX)
            continue;
        if (resource.transientTexture.texture.IsValid() || resource.rhiBuffer.IsValid())
            continue;

        if (resource.type == ResourceType::Texture2D || resource.type == ResourceType::DepthStencil) {
            VkImageCreateInfo imageInfo{};
            imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            imageInfo.imageType = VK_IMAGE_TYPE_2D;
            imageInfo.format = resource.textureDesc.format;
            imageInfo.extent.width = resource.textureDesc.width;
            imageInfo.extent.height = resource.textureDesc.height;
            imageInfo.extent.depth = 1;
            imageInfo.mipLevels = resource.textureDesc.mipLevels;
            imageInfo.arrayLayers = resource.textureDesc.arrayLayers;
            imageInfo.samples = resource.textureDesc.samples;
            imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;

            imageInfo.usage = ImageUsage(resource);

            imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            if (!ClaimReusableImage(ri, imageInfo)) {
                resource.transientTexture = m_rhiDevice->CreateTransientTexture2D(imageInfo);
                if (!resource.transientTexture.texture.IsValid()) {
                    INXLOG_ERROR("Failed to allocate graph texture '", resource.name, "' (format=", imageInfo.format,
                                 ", samples=", imageInfo.samples, ", extent=", imageInfo.extent.width, "x",
                                 imageInfo.extent.height, ")");
                    return false;
                }
            }
            resource.allocatedUsage = imageInfo.usage;
        } else if (resource.type == ResourceType::Buffer) {
            resource.rhiBuffer = m_rhiDevice->CreateBuffer(resource.bufferDesc);
            if (!resource.rhiBuffer.IsValid()) {
                INXLOG_ERROR("Failed to allocate buffer resource '", resource.name, "'");
                return false;
            }
            resource.nativeBuffer = m_rhiDevice->Resolve(resource.rhiBuffer);
        }
    }

    for (uint32_t id = 0; id < m_resources.size(); ++id) {
        auto &resource = m_resources[id];
        const auto &owner = m_resources[ResourceStateIndex(id)];
        if (resource.type == ResourceType::Buffer && resource.transientOwner != UINT32_MAX &&
            !resource.rhiBuffer.IsValid()) {
            resource.rhiBuffer = m_rhiDevice->RegisterBuffer(owner.rhiBuffer);
            resource.nativeBuffer = owner.nativeBuffer;
            if (!resource.rhiBuffer.IsValid())
                return false;
        }
        const auto &allocation = owner.transientTexture;
        if (!allocation.texture.IsValid() || resource.rhiTexture.IsValid())
            continue;
        resource.rhiTexture = m_rhiDevice->RegisterTexture(allocation.texture);
        resource.rhiView = m_rhiDevice->RegisterTextureView(m_rhiDevice->Resolve(allocation.view), resource.rhiTexture);
    }
    RetireReusableImages();
    return true;
}

bool RenderGraph::ClaimReusableImage(uint32_t resourceIndex, const VkImageCreateInfo &info)
{
    if (m_reusableImages.empty())
        return false;
    // The previous owner's work is ordered only on the graphics queue. Every
    // pass that touches the image in this generation must record there too.
    const auto touches = [resourceIndex](const ResourceAccess &access) { return access.handle.id == resourceIndex; };
    for (const auto &pass : m_passes) {
        if (!pass.culled && pass.queue != rhi::QueueRole::Graphics &&
            (std::any_of(pass.reads.begin(), pass.reads.end(), touches) ||
             std::any_of(pass.writes.begin(), pass.writes.end(), touches)))
            return false;
    }
    const NativeQueueBinding graphics = m_queueTopology[static_cast<size_t>(rhi::QueueRole::Graphics)];
    const auto match = std::find_if(m_reusableImages.begin(), m_reusableImages.end(), [&](const ReusableImage &image) {
        return image.graphicsLane == graphics.lane && image.format == info.format && image.width == info.extent.width &&
               image.height == info.extent.height && image.mipLevels == info.mipLevels &&
               image.arrayLayers == info.arrayLayers && image.samples == info.samples && image.usage == info.usage;
    });
    if (match == m_reusableImages.end())
        return false;
    auto &resource = m_resources[resourceIndex];
    resource.transientTexture = match->storage;
    resource.sampledTransient = std::move(match->sampledTransient);
    if (match != m_reusableImages.end() - 1)
        *match = std::move(m_reusableImages.back());
    m_reusableImages.pop_back();

    // Contents are discarded (Undefined), but the first transition waits for
    // every earlier graphics-queue access, including frames still in flight.
    ResourceState state{};
    state.layout = rhi::TextureLayout::Undefined;
    state.accessMask = rhi::Access::MemoryWrite;
    state.stages = rhi::PipelineStage::AllCommands;
    state.queue = rhi::QueueRole::Graphics;
    state.queueFamily = graphics.family;
    state.nativeQueueLane = graphics.lane;
    m_initialResourceStates[resourceIndex] = state;
    m_resourceStates[resourceIndex] = state;
    return true;
}

// ============================================================================
// Resource Cleanup
// ============================================================================

void RenderGraph::FreeResources()
{
    if (!m_context)
        return;

    bool ownsBuffers = false;
    bool ownsTextures = false;
    for (auto &resource : m_resources) {
        m_rhiDevice->Release({std::exchange(resource.rhiTexture, {}), std::exchange(resource.rhiView, {})}, nullptr);
        if (resource.isExternal)
            continue;
        ownsBuffers |= resource.rhiBuffer.IsValid();
        ownsTextures |= resource.transientTexture.texture.IsValid();
    }
    auto *completionDomain = PrepareResourceRetirement(ownsTextures, ownsBuffers);
    for (auto &resource : m_resources) {
        if (resource.sampledTransient)
            resource.sampledTransient.reset();
        else if (resource.transientTexture.texture.IsValid())
            m_rhiDevice->Release(std::exchange(resource.transientTexture, {}), completionDomain,
                                 completionDomain == nullptr);
        m_rhiDevice->Release(std::exchange(resource.rhiBuffer, {}), completionDomain);
        resource.nativeBuffer = VK_NULL_HANDLE;
    }
}

GpuRetirementQueue *RenderGraph::PrepareResourceRetirement(bool ownsTextures, bool ownsBuffers) const
{
    if (m_context->IsShuttingDown())
        return nullptr;
    // Standalone graphs can record Vulkan work outside the device serial source.
    if (!m_deletionQueue && (ownsTextures || (ownsBuffers && !m_rhiDevice->UsesSubmissionSerials()))) {
        m_context->WaitIdleForShutdown();
        SDL_PumpEvents();
    }
    return m_deletionQueue;
}

void RenderGraph::TakeReusableImagesFrom(RenderGraph &previous)
{
    if (this == &previous || !m_context || m_context != previous.m_context || m_deviceId != previous.m_deviceId ||
        m_compiled || !m_passes.empty() || !m_resources.empty() || !m_reusableImages.empty())
        throw std::logic_error("RenderGraph image handoff requires an empty successor on the same device");
    if (m_deletionQueue != previous.m_deletionQueue)
        throw std::logic_error("RenderGraph image handoff requires the same retirement domain");

    const auto &graphics = m_queueTopology[static_cast<size_t>(rhi::QueueRole::Graphics)];
    const auto &previousGraphics = previous.m_queueTopology[static_cast<size_t>(rhi::QueueRole::Graphics)];
    if (graphics.lane == UINT32_MAX || graphics.lane != previousGraphics.lane ||
        graphics.family != previousGraphics.family)
        throw std::logic_error("RenderGraph image handoff requires the same graphics queue");

    // Reset retains eligible images, releases this generation's RHI aliases
    // and pass closures, and advances its handle epoch. Swap transfers sole
    // ownership; destroying the previous graph cannot retire these images.
    previous.Reset();
    m_reusableImages.swap(previous.m_reusableImages);
}

void RenderGraph::RetainReusableImages()
{
    if (!m_context)
        return;
    const uint32_t graphicsLane = m_queueTopology[static_cast<size_t>(rhi::QueueRole::Graphics)].lane;
    for (size_t index = 0; index < m_resources.size(); ++index) {
        auto &resource = m_resources[index];
        if (!resource.transientTexture.texture.IsValid())
            continue;
        // UINT32_MAX: never recorded, so no GPU work references the image.
        const uint32_t lane = index < m_resourceStates.size() ? m_resourceStates[index].nativeQueueLane : UINT32_MAX;
        if (lane != UINT32_MAX && lane != graphicsLane)
            continue;
        const auto &desc = resource.textureDesc;
        // FreeResources() still releases the RHI registrations of this generation.
        m_reusableImages.push_back({desc.format, desc.width, desc.height, desc.mipLevels, desc.arrayLayers,
                                    desc.samples, resource.allocatedUsage, graphicsLane, resource.transientTexture,
                                    std::move(resource.sampledTransient)});
        resource.transientTexture = {};
    }
}

void RenderGraph::RetireReusableImages()
{
    if (m_reusableImages.empty() || !m_context)
        return;
    auto *completionDomain = PrepareResourceRetirement(true, false);
    for (const auto &image : m_reusableImages)
        if (!image.sampledTransient)
            m_rhiDevice->Release(image.storage, completionDomain, completionDomain == nullptr);
    m_reusableImages.clear();
}

std::shared_ptr<const SampledTransientTexture> RenderGraph::AcquireSampledTransientTexture(ResourceHandle handle)
{
    auto &resource = m_resources[ResourceStateIndex(handle.id)];
    if (resource.sampledTransient)
        return resource.sampledTransient;

    const auto storage = resource.transientTexture;
    const auto &description = resource.textureDesc;
    const auto format = rhi::FromVkFormat(description.format);
    const bool separateDepthView = rhi::IsDepthFormat(format) && rhi::IsStencilFormat(format);
    auto view = storage.view;
    if (separateDepthView) {
        rhi::TextureViewDesc sampled;
        sampled.texture = storage.texture;
        sampled.format = format;
        sampled.aspect = rhi::TextureAspect::Depth;
        sampled.usage = rhi::TextureUsageFlags::Sampled;
        view = m_rhiDevice->CreateTextureView(sampled);
        if (!view.IsValid())
            throw std::runtime_error("Could not create a sampled depth view for '" + resource.name + "'");
    }
    rhi::SamplerDesc sampling;
    sampling.addressU = sampling.addressV = sampling.addressW = rhi::AddressMode::ClampToEdge;
    if (rhi::IsDepthFormat(format) ||
        !m_rhiDevice->GetCapabilities().CheckFormat(format, rhi::FormatFeature::FilterLinear).IsSupported())
        sampling.minFilter = sampling.magFilter = sampling.mipFilter = rhi::FilterMode::Nearest;
    const auto sampler = m_rhiDevice->CreateSampler(sampling);
    if (!sampler.IsValid()) {
        if (separateDepthView)
            m_rhiDevice->Release(view);
        throw std::runtime_error("Could not create a graph sampler for '" + resource.name + "'");
    }

    // The graph and Work descriptors share the physical image, including
    // when this allocation is reused by a successor graph generation.
    auto own = [device = m_rhiDevice, lifetime = m_rhiDevice->GetLifetime(), domain = m_deletionQueue,
                storage](const SampledTransientTexture *published) {
        const std::unique_ptr<const SampledTransientTexture> deletion(published);
        std::shared_lock lock(lifetime->gate);
        if (!lifetime->alive.load(std::memory_order_acquire))
            return;
        device->Release(published->sampler);
        if (published->view != storage.view)
            device->Release(published->view);
        device->Release(storage, domain);
    };
    resource.sampledTransient = {new SampledTransientTexture{view, sampler, format,
                                                            rhi::FromVkSampleCount(description.samples),
                                                            (resource.allocatedUsage & VK_IMAGE_USAGE_STORAGE_BIT) != 0,
                                                            {description.width, description.height, 1}},
                                 std::move(own)};
    return resource.sampledTransient;
}

uint64_t RenderGraph::GetTransientResidentBytes() const
{
    if (!m_rhiDevice)
        return 0;
    uint64_t bytes = 0;
    for (const auto &resource : m_resources) {
        if (resource.isExternal || resource.transientOwner != UINT32_MAX)
            continue;
        bytes += m_rhiDevice->GetBufferResidentBytes(resource.rhiBuffer);
        bytes += m_rhiDevice->GetTextureResidentBytes(resource.transientTexture.texture);
    }
    // An inactive view can own handoff inventory long before its next Compile.
    for (const auto &image : m_reusableImages)
        bytes += m_rhiDevice->GetTextureResidentBytes(image.storage.texture);
    return bytes;
}

size_t RenderGraph::GetTransientAllocationCount() const
{
    return m_reusableImages.size() +
           std::count_if(m_resources.begin(), m_resources.end(), [](const ResourceData &resource) {
               return !resource.isExternal && resource.transientOwner == UINT32_MAX &&
                      (resource.rhiBuffer.IsValid() || resource.transientTexture.texture.IsValid());
           });
}

} // namespace infernux::vk
