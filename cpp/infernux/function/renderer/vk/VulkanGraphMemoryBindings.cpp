#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"
#include "VulkanGraphBindings.h"

#include <SDL3/SDL.h>
#include <core/error/InxError.h>
#include <function/renderer/rhi/RhiTexture.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernux::vk
{

// ============================================================================
// Transient Resource Allocation
// ============================================================================

uint32_t VulkanGraphBindings::ResourceStateIndex(uint32_t id) const
{
    return m_program->TransientOwner(id);
}

GraphTransientPlan VulkanGraphBindings::PlanTransientResources() const
{
    std::vector<GraphTransientStorage> storage;
    for (uint32_t id = 0; id < m_resourceBindings.size(); ++id) {
        const auto &declaration = m_program->Resource(id);
        const bool buffer = declaration.type == ResourceType::Buffer;
        const bool image =
            declaration.type == ResourceType::Texture2D || declaration.type == ResourceType::DepthStencil;
        if (declaration.imported || (!buffer && !image))
            continue;
        storage.push_back(m_program->DescribeTransientStorage(id, id == m_output.id || id == m_backbuffer.id));
    }
    return m_program->PlanTransientStorage(storage);
}

bool VulkanGraphBindings::AllocateResources()
{
    if (!m_context)
        return false;

    auto plan = PlanTransientResources();
    for (uint32_t id = 0; id < plan.owners.size(); ++id) {
        auto &resource = m_resourceBindings[id];
        // A recompile keeps owned storage resident. An alias whose interval
        // changed needs fresh registrations before attachment compilation.
        const auto previous = ResourceStateIndex(id);
        if (previous != id && previous != plan.owners[id]) {
            m_rhiDevice->Release({std::exchange(resource.rhiTexture, {}), std::exchange(resource.rhiView, {})},
                                 nullptr);
            m_rhiDevice->Release(std::exchange(resource.rhiBuffer, {}));
            resource.nativeBuffer = VK_NULL_HANDLE;
        }
    }
    m_program->BindTransientOwners(std::move(plan.owners));
    const auto allocateImage = [&](uint32_t id,
                                   const rhi::TextureDesc &image) -> std::shared_ptr<const rhi::TextureResource> {
        const auto &declaration = m_program->Resource(id);
        if (static_cast<uint32_t>(rhi::ToVkSampleCount(image.samples)) != static_cast<uint32_t>(image.samples)) {
            INXLOG_ERROR("Unsupported sample count for graph texture '", declaration.name,
                         "': ", static_cast<uint32_t>(image.samples));
            return {};
        }
        const auto aspect = rhi::IsStencilFormat(image.format) ? rhi::TextureAspect::DepthStencil
                            : rhi::IsDepthFormat(image.format) ? rhi::TextureAspect::Depth
                                                               : rhi::TextureAspect::Color;
        auto view = rhi::WholeTexture2DView(image, aspect);
        const auto allocation =
            rhi::CreateTextureWithView(*m_rhiDevice, image, view, [&](const rhi::TextureDesc &desc) {
                return m_rhiDevice->CreateExclusiveGraphTexture(desc);
            });
        if (!allocation.texture.IsValid()) {
            INXLOG_ERROR("Failed to allocate graph texture '", declaration.name,
                         "' (format=", static_cast<uint32_t>(image.format),
                         ", samples=", static_cast<uint32_t>(image.samples), ", extent=", image.width, "x",
                         image.height, ")");
            return {};
        }
        const auto retire = [device = m_rhiDevice, domain = m_deletionQueue](rhi::TextureAllocation storage) {
            device->Release(storage, domain);
        };
        return rhi::TextureResource::AdoptAttachment(
            *m_rhiDevice, allocation, m_rhiDevice->GetTextureResidentBytes(allocation.texture), view, retire);
    };
    const auto retireBuffer = [device = m_rhiDevice, domain = m_deletionQueue](rhi::BufferHandle buffer) {
        device->Release(buffer, domain);
    };
    if (const auto *failed =
            m_program->AllocateTransientStorage(plan.allocations, *m_rhiDevice, allocateImage, retireBuffer)) {
        INXLOG_ERROR("Could not allocate graph resource '", m_program->Resource(failed->resource).name, "'");
        return false;
    }

    auto &images = m_program->TransientImages();
    for (uint32_t id = 0; id < m_resourceBindings.size(); ++id) {
        auto &resource = m_resourceBindings[id];
        const auto ownerId = ResourceStateIndex(id);
        if (const auto *buffer = m_program->FindTransientBuffer(ownerId); buffer && !resource.rhiBuffer.IsValid()) {
            const auto storage = buffer->GetBuffer();
            resource.rhiBuffer = ownerId == id ? storage : m_rhiDevice->RegisterBuffer(storage);
            resource.nativeBuffer = m_rhiDevice->Resolve(storage);
            if (!resource.rhiBuffer.IsValid())
                return false;
        }
        const auto *image = images.Find(ownerId);
        if (!image || resource.rhiTexture.IsValid())
            continue;
        resource.rhiTexture = m_rhiDevice->RegisterTexture(image->texture->GetTexture());
        resource.rhiView =
            m_rhiDevice->RegisterTextureView(m_rhiDevice->Resolve(image->texture->GetView()), resource.rhiTexture);
    }
    RetireReusableImages();
    return true;
}

// ============================================================================
// Resource Cleanup
// ============================================================================

void VulkanGraphBindings::FreeResources()
{
    if (!m_context)
        return;

    bool ownsBuffers = false;
    auto &images = m_program->TransientImages();
    for (uint32_t id = 0; id < m_resourceBindings.size(); ++id) {
        auto &resource = m_resourceBindings[id];
        if (!m_program->PersistentTextures().Find(id))
            m_rhiDevice->Release({std::exchange(resource.rhiTexture, {}), std::exchange(resource.rhiView, {})},
                                 nullptr);
        ownsBuffers |= m_program->FindTransientBuffer(id) != nullptr;
    }
    auto *completionDomain = PrepareResourceRetirement(images.LiveCount() != 0, ownsBuffers);
    images.ClearLive();
    for (uint32_t id = 0; id < m_resourceBindings.size(); ++id) {
        auto &resource = m_resourceBindings[id];
        const auto binding = std::exchange(resource.rhiBuffer, {});
        if (!m_program->FindTransientBuffer(id))
            m_rhiDevice->Release(binding, completionDomain);
        resource.nativeBuffer = VK_NULL_HANDLE;
    }
    m_program->ReleaseTransientBuffers();
}

GpuRetirementQueue *VulkanGraphBindings::PrepareResourceRetirement(bool ownsTextures, bool ownsBuffers) const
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

void VulkanGraphBindings::TakeReusableImagesFrom(VulkanGraphBindings &previous)
{
    if (this == &previous || !m_context || m_context != previous.m_context || m_deviceId != previous.m_deviceId ||
        m_program->IsCompiled() || !m_passBindings.empty() || !m_resourceBindings.empty() ||
        m_program->TransientImages().HasReusable())
        throw std::logic_error("VulkanGraphBindings image handoff requires an empty successor on the same device");
    if (m_deletionQueue != previous.m_deletionQueue)
        throw std::logic_error("VulkanGraphBindings image handoff requires the same retirement domain");

    const auto &graphics = m_program->Topology()[static_cast<size_t>(rhi::QueueRole::Graphics)];
    const auto &previousGraphics = previous.m_program->Topology()[static_cast<size_t>(rhi::QueueRole::Graphics)];
    if (graphics.lane == UINT32_MAX || graphics.lane != previousGraphics.lane ||
        graphics.family != previousGraphics.family)
        throw std::logic_error("VulkanGraphBindings image handoff requires the same graphics queue");

    // Reset retains eligible images, releases this generation's RHI aliases
    // and pass closures, and advances its handle epoch. Swap transfers sole
    // ownership; destroying the previous graph cannot retire these images.
    previous.Reset();
    m_program->TransientImages().TakeReusableFrom(previous.m_program->TransientImages());
}

void VulkanGraphBindings::RetireReusableImages()
{
    if (!m_context || !m_program->TransientImages().HasReusable())
        return;
    (void)PrepareResourceRetirement(true, false);
    m_program->TransientImages().ClearReusable();
}

std::shared_ptr<const SampledTransientTexture>
VulkanGraphBindings::AcquireSampledTransientTexture(ResourceHandle handle)
{
    const auto owner = ResourceStateIndex(handle.id);
    auto &image = *m_program->TransientImages().Find(owner);
    return image.Sample(*m_rhiDevice, m_program->Resource(owner).name);
}

uint64_t VulkanGraphBindings::GetTransientResidentBytes() const
{
    if (!m_rhiDevice)
        return 0;
    uint64_t bytes = m_program->TransientImages().ResidentBytes();
    for (const auto &buffer : m_program->TransientBuffers())
        if (buffer)
            bytes += m_rhiDevice->GetBufferResidentBytes(buffer->GetBuffer());
    return bytes;
}

size_t VulkanGraphBindings::GetTransientAllocationCount() const
{
    const auto &buffers = m_program->TransientBuffers();
    return m_program->TransientImages().Count() +
           std::count_if(buffers.begin(), buffers.end(), [](const auto &buffer) { return buffer != nullptr; });
}

} // namespace infernux::vk
