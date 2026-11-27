#include "RenderGraph.h"
#include "RenderStatisticsScope.h"
#include "RhiVulkanTypes.h"
#include <core/error/InxError.h>
#include <function/renderer/ProfileConfig.h>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernux::vk
{
RenderContext::RenderContext(VkCommandBuffer cmdBuffer, RenderGraph *graph) : m_cmdBuffer(cmdBuffer), m_graph(graph)
{
    if (m_graph && m_graph->m_rhiDevice) {
        m_graphicsEncoder = m_graph->m_rhiDevice->MakeGraphicsCommandEncoder(m_graphicsCommandContext, cmdBuffer);
        m_computeEncoder = m_graph->m_rhiDevice->MakeComputeCommandEncoder(m_computeCommandContext, cmdBuffer);
        m_transferEncoder = m_graph->m_rhiDevice->MakeTransferCommandEncoder(m_transferCommandContext, cmdBuffer);
    }
}

#if INFERNUX_FRAME_PROFILE
void RenderContext::RecordComputeDispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
                                          uint64_t inputCount, bool indirect)
{
    if (m_graph && m_activePassId != UINT32_MAX)
        m_graph->RecordParticleDispatch(m_activePassId, groupCountX, groupCountY, groupCountZ, inputCount, indirect);
}

void RenderContext::RecordParticleDraw(bool indirect)
{
    if (!m_graph || m_activePassId == UINT32_MAX || m_activePassId >= m_graph->m_passes.size())
        return;
    const auto &pass = m_graph->m_passes[m_activePassId];
    auto &profile = RenderGraph::s_particlePassProfiles[pass.name];
    profile.name = pass.name;
    ++profile.passCalls;
    ++profile.drawCalls;
    if (indirect)
        ++profile.indirectDrawCalls;
}
#endif

void RenderContext::SetViewport(const VkViewport &viewport)
{
    m_viewport = viewport;
    vkCmdSetViewport(m_cmdBuffer, 0, 1, &m_viewport);
}

void RenderContext::SetScissor(const VkRect2D &scissor)
{
    m_scissor = scissor;
    vkCmdSetScissor(m_cmdBuffer, 0, 1, &m_scissor);
}

void RenderContext::BindPipeline(VkPipeline pipeline)
{
    m_graphicsCommandContext.ResetBindingState();
    RenderStatisticsScope::BindGraphicsPipeline(m_cmdBuffer, pipeline);
}

void RenderContext::Draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
    vkCmdDraw(m_cmdBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
    RenderStatisticsScope::Draw(m_cmdBuffer);
}

void RenderContext::DrawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset,
                                uint32_t firstInstance)
{
    vkCmdDrawIndexed(m_cmdBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    RenderStatisticsScope::Draw(m_cmdBuffer);
}

void RenderContext::NextSubpass()
{
    m_graphicsCommandContext.ResetBindingState();
    vkCmdNextSubpass(m_cmdBuffer, VK_SUBPASS_CONTENTS_INLINE);
}

VkImageView RenderContext::GetTexture(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveTextureView(handle) : VK_NULL_HANDLE;
}

rhi::TextureViewHandle RenderContext::GetTextureView(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveRhiTextureView(handle) : rhi::TextureViewHandle{};
}

rhi::TextureHandle RenderContext::GetTextureHandle(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveRhiTexture(handle) : rhi::TextureHandle{};
}

VkBuffer RenderContext::GetBuffer(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveBuffer(handle) : VK_NULL_HANDLE;
}

rhi::BufferHandle RenderContext::GetBufferHandle(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveRhiBuffer(handle) : rhi::BufferHandle{};
}

const RendererList *RenderContext::GetRendererList(ResourceHandle handle) const
{
    return m_graph ? m_graph->ResolveRendererList(handle) : nullptr;
}

// ============================================================================
// PassBuilder Implementation
// ============================================================================

PassBuilder::PassBuilder(RenderGraph *graph, uint32_t passId) : m_graph(graph), m_passId(passId)
{
}

ResourceHandle PassBuilder::CreateTexture(const std::string &name, uint32_t width, uint32_t height, VkFormat format,
                                          VkSampleCountFlagBits samples)
{
    ResourceHandle handle = m_graph->CreateResource(name, ResourceType::Texture2D);
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &resource = m_graph->m_resources[handle.id];
    resource.textureDesc.name = name;
    resource.textureDesc.width = width;
    resource.textureDesc.height = height;
    resource.textureDesc.format = format;
    resource.textureDesc.samples = samples;
    resource.textureDesc.isTransient = true;

    return handle;
}

ResourceHandle PassBuilder::CreateDepthStencil(const std::string &name, uint32_t width, uint32_t height,
                                               VkFormat format, VkSampleCountFlagBits samples)
{
    ResourceHandle handle = m_graph->CreateResource(name, ResourceType::DepthStencil);
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &resource = m_graph->m_resources[handle.id];
    resource.textureDesc.name = name;
    resource.textureDesc.width = width;
    resource.textureDesc.height = height;
    resource.textureDesc.format = format;
    resource.textureDesc.samples = samples;
    resource.textureDesc.isTransient = true;

    return handle;
}

ResourceHandle PassBuilder::CreateBuffer(const std::string &name, uint64_t size, rhi::BufferUsageFlags usage)
{
    return m_graph->RegisterTransientBuffer(name, size, usage);
}

ResourceHandle PassBuilder::ImportTexture(const std::string &name, VkImage image, VkImageView view, VkFormat format,
                                          uint32_t width, uint32_t height)
{
    ResourceHandle handle = m_graph->CreateResource(name, ResourceType::Texture2D);
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &resource = m_graph->m_resources[handle.id];
    resource.textureDesc.name = name;
    resource.textureDesc.width = width;
    resource.textureDesc.height = height;
    resource.textureDesc.format = format;
    resource.textureDesc.isTransient = false;
    resource.isExternal = true;
    resource.externalImage = image;
    resource.externalView = view;
    resource.rhiView =
        m_graph->m_rhiDevice ? m_graph->m_rhiDevice->RegisterTextureView(view) : rhi::TextureViewHandle{};
    resource.rhiTexture = m_graph->m_rhiDevice ? m_graph->m_rhiDevice->RegisterTexture(image) : rhi::TextureHandle{};

    return handle;
}

ResourceHandle PassBuilder::ImportBuffer(const std::string &name, VkBuffer buffer, VkDeviceSize size)
{
    return m_graph->ImportBufferAlias(name, buffer, size);
}

ResourceHandle PassBuilder::ImportBuffer(const std::string &name, rhi::BufferHandle buffer, uint64_t size,
                                         bool graphLocal)
{
    return m_graph->ImportBuffer(name, buffer, size, graphLocal);
}

ResourceHandle RenderGraph::ImportBuffer(const std::string &name, rhi::BufferHandle buffer, uint64_t size,
                                         bool graphLocal)
{
    if (!buffer.IsValid() || size == 0 || !m_rhiDevice)
        return {};
    return ImportBufferAlias(name, m_rhiDevice->Resolve(buffer), size, buffer, graphLocal);
}

static bool SameImportedBufferLayout(const rhi::BufferDesc &a, const rhi::BufferDesc &b)
{
    return a.byteSize == b.byteSize && a.usage == b.usage && a.memory == b.memory && a.queueAccess == b.queueAccess;
}

ResourceHandle RenderGraph::ImportBufferAlias(const std::string &name, VkBuffer buffer, VkDeviceSize size,
                                              rhi::BufferHandle source, bool graphLocal)
{
    rhi::BufferDesc sourceDesc;
    if (source.IsValid() &&
        (buffer == VK_NULL_HANDLE || !m_rhiDevice->GetBufferDesc(source, sourceDesc) || size > sourceDesc.byteSize))
        return {};
    if (const auto existing = m_importedBuffers.find(buffer); existing != m_importedBuffers.end()) {
        const uint32_t resourceId = existing->second;
        auto &resource = m_resources[resourceId];
        if (source.IsValid() && resource.bufferDesc.byteSize > sourceDesc.byteSize)
            return {};
        rhi::BufferDesc currentDesc;
        const bool sameFacts = source.IsValid() && m_rhiDevice->GetBufferDesc(resource.rhiBuffer, currentDesc) &&
                               SameImportedBufferLayout(currentDesc, sourceDesc) &&
                               m_rhiDevice->UsesConcurrentQueueSharing(resource.rhiBuffer) ==
                                   m_rhiDevice->UsesConcurrentQueueSharing(source);
        if (size > resource.bufferDesc.byteSize || (source.IsValid() && !sameFacts)) {
            if (m_rhiDevice) {
                const auto alias =
                    source.IsValid() ? m_rhiDevice->RegisterBuffer(source) : m_rhiDevice->RegisterBuffer(buffer, size);
                if (!alias.IsValid())
                    return {};
                m_rhiDevice->Release(resource.rhiBuffer);
                resource.rhiBuffer = alias;
                resource.concurrentQueueSharing = m_rhiDevice->UsesConcurrentQueueSharing(alias);
            }
            resource.bufferDesc.byteSize = std::max(resource.bufferDesc.byteSize, size);
        }
        resource.graphLocalBuffer &= graphLocal;
        ++resource.bufferImportCount;
        return {m_identity.Current(), resourceId, m_resourceVersions[resourceId]};
    }

    const auto alias = m_rhiDevice ? (source.IsValid() ? m_rhiDevice->RegisterBuffer(source)
                                                       : m_rhiDevice->RegisterBuffer(buffer, size))
                                   : rhi::BufferHandle{};
    if (buffer != VK_NULL_HANDLE && m_rhiDevice && !alias.IsValid())
        return {};
    ResourceHandle handle = CreateResource(name, ResourceType::Buffer);
    if (!Owns(handle)) {
        if (m_rhiDevice)
            m_rhiDevice->Release(alias);
        return handle;
    }

    auto &resource = m_resources[handle.id];
    resource.bufferDesc.byteSize = size;
    resource.isExternal = true;
    resource.graphLocalBuffer = graphLocal;
    resource.nativeBuffer = buffer;
    resource.rhiBuffer = alias;
    resource.concurrentQueueSharing = m_rhiDevice && m_rhiDevice->UsesConcurrentQueueSharing(alias);
    resource.bufferImportCount = 1;
    if (buffer != VK_NULL_HANDLE)
        m_importedBuffers.emplace(buffer, handle.id);

    return handle;
}

bool RenderGraph::RebindImportedBuffers(const std::vector<ImportedBufferBinding> &bindings)
{
    if (!m_compiled || !m_rhiDevice)
        return false;

    struct Replacement
    {
        ImportedBufferBinding binding;
        VkBuffer native;
        uint32_t imports = 1;
        rhi::BufferHandle registration;
    };
    std::unordered_map<uint32_t, Replacement> replacements;
    replacements.reserve(bindings.size());
    for (const auto &binding : bindings) {
        const auto native = m_rhiDevice->Resolve(binding.source);
        if (!Owns(binding.resource) || native == VK_NULL_HANDLE)
            return false;
        const auto [entry, inserted] =
            replacements.try_emplace(binding.resource.id, Replacement{binding, native, 1, {}});
        if (!inserted) {
            auto &group = entry->second;
            if (group.native != native || group.binding.writer != binding.writer)
                return false;
            ++group.imports;
            group.binding.graphLocal &= binding.graphLocal;
        }
    }

    auto imports = m_importedBuffers;
    for (const auto &[id, change] : replacements) {
        const auto &resource = m_resources[id];
        if (resource.type != ResourceType::Buffer || !resource.isExternal ||
            (change.binding.graphLocal != resource.graphLocalBuffer &&
             (resource.graphLocalBuffer || change.imports == resource.bufferImportCount)))
            return false;
        if (change.native == resource.nativeBuffer && change.binding.writer == m_initialResourceStates[id].queue)
            continue;
        rhi::BufferDesc current, next;
        if (change.imports != resource.bufferImportCount || !m_rhiDevice->GetBufferDesc(resource.rhiBuffer, current) ||
            !m_rhiDevice->GetBufferDesc(change.binding.source, next) || !SameImportedBufferLayout(current, next) ||
            resource.concurrentQueueSharing != m_rhiDevice->UsesConcurrentQueueSharing(change.binding.source) ||
            (!resource.concurrentQueueSharing && change.binding.writer != m_initialResourceStates[id].queue))
            return false;
        imports.erase(resource.nativeBuffer);
    }
    // Erase the old identities before testing the new ones so a two-slot swap
    // preserves the same alias partition. A merge or split needs a new plan.
    for (const auto &[id, change] : replacements) {
        const auto [entry, inserted] = imports.emplace(change.native, id);
        if (!inserted && entry->second != id)
            return false;
    }

    try {
        for (auto &[id, change] : replacements) {
            if (change.native != m_resources[id].nativeBuffer) {
                change.registration = m_rhiDevice->RegisterBuffer(change.binding.source);
                if (!change.registration.IsValid())
                    throw std::logic_error("A validated graph buffer could not be registered");
            }
        }
    } catch (...) {
        for (const auto &entry : replacements)
            m_rhiDevice->Release(entry.second.registration);
        throw;
    }
    m_importedBuffers.swap(imports);
    for (const auto &[id, change] : replacements) {
        auto &resource = m_resources[id];
        if (change.registration.IsValid()) {
            m_rhiDevice->Release(std::exchange(resource.rhiBuffer, change.registration));
            resource.nativeBuffer = change.native;
        }
        const auto &initial = m_initialResourceStates[id];
        if (change.registration.IsValid() || change.binding.writer != initial.queue)
            SetResourceInitialState(change.binding.resource, initial.layout, initial.accessMask, initial.stages,
                                    change.binding.writer);
    }
    return true;
}

ResourceHandle PassBuilder::Read(ResourceHandle handle, rhi::PipelineStage stages)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];

    ResourceAccess access;
    access.handle = handle;
    access.usage = ResourceUsage::Read | ResourceUsage::ShaderRead;
    access.stages = stages;
    access.access = rhi::Access::ShaderRead;
    access.layout = rhi::TextureLayout::ShaderReadOnly;

    pass.reads.push_back(access);

    return handle;
}

ResourceHandle PassBuilder::ReadSampledDepth(ResourceHandle handle, rhi::PipelineStage stages)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];

    ResourceAccess access;
    access.handle = handle;
    // ShaderRead is required so AllocateResources adds VK_IMAGE_USAGE_SAMPLED_BIT
    // to DepthStencil images; without it the GPU cannot sample the depth texture.
    access.usage = ResourceUsage::Read | ResourceUsage::DepthRead | ResourceUsage::ShaderRead;
    access.stages = stages;
    access.access = rhi::Access::ShaderRead;
    access.layout = rhi::TextureLayout::DepthStencilReadOnly;

    pass.reads.push_back(access);

    return handle;
}

void PassBuilder::PreservePreviousVersion(ResourceHandle handle)
{
    m_graph->m_passes[m_passId].reads.push_back({handle, ResourceUsage::Read | ResourceUsage::VersionDependency,
                                                 rhi::PipelineStage::None, rhi::Access::None,
                                                 rhi::TextureLayout::Undefined});
}

ResourceHandle PassBuilder::WriteColor(ResourceHandle handle, uint32_t attachmentIndex)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];

    // Keep the previous attachment version for loads and partial clears.
    PreservePreviousVersion(handle);

    ResourceAccess access;
    access.handle = newHandle;
    access.usage = ResourceUsage::Write | ResourceUsage::ColorOutput;
    access.stages = rhi::PipelineStage::ColorOutput;
    // LOAD and blending read the attachment even though this pass publishes
    // a new resource version. Include both sides of that attachment access.
    access.access = rhi::Access::ColorRead | rhi::Access::ColorWrite;
    access.layout = rhi::TextureLayout::ColorAttachment;

    pass.writes.push_back(access);

    // Ensure color outputs vector is large enough
    if (pass.colorOutputs.size() <= attachmentIndex) {
        pass.colorOutputs.resize(attachmentIndex + 1);
    }
    pass.colorOutputs[attachmentIndex] = newHandle;

    return newHandle;
}

ResourceHandle PassBuilder::WriteDepth(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];

    PreservePreviousVersion(handle);

    ResourceAccess access;
    access.handle = newHandle;
    access.usage = ResourceUsage::Write | ResourceUsage::DepthOutput;
    access.stages = rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth;
    // Depth testing and LOAD read the existing depth value before writing.
    access.access = rhi::Access::DepthRead | rhi::Access::DepthWrite;
    access.layout = rhi::TextureLayout::DepthStencilAttachment;

    pass.writes.push_back(access);
    pass.depthOutput = newHandle;

    return newHandle;
}

ResourceHandle PassBuilder::ReadDepth(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];

    ResourceAccess access;
    access.handle = handle;
    access.usage = ResourceUsage::Read | ResourceUsage::DepthRead;
    access.stages = rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth;
    access.access = rhi::Access::DepthRead;
    // Read-only depth: the render pass uses DEPTH_STENCIL_READ_ONLY_OPTIMAL
    // for both the subpass attachment and initialLayout/finalLayout.
    // The barrier must transition to this layout (not ATTACHMENT_OPTIMAL).
    access.layout = rhi::TextureLayout::DepthStencilReadOnly;

    pass.reads.push_back(access);
    pass.depthInput = handle;

    return handle; // No version bump â€” read-only
}

ResourceHandle PassBuilder::ReadWrite(ResourceHandle handle, rhi::PipelineStage stages)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];

    pass.reads.push_back({handle, ResourceUsage::Read, stages, rhi::Access::ShaderRead, rhi::TextureLayout::General});
    pass.writes.push_back(
        {newHandle, ResourceUsage::Write, stages, rhi::Access::ShaderWrite, rhi::TextureLayout::General});

    return newHandle;
}

ResourceHandle PassBuilder::ReadStorageBuffer(ResourceHandle handle, rhi::PipelineStage stages)
{
    return AddBufferRead(handle, ResourceUsage::Read | ResourceUsage::ShaderRead, stages, rhi::Access::ShaderRead);
}

ResourceHandle PassBuilder::AddBufferRead(ResourceHandle handle, ResourceUsage usage, rhi::PipelineStage stages,
                                          rhi::Access access)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type != ResourceType::Buffer)
        return handle;

    auto &pass = m_graph->m_passes[m_passId];
    // One buffer may be both indirect arguments and shader input in this pass.
    // Keep the union in one access so barriers and retained states cover every
    // consumer, independent of which binding was declared first.
    for (auto &read : pass.reads) {
        if (read.handle == handle && read.layout == rhi::TextureLayout::Undefined) {
            read.usage = read.usage | usage;
            read.stages = read.stages | stages;
            read.access = read.access | access;
            return handle;
        }
    }
    pass.reads.push_back({handle, usage, stages, access, rhi::TextureLayout::Undefined});
    return handle;
}

ResourceHandle PassBuilder::ReadUniformBuffer(ResourceHandle handle)
{
    return AddBufferRead(handle, ResourceUsage::Read | ResourceUsage::ShaderRead, rhi::PipelineStage::ComputeShader,
                         rhi::Access::UniformRead);
}

ResourceHandle PassBuilder::WriteStorageBuffer(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type != ResourceType::Buffer)
        return {};

    ResourceHandle next = m_graph->AdvanceResourceVersion(handle);
    if (!next.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];
    if (m_graph->m_resources[handle.id].graphLocalBuffer)
        PreservePreviousVersion(handle);
    pass.writes.push_back({next, ResourceUsage::Write, rhi::PipelineStage::ComputeShader, rhi::Access::ShaderWrite,
                           rhi::TextureLayout::Undefined});
    return next;
}

ResourceHandle PassBuilder::ReadStorageTexture(ResourceHandle handle)
{
    if (!m_graph->Owns(handle))
        return {};
    m_graph->m_passes[m_passId].reads.push_back(
        {handle, ResourceUsage::Read | ResourceUsage::Storage, rhi::PipelineStage::ComputeShader,
         rhi::Access::ShaderRead, rhi::TextureLayout::General});
    return handle;
}

ResourceHandle PassBuilder::WriteStorageTexture(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type == ResourceType::Buffer ||
        m_graph->m_resources[handle.id].type == ResourceType::RendererList) {
        return {};
    }

    ResourceHandle next = m_graph->AdvanceResourceVersion(handle);
    if (!next.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];
    PreservePreviousVersion(handle);
    pass.writes.push_back({next, ResourceUsage::Write | ResourceUsage::Storage, rhi::PipelineStage::ComputeShader,
                           rhi::Access::ShaderWrite, rhi::TextureLayout::General});
    return next;
}

ResourceHandle PassBuilder::ReadIndirectBuffer(ResourceHandle handle)
{
    return AddBufferRead(handle, ResourceUsage::Read | ResourceUsage::IndirectArgument,
                         rhi::PipelineStage::DrawIndirect, rhi::Access::IndirectRead);
}

ResourceHandle PassBuilder::ReadVertexBuffer(ResourceHandle handle)
{
    return AddBufferRead(handle, ResourceUsage::Read, rhi::PipelineStage::VertexInput, rhi::Access::VertexRead);
}

ResourceHandle PassBuilder::ReadRendererList(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type != ResourceType::RendererList)
        return handle;

    auto &pass = m_graph->m_passes[m_passId];
    pass.reads.push_back({handle, ResourceUsage::Read | ResourceUsage::RendererListRead, rhi::PipelineStage::None,
                          rhi::Access::None, rhi::TextureLayout::Undefined});
    pass.rendererListInputs.push_back(handle);
    return handle;
}

void PassBuilder::SkipCallbackWhenRendererListsEmpty(bool enabled)
{
    m_graph->m_passes[m_passId].skipCallbackWhenRendererListsEmpty = enabled;
}

void PassBuilder::SetDrawCondition(std::function<bool()> condition)
{
    m_graph->m_passes[m_passId].drawCondition = std::move(condition);
}

void PassBuilder::SetExecutionGate(std::function<bool()> gate)
{
    m_graph->m_passes[m_passId].executionGate = std::move(gate);
}

void PassBuilder::SetExecutionTiming(std::function<void(VkCommandBuffer, bool)> timing)
{
    m_graph->m_passes[m_passId].executionTiming = std::move(timing);
}

ResourceHandle PassBuilder::TransferRead(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];

    ResourceAccess access;
    access.handle = handle;
    access.usage = ResourceUsage::Read | ResourceUsage::Transfer;
    access.stages = rhi::PipelineStage::Transfer;
    access.access = rhi::Access::TransferRead;
    access.layout = rhi::TextureLayout::TransferSource;

    pass.reads.push_back(access);

    return handle;
}

ResourceHandle PassBuilder::TransferWrite(ResourceHandle handle, bool preservePreviousContents)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];
    if (preservePreviousContents || m_graph->m_resources[handle.id].graphLocalBuffer)
        PreservePreviousVersion(handle);

    ResourceAccess access;
    access.handle = newHandle;
    access.usage = ResourceUsage::Write | ResourceUsage::Transfer;
    if (!preservePreviousContents)
        access.usage = access.usage | ResourceUsage::Discard;
    access.stages = rhi::PipelineStage::Transfer;
    access.access = rhi::Access::TransferWrite;
    access.layout = rhi::TextureLayout::TransferDestination;

    pass.writes.push_back(access);

    return newHandle;
}

ResourceHandle PassBuilder::PrepareColorAttachment(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type == ResourceType::Buffer ||
        m_graph->m_resources[handle.id].type == ResourceType::RendererList) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];
    pass.reads.push_back({handle, ResourceUsage::Read, rhi::PipelineStage::ColorOutput, rhi::Access::ColorRead,
                          rhi::TextureLayout::ColorAttachment});
    return handle;
}

ResourceHandle PassBuilder::PrepareDepthStencilAttachment(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type == ResourceType::Buffer ||
        m_graph->m_resources[handle.id].type == ResourceType::RendererList) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];
    pass.reads.push_back({handle, ResourceUsage::Read, rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth,
                          rhi::Access::DepthRead, rhi::TextureLayout::DepthStencilAttachment});
    return handle;
}

ResourceHandle PassBuilder::PresentRead(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_resources[handle.id].type == ResourceType::Buffer ||
        m_graph->m_resources[handle.id].type == ResourceType::RendererList) {
        return handle;
    }

    auto &pass = m_graph->m_passes[m_passId];
    pass.reads.push_back({handle, ResourceUsage::Read | ResourceUsage::Present, rhi::PipelineStage::Bottom,
                          rhi::Access::MemoryRead, rhi::TextureLayout::Present});
    pass.hasSideEffect = true;
    return handle;
}

ResourceHandle PassBuilder::WriteResolve(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &pass = m_graph->m_passes[m_passId];
    pass.resolveOutput = newHandle;
    PreservePreviousVersion(handle);

    // Track as a write so dependency/lifetime analysis picks it up
    ResourceAccess access;
    access.handle = newHandle;
    access.usage = ResourceUsage::Write | ResourceUsage::ColorOutput;
    access.stages = rhi::PipelineStage::ColorOutput;
    access.access = rhi::Access::ColorWrite;
    access.layout = rhi::TextureLayout::ColorAttachment;
    pass.writes.push_back(access);

    return newHandle;
}

void PassBuilder::SetSideEffect(bool enabled)
{
    m_graph->m_passes[m_passId].hasSideEffect = enabled;
}

void PassBuilder::SetRenderArea(uint32_t width, uint32_t height)
{
    m_graph->m_passes[m_passId].renderArea = {width, height};
}

void PassBuilder::SetQueueRole(rhi::QueueRole queue)
{
    if (!m_graph || m_passId >= m_graph->m_passes.size() || queue == rhi::QueueRole::Count)
        return;
    auto &pass = m_graph->m_passes[m_passId];
    const bool compatible =
        queue == rhi::QueueRole::Graphics ||
        (queue == rhi::QueueRole::Compute && (pass.type == PassType::Compute || pass.type == PassType::Transfer)) ||
        (queue == rhi::QueueRole::Transfer && pass.type == PassType::Transfer);
    if (!compatible) {
        INXLOG_ERROR("RenderGraph pass '", pass.name, "' rejected incompatible queue override");
        return;
    }
    pass.queue = queue;
}

void PassBuilder::SetClearColor(float r, float g, float b, float a)
{
    auto &pass = m_graph->m_passes[m_passId];
    pass.clearColor = {{r, g, b, a}};
    pass.clearColorEnabled = true;
}

void PassBuilder::SetClearDepth(float depth, uint32_t stencil)
{
    auto &pass = m_graph->m_passes[m_passId];
    pass.clearDepth = {depth, stencil};
    pass.clearDepthEnabled = true;
}

} // namespace infernux::vk
