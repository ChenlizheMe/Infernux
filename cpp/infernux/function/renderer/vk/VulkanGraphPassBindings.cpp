#include "RenderStatisticsScope.h"
#include "RhiVulkanTypes.h"
#include "VulkanGraphBindings.h"
#include <algorithm>
#include <core/error/InxError.h>
#include <function/renderer/ProfileConfig.h>
#include <stdexcept>
#include <utility>

namespace infernux::vk
{
RenderContext::RenderContext(VkCommandBuffer cmdBuffer, VulkanGraphBindings *graph)
    : m_cmdBuffer(cmdBuffer), m_graph(graph)
{
    if (m_graph && m_graph->m_rhiDevice) {
        m_graphicsEncoder = m_graph->m_rhiDevice->MakeGraphicsCommandEncoder(m_graphicsCommandContext, cmdBuffer);
        m_computeEncoder = m_graph->m_rhiDevice->MakeComputeCommandEncoder(m_computeCommandContext, cmdBuffer);
        m_transferEncoder = m_graph->m_rhiDevice->MakeTransferCommandEncoder(m_transferCommandContext, cmdBuffer);
    }
}

void RenderContext::RecordSceneMeshUpload(uint64_t bytes) const noexcept
{
    if (auto *stats = RenderStatisticsScope::Current(m_cmdBuffer))
        stats->sceneMeshUploadBytes += bytes;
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
    if (!m_graph || m_activePassId == UINT32_MAX || m_activePassId >= m_graph->m_passBindings.size())
        return;
    const auto &pass = m_graph->m_program->Pass(m_activePassId);
    auto &profile = VulkanGraphBindings::s_particlePassProfiles[pass.name];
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

PassBuilder::PassBuilder(VulkanGraphBindings *graph, uint32_t passId) : m_graph(graph), m_passId(passId)
{
}

ResourceHandle PassBuilder::CreateTexture(const std::string &name, uint32_t width, uint32_t height, VkFormat format,
                                          VkSampleCountFlagBits samples)
{
    return m_graph->RegisterTransientTexture(name, width, height, format, samples);
}

ResourceHandle PassBuilder::CreateDepthStencil(const std::string &name, uint32_t width, uint32_t height,
                                               VkFormat format, VkSampleCountFlagBits samples)
{
    auto declaration = m_graph->DescribeTexture(name, width, height, format, samples);
    declaration.type = ResourceType::DepthStencil;
    declaration.texture.usage = rhi::TextureUsageFlags::DepthStencilAttachment;
    declaration.transientAttachment = true;
    return m_graph->AppendResource(std::move(declaration));
}

ResourceHandle PassBuilder::CreateBuffer(const std::string &name, uint64_t size, rhi::BufferUsageFlags usage)
{
    return m_graph->RegisterTransientBuffer(name, size, usage);
}

ResourceHandle PassBuilder::ImportTexture(const std::string &name, VkImage image, VkImageView view, VkFormat format,
                                          uint32_t width, uint32_t height)
{
    auto declaration = m_graph->DescribeTexture(name, width, height, format, VK_SAMPLE_COUNT_1_BIT);
    declaration.imported = true;
    VulkanGraphResourceBinding resource;
    resource.externalImage = image;
    resource.externalView = view;
    resource.rhiView =
        m_graph->m_rhiDevice ? m_graph->m_rhiDevice->RegisterTextureView(view) : rhi::TextureViewHandle{};
    resource.rhiTexture = m_graph->m_rhiDevice ? m_graph->m_rhiDevice->RegisterTexture(image) : rhi::TextureHandle{};

    return m_graph->AppendResource(std::move(declaration), std::move(resource));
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

ResourceHandle VulkanGraphBindings::ImportBuffer(const std::string &name, rhi::BufferHandle buffer, uint64_t size,
                                                 bool graphLocal)
{
    if (!buffer.IsValid() || size == 0 || !m_rhiDevice)
        return {};
    return ImportBufferAlias(name, m_rhiDevice->Resolve(buffer), size, buffer, graphLocal);
}

ResourceHandle VulkanGraphBindings::ImportBufferAlias(const std::string &name, VkBuffer buffer, VkDeviceSize size,
                                                      rhi::BufferHandle source, bool graphLocal)
{
    rhi::BufferDesc sourceDesc;
    if (source.IsValid() &&
        (buffer == VK_NULL_HANDLE || !m_rhiDevice->GetBufferDesc(source, sourceDesc) || size > sourceDesc.byteSize))
        return {};
    auto &imports = m_program->BufferImports();
    const auto storage = GraphBufferStorageIdentity(buffer);
    const auto resourceId = imports.Find(storage);
    if (resourceId != GraphResourceHandle::InvalidId) {
        auto &resource = m_resourceBindings[resourceId];
        auto &declaration = m_program->Resource(resourceId);
        if (source.IsValid() && declaration.buffer.byteSize > sourceDesc.byteSize)
            return {};
        rhi::BufferDesc currentDesc;
        const bool sameFacts = source.IsValid() && m_rhiDevice->GetBufferDesc(resource.rhiBuffer, currentDesc) &&
                               SameGraphBufferImportLayout(currentDesc, sourceDesc) &&
                               m_rhiDevice->UsesConcurrentQueueSharing(resource.rhiBuffer) ==
                                   m_rhiDevice->UsesConcurrentQueueSharing(source);
        if (size > declaration.buffer.byteSize || (source.IsValid() && !sameFacts)) {
            if (m_rhiDevice) {
                const auto alias =
                    source.IsValid() ? m_rhiDevice->RegisterBuffer(source) : m_rhiDevice->RegisterBuffer(buffer, size);
                if (!alias.IsValid())
                    return {};
                m_rhiDevice->Release(resource.rhiBuffer);
                resource.rhiBuffer = alias;
                declaration.concurrentQueueSharing = m_rhiDevice->UsesConcurrentQueueSharing(alias);
            }
            declaration.buffer.byteSize = std::max(declaration.buffer.byteSize, size);
        }
        declaration.graphLocalBuffer &= graphLocal;
        ++resource.bufferImportCount;
        imports.Bind(storage, resourceId);
        return m_program->ResourceVersions().Latest(resourceId);
    }

    const auto alias = m_rhiDevice ? (source.IsValid() ? m_rhiDevice->RegisterBuffer(source)
                                                       : m_rhiDevice->RegisterBuffer(buffer, size))
                                   : rhi::BufferHandle{};
    if (buffer != VK_NULL_HANDLE && m_rhiDevice && !alias.IsValid())
        return {};
    GraphResourceDeclaration declaration{name, ResourceType::Buffer, m_deviceId};
    declaration.buffer.byteSize = size;
    declaration.imported = true;
    declaration.graphLocalBuffer = graphLocal;
    declaration.concurrentQueueSharing = m_rhiDevice && m_rhiDevice->UsesConcurrentQueueSharing(alias);
    VulkanGraphResourceBinding resource;
    resource.nativeBuffer = buffer;
    resource.rhiBuffer = alias;
    resource.bufferImportCount = 1;
    const auto handle = AppendResource(std::move(declaration), std::move(resource));
    imports.Bind(storage, handle.id);

    return handle;
}

bool VulkanGraphBindings::RebindImportedBuffers(const std::vector<ImportedBufferBinding> &bindings)
{
    if (!m_program || !m_program->IsCompiled() || !m_rhiDevice)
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

    std::vector<GraphResourceImports::Rebind> storageChanges;
    for (const auto &[id, change] : replacements) {
        const auto &resource = m_resourceBindings[id];
        const auto &declaration = m_program->Resource(id);
        if (declaration.type != ResourceType::Buffer || !declaration.imported ||
            (change.binding.graphLocal != declaration.graphLocalBuffer &&
             (declaration.graphLocalBuffer || change.imports == resource.bufferImportCount)))
            return false;
        if (change.native == resource.nativeBuffer && change.binding.writer == m_program->InitialStates()[id].queue)
            continue;
        rhi::BufferDesc current, next;
        if (change.imports != resource.bufferImportCount || !m_rhiDevice->GetBufferDesc(resource.rhiBuffer, current) ||
            !m_rhiDevice->GetBufferDesc(change.binding.source, next) || !SameGraphBufferImportLayout(current, next) ||
            declaration.concurrentQueueSharing != m_rhiDevice->UsesConcurrentQueueSharing(change.binding.source) ||
            (!declaration.concurrentQueueSharing && change.binding.writer != m_program->InitialStates()[id].queue))
            return false;
        if (change.native != resource.nativeBuffer)
            storageChanges.push_back({id, GraphBufferStorageIdentity(resource.nativeBuffer),
                                      GraphBufferStorageIdentity(change.native), change.imports});
    }
    auto &imports = m_program->BufferImports();
    GraphResourceImports rebound;
    const bool changesStorage = !storageChanges.empty();
    if (changesStorage && !imports.PrepareRebind(std::move(storageChanges), rebound))
        return false;

    try {
        for (auto &[id, change] : replacements) {
            if (change.native != m_resourceBindings[id].nativeBuffer) {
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
    if (changesStorage)
        imports = std::move(rebound);
    for (const auto &[id, change] : replacements) {
        auto &resource = m_resourceBindings[id];
        const bool allocationChanged = change.registration.IsValid();
        if (allocationChanged) {
            m_rhiDevice->Release(std::exchange(resource.rhiBuffer, change.registration));
            resource.nativeBuffer = change.native;
        }
        const auto &initial = m_program->InitialStates()[id];
        if (change.binding.writer != initial.queue)
            SetResourceInitialState(change.binding.resource, initial.layout, initial.accessMask, initial.stages,
                                    change.binding.writer);
        else if (allocationChanged)
            m_program->States()[id] = initial;
    }
    return true;
}

ResourceHandle PassBuilder::Read(ResourceHandle handle, rhi::PipelineStage stages)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    AddRead(DescribeGraphSampledRead(handle, false, stages));

    return handle;
}

ResourceHandle PassBuilder::ReadSampledDepth(ResourceHandle handle, rhi::PipelineStage stages)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    AddRead(DescribeGraphSampledRead(handle, true, stages));

    return handle;
}

void PassBuilder::AddRead(ResourceAccess access)
{
    m_graph->m_program->Declarations()[m_passId].reads.push_back(access);
}

void PassBuilder::AddWrite(ResourceAccess access)
{
    m_graph->m_program->Declarations()[m_passId].writes.push_back(access);
}

void PassBuilder::PreservePreviousVersion(ResourceHandle handle)
{
    AddRead({handle, ResourceUsage::Read | ResourceUsage::VersionDependency});
}

ResourceHandle PassBuilder::WriteColor(ResourceHandle handle, uint32_t attachmentIndex)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &raster = m_graph->m_program->DeclareRasterPass(m_passId);

    m_graph->m_program->DeclareRasterAttachmentWrite(m_passId, handle, newHandle, GraphRasterAccess::Color);

    // Ensure color outputs vector is large enough
    if (raster.colors.size() <= attachmentIndex) {
        raster.colors.resize(attachmentIndex + 1);
    }
    raster.colors[attachmentIndex] = m_graph->m_program->RasterTarget(newHandle);

    return newHandle;
}

ResourceHandle PassBuilder::ClearColorForRecording(ResourceHandle handle)
{
    const auto output = m_graph->Owns(handle) ? m_graph->AdvanceResourceVersion(handle) : ResourceHandle{};
    if (output.IsValid())
        AddWrite({output, ResourceUsage::Write | ResourceUsage::ColorOutput, rhi::PipelineStage::ColorOutput,
                  rhi::Access::ColorWrite, rhi::TextureLayout::ColorAttachment});
    return output;
}

ResourceHandle PassBuilder::WriteDepth(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return {};
    }

    ResourceHandle newHandle = m_graph->AdvanceResourceVersion(handle);
    if (!newHandle.IsValid())
        return {};

    auto &raster = m_graph->m_program->DeclareRasterPass(m_passId);

    m_graph->m_program->DeclareRasterAttachmentWrite(m_passId, handle, newHandle, GraphRasterAccess::Depth);
    raster.depthOutput = m_graph->m_program->RasterTarget(newHandle);

    return newHandle;
}

ResourceHandle PassBuilder::ReadDepth(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    auto &raster = m_graph->m_program->DeclareRasterPass(m_passId);

    AddRead(DescribeGraphRasterAccess(handle, GraphRasterAccess::ReadOnlyDepth));
    raster.depthInput = m_graph->m_program->RasterTarget(handle);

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

    AddRead({handle, ResourceUsage::Read, stages, rhi::Access::ShaderRead, rhi::TextureLayout::General});
    AddWrite({newHandle, ResourceUsage::Write, stages, rhi::Access::ShaderWrite, rhi::TextureLayout::General});

    return newHandle;
}

ResourceHandle PassBuilder::ReadStorageBuffer(ResourceHandle handle, rhi::PipelineStage stages)
{
    return AddBufferRead(handle, ResourceUsage::Read | ResourceUsage::ShaderRead, stages, rhi::Access::ShaderRead);
}

ResourceHandle PassBuilder::AddBufferRead(ResourceHandle handle, ResourceUsage usage, rhi::PipelineStage stages,
                                          rhi::Access access)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type != ResourceType::Buffer)
        return handle;

    DeclareGraphBufferRead(m_graph->m_program->Declarations()[m_passId], {handle, usage, stages, access});
    return handle;
}

ResourceHandle PassBuilder::ReadUniformBuffer(ResourceHandle handle)
{
    return AddBufferRead(handle, ResourceUsage::Read | ResourceUsage::ShaderRead, rhi::PipelineStage::ComputeShader,
                         rhi::Access::UniformRead);
}

ResourceHandle PassBuilder::ReadComputeBuffer(ResourceHandle handle, rhi::Access access, rhi::PipelineStage stages)
{
    return AddBufferRead(handle, DescribeGraphBufferAccess(handle, access, stages).usage, stages, access);
}

ResourceHandle PassBuilder::WriteStorageBuffer(ResourceHandle handle)
{
    return WriteBuffer(handle, rhi::Access::ShaderWrite, rhi::PipelineStage::ComputeShader, false);
}

ResourceHandle PassBuilder::WriteBuffer(ResourceHandle handle, rhi::Access access, rhi::PipelineStage stages,
                                        bool preservePreviousContents)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type != ResourceType::Buffer)
        return {};

    ResourceHandle next = m_graph->AdvanceResourceVersion(handle);
    if (!next.IsValid())
        return {};

    if (preservePreviousContents || m_graph->m_program->Resource(handle.id).graphLocalBuffer)
        PreservePreviousVersion(handle);
    AddWrite(DescribeGraphBufferAccess(next, access, stages, true));
    return next;
}

ResourceHandle PassBuilder::ReadStorageTexture(ResourceHandle handle)
{
    if (!m_graph->Owns(handle))
        return {};
    AddRead({handle, ResourceUsage::Read | ResourceUsage::Storage, rhi::PipelineStage::ComputeShader,
             rhi::Access::ShaderRead, rhi::TextureLayout::General});
    return handle;
}

ResourceHandle PassBuilder::WriteStorageTexture(ResourceHandle handle, bool preservePreviousContents)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type == ResourceType::Buffer ||
        m_graph->m_program->Resource(handle.id).type == ResourceType::RendererList) {
        return {};
    }

    ResourceHandle next = m_graph->AdvanceResourceVersion(handle);
    if (!next.IsValid())
        return {};

    if (preservePreviousContents)
        PreservePreviousVersion(handle);
    auto usage = ResourceUsage::Write | ResourceUsage::Storage;
    if (!preservePreviousContents)
        usage = usage | ResourceUsage::Discard;
    AddWrite({next, usage, rhi::PipelineStage::ComputeShader, rhi::Access::ShaderWrite, rhi::TextureLayout::General});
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
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type != ResourceType::RendererList)
        return handle;

    auto &pass = m_graph->m_passBindings[m_passId];
    AddRead({handle, ResourceUsage::Read | ResourceUsage::RendererListRead});
    pass.rendererListInputs.push_back(handle);
    return handle;
}

void PassBuilder::SkipCallbackWhenRendererListsEmpty(bool enabled)
{
    m_graph->m_passBindings[m_passId].skipCallbackWhenRendererListsEmpty = enabled;
}

void PassBuilder::SetDrawCondition(std::function<bool()> condition)
{
    m_graph->m_program->PassWork(m_passId).drawCondition = std::move(condition);
}

void PassBuilder::SetExecutionGate(std::function<bool()> gate)
{
    auto &executionGate = m_graph->m_program->PassWork(m_passId).executionGate;
    executionGate =
        gate ? [gate = std::move(gate)](const void *) { return gate(); } : std::function<bool(const void *)>{};
}

ResourceHandle PassBuilder::TransferRead(ResourceHandle handle)
{
    if (!m_graph->Owns(handle)) {
        return handle;
    }

    ResourceAccess access;
    access.resource = handle;
    access.usage = ResourceUsage::Read | ResourceUsage::Transfer;
    access.stages = rhi::PipelineStage::Transfer;
    access.access = rhi::Access::TransferRead;
    access.layout = rhi::TextureLayout::TransferSource;

    AddRead(access);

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

    if (preservePreviousContents || m_graph->m_program->Resource(handle.id).graphLocalBuffer)
        PreservePreviousVersion(handle);

    ResourceAccess access;
    access.resource = newHandle;
    access.usage = ResourceUsage::Write | ResourceUsage::Transfer;
    if (!preservePreviousContents)
        access.usage = access.usage | ResourceUsage::Discard;
    access.stages = rhi::PipelineStage::Transfer;
    access.access = rhi::Access::TransferWrite;
    access.layout = rhi::TextureLayout::TransferDestination;

    AddWrite(access);

    return newHandle;
}

ResourceHandle PassBuilder::PrepareColorAttachment(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type == ResourceType::Buffer ||
        m_graph->m_program->Resource(handle.id).type == ResourceType::RendererList) {
        return handle;
    }

    AddRead({handle, ResourceUsage::Read, rhi::PipelineStage::ColorOutput, rhi::Access::ColorRead,
             rhi::TextureLayout::ColorAttachment});
    return handle;
}

ResourceHandle PassBuilder::PrepareDepthStencilAttachment(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type == ResourceType::Buffer ||
        m_graph->m_program->Resource(handle.id).type == ResourceType::RendererList) {
        return handle;
    }

    AddRead({handle, ResourceUsage::Read, rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth,
             rhi::Access::DepthRead, rhi::TextureLayout::DepthStencilAttachment});
    return handle;
}

ResourceHandle PassBuilder::PresentRead(ResourceHandle handle)
{
    if (!m_graph->Owns(handle) || m_graph->m_program->Resource(handle.id).type == ResourceType::Buffer ||
        m_graph->m_program->Resource(handle.id).type == ResourceType::RendererList) {
        return handle;
    }

    AddRead({handle, ResourceUsage::Read | ResourceUsage::Present, rhi::PipelineStage::Bottom, rhi::Access::MemoryRead,
             rhi::TextureLayout::Present});
    SetSideEffect();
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

    auto &raster = m_graph->m_program->DeclareRasterPass(m_passId);
    raster.resolveOutput = m_graph->m_program->RasterTarget(newHandle);
    m_graph->m_program->DeclareRasterAttachmentWrite(m_passId, handle, newHandle, GraphRasterAccess::Resolve);

    return newHandle;
}

void PassBuilder::SetSideEffect(bool enabled)
{
    m_graph->m_program->Declarations()[m_passId].sideEffect = enabled;
}

void PassBuilder::SetRenderArea(uint32_t width, uint32_t height)
{
    auto &description = m_graph->m_program->DeclareRasterPass(m_passId).description;
    description.width = width;
    description.height = height;
}

void PassBuilder::SetQueueRole(rhi::QueueRole queue)
{
    if (!m_graph || m_passId >= m_graph->m_passBindings.size() || queue == rhi::QueueRole::Count)
        return;
    const auto &pass = m_graph->m_program->Pass(m_passId);
    const bool compatible =
        queue == rhi::QueueRole::Graphics ||
        (queue == rhi::QueueRole::Compute && (pass.type == PassType::Compute || pass.type == PassType::Copy)) ||
        (queue == rhi::QueueRole::Transfer && pass.type == PassType::Copy);
    if (!compatible) {
        INXLOG_ERROR("VulkanGraphBindings pass '", pass.name, "' rejected incompatible queue override");
        return;
    }
    m_graph->m_program->Declarations()[m_passId].queue = static_cast<uint8_t>(queue);
}

void PassBuilder::SetClearColor(float r, float g, float b, float a)
{
    auto &description = m_graph->m_program->DeclareRasterPass(m_passId).description;
    for (auto &color : description.colors) {
        color.clear = {r, g, b, a};
        color.load = rhi::AttachmentLoad::Clear;
    }
}

void PassBuilder::DiscardPreviousColor()
{
    auto &description = m_graph->m_program->DeclareRasterPass(m_passId).description;
    for (auto &color : description.colors)
        color.load = rhi::AttachmentLoad::Discard;
}

void PassBuilder::SetClearDepth(float depth, uint32_t stencil)
{
    auto &attachment = m_graph->m_program->DeclareRasterPass(m_passId).description.depth;
    attachment.clear = depth;
    attachment.clearStencil = stencil;
    attachment.load = rhi::AttachmentLoad::Clear;
}

} // namespace infernux::vk
