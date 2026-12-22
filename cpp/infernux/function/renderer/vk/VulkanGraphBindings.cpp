/**
 * @file VulkanGraphBindings.cpp
 * @brief VulkanGraphBindings lifecycle, Compile/Execute
 *        orchestration, and resource resolution.
 *
 * Compilation internals (culling, sorting, allocation, barriers, caching) are in
 * RenderGraphCompile.cpp.
 */

#include "VulkanGraphBindings.h"
#include "GpuPassTiming.h"
#include "GpuTimestampQueries.h"
#include "RenderStatisticsScope.h"
#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"
#include "VulkanQueueManager.h"
#include <core/error/InxError.h>
#include <function/renderer/ProfileConfig.h>
#include <function/renderer/RenderGraphRaster.h>
#include <function/renderer/host/RendererBackendHost.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace infernux
{
namespace vk
{

namespace
{
thread_local RenderStatisticsScope *activeStatistics = nullptr;

constexpr size_t QueueRoleIndex(rhi::QueueRole role) noexcept
{
    return static_cast<size_t>(role);
}

} // namespace

RenderStatisticsScope::RenderStatisticsScope(VkCommandBuffer commands, rhi::RenderStatistics *stats) noexcept
    : m_previous(activeStatistics), m_commands(commands), m_stats(stats)
{
    activeStatistics = this;
}

RenderStatisticsScope::~RenderStatisticsScope()
{
    activeStatistics = m_previous;
}

rhi::RenderStatistics *RenderStatisticsScope::Current(VkCommandBuffer commands) noexcept
{
    return activeStatistics && activeStatistics->m_commands == commands ? activeStatistics->m_stats : nullptr;
}

#if INFERNUX_FRAME_PROFILE
VulkanGraphBindings::ExecuteProfileSnapshot VulkanGraphBindings::GetExecuteProfileSnapshot()
{
    return s_executeProfile;
}

std::vector<VulkanGraphBindings::PassCallbackProfileEntry>
VulkanGraphBindings::GetTopCallbackProfiles(size_t maxEntries)
{
    std::vector<PassCallbackProfileEntry> result;
    result.reserve(s_callbackProfiles.size());
    for (const auto &entry : s_callbackProfiles) {
        result.push_back(entry.second);
    }

    std::sort(result.begin(), result.end(), [](const PassCallbackProfileEntry &a, const PassCallbackProfileEntry &b) {
        if (a.totalMs != b.totalMs)
            return a.totalMs > b.totalMs;
        return a.name < b.name;
    });

    if (result.size() > maxEntries) {
        result.resize(maxEntries);
    }
    return result;
}

VulkanGraphBindings::PassCallbackProfileEntry VulkanGraphBindings::GetCallbackProfile(std::string_view name)
{
    const auto it = s_callbackProfiles.find(std::string(name));
    return it == s_callbackProfiles.end() ? PassCallbackProfileEntry{} : it->second;
}

std::vector<VulkanGraphBindings::ViewPassProfileEntry> VulkanGraphBindings::GetViewPassProfiles()
{
    std::vector<ViewPassProfileEntry> result;
    result.reserve(s_viewPassProfiles.size());
    for (const auto &[key, profile] : s_viewPassProfiles)
        result.push_back(profile);
    std::sort(result.begin(), result.end(), [](const auto &left, const auto &right) {
        return left.view != right.view ? left.view < right.view : left.pass < right.pass;
    });
    return result;
}

void VulkanGraphBindings::AccumulateGpuTimes(const rhi::GpuTimestampFrame &frame)
{
    for (uint32_t i = 0; i < frame.sampleCount; ++i) {
        const auto &sample = frame.samples[i];
        const auto it = s_viewPassProfiles.find(std::string(sample.Name()));
        if (it != s_viewPassProfiles.end()) {
            it->second.gpuMs += sample.milliseconds;
            ++it->second.gpuSamples;
        }
    }
}

std::vector<VulkanGraphBindings::ParticlePassProfileEntry>
VulkanGraphBindings::GetParticlePassProfiles(size_t maxEntries)
{
    std::vector<ParticlePassProfileEntry> result;
    result.reserve(s_particlePassProfiles.size());
    for (const auto &entry : s_particlePassProfiles)
        result.push_back(entry.second);

    std::sort(result.begin(), result.end(), [](const ParticlePassProfileEntry &a, const ParticlePassProfileEntry &b) {
        if (a.workgroups != b.workgroups)
            return a.workgroups > b.workgroups;
        if (a.inputCount != b.inputCount)
            return a.inputCount > b.inputCount;
        return a.name < b.name;
    });
    if (result.size() > maxEntries)
        result.resize(maxEntries);
    return result;
}

void VulkanGraphBindings::ResetExecuteProfileSnapshot()
{
    s_executeProfile = {};
    s_callbackProfiles.clear();
    s_viewPassProfiles.clear();
    s_particlePassProfiles.clear();
}

void VulkanGraphBindings::RecordParticleDispatch(uint32_t passId, uint32_t groupCountX, uint32_t groupCountY,
                                                 uint32_t groupCountZ, uint64_t inputCount, bool indirect)
{
    if (passId >= m_passBindings.size())
        return;
    const auto &pass = m_program->Pass(passId);
    if (pass.name.find("GpuParticle") == std::string::npos)
        return;

    auto &profile = s_particlePassProfiles[pass.name];
    profile.name = pass.name;
    ++profile.dispatchCalls;
    if (indirect)
        ++profile.indirectDispatchCalls;
    else
        ++profile.directDispatchCalls;
    profile.workgroups += static_cast<uint64_t>(groupCountX) * groupCountY * groupCountZ;
    profile.inputCount += inputCount;
}
#endif

// ============================================================================
// VulkanGraphBindings Implementation
// ============================================================================

VulkanGraphBindings::VulkanGraphBindings(RhiRenderGraphProgram &program) : m_program(&program)
{
}

VulkanGraphBindings::~VulkanGraphBindings()
{
    Destroy();
}

VulkanGraphBindings::VulkanGraphBindings(VulkanGraphBindings &&other) noexcept
    : m_context(std::exchange(other.m_context, nullptr)),
      m_deviceId(std::exchange(other.m_deviceId, rhi::InvalidDeviceId)),
      m_renderViewId(std::exchange(other.m_renderViewId, rhi::InvalidRenderViewId)),
      m_rhiDevice(std::exchange(other.m_rhiDevice, nullptr)),
      m_deletionQueue(std::exchange(other.m_deletionQueue, nullptr)), m_passBindings(std::move(other.m_passBindings)),
      m_resourceBindings(std::move(other.m_resourceBindings)), m_program(std::exchange(other.m_program, nullptr)),
      m_backbuffer(other.m_backbuffer), m_output(other.m_output)
{
    other.m_backbuffer = {};
    other.m_output = {};
}

VulkanGraphBindings &VulkanGraphBindings::operator=(VulkanGraphBindings &&other) noexcept
{
    if (this != &other) {
        Destroy();

        m_context = std::exchange(other.m_context, nullptr);
        m_deviceId = std::exchange(other.m_deviceId, rhi::InvalidDeviceId);
        m_renderViewId = std::exchange(other.m_renderViewId, rhi::InvalidRenderViewId);
        m_rhiDevice = std::exchange(other.m_rhiDevice, nullptr);
        m_deletionQueue = std::exchange(other.m_deletionQueue, nullptr);
        m_passBindings = std::move(other.m_passBindings);
        m_resourceBindings = std::move(other.m_resourceBindings);
        m_program = std::exchange(other.m_program, nullptr);
        m_backbuffer = other.m_backbuffer;
        m_output = other.m_output;

        other.m_backbuffer = {};
        other.m_output = {};
    }
    return *this;
}

void VulkanGraphBindings::Initialize(VkDeviceContext *context, GpuRetirementQueue *deletionQueue,
                                     const VulkanQueueManager *queueManager)
{
    RetireReusableImages();
    if (!m_program)
        throw std::logic_error("Vulkan graph bindings require an RHI program");
    m_context = context;
    m_deviceId = context ? context->GetDeviceId() : rhi::InvalidDeviceId;
    m_rhiDevice = context ? &context->GetRhiDevice() : nullptr;
    m_deletionQueue = deletionQueue;
    if (context && !m_rhiDevice->SupportsExplicitResourceBarriers())
        throw std::runtime_error("VulkanGraphBindings requires Vulkan Synchronization2");

    std::array<NativeQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)> topology{};
    if (queueManager && context && queueManager->GetDeviceId() == context->GetDeviceId()) {
        for (const rhi::QueueRole role :
             {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer, rhi::QueueRole::Present}) {
            const auto snapshot = queueManager->GetSnapshot(role);
            topology[QueueRoleIndex(role)] = {snapshot.family, snapshot.nativeLane};
        }
    } else if (context) {
        const auto &indices = context->GetQueueIndices();
        const uint32_t graphicsFamily = indices.graphicsFamily.value_or(0);
        const uint32_t computeFamily = indices.computeFamily.value_or(graphicsFamily);
        const uint32_t transferFamily = indices.transferFamily.value_or(graphicsFamily);
        const uint32_t presentFamily = indices.presentFamily.value_or(graphicsFamily);
        const std::array<VkQueue, static_cast<size_t>(rhi::QueueRole::Count)> queues = {
            context->GetGraphicsQueue(), context->GetComputeQueue(), context->GetTransferQueue(),
            context->GetPresentQueue()};
        const std::array<uint32_t, static_cast<size_t>(rhi::QueueRole::Count)> families = {
            graphicsFamily, computeFamily, transferFamily, presentFamily};
        uint32_t nextLane = 0;
        for (size_t roleIndex = 0; roleIndex < queues.size(); ++roleIndex) {
            if (queues[roleIndex] == VK_NULL_HANDLE)
                continue;
            uint32_t lane = UINT32_MAX;
            for (size_t previous = 0; previous < roleIndex; ++previous) {
                if (queues[previous] == queues[roleIndex]) {
                    lane = topology[previous].lane;
                    break;
                }
            }
            if (lane == UINT32_MAX)
                lane = nextLane++;
            topology[roleIndex] = {families[roleIndex], lane};
        }
    }
    SetQueueTopology(topology);
}

void VulkanGraphBindings::SetQueueTopology(
    const std::array<NativeQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)> &topology)
{
    m_program->SetTopology(topology);
}

void VulkanGraphBindings::SetRenderView(const rhi::RenderViewContext &view)
{
    if (view.device != rhi::InvalidDeviceId && m_deviceId != rhi::InvalidDeviceId && view.device != m_deviceId) {
        INXLOG_ERROR("VulkanGraphBindings: render view belongs to device ", view.device,
                     " but graph belongs to device ", m_deviceId);
        return;
    }
    m_renderViewId = view.id;
}

void VulkanGraphBindings::Reset()
{
    if (m_context)
        m_program->RetainReusableImages();
    FreeResources();
    m_passBindings.clear();
    m_resourceBindings.clear();
    if (m_program)
        m_program->ResetDeclarations();
    m_backbuffer = {};
    m_output = {};
}

void VulkanGraphBindings::Destroy()
{
    FreeResources();
    RetireReusableImages();
    if (m_program)
        m_program->StructureCompiler() = {};

    m_passBindings.clear();
    m_resourceBindings.clear();
    if (m_program)
        m_program->ResetDeclarations();
    m_context = nullptr;
    m_deviceId = rhi::InvalidDeviceId;
    m_renderViewId = rhi::InvalidRenderViewId;
    m_rhiDevice = nullptr;
    m_deletionQueue = nullptr;
}

PassHandle VulkanGraphBindings::AddPass(const std::string &name, PassSetupCallback setup)
{
    return AddNativePass(name, PassType::Raster, setup);
}

PassHandle VulkanGraphBindings::AddComputePass(const std::string &name, PassSetupCallback setup)
{
    return AddNativePass(name, PassType::Compute, setup);
}

PassHandle VulkanGraphBindings::AddNativePass(const std::string &name, PassType type, const PassSetupCallback &setup)
{
    const auto handle = m_program->AddPass({name, type, m_deviceId, m_renderViewId});
    m_passBindings.emplace_back();
    (void)m_program->DeclarePassWork(handle.id);
    if (!setup)
        return handle;

    PassBuilder builder(this, handle.id);
    if (auto callback = setup(builder))
        m_program->PassWork(handle.id).commands =
            GraphPassWork::AdapterCommands([callback = std::move(callback)](const GraphPassCommandsContext &context) {
                callback(*static_cast<RenderContext *>(context.adapter));
            });
    return handle;
}

PassHandle VulkanGraphBindings::AddComputeWorkPass(const std::string &name, ComputeWorkSetupCallback setup)
{
    rhi::ComputePassExecuteCallback callback;
    const auto handle = AddComputePass(name, [&](PassBuilder &builder) {
        callback = setup(builder);
        return PassExecuteCallback{};
    });
    m_program->PassWork(handle.id).commands = std::move(callback);
    return handle;
}

PassHandle VulkanGraphBindings::AddRecordedPass(const std::string &name, RecordedPassSetupCallback setup)
{
    std::function<void(const rhi::CommandEncoder &)> callback;
    const auto handle = AddPass(name, [&](PassBuilder &builder) {
        callback = setup(builder);
        return PassExecuteCallback{};
    });
    m_program->PassWork(handle.id).commands = std::move(callback);
    return handle;
}

void VulkanGraphBindings::SetSubmissionBoundaryBefore(PassHandle pass)
{
    if (!Owns(pass) || pass.id >= m_passBindings.size()) {
        INXLOG_ERROR("VulkanGraphBindings::SetSubmissionBoundaryBefore rejected a foreign pass handle");
        return;
    }
    m_program->Declarations()[pass.id].submissionBoundary = true;
}

void VulkanGraphBindings::AddPassDependency(PassHandle later, PassHandle earlier)
{
    if (!Owns(later) || !Owns(earlier) || later.id >= m_passBindings.size() || earlier.id >= m_passBindings.size()) {
        INXLOG_ERROR("VulkanGraphBindings::AddPassDependency rejected a foreign pass handle");
        return;
    }
    if (later.id == earlier.id) {
        INXLOG_ERROR("VulkanGraphBindings::AddPassDependency rejected a self-dependency on pass ", later.id);
        return;
    }
    m_program->AddDependency(later.id, earlier.id);
}

PassHandle VulkanGraphBindings::AddTransferPass(const std::string &name, PassSetupCallback setup)
{
    return AddNativePass(name, PassType::Copy, setup);
}

PassHandle VulkanGraphBindings::AddPresentPass(const std::string &name, PassSetupCallback setup)
{
    return AddNativePass(name, PassType::Present, setup);
}

ResourceHandle VulkanGraphBindings::SetBackbuffer(VkImage image, VkImageView view, VkFormat format, uint32_t width,
                                                  uint32_t height, VkSampleCountFlagBits samples,
                                                  rhi::TextureLayout initialLayout)
{
    auto declaration = DescribeTexture("Backbuffer", width, height, format, samples);
    declaration.imported = true;
    const auto graphicsBinding = m_program->Topology()[QueueRoleIndex(rhi::QueueRole::Graphics)];
    const auto presentBinding = m_program->Topology()[QueueRoleIndex(rhi::QueueRole::Present)];
    declaration.concurrentQueueSharing =
        graphicsBinding.IsValid() && presentBinding.IsValid() && graphicsBinding.family != presentBinding.family;
    VulkanGraphResourceBinding resource;
    resource.externalImage = image;
    resource.externalView = view;
    resource.rhiView = m_rhiDevice ? m_rhiDevice->RegisterTextureView(view) : rhi::TextureViewHandle{};
    resource.rhiTexture = m_rhiDevice ? m_rhiDevice->RegisterTexture(image) : rhi::TextureHandle{};

    const auto handle = AppendResource(std::move(declaration), std::move(resource));
    m_backbuffer = handle;

    ResourceState initialState{};
    const rhi::QueueRole initialOwner =
        initialLayout == rhi::TextureLayout::Present ? rhi::QueueRole::Present : rhi::QueueRole::Graphics;
    const auto initialBinding = m_program->Topology()[QueueRoleIndex(initialOwner)];
    initialState.queue = initialOwner;
    initialState.queueFamily = initialBinding.family;
    initialState.nativeQueueLane = initialBinding.lane;
    if (initialLayout != rhi::TextureLayout::Automatic) {
        // Caller-specified initial layout (e.g. UNDEFINED for swapchain images)
        initialState.layout = initialLayout;
        initialState.accessMask = rhi::Access::None;
        initialState.stages = rhi::PipelineStage::Top;
    } else if (samples == VK_SAMPLE_COUNT_1_BIT) {
        initialState.layout = rhi::TextureLayout::ShaderReadOnly;
        initialState.accessMask = rhi::Access::ShaderRead;
        initialState.stages = rhi::PipelineStage::FragmentShader;
    } else {
        initialState.layout = rhi::TextureLayout::ColorAttachment;
        initialState.accessMask = rhi::Access::ColorWrite;
        initialState.stages = rhi::PipelineStage::ColorOutput;
    }
    m_program->States()[handle.id] = initialState;
    m_program->InitialStates()[handle.id] = initialState;

    return handle;
}

ResourceHandle VulkanGraphBindings::ImportResolveTarget(VkImage image, VkImageView view, VkFormat format,
                                                        uint32_t width, uint32_t height)
{
    auto declaration = DescribeTexture("ResolveTarget", width, height, format, VK_SAMPLE_COUNT_1_BIT);
    declaration.imported = true;
    VulkanGraphResourceBinding resource;
    resource.externalImage = image;
    resource.externalView = view;
    resource.rhiView = m_rhiDevice ? m_rhiDevice->RegisterTextureView(view) : rhi::TextureViewHandle{};
    resource.rhiTexture = m_rhiDevice ? m_rhiDevice->RegisterTexture(image) : rhi::TextureHandle{};

    const auto handle = AppendResource(std::move(declaration), std::move(resource));

    ResourceState initialState{};
    const auto graphicsBinding = m_program->Topology()[QueueRoleIndex(rhi::QueueRole::Graphics)];
    initialState.queue = rhi::QueueRole::Graphics;
    initialState.queueFamily = graphicsBinding.family;
    initialState.nativeQueueLane = graphicsBinding.lane;
    initialState.layout = rhi::TextureLayout::ShaderReadOnly;
    initialState.accessMask = rhi::Access::ShaderRead;
    initialState.stages = rhi::PipelineStage::FragmentShader;
    m_program->States()[handle.id] = initialState;
    m_program->InitialStates()[handle.id] = initialState;

    return handle;
}

ResourceHandle VulkanGraphBindings::ImportTexture(const std::string &name, VkImage image, VkImageView view,
                                                  VkFormat format, uint32_t width, uint32_t height,
                                                  VkSampleCountFlagBits samples, uint32_t depth, bool isVolume)
{
    return ImportTextureAlias(name, image, view, format, width, height, samples, depth, isVolume, {});
}

ResourceHandle VulkanGraphBindings::ImportTextureAlias(const std::string &name, VkImage image, VkImageView view,
                                                       VkFormat format, uint32_t width, uint32_t height,
                                                       VkSampleCountFlagBits samples, uint32_t depth, bool isVolume,
                                                       rhi::TextureHandle source)
{
    auto declaration = DescribeTexture(name, width, height, format, samples);
    declaration.imported = true;
    if (isVolume) {
        declaration.type = ResourceType::Texture3D;
        declaration.texture.dimension = rhi::TextureDimension::Texture3D;
        declaration.texture.depthOrLayers = depth;
    }
    VulkanGraphResourceBinding resource;
    resource.externalImage = image;
    resource.externalView = view;
    resource.rhiView = m_rhiDevice ? m_rhiDevice->RegisterTextureView(view) : rhi::TextureViewHandle{};
    resource.rhiTexture =
        m_rhiDevice ? (source.IsValid() ? m_rhiDevice->RegisterTexture(source) : m_rhiDevice->RegisterTexture(image))
                    : rhi::TextureHandle{};
    rhi::TextureDesc importedDesc;
    if (m_rhiDevice && m_rhiDevice->GetTextureDesc(resource.rhiTexture, importedDesc) &&
        importedDesc.format != rhi::PixelFormat::Undefined) {
        declaration.texture.mipLevels = importedDesc.mipLevels;
        declaration.texture.depthOrLayers = importedDesc.depthOrLayers;
        declaration.texture.dimension = importedDesc.dimension;
        declaration.texture.usage = importedDesc.usage;
    }
    declaration.concurrentQueueSharing = m_rhiDevice && m_rhiDevice->UsesConcurrentQueueSharing(resource.rhiTexture);

    const auto handle = AppendResource(std::move(declaration), std::move(resource));
    SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::None, rhi::PipelineStage::Top);
    return handle;
}

ResourceHandle VulkanGraphBindings::ImportTexture(const std::string &name, rhi::TextureHandle texture,
                                                  rhi::TextureViewHandle view, VkFormat format, uint32_t width,
                                                  uint32_t height, VkSampleCountFlagBits samples, uint32_t depth,
                                                  bool isVolume)
{
    if (!m_rhiDevice || !texture.IsValid() || !view.IsValid())
        return {};

    const VkImage image = m_rhiDevice->Resolve(texture);
    const VkImageView imageView = m_rhiDevice->Resolve(view);
    if (image == VK_NULL_HANDLE || imageView == VK_NULL_HANDLE)
        return {};
    rhi::TextureDesc desc;
    if (!m_rhiDevice->GetTextureDesc(texture, desc))
        return {};
    if (desc.format != rhi::PixelFormat::Undefined &&
        (rhi::ToVkFormat(desc.format) != format || desc.width != width || desc.height != height ||
         rhi::ToVkSampleCount(desc.samples) != samples ||
         (isVolume ? desc.dimension != rhi::TextureDimension::Texture3D || desc.depthOrLayers != depth
                   : desc.dimension != rhi::TextureDimension::Texture2D)))
        return {};
    return ImportTextureAlias(name, image, imageView, format, width, height, samples, depth, isVolume, texture);
}

VulkanGraphBindings::RenderTextureResources
VulkanGraphBindings::ImportRenderTexture(const std::string &name,
                                         const std::shared_ptr<const rhi::RenderTextureGeneration> &generation)
{
    if (!generation || !generation->color || !generation->color->IsValid() ||
        generation->color->GetTexture().Device() != m_deviceId)
        throw std::invalid_argument("RenderTexture import requires a live generation from the graph's device");
    auto &imports = m_program->PersistentTextures();
    const auto import = [&](const char *suffix, GraphTextureAttachment attachment) {
        GraphPersistentTextureImport binding{generation, attachment};
        const auto existing = imports.FindResource(binding);
        if (existing != ResourceHandle::InvalidId)
            return m_program->ResourceVersions().Latest(existing);
        const auto &image = *binding.Image();
        const auto initial = binding.InitialState();
        auto declaration = DescribeTexture(name + suffix, generation->width, generation->height,
                                           rhi::ToVkFormat(image.GetFormat()), rhi::ToVkSampleCount(binding.Samples()));
        declaration.imported = true;
        declaration.concurrentQueueSharing = m_rhiDevice->UsesConcurrentQueueSharing(image.GetTexture());
        const auto handle = AppendResource(std::move(declaration));
        BindRenderTextureAttachment(handle.id, std::move(binding));
        SetResourceInitialState(handle, initial.layout, initial.accessMask, initial.stages);
        return handle;
    };
    RenderTextureResources result;
    result.color = import(".color", GraphTextureAttachment::Color);
    if (generation->multisampleColor)
        result.resolve = import(".resolve", GraphTextureAttachment::Resolve);
    if (generation->depth)
        result.depth = import(".depth", GraphTextureAttachment::Depth);
    return result;
}

void VulkanGraphBindings::SetBackbuffer(ResourceHandle color)
{
    if (!Owns(color) || m_program->Resource(color.id).type != ResourceType::Texture2D ||
        rhi::IsDepthFormat(m_program->Resource(color.id).texture.format))
        throw std::invalid_argument("Backbuffer must be a color texture owned by this graph");
    m_backbuffer = color;
}

bool VulkanGraphBindings::UpdateImportedTexture(ResourceHandle handle, VkImage image, VkImageView view)
{
    if (!Owns(handle) || image == VK_NULL_HANDLE || view == VK_NULL_HANDLE)
        return false;
    auto &resource = m_resourceBindings[handle.id];
    const auto &declaration = m_program->Resource(handle.id);
    if (!declaration.imported || declaration.type != ResourceType::Texture2D ||
        m_program->PersistentTextures().Find(handle.id))
        return false;
    if (resource.externalImage == image && resource.externalView == view)
        return true;

    if (m_rhiDevice) {
        m_rhiDevice->Release(resource.rhiView);
        m_rhiDevice->Release(resource.rhiTexture);
        resource.rhiView = m_rhiDevice->RegisterTextureView(view);
        resource.rhiTexture = m_rhiDevice->RegisterTexture(image);
        if (!resource.rhiView.IsValid() || !resource.rhiTexture.IsValid())
            return false;
    }
    resource.externalImage = image;
    resource.externalView = view;
    RefreshImportedAttachmentViews(handle.id);
    return true;
}

void VulkanGraphBindings::RefreshImportedAttachmentViews(uint32_t resourceId)
{
    const auto &resource = m_resourceBindings[resourceId];
    m_program->RebindRasterAttachment(resourceId, resource.rhiView, [&](const auto &use) {
        auto &raster = m_passBindings[use.pass].rasterPass;
        switch (use.kind) {
        case GraphRasterAttachmentUse::Kind::Color:
            raster.colors[use.slot].imageView = resource.externalView;
            break;
        case GraphRasterAttachmentUse::Kind::Resolve:
            raster.colors[use.slot].resolveImageView = resource.externalView;
            break;
        case GraphRasterAttachmentUse::Kind::Depth:
            raster.depth.imageView = resource.externalView;
            break;
        }
    });
}

void VulkanGraphBindings::BindRenderTextureAttachment(uint32_t id, GraphPersistentTextureImport binding)
{
    auto &resource = m_resourceBindings[id];
    const auto &image = *binding.Image();
    const auto nativeImage = m_rhiDevice->Resolve(image.GetTexture());
    const auto nativeView = m_rhiDevice->Resolve(image.GetView());
    if (nativeImage == VK_NULL_HANDLE || nativeView == VK_NULL_HANDLE)
        throw std::runtime_error("RenderTexture attachment could not be rebound");

    // The shared generation owns these exact RHI handles for the lifetime of the import.
    m_program->BindPersistentTexture(id, std::move(binding));
    resource.externalImage = nativeImage;
    resource.externalView = nativeView;
    resource.rhiTexture = image.GetTexture();
    resource.rhiView = image.GetView();
    RefreshImportedAttachmentViews(id);
}

void VulkanGraphBindings::UpdateImportedRenderTextureColor(
    ResourceHandle handle, const std::shared_ptr<const rhi::RenderTextureGeneration> &generation)
{
    const auto *current = Owns(handle) ? m_program->PersistentTextures().Find(handle.id) : nullptr;
    if (!current || current->attachment == GraphTextureAttachment::Depth || !generation ||
        generation->description.samples != rhi::SampleCount::One)
        throw std::invalid_argument("Persistent color rebind must preserve the compiled single-sample color contract");
    GraphPersistentTextureImport next{generation, current->attachment};
    if (!current->CanRebind(next, m_deviceId))
        throw std::invalid_argument("Persistent color rebind changes the compiled attachment contract");
    if (current->generation != generation)
        BindRenderTextureAttachment(handle.id, std::move(next));
}

void VulkanGraphBindings::RebindRenderTextureGeneration(
    const std::shared_ptr<const rhi::RenderTextureGeneration> &previous,
    const std::shared_ptr<const rhi::RenderTextureGeneration> &next)
{
    if (!previous || !next || !SameGraphRenderTextureLayout(*previous, *next) ||
        next->color->GetTexture().Device() != m_deviceId)
        throw std::invalid_argument("Screen allocation rotation must preserve the compiled attachment contract");
    if (previous == next)
        return;

    const auto &imports = m_program->PersistentTextures();
    for (const auto id : imports.BoundResources()) {
        const auto *binding = imports.Find(id);
        if (binding && binding->generation == previous)
            BindRenderTextureAttachment(id, {next, binding->attachment});
    }
}

ResourceHandle VulkanGraphBindings::ImportRendererList(const std::string &name, const RendererList *rendererList)
{
    GraphResourceDeclaration declaration{name, ResourceType::RendererList, m_deviceId};
    declaration.imported = true;
    VulkanGraphResourceBinding binding;
    binding.externalRendererList = rendererList;
    return AppendResource(std::move(declaration), std::move(binding));
}

void VulkanGraphBindings::SetResourceInitialState(ResourceHandle handle, rhi::TextureLayout layout,
                                                  rhi::Access accessMask, rhi::PipelineStage stages,
                                                  rhi::QueueRole ownerQueue)
{
    if (!Owns(handle)) {
        return;
    }

    if (handle.id >= m_program->InitialStates().size() || handle.id >= m_program->States().size()) {
        return;
    }

    ResourceState state{};
    state.layout = layout;
    const bool hostPublished =
        m_program->Resource(handle.id).type == ResourceType::Buffer && stages == rhi::PipelineStage::Host;
    // Submission makes flushed host writes visible. They are not part of a device queue's release scope.
    if (!hostPublished) {
        state.accessMask = accessMask;
        state.stages = stages;
    }
    state.queue = ownerQueue == rhi::QueueRole::Count && !hostPublished ? rhi::QueueRole::Graphics : ownerQueue;
    if (state.queue != rhi::QueueRole::Count) {
        const auto binding = m_program->Topology()[QueueRoleIndex(state.queue)];
        state.queueFamily = binding.family;
        state.nativeQueueLane = binding.lane;
    }

    m_program->InitialStates()[handle.id] = state;
    m_program->States()[handle.id] = state;
}

void VulkanGraphBindings::SetOutput(ResourceHandle handle)
{
    m_output = Owns(handle) ? handle : ResourceHandle{};
}

ResourceHandle VulkanGraphBindings::RegisterTransientTexture(const std::string &name, uint32_t width, uint32_t height,
                                                             VkFormat format, VkSampleCountFlagBits samples,
                                                             bool isTransient)
{
    auto declaration = DescribeTexture(name, width, height, format, samples);
    declaration.transientAttachment = isTransient;
    return AppendResource(std::move(declaration));
}

ResourceHandle VulkanGraphBindings::RegisterTransientBuffer(const std::string &name, uint64_t size,
                                                            rhi::BufferUsageFlags usage)
{
    GraphResourceDeclaration declaration{name, ResourceType::Buffer, m_deviceId};
    declaration.buffer = {size, usage};
    return AppendResource(std::move(declaration));
}

VkClearColorValue VulkanGraphBindings::EncodeClearColor(const std::array<float, 4> &color, rhi::PixelFormat format)
{
    VkClearColorValue encoded{};
    for (size_t channel = 0; channel < color.size(); ++channel) {
        if (rhi::IsIntegerFormat(format)) {
            const double value = std::max(0.0, double{color[channel]});
            encoded.uint32[channel] = static_cast<uint32_t>(std::min(value, double{UINT32_MAX}));
        } else {
            encoded.float32[channel] = color[channel];
        }
    }
    return encoded;
}

bool VulkanGraphBindings::UpdatePassClearColor(const std::string &passName, float r, float g, float b, float a)
{
    const auto pass = m_program->FindPass(passName);
    if (pass == PassHandle::InvalidId)
        return false;
    const std::array color{r, g, b, a};
    m_program->UpdateRasterClearColor(pass, color);
    if (const auto *raster = m_program->FindRasterPass(pass)) {
        auto &binding = m_passBindings[pass].rasterPass;
        for (uint32_t slot = 0; slot < raster->description.colorCount; ++slot)
            binding.colors[slot].clearValue.color = EncodeClearColor(color, raster->description.colors[slot].format);
    }
    return true;
}

bool VulkanGraphBindings::UpdatePassClearDepth(const std::string &passName, float depth, uint32_t stencil)
{
    const auto pass = m_program->FindPass(passName);
    if (pass == PassHandle::InvalidId)
        return false;
    m_program->UpdateRasterClearDepth(pass, depth, stencil);
    auto &attachment = m_passBindings[pass].rasterPass.depth;
    if (attachment.imageView != VK_NULL_HANDLE)
        attachment.clearValue.depthStencil = {depth, stencil};
    return true;
}

ResourceHandle VulkanGraphBindings::AppendResource(GraphResourceDeclaration declaration,
                                                   VulkanGraphResourceBinding binding)
{
    declaration.observableWrites = declaration.imported;
    m_resourceBindings.push_back(std::move(binding));
    return m_program->AddPreparedResource(std::move(declaration));
}

GraphResourceDeclaration VulkanGraphBindings::DescribeTexture(const std::string &name, uint32_t width, uint32_t height,
                                                              VkFormat format, VkSampleCountFlagBits samples) const
{
    GraphResourceDeclaration result{name, ResourceType::Texture2D, m_deviceId};
    result.texture.width = width;
    result.texture.height = height;
    result.texture.format = rhi::FromVkFormat(format);
    result.texture.usage = rhi::TextureUsageFlags::Sampled |
                           (rhi::IsDepthFormat(result.texture.format) ? rhi::TextureUsageFlags::DepthStencilAttachment
                                                                      : rhi::TextureUsageFlags::ColorAttachment);
    // Keep invalid counts distinct so compilation can reject them explicitly.
    const auto count = static_cast<uint32_t>(samples);
    result.texture.samples = static_cast<rhi::SampleCount>(count <= 64 ? count : 0);
    const auto aspect = rhi::ToVkImageAspectMask(format);
    if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        result.aspect = rhi::TextureAspect::DepthStencil;
    else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
        result.aspect = rhi::TextureAspect::Depth;
    else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
        result.aspect = rhi::TextureAspect::Stencil;
    return result;
}

ResourceHandle VulkanGraphBindings::AdvanceResourceVersion(ResourceHandle handle)
{
    auto &versions = m_program->ResourceVersions();
    if (!Owns(handle)) {
        INXLOG_ERROR("VulkanGraphBindings: cannot write a resource handle owned by another graph or epoch");
        return {};
    }
    if (const auto next = versions.Advance(handle); next.IsValid())
        return next;
    const auto latest = versions.Latest(handle.id).version;
    if (handle.version != latest) {
        INXLOG_ERROR("VulkanGraphBindings: resource '", m_program->Resource(handle.id).name,
                     "' write uses stale version ", handle.version, " while latest is ", latest);
    } else {
        INXLOG_ERROR("VulkanGraphBindings: resource version overflow for '", m_program->Resource(handle.id).name, "'");
    }
    return {};
}

void VulkanGraphBindings::CollectPersistentImageInitializations(rhi::RenderTextureInitializations &images) const
{
    if (!m_program || !m_program->IsCompiled())
        return;
    m_program->CollectPersistentTextureInitializations(images);
}

bool VulkanGraphBindings::HasExternalQueueOwnershipReleases(rhi::QueueRole sourceQueue) const noexcept
{
    return m_program && m_program->HasExternalReleases(sourceQueue);
}

GraphRecording::GraphRecording(VulkanGraphBindings &graph, rhi::CommandRecordingHandle command, bool startsFrame)
    : m_graph(graph), m_context(static_cast<VkCommandBuffer>(command.native),
                                graph.m_program && graph.m_program->IsCompiled() && command ? &graph : nullptr)
{
    if (!m_context.m_graph)
        return;
    m_encoder = graph.m_rhiDevice->MakeCommandEncoder(m_encoding, m_context.m_cmdBuffer);
    m_encoding.graphResourceTransitions = true;
    m_encoding.rasterCommands = &m_context.m_graphicsCommandContext;
    m_encoding.computeCommands = &m_context.m_computeCommandContext;
    m_statistics = RenderStatisticsScope::Current(m_context.m_cmdBuffer);
#if INFERNUX_FRAME_PROFILE
    VulkanGraphBindings::s_executeProfile.executeCalls += startsFrame;
#else
    (void)startsFrame;
#endif
}

GraphRecording::~GraphRecording()
{
#if INFERNUX_FRAME_PROFILE
    auto &profile = VulkanGraphBindings::s_executeProfile;
    const auto &graphics = m_context.m_graphicsCommandContext;
    const auto &compute = m_context.m_computeCommandContext;
    profile.rhiPipelineBinds += graphics.pipelineBinds + compute.pipelineBinds;
    profile.rhiPipelineBindSkips += graphics.pipelineBindSkips + compute.pipelineBindSkips;
    profile.rhiGroupBinds += graphics.groupBinds + compute.groupBinds;
    profile.rhiGroupBindSkips += graphics.groupBindSkips + compute.groupBindSkips;
#endif
}

GraphBatchPhaseObserver GraphRecording::ObserveBatchPhases(uint32_t batchIndex) const
{
    if (!m_context.m_graph || gpu_pass_timing::GetDetail() != gpu_pass_timing::Detail::Detailed)
        return {};
    auto *queries = GpuTimestampQueries::CurrentRecording();
    const auto &batches = m_graph.m_program->Plan().batches;
    if (!queries || batchIndex >= batches.size() || batches[batchIndex].queue != rhi::QueueRole::Graphics ||
        batches[batchIndex].workItems.empty())
        return {};

    const auto prefix = "V" + std::to_string(m_graph.m_renderViewId) + "/B" + std::to_string(batchIndex) + "/";
    return [this, queries, prefix, region = rhi::TimestampRegionHandle{}](GraphBatchPhase phase, uint32_t pass,
                                                                          bool entering) mutable {
        constexpr auto stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        const auto commands = m_context.m_cmdBuffer;
        if (!entering) {
            queries->EndRegion(commands, region, stage);
            return;
        }
        if (phase == GraphBatchPhase::Barrier) {
            const auto name = prefix + "Sync/P" + std::to_string(pass) + "/" + m_graph.m_program->Pass(pass).name;
            region = queries->BeginSupplementalRegion(commands, name, stage);
        } else {
            const char *name = phase == GraphBatchPhase::Uploads ? "Uploads" : "Releases";
            region = queries->BeginSupplementalRegion(commands, prefix + name, stage);
        }
    };
}

RenderContext::DrawTiming::~DrawTiming()
{
    if (m_queries && m_region.IsValid())
        m_queries->EndRegion(m_commands, m_region, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
}

RenderContext::DrawTiming RenderContext::TimeDraw(std::string_view name) const
{
    if (gpu_pass_timing::GetDetail() != gpu_pass_timing::Detail::Detailed)
        return {};
    auto *queries = GpuTimestampQueries::CurrentRecording();
    if (!queries)
        return {};
    const auto label = "V" + std::to_string(m_graph->GetRenderViewId()) + "/" + std::string(name);
    return {queries, m_cmdBuffer,
            queries->BeginSupplementalRegion(m_cmdBuffer, label, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)};
}

GraphPassBinding::GraphPassBinding(GraphRecording &recording, const GraphPassRecording &prepared)
    : m_recording(recording), m_pass(recording.m_graph.m_program->Pass(prepared.pass)),
      m_binding(recording.m_graph.m_passBindings[prepared.pass]), m_barrierMs(prepared.barrierMs)
{
    const auto command = recording.m_context.m_cmdBuffer;
    const auto view = recording.m_graph.m_renderViewId;
    const auto detail = gpu_pass_timing::GetDetail();
    const bool measurePass = detail == gpu_pass_timing::Detail::Detailed ||
                             (INFERNUX_FRAME_PROFILE != 0 && detail == gpu_pass_timing::Detail::Disabled);
    if (prepared.queue == rhi::QueueRole::Graphics && measurePass)
        m_queries = GpuTimestampQueries::CurrentRecording();
#if INFERNUX_FRAME_PROFILE
    recording.m_context.m_activePassId = prepared.pass;
    // A completed query can arrive after this view has rebuilt its graph.
    const std::string profileKey = "V" + std::to_string(view) + "/P" + std::to_string(prepared.pass) + "@" +
                                   std::to_string(recording.m_graph.GetIdentityScope().value);
    m_profile = &VulkanGraphBindings::s_viewPassProfiles[profileKey];
    m_profile->view = view;
    m_profile->pass = prepared.pass;
    m_profile->name = m_pass.name;
    ++m_profile->calls;
    m_recordStart = std::chrono::steady_clock::now();
    if (m_queries)
        m_region = m_queries->BeginRegion(command, profileKey, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    m_profile->gpuRegions += m_region.IsValid();
    m_profile->gpuNotSampled += !m_region.IsValid();
    ++VulkanGraphBindings::s_executeProfile.passCount;
    if (m_pass.name.find("GpuParticle") != std::string::npos) {
        auto &profile = VulkanGraphBindings::s_particlePassProfiles[m_pass.name];
        profile.name = m_pass.name;
        ++profile.passCalls;
        const auto &declaration = recording.m_graph.m_program->Declarations()[prepared.pass];
        profile.barrierPhases += !declaration.reads.empty() || !declaration.writes.empty();
    }
#else
    if (m_queries)
        m_region = m_queries->BeginRegion(command, "V" + std::to_string(view) + "/" + m_pass.name,
                                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
#endif
}

GraphPassBinding::~GraphPassBinding()
{
    m_recording.m_encoding.preparedRaster = nullptr;
#if INFERNUX_FRAME_PROFILE
    if (m_raster)
        VulkanGraphBindings::s_executeProfile.endPassMs +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_rasterBoundary).count();
#endif
    if (m_queries)
        m_queries->EndRegion(m_recording.m_context.m_cmdBuffer, m_region, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
#if INFERNUX_FRAME_PROFILE
    m_profile->recordMs +=
        m_barrierMs +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_recordStart).count();
#endif
}

bool GraphPassBinding::HasDraws() const
{
    return !m_binding.skipCallbackWhenRendererListsEmpty ||
           std::any_of(m_binding.rendererListInputs.begin(), m_binding.rendererListInputs.end(),
                       [&](ResourceHandle handle) {
                           const auto *list = m_recording.m_graph.ResolveRendererList(handle);
                           return list && !list->Empty();
                       });
}

void GraphPassBinding::BeginReplay(const GraphPassReplay &replay)
{
    m_raster = replay.raster != nullptr;
    const bool compute = m_pass.type == PassType::Compute;
    if (auto *statistics = m_recording.m_statistics) {
        statistics->graphicsPasses += m_raster;
        statistics->computePasses += replay.recordCommands && compute;
    }
#if INFERNUX_FRAME_PROFILE
    auto &profile = VulkanGraphBindings::s_executeProfile;
    profile.graphicsPassCount += m_raster;
    profile.computePassCount += compute;
    profile.barrierMs += m_barrierMs;
    m_profile->barrierMs += m_barrierMs;
    ++profile.barrierCallCount;
#endif
    if (m_raster) {
        const auto &area = m_binding.rasterPass.info.renderArea;
        m_recording.m_context.m_viewport = {static_cast<float>(area.offset.x),
                                            static_cast<float>(area.offset.y),
                                            static_cast<float>(area.extent.width),
                                            static_cast<float>(area.extent.height),
                                            0.0f,
                                            1.0f};
        m_recording.m_context.m_scissor = area;
        m_recording.m_encoding.preparedRaster = &m_binding.rasterPass;
#if INFERNUX_FRAME_PROFILE
        m_rasterBoundary = std::chrono::steady_clock::now();
#endif
    }
}

void GraphPassBinding::BeginBody(bool hasCommands)
{
#if INFERNUX_FRAME_PROFILE
    if (m_raster)
        VulkanGraphBindings::s_executeProfile.beginPassMs +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_rasterBoundary).count();
#endif
    if (hasCommands) {
        // Legacy callbacks may access the native encoder and mutate bound state.
        m_recording.m_context.InvalidateRhiBindingState();
#if INFERNUX_FRAME_PROFILE
        m_callbackStart = std::chrono::steady_clock::now();
#endif
    }
}

void GraphPassBinding::EndBody(bool hasCommands)
{
#if INFERNUX_FRAME_PROFILE
    if (hasCommands) {
        const double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_callbackStart).count();
        VulkanGraphBindings::s_executeProfile.callbackMs += elapsed;
        m_profile->callbackMs += elapsed;
        auto &profile = VulkanGraphBindings::s_callbackProfiles[m_pass.name];
        profile.name = m_pass.name;
        profile.totalMs += elapsed;
        ++profile.calls;
    }
    if (m_raster)
        m_rasterBoundary = std::chrono::steady_clock::now();
#else
    (void)hasCommands;
#endif
}

rhi::PipelineStage VulkanGraphBindings::GetImportedBufferAccessStages(rhi::BufferHandle buffer,
                                                                      rhi::QueueRole queue) const noexcept
{
    if (!m_rhiDevice)
        return rhi::PipelineStage::None;
    const auto storage = GraphBufferStorageIdentity(m_rhiDevice->Resolve(buffer));
    const auto id = m_program->BufferImports().Find(storage);
    if (id == GraphResourceHandle::InvalidId)
        return rhi::PipelineStage::None;
    const auto &accesses = m_program->ResourceAccesses(id);
    return queue == rhi::QueueRole::Count ? accesses.stages : accesses.queueStages[static_cast<size_t>(queue)];
}

rhi::PipelineStage VulkanGraphBindings::GetImportedBufferBatchAccessStages(rhi::BufferHandle buffer,
                                                                           uint32_t batchIndex) const noexcept
{
    const auto storage = GraphBufferStorageIdentity(m_rhiDevice->Resolve(buffer));
    const auto id = m_program->BufferImports().Find(storage);
    if (id == GraphResourceHandle::InvalidId)
        return rhi::PipelineStage::None;
    const auto &batch = m_program->Plan().batches[batchIndex];
    auto stages = rhi::PipelineStage::None;
    for (const auto pass : batch.workItems) {
        const auto *synchronization = m_program->FindSynchronization(pass);
        if (!synchronization)
            continue;
        for (const auto &access : synchronization->accesses)
            if (access.binding == id)
                stages = stages | access.stages;
    }
    return stages;
}

bool VulkanGraphBindings::HasLiveWriteToImage(VkImage image) const noexcept
{
    if (image == VK_NULL_HANDLE)
        return false;
    for (uint32_t id = 0; id < m_resourceBindings.size(); ++id)
        if (m_resourceBindings[id].externalImage == image && m_program->ResourceAccesses(id).written)
            return true;
    return false;
}

VkImageView VulkanGraphBindings::ResolveTextureView(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size()) {
        return VK_NULL_HANDLE;
    }

    const auto &resource = m_resourceBindings[handle.id];
    if (m_program->Resource(handle.id).imported) {
        return resource.externalView;
    }
    return resource.rhiView.IsValid() ? m_rhiDevice->Resolve(resource.rhiView) : VK_NULL_HANDLE;
}

rhi::TextureViewHandle VulkanGraphBindings::ResolveRhiTextureView(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size()) {
        return {};
    }
    return m_resourceBindings[handle.id].rhiView;
}

rhi::TextureHandle VulkanGraphBindings::ResolveRhiTexture(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size())
        return {};
    return m_resourceBindings[handle.id].rhiTexture;
}

VkBuffer VulkanGraphBindings::ResolveBuffer(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size()) {
        return VK_NULL_HANDLE;
    }

    return m_resourceBindings[handle.id].nativeBuffer;
}

rhi::BufferHandle VulkanGraphBindings::ResolveRhiBuffer(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size())
        return {};
    return m_resourceBindings[handle.id].rhiBuffer;
}

const RendererList *VulkanGraphBindings::ResolveRendererList(ResourceHandle handle) const
{
    if (!Owns(handle) || handle.id >= m_resourceBindings.size())
        return nullptr;
    const auto &resource = m_resourceBindings[handle.id];
    return m_program->Resource(handle.id).type == ResourceType::RendererList ? resource.externalRendererList : nullptr;
}

} // namespace vk
} // namespace infernux
