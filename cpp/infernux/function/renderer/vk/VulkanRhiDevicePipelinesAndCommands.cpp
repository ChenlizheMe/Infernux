#include "GraphicsPipelineStateVulkan.h"
#include "VulkanCommandUploads.h"
#include "VulkanRhiDevice.h"
#include "VulkanSubmissionWaits.h"
#include <core/types/ShaderBuildStatistics.h>

#include "DescriptorBindTrace.h"
#include "RenderStatisticsScope.h"
#include "RhiVulkanTypes.h"

#include <core/log/InxLog.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiPipelinePreparation.h>
#include <function/renderer/rhi/RhiTextureBufferCopy.h>
#include <function/renderer/rhi/RhiUpload.h>
#include <platform/filesystem/AtomicFile.h>
#include <platform/filesystem/InxPath.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <new>
#if defined(__ANDROID__)
// Temporary first-step CCD diagnostics; remove after the Android hang is resolved.
#include <SDL3/SDL_log.h>
#include <atomic>
#include <chrono>
#endif

namespace infernux::vk
{

namespace
{
VkImageAspectFlags ToVkImageAspect(rhi::TextureAspect aspect)
{
    switch (aspect) {
    case rhi::TextureAspect::Color:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    case rhi::TextureAspect::Depth:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case rhi::TextureAspect::Stencil:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    case rhi::TextureAspect::DepthStencil:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return 0;
}
} // namespace

rhi::GraphicsPipelineHandle VulkanRhiDevice::RegisterGraphicsPipeline(VkPipeline pipeline, VkPipelineLayout layout)
{
    return pipeline == VK_NULL_HANDLE || layout == VK_NULL_HANDLE
               ? rhi::GraphicsPipelineHandle{}
               : Register<rhi::GraphicsPipelineHandle>(m_graphicsPipelines, m_freeGraphicsPipeline,
                                                       GraphicsPipelinePayload{pipeline, layout});
}

rhi::ComputePipelineHandle VulkanRhiDevice::RegisterComputePipeline(VkPipeline pipeline, VkPipelineLayout layout)
{
    return pipeline == VK_NULL_HANDLE || layout == VK_NULL_HANDLE
               ? rhi::ComputePipelineHandle{}
               : Register<rhi::ComputePipelineHandle>(m_computePipelines, m_freeComputePipeline,
                                                      GraphicsPipelinePayload{pipeline, layout});
}

bool VulkanRhiDevice::SupportsPipelineLayout(uint32_t bindingLayoutCount, uint32_t pushConstantBytes,
                                             const char *pipelineKind) const
{
    const auto &limits = m_capabilities.limits;
    if (bindingLayoutCount > limits.maxBindingLayouts || pushConstantBytes > limits.maxPushConstantBytes) {
        INXLOG_ERROR(pipelineKind, " pipeline layout requires ", bindingLayoutCount, " descriptor sets and ",
                     pushConstantBytes, " push-constant bytes; device supports ", limits.maxBindingLayouts,
                     " descriptor sets and ", limits.maxPushConstantBytes, " push-constant bytes");
        return false;
    }
    return true;
}

struct VulkanRhiDevice::NativePipelineResult
{
    VkDevice device = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ownsLayout = true;
    std::shared_ptr<const void> retainedProgram;
    JobHandle completion;
    std::shared_mutex *cacheAccess = nullptr;

    void Release() noexcept
    {
        if (pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(device, std::exchange(pipeline, VK_NULL_HANDLE), nullptr);
        if (ownsLayout && layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device, layout, nullptr);
        layout = VK_NULL_HANDLE;
        retainedProgram.reset();
    }

    ~NativePipelineResult()
    {
        Release();
    }
};

void VulkanRhiDevice::CollectPipelinePreparations() noexcept
{
    m_pipelinePreparations.erase(std::remove_if(m_pipelinePreparations.begin(), m_pipelinePreparations.end(),
                                                [](const auto &item) { return item.use_count() == 1; }),
                                 m_pipelinePreparations.end());
}

void VulkanRhiDevice::DrainPipelinePreparations() noexcept
{
    // A finished worker can still have an unpublished pipeline in a consumer's ticket.
    for (auto &result : m_pipelinePreparations) {
        if (result->completion.Cancel())
            JobSystem::Get().WaitPassiveCompletion(result->completion);
        result->Release();
    }
    m_pipelinePreparations.clear();
}

struct VulkanRhiDevice::NativeComputePipeline : NativePipelineResult
{
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    rhi::BindingLayoutHandle firstBinding;
    std::string entryPoint;

    void Compile() noexcept
    {
#if defined(__ANDROID__)
        static std::atomic<uint64_t> attempts{0};
        const auto traceAttempt = attempts.fetch_add(1, std::memory_order_relaxed) + 1;
        const bool traceCompile = traceAttempt <= 128 || entryPoint.find("ccd") != std::string::npos;
        const auto traceBegin = std::chrono::steady_clock::now();
        if (traceCompile)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD pipeline_begin attempt=%llu entry=%s",
                        static_cast<unsigned long long>(traceAttempt), entryPoint.c_str());
#endif
        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = shader;
        info.stage.pName = entryPoint.c_str();
        info.layout = layout;

        // This cache uses Vulkan's internal synchronization.
        infernux::RecordComputePipelineCreationAttempt();
        const auto result = MeasureShaderBuild(ShaderBuildPhase::ComputePipeline, [&] {
            std::shared_lock access(*cacheAccess);
            return vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline);
        });
#if defined(__ANDROID__)
        const auto traceMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - traceBegin).count();
        if (traceCompile || traceMs >= 1000.0 || result != VK_SUCCESS)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "InfernuxCCD pipeline_end attempt=%llu entry=%s result=%d elapsed_ms=%.3f",
                        static_cast<unsigned long long>(traceAttempt), entryPoint.c_str(), static_cast<int>(result),
                        traceMs);
#endif
        if (result != VK_SUCCESS) {
            if (pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }

    rhi::ComputePipelineHandle Publish(VulkanRhiDevice &owner)
    {
        if (pipeline == VK_NULL_HANDLE)
            return {};
        const auto handle = owner.Register<rhi::ComputePipelineHandle>(
            owner.m_computePipelines, owner.m_freeComputePipeline,
            GraphicsPipelinePayload{pipeline, layout, true, true, firstBinding});
        owner.m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
        pipeline = VK_NULL_HANDLE;
        layout = VK_NULL_HANDLE;
        return handle;
    }
};

std::unique_ptr<VulkanRhiDevice::NativeComputePipeline>
VulkanRhiDevice::DescribeComputePipeline(const rhi::ComputePipelineDesc &desc)
{
    if (m_device == VK_NULL_HANDLE || !desc.computeShader.IsValid() ||
        desc.bindingLayoutCount > desc.bindingLayouts.size() || (desc.pushConstantBytes % 4u) != 0u)
        return {};
    if (!SupportsPipelineLayout(desc.bindingLayoutCount, desc.pushConstantBytes, "Compute"))
        return {};

    const VkShaderModule shader = Resolve(desc.computeShader);
    if (shader == VK_NULL_HANDLE)
        return {};

    std::array<VkDescriptorSetLayout, rhi::ComputePipelineDesc::MaxBindingLayouts> layouts{};
    for (uint32_t index = 0; index < desc.bindingLayoutCount; ++index) {
        layouts[index] = Resolve(desc.bindingLayouts[index]);
        if (layouts[index] == VK_NULL_HANDLE)
            return {};
    }

    VkPushConstantRange pushConstants{};
    if (desc.pushConstantBytes > 0) {
        pushConstants.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstants.offset = 0;
        pushConstants.size = desc.pushConstantBytes;
    }

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = desc.bindingLayoutCount;
    layoutInfo.pSetLayouts = desc.bindingLayoutCount > 0 ? layouts.data() : nullptr;
    layoutInfo.pushConstantRangeCount = desc.pushConstantBytes > 0 ? 1u : 0u;
    layoutInfo.pPushConstantRanges = desc.pushConstantBytes > 0 ? &pushConstants : nullptr;

    auto result = std::make_unique<NativeComputePipeline>();
    result->device = m_device;
    result->cache = m_pipelineCache;
    result->cacheAccess = &m_pipelineCacheAccess;
    result->shader = shader;
    result->entryPoint = desc.entryPoint;
    if (desc.bindingLayoutCount > 0)
        result->firstBinding = desc.bindingLayouts[0];
    if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &result->layout) != VK_SUCCESS)
        return {};
    return result;
}

rhi::ComputePipelineHandle VulkanRhiDevice::CreateComputePipeline(const rhi::ComputePipelineDesc &desc)
{
    auto native = DescribeComputePipeline(desc);
    if (!native)
        return {};
    native->Compile();
    return native->Publish(*this);
}

rhi::ComputePipelinePreparation VulkanRhiDevice::PrepareComputePipeline(const rhi::ComputePipelineDesc &desc)
{
    std::shared_ptr<NativeComputePipeline> native = DescribeComputePipeline(desc);
    if (!native)
        return {};
    // The kernel owns this ticket and keeps the shader and layout alive until
    // the job completes. Only the driver call runs on the worker.
    rhi::ComputePipelinePreparation preparation;
    preparation.publish = [this, native] {
        return native->pipeline ? native->Publish(*this) : rhi::ComputePipelineHandle{};
    };
    if (JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
        preparation.completion = JobSystem::Get().Schedule([native] { native->Compile(); }, JobDomain::Render,
                                                           JobPriority::High, JobAffinity::WorkerOnly);
    } else {
        native->Compile();
    }
    native->completion = preparation.completion;
    m_pipelinePreparations.push_back(native);
    return preparation;
}

namespace
{
VkResult CompileGraphicsPipeline(VkDevice device, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo &info,
                                 VkPipeline &pipeline) noexcept
{
    RecordGraphicsPipelineCreationAttempt();
    ShaderBuildTimer timer(ShaderBuildPhase::GraphicsPipeline);
    return vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &pipeline);
}
} // namespace

VkResult VulkanRhiDevice::CreateNativeGraphicsPipeline(const VkGraphicsPipelineCreateInfo &info,
                                                       VkPipeline &pipeline) const noexcept
{
    std::shared_lock access(m_pipelineCacheAccess);
    const auto result = CompileGraphicsPipeline(m_device, m_pipelineCache, info, pipeline);
    if (result == VK_SUCCESS)
        m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
    return result;
}

struct VulkanRhiDevice::NativeGraphicsPipeline : NativePipelineResult
{
    rhi::GraphicsPipelineDesc desc;
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkShaderModule vertex = VK_NULL_HANDLE;
    VkShaderModule fragment = VK_NULL_HANDLE;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    std::string vertexEntryPoint;
    std::string fragmentEntryPoint;
    std::vector<char> earlyZFragmentSpirv;

    void UseBorrowedProgram(const rhi::GraphicsPipelineDesc &description, VkDevice target,
                            VkPipelineCache pipelineCache, VkShaderModule vs, VkShaderModule fs,
                            VkPipelineLayout programLayout, std::vector<char> earlyZSpirv = {})
    {
        desc = description;
        device = target;
        cache = pipelineCache;
        vertex = vs;
        fragment = fs;
        vertexEntryPoint = desc.vertexEntryPoint;
        fragmentEntryPoint = desc.fragmentEntryPoint;
        earlyZFragmentSpirv = std::move(earlyZSpirv);
        layout = programLayout;
        ownsLayout = false;
    }

    void Compile() noexcept
    {
        std::array<VkFormat, rhi::GraphicsRenderingSignature::MaxColorTargets> dynamicColorFormats{};
        VkPipelineRenderingCreateInfo dynamicRenderingInfo{};
        if (desc.useDynamicRendering &&
            !rhi::BuildVkPipelineRenderingInfo(desc.renderingSignature, dynamicColorFormats, dynamicRenderingInfo))
            return;

        VkShaderModule transientEarlyZModule = VK_NULL_HANDLE;
        if (!earlyZFragmentSpirv.empty() && fragment != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            VkShaderModuleCreateInfo createInfo{};
            createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            createInfo.codeSize = earlyZFragmentSpirv.size();
            createInfo.pCode = reinterpret_cast<const uint32_t *>(earlyZFragmentSpirv.data());
            if (vkCreateShaderModule(device, &createInfo, nullptr, &transientEarlyZModule) != VK_SUCCESS)
                transientEarlyZModule = VK_NULL_HANDLE;
            std::vector<char>{}.swap(earlyZFragmentSpirv);
        }

        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        uint32_t stageCount = 1u;
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertex;
        stages[0].pName = vertexEntryPoint.c_str();
        if (fragment != VK_NULL_HANDLE) {
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = transientEarlyZModule != VK_NULL_HANDLE ? transientEarlyZModule : fragment;
            stages[1].pName = fragmentEntryPoint.c_str();
            stageCount = 2u;
        }

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        const auto &input = desc.vertexInput;
        constexpr std::array<VkFormat, 18> vertexFormats{VK_FORMAT_R32_SFLOAT,        VK_FORMAT_R32G32_SFLOAT,
                                                         VK_FORMAT_R32G32B32_SFLOAT,  VK_FORMAT_R32G32B32A32_SFLOAT,
                                                         VK_FORMAT_R32_SINT,          VK_FORMAT_R32G32_SINT,
                                                         VK_FORMAT_R32G32B32_SINT,    VK_FORMAT_R32G32B32A32_SINT,
                                                         VK_FORMAT_R32_UINT,          VK_FORMAT_R32G32_UINT,
                                                         VK_FORMAT_R32G32B32_UINT,    VK_FORMAT_R32G32B32A32_UINT,
                                                         VK_FORMAT_R16G16_SFLOAT,     VK_FORMAT_R16G16B16A16_SFLOAT,
                                                         VK_FORMAT_R8G8B8A8_UNORM,    VK_FORMAT_R8G8B8A8_SNORM,
                                                         VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UNORM};
        std::array<VkVertexInputBindingDescription, rhi::VertexInputLayout::MaxBuffers> vertexBuffers{};
        std::array<VkVertexInputAttributeDescription, rhi::VertexInputLayout::MaxAttributes> vertexAttributes{};
        for (uint32_t slot = 0; slot < input.bufferCount; ++slot) {
            vertexBuffers[slot] = {slot, input.buffers[slot].stride,
                                   input.buffers[slot].stepMode == rhi::VertexStepMode::Vertex
                                       ? VK_VERTEX_INPUT_RATE_VERTEX
                                       : VK_VERTEX_INPUT_RATE_INSTANCE};
        }
        for (uint32_t index = 0; index < input.attributeCount; ++index) {
            const auto &attribute = input.attributes[index];
            vertexAttributes[index] = {attribute.location, attribute.bufferSlot,
                                       vertexFormats[static_cast<size_t>(attribute.format)], attribute.offset};
        }
        vertexInput.vertexBindingDescriptionCount = input.bufferCount;
        vertexInput.pVertexBindingDescriptions = vertexBuffers.data();
        vertexInput.vertexAttributeDescriptionCount = input.attributeCount;
        vertexInput.pVertexAttributeDescriptions = vertexAttributes.data();
        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = GraphicsTopology(desc.topology);

        VkPipelineViewportStateCreateInfo viewport{};
        viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        const auto raster = GraphicsRasterState(desc.raster);

        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = rhi::ToVkSampleCount(desc.samples);

        const auto depth = GraphicsDepthStencilState(desc.depth, desc.stencil);

        std::array<VkPipelineColorBlendAttachmentState, rhi::GraphicsPipelineDesc::MaxColorTargets> attachments{};
        for (uint32_t index = 0; index < desc.colorTargetCount; ++index) {
            const auto &target = desc.colorTargets[index];
            attachments[index] = GraphicsColorState(target);
        }
        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = desc.colorTargetCount;
        blend.pAttachments = desc.colorTargetCount > 0 ? attachments.data() : nullptr;

        constexpr std::array<VkDynamicState, 2> dynamicStates = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
        dynamic.pDynamicStates = dynamicStates.data();

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = desc.useDynamicRendering ? &dynamicRenderingInfo : nullptr;
        pipelineInfo.stageCount = stageCount;
        pipelineInfo.pStages = stages.data();
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewport;
        pipelineInfo.pRasterizationState = &raster;
        pipelineInfo.pMultisampleState = &multisample;
        pipelineInfo.pDepthStencilState = &depth;
        pipelineInfo.pColorBlendState = &blend;
        pipelineInfo.pDynamicState = &dynamic;
        pipelineInfo.layout = layout;
        pipelineInfo.renderPass = renderPass;
        pipelineInfo.subpass = 0;

        std::shared_lock access(*cacheAccess);
        if (CompileGraphicsPipeline(device, cache, pipelineInfo, pipeline) != VK_SUCCESS &&
            pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (transientEarlyZModule != VK_NULL_HANDLE)
            vkDestroyShaderModule(device, transientEarlyZModule, nullptr);
    }

    rhi::GraphicsPipelineHandle Publish(VulkanRhiDevice &owner)
    {
        if (pipeline == VK_NULL_HANDLE)
            return {};
        const auto handle =
            owner.Register<rhi::GraphicsPipelineHandle>(owner.m_graphicsPipelines, owner.m_freeGraphicsPipeline,
                                                        GraphicsPipelinePayload{pipeline, layout, true, true});
        owner.m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
        pipeline = VK_NULL_HANDLE;
        layout = VK_NULL_HANDLE;
        return handle;
    }
};

bool VulkanRhiDevice::CreateNativeGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc, VkShaderModule vertex,
                                                   VkShaderModule fragment, VkPipelineLayout layout,
                                                   VkPipeline &pipeline,
                                                   const std::vector<char> *earlyZFragmentSpirv) const
{
    NativeGraphicsPipeline native;
    native.cacheAccess = &m_pipelineCacheAccess;
    native.UseBorrowedProgram(desc, m_device, m_pipelineCache, vertex, fragment, layout,
                              earlyZFragmentSpirv ? *earlyZFragmentSpirv : std::vector<char>{});
    native.Compile();
    pipeline = std::exchange(native.pipeline, VK_NULL_HANDLE);
    if (!pipeline)
        return false;
    m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
    return true;
}

NativeGraphicsPipelinePreparation VulkanRhiDevice::PrepareNativeGraphicsPipeline(
    const rhi::GraphicsPipelineDesc &desc, VkShaderModule vertex, VkShaderModule fragment, VkPipelineLayout layout,
    std::shared_ptr<const void> program, std::vector<char> earlyZFragmentSpirv)
{
    auto native = std::make_shared<NativeGraphicsPipeline>();
    native->cacheAccess = &m_pipelineCacheAccess;
    native->UseBorrowedProgram(desc, m_device, m_pipelineCache, vertex, fragment, layout,
                               std::move(earlyZFragmentSpirv));
    native->retainedProgram = std::move(program);
    NativeGraphicsPipelinePreparation preparation;
    preparation.publish = [this, native] {
        const auto pipeline = std::exchange(native->pipeline, VK_NULL_HANDLE);
        if (pipeline != VK_NULL_HANDLE)
            m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
        return pipeline;
    };
    preparation.completion = JobSystem::Get().Schedule([native] { native->Compile(); }, JobDomain::Render,
                                                       JobPriority::High, JobAffinity::WorkerOnly);
    native->completion = preparation.completion;
    m_pipelinePreparations.push_back(native);
    return preparation;
}

std::unique_ptr<VulkanRhiDevice::NativeGraphicsPipeline>
VulkanRhiDevice::DescribeGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc)
{
    if (!desc.vertexInput.IsValid())
        return {};
    const bool requiresFragment = desc.colorTargetCount > 0 || desc.renderingSignature.colorFormatCount > 0;
    const bool hasFragment = desc.fragmentShader.IsValid();
    if (m_device == VK_NULL_HANDLE || !desc.vertexShader.IsValid() || (requiresFragment && !hasFragment) ||
        !desc.vertexEntryPoint || (hasFragment && !desc.fragmentEntryPoint) || !desc.HasValidRenderingContract() ||
        desc.bindingLayoutCount > desc.bindingLayouts.size() || desc.colorTargetCount > desc.colorTargets.size() ||
        (desc.pushConstantBytes % 4u) != 0u ||
        (desc.pushConstantBytes > 0 && desc.pushConstantStages == rhi::ShaderStage::None))
        return {};
    if (!SupportsPipelineLayout(desc.bindingLayoutCount, desc.pushConstantBytes, "Graphics"))
        return {};

    if (desc.useDynamicRendering &&
        (!m_capabilityState.dynamicRendering.IsEnabled() || desc.renderingSignature.viewMask != 0))
        return {};
    for (uint32_t index = 0; index < desc.colorTargetCount; ++index) {
        const auto format = desc.colorTargets[index].format;
        if (!rhi::IsValidPixelFormat(format) || rhi::IsDepthFormat(format))
            return {};
    }

    const VkShaderModule vertex = Resolve(desc.vertexShader);
    const VkShaderModule fragment = hasFragment ? Resolve(desc.fragmentShader) : VK_NULL_HANDLE;
    const VkRenderPass renderPass = desc.useDynamicRendering ? VK_NULL_HANDLE : Resolve(desc.renderTargetLayout);
    if (vertex == VK_NULL_HANDLE || (hasFragment && fragment == VK_NULL_HANDLE) ||
        (!desc.useDynamicRendering && renderPass == VK_NULL_HANDLE))
        return {};

    std::array<VkDescriptorSetLayout, rhi::GraphicsPipelineDesc::MaxBindingLayouts> layouts{};
    for (uint32_t index = 0; index < desc.bindingLayoutCount; ++index) {
        layouts[index] = Resolve(desc.bindingLayouts[index]);
        if (layouts[index] == VK_NULL_HANDLE)
            return {};
    }

    VkPushConstantRange pushConstants{};
    if (desc.pushConstantBytes > 0) {
        pushConstants.stageFlags = rhi::ToVkShaderStages(desc.pushConstantStages);
        pushConstants.size = desc.pushConstantBytes;
    }
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = desc.bindingLayoutCount;
    layoutInfo.pSetLayouts = desc.bindingLayoutCount > 0 ? layouts.data() : nullptr;
    layoutInfo.pushConstantRangeCount = desc.pushConstantBytes > 0 ? 1u : 0u;
    layoutInfo.pPushConstantRanges = desc.pushConstantBytes > 0 ? &pushConstants : nullptr;
    auto native = std::make_unique<NativeGraphicsPipeline>();
    native->desc = desc;
    native->device = m_device;
    native->cache = m_pipelineCache;
    native->cacheAccess = &m_pipelineCacheAccess;
    native->vertex = vertex;
    native->fragment = fragment;
    native->renderPass = renderPass;
    native->vertexEntryPoint = desc.vertexEntryPoint;
    native->fragmentEntryPoint = desc.fragmentEntryPoint;
    if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &native->layout) != VK_SUCCESS)
        return {};
    return native;
}

rhi::GraphicsPipelineHandle VulkanRhiDevice::CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc)
{
    const auto native = DescribeGraphicsPipeline(desc);
    if (!native)
        return {};
    native->Compile();
    return native->Publish(*this);
}

rhi::GraphicsPipelinePreparation VulkanRhiDevice::PrepareGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc)
{
    std::shared_ptr<NativeGraphicsPipeline> native = DescribeGraphicsPipeline(desc);
    if (!native)
        return {};
    rhi::GraphicsPipelinePreparation preparation;
    preparation.publish = [this, native] {
        return native->pipeline ? native->Publish(*this) : rhi::GraphicsPipelineHandle{};
    };
    preparation.completion = JobSystem::Get().Schedule([native] { native->Compile(); }, JobDomain::Render,
                                                       JobPriority::High, JobAffinity::WorkerOnly);
    native->completion = preparation.completion;
    m_pipelinePreparations.push_back(native);
    return preparation;
}

rhi::RenderTargetLayoutHandle VulkanRhiDevice::RegisterRenderTargetLayout(VkRenderPass renderPass)
{
    return renderPass == VK_NULL_HANDLE
               ? rhi::RenderTargetLayoutHandle{}
               : Register<rhi::RenderTargetLayoutHandle>(m_renderTargetLayouts, m_freeRenderTargetLayout, renderPass);
}

void VulkanRhiDevice::Release(rhi::TextureViewHandle handle) noexcept
{
    Release({{}, handle}, nullptr);
}
void VulkanRhiDevice::Release(rhi::BufferHandle handle) noexcept
{
    Release(handle, nullptr);
}

void VulkanRhiDevice::Release(rhi::BufferHandle handle, GpuRetirementQueue *completionDomain) noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    if (payload && payload->owned && m_allocator != VK_NULL_HANDLE && payload->buffer != VK_NULL_HANDLE) {
        if (payload->pooledReadbackBytes > 0) {
            PooledReadbackBuffer entry{payload->buffer,
                                       payload->allocation,
                                       payload->mappedData,
                                       payload->pooledReadbackBytes,
                                       payload->concurrentQueueSharing,
                                       payload->concurrentFamilies};
            if (payload->submissionOwned) {
                RecyclePrivateReadbackBuffer(std::move(entry));
            } else {
                RetireNativeResource(
                    [this, entry = std::move(entry)]() mutable { RecyclePrivateReadbackBuffer(std::move(entry)); },
                    completionDomain);
            }
        } else {
            const VmaAllocator allocator = m_allocator;
            const VkBuffer buffer = payload->buffer;
            const VmaAllocation allocation = payload->allocation;
            if (payload->submissionOwned)
                vmaDestroyBuffer(allocator, buffer, allocation);
            else
                RetireNativeResource(
                    [allocator, buffer, allocation] { vmaDestroyBuffer(allocator, buffer, allocation); },
                    completionDomain);
        }
    }
    Release(m_buffers, m_freeBuffer, handle);
}

void VulkanRhiDevice::Release(rhi::TextureHandle handle) noexcept
{
    Release({handle, {}}, nullptr);
}

void VulkanRhiDevice::Release(rhi::TextureAllocation storage, GpuRetirementQueue *completionDomain,
                              bool deviceIdle) noexcept
{
    const auto *imagePayload = Resolve(m_textures, storage.texture);
    const auto *viewPayload = Resolve(m_textureViews, storage.view);
    const VkImage image = imagePayload && imagePayload->owned ? imagePayload->image : VK_NULL_HANDLE;
    const VkImageView view = viewPayload && viewPayload->owned ? viewPayload->view : VK_NULL_HANDLE;
    if (image || view) {
        const VkDevice device = m_device;
        const VmaAllocator allocator = m_allocator;
        const VmaAllocation allocation = image ? imagePayload->allocation : VK_NULL_HANDLE;
        auto destroy = [device, view, allocator, image, allocation] {
            if (view)
                vkDestroyImageView(device, view, nullptr);
            if (image)
                vmaDestroyImage(allocator, image, allocation);
        };
        if (deviceIdle)
            destroy();
        else
            RetireNativeResource(std::move(destroy), completionDomain);
    }
    Release(m_textureViews, m_freeTextureView, storage.view);
    Release(m_textures, m_freeTexture, storage.texture);
}
void VulkanRhiDevice::Release(rhi::SamplerHandle handle) noexcept
{
    const auto *payload = Resolve(m_samplers, handle);
    if (payload && payload->owned && m_device != VK_NULL_HANDLE && payload->sampler != VK_NULL_HANDLE) {
        const VkDevice device = m_device;
        const VkSampler sampler = payload->sampler;
        RetireNativeResource([device, sampler] { vkDestroySampler(device, sampler, nullptr); });
    }
    Release(m_samplers, m_freeSampler, handle);
}
void VulkanRhiDevice::Release(rhi::ShaderModuleHandle handle) noexcept
{
    const auto *payload = Resolve(m_shaderModules, handle);
    if (payload && payload->owned && m_device != VK_NULL_HANDLE && payload->module != VK_NULL_HANDLE) {
        const VkDevice device = m_device;
        const VkShaderModule module = payload->module;
        RetireNativeResource([device, module] { vkDestroyShaderModule(device, module, nullptr); });
    }
    Release(m_shaderModules, m_freeShaderModule, handle);
}
void VulkanRhiDevice::Release(rhi::BindingLayoutHandle handle) noexcept
{
    const auto *payload = Resolve(m_bindingLayouts, handle);
    if (payload && payload->owned && m_device != VK_NULL_HANDLE && payload->layout != VK_NULL_HANDLE) {
        const VkDevice device = m_device;
        const VkDescriptorSetLayout layout = payload->layout;
        RetireNativeResource([device, layout] { vkDestroyDescriptorSetLayout(device, layout, nullptr); });
    }
    Release(m_bindingLayouts, m_freeBindingLayout, handle);
}
void VulkanRhiDevice::Release(rhi::BindGroupHandle handle) noexcept
{
    const auto *payload = Resolve(m_bindGroups, handle);
    if (payload && payload->owned && m_device != VK_NULL_HANDLE)
        m_descriptorManager.Retire(payload->lease, vkdebug::GetDescriptorRecordingSubmissionSerial());
    Release(m_bindGroups, m_freeBindGroup, handle);
}
void VulkanRhiDevice::Release(rhi::GraphicsPipelineHandle handle) noexcept
{
    Release(handle, nullptr);
}
void VulkanRhiDevice::Release(rhi::GraphicsPipelineHandle handle, GpuRetirementQueue *completionDomain) noexcept
{
    const auto *payload = ResolvePipeline(handle);
    if (payload && m_device != VK_NULL_HANDLE) {
        const VkDevice device = m_device;
        const VkPipeline pipeline = payload->ownsPipeline ? payload->pipeline : VK_NULL_HANDLE;
        const VkPipelineLayout layout = payload->ownsLayout ? payload->layout : VK_NULL_HANDLE;
        if (pipeline != VK_NULL_HANDLE || layout != VK_NULL_HANDLE) {
            RetireNativeResource(
                [device, pipeline, layout] {
                    if (pipeline != VK_NULL_HANDLE)
                        vkDestroyPipeline(device, pipeline, nullptr);
                    if (layout != VK_NULL_HANDLE)
                        vkDestroyPipelineLayout(device, layout, nullptr);
                },
                completionDomain);
        }
    }
    Release(m_graphicsPipelines, m_freeGraphicsPipeline, handle);
}
void VulkanRhiDevice::Release(rhi::ComputePipelineHandle handle) noexcept
{
    const auto *payload = ResolvePipeline(handle);
    if (payload && m_device != VK_NULL_HANDLE) {
        const VkDevice device = m_device;
        const VkPipeline pipeline = payload->ownsPipeline ? payload->pipeline : VK_NULL_HANDLE;
        const VkPipelineLayout layout = payload->ownsLayout ? payload->layout : VK_NULL_HANDLE;
        if (pipeline != VK_NULL_HANDLE || layout != VK_NULL_HANDLE) {
            RetireNativeResource([device, pipeline, layout] {
                if (pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, pipeline, nullptr);
                if (layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, layout, nullptr);
            });
        }
    }
    Release(m_computePipelines, m_freeComputePipeline, handle);
}
void VulkanRhiDevice::Release(rhi::RenderTargetLayoutHandle handle) noexcept
{
    Release(m_renderTargetLayouts, m_freeRenderTargetLayout, handle);
}

VkImageView VulkanRhiDevice::Resolve(rhi::TextureViewHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textureViews, handle);
    return payload ? payload->view : VK_NULL_HANDLE;
}
VkBuffer VulkanRhiDevice::Resolve(rhi::BufferHandle handle) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    return payload ? payload->buffer : VK_NULL_HANDLE;
}

bool VulkanRhiDevice::UsesConcurrentQueueSharing(rhi::BufferHandle handle) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    return payload && payload->concurrentQueueSharing;
}

VkImage VulkanRhiDevice::Resolve(rhi::TextureHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textures, handle);
    return payload ? payload->image : VK_NULL_HANDLE;
}

bool VulkanRhiDevice::IsBufferConcurrentFor(rhi::BufferHandle handle, uint32_t family) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    if (!payload || !payload->concurrentQueueSharing || !payload->concurrentFamilies ||
        family == VK_QUEUE_FAMILY_IGNORED)
        return false;
    const auto &families = *payload->concurrentFamilies;
    return std::find(families.begin(), families.end(), family) != families.end();
}

bool VulkanRhiDevice::UsesConcurrentQueueSharing(rhi::TextureHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textures, handle);
    return payload && payload->concurrentQueueSharing;
}

VkSampler VulkanRhiDevice::Resolve(rhi::SamplerHandle handle) const noexcept
{
    const auto *payload = Resolve(m_samplers, handle);
    return payload ? payload->sampler : VK_NULL_HANDLE;
}
VkShaderModule VulkanRhiDevice::Resolve(rhi::ShaderModuleHandle handle) const noexcept
{
    const auto *payload = Resolve(m_shaderModules, handle);
    return payload ? payload->module : VK_NULL_HANDLE;
}
VkDescriptorSetLayout VulkanRhiDevice::Resolve(rhi::BindingLayoutHandle handle) const noexcept
{
    const auto *payload = Resolve(m_bindingLayouts, handle);
    return payload ? payload->layout : VK_NULL_HANDLE;
}
VkDescriptorSet VulkanRhiDevice::Resolve(rhi::BindGroupHandle handle) const noexcept
{
    const auto *payload = Resolve(m_bindGroups, handle);
    return payload ? payload->lease.set : VK_NULL_HANDLE;
}
VkRenderPass VulkanRhiDevice::Resolve(rhi::RenderTargetLayoutHandle handle) const noexcept
{
    const auto *payload = Resolve(m_renderTargetLayouts, handle);
    return payload ? *payload : VK_NULL_HANDLE;
}

const VulkanRhiDevice::GraphicsPipelinePayload *
VulkanRhiDevice::ResolvePipeline(rhi::GraphicsPipelineHandle handle) const noexcept
{
    return Resolve(m_graphicsPipelines, handle);
}

const VulkanRhiDevice::GraphicsPipelinePayload *
VulkanRhiDevice::ResolvePipeline(rhi::ComputePipelineHandle handle) const noexcept
{
    return Resolve(m_computePipelines, handle);
}

void VulkanRhiDevice::RetireNativeResource(std::function<void()> deleter, GpuRetirementQueue *completionDomain) noexcept
{
    if (!deleter)
        return;
    if (!completionDomain && !UsesSubmissionSerials()) {
        deleter();
        return;
    }

    try {
        auto &retirement = completionDomain ? *completionDomain : m_resourceRetirementQueue;
        retirement.Retire(std::move(deleter));
    } catch (const std::exception &error) {
        INXLOG_ERROR("GPU resource retirement failed; native allocation retained until device teardown: ",
                     error.what());
    }
}

void VulkanRhiDevice::DestroyOwnedResources() noexcept
{
    m_bindlessTexturePublisher = {};
    m_bindlessTextureUsageMarker = {};
    m_bindlessTextureTableBinding = {};
    // VkDeviceContext drains the device before destroying the RHI adapter.
    // Flush resources retired by earlier releases before destroying objects
    // that are still present in the live slot arrays.
    m_resourceRetirementQueue.FlushAll();
    ClearPrivateReadbackPool();
    if (m_device == VK_NULL_HANDLE)
        return;
    for (auto &slot : m_textureViews) {
        if (slot.occupied && slot.payload.owned && slot.payload.view != VK_NULL_HANDLE)
            vkDestroyImageView(m_device, slot.payload.view, nullptr);
        slot.payload.owned = false;
    }
    for (auto &slot : m_samplers) {
        if (slot.occupied && slot.payload.owned && slot.payload.sampler != VK_NULL_HANDLE)
            vkDestroySampler(m_device, slot.payload.sampler, nullptr);
        slot.payload.owned = false;
    }
    for (auto &slot : m_graphicsPipelines) {
        if (!slot.occupied)
            continue;
        if (slot.payload.ownsPipeline && slot.payload.pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(m_device, slot.payload.pipeline, nullptr);
        if (slot.payload.ownsLayout && slot.payload.layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(m_device, slot.payload.layout, nullptr);
        slot.payload.ownsPipeline = false;
        slot.payload.ownsLayout = false;
    }
    for (auto &slot : m_computePipelines) {
        if (!slot.occupied)
            continue;
        if (slot.payload.ownsPipeline && slot.payload.pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(m_device, slot.payload.pipeline, nullptr);
        if (slot.payload.ownsLayout && slot.payload.layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(m_device, slot.payload.layout, nullptr);
        slot.payload.ownsPipeline = false;
        slot.payload.ownsLayout = false;
    }
    for (auto &slot : m_bindGroups) {
        if (slot.occupied && slot.payload.owned && slot.payload.lease.IsValid())
            m_descriptorManager.Retire(slot.payload.lease, vkdebug::GetDescriptorRecordingSubmissionSerial());
        slot.payload.owned = false;
    }
    for (auto &slot : m_bindingLayouts) {
        if (slot.occupied && slot.payload.owned && slot.payload.layout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(m_device, slot.payload.layout, nullptr);
        slot.payload.owned = false;
    }
    for (auto &slot : m_shaderModules) {
        if (slot.occupied && slot.payload.owned && slot.payload.module != VK_NULL_HANDLE)
            vkDestroyShaderModule(m_device, slot.payload.module, nullptr);
        slot.payload.owned = false;
    }
    if (m_allocator != VK_NULL_HANDLE) {
        for (auto &slot : m_textures) {
            if (slot.occupied && slot.payload.owned && slot.payload.image != VK_NULL_HANDLE)
                vmaDestroyImage(m_allocator, slot.payload.image, slot.payload.allocation);
            slot.payload.owned = false;
        }
        for (auto &slot : m_buffers) {
            if (slot.occupied && slot.payload.owned && slot.payload.buffer != VK_NULL_HANDLE)
                vmaDestroyBuffer(m_allocator, slot.payload.buffer, slot.payload.allocation);
            slot.payload.owned = false;
        }
    }
    m_descriptorManager.Destroy();
    SaveAndDestroyPipelineCache();
}

void VulkanRhiDevice::PrepareRasterPass(const rhi::RasterPassDescription &description, VulkanRasterPass &result) const
{
    if (description.colorCount > description.colors.size())
        throw std::invalid_argument("Raster pass exceeds the color attachment limit");
    result = {};
    for (uint32_t i = 0; i < description.colorCount; ++i) {
        const auto &source = description.colors[i];
        auto &attachment = result.colors[i];
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = Resolve(source.view);
        attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        switch (source.load) {
        case rhi::AttachmentLoad::Load:
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            break;
        case rhi::AttachmentLoad::Clear:
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            break;
        case rhi::AttachmentLoad::Discard:
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            break;
        }
        attachment.storeOp = source.store == rhi::AttachmentStore::Store ? VK_ATTACHMENT_STORE_OP_STORE
                                                                         : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        for (size_t channel = 0; channel < source.clear.size(); ++channel) {
            if (rhi::IsIntegerFormat(source.format))
                attachment.clearValue.color.uint32[channel] =
                    static_cast<uint32_t>(std::clamp(double{source.clear[channel]}, 0.0, double{UINT32_MAX}));
            else
                attachment.clearValue.color.float32[channel] = source.clear[channel];
        }
        if (source.resolve.IsValid()) {
            attachment.resolveImageView = Resolve(source.resolve);
            attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.resolveMode =
                rhi::IsIntegerFormat(source.format) ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_AVERAGE_BIT;
        }
    }
    auto &rendering = result.info;
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent = {description.width, description.height};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = description.colorCount;
    rendering.pColorAttachments = description.colorCount ? result.colors.data() : nullptr;
    const auto &depth = description.depth;
    if (depth.view.IsValid()) {
        auto &attachment = result.depth;
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = Resolve(depth.view);
        attachment.imageLayout = depth.readOnly ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachment.loadOp = !depth.readOnly && depth.load == rhi::AttachmentLoad::Clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                                                        : VK_ATTACHMENT_LOAD_OP_LOAD;
        // Even STORE is a write. Read-only passes preserve the image without
        // a store access, matching the graph's dependency and barrier contract.
        attachment.storeOp = depth.readOnly                               ? VK_ATTACHMENT_STORE_OP_NONE
                             : depth.store == rhi::AttachmentStore::Store ? VK_ATTACHMENT_STORE_OP_STORE
                                                                          : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.clearValue.depthStencil = {depth.clear, depth.clearStencil};
        rendering.pDepthAttachment = &attachment;
        if (rhi::IsStencilFormat(depth.format))
            rendering.pStencilAttachment = &attachment;
    }
}

rhi::CommandEncoder VulkanRhiDevice::MakeCommandEncoder(CommandEncoderContext &context,
                                                        VkCommandBuffer commandBuffer) noexcept
{
    context = {this, commandBuffer};
    return {&context, &s_commandDispatch};
}

rhi::GraphicsCommandEncoder VulkanRhiDevice::MakeGraphicsCommandEncoder(VulkanGraphicsCommandContext &context,
                                                                        VkCommandBuffer commandBuffer) noexcept
{
    context.device = this;
    context.commandBuffer = commandBuffer;
    context.ResetBindingState();
    context.ResetMetrics();
    return {&context, &s_graphicsDispatch};
}

void VulkanRhiDevice::BindExternalGraphicsGroup(VulkanGraphicsCommandContext &context, uint32_t setIndex,
                                                VkDescriptorSet set)
{
    const auto *pipeline = ResolvePipeline(context.boundPipeline);
    assert(context.device == this && pipeline && context.commandBuffer && set && setIndex < context.boundGroups.size());
    vkdebug::CmdBindDescriptorSetsTracked("RHI.BindExternalGraphicsGroup", context.commandBuffer,
                                          VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->layout, setIndex, 1, &set, 0,
                                          nullptr);
    context.boundGroups[setIndex] = {};
#if INFERNUX_FRAME_PROFILE
    ++context.groupBinds;
#endif
}

rhi::ComputeCommandEncoder VulkanRhiDevice::MakeComputeCommandEncoder(VulkanComputeCommandContext &context,
                                                                      VkCommandBuffer commandBuffer) noexcept
{
    context.device = this;
    context.commandBuffer = commandBuffer;
    context.ResetBindingState();
    context.ResetMetrics();
    return {&context, &s_computeDispatch};
}

rhi::TransferCommandEncoder VulkanRhiDevice::MakeTransferCommandEncoder(VulkanTransferCommandContext &context,
                                                                        VkCommandBuffer commandBuffer) noexcept
{
    context = {this, commandBuffer};
    return {&context, &s_transferDispatch};
}

void VulkanRhiDevice::BeginRasterPass(void *raw, const rhi::RasterPassDescription &description, const char *,
                                      void *callbackContext, rhi::CommandEncoder::RasterCallback callback)
{
    auto &command = *static_cast<CommandEncoderContext *>(raw);
    if (!command.device || command.commandBuffer == VK_NULL_HANDLE || !callback ||
        !command.device->m_dynamicRenderingCommands.IsValid())
        return;
    std::optional<VulkanRasterPass> generated;
    const auto *native = command.preparedRaster;
    if (!native) {
        generated.emplace();
        command.device->PrepareRasterPass(description, *generated);
        native = &*generated;
    }
    command.device->m_dynamicRenderingCommands.begin(command.commandBuffer, &native->info);
    const auto &scissor = native->info.renderArea;
    if (scissor.extent.width > 0 && scissor.extent.height > 0) {
        const VkViewport viewport{static_cast<float>(scissor.offset.x),
                                  static_cast<float>(scissor.offset.y),
                                  static_cast<float>(scissor.extent.width),
                                  static_cast<float>(scissor.extent.height),
                                  0.0f,
                                  1.0f};
        vkCmdSetViewport(command.commandBuffer, 0, 1, &viewport);
        vkCmdSetScissor(command.commandBuffer, 0, 1, &scissor);
    }
    VulkanGraphicsCommandContext graphicsContext{};
    auto &bindings = command.rasterCommands ? *command.rasterCommands : graphicsContext;
    const auto encoder = command.device->MakeGraphicsCommandEncoder(bindings, command.commandBuffer);
    try {
        callback(callbackContext, encoder);
    } catch (...) {
        command.device->m_dynamicRenderingCommands.end(command.commandBuffer);
        throw;
    }
    command.device->m_dynamicRenderingCommands.end(command.commandBuffer);
    if (command.graphResourceTransitions)
        return;

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(command.commandBuffer,
                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void VulkanRhiDevice::BeginComputePass(void *raw, const char *, void *callbackContext,
                                       rhi::CommandEncoder::ComputeCallback callback)
{
    auto &command = *static_cast<CommandEncoderContext *>(raw);
    if (!command.device || command.commandBuffer == VK_NULL_HANDLE || !callback)
        return;
    VulkanComputeCommandContext computeContext{};
    rhi::ComputeCommandEncoder encoder;
    if (command.computeCommands) {
        // Keep the graph recording's counters while starting a new pass's bindings.
        command.computeCommands->ResetBindingState();
        encoder = {command.computeCommands, &s_computeDispatch};
    } else {
        encoder = command.device->MakeComputeCommandEncoder(computeContext, command.commandBuffer);
    }
    callback(callbackContext, encoder);
    if (command.graphResourceTransitions)
        return;

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                            VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void VulkanRhiDevice::RequireBufferUpload(void *raw, rhi::BufferHandle buffer, rhi::PipelineStage stages)
{
    const auto &command = *static_cast<CommandEncoderContext *>(raw);
    if (auto *reads = SubmissionReadScope::Current(command.commandBuffer))
        reads->Add(command.device->GetUploadSubmission(buffer), rhi::ToVkPipelineStages(stages));
}

void VulkanRhiDevice::RequireTextureUpload(void *raw, rhi::TextureHandle texture)
{
    const auto &command = *static_cast<CommandEncoderContext *>(raw);
    if (auto *reads = SubmissionReadScope::Current(command.commandBuffer))
        reads->Add(command.device->GetUploadSubmission(texture), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

void VulkanRhiDevice::RecordTransfer(void *raw, void *callbackContext, rhi::CommandEncoder::TransferCallback callback)
{
    auto &command = *static_cast<CommandEncoderContext *>(raw);
    if (!command.device || command.commandBuffer == VK_NULL_HANDLE || !callback)
        return;
    VulkanTransferCommandContext transferContext{};
    const auto encoder = command.device->MakeTransferCommandEncoder(transferContext, command.commandBuffer);
    callback(callbackContext, encoder);

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    vkCmdPipelineBarrier(command.commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void VulkanRhiDevice::TransitionResources(void *raw, const rhi::ResourceBarrierBatch &barriers)
{
    const auto &command = *static_cast<CommandEncoderContext *>(raw);
    auto &device = *command.device;
    assert(device.m_cmdPipelineBarrier2 && command.commandBuffer);

    const auto layout = [](rhi::TextureLayout value) {
        switch (value) {
        case rhi::TextureLayout::General:
            return VK_IMAGE_LAYOUT_GENERAL;
        case rhi::TextureLayout::ColorAttachment:
            return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case rhi::TextureLayout::DepthStencilAttachment:
            return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        case rhi::TextureLayout::DepthStencilReadOnly:
            return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        case rhi::TextureLayout::ShaderReadOnly:
            return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        case rhi::TextureLayout::TransferSource:
            return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case rhi::TextureLayout::TransferDestination:
            return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        case rhi::TextureLayout::Present:
            return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        case rhi::TextureLayout::Automatic:
        case rhi::TextureLayout::Undefined:
            return VK_IMAGE_LAYOUT_UNDEFINED;
        }
        std::terminate();
    };
    std::array<VkImageMemoryBarrier2, 16> imageStack;
    std::array<VkBufferMemoryBarrier2, 16> bufferStack;
    std::vector<VkImageMemoryBarrier2> imageHeap;
    std::vector<VkBufferMemoryBarrier2> bufferHeap;
    auto *images = imageStack.data();
    auto *buffers = bufferStack.data();
    if (barriers.textureCount > imageStack.size()) {
        imageHeap.resize(barriers.textureCount);
        images = imageHeap.data();
    }
    if (barriers.bufferCount > bufferStack.size()) {
        bufferHeap.resize(barriers.bufferCount);
        buffers = bufferHeap.data();
    }
    uint32_t imageCount = 0;
    for (uint32_t i = 0; i < barriers.textureCount; ++i) {
        const auto &input = barriers.textures[i];
        const VkImage image = device.Resolve(input.texture);
        if (!image)
            continue;
        auto &native = images[imageCount++];
        native = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        native.srcStageMask = rhi::ToVkPipelineStages(input.srcStage);
        native.srcAccessMask = rhi::ToVkAccessFlags(input.srcAccess);
        native.dstStageMask = rhi::ToVkPipelineStages(input.dstStage);
        native.dstAccessMask = rhi::ToVkAccessFlags(input.dstAccess);
        native.oldLayout = layout(input.oldLayout);
        native.newLayout = layout(input.newLayout);
        native.srcQueueFamilyIndex = input.ownership.source;
        native.dstQueueFamilyIndex = input.ownership.destination;
        native.image = image;
        native.subresourceRange = {ToVkImageAspect(input.aspect), 0, input.mipLevels, 0, input.arrayLayers};
    }
    uint32_t bufferCount = 0;
    for (uint32_t i = 0; i < barriers.bufferCount; ++i) {
        const auto &input = barriers.buffers[i];
        const VkBuffer buffer = device.Resolve(input.buffer);
        if (!buffer)
            continue;
        auto &native = buffers[bufferCount++];
        native = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        native.srcStageMask = rhi::ToVkPipelineStages(input.srcStage, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        native.srcAccessMask = rhi::ToVkAccessFlags(input.srcAccess);
        native.dstStageMask = rhi::ToVkPipelineStages(input.dstStage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        native.dstAccessMask = rhi::ToVkAccessFlags(input.dstAccess);
        native.srcQueueFamilyIndex = input.ownership.source;
        native.dstQueueFamilyIndex = input.ownership.destination;
        native.buffer = buffer;
        native.offset = input.offset;
        native.size = input.byteSize;
    }
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    VkMemoryBarrier2 orderLocalWork{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (barriers.waitForLocalWork != rhi::PipelineStage::None) {
        orderLocalWork.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        orderLocalWork.dstStageMask = rhi::ToVkPipelineStages(barriers.waitForLocalWork);
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &orderLocalWork;
    }
    dependency.imageMemoryBarrierCount = imageCount;
    dependency.pImageMemoryBarriers = images;
    dependency.bufferMemoryBarrierCount = bufferCount;
    dependency.pBufferMemoryBarriers = buffers;
    device.m_cmdPipelineBarrier2(command.commandBuffer, &dependency);
}

void VulkanRhiDevice::TransitionTextures(void *raw, const rhi::TextureBarrier *barriers, uint32_t count)
{
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    struct Scope
    {
        Access access;
        PipelineStage stages;
    };
    const auto scope = [](TextureLayout layout, bool source) noexcept -> Scope {
        constexpr auto shader =
            PipelineStage::VertexShader | PipelineStage::FragmentShader | PipelineStage::ComputeShader;
        constexpr auto depth = PipelineStage::EarlyDepth | PipelineStage::LateDepth;
        switch (layout) {
        case TextureLayout::General:
            return {Access::ShaderRead | Access::ShaderWrite, shader};
        case TextureLayout::ColorAttachment:
            return {Access::ColorRead | Access::ColorWrite, PipelineStage::ColorOutput};
        case TextureLayout::DepthStencilAttachment:
            return {Access::DepthRead | Access::DepthWrite, depth};
        case TextureLayout::DepthStencilReadOnly:
            return {Access::DepthRead | Access::ShaderRead,
                    depth | PipelineStage::FragmentShader | PipelineStage::ComputeShader};
        case TextureLayout::ShaderReadOnly:
            return {Access::ShaderRead, shader};
        case TextureLayout::TransferSource:
            return {Access::TransferRead, PipelineStage::Transfer};
        case TextureLayout::TransferDestination:
            return {Access::TransferWrite, PipelineStage::Transfer};
        case TextureLayout::Present:
            return {Access::None, source ? PipelineStage::Top : PipelineStage::Bottom};
        case TextureLayout::Automatic:
        case TextureLayout::Undefined:
            return {Access::None, source ? PipelineStage::Top : PipelineStage::AllCommands};
        }
        std::terminate();
    };
    const auto &command = *static_cast<CommandEncoderContext *>(raw);
    std::array<rhi::TextureAccessBarrier, 16> stack;
    std::vector<rhi::TextureAccessBarrier> heap;
    auto *explicitBarriers = stack.data();
    if (count > stack.size()) {
        heap.resize(count);
        explicitBarriers = heap.data();
    }
    uint32_t validCount = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &input = barriers[i];
        if (input.newLayout == TextureLayout::Undefined || input.newLayout == TextureLayout::Automatic ||
            (input.oldLayout == input.newLayout && input.newLayout != TextureLayout::General))
            continue;
        const auto *texture = command.device->Resolve(command.device->m_textures, input.texture);
        if (!texture || !texture->image)
            continue;
        const auto &desc = texture->desc;
        auto aspect = input.aspect;
        if (rhi::IsDepthFormat(desc.format)) {
            aspect = rhi::IsStencilFormat(desc.format) ? rhi::TextureAspect::DepthStencil : rhi::TextureAspect::Depth;
        }
        const auto source = scope(input.oldLayout, true);
        const auto destination = scope(input.newLayout, false);
        const uint32_t layers =
            desc.dimension == rhi::TextureDimension::Texture3D ? 1u : std::max(1u, desc.depthOrLayers);
        explicitBarriers[validCount++] = {input.texture,
                                          aspect,
                                          std::max(1u, desc.mipLevels),
                                          layers,
                                          input.oldLayout,
                                          input.newLayout,
                                          source.access,
                                          destination.access,
                                          input.srcStage == PipelineStage::None ? source.stages : input.srcStage,
                                          destination.stages,
                                          {}};
    }
    if (validCount)
        TransitionResources(raw, {explicitBarriers, validCount});
}

void VulkanRhiDevice::TransitionBuffers(void *raw, const rhi::BufferBarrier *barriers, uint32_t count)
{
    TransitionResources(raw, {nullptr, 0, barriers, count});
}

void VulkanRhiDevice::BindPipeline(void *context, rhi::GraphicsPipelineHandle pipeline)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const auto *native = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    if (!native || command.commandBuffer == VK_NULL_HANDLE) {
        command.ResetBindingState();
        return;
    }
    if (command.boundPipeline == pipeline) {
#if INFERNUX_FRAME_PROFILE
        ++command.pipelineBindSkips;
#endif
        return;
    }
    RenderStatisticsScope::BindGraphicsPipeline(command.commandBuffer, native->pipeline);
#if INFERNUX_FRAME_PROFILE
    ++command.pipelineBinds;
#endif
    command.boundPipeline = pipeline;
    command.boundGroups.fill({});
}

void VulkanRhiDevice::BindGroup(void *context, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                                rhi::BindGroupHandle group)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const auto *nativePipeline = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    const VkDescriptorSet nativeGroup = command.device ? command.device->Resolve(group) : VK_NULL_HANDLE;
    if (nativePipeline && nativeGroup != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE &&
        command.boundPipeline == pipeline) {
        if (setIndex < command.boundGroups.size() && command.boundGroups[setIndex] == group) {
#if INFERNUX_FRAME_PROFILE
            ++command.groupBindSkips;
#endif
            return;
        }
        vkdebug::CmdBindDescriptorSetsTracked("RHI.GraphicsCommandEncoder.BindGroup", command.commandBuffer,
                                              VK_PIPELINE_BIND_POINT_GRAPHICS, nativePipeline->layout, setIndex, 1,
                                              &nativeGroup, 0, nullptr);
#if INFERNUX_FRAME_PROFILE
        ++command.groupBinds;
#endif
        if (setIndex < command.boundGroups.size())
            command.boundGroups[setIndex] = group;
        const auto *payload = command.device->Resolve(command.device->m_bindGroups, group);
        if (payload)
            command.device->m_descriptorManager.MarkUsed(payload->lease,
                                                         vkdebug::GetDescriptorRecordingSubmissionSerial());
    }
}

void VulkanRhiDevice::BindGroupDynamic(void *context, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                                       rhi::BindGroupHandle group, uint32_t dynamicOffset)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const auto *nativePipeline = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    const VkDescriptorSet nativeGroup = command.device ? command.device->Resolve(group) : VK_NULL_HANDLE;
    if (nativePipeline && nativeGroup != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE &&
        command.boundPipeline == pipeline) {
        vkdebug::CmdBindDescriptorSetsTracked("RHI.GraphicsCommandEncoder.BindGroupDynamic", command.commandBuffer,
                                              VK_PIPELINE_BIND_POINT_GRAPHICS, nativePipeline->layout, setIndex, 1,
                                              &nativeGroup, 1, &dynamicOffset);
#if INFERNUX_FRAME_PROFILE
        ++command.groupBinds;
#endif
        if (setIndex < command.boundGroups.size())
            command.boundGroups[setIndex] = {};
        const auto *payload = command.device->Resolve(command.device->m_bindGroups, group);
        if (payload)
            command.device->m_descriptorManager.MarkUsed(payload->lease,
                                                         vkdebug::GetDescriptorRecordingSubmissionSerial());
    }
}

void VulkanRhiDevice::PushConstants(void *context, rhi::GraphicsPipelineHandle pipeline, rhi::ShaderStage stages,
                                    uint32_t byteSize, const void *data)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const auto *native = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    if (native && command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline == pipeline && byteSize > 0 &&
        data) {
        vkCmdPushConstants(command.commandBuffer, native->layout, rhi::ToVkShaderStages(stages), 0, byteSize, data);
    }
}

void VulkanRhiDevice::SetScissor(void *context, uint32_t x, uint32_t y, uint32_t width, uint32_t height)
{
    const auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkRect2D rect{{static_cast<int32_t>(x), static_cast<int32_t>(y)}, {width, height}};
    vkCmdSetScissor(command.commandBuffer, 0, 1, &rect);
}

void VulkanRhiDevice::SetViewport(void *context, float x, float y, float width, float height, float minDepth,
                                  float maxDepth)
{
    const auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkViewport viewport{x, y, width, height, minDepth, maxDepth};
    vkCmdSetViewport(command.commandBuffer, 0, 1, &viewport);
}

void VulkanRhiDevice::Draw(void *context, uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                           uint32_t firstInstance)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    if (command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid()) {
        vkCmdDraw(command.commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
        RenderStatisticsScope::Draw(command.commandBuffer);
    }
}

void VulkanRhiDevice::BindVertexBuffer(void *context, uint32_t slot, rhi::BufferHandle buffer, uint64_t offset,
                                       uint64_t)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkBuffer native = command.device->Resolve(buffer);
    assert(native != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE);
    vkCmdBindVertexBuffers(command.commandBuffer, slot, 1, &native, &offset);
}

void VulkanRhiDevice::BindIndexBuffer(void *context, rhi::BufferHandle buffer, rhi::IndexFormat format, uint64_t offset,
                                      uint64_t)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkBuffer native = command.device->Resolve(buffer);
    assert(native != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE);
    vkCmdBindIndexBuffer(command.commandBuffer, native, offset,
                         format == rhi::IndexFormat::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

void VulkanRhiDevice::DrawIndexed(void *context, uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                                  int32_t baseVertex, uint32_t firstInstance)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    assert(command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid());
    vkCmdDrawIndexed(command.commandBuffer, indexCount, instanceCount, firstIndex, baseVertex, firstInstance);
    RenderStatisticsScope::Draw(command.commandBuffer);
}

void VulkanRhiDevice::DrawIndexedIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset,
                                          uint32_t drawCount, uint32_t stride)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkBuffer native = command.device->Resolve(arguments);
    assert(native != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid());
    vkCmdDrawIndexedIndirect(command.commandBuffer, native, offset, drawCount, stride);
    RenderStatisticsScope::Draw(command.commandBuffer, drawCount);
}

void VulkanRhiDevice::DrawIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset, uint32_t drawCount,
                                   uint32_t stride)
{
    auto &command = *static_cast<VulkanGraphicsCommandContext *>(context);
    const VkBuffer native = command.device ? command.device->Resolve(arguments) : VK_NULL_HANDLE;
    if (command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid() && native != VK_NULL_HANDLE &&
        drawCount > 0) {
        vkCmdDrawIndirect(command.commandBuffer, native, offset, drawCount, stride);
        RenderStatisticsScope::Draw(command.commandBuffer, drawCount);
    }
}

bool VulkanRhiDevice::CanRecordCompute(void *context, rhi::ComputePipelineHandle pipeline, rhi::BindGroupHandle group)
{
    const auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    if (!command.device || command.commandBuffer == VK_NULL_HANDLE)
        return false;
    const auto *nativePipeline = command.device->ResolvePipeline(pipeline);
    const auto *nativeGroup = command.device->Resolve(command.device->m_bindGroups, group);
    if (!nativePipeline || nativePipeline->pipeline == VK_NULL_HANDLE || nativePipeline->layout == VK_NULL_HANDLE ||
        !nativeGroup || !nativeGroup->lease.IsValid() || nativeGroup->lease.device != command.device->m_deviceId)
        return false;
    const auto layout = command.device->Resolve(nativePipeline->computeSetZeroLayout);
    return layout != VK_NULL_HANDLE && layout == nativeGroup->lease.layout;
}

void VulkanRhiDevice::BindComputePipeline(void *context, rhi::ComputePipelineHandle pipeline)
{
    auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    const auto *native = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    if (!native || command.commandBuffer == VK_NULL_HANDLE) {
        command.ResetBindingState();
        return;
    }
    if (command.boundPipeline == pipeline) {
#if INFERNUX_FRAME_PROFILE
        ++command.pipelineBindSkips;
#endif
        return;
    }
    vkCmdBindPipeline(command.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, native->pipeline);
#if INFERNUX_FRAME_PROFILE
    ++command.pipelineBinds;
#endif
    command.boundPipeline = pipeline;
    command.boundGroups.fill({});
}

void VulkanRhiDevice::BindComputeGroup(void *context, rhi::ComputePipelineHandle pipeline, uint32_t setIndex,
                                       rhi::BindGroupHandle group)
{
    auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    const auto *nativePipeline = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    const VkDescriptorSet nativeGroup = command.device ? command.device->Resolve(group) : VK_NULL_HANDLE;
    if (nativePipeline && nativeGroup != VK_NULL_HANDLE && command.commandBuffer != VK_NULL_HANDLE &&
        command.boundPipeline == pipeline) {
        if (setIndex < command.boundGroups.size() && command.boundGroups[setIndex] == group) {
#if INFERNUX_FRAME_PROFILE
            ++command.groupBindSkips;
#endif
            return;
        }
        vkdebug::CmdBindDescriptorSetsTracked("RHI.ComputeCommandEncoder.BindGroup", command.commandBuffer,
                                              VK_PIPELINE_BIND_POINT_COMPUTE, nativePipeline->layout, setIndex, 1,
                                              &nativeGroup, 0, nullptr);
#if INFERNUX_FRAME_PROFILE
        ++command.groupBinds;
#endif
        if (setIndex < command.boundGroups.size())
            command.boundGroups[setIndex] = group;
        const auto *payload = command.device->Resolve(command.device->m_bindGroups, group);
        if (payload)
            command.device->m_descriptorManager.MarkUsed(payload->lease,
                                                         vkdebug::GetDescriptorRecordingSubmissionSerial());
    }
}

void VulkanRhiDevice::PushComputeConstants(void *context, rhi::ComputePipelineHandle pipeline, uint32_t byteSize,
                                           const void *data)
{
    auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    const auto *native = command.device ? command.device->ResolvePipeline(pipeline) : nullptr;
    if (native && command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline == pipeline && byteSize > 0 && data)
        vkCmdPushConstants(command.commandBuffer, native->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, byteSize, data);
}

void VulkanRhiDevice::Dispatch(void *context, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
{
    auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    if (command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid() && groupCountX > 0 &&
        groupCountY > 0 && groupCountZ > 0)
        vkCmdDispatch(command.commandBuffer, groupCountX, groupCountY, groupCountZ);
}

void VulkanRhiDevice::DispatchIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset)
{
    auto &command = *static_cast<VulkanComputeCommandContext *>(context);
    const VkBuffer native = command.device ? command.device->Resolve(arguments) : VK_NULL_HANDLE;
    if (command.commandBuffer != VK_NULL_HANDLE && command.boundPipeline.IsValid() && native != VK_NULL_HANDLE)
        vkCmdDispatchIndirect(command.commandBuffer, native, offset);
}

void VulkanRhiDevice::CopyBuffer(void *context, rhi::BufferHandle source, rhi::BufferHandle destination,
                                 const rhi::BufferCopyRegion &region)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const VkBuffer nativeSource = command.device ? command.device->Resolve(source) : VK_NULL_HANDLE;
    const VkBuffer nativeDestination = command.device ? command.device->Resolve(destination) : VK_NULL_HANDLE;
    if (command.commandBuffer == VK_NULL_HANDLE || nativeSource == VK_NULL_HANDLE ||
        nativeDestination == VK_NULL_HANDLE || region.byteSize == 0)
        return;
    if (auto *reads = SubmissionReadScope::Current(command.commandBuffer)) {
        reads->Add(command.device->GetUploadSubmission(source), VK_PIPELINE_STAGE_TRANSFER_BIT);
        reads->Add(command.device->GetUploadSubmission(destination), VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    const VkBufferCopy copy{region.sourceOffset, region.destinationOffset, region.byteSize};
    vkCmdCopyBuffer(command.commandBuffer, nativeSource, nativeDestination, 1, &copy);
    if (auto *stats = RenderStatisticsScope::Current(command.commandBuffer))
        stats->graphBufferCopyBytes += region.byteSize;
}

bool VulkanRhiDevice::FillBuffer(void *context, rhi::BufferHandle destination, uint64_t offset, uint64_t byteSize,
                                 uint32_t value)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const auto *buffer = command.device ? command.device->Resolve(command.device->m_buffers, destination) : nullptr;
    if (command.commandBuffer == VK_NULL_HANDLE || !buffer || buffer->buffer == VK_NULL_HANDLE ||
        offset > buffer->byteSize || byteSize > buffer->byteSize - offset)
        return false;
    vkCmdFillBuffer(command.commandBuffer, buffer->buffer, offset, byteSize, value);
    return true;
}

bool VulkanRhiDevice::UpdateBuffer(void *context, rhi::BufferHandle destination, uint64_t offset, const void *data,
                                   uint64_t byteSize)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const auto *buffer = command.device ? command.device->Resolve(command.device->m_buffers, destination) : nullptr;
    if (command.commandBuffer == VK_NULL_HANDLE || !buffer || buffer->buffer == VK_NULL_HANDLE ||
        offset > buffer->byteSize || byteSize > buffer->byteSize - offset)
        return false;
    if (byteSize <= rhi::InlineBufferUpdateBytes) {
        // Small control blocks stay directly in the command recording.
        vkCmdUpdateBuffer(command.commandBuffer, buffer->buffer, offset, byteSize, data);
        return true;
    }
    auto *uploads = VulkanCommandUploads::Current(*command.device, command.commandBuffer);
    return uploads && uploads->Update(command.commandBuffer, buffer->buffer, offset, data, byteSize);
}

bool VulkanRhiDevice::CopyTextureToBuffer(void *context, rhi::TextureHandle source, rhi::BufferHandle destination,
                                          const rhi::TextureBufferCopyRegion &region)
{
    return CopyTextureBuffer(context, source, destination, region, true);
}

bool VulkanRhiDevice::CopyBufferToTexture(void *context, rhi::BufferHandle source, rhi::TextureHandle destination,
                                          const rhi::TextureBufferCopyRegion &region)
{
    return CopyTextureBuffer(context, destination, source, region, false);
}

bool VulkanRhiDevice::CopyTextureBuffer(void *context, rhi::TextureHandle texture, rhi::BufferHandle handle,
                                        const rhi::TextureBufferCopyRegion &region, bool toBuffer)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const auto *image = command.device ? command.device->Resolve(command.device->m_textures, texture) : nullptr;
    const auto *buffer = command.device ? command.device->Resolve(command.device->m_buffers, handle) : nullptr;
    if (command.commandBuffer == VK_NULL_HANDLE || !image || !buffer || image->image == VK_NULL_HANDLE ||
        buffer->buffer == VK_NULL_HANDLE ||
        !rhi::PrepareTextureBufferCopy(image->desc, buffer->usage, buffer->byteSize, region, toBuffer))
        return false;
    if (auto *reads = SubmissionReadScope::Current(command.commandBuffer)) {
        reads->Add(image->uploadSubmission, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        reads->Add(buffer->uploadSubmission, VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    VkBufferImageCopy copy{};
    copy.bufferOffset = region.bufferOffset;
    copy.bufferRowLength =
        region.bytesPerRow ? region.bytesPerRow / rhi::TextureBufferCopyRegion::TexelBytes(image->desc.format) : 0;
    copy.imageSubresource = {ToVkImageAspect(region.aspect), region.textureMip, region.textureLayer, 1};
    copy.imageOffset = {static_cast<int32_t>(region.textureX), static_cast<int32_t>(region.textureY), 0};
    copy.imageExtent = {region.width, region.height, 1};
    if (toBuffer)
        vkCmdCopyImageToBuffer(command.commandBuffer, image->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               buffer->buffer, 1, &copy);
    else
        vkCmdCopyBufferToImage(command.commandBuffer, buffer->buffer, image->image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    return true;
}

void VulkanRhiDevice::CopyTexture(void *context, rhi::TextureHandle source, rhi::TextureHandle destination,
                                  const rhi::TextureCopyRegion &region)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const VkImage nativeSource = command.device ? command.device->Resolve(source) : VK_NULL_HANDLE;
    const VkImage nativeDestination = command.device ? command.device->Resolve(destination) : VK_NULL_HANDLE;
    if (command.commandBuffer == VK_NULL_HANDLE || nativeSource == VK_NULL_HANDLE ||
        nativeDestination == VK_NULL_HANDLE || region.width == 0 || region.height == 0 || region.depth == 0)
        return;
    if (auto *reads = SubmissionReadScope::Current(command.commandBuffer)) {
        reads->Add(command.device->GetUploadSubmission(source), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        reads->Add(command.device->GetUploadSubmission(destination), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }

    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    switch (region.aspect) {
    case rhi::TextureAspect::Color:
        break;
    case rhi::TextureAspect::Depth:
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        break;
    case rhi::TextureAspect::Stencil:
        aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
        break;
    case rhi::TextureAspect::DepthStencil:
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        break;
    }

    VkImageCopy copy{};
    copy.srcSubresource = {aspect, region.sourceMip, region.sourceLayer, 1};
    copy.dstSubresource = {aspect, region.destinationMip, region.destinationLayer, 1};
    copy.srcOffset = {static_cast<int32_t>(region.sourceX), static_cast<int32_t>(region.sourceY),
                      static_cast<int32_t>(region.sourceZ)};
    copy.dstOffset = {static_cast<int32_t>(region.destinationX), static_cast<int32_t>(region.destinationY),
                      static_cast<int32_t>(region.destinationZ)};
    copy.extent = {region.width, region.height, region.depth};
    vkCmdCopyImage(command.commandBuffer, nativeSource, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, nativeDestination,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
}

void VulkanRhiDevice::ResolveTexture(void *context, rhi::TextureHandle source, rhi::TextureHandle destination,
                                     const rhi::TextureResolveRegion &region)
{
    auto &command = *static_cast<VulkanTransferCommandContext *>(context);
    const VkImage nativeSource = command.device ? command.device->Resolve(source) : VK_NULL_HANDLE;
    const VkImage nativeDestination = command.device ? command.device->Resolve(destination) : VK_NULL_HANDLE;
    if (command.commandBuffer == VK_NULL_HANDLE || nativeSource == VK_NULL_HANDLE ||
        nativeDestination == VK_NULL_HANDLE || nativeSource == nativeDestination || region.width == 0 ||
        region.height == 0 || region.depth == 0)
        return;

    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    switch (region.aspect) {
    case rhi::TextureAspect::Color:
        break;
    case rhi::TextureAspect::Depth:
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        break;
    case rhi::TextureAspect::Stencil:
        aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
        break;
    case rhi::TextureAspect::DepthStencil:
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        break;
    }

    VkImageResolve resolve{};
    resolve.srcSubresource = {aspect, region.sourceMip, region.sourceLayer, 1};
    resolve.dstSubresource = {aspect, region.destinationMip, region.destinationLayer, 1};
    resolve.extent = {region.width, region.height, region.depth};
    vkCmdResolveImage(command.commandBuffer, nativeSource, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, nativeDestination,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &resolve);
}

} // namespace infernux::vk
