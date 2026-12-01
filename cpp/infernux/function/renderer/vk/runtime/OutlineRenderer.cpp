/**
 * @file OutlineRenderer.cpp
 * @brief Post-process selection outline renderer implementation
 */

#include <function/renderer/OutlineRenderer.h>
#include "InxVkCoreModular.h"
#include "MaterialDescriptor.h"
#include "MaterialPipelineManager.h"
#include "VertexInputFilter.h"
#include "shader/ShaderProgram.h"
#include "shader/ShaderReflection.h"
#include <core/error/InxError.h>
#include <core/types/ColorSpace.h>
#include <function/renderer/SceneRenderTarget.h>
#include <function/renderer/gui/BuiltinUIProgram.h>
#include <function/renderer/vk/DescriptorBindTrace.h>
#include <function/renderer/vk/RhiVulkanTypes.h>
#include <function/renderer/vk/VkDescriptorManager.h>
#include <function/renderer/vk/VkPipelineHelpers.h>
#include <function/renderer/vk/VkRenderUtils.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/resources/InxMaterial/InxMaterial.h>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <array>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

namespace
{

using infernux::vkrender::MakeMultisampleState;
using infernux::vkrender::MakeShaderStageInfo;
using infernux::vkrender::MakeTriangleListInputAssembly;
using DynamicViewportState = infernux::vkrender::DynamicViewportScissorState;

struct MeshVertexInputState
{
    VkVertexInputBindingDescription bindingDesc{};
    std::vector<VkVertexInputAttributeDescription> attrDescs;
    VkPipelineVertexInputStateCreateInfo createInfo{};

    explicit MeshVertexInputState(const ShaderReflection &vertexReflection)
        : bindingDesc(vk::GetVertexBindingDescription()),
          attrDescs(FilterVertexAttributesForReflection(vertexReflection))
    {
        initCreateInfo();
    }

    void initCreateInfo()
    {
        createInfo = {};
        createInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        createInfo.vertexBindingDescriptionCount = attrDescs.empty() ? 0u : 1u;
        createInfo.pVertexBindingDescriptions = attrDescs.empty() ? nullptr : &bindingDesc;
        createInfo.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrDescs.size());
        createInfo.pVertexAttributeDescriptions = attrDescs.empty() ? nullptr : attrDescs.data();
    }
};

VkPipelineRasterizationStateCreateInfo MakeRasterizationState(VkCullModeFlags cullMode)
{
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.lineWidth = 1.0f;
    raster.cullMode = cullMode;
    raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
    return raster;
}

VkPipelineDepthStencilStateCreateInfo MakeDepthStencilState(VkBool32 depthTestEnable, VkBool32 depthWriteEnable)
{
    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = depthTestEnable;
    depthStencil.depthWriteEnable = depthWriteEnable;
    return depthStencil;
}

VkPipelineColorBlendAttachmentState MakeOpaqueColorBlendAttachment()
{
    VkPipelineColorBlendAttachmentState colorBlendAttach{};
    colorBlendAttach.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttach.blendEnable = VK_FALSE;
    return colorBlendAttach;
}

VkPipelineColorBlendStateCreateInfo MakeColorBlendState(const VkPipelineColorBlendAttachmentState &attachment)
{
    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &attachment;
    return colorBlend;
}

const ShaderTargetCode &OutlineMaskCode()
{
    static const auto code = LoadBuiltinUIProgram(BuiltinUIProgram::SelectionOutlineMask);
    return code;
}

} // namespace

struct OutlineRenderer::Impl
{
    struct OutlineStorageBuffer
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        void *mapped = nullptr;
        size_t capacity = 0;
    };

    struct MaterialOutlinePipeline
    {
        std::string programId;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    InxVkCoreModular *core = nullptr;
    SceneRenderTarget *sceneRenderTarget = nullptr;

    rhi::GraphicsRenderingSignature outlineMaskRenderingSignature;
    VkPipeline outlineMaskPipeline = VK_NULL_HANDLE;
    VkPipelineLayout outlineMaskPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout outlineMaskDescSetLayout = VK_NULL_HANDLE;

    rhi::ShaderModuleHandle outlineMaskVertex;
    rhi::ShaderModuleHandle outlineMaskFragment;

    FullscreenRenderer compositeRenderer;
    std::shared_ptr<const FullscreenProgram> compositeProgram;
    FullscreenPipelineEntry compositePipeline;
    FullscreenParameters compositeParameters;
    FullscreenResourceInput outlineMaskInput;
    std::shared_ptr<const rhi::TextureGpuView> outlineMaskColorOwner;

    std::vector<OutlineStorageBuffer> outlineInstanceBufs;
    std::vector<OutlineStorageBuffer> outlineSkinInstanceBufs;
    std::vector<OutlineStorageBuffer> outlineSkinPaletteBufs;
    std::vector<OutlineStorageBuffer> outlineInstanceAuxBufs;

    std::vector<VkDescriptorSet> outlineGlobalsDescSets;
    std::vector<vk::DescriptorLease> outlineGlobalsDescLeases;
    std::unordered_map<std::string, MaterialOutlinePipeline> perMtlOutlinePipelines;

    void CreateOutlineMaskProgram()
    {
        auto &device = core->GetDeviceContext().GetRhiDevice();
        vkrender::CreateDescriptorSetLayout(core->GetDevice(), nullptr, 0, outlineMaskDescSetLayout);
        for (const auto &entry : OutlineMaskCode().entries) {
            const auto module =
                device.CreateShaderModule({rhi::ShaderSourceLanguage::SpirV, entry.code.data(), entry.code.size()});
            if (entry.stage == rhi::ShaderStage::Vertex)
                outlineMaskVertex = module;
            else
                outlineMaskFragment = module;
        }
    }

    void CreateOutlinePipelineLayout()
    {
        const VkPushConstantRange pushRange{VK_SHADER_STAGE_VERTEX_BIT, 0, 128};
        const VkDescriptorSetLayout sets[] = {outlineMaskDescSetLayout, core->GetPerViewDescSetLayout()};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 2;
        layout.pSetLayouts = sets;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &pushRange;
        vkCreatePipelineLayout(core->GetDevice(), &layout, nullptr, &outlineMaskPipelineLayout);
    }

    VkPipeline CreateMaskPipeline(const VkPipelineShaderStageCreateInfo stages[2], VkPipelineLayout layout,
                                  const ShaderReflection &vertexReflection)
    {
        MeshVertexInputState vertexInput(vertexReflection);
        VkPipelineInputAssemblyStateCreateInfo inputAssembly = MakeTriangleListInputAssembly();
        DynamicViewportState viewportState;
        VkPipelineRasterizationStateCreateInfo raster = MakeRasterizationState(VK_CULL_MODE_NONE);
        VkPipelineDepthStencilStateCreateInfo depthStencil = MakeDepthStencilState(VK_FALSE, VK_FALSE);
        VkPipelineMultisampleStateCreateInfo multisampling = MakeMultisampleState(VK_SAMPLE_COUNT_1_BIT);
        VkPipelineColorBlendAttachmentState colorBlendAttach = MakeOpaqueColorBlendAttachment();
        VkPipelineColorBlendStateCreateInfo colorBlend = MakeColorBlendState(colorBlendAttach);

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = stages;
        pipelineInfo.pVertexInputState = &vertexInput.createInfo;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState.viewportState;
        pipelineInfo.pRasterizationState = &raster;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState = &depthStencil;
        pipelineInfo.pColorBlendState = &colorBlend;
        pipelineInfo.pDynamicState = &viewportState.dynamicState;
        pipelineInfo.layout = layout;
        std::array<VkFormat, rhi::GraphicsRenderingSignature::MaxColorTargets> colorFormats{};
        VkPipelineRenderingCreateInfo renderingInfo{};
        if (!rhi::BuildVkPipelineRenderingInfo(outlineMaskRenderingSignature, colorFormats, renderingInfo))
            return VK_NULL_HANDLE;
        pipelineInfo.pNext = &renderingInfo;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.subpass = 0;

        VkPipeline pipeline = VK_NULL_HANDLE;
        core->GetDeviceContext().GetRhiDevice().CreateNativeGraphicsPipeline(pipelineInfo, pipeline);
        return pipeline;
    }

    bool CreateOutlinePipelines()
    {
        auto &device = core->GetDeviceContext().GetRhiDevice();
        const std::array stages = {
            MakeShaderStageInfo(VK_SHADER_STAGE_VERTEX_BIT, device.Resolve(outlineMaskVertex), "vertex_main"),
            MakeShaderStageInfo(VK_SHADER_STAGE_FRAGMENT_BIT, device.Resolve(outlineMaskFragment), "fragment_main"),
        };
        ShaderReflection vertexReflection;
        vertexReflection.LoadTargetLayout(OutlineMaskCode(), "vertex_main");
        outlineMaskPipeline = CreateMaskPipeline(stages.data(), outlineMaskPipelineLayout, vertexReflection);
        return outlineMaskPipeline != VK_NULL_HANDLE;
    }

    void DestroyOutlinePipelines()
    {
        if (!core)
            return;
        VkDevice device = core->GetDevice();
        std::vector<VkPipeline> pipelines;
        if (outlineMaskPipeline != VK_NULL_HANDLE)
            pipelines.push_back(outlineMaskPipeline);
        for (const auto &[key, entry] : perMtlOutlinePipelines) {
            (void)key;
            pipelines.push_back(entry.pipeline);
        }
        outlineMaskPipeline = VK_NULL_HANDLE;
        perMtlOutlinePipelines.clear();

        if (pipelines.empty())
            return;
        auto destroy = [device, pipelines = std::move(pipelines)] {
            for (VkPipeline pipeline : pipelines)
                vkDestroyPipeline(device, pipeline, nullptr);
        };
        if (!core->IsShuttingDown())
            core->RetireGpuResource(std::move(destroy));
        else
            destroy();
    }

    void EnsureOutlineBufferCapacity(uint32_t frameIndex, size_t instanceCount, size_t boneMatrixCount)
    {
        if (!core || frameIndex >= outlineSkinInstanceBufs.size() || frameIndex >= outlineSkinPaletteBufs.size())
            return;

        VkDevice device = core->GetDevice();
        VmaAllocator allocator = core->GetDeviceContext().GetVmaAllocator();
        if (device == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE)
            return;

        auto createStorageBuffer = [&](OutlineStorageBuffer &buf, size_t elementCount, size_t elementSize) {
            const VkDeviceSize byteSize = static_cast<VkDeviceSize>(std::max<size_t>(1, elementCount) * elementSize);
            VkBufferCreateInfo bufInfo{};
            bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufInfo.size = byteSize;
            bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocCreateInfo{};
            allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            allocCreateInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            VmaAllocationInfo allocInfo{};
            if (vmaCreateBuffer(allocator, &bufInfo, &allocCreateInfo, &buf.buffer, &buf.allocation, &allocInfo) ==
                VK_SUCCESS) {
                buf.mapped = allocInfo.pMappedData;
                buf.capacity = elementCount;
            }
        };

        auto ensureCapacity = [&](OutlineStorageBuffer &buffer, size_t count, size_t stride) {
            const size_t required = std::max<size_t>(1, count);
            if (buffer.buffer != VK_NULL_HANDLE && buffer.capacity >= required)
                return;
            if (buffer.buffer != VK_NULL_HANDLE) {
                const VkBuffer retiredBuffer = buffer.buffer;
                const VmaAllocation retiredAllocation = buffer.allocation;
                core->RetireGpuResource([allocator, retiredBuffer, retiredAllocation] {
                    vmaDestroyBuffer(allocator, retiredBuffer, retiredAllocation);
                });
            }
            buffer = OutlineStorageBuffer{};
            createStorageBuffer(buffer, std::max<size_t>(required, 64), stride);
        };
        ensureCapacity(outlineInstanceBufs[frameIndex], instanceCount, sizeof(glm::mat4));
        ensureCapacity(outlineInstanceAuxBufs[frameIndex], instanceCount, sizeof(GPUInstanceAuxData));
        ensureCapacity(outlineSkinInstanceBufs[frameIndex], instanceCount, sizeof(GPUSkinInstanceData));
        ensureCapacity(outlineSkinPaletteBufs[frameIndex], boneMatrixCount, sizeof(glm::mat4));
        auto &skinInstance = outlineSkinInstanceBufs[frameIndex];
        auto &skinPalette = outlineSkinPaletteBufs[frameIndex];

        if (frameIndex < outlineGlobalsDescSets.size() && outlineGlobalsDescSets[frameIndex] != VK_NULL_HANDLE) {
            for (const auto &[binding, buffer] :
                 std::array<std::pair<uint32_t, VkBuffer>, 4>{{{1, outlineInstanceBufs[frameIndex].buffer},
                                                               {4, outlineInstanceAuxBufs[frameIndex].buffer},
                                                               {5, outlineInstanceBufs[frameIndex].buffer},
                                                               {6, outlineInstanceBufs[frameIndex].buffer}}}) {
                VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
                vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[frameIndex], binding,
                                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, info);
            }
            if (skinInstance.buffer != VK_NULL_HANDLE) {
                VkDescriptorBufferInfo skinInstInfo{skinInstance.buffer, 0, VK_WHOLE_SIZE};
                vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[frameIndex], 2,
                                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, skinInstInfo);
            }
            if (skinPalette.buffer != VK_NULL_HANDLE) {
                VkDescriptorBufferInfo skinPaletteInfo{skinPalette.buffer, 0, VK_WHOLE_SIZE};
                vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[frameIndex], 3,
                                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, skinPaletteInfo);
            }
        }
    }

    void CreateOutlineMaterialResources()
    {
        VkDevice device = core->GetDevice();
        const uint32_t framesInFlight = core->GetMaxFramesInFlight();
        outlineInstanceBufs.resize(framesInFlight);
        outlineSkinInstanceBufs.resize(framesInFlight);
        outlineSkinPaletteBufs.resize(framesInFlight);
        outlineInstanceAuxBufs.resize(framesInFlight);
        for (uint32_t i = 0; i < framesInFlight; ++i)
            EnsureOutlineBufferCapacity(i, 1, 1);

        VkDescriptorSetLayout globalsLayout = core->GetGlobalsDescSetLayout();
        auto &descriptorManager = core->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
        outlineGlobalsDescSets.resize(framesInFlight);
        outlineGlobalsDescLeases.reserve(framesInFlight);

        for (uint32_t i = 0; i < framesInFlight; ++i) {
            auto lease = descriptorManager.Allocate(globalsLayout, vk::DescriptorArena::ViewPersistent);
            if (!lease.IsValid()) {
                INXLOG_ERROR("OutlineRenderer: Failed to allocate outline globals descriptor set for frame ", i);
                continue;
            }
            outlineGlobalsDescSets[i] = lease.set;
            outlineGlobalsDescLeases.push_back(lease);

            VkDescriptorBufferInfo ssboBufInfo{outlineInstanceBufs[i].buffer, 0, VK_WHOLE_SIZE};
            vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[i], 1,
                                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssboBufInfo);
            for (uint32_t binding : {5u, 6u})
                vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[i], binding,
                                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssboBufInfo);

            if (i < outlineSkinInstanceBufs.size() && i < outlineSkinPaletteBufs.size()) {
                if (outlineSkinInstanceBufs[i].buffer != VK_NULL_HANDLE) {
                    VkDescriptorBufferInfo skinInstInfo{outlineSkinInstanceBufs[i].buffer, 0, VK_WHOLE_SIZE};
                    vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[i], 2,
                                                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, skinInstInfo);
                }
                if (outlineSkinPaletteBufs[i].buffer != VK_NULL_HANDLE) {
                    VkDescriptorBufferInfo skinPaletteInfo{outlineSkinPaletteBufs[i].buffer, 0, VK_WHOLE_SIZE};
                    vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[i], 3,
                                                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, skinPaletteInfo);
                }
            }
            if (i < outlineInstanceAuxBufs.size() && outlineInstanceAuxBufs[i].buffer != VK_NULL_HANDLE) {
                VkDescriptorBufferInfo instanceAuxInfo{outlineInstanceAuxBufs[i].buffer, 0,
                                                       sizeof(GPUInstanceAuxData)};
                vkrender::UpdateDescriptorSetWithBuffer(device, outlineGlobalsDescSets[i], 4,
                                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, instanceAuxInfo);
            }
        }
    }

    VkPipeline GetOrCreateMtlOutlinePipeline(InxMaterial *material)
    {
        MaterialRenderData *renderData = core->GetMaterialPipelineManager().GetRenderData(material->GetMaterialKey());
        const ShaderProgram *program = renderData && renderData->isValid ? renderData->shaderProgram.get() : nullptr;
        if (!program)
            return VK_NULL_HANDLE;
        const std::string programId = program->GetShaderId();
        std::string key = material->GetMaterialKey();
        if (key.empty())
            key = material->GetName();

        auto it = perMtlOutlinePipelines.find(key);
        if (it != perMtlOutlinePipelines.end()) {
            if (it->second.programId == programId)
                return it->second.pipeline;
            const VkDevice device = core->GetDevice();
            const VkPipeline retired = it->second.pipeline;
            core->RetireGpuResource([device, retired] { vkDestroyPipeline(device, retired, nullptr); });
            perMtlOutlinePipelines.erase(it);
        }

        VkShaderModule vertModule = program->GetVertexModule();
        VkShaderModule fragModule = core->GetDeviceContext().GetRhiDevice().Resolve(outlineMaskFragment);
        if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE)
            return VK_NULL_HANDLE;

        std::array<VkPipelineShaderStageCreateInfo, 2> stages = {
            MakeShaderStageInfo(VK_SHADER_STAGE_VERTEX_BIT, vertModule, program->GetVertexEntryPoint().c_str()),
            MakeShaderStageInfo(VK_SHADER_STAGE_FRAGMENT_BIT, fragModule, "fragment_main"),
        };

        VkPipeline pipeline =
            CreateMaskPipeline(stages.data(), program->GetPipelineLayout(), program->GetVertexReflection());
        if (pipeline == VK_NULL_HANDLE) {
            INXLOG_WARN("OutlineRenderer: Failed to create per-material outline pipeline for '", material->GetName(),
                        "'");
            return VK_NULL_HANDLE;
        }

        perMtlOutlinePipelines[key] = {programId, pipeline};
        return pipeline;
    }
};

OutlineRenderer::OutlineRenderer() : m_impl(std::make_unique<Impl>())
{
}

OutlineRenderer::~OutlineRenderer()
{
    Cleanup();
}

bool OutlineRenderer::Initialize(rhi::RendererBackendHost *backend, SceneRenderTarget *sceneTarget)
{
    if (m_resourcesReady)
        return true;

    auto *core = static_cast<InxVkCoreModular *>(backend);
    if (!core || !sceneTarget || !sceneTarget->IsReady() || !sceneTarget->GetOutlineAttachments() ||
        !sceneTarget->GetOutlineAttachments()->color) {
        INXLOG_WARN("OutlineRenderer::Initialize: backend or SceneRenderTarget not ready");
        return false;
    }

    m_impl->core = core;
    m_impl->sceneRenderTarget = sceneTarget;

    m_impl->compositeRenderer.Initialize(core);
    const auto program = m_impl->compositeRenderer.AcquireProgram("infernux/editor/outline_composite");
    if (!program) {
        if (!m_missingShadersReported)
            INXLOG_WARN("OutlineRenderer: outline composite program is unavailable");
        m_missingShadersReported = true;
        return false;
    }
    m_missingShadersReported = false;
    m_impl->compositeProgram = program;
    m_impl->compositeParameters = FullscreenRenderer::PrepareParameters(
        *program,
        {{"outline_color", std::array<float, 4>{}}, {"texel_size", std::array<float, 2>{}}, {"outline_width", 3.0f}});
    m_impl->outlineMaskColorOwner = sceneTarget->GetOutlineAttachments()->sampledColor;
    m_impl->outlineMaskInput.view = m_impl->outlineMaskColorOwner->GetView();
    m_impl->outlineMaskInput.format = rhi::PixelFormat::RGBA8UNorm;
    m_impl->outlineMaskInput.sampler = m_impl->outlineMaskColorOwner->GetSampler();
    m_impl->CreateOutlineMaskProgram();
    m_impl->CreateOutlinePipelineLayout();
    m_impl->CreateOutlineMaterialResources();

    m_resourcesReady = true;
    return true;
}

void OutlineRenderer::Cleanup(bool waitForIdle)
{
    if (!m_impl || !m_impl->core)
        return;

    InxVkCoreModular *core = m_impl->core;
    VkDevice device = core->GetDevice();
    if (device == VK_NULL_HANDLE)
        return;

    if (waitForIdle && !core->IsShuttingDown()) {
        core->WaitForPresentation();
        core->GetDeviceContext().WaitIdle();
    }

    auto &descriptorManager = core->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
    for (const auto &lease : m_impl->outlineGlobalsDescLeases)
        descriptorManager.Retire(lease);
    m_impl->outlineGlobalsDescLeases.clear();

    m_impl->DestroyOutlinePipelines();
    vkrender::SafeDestroy(device, m_impl->outlineMaskPipelineLayout);
    vkrender::SafeDestroy(device, m_impl->outlineMaskDescSetLayout);

    m_impl->outlineGlobalsDescSets.clear();

    VmaAllocator allocator = core->GetDeviceContext().GetVmaAllocator();
    for (auto &instBuf : m_impl->outlineInstanceBufs) {
        if (instBuf.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(allocator, instBuf.buffer, instBuf.allocation);
    }
    m_impl->outlineInstanceBufs.clear();
    for (auto &skinBuf : m_impl->outlineSkinInstanceBufs) {
        if (skinBuf.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(allocator, skinBuf.buffer, skinBuf.allocation);
    }
    m_impl->outlineSkinInstanceBufs.clear();
    for (auto &skinBuf : m_impl->outlineSkinPaletteBufs) {
        if (skinBuf.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(allocator, skinBuf.buffer, skinBuf.allocation);
    }
    m_impl->outlineSkinPaletteBufs.clear();
    for (auto &auxBuf : m_impl->outlineInstanceAuxBufs) {
        if (auxBuf.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(allocator, auxBuf.buffer, auxBuf.allocation);
    }
    m_impl->outlineInstanceAuxBufs.clear();

    m_impl->compositeRenderer.Destroy();
    auto &rhiDevice = core->GetDeviceContext().GetRhiDevice();
    rhiDevice.Release(m_impl->outlineMaskVertex);
    rhiDevice.Release(m_impl->outlineMaskFragment);
    m_impl->outlineMaskVertex = {};
    m_impl->outlineMaskFragment = {};
    m_impl->outlineMaskInput = {};
    m_impl->outlineMaskColorOwner.reset();
    m_impl->compositePipeline = {};
    m_impl->compositeProgram.reset();
    m_impl->outlineMaskRenderingSignature = {};
    m_resourcesReady = false;
    m_impl->core = nullptr;
    m_impl->sceneRenderTarget = nullptr;
}

bool OutlineRenderer::EnsureGraphPipelines(const rhi::GraphicsRenderingSignature &maskSignature,
                                           const rhi::GraphicsRenderingSignature &compositeSignature)
{
    if (!m_resourcesReady || !maskSignature.IsValid() || !compositeSignature.IsValid())
        return false;
    const auto program = m_impl->compositeRenderer.AcquireProgram("infernux/editor/outline_composite");
    if (program->code != m_impl->compositeProgram->code) {
        m_impl->compositeParameters =
            FullscreenRenderer::PrepareParameters(*program, {{"outline_color", std::array<float, 4>{}},
                                                             {"texel_size", std::array<float, 2>{}},
                                                             {"outline_width", 3.0f}});
        m_impl->compositeProgram = program;
    }
    FullscreenPipelineKey key;
    key.shaderName = program->shaderId;
    key.program = program;
    key.colorFormats[0] = compositeSignature.colorFormats[0];
    key.depthFormat = compositeSignature.depthFormat;
    key.samples = compositeSignature.samples;
    key.alphaBlend = true;
    key.colorWriteMask = 0x07;
    key.useDynamicRendering = true;
    m_impl->compositePipeline = m_impl->compositeRenderer.EnsurePipeline(key);
    if (m_impl->outlineMaskRenderingSignature == maskSignature && m_impl->outlineMaskPipeline != VK_NULL_HANDLE)
        return true;
    m_impl->DestroyOutlinePipelines();
    m_impl->outlineMaskRenderingSignature = maskSignature;
    return m_impl->CreateOutlinePipelines();
}

void OutlineRenderer::RecordMaskDraws(rhi::CommandRecordingHandle command, const std::vector<DrawCall> &drawCalls,
                                      rhi::BindGroupHandle perViewGroup, rhi::BufferHandle viewGlobalsBuffer)
{
    const auto cmdBuf = static_cast<VkCommandBuffer>(command.native);
    if (!m_resourcesReady || !HasActiveOutline() || cmdBuf == VK_NULL_HANDLE ||
        m_impl->outlineMaskPipeline == VK_NULL_HANDLE || m_impl->outlineInstanceBufs.empty()) {
        return;
    }
    auto *core = m_impl->core;
    auto &rhiDevice = core->GetDeviceContext().GetRhiDevice();
    const VkDescriptorSet perViewDescSet = rhiDevice.Resolve(perViewGroup);
    const VkBuffer vkGlobalsBuffer = rhiDevice.Resolve(viewGlobalsBuffer);
    if (perViewDescSet == VK_NULL_HANDLE || vkGlobalsBuffer == VK_NULL_HANDLE) {
        INXLOG_ERROR("OutlineRenderer::RecordMaskDraws received an invalid per-view bind group or globals buffer");
        return;
    }

    uint32_t frameIdx = core->GetCurrentFrameSlot() % static_cast<uint32_t>(m_impl->outlineInstanceBufs.size());
    size_t selectedDrawCount = 0, selectedBoneCount = 0;
    for (const auto &dc : drawCalls) {
        if (!IsOutlinedObject(dc.objectId))
            continue;
        ++selectedDrawCount;
        if (dc.skinBoneMatrices)
            selectedBoneCount += dc.skinBoneMatrices->size();
    }
    m_impl->EnsureOutlineBufferCapacity(frameIdx, selectedDrawCount, selectedBoneCount);
    const VkDescriptorBufferInfo globals{vkGlobalsBuffer, 0, sizeof(EngineGlobalsUBO)};
    vkrender::UpdateDescriptorSetWithBuffer(core->GetDevice(), m_impl->outlineGlobalsDescSets[frameIdx], 0,
                                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, globals);
    uint32_t instanceIndex = 0, boneOffset = 0;

    for (const auto &dc : drawCalls) {
        if (!IsOutlinedObject(dc.objectId))
            continue;

        if (!core->BindObjectGeometry(cmdBuf, dc.objectId))
            continue;

        struct PushConstants
        {
            glm::mat4 model;
            glm::mat4 normalMat;
        };

        PushConstants pushData;
        pushData.model = dc.worldMatrix;
        glm::mat3 normalMat3 = glm::transpose(glm::inverse(glm::mat3(dc.worldMatrix)));
        pushData.normalMat = glm::mat4(normalMat3);

        bool usePerMaterialPipeline = false;
        if (dc.material) {
            MaterialRenderData *renderData = core->ResolveMeshMaterial(dc.material);
            const ShaderProgram *fwdProgram =
                renderData && renderData->isValid ? renderData->shaderProgram.get() : nullptr;
            if (dc.devicePose.value && fwdProgram && !fwdProgram->UsesDevicePoseABI())
                continue;
            if (fwdProgram) {
                VkPipeline mtlPipeline = m_impl->GetOrCreateMtlOutlinePipeline(dc.material.get());
                VkDescriptorSet mtlDescSet =
                    renderData && renderData->isValid ? renderData->descriptorSet : VK_NULL_HANDLE;
                if (dc.parameterBlock) {
                    const auto *descriptor =
                        core->GetMaterialPipelineManager().GetDescriptorManager().GetOrCreateRendererDescriptorSet(
                            *dc.material, *fwdProgram, dc.parameterBlock);
                    mtlDescSet = descriptor && descriptor->isValid ? descriptor->descriptorSet : VK_NULL_HANDLE;
                }
                const VkPipelineLayout layout = fwdProgram->GetPipelineLayout();

                if (mtlPipeline != VK_NULL_HANDLE && mtlDescSet != VK_NULL_HANDLE) {
                    std::memcpy(static_cast<glm::mat4 *>(m_impl->outlineInstanceBufs[frameIdx].mapped) + instanceIndex,
                                &dc.worldMatrix, sizeof(glm::mat4));
                    if (frameIdx < m_impl->outlineInstanceAuxBufs.size() &&
                        m_impl->outlineInstanceAuxBufs[frameIdx].mapped) {
                        GPUInstanceAuxData aux{};
                        aux.previousModel = dc.worldMatrix;
                        aux.objectId = PackGPUObjectId(dc.pickingObjectId != 0 ? dc.pickingObjectId : dc.objectId);
                        aux.layerMask = dc.layerMask;
                        ApplyDevicePose(aux, dc.devicePose);
                        std::memcpy(static_cast<GPUInstanceAuxData *>(m_impl->outlineInstanceAuxBufs[frameIdx].mapped) +
                                        instanceIndex,
                                    &aux, sizeof(aux));
                    }
                    GPUSkinInstanceData skinData{};
                    if (dc.skinBoneMatrices && !dc.skinBoneMatrices->empty() &&
                        frameIdx < m_impl->outlineSkinInstanceBufs.size() &&
                        frameIdx < m_impl->outlineSkinPaletteBufs.size()) {
                        auto &skinInstance = m_impl->outlineSkinInstanceBufs[frameIdx];
                        auto &skinPalette = m_impl->outlineSkinPaletteBufs[frameIdx];
                        if (skinInstance.mapped && skinPalette.mapped &&
                            skinPalette.capacity >= boneOffset + dc.skinBoneMatrices->size()) {
                            skinData.boneOffset = boneOffset;
                            skinData.boneCount = static_cast<uint32_t>(dc.skinBoneMatrices->size());
                            skinData.flags = kGPUSkinFlagEnabled;
                            std::memcpy(static_cast<glm::mat4 *>(skinPalette.mapped) + boneOffset,
                                        dc.skinBoneMatrices->data(), dc.skinBoneMatrices->size() * sizeof(glm::mat4));
                        }
                    }
                    if (frameIdx < m_impl->outlineSkinInstanceBufs.size() &&
                        m_impl->outlineSkinInstanceBufs[frameIdx].mapped)
                        std::memcpy(
                            static_cast<GPUSkinInstanceData *>(m_impl->outlineSkinInstanceBufs[frameIdx].mapped) +
                                instanceIndex,
                            &skinData, sizeof(GPUSkinInstanceData));

                    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, mtlPipeline);
                    vkdebug::CmdBindDescriptorSetsTracked("OutlineRenderer.RenderOutlineMask.Set0", cmdBuf,
                                                          VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &mtlDescSet, 0,
                                                          nullptr);
                    vkdebug::CmdBindDescriptorSetsTracked("OutlineRenderer.RenderOutlineMask.Set1", cmdBuf,
                                                          VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
                                                          &perViewDescSet, 0, nullptr);

                    VkDescriptorSet globalsDescSet =
                        core->ResolvePoseGlobalsBinding(m_impl->outlineGlobalsDescSets[frameIdx], dc.devicePose);
                    vkdebug::CmdBindDescriptorSetsTracked("OutlineRenderer.RenderOutlineMask.Set2", cmdBuf,
                                                          VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1,
                                                          &globalsDescSet, 0, nullptr);

                    if (fwdProgram->UsesBindlessTextureABI()) {
                        const VkDescriptorSet textures =
                            rhiDevice.Resolve(rhiDevice.GetBindlessTextureTableBinding().group);
                        vkdebug::CmdBindDescriptorSetsTracked("OutlineRenderer.RenderOutlineMask.Set3", cmdBuf,
                                                              VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, 1, &textures,
                                                              0, nullptr);
                        const auto *indices =
                            core->GetMaterialPipelineManager().GetDescriptorManager().GetBindlessTextureIndices(
                                mtlDescSet);
                        rhiDevice.MarkBindlessTexturesUsed(indices && !indices->empty() ? indices->data() : nullptr,
                                                           indices ? indices->size() : 0);
                    }

                    if (!fwdProgram->GetVertexReflection().GetPushConstants().empty())
                        vkCmdPushConstants(cmdBuf, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushConstants),
                                           &pushData);

                    vkCmdDrawIndexed(cmdBuf, dc.indexCount, 1, dc.indexStart, dc.vertexStart, instanceIndex++);
                    boneOffset += skinData.boneCount;
                    usePerMaterialPipeline = true;
                }
            }
        }

        if (!usePerMaterialPipeline && !dc.material) {
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->outlineMaskPipeline);
            vkdebug::CmdBindDescriptorSetsTracked("OutlineRenderer.RenderOutlineMask.FallbackSet1", cmdBuf,
                                                  VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->outlineMaskPipelineLayout, 1,
                                                  1, &perViewDescSet, 0, nullptr);
            vkCmdPushConstants(cmdBuf, m_impl->outlineMaskPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                               sizeof(PushConstants), &pushData);
            vkCmdDrawIndexed(cmdBuf, dc.indexCount, 1, dc.indexStart, dc.vertexStart, 0);
        }
    }
}

void OutlineRenderer::RecordCompositeDraw(rhi::CommandRecordingHandle command, bool writesDisplayRgb)
{
    const auto cmdBuf = static_cast<VkCommandBuffer>(command.native);
    if (!m_resourcesReady || !HasActiveOutline() || cmdBuf == VK_NULL_HANDLE)
        return;
    const auto color = writesDisplayRgb ? m_outlineColor : inx::color::SrgbToLinear(m_outlineColor);
    const ShaderParameterValue values[] = {
        std::array<float, 4>{color.r, color.g, color.b, color.a},
        std::array<float, 2>{1.0f / m_impl->sceneRenderTarget->GetWidth(),
                             1.0f / m_impl->sceneRenderTarget->GetHeight()},
        m_outlinePixelWidth,
    };
    m_impl->compositeRenderer.ResetPool();
    auto &device = m_impl->core->GetDeviceContext().GetRhiDevice();
    vk::VulkanGraphicsCommandContext context;
    auto encoder = device.MakeGraphicsCommandEncoder(context, cmdBuf);
    m_impl->compositeRenderer.DrawProgram(encoder, m_impl->compositePipeline, &m_impl->outlineMaskInput,
                                          m_impl->compositeParameters, values);
}

} // namespace infernux
