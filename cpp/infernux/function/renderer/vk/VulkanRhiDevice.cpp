#include "VulkanRhiDevice.h"
#include "GraphicsPipelineStateVulkan.h"
#include "VulkanCommandUploads.h"
#include <core/types/ShaderBuildStatistics.h>

#include "DescriptorBindTrace.h"
#include "RenderStatisticsScope.h"
#include "RhiVulkanTypes.h"

#include <core/log/InxLog.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiPipelinePreparation.h>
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
#include <fstream>
#include <mutex>
#include <new>
#include <utility>

namespace infernux::vk
{

namespace
{

rhi::FormatFeature RequiredFormatFeatures(rhi::TextureUsageFlags usage)
{
    rhi::FormatFeature required = rhi::FormatFeature::None;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::Sampled))
        required |= rhi::FormatFeature::Sampled;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::Storage))
        required |= rhi::FormatFeature::Storage;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::ColorAttachment))
        required |= rhi::FormatFeature::ColorAttachment;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::DepthStencilAttachment))
        required |= rhi::FormatFeature::DepthStencilAttachment;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::TransferSource))
        required |= rhi::FormatFeature::TransferSource;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::TransferDestination))
        required |= rhi::FormatFeature::TransferDestination;
    return required;
}

VkImageType ToVkImageType(rhi::TextureDimension dimension)
{
    switch (dimension) {
    case rhi::TextureDimension::Texture1D:
        return VK_IMAGE_TYPE_1D;
    case rhi::TextureDimension::Texture2D:
        return VK_IMAGE_TYPE_2D;
    case rhi::TextureDimension::Texture3D:
        return VK_IMAGE_TYPE_3D;
    }
    return VK_IMAGE_TYPE_MAX_ENUM;
}

std::optional<rhi::TextureDesc> DescribeNativeTexture(const VkImageCreateInfo &info)
{
    rhi::TextureDesc desc;
    switch (info.imageType) {
    case VK_IMAGE_TYPE_1D:
        desc.dimension = rhi::TextureDimension::Texture1D;
        break;
    case VK_IMAGE_TYPE_2D:
        desc.dimension = rhi::TextureDimension::Texture2D;
        break;
    case VK_IMAGE_TYPE_3D:
        desc.dimension = rhi::TextureDimension::Texture3D;
        break;
    default:
        return std::nullopt;
    }
    desc.width = info.extent.width;
    desc.height = info.extent.height;
    desc.depthOrLayers = info.imageType == VK_IMAGE_TYPE_3D ? info.extent.depth : info.arrayLayers;
    desc.mipLevels = info.mipLevels;
    desc.format = rhi::FromVkFormat(info.format);
    desc.usage = rhi::FromVkTextureUsage(info.usage);
    desc.samples = rhi::FromVkSampleCount(info.samples);
    desc.cubeCompatible = (info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
    desc.mutableFormat = (info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
    return desc;
}

uint64_t AllocationResidentBytes(VmaAllocator allocator, VmaAllocation allocation) noexcept
{
    if (!allocation)
        return 0;
    VmaAllocationInfo info{};
    vmaGetAllocationInfo(allocator, allocation, &info);
    return info.size;
}

bool HasTextureDescription(const rhi::TextureDesc &desc) noexcept
{
    return desc.format != rhi::PixelFormat::Undefined || desc.usage != rhi::TextureUsageFlags::None;
}

VkImageViewType ToVkImageViewType(rhi::TextureViewDimension dimension)
{
    switch (dimension) {
    case rhi::TextureViewDimension::Texture1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case rhi::TextureViewDimension::Texture1DArray:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case rhi::TextureViewDimension::Texture2D:
        return VK_IMAGE_VIEW_TYPE_2D;
    case rhi::TextureViewDimension::Texture2DArray:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case rhi::TextureViewDimension::Texture3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case rhi::TextureViewDimension::Cube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case rhi::TextureViewDimension::CubeArray:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    }
    return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
}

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

VkFilter ToVkFilter(rhi::FilterMode filter)
{
    return filter == rhi::FilterMode::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

VkSamplerMipmapMode ToVkMipFilter(rhi::FilterMode filter)
{
    return filter == rhi::FilterMode::Nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
}

VkSamplerAddressMode ToVkAddressMode(rhi::AddressMode address)
{
    switch (address) {
    case rhi::AddressMode::Repeat:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case rhi::AddressMode::MirroredRepeat:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case rhi::AddressMode::ClampToEdge:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
    return VK_SAMPLER_ADDRESS_MODE_MAX_ENUM;
}

VkDescriptorType ToVkDescriptorType(rhi::BindingType type)
{
    switch (type) {
    case rhi::BindingType::UniformBuffer:
        return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case rhi::BindingType::StorageBuffer:
        return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case rhi::BindingType::SampledTexture:
        return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case rhi::BindingType::StorageTexture:
        return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case rhi::BindingType::Sampler:
        return VK_DESCRIPTOR_TYPE_SAMPLER;
    case rhi::BindingType::CombinedTextureSampler:
        return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    return VK_DESCRIPTOR_TYPE_MAX_ENUM;
}

VkCompareOp ToVkCompareOp(rhi::CompareFunction function)
{
    switch (function) {
    case rhi::CompareFunction::Never:
        return VK_COMPARE_OP_NEVER;
    case rhi::CompareFunction::Less:
        return VK_COMPARE_OP_LESS;
    case rhi::CompareFunction::Equal:
        return VK_COMPARE_OP_EQUAL;
    case rhi::CompareFunction::LessEqual:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case rhi::CompareFunction::Greater:
        return VK_COMPARE_OP_GREATER;
    case rhi::CompareFunction::NotEqual:
        return VK_COMPARE_OP_NOT_EQUAL;
    case rhi::CompareFunction::GreaterEqual:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case rhi::CompareFunction::Always:
        return VK_COMPARE_OP_ALWAYS;
    }
    return VK_COMPARE_OP_MAX_ENUM;
}

bool IsCoreVersionAtLeast(uint32_t version, uint32_t major, uint32_t minor) noexcept
{
    return VK_VERSION_MAJOR(version) > major ||
           (VK_VERSION_MAJOR(version) == major && VK_VERSION_MINOR(version) >= minor);
}

bool HasExtension(const std::vector<VkExtensionProperties> &extensions, const char *name) noexcept
{
    return std::any_of(extensions.begin(), extensions.end(), [name](const VkExtensionProperties &extension) {
        return std::strcmp(extension.extensionName, name) == 0;
    });
}

template <typename Feature> void AppendFeature(void *&tail, VkPhysicalDeviceFeatures2 &root, Feature &feature) noexcept
{
    auto *node = reinterpret_cast<VkBaseOutStructure *>(&feature);
    node->pNext = nullptr;
    if (tail == nullptr)
        root.pNext = node;
    else
        reinterpret_cast<VkBaseOutStructure *>(tail)->pNext = node;
    tail = node;
}

template <typename Property>
void AppendProperty(void *&tail, VkPhysicalDeviceProperties2 &root, Property &property) noexcept
{
    auto *node = reinterpret_cast<VkBaseOutStructure *>(&property);
    node->pNext = nullptr;
    if (tail == nullptr)
        root.pNext = node;
    else
        reinterpret_cast<VkBaseOutStructure *>(tail)->pNext = node;
    tail = node;
}

void SetEnabled(vk::DeviceCapabilityStatus &status) noexcept
{
    status.enabled = status.supported;
}

} // namespace

VulkanCapabilityProbeData VulkanCapabilitySnapshot::QueryProbe(VkPhysicalDevice physicalDevice,
                                                               uint32_t apiVersionLimit, VkInstance instance)
{
    VulkanCapabilityProbeData probe{};
    if (physicalDevice == VK_NULL_HANDLE)
        return probe;

    vkGetPhysicalDeviceProperties(physicalDevice, &probe.properties);
    // A physical device may expose a newer core API than the application
    // negotiated for its instance. Promoted features above that effective
    // version must still use their KHR/EXT feature structs and entry points.
    probe.apiVersion = std::min(probe.properties.apiVersion, apiVersionLimit);
    vkGetPhysicalDeviceFeatures(physicalDevice, &probe.coreFeatures);

    uint32_t extensionCount = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr) != VK_SUCCESS)
        return probe;
    std::vector<VkExtensionProperties> extensions(extensionCount);
    if (extensionCount != 0 &&
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, extensions.data()) != VK_SUCCESS)
        return probe;

    probe.descriptorIndexingExtension = HasExtension(extensions, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    probe.timelineSemaphoreExtension = HasExtension(extensions, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    probe.dynamicRenderingExtension = HasExtension(extensions, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    probe.synchronization2Extension = HasExtension(extensions, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    probe.shaderAtomicFloatExtension = HasExtension(extensions, "VK_EXT_shader_atomic_float");
    probe.cooperativeMatrixExtension = HasExtension(extensions, "VK_KHR_cooperative_matrix");
    probe.cooperativeVectorExtension = HasExtension(extensions, "VK_NV_cooperative_vector");

    if (IsCoreVersionAtLeast(probe.apiVersion, 1, 1)) {
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        probe.shaderDrawParametersFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
        probe.storage16BitFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        probe.vulkan12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        probe.vulkan13Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        probe.descriptorIndexingFeaturesEXT.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES_EXT;
        probe.timelineSemaphoreFeaturesKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR;
        probe.dynamicRenderingFeaturesKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
        probe.synchronization2FeaturesKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
        probe.shaderAtomicFloatFeaturesEXT.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
#if defined(VK_KHR_cooperative_matrix)
        probe.cooperativeMatrixFeaturesKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
#endif
#if defined(VK_NV_cooperative_vector)
        probe.cooperativeVectorFeaturesNV.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
#endif
        void *tail = nullptr;
        AppendFeature(tail, features2, probe.shaderDrawParametersFeatures);
        AppendFeature(tail, features2, probe.storage16BitFeatures);
        if (IsCoreVersionAtLeast(probe.apiVersion, 1, 2))
            AppendFeature(tail, features2, probe.vulkan12Features);
        if (IsCoreVersionAtLeast(probe.apiVersion, 1, 3))
            AppendFeature(tail, features2, probe.vulkan13Features);
        if (!IsCoreVersionAtLeast(probe.apiVersion, 1, 2) && probe.descriptorIndexingExtension)
            AppendFeature(tail, features2, probe.descriptorIndexingFeaturesEXT);
        if (!IsCoreVersionAtLeast(probe.apiVersion, 1, 2) && probe.timelineSemaphoreExtension)
            AppendFeature(tail, features2, probe.timelineSemaphoreFeaturesKHR);
        if (!IsCoreVersionAtLeast(probe.apiVersion, 1, 3) && probe.dynamicRenderingExtension)
            AppendFeature(tail, features2, probe.dynamicRenderingFeaturesKHR);
        if (!IsCoreVersionAtLeast(probe.apiVersion, 1, 3) && probe.synchronization2Extension)
            AppendFeature(tail, features2, probe.synchronization2FeaturesKHR);
        if (probe.shaderAtomicFloatExtension)
            AppendFeature(tail, features2, probe.shaderAtomicFloatFeaturesEXT);
#if defined(VK_KHR_cooperative_matrix)
        if (probe.cooperativeMatrixExtension)
            AppendFeature(tail, features2, probe.cooperativeMatrixFeaturesKHR);
#endif
#if defined(VK_NV_cooperative_vector)
        if (probe.cooperativeVectorExtension)
            AppendFeature(tail, features2, probe.cooperativeVectorFeaturesNV);
#endif
        vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);
        probe.coreFeatures = features2.features;

        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        probe.subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        probe.vulkan12Properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        probe.vulkan13Properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        void *propertyTail = nullptr;
        AppendProperty(propertyTail, properties2, probe.subgroupProperties);
        if (IsCoreVersionAtLeast(probe.apiVersion, 1, 2))
            AppendProperty(propertyTail, properties2, probe.vulkan12Properties);
        if (IsCoreVersionAtLeast(probe.apiVersion, 1, 3))
            AppendProperty(propertyTail, properties2, probe.vulkan13Properties);
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
        probe.properties = properties2.properties;

#if defined(VK_KHR_cooperative_matrix)
        if (instance != VK_NULL_HANDLE && probe.cooperativeMatrixExtension &&
            probe.cooperativeMatrixFeaturesKHR.cooperativeMatrix == VK_TRUE) {
            auto pfnGetCoopMat = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (pfnGetCoopMat != nullptr) {
                uint32_t propCount = 0;
                if (pfnGetCoopMat(physicalDevice, &propCount, nullptr) == VK_SUCCESS && propCount > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> matProps(
                        propCount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                    if (pfnGetCoopMat(physicalDevice, &propCount, matProps.data()) == VK_SUCCESS) {
                        for (const auto &mp : matProps) {
                            if (mp.MSize == 16 && mp.NSize == 16 && mp.KSize == 16 &&
                                mp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                mp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && mp.scope == VK_SCOPE_SUBGROUP_KHR) {
                                if (mp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                    mp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                                    probe.coopMatFp16AccFp32_16x16x16 = true;
                                }
                                if (mp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    mp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                                    probe.coopMatFp16AccFp16_16x16x16 = true;
                                }
                            }
                        }
                    }
                }
            }
        }
#endif
#if defined(VK_NV_cooperative_vector)
        if (instance != VK_NULL_HANDLE && probe.cooperativeVectorExtension &&
            probe.cooperativeVectorFeaturesNV.cooperativeVector == VK_TRUE) {
            auto pfnGetCoopVec = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
            if (pfnGetCoopVec != nullptr) {
                uint32_t propCount = 0;
                if (pfnGetCoopVec(physicalDevice, &propCount, nullptr) == VK_SUCCESS && propCount > 0) {
                    std::vector<VkCooperativeVectorPropertiesNV> vecProps(
                        propCount, {VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV});
                    if (pfnGetCoopVec(physicalDevice, &propCount, vecProps.data()) == VK_SUCCESS) {
                        for (const auto &vp : vecProps) {
                            if (vp.inputType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                vp.matrixInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                (vp.resultType == VK_COMPONENT_TYPE_FLOAT16_KHR ||
                                 vp.resultType == VK_COMPONENT_TYPE_FLOAT32_KHR)) {
                                probe.coopVecFp16 = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
#endif
    }
    return probe;
}

VulkanCapabilitySnapshot VulkanCapabilitySnapshot::FromProbe(const VulkanCapabilityProbeData &probe) noexcept
{
    VulkanCapabilitySnapshot result{};
    result.apiVersion = probe.apiVersion;
    result.properties = probe.properties;
    result.subgroupProperties = probe.subgroupProperties;
    result.vulkan12Properties = probe.vulkan12Properties;
    result.vulkan13Properties = probe.vulkan13Properties;
    result.descriptorIndexingExtension = probe.descriptorIndexingExtension;
    result.timelineSemaphoreExtension = probe.timelineSemaphoreExtension;
    result.dynamicRenderingExtension = probe.dynamicRenderingExtension;
    result.synchronization2Extension = probe.synchronization2Extension;
    result.shaderAtomicFloatExtension = probe.shaderAtomicFloatExtension;
    result.cooperativeMatrixExtension = probe.cooperativeMatrixExtension;
    result.cooperativeVectorExtension = probe.cooperativeVectorExtension;
    result.supported.shaderDrawParameters = {IsCoreVersionAtLeast(probe.apiVersion, 1, 1) &&
                                                 probe.shaderDrawParametersFeatures.shaderDrawParameters == VK_TRUE,
                                             false};
    result.supported.shaderInt16 = {probe.coreFeatures.shaderInt16 == VK_TRUE, false};
    result.supported.shaderInt64 = {probe.coreFeatures.shaderInt64 == VK_TRUE, false};
    result.supported.shaderFloat64 = {probe.coreFeatures.shaderFloat64 == VK_TRUE, false};

    const bool core11 = IsCoreVersionAtLeast(probe.apiVersion, 1, 1);
    const bool core12 = IsCoreVersionAtLeast(probe.apiVersion, 1, 2);
    const bool core13 = IsCoreVersionAtLeast(probe.apiVersion, 1, 3);
    const auto &v12 = probe.vulkan12Features;
    const auto &v13 = probe.vulkan13Features;
    result.supported.shaderFloat16 = {core12 && v12.shaderFloat16 == VK_TRUE, false};
    result.supported.shaderInt8 = {core12 && v12.shaderInt8 == VK_TRUE, false};
    result.supported.storageBuffer16BitAccess = {
        core11 && probe.storage16BitFeatures.storageBuffer16BitAccess == VK_TRUE, false};
    result.supported.uniformAndStorageBuffer16BitAccess = {
        core11 && probe.storage16BitFeatures.uniformAndStorageBuffer16BitAccess == VK_TRUE, false};
    result.supported.storageBuffer8BitAccess = {core12 && v12.storageBuffer8BitAccess == VK_TRUE, false};
    result.supported.vulkanMemoryModel = {core12 && v12.vulkanMemoryModel == VK_TRUE, false};
    result.supported.vulkanMemoryModelDeviceScope = {
        core12 && v12.vulkanMemoryModel == VK_TRUE && v12.vulkanMemoryModelDeviceScope == VK_TRUE, false};
    result.supported.shaderBufferFloat32Atomics = {
        probe.shaderAtomicFloatExtension && probe.shaderAtomicFloatFeaturesEXT.shaderBufferFloat32Atomics == VK_TRUE,
        false};
    result.supported.shaderBufferFloat32AtomicAdd = {
        probe.shaderAtomicFloatExtension && probe.shaderAtomicFloatFeaturesEXT.shaderBufferFloat32AtomicAdd == VK_TRUE,
        false};
    result.supported.shaderSharedFloat32AtomicAdd = {
        probe.shaderAtomicFloatExtension && probe.shaderAtomicFloatFeaturesEXT.shaderSharedFloat32AtomicAdd == VK_TRUE,
        false};
#if defined(VK_KHR_cooperative_matrix)
    result.supported.cooperativeMatrix = {
        probe.cooperativeMatrixExtension && probe.cooperativeMatrixFeaturesKHR.cooperativeMatrix == VK_TRUE &&
            result.supported.vulkanMemoryModel.supported && result.supported.shaderFloat16.supported &&
            result.supported.storageBuffer16BitAccess.supported,
        false};
#endif
#if defined(VK_NV_cooperative_vector)
    result.supported.cooperativeVector = {
        probe.cooperativeVectorExtension && probe.cooperativeVectorFeaturesNV.cooperativeVector == VK_TRUE &&
            result.supported.shaderFloat16.supported && result.supported.storageBuffer16BitAccess.supported,
        false};
    result.supported.cooperativeVectorTraining = {result.supported.cooperativeVector.supported &&
                                                      probe.cooperativeVectorFeaturesNV.cooperativeVectorTraining ==
                                                          VK_TRUE,
                                                  false};
#endif
    result.supported.coopMatFp16AccFp32_16x16x16 = probe.coopMatFp16AccFp32_16x16x16;
    result.supported.coopMatFp16AccFp16_16x16x16 = probe.coopMatFp16AccFp16_16x16x16;
    result.supported.coopVecFp16 = probe.coopVecFp16;
    result.supported.subgroupSize = probe.subgroupProperties.subgroupSize;
    result.supported.minSubgroupSize = core13 && probe.vulkan13Properties.minSubgroupSize != 0
                                           ? probe.vulkan13Properties.minSubgroupSize
                                           : probe.subgroupProperties.subgroupSize;
    result.supported.maxSubgroupSize = core13 && probe.vulkan13Properties.maxSubgroupSize != 0
                                           ? probe.vulkan13Properties.maxSubgroupSize
                                           : probe.subgroupProperties.subgroupSize;
    const bool computeSubgroupStage = (probe.subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                      probe.subgroupProperties.subgroupSize > 0;
    result.supported.subgroupComputeArithmetic = computeSubgroupStage && (probe.subgroupProperties.supportedOperations &
                                                                          VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    result.supported.subgroupComputeShuffle =
        computeSubgroupStage && (probe.subgroupProperties.supportedOperations &
                                 (VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT)) != 0;
    result.supported.subgroupComputeBallot =
        computeSubgroupStage && (probe.subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    constexpr VkSubgroupFeatureFlags fragmentQuadOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
    result.supported.subgroupFragmentQuad =
        probe.subgroupProperties.subgroupSize >= 4 &&
        (probe.subgroupProperties.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0 &&
        (probe.subgroupProperties.supportedOperations & fragmentQuadOps) == fragmentQuadOps;
    result.supported.hostQueryReset = {core12 && v12.hostQueryReset == VK_TRUE, false};
    const auto &descriptor = probe.descriptorIndexingFeaturesEXT;
    const bool descriptorIndexing = core12 ? v12.descriptorIndexing == VK_TRUE
                                           : probe.descriptorIndexingExtension &&
                                                 descriptor.runtimeDescriptorArray == VK_TRUE &&
                                                 descriptor.descriptorBindingPartiallyBound == VK_TRUE &&
                                                 descriptor.descriptorBindingVariableDescriptorCount == VK_TRUE &&
                                                 descriptor.shaderSampledImageArrayNonUniformIndexing == VK_TRUE;
    const bool runtimeDescriptorArray =
        core12 ? v12.runtimeDescriptorArray == VK_TRUE
               : probe.descriptorIndexingExtension && descriptor.runtimeDescriptorArray == VK_TRUE;
    const bool sampledImageNonUniform =
        core12 ? v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE
               : probe.descriptorIndexingExtension && descriptor.shaderSampledImageArrayNonUniformIndexing == VK_TRUE;
    const bool partiallyBound =
        core12 ? v12.descriptorBindingPartiallyBound == VK_TRUE
               : probe.descriptorIndexingExtension && descriptor.descriptorBindingPartiallyBound == VK_TRUE;
    const bool variableCount =
        core12 ? v12.descriptorBindingVariableDescriptorCount == VK_TRUE
               : probe.descriptorIndexingExtension && descriptor.descriptorBindingVariableDescriptorCount == VK_TRUE;
    const bool sampledUpdateAfterBind = core12 ? v12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE
                                               : probe.descriptorIndexingExtension &&
                                                     descriptor.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE;
    const bool storageUpdateAfterBind =
        core12
            ? v12.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE
            : probe.descriptorIndexingExtension && descriptor.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE;
    const bool uniformUpdateAfterBind =
        core12
            ? v12.descriptorBindingUniformBufferUpdateAfterBind == VK_TRUE
            : probe.descriptorIndexingExtension && descriptor.descriptorBindingUniformBufferUpdateAfterBind == VK_TRUE;
    const bool updateUnused =
        core12 ? v12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE
               : probe.descriptorIndexingExtension && descriptor.descriptorBindingUpdateUnusedWhilePending == VK_TRUE;

    result.supported.bindless.descriptorIndexing = {descriptorIndexing, false};
    result.supported.bindless.runtimeDescriptorArray = {runtimeDescriptorArray, false};
    result.supported.bindless.shaderSampledImageArrayNonUniformIndexing = {sampledImageNonUniform, false};
    result.supported.bindless.descriptorBindingPartiallyBound = {partiallyBound, false};
    result.supported.bindless.descriptorBindingVariableDescriptorCount = {variableCount, false};
    result.supported.bindless.descriptorBindingSampledImageUpdateAfterBind = {sampledUpdateAfterBind, false};
    result.supported.bindless.descriptorBindingUniformBufferUpdateAfterBind = {uniformUpdateAfterBind, false};
    result.supported.bindless.descriptorBindingStorageBufferUpdateAfterBind = {storageUpdateAfterBind, false};
    result.supported.bindless.descriptorBindingUpdateUnusedWhilePending = {updateUnused, false};

    const bool timeline =
        core12 ? v12.timelineSemaphore == VK_TRUE
               : probe.timelineSemaphoreExtension && probe.timelineSemaphoreFeaturesKHR.timelineSemaphore == VK_TRUE;
    const bool dynamicRendering =
        core13 ? v13.dynamicRendering == VK_TRUE
               : probe.dynamicRenderingExtension && probe.dynamicRenderingFeaturesKHR.dynamicRendering == VK_TRUE;
    const bool synchronization2 =
        core13 ? v13.synchronization2 == VK_TRUE
               : probe.synchronization2Extension && probe.synchronization2FeaturesKHR.synchronization2 == VK_TRUE;
    result.supported.timelineSemaphore = {timeline, false};
    result.supported.dynamicRendering = {dynamicRendering, false};
    result.supported.synchronization2 = {synchronization2, false};
    result.supported.submit2 = {synchronization2, false};
    return result;
}

bool MeetsVulkanDeviceRequirements(const VulkanCapabilityProbeData &probe, bool rendering) noexcept
{
    if (probe.apiVersion < VK_API_VERSION_1_2 || (rendering && probe.coreFeatures.samplerAnisotropy != VK_TRUE))
        return false;
    const auto snapshot = VulkanCapabilitySnapshot::FromProbe(probe);
    return (!rendering || snapshot.supported.dynamicRendering.supported) &&
           snapshot.supported.synchronization2.supported;
}

const VulkanPhysicalDeviceCandidate *
SelectVulkanPhysicalDevice(const std::vector<VulkanPhysicalDeviceCandidate> &candidates, bool rendering) noexcept
{
    // An integrated GPU can expose a large fraction of system RAM as a
    // device-local heap. Compare memory-based scores only within a tier.
    const auto rank = [](const VulkanPhysicalDeviceCandidate &candidate) {
        const auto type = candidate.probe.properties.deviceType;
        const int tier = type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 2
                         : type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1
                                                                          : 0;
        return std::pair{tier, candidate.score};
    };
    const VulkanPhysicalDeviceCandidate *best = nullptr;
    for (const auto &candidate : candidates) {
        if (candidate.device == VK_NULL_HANDLE || !MeetsVulkanDeviceRequirements(candidate.probe, rendering))
            continue;
        if (best == nullptr || rank(candidate) > rank(*best))
            best = &candidate;
    }
    return best;
}

VulkanDeviceFeatureChain::VulkanDeviceFeatureChain(const VulkanCapabilitySnapshot &supported) noexcept
    : m_supported(supported)
{
    ResetChain();
}

void VulkanDeviceFeatureChain::ResetChain() noexcept
{
    m_features2 = {};
    m_features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    m_shaderDrawParameters = {};
    m_shaderDrawParameters.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
    m_storage16Bit = {};
    m_storage16Bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    m_vulkan12 = {};
    m_vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    m_vulkan13 = {};
    m_vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    m_descriptorIndexingEXT = {};
    m_descriptorIndexingEXT.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES_EXT;
    m_timelineSemaphoreKHR = {};
    m_timelineSemaphoreKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR;
    m_dynamicRenderingKHR = {};
    m_dynamicRenderingKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
    m_synchronization2KHR = {};
    m_synchronization2KHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
    m_shaderAtomicFloatEXT = {};
    m_shaderAtomicFloatEXT.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
#if defined(VK_KHR_cooperative_matrix)
    m_cooperativeMatrixKHR = {};
    m_cooperativeMatrixKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
#endif
#if defined(VK_NV_cooperative_vector)
    m_cooperativeVectorNV = {};
    m_cooperativeVectorNV.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
#endif
    m_lastFeature = nullptr;
    m_vulkan12Linked = false;
    m_vulkan13Linked = false;
    m_descriptorIndexingEXTLinked = false;
    m_timelineSemaphoreKHRLinked = false;
    m_dynamicRenderingKHRLinked = false;
    m_synchronization2KHRLinked = false;
    m_enabled = m_supported.supported;
    m_enabled.bindless.descriptorIndexing.enabled = false;
    m_enabled.bindless.runtimeDescriptorArray.enabled = false;
    m_enabled.bindless.shaderSampledImageArrayNonUniformIndexing.enabled = false;
    m_enabled.bindless.descriptorBindingPartiallyBound.enabled = false;
    m_enabled.bindless.descriptorBindingVariableDescriptorCount.enabled = false;
    m_enabled.bindless.descriptorBindingSampledImageUpdateAfterBind.enabled = false;
    m_enabled.bindless.descriptorBindingUniformBufferUpdateAfterBind.enabled = false;
    m_enabled.bindless.descriptorBindingStorageBufferUpdateAfterBind.enabled = false;
    m_enabled.bindless.descriptorBindingUpdateUnusedWhilePending.enabled = false;
    m_enabled.dynamicRendering.enabled = false;
    m_enabled.timelineSemaphore.enabled = false;
    m_enabled.synchronization2.enabled = false;
    m_enabled.submit2.enabled = false;
    m_enabled.shaderFloat16.enabled = false;
    m_enabled.shaderInt8.enabled = false;
    m_enabled.shaderInt16.enabled = false;
    m_enabled.shaderInt64.enabled = false;
    m_enabled.shaderFloat64.enabled = false;
    m_enabled.storageBuffer16BitAccess.enabled = false;
    m_enabled.uniformAndStorageBuffer16BitAccess.enabled = false;
    m_enabled.storageBuffer8BitAccess.enabled = false;
    m_enabled.vulkanMemoryModel.enabled = false;
    m_enabled.vulkanMemoryModelDeviceScope.enabled = false;
    m_enabled.shaderBufferFloat32Atomics.enabled = false;
    m_enabled.shaderBufferFloat32AtomicAdd.enabled = false;
    m_enabled.shaderSharedFloat32AtomicAdd.enabled = false;
    m_enabled.cooperativeMatrix.enabled = false;
    m_enabled.cooperativeVector.enabled = false;
    m_enabled.cooperativeVectorTraining.enabled = false;
    m_enabled.hostQueryReset.enabled = false;
    m_enabled.shaderDrawParameters.enabled = false;
}

void VulkanDeviceFeatureChain::Link(void *feature) noexcept
{
    auto *node = reinterpret_cast<VkBaseOutStructure *>(feature);
    node->pNext = nullptr;
    if (m_lastFeature == nullptr)
        m_features2.pNext = node;
    else
        reinterpret_cast<VkBaseOutStructure *>(m_lastFeature)->pNext = node;
    m_lastFeature = node;
}

bool VulkanDeviceFeatureChain::EnableDescriptorIndexing() noexcept
{
    if (!m_supported.supported.bindless.IsSupported()) {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::IncompleteDescriptorIndexing,
                     vk::DeviceCapability::DescriptorIndexing};
        return false;
    }
    const bool core12 = IsCoreVersionAtLeast(m_supported.apiVersion, 1, 2);
    if (core12) {
        if (!m_vulkan12Linked) {
            Link(&m_vulkan12);
            m_vulkan12Linked = true;
        }
        m_vulkan12.descriptorIndexing = VK_TRUE;
        m_vulkan12.runtimeDescriptorArray = VK_TRUE;
        m_vulkan12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        m_vulkan12.descriptorBindingPartiallyBound = VK_TRUE;
        m_vulkan12.descriptorBindingVariableDescriptorCount = VK_TRUE;
        m_vulkan12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        m_vulkan12.descriptorBindingUniformBufferUpdateAfterBind =
            m_supported.supported.bindless.descriptorBindingUniformBufferUpdateAfterBind.supported;
        m_vulkan12.descriptorBindingStorageBufferUpdateAfterBind =
            m_supported.supported.bindless.descriptorBindingStorageBufferUpdateAfterBind.supported;
        m_vulkan12.descriptorBindingUpdateUnusedWhilePending =
            m_supported.supported.bindless.descriptorBindingUpdateUnusedWhilePending.supported;
    } else if (m_supported.descriptorIndexingExtension) {
        if (!m_descriptorIndexingEXTLinked) {
            Link(&m_descriptorIndexingEXT);
            m_descriptorIndexingEXTLinked = true;
        }
        m_descriptorIndexingEXT.runtimeDescriptorArray = VK_TRUE;
        m_descriptorIndexingEXT.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        m_descriptorIndexingEXT.descriptorBindingPartiallyBound = VK_TRUE;
        m_descriptorIndexingEXT.descriptorBindingVariableDescriptorCount = VK_TRUE;
        m_descriptorIndexingEXT.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        m_descriptorIndexingEXT.descriptorBindingUniformBufferUpdateAfterBind =
            m_supported.supported.bindless.descriptorBindingUniformBufferUpdateAfterBind.supported;
        m_descriptorIndexingEXT.descriptorBindingStorageBufferUpdateAfterBind =
            m_supported.supported.bindless.descriptorBindingStorageBufferUpdateAfterBind.supported;
        m_descriptorIndexingEXT.descriptorBindingUpdateUnusedWhilePending =
            m_supported.supported.bindless.descriptorBindingUpdateUnusedWhilePending.supported;
    } else {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::DescriptorIndexing};
        return false;
    }
    m_enabled.bindless = m_supported.supported.bindless;
    SetEnabled(m_enabled.bindless.descriptorIndexing);
    SetEnabled(m_enabled.bindless.runtimeDescriptorArray);
    SetEnabled(m_enabled.bindless.shaderSampledImageArrayNonUniformIndexing);
    SetEnabled(m_enabled.bindless.descriptorBindingPartiallyBound);
    SetEnabled(m_enabled.bindless.descriptorBindingVariableDescriptorCount);
    SetEnabled(m_enabled.bindless.descriptorBindingSampledImageUpdateAfterBind);
    SetEnabled(m_enabled.bindless.descriptorBindingUniformBufferUpdateAfterBind);
    SetEnabled(m_enabled.bindless.descriptorBindingStorageBufferUpdateAfterBind);
    SetEnabled(m_enabled.bindless.descriptorBindingUpdateUnusedWhilePending);
    return true;
}

bool VulkanDeviceFeatureChain::EnableTimelineSemaphore() noexcept
{
    if (!m_supported.supported.timelineSemaphore.supported) {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::TimelineSemaphore};
        return false;
    }
    if (IsCoreVersionAtLeast(m_supported.apiVersion, 1, 2)) {
        if (!m_vulkan12Linked) {
            Link(&m_vulkan12);
            m_vulkan12Linked = true;
        }
        m_vulkan12.timelineSemaphore = VK_TRUE;
    } else if (m_supported.timelineSemaphoreExtension) {
        if (!m_timelineSemaphoreKHRLinked) {
            Link(&m_timelineSemaphoreKHR);
            m_timelineSemaphoreKHRLinked = true;
        }
        m_timelineSemaphoreKHR.timelineSemaphore = VK_TRUE;
    } else {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::TimelineSemaphore};
        return false;
    }
    m_enabled.timelineSemaphore = {true, true};
    return true;
}

bool VulkanDeviceFeatureChain::EnableDynamicRendering() noexcept
{
    if (!m_supported.supported.dynamicRendering.supported) {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::DynamicRendering};
        return false;
    }
    if (IsCoreVersionAtLeast(m_supported.apiVersion, 1, 3)) {
        if (!m_vulkan13Linked) {
            Link(&m_vulkan13);
            m_vulkan13Linked = true;
        }
        m_vulkan13.dynamicRendering = VK_TRUE;
    } else if (m_supported.dynamicRenderingExtension) {
        if (!m_dynamicRenderingKHRLinked) {
            Link(&m_dynamicRenderingKHR);
            m_dynamicRenderingKHRLinked = true;
        }
        m_dynamicRenderingKHR.dynamicRendering = VK_TRUE;
    } else {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::DynamicRendering};
        return false;
    }
    m_enabled.dynamicRendering = {true, true};
    return true;
}

bool VulkanDeviceFeatureChain::EnableSynchronization2() noexcept
{
    if (!m_supported.supported.synchronization2.supported) {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::Synchronization2};
        return false;
    }
    if (IsCoreVersionAtLeast(m_supported.apiVersion, 1, 3)) {
        if (!m_vulkan13Linked) {
            Link(&m_vulkan13);
            m_vulkan13Linked = true;
        }
        m_vulkan13.synchronization2 = VK_TRUE;
    } else if (m_supported.synchronization2Extension) {
        if (!m_synchronization2KHRLinked) {
            Link(&m_synchronization2KHR);
            m_synchronization2KHRLinked = true;
        }
        m_synchronization2KHR.synchronization2 = VK_TRUE;
    } else {
        m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::Synchronization2};
        return false;
    }
    m_enabled.synchronization2 = {true, true};
    return true;
}

bool VulkanDeviceFeatureChain::Enable(const vk::DeviceCapabilityRequest &request) noexcept
{
    ResetChain();
    m_failure = {};
    const auto reject = [this]() noexcept {
        const auto failure = m_failure;
        ResetChain();
        m_failure = failure;
        return false;
    };
    if (request.descriptorIndexing && !EnableDescriptorIndexing())
        return reject();
    if (request.timelineSemaphore && !EnableTimelineSemaphore())
        return reject();
    if (request.dynamicRendering && !EnableDynamicRendering())
        return reject();
    if ((request.synchronization2 || request.submit2) && !EnableSynchronization2())
        return reject();
    if (request.submit2) {
        m_enabled.submit2 = {true, true};
    }
    if (request.hostQueryReset) {
        if (!m_enabled.hostQueryReset.supported) {
            m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, vk::DeviceCapability::HostQueryReset};
            return reject();
        }
        if (!m_vulkan12Linked) {
            Link(&m_vulkan12);
            m_vulkan12Linked = true;
        }
        m_vulkan12.hostQueryReset = VK_TRUE;
        m_enabled.hostQueryReset.enabled = true;
    }
    struct ShaderFeatureRequest
    {
        bool requested;
        vk::DeviceCapability capability;
        vk::DeviceCapabilityStatus *status;
        VkBool32 *feature;
    };
    const ShaderFeatureRequest shaderRequests[] = {
        {request.shaderInt16, vk::DeviceCapability::ShaderInt16, &m_enabled.shaderInt16,
         &m_features2.features.shaderInt16},
        {request.shaderInt64, vk::DeviceCapability::ShaderInt64, &m_enabled.shaderInt64,
         &m_features2.features.shaderInt64},
        {request.shaderFloat64, vk::DeviceCapability::ShaderFloat64, &m_enabled.shaderFloat64,
         &m_features2.features.shaderFloat64},
        {request.shaderDrawParameters, vk::DeviceCapability::ShaderDrawParameters, &m_enabled.shaderDrawParameters,
         &m_shaderDrawParameters.shaderDrawParameters},
    };
    for (const auto &feature : shaderRequests) {
        if (!feature.requested)
            continue;
        if (!feature.status->supported) {
            m_failure = {vk::DeviceCapabilityDiagnosticCode::Unsupported, feature.capability};
            return reject();
        }
        *feature.feature = VK_TRUE;
        feature.status->enabled = true;
    }
    if (request.shaderDrawParameters)
        Link(&m_shaderDrawParameters);

    if (request.enableOptionalComputeAccelerators) {
        const bool core11 = IsCoreVersionAtLeast(m_supported.apiVersion, 1, 1);
        const bool core12 = IsCoreVersionAtLeast(m_supported.apiVersion, 1, 2);
        if (core11 &&
            (m_enabled.storageBuffer16BitAccess.supported || m_enabled.uniformAndStorageBuffer16BitAccess.supported)) {
            if (m_enabled.storageBuffer16BitAccess.supported) {
                m_storage16Bit.storageBuffer16BitAccess = VK_TRUE;
                m_enabled.storageBuffer16BitAccess.enabled = true;
            }
            if (m_enabled.uniformAndStorageBuffer16BitAccess.supported) {
                m_storage16Bit.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                m_enabled.uniformAndStorageBuffer16BitAccess.enabled = true;
            }
            Link(&m_storage16Bit);
        }
        if (core12) {
            bool anyV12 = false;
            if (m_enabled.shaderFloat16.supported) {
                m_vulkan12.shaderFloat16 = VK_TRUE;
                m_enabled.shaderFloat16.enabled = true;
                anyV12 = true;
            }
            if (m_enabled.shaderInt8.supported) {
                m_vulkan12.shaderInt8 = VK_TRUE;
                m_enabled.shaderInt8.enabled = true;
                anyV12 = true;
            }
            if (m_enabled.storageBuffer8BitAccess.supported) {
                m_vulkan12.storageBuffer8BitAccess = VK_TRUE;
                m_enabled.storageBuffer8BitAccess.enabled = true;
                anyV12 = true;
            }
            if (m_enabled.vulkanMemoryModel.supported) {
                m_vulkan12.vulkanMemoryModel = VK_TRUE;
                m_enabled.vulkanMemoryModel.enabled = true;
                anyV12 = true;
                if (m_enabled.vulkanMemoryModelDeviceScope.supported) {
                    m_vulkan12.vulkanMemoryModelDeviceScope = VK_TRUE;
                    m_enabled.vulkanMemoryModelDeviceScope.enabled = true;
                }
            }
            if (anyV12 && !m_vulkan12Linked) {
                Link(&m_vulkan12);
                m_vulkan12Linked = true;
            }
        }
        if (m_supported.shaderAtomicFloatExtension) {
            bool anyAtomicFloat = false;
            if (m_enabled.shaderBufferFloat32Atomics.supported) {
                m_shaderAtomicFloatEXT.shaderBufferFloat32Atomics = VK_TRUE;
                m_enabled.shaderBufferFloat32Atomics.enabled = true;
                anyAtomicFloat = true;
            }
            if (m_enabled.shaderBufferFloat32AtomicAdd.supported) {
                m_shaderAtomicFloatEXT.shaderBufferFloat32AtomicAdd = VK_TRUE;
                m_enabled.shaderBufferFloat32AtomicAdd.enabled = true;
                anyAtomicFloat = true;
            }
            if (m_enabled.shaderSharedFloat32AtomicAdd.supported) {
                m_shaderAtomicFloatEXT.shaderSharedFloat32AtomicAdd = VK_TRUE;
                m_enabled.shaderSharedFloat32AtomicAdd.enabled = true;
                anyAtomicFloat = true;
            }
            if (anyAtomicFloat)
                Link(&m_shaderAtomicFloatEXT);
        }
#if defined(VK_KHR_cooperative_matrix)
        if (m_supported.cooperativeMatrixExtension && m_enabled.cooperativeMatrix.supported &&
            m_enabled.vulkanMemoryModel.enabled && m_enabled.shaderFloat16.enabled &&
            m_enabled.storageBuffer16BitAccess.enabled) {
            m_cooperativeMatrixKHR.cooperativeMatrix = VK_TRUE;
            m_enabled.cooperativeMatrix.enabled = true;
            Link(&m_cooperativeMatrixKHR);
        }
#endif
#if defined(VK_NV_cooperative_vector)
        if (m_supported.cooperativeVectorExtension && m_enabled.cooperativeVector.supported &&
            m_enabled.shaderFloat16.enabled && m_enabled.storageBuffer16BitAccess.enabled) {
            m_cooperativeVectorNV.cooperativeVector = VK_TRUE;
            m_enabled.cooperativeVector.enabled = true;
            if (m_enabled.cooperativeVectorTraining.supported) {
                m_cooperativeVectorNV.cooperativeVectorTraining = VK_TRUE;
                m_enabled.cooperativeVectorTraining.enabled = true;
            }
            Link(&m_cooperativeVectorNV);
        }
#endif
    }
    return true;
}

bool VulkanRhiDevice::IsValidTextureDesc(const rhi::TextureDesc &desc) noexcept
{
    if (!rhi::IsValidPixelFormat(desc.format) || desc.width == 0 || desc.height == 0 || desc.depthOrLayers == 0 ||
        desc.mipLevels == 0 || desc.mipLevels > 32 || desc.usage == rhi::TextureUsageFlags::None)
        return false;
    if (desc.dimension == rhi::TextureDimension::Texture1D && desc.height != 1)
        return false;
    if (desc.samples != rhi::SampleCount::One &&
        (desc.dimension != rhi::TextureDimension::Texture2D || desc.mipLevels != 1 || desc.cubeCompatible))
        return false;
    if (desc.cubeCompatible &&
        (desc.dimension != rhi::TextureDimension::Texture2D || desc.depthOrLayers < 6 || desc.depthOrLayers % 6 != 0))
        return false;
    if (rhi::IsDepthFormat(desc.format))
        return rhi::HasTextureUsage(desc.usage, rhi::TextureUsageFlags::DepthStencilAttachment) &&
               !rhi::HasTextureUsage(desc.usage, rhi::TextureUsageFlags::ColorAttachment);
    return !rhi::HasTextureUsage(desc.usage, rhi::TextureUsageFlags::DepthStencilAttachment);
}

const rhi::GraphicsCommandEncoder::Dispatch VulkanRhiDevice::s_graphicsDispatch = {
    &VulkanRhiDevice::BindPipeline,        &VulkanRhiDevice::BindGroup,
    &VulkanRhiDevice::PushConstants,       &VulkanRhiDevice::Draw,
    &VulkanRhiDevice::DrawIndirect,        &VulkanRhiDevice::BindVertexBuffer,
    &VulkanRhiDevice::BindIndexBuffer,     &VulkanRhiDevice::DrawIndexed,
    &VulkanRhiDevice::DrawIndexedIndirect, &VulkanRhiDevice::BindGroupDynamic,
    &VulkanRhiDevice::SetScissor,          &VulkanRhiDevice::SetViewport};

const rhi::ComputeCommandEncoder::DispatchTable VulkanRhiDevice::s_computeDispatch = {
    &VulkanRhiDevice::BindComputePipeline,  &VulkanRhiDevice::BindComputeGroup,
    &VulkanRhiDevice::PushComputeConstants, &VulkanRhiDevice::Dispatch,
    &VulkanRhiDevice::DispatchIndirect,     &VulkanRhiDevice::CanRecordCompute};

const rhi::TransferCommandEncoder::DispatchTable VulkanRhiDevice::s_transferDispatch = {
    &VulkanRhiDevice::CopyBuffer,          &VulkanRhiDevice::CopyTexture,  &VulkanRhiDevice::ResolveTexture,
    &VulkanRhiDevice::FillBuffer,          &VulkanRhiDevice::UpdateBuffer, &VulkanRhiDevice::CopyTextureToBuffer,
    &VulkanRhiDevice::CopyBufferToTexture,
};

const rhi::CommandEncoder::DispatchTable VulkanRhiDevice::s_commandDispatch = {
    &VulkanRhiDevice::BeginRasterPass,     &VulkanRhiDevice::BeginComputePass,
    &VulkanRhiDevice::RecordTransfer,      &VulkanRhiDevice::TransitionTextures,
    &VulkanRhiDevice::TransitionBuffers,   &VulkanRhiDevice::RequireBufferUpload,
    &VulkanRhiDevice::TransitionResources, &VulkanRhiDevice::RequireTextureUpload,
};

VulkanRhiDevice::VulkanRhiDevice() : m_deviceId(rhi::AllocateDeviceId())
{
}

VulkanRhiDevice::VulkanRhiDevice(VkDevice device, VmaAllocator allocator, const rhi::DeviceCaps &capabilities,
                                 uint32_t graphicsQueueFamily, uint32_t computeQueueFamily,
                                 uint32_t transferQueueFamily, const vk::VulkanFeatureState &capabilityState,
                                 std::string pipelineCachePath)
    : m_deviceId(rhi::AllocateDeviceId()), m_device(device), m_allocator(allocator), m_capabilities(capabilities),
      m_graphicsQueueFamily(graphicsQueueFamily), m_computeQueueFamily(computeQueueFamily),
      m_transferQueueFamily(transferQueueFamily), m_capabilityState(capabilityState),
      m_dynamicRenderingCommands(rhi::ResolveDynamicRenderingCommands(device)),
      m_cmdPipelineBarrier2(capabilityState.synchronization2.IsEnabled()
                                ? rhi::ResolveSynchronization2Commands(device).barrier
                                : nullptr),
      m_descriptorManager(device, m_deviceId)
{
    m_pipelineCachePath = std::move(pipelineCachePath);
    CreatePipelineCache();
}

VulkanRhiDevice::~VulkanRhiDevice()
{
    DrainPipelinePreparations();
    // Cached native wrappers release against the still-live device gate.
    m_stagingPool.clear();
    if (m_lifetime) {
        std::unique_lock lock(m_lifetime->gate);
        m_lifetime->alive.store(false, std::memory_order_release);
        DestroyOwnedResources();
        return;
    }
    DestroyOwnedResources();
}

void VulkanRhiDevice::UseSubmissionSerials(std::function<rhi::SubmissionSerial()> retirementSerialSource)
{
    if (!retirementSerialSource)
        throw std::invalid_argument("Vulkan RHI retirement requires a completion epoch source");
    m_descriptorManager.UseSubmissionSerials(retirementSerialSource);
    m_resourceRetirementQueue.BindSerialSource(std::move(retirementSerialSource));
}

void VulkanRhiDevice::Reset(VkDevice device, VmaAllocator allocator, const rhi::DeviceCaps &capabilities,
                            uint32_t graphicsQueueFamily, uint32_t computeQueueFamily, uint32_t transferQueueFamily,
                            const vk::VulkanFeatureState &capabilityState, std::string pipelineCachePath) noexcept
{
    DrainPipelinePreparations();
    m_stagingPool.clear();
    m_stagingStats = {};
    ClearPrivateReadbackPool();
    m_deviceLocalAllocationPressure = 0;
    m_managedDeviceLocalPressure = {};
    if (m_lifetime) {
        std::unique_lock lock(m_lifetime->gate);
        m_lifetime->alive.store(false, std::memory_order_release);
        DestroyOwnedResources();
    } else {
        DestroyOwnedResources();
    }
    m_lifetime = std::make_shared<rhi::DeviceLifetime>();
    m_device = device;
    m_allocator = allocator;
    m_capabilities = capabilities;
    m_capabilityState = capabilityState;
    m_dynamicRenderingCommands = rhi::ResolveDynamicRenderingCommands(device);
    m_cmdPipelineBarrier2 =
        capabilityState.synchronization2.IsEnabled() ? rhi::ResolveSynchronization2Commands(device).barrier : nullptr;
    m_graphicsQueueFamily = graphicsQueueFamily;
    m_computeQueueFamily = computeQueueFamily;
    m_transferQueueFamily = transferQueueFamily;
    m_descriptorManager.Reset(device, m_deviceId);
    m_pipelineCachePath = std::move(pipelineCachePath);
    CreatePipelineCache();
    ResetSlots(m_buffers, m_freeBuffer);
    ResetSlots(m_textures, m_freeTexture);
    ResetSlots(m_textureViews, m_freeTextureView);
    ResetSlots(m_samplers, m_freeSampler);
    ResetSlots(m_shaderModules, m_freeShaderModule);
    ResetSlots(m_bindingLayouts, m_freeBindingLayout);
    ResetSlots(m_bindGroups, m_freeBindGroup);
    ResetSlots(m_graphicsPipelines, m_freeGraphicsPipeline);
    ResetSlots(m_computePipelines, m_freeComputePipeline);
    ResetSlots(m_renderTargetLayouts, m_freeRenderTargetLayout);
}

void VulkanRhiDevice::CreatePipelineCache() noexcept
{
    m_pipelineCache = VK_NULL_HANDLE;
    m_pipelineCacheRevision.store(0, std::memory_order_relaxed);
    m_persistedPipelineCacheRevision.store(0, std::memory_order_relaxed);
    m_observedPipelineCacheRevision = 0;
    if (m_device == VK_NULL_HANDLE)
        return;

    std::vector<char> initialData;
    if (!m_pipelineCachePath.empty()) {
        try {
            const auto path = ToFsPath(m_pipelineCachePath);
            std::filesystem::create_directories(path.parent_path());
            if (std::filesystem::exists(path)) {
                // Retain one file object while another process replaces its
                // name. Windows readers must also share delete access.
                FileInput input(path, FileInput::Sharing::Snapshot);
                const auto size = input.Size();
                if (size > 0) {
                    initialData.resize(static_cast<size_t>(size));
                    input.Read(initialData.data(), initialData.size());
                }
            }
        } catch (const std::exception &error) {
            INXLOG_WARN("VulkanRhiDevice: failed to read pipeline cache: ", error.what());
            m_pipelineCachePath.clear();
            initialData.clear();
        } catch (...) {
            INXLOG_WARN("VulkanRhiDevice: failed to read pipeline cache: unknown filesystem error");
            m_pipelineCachePath.clear();
            initialData.clear();
        }
    }

    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = initialData.size();
    info.pInitialData = initialData.empty() ? nullptr : initialData.data();
    VkResult result = vkCreatePipelineCache(m_device, &info, nullptr, &m_pipelineCache);
    if (result != VK_SUCCESS && !initialData.empty()) {
        // Driver/device changes invalidate the Vulkan-defined cache header.
        // Recreate the one authoritative cache for the current device.
        info.initialDataSize = 0;
        info.pInitialData = nullptr;
        result = vkCreatePipelineCache(m_device, &info, nullptr, &m_pipelineCache);
    }
    if (result != VK_SUCCESS)
        m_pipelineCache = VK_NULL_HANDLE;
}

bool VulkanRhiDevice::PersistPipelineCache() const noexcept
{
    try {
        std::shared_lock access(m_pipelineCacheAccess);
        size_t size = 0;
        if (vkGetPipelineCacheData(m_device, m_pipelineCache, &size, nullptr) != VK_SUCCESS || size == 0)
            return false;
        std::vector<char> data(size);
        if (vkGetPipelineCacheData(m_device, m_pipelineCache, &size, data.data()) != VK_SUCCESS)
            return false;
        access.unlock();
        // Readers keep their snapshot while another Player replaces the file.
        AtomicFileWriter output(m_pipelineCachePath);
        output.Append(std::string_view(data.data(), size));
        return output.Publish().publication == FilePublication::Written;
    } catch (const std::exception &error) {
        INXLOG_WARN("VulkanRhiDevice: failed to persist pipeline cache: ", error.what());
    } catch (...) {
        INXLOG_WARN("VulkanRhiDevice: failed to persist pipeline cache: unknown filesystem error");
    }
    return false;
}

void VulkanRhiDevice::MergePipelineCache(const std::string &sourcePath)
{
    const auto path = ToFsPath(sourcePath);
    if (!m_pipelineCache || path.filename() != ToFsPath(m_pipelineCachePath).filename())
        throw std::runtime_error("Compile worker selected a different Vulkan pipeline cache device");
    std::ifstream input(path, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (data.empty())
        throw std::runtime_error("Compile worker did not publish a Vulkan pipeline cache");

    VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    info.initialDataSize = data.size();
    info.pInitialData = data.data();
    VkPipelineCache source = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(m_device, &info, nullptr, &source) != VK_SUCCESS)
        throw std::runtime_error("Could not open the Vulkan compile worker cache");
    std::unique_lock access(m_pipelineCacheAccess);
    const auto result = vkMergePipelineCaches(m_device, m_pipelineCache, 1, &source);
    access.unlock();
    vkDestroyPipelineCache(m_device, source, nullptr);
    if (result != VK_SUCCESS)
        throw std::runtime_error("Could not merge the Vulkan compile worker cache");
    m_pipelineCacheRevision.fetch_add(1, std::memory_order_relaxed);
}

void VulkanRhiDevice::CheckpointPipelineCache()
{
    if (m_pipelineCachePath.empty() || m_pipelineCache == VK_NULL_HANDLE)
        return;
    const auto revision = m_pipelineCacheRevision.load(std::memory_order_relaxed);
    if (revision == m_persistedPipelineCacheRevision.load(std::memory_order_relaxed))
        return;

    // Coalesce newly published pipelines so drawing a frame never serializes the cache.
    constexpr auto quietPeriod = std::chrono::milliseconds(500);
    const auto now = std::chrono::steady_clock::now();
    if (revision != m_observedPipelineCacheRevision) {
        m_observedPipelineCacheRevision = revision;
        m_pipelineCacheCheckpointDue = now + quietPeriod;
    }
    if (now < m_pipelineCacheCheckpointDue ||
        (m_pipelineCacheCheckpoint.IsValid() && !m_pipelineCacheCheckpoint.IsComplete()))
        return;

    m_pipelineCacheCheckpointDue = now + quietPeriod;
    m_pipelineCacheCheckpoint = JobSystem::Get().Schedule(
        [this, revision] {
            if (PersistPipelineCache())
                m_persistedPipelineCacheRevision.store(revision, std::memory_order_relaxed);
        },
        JobDomain::IO, JobPriority::Low, JobAffinity::WorkerOnly);
}

void VulkanRhiDevice::FlushPipelineCache() noexcept
{
    if (m_pipelineCache == VK_NULL_HANDLE || m_pipelineCachePath.empty())
        return;
    if (m_pipelineCacheCheckpoint.IsValid() && !m_pipelineCacheCheckpoint.IsComplete())
        JobSystem::Get().WaitPassiveCompletion(m_pipelineCacheCheckpoint);
    m_pipelineCacheCheckpoint = {};
    const auto revision = m_pipelineCacheRevision.load(std::memory_order_relaxed);
    if (revision != m_persistedPipelineCacheRevision.load(std::memory_order_relaxed) && PersistPipelineCache())
        m_persistedPipelineCacheRevision.store(revision, std::memory_order_relaxed);
}

void VulkanRhiDevice::SaveAndDestroyPipelineCache() noexcept
{
    if (m_device == VK_NULL_HANDLE || m_pipelineCache == VK_NULL_HANDLE)
        return;
    FlushPipelineCache();
    vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
    m_pipelineCache = VK_NULL_HANDLE;
}

rhi::BufferHandle VulkanRhiDevice::RegisterBuffer(VkBuffer buffer, uint64_t byteSize, bool concurrentQueueSharing)
{
    if (buffer == VK_NULL_HANDLE)
        return {};
    // A raw re-import may omit facts but cannot overwrite known creation facts
    // or claim more storage than the underlying buffer actually owns.
    for (uint32_t i = 0; i < m_buffers.size(); ++i) {
        const auto &slot = m_buffers[i];
        if (slot.occupied && slot.payload.buffer == buffer &&
            (slot.payload.hasCreationInfo || slot.payload.uploadSubmission.IsValid())) {
            if (byteSize > slot.payload.byteSize)
                return {};
            return RegisterBuffer(rhi::BufferHandle{i, rhi::ComposeHandleGeneration(m_deviceId, slot.generation)});
        }
    }
    return Register<rhi::BufferHandle>(
        m_buffers, m_freeBuffer,
        BufferPayload{buffer, {}, nullptr, byteSize, false, rhi::BufferMemory::DeviceLocal, concurrentQueueSharing});
}

rhi::BufferHandle VulkanRhiDevice::RegisterBuffer(VkBuffer buffer, const VkBufferCreateInfo &info,
                                                  rhi::BufferMemory memory)
{
    if (buffer == VK_NULL_HANDLE || info.sType != VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO || info.size == 0)
        return {};
    const bool concurrent = info.sharingMode == VK_SHARING_MODE_CONCURRENT;
    if (concurrent && (info.queueFamilyIndexCount < 2 || !info.pQueueFamilyIndices))
        return {};
    BufferPayload payload{buffer, {}, nullptr, info.size, false, memory, concurrent, rhi::FromVkBufferUsage(info.usage),
                          true};
    if (concurrent)
        payload.concurrentFamilies = std::make_shared<const std::vector<uint32_t>>(
            info.pQueueFamilyIndices, info.pQueueFamilyIndices + info.queueFamilyIndexCount);
    return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, std::move(payload));
}

rhi::BufferHandle VulkanRhiDevice::RegisterBuffer(rhi::BufferHandle source)
{
    const auto *payload = Resolve(m_buffers, source);
    if (!payload)
        return {};
    if (!payload->hasCreationInfo && !payload->uploadSubmission.IsValid())
        return RegisterBuffer(payload->buffer, payload->byteSize, payload->concurrentQueueSharing);
    auto alias = *payload;
    alias.owned = false;
    alias.allocation = {};
    alias.mappedData = nullptr;
    return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, alias);
}

void VulkanRhiDevice::SetUploadSubmission(rhi::BufferHandle buffer, rhi::SubmissionTicket ticket) noexcept
{
    m_buffers[buffer.index].payload.uploadSubmission = ticket;
}

void VulkanRhiDevice::SetUploadSubmission(rhi::TextureHandle texture, rhi::SubmissionTicket ticket) noexcept
{
    m_textures[texture.index].payload.uploadSubmission = ticket;
}

rhi::SubmissionTicket VulkanRhiDevice::GetUploadSubmission(rhi::BufferHandle buffer) const noexcept
{
    const auto *payload = Resolve(m_buffers, buffer);
    return payload ? payload->uploadSubmission : rhi::SubmissionTicket{};
}

rhi::SubmissionTicket VulkanRhiDevice::GetUploadSubmission(rhi::TextureHandle texture) const noexcept
{
    const auto *payload = Resolve(m_textures, texture);
    return payload ? payload->uploadSubmission : rhi::SubmissionTicket{};
}

rhi::TextureHandle VulkanRhiDevice::RegisterTexture(VkImage image)
{
    if (image == VK_NULL_HANDLE)
        return {};
    for (uint32_t i = 0; i < m_textures.size(); ++i) {
        const auto &slot = m_textures[i];
        if (slot.occupied && slot.payload.image == image && HasTextureDescription(slot.payload.desc))
            return RegisterTexture(rhi::TextureHandle{i, rhi::ComposeHandleGeneration(m_deviceId, slot.generation)});
    }
    TexturePayload alias{image};
    alias.desc.usage = rhi::TextureUsageFlags::None;
    return Register<rhi::TextureHandle>(m_textures, m_freeTexture, alias);
}

rhi::TextureHandle VulkanRhiDevice::RegisterTexture(VkImage image, const VkImageCreateInfo &info)
{
    if (image == VK_NULL_HANDLE || info.sType != VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO)
        return {};
    const auto desc = DescribeNativeTexture(info);
    if (!desc)
        return {};
    return Register<rhi::TextureHandle>(
        m_textures, m_freeTexture,
        TexturePayload{image, {}, *desc, false, info.sharingMode == VK_SHARING_MODE_CONCURRENT});
}

rhi::TextureHandle VulkanRhiDevice::RegisterTexture(rhi::TextureHandle source)
{
    const auto *payload = Resolve(m_textures, source);
    if (!payload)
        return {};
    if (!HasTextureDescription(payload->desc))
        return RegisterTexture(payload->image);
    auto alias = *payload;
    alias.owned = false;
    alias.allocation = {};
    return Register<rhi::TextureHandle>(m_textures, m_freeTexture, alias);
}

bool VulkanRhiDevice::GetBufferDesc(rhi::BufferHandle handle, rhi::BufferDesc &desc) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    if (!payload)
        return false;
    desc = {};
    desc.byteSize = payload->byteSize;
    desc.usage = payload->usage;
    desc.memory = payload->memory;
    desc.queueAccess = rhi::QueueAccessFlags::None;
    return true;
}

uint64_t VulkanRhiDevice::GetBufferResidentBytes(rhi::BufferHandle handle) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    return payload ? AllocationResidentBytes(m_allocator, payload->allocation) : 0;
}

bool VulkanRhiDevice::GetTextureDesc(rhi::TextureHandle handle, rhi::TextureDesc &desc) const noexcept
{
    const auto *payload = Resolve(m_textures, handle);
    if (!payload)
        return false;
    desc = payload->desc;
    return true;
}

uint64_t VulkanRhiDevice::GetTextureResidentBytes(rhi::TextureHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textures, handle);
    return payload ? AllocationResidentBytes(m_allocator, payload->allocation) : 0;
}

rhi::TextureViewHandle VulkanRhiDevice::RegisterTextureView(VkImageView view, rhi::TextureHandle texture)
{
    return view == VK_NULL_HANDLE ? rhi::TextureViewHandle{}
                                  : Register<rhi::TextureViewHandle>(m_textureViews, m_freeTextureView,
                                                                     TextureViewPayload{view, false, texture});
}

rhi::SamplerHandle VulkanRhiDevice::RegisterSampler(VkSampler sampler)
{
    return sampler == VK_NULL_HANDLE ? rhi::SamplerHandle{}
                                     : Register<rhi::SamplerHandle>(m_samplers, m_freeSampler, SamplerPayload{sampler});
}

rhi::ShaderModuleHandle VulkanRhiDevice::RegisterShaderModule(VkShaderModule module)
{
    return module == VK_NULL_HANDLE
               ? rhi::ShaderModuleHandle{}
               : Register<rhi::ShaderModuleHandle>(m_shaderModules, m_freeShaderModule, ShaderModulePayload{module});
}

rhi::BindingLayoutHandle VulkanRhiDevice::RegisterBindingLayout(VkDescriptorSetLayout layout)
{
    return layout == VK_NULL_HANDLE ? rhi::BindingLayoutHandle{}
                                    : Register<rhi::BindingLayoutHandle>(m_bindingLayouts, m_freeBindingLayout,
                                                                         BindingLayoutPayload{layout});
}

rhi::BindGroupHandle VulkanRhiDevice::RegisterBindGroup(VkDescriptorSet set)
{
    return set == VK_NULL_HANDLE
               ? rhi::BindGroupHandle{}
               : Register<rhi::BindGroupHandle>(m_bindGroups, m_freeBindGroup,
                                                BindGroupPayload{{0, m_deviceId, DescriptorArena::Persistent, 0, 0, set,
                                                                  VK_NULL_HANDLE, VK_NULL_HANDLE}});
}

bool VulkanRhiDevice::ConfigureBindlessTextureTable(VkDescriptorSetLayout layout, VkDescriptorSet set,
                                                    BindlessTexturePublisher publisher,
                                                    BindlessTextureUsageMarker usageMarker)
{
    ClearBindlessTextureTable();
    if (layout == VK_NULL_HANDLE || set == VK_NULL_HANDLE || !publisher || !usageMarker)
        return false;

    const rhi::BindingLayoutHandle rhiLayout = RegisterBindingLayout(layout);
    const rhi::BindGroupHandle rhiGroup = RegisterBindGroup(set);
    if (!rhiLayout.IsValid() || !rhiGroup.IsValid()) {
        Release(rhiGroup);
        Release(rhiLayout);
        return false;
    }

    m_bindlessTextureTableBinding = {rhiLayout, rhiGroup};
    m_bindlessTexturePublisher = std::move(publisher);
    m_bindlessTextureUsageMarker = std::move(usageMarker);
    return true;
}

void VulkanRhiDevice::ClearBindlessTextureTable() noexcept
{
    m_bindlessTexturePublisher = {};
    m_bindlessTextureUsageMarker = {};
    Release(m_bindlessTextureTableBinding.group);
    Release(m_bindlessTextureTableBinding.layout);
    m_bindlessTextureTableBinding = {};
}

rhi::BindlessTextureTableBinding VulkanRhiDevice::GetBindlessTextureTableBinding() const noexcept
{
    return m_bindlessTextureTableBinding;
}

rhi::ResourceIndex
VulkanRhiDevice::PublishBindlessTexture(const std::shared_ptr<const rhi::TextureGpuView> &texture) noexcept
{
    return m_bindlessTexturePublisher ? m_bindlessTexturePublisher(texture) : rhi::ResourceIndex{};
}

void VulkanRhiDevice::MarkBindlessTexturesUsed(const rhi::ResourceIndex *resources, size_t count) noexcept
{
    const rhi::SubmissionSerial recordingSerial = vkdebug::GetDescriptorRecordingSubmissionSerial();
    if (m_bindlessTextureUsageMarker && (resources || count == 0) && recordingSerial != rhi::InvalidSubmissionSerial) {
        m_bindlessTextureUsageMarker(resources, count, recordingSerial);
    }
}

bool VulkanRhiDevice::AdmitAllocation(uint32_t memoryType, VkDeviceSize bytes)
{
    const VkPhysicalDeviceMemoryProperties *memory = nullptr;
    vmaGetMemoryProperties(m_allocator, &memory);
    HeapBytes requested{};
    requested[memory->memoryTypes[memoryType].heapIndex] = bytes;
    return AdmitHeapAllocations(*memory, requested);
}

bool VulkanRhiDevice::AdmitHeapAllocations(const VkPhysicalDeviceMemoryProperties &memory, const HeapBytes &requested)
{
    const auto isDeviceLocal = [&](uint32_t index) {
        return (memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    };
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(m_allocator, budgets);

    const auto deficit = [](VkDeviceSize used, VkDeviceSize available) {
        return used > available ? used - available : 0;
    };
    HeapBytes heapNeeded{};
    VkDeviceSize localRequested = 0, localUsed = 0, localBudget = 0;
    for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap) {
        const auto &budget = budgets[heap];
        const bool local = isDeviceLocal(heap);
        if (local) {
            localRequested += requested[heap];
            localUsed += budget.statistics.allocationBytes;
            localBudget += budget.budget;
        }
        if (!requested[heap])
            continue;
        const auto limit =
            !local && m_managedOtherHeapLimit ? (std::min)(budget.budget, m_managedOtherHeapLimit) : budget.budget;
        if (requested[heap] > limit)
            return false;
        heapNeeded[heap] = deficit(budget.statistics.allocationBytes, limit - requested[heap]);
    }
    VkDeviceSize localNeeded = 0;
    if (localRequested) {
        const auto configured = m_managedDeviceLocalLimit ? m_managedDeviceLocalLimit() : 0;
        const auto limit = configured ? configured : (localBudget / 10) * 7;
        if (localRequested > limit)
            return false;
        localNeeded = deficit(localUsed, limit - localRequested);
    }
    if (!localNeeded && std::none_of(heapNeeded.begin(), heapNeeded.end(), [](auto bytes) { return bytes != 0; }))
        return true;
    return ReclaimStaging(memory, heapNeeded, localNeeded);
}

bool VulkanRhiDevice::CanRetainGraphBuffers(const std::vector<rhi::BufferHandle> &distinctBuffers)
{
    const VkPhysicalDeviceMemoryProperties *memory = nullptr;
    vmaGetMemoryProperties(m_allocator, &memory);
    HeapBytes requested{};
    for (const auto handle : distinctBuffers) {
        const auto *payload = Resolve(m_buffers, handle);
        if (!payload || !payload->allocation)
            return false;
        VmaAllocationInfo allocation{};
        vmaGetAllocationInfo(m_allocator, payload->allocation, &allocation);
        requested[memory->memoryTypes[allocation.memoryType].heapIndex] += allocation.size;
    }
    return AdmitHeapAllocations(*memory, requested);
}

std::shared_ptr<VkBufferHandle> VulkanRhiDevice::AcquireStagingBuffer(VkDeviceSize bytes, bool managed,
                                                                      StagingAccess access)
{
    const auto size = rhi::UploadStagingClass(bytes);
    if (!size)
        throw std::invalid_argument("staging buffer acquisition requires a non-zero size");
    if (auto found = m_stagingPool.find({size, access}); found != m_stagingPool.end()) {
        auto buffer = std::move(found->second.back());
        found->second.pop_back();
        if (found->second.empty())
            m_stagingPool.erase(found);
        m_stagingStats.bytes -= size;
        --m_stagingStats.buffers;
        ++m_stagingStats.reuses;
        return buffer;
    }
    std::vector<uint32_t> families;
    for (uint32_t family : {m_graphicsQueueFamily, m_computeQueueFamily, m_transferQueueFamily})
        if (std::find(families.begin(), families.end(), family) == families.end())
            families.push_back(family);
    constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkMemoryPropertyFlags properties =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto buffer = std::make_shared<VkBufferHandle>();
    const bool readback = access == StagingAccess::Readback;
    const bool created = managed || readback
                             ? buffer->TryCreateManaged(
                                   m_allocator, m_device, size, usage, properties, families, m_lifetime,
                                   [this, managed](uint32_t type, VkDeviceSize required) {
                                       return !managed || AdmitAllocation(type, required);
                                   },
                                   readback)
                             : buffer->Create(m_allocator, m_device, size, usage, properties, families, m_lifetime);
    if (!created)
        return {};
    ++m_stagingStats.allocations;
    return buffer;
}

void VulkanRhiDevice::RecycleStagingBuffer(std::shared_ptr<VkBufferHandle> buffer, StagingAccess access) noexcept
{
    if (!buffer || !buffer->IsValid())
        return;
    const auto size = buffer->GetSize();
    if (size > rhi::MaxPooledUploadStagingClass || size > rhi::UploadStagingPoolBytes - m_stagingStats.bytes ||
        buffer.use_count() != 1) {
        ++m_stagingStats.discards;
        return;
    }
    try {
        m_stagingPool[{size, access}].push_back(std::move(buffer));
    } catch (const std::bad_alloc &) {
        const auto entry = m_stagingPool.find({size, access});
        if (entry != m_stagingPool.end() && entry->second.empty())
            m_stagingPool.erase(entry);
        ++m_stagingStats.discards;
        return;
    }
    m_stagingStats.bytes += size;
    ++m_stagingStats.buffers;
}

bool VulkanRhiDevice::ReclaimStaging(const VkPhysicalDeviceMemoryProperties &memory, HeapBytes needed,
                                     VkDeviceSize localNeeded)
{
    const auto allocationInfo = [&](const VkBufferHandle &buffer) {
        VmaAllocationInfo allocation{};
        vmaGetAllocationInfo(m_allocator, buffer.GetAllocation(), &allocation);
        return std::pair{memory.memoryTypes[allocation.memoryType].heapIndex, allocation.size};
    };
    const auto isDeviceLocal = [&](uint32_t heap) {
        return (memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    };
    HeapBytes available{};
    for (const auto &entry : m_stagingPool) {
        for (const auto &buffer : entry.second) {
            const auto [heap, bytes] = allocationInfo(*buffer);
            available[heap] += bytes;
        }
    }
    for (const auto &entry : m_privateReadbackPool) {
        for (const auto &pooled : entry.second) {
            VmaAllocationInfo allocation{};
            vmaGetAllocationInfo(m_allocator, pooled.allocation, &allocation);
            available[memory.memoryTypes[allocation.memoryType].heapIndex] += allocation.size;
        }
    }
    VkDeviceSize localAvailable = 0, heapNeeded = 0, unmetLocalHeaps = 0;
    for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap) {
        heapNeeded += needed[heap];
        if (isDeviceLocal(heap)) {
            localAvailable += available[heap];
            unmetLocalHeaps += needed[heap] - (std::min)(needed[heap], available[heap]);
        } else if (needed[heap] > available[heap]) {
            return false;
        }
    }
    const auto unmetLocal = (std::max)(unmetLocalHeaps, localNeeded - (std::min)(localNeeded, localAvailable));
    if (unmetLocal) {
        // The renderer can retire unused assets at its frame boundary. The
        // next allocation still checks the actual heap after retirement.
        m_deviceLocalAllocationPressure = (std::max)(m_deviceLocalAllocationPressure, unmetLocal);
        ++m_managedDeviceLocalPressure.serial;
        m_managedDeviceLocalPressure.unmetBytes = unmetLocal;
        return false;
    }

    // Only retired staging allocations are reclaimable. Meet the individual
    // heap deficits first so global pressure does not evict a second buffer.
    for (const bool perHeap : {true, false}) {
        auto &remaining = perHeap ? heapNeeded : localNeeded;
        for (auto entry = m_stagingPool.begin(); entry != m_stagingPool.end() && remaining;) {
            auto &buffers = entry->second;
            for (auto it = buffers.begin(); it != buffers.end() && remaining;) {
                const auto [heap, bytes] = allocationInfo(**it);
                const bool local = isDeviceLocal(heap);
                if (perHeap ? !needed[heap] : !local) {
                    ++it;
                    continue;
                }
                const auto reclaimed = (std::min)(needed[heap], bytes);
                needed[heap] -= reclaimed;
                heapNeeded -= reclaimed;
                if (local)
                    localNeeded -= (std::min)(localNeeded, bytes);
                it = buffers.erase(it);
                m_stagingStats.bytes -= entry->first.first;
                --m_stagingStats.buffers;
                ++m_stagingStats.discards;
            }
            if (buffers.empty())
                entry = m_stagingPool.erase(entry);
            else
                ++entry;
        }
        for (auto entry = m_privateReadbackPool.begin(); entry != m_privateReadbackPool.end() && remaining;) {
            auto &buffers = entry->second;
            for (auto it = buffers.begin(); it != buffers.end() && remaining;) {
                VmaAllocationInfo allocation{};
                vmaGetAllocationInfo(m_allocator, it->allocation, &allocation);
                const uint32_t heap = memory.memoryTypes[allocation.memoryType].heapIndex;
                const VkDeviceSize bytes = allocation.size;
                const bool local = isDeviceLocal(heap);
                if (perHeap ? !needed[heap] : !local) {
                    ++it;
                    continue;
                }
                const auto reclaimed = (std::min)(needed[heap], bytes);
                needed[heap] -= reclaimed;
                heapNeeded -= reclaimed;
                if (local)
                    localNeeded -= (std::min)(localNeeded, bytes);
                m_privateReadbackPoolBytes -= it->byteSize;
                vmaDestroyBuffer(m_allocator, it->buffer, it->allocation);
                it = buffers.erase(it);
            }
            if (buffers.empty())
                entry = m_privateReadbackPool.erase(entry);
            else
                ++entry;
        }
    }
    return true;
}

void VulkanRhiDevice::RecyclePrivateReadbackBuffer(PooledReadbackBuffer entry) noexcept
{
    if (entry.buffer == VK_NULL_HANDLE || m_allocator == VK_NULL_HANDLE)
        return;
    if (entry.byteSize > rhi::MaxPooledUploadStagingClass ||
        entry.byteSize > rhi::UploadStagingPoolBytes - m_privateReadbackPoolBytes) {
        vmaDestroyBuffer(m_allocator, entry.buffer, entry.allocation);
        return;
    }
    uint32_t familyKey = 0;
    if (entry.concurrentQueueSharing && entry.concurrentFamilies) {
        for (uint32_t f : *entry.concurrentFamilies)
            familyKey = familyKey * 131u + (f + 1u);
    }
    try {
        m_privateReadbackPool[{entry.byteSize, familyKey}].push_back(std::move(entry));
        m_privateReadbackPoolBytes += entry.byteSize;
    } catch (...) {
        vmaDestroyBuffer(m_allocator, entry.buffer, entry.allocation);
    }
}

void VulkanRhiDevice::ClearPrivateReadbackPool() noexcept
{
    if (m_allocator != VK_NULL_HANDLE) {
        for (auto &bucket : m_privateReadbackPool) {
            for (auto &entry : bucket.second) {
                if (entry.buffer != VK_NULL_HANDLE)
                    vmaDestroyBuffer(m_allocator, entry.buffer, entry.allocation);
            }
        }
    }
    m_privateReadbackPool.clear();
    m_privateReadbackPoolBytes = 0;
}

rhi::BufferHandle VulkanRhiDevice::CreateBuffer(const rhi::BufferDesc &desc)
{
    return CreateBufferInternal(desc, false).value_or(rhi::BufferHandle{});
}

std::optional<rhi::BufferHandle> VulkanRhiDevice::CreatePrivateBuffer(const rhi::BufferDesc &desc, bool managed)
{
    return CreateBufferInternal(desc, managed, true);
}

void VulkanRhiDevice::PublishPrivateBuffer(rhi::BufferHandle handle) noexcept
{
    if (Resolve(m_buffers, handle))
        m_buffers[handle.index].payload.submissionOwned = false;
}

std::optional<rhi::BufferHandle> VulkanRhiDevice::CreateBufferInternal(const rhi::BufferDesc &desc, bool managed,
                                                                       bool submissionOwned)
{
    const VkBufferUsageFlags usage = rhi::ToVkBufferUsage(desc.usage);
    if (m_device == VK_NULL_HANDLE || m_allocator == VK_NULL_HANDLE || desc.byteSize == 0 || usage == 0 ||
        desc.initialDataBytes > desc.byteSize || (desc.initialDataBytes > 0 && desc.initialData == nullptr) ||
        (desc.initialDataBytes > 0 && desc.memory == rhi::BufferMemory::DeviceLocal))
        return rhi::BufferHandle{};

    const bool poolableReadback = submissionOwned && desc.memory == rhi::BufferMemory::Readback &&
                                  desc.usage == rhi::BufferUsageFlags::TransferDestination &&
                                  desc.initialDataBytes == 0 && desc.byteSize <= rhi::MaxPooledUploadStagingClass;
    const VkDeviceSize allocationBytes = poolableReadback ? rhi::UploadStagingClass(desc.byteSize) : desc.byteSize;

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = allocationBytes;
    bufferInfo.usage = usage;
    std::array<uint32_t, 3> requestedFamilies{};
    uint32_t requestedFamilyCount = 0;
    const auto appendFamily = [&](uint32_t family) {
        if (std::find(requestedFamilies.begin(), requestedFamilies.begin() + requestedFamilyCount, family) ==
            requestedFamilies.begin() + requestedFamilyCount) {
            requestedFamilies[requestedFamilyCount++] = family;
        }
    };
    if (rhi::HasQueueAccess(desc.queueAccess, rhi::QueueAccessFlags::Graphics))
        appendFamily(m_graphicsQueueFamily);
    if (rhi::HasQueueAccess(desc.queueAccess, rhi::QueueAccessFlags::Compute))
        appendFamily(m_computeQueueFamily);
    if (rhi::HasQueueAccess(desc.queueAccess, rhi::QueueAccessFlags::Transfer))
        appendFamily(m_transferQueueFamily);
    bufferInfo.sharingMode = requestedFamilyCount > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    bufferInfo.queueFamilyIndexCount = requestedFamilyCount > 1 ? requestedFamilyCount : 0;
    bufferInfo.pQueueFamilyIndices = requestedFamilyCount > 1 ? requestedFamilies.data() : nullptr;

    if (poolableReadback && allocationBytes > 0) {
        uint32_t familyKey = 0;
        if (requestedFamilyCount > 1) {
            for (uint32_t i = 0; i < requestedFamilyCount; ++i)
                familyKey = familyKey * 131u + (requestedFamilies[i] + 1u);
        }
        if (auto found = m_privateReadbackPool.find({allocationBytes, familyKey});
            found != m_privateReadbackPool.end() && !found->second.empty()) {
            auto reused = std::move(found->second.back());
            found->second.pop_back();
            if (found->second.empty())
                m_privateReadbackPool.erase(found);
            m_privateReadbackPoolBytes -= allocationBytes;
            BufferPayload payload{reused.buffer,
                                  reused.allocation,
                                  reused.mappedData,
                                  desc.byteSize,
                                  true,
                                  desc.memory,
                                  reused.concurrentQueueSharing,
                                  desc.usage,
                                  true,
                                  submissionOwned};
            payload.concurrentFamilies = std::move(reused.concurrentFamilies);
            payload.pooledReadbackBytes = allocationBytes;
            return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, std::move(payload));
        }
    }

    // Capture before native allocation: metadata allocation failure must not leak a new VkBuffer.
    std::shared_ptr<const std::vector<uint32_t>> concurrentFamilies;
    if (requestedFamilyCount > 1)
        concurrentFamilies = std::make_shared<const std::vector<uint32_t>>(
            requestedFamilies.begin(), requestedFamilies.begin() + requestedFamilyCount);

    VmaAllocationCreateInfo allocationInfo{};
    switch (desc.memory) {
    case rhi::BufferMemory::DeviceLocal:
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        break;
    case rhi::BufferMemory::Upload:
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocationInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        allocationInfo.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        break;
    case rhi::BufferMemory::Readback:
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        break;
    }

    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo resultInfo{};
    VkResult result;
    if (managed) {
        allocationInfo.usage = VMA_MEMORY_USAGE_UNKNOWN;
        allocationInfo.requiredFlags = desc.memory == rhi::BufferMemory::DeviceLocal
                                           ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                           : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        if (desc.memory == rhi::BufferMemory::Readback)
            allocationInfo.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        else if (desc.memory == rhi::BufferMemory::Upload)
            allocationInfo.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        result = CreateManagedBuffer(
            m_allocator, m_device, bufferInfo, allocationInfo,
            [this](uint32_t type, VkDeviceSize bytes) { return AdmitAllocation(type, bytes); }, buffer, allocation,
            &resultInfo);
    } else {
        result = vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &buffer, &allocation, &resultInfo);
    }
    if (managed && result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        return std::nullopt;
    if (result != VK_SUCCESS)
        return rhi::BufferHandle{};

    if (desc.initialDataBytes > 0) {
        if (!resultInfo.pMappedData) {
            vmaDestroyBuffer(m_allocator, buffer, allocation);
            return rhi::BufferHandle{};
        }
        std::memcpy(resultInfo.pMappedData, desc.initialData, static_cast<size_t>(desc.initialDataBytes));
        vmaFlushAllocation(m_allocator, allocation, 0, desc.initialDataBytes);
    }

    BufferPayload payload{buffer, allocation,     resultInfo.pMappedData,   desc.byteSize,
                          true,   desc.memory,    requestedFamilyCount > 1, desc.usage,
                          true,   submissionOwned};
    payload.concurrentFamilies = std::move(concurrentFamilies);
    payload.pooledReadbackBytes = poolableReadback ? allocationBytes : 0;
    return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, std::move(payload));
}

bool VulkanRhiDevice::ReadBuffer(rhi::BufferHandle handle, uint64_t offset, void *data, uint64_t byteSize)
{
    if (!data)
        return false;
    const void *mapped = MapBuffer(handle, offset, byteSize, rhi::BufferMapAccess::Read);
    if (!mapped)
        return false;
    std::memcpy(data, mapped, static_cast<size_t>(byteSize));
    return UnmapBuffer(handle, offset, byteSize, rhi::BufferMapAccess::Read);
}

rhi::TextureHandle VulkanRhiDevice::CreateTexture(const rhi::TextureDesc &desc)
{
    return CreateTextureInternal(desc, nullptr).value_or(rhi::TextureHandle{});
}

std::optional<rhi::TextureHandle> VulkanRhiDevice::CreateUploadTexture(const rhi::TextureDesc &desc, bool managed)
{
    const AllocationAdmission admit = [this](uint32_t type, VkDeviceSize bytes) {
        return AdmitAllocation(type, bytes);
    };
    return CreateTextureInternal(desc, managed ? &admit : nullptr, true);
}

rhi::TextureHandle VulkanRhiDevice::CreateExclusiveGraphTexture(const rhi::TextureDesc &desc)
{
    if (!m_allocator || desc.dimension != rhi::TextureDimension::Texture2D)
        return {};

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = rhi::ToVkFormat(desc.format);
    info.extent = {desc.width, desc.height, 1};
    info.mipLevels = desc.mipLevels;
    info.arrayLayers = desc.depthOrLayers;
    info.samples = rhi::ToVkSampleCount(desc.samples);
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = rhi::ToVkTextureUsage(desc.usage);
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocatorInfo allocatorInfo{};
    vmaGetAllocatorInfo(m_allocator, &allocatorInfo);
    VkImageFormatProperties limits{};
    if (info.format == VK_FORMAT_UNDEFINED || !info.usage ||
        vkGetPhysicalDeviceImageFormatProperties(allocatorInfo.physicalDevice, info.format, info.imageType, info.tiling,
                                                 info.usage, info.flags, &limits) != VK_SUCCESS ||
        (limits.sampleCounts & info.samples) == 0 || desc.width == 0 || desc.width > limits.maxExtent.width ||
        desc.height == 0 || desc.height > limits.maxExtent.height || desc.mipLevels == 0 ||
        desc.mipLevels > limits.maxMipLevels || desc.depthOrLayers == 0 || desc.depthOrLayers > limits.maxArrayLayers)
        return {};
    return AllocateTexture(desc, info, nullptr).value_or(rhi::TextureHandle{});
}

std::optional<rhi::TextureHandle> VulkanRhiDevice::CreateTextureInternal(const rhi::TextureDesc &desc,
                                                                         const AllocationAdmission *admit,
                                                                         bool sampledAsset)
{
    if (m_device == VK_NULL_HANDLE || m_allocator == VK_NULL_HANDLE || !IsValidTextureDesc(desc))
        return rhi::TextureHandle{};

    if (!m_capabilities.backendId.Empty()) {
        const auto &limits = m_capabilities.limits;
        const bool dimensionsSupported =
            (desc.dimension == rhi::TextureDimension::Texture1D && desc.width <= limits.maxTextureDimension1D &&
             desc.depthOrLayers <= limits.maxTextureArrayLayers) ||
            (desc.dimension == rhi::TextureDimension::Texture2D && desc.width <= limits.maxTextureDimension2D &&
             desc.height <= limits.maxTextureDimension2D && desc.depthOrLayers <= limits.maxTextureArrayLayers) ||
            (desc.dimension == rhi::TextureDimension::Texture3D && desc.width <= limits.maxTextureDimension3D &&
             desc.height <= limits.maxTextureDimension3D && desc.depthOrLayers <= limits.maxTextureDimension3D);
        if (!dimensionsSupported ||
            !m_capabilities.CheckFormat(desc.format, RequiredFormatFeatures(desc.usage)).IsSupported() ||
            !m_capabilities.CheckSampleCount(desc.format, desc.samples).IsSupported())
            return rhi::TextureHandle{};
    }

    const VkFormat format = rhi::ToVkFormat(desc.format);
    const VkImageUsageFlags usage = rhi::ToVkTextureUsage(desc.usage);
    const VkImageType imageType = ToVkImageType(desc.dimension);
    if (format == VK_FORMAT_UNDEFINED || usage == 0 || imageType == VK_IMAGE_TYPE_MAX_ENUM)
        return rhi::TextureHandle{};

    VkImageCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    createInfo.flags = desc.cubeCompatible ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    if (desc.mutableFormat)
        createInfo.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    createInfo.imageType = imageType;
    createInfo.format = format;
    createInfo.extent = {desc.width, desc.height,
                         desc.dimension == rhi::TextureDimension::Texture3D ? desc.depthOrLayers : 1U};
    createInfo.mipLevels = desc.mipLevels;
    createInfo.arrayLayers = desc.dimension == rhi::TextureDimension::Texture3D ? 1U : desc.depthOrLayers;
    createInfo.samples = rhi::ToVkSampleCount(desc.samples);
    createInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    createInfo.usage = usage;
    std::array<uint32_t, 3> queueFamilies{m_graphicsQueueFamily};
    uint32_t familyCount = 1;
    const auto includeFamily = [&](uint32_t family) {
        const auto end = queueFamilies.begin() + familyCount;
        if (std::find(queueFamilies.begin(), end, family) == end)
            queueFamilies[familyCount++] = family;
    };
    if (HasTextureUsage(desc.usage, rhi::TextureUsageFlags::TransferDestination) ||
        HasTextureUsage(desc.usage, rhi::TextureUsageFlags::TransferSource))
        includeFamily(m_transferQueueFamily);
    // A concurrent image can also be bound to compute as a sampled or storage image.
    if (sampledAsset || HasTextureUsage(desc.usage, rhi::TextureUsageFlags::Storage) ||
        (familyCount > 1 && HasTextureUsage(desc.usage, rhi::TextureUsageFlags::Sampled)))
        includeFamily(m_computeQueueFamily);
    const bool concurrent = familyCount > 1;
    createInfo.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    createInfo.queueFamilyIndexCount = concurrent ? familyCount : 0U;
    createInfo.pQueueFamilyIndices = concurrent ? queueFamilies.data() : nullptr;
    createInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return AllocateTexture(desc, createInfo, admit);
}

std::optional<rhi::TextureHandle> VulkanRhiDevice::AllocateTexture(const rhi::TextureDesc &desc,
                                                                   const VkImageCreateInfo &createInfo,
                                                                   const AllocationAdmission *admit)
{
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    const auto result = admit ? CreateManagedImage(m_allocator, m_device, createInfo, *admit, image, allocation)
                              : vmaCreateImage(m_allocator, &createInfo, &allocationInfo, &image, &allocation, nullptr);
    if (admit && result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        return std::nullopt;
    if (result != VK_SUCCESS)
        return rhi::TextureHandle{};
    return Register<rhi::TextureHandle>(
        m_textures, m_freeTexture,
        TexturePayload{image, allocation, desc, true, createInfo.sharingMode == VK_SHARING_MODE_CONCURRENT});
}

rhi::TextureViewHandle VulkanRhiDevice::CreateTextureView(const rhi::TextureViewDesc &desc)
{
    const TexturePayload *texture = Resolve(m_textures, desc.texture);
    if (m_device == VK_NULL_HANDLE || !texture || texture->image == VK_NULL_HANDLE || desc.mipCount == 0 ||
        desc.layerCount == 0 || desc.baseMip >= texture->desc.mipLevels ||
        desc.mipCount > texture->desc.mipLevels - desc.baseMip)
        return {};

    if (desc.usage != rhi::TextureUsageFlags::None && !rhi::HasTextureUsage(texture->desc.usage, desc.usage))
        return {};

    const rhi::PixelFormat format = desc.format == rhi::PixelFormat::Undefined ? texture->desc.format : desc.format;
    if (format != texture->desc.format &&
        (!texture->desc.mutableFormat || !rhi::AreColorSpaceViewFormatsCompatible(texture->desc.format, format)))
        return {};
    const bool depth = rhi::IsDepthFormat(format);
    if ((!depth && desc.aspect != rhi::TextureAspect::Color) || (depth && desc.aspect == rhi::TextureAspect::Color) ||
        (format == rhi::PixelFormat::D32SFloat &&
         (desc.aspect == rhi::TextureAspect::Stencil || desc.aspect == rhi::TextureAspect::DepthStencil)))
        return {};

    const uint32_t availableLayers =
        texture->desc.dimension == rhi::TextureDimension::Texture3D ? 1U : texture->desc.depthOrLayers;
    if (desc.baseLayer >= availableLayers || desc.layerCount > availableLayers - desc.baseLayer)
        return {};

    bool dimensionValid = false;
    switch (desc.dimension) {
    case rhi::TextureViewDimension::Texture1D:
        dimensionValid = texture->desc.dimension == rhi::TextureDimension::Texture1D && desc.layerCount == 1;
        break;
    case rhi::TextureViewDimension::Texture1DArray:
        dimensionValid = texture->desc.dimension == rhi::TextureDimension::Texture1D;
        break;
    case rhi::TextureViewDimension::Texture2D:
        dimensionValid = texture->desc.dimension == rhi::TextureDimension::Texture2D && desc.layerCount == 1;
        break;
    case rhi::TextureViewDimension::Texture2DArray:
        dimensionValid = texture->desc.dimension == rhi::TextureDimension::Texture2D;
        break;
    case rhi::TextureViewDimension::Texture3D:
        dimensionValid =
            texture->desc.dimension == rhi::TextureDimension::Texture3D && desc.baseLayer == 0 && desc.layerCount == 1;
        break;
    case rhi::TextureViewDimension::Cube:
        dimensionValid = texture->desc.cubeCompatible && desc.layerCount == 6 && desc.baseLayer % 6 == 0;
        break;
    case rhi::TextureViewDimension::CubeArray:
        dimensionValid =
            texture->desc.cubeCompatible && desc.layerCount >= 6 && desc.layerCount % 6 == 0 && desc.baseLayer % 6 == 0;
        break;
    }
    if (!dimensionValid)
        return {};

    VkImageViewCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    createInfo.image = texture->image;
    createInfo.viewType = ToVkImageViewType(desc.dimension);
    createInfo.format = rhi::ToVkFormat(format);
    createInfo.subresourceRange = {ToVkImageAspect(desc.aspect), desc.baseMip, desc.mipCount, desc.baseLayer,
                                   desc.layerCount};
    VkImageViewUsageCreateInfo viewUsage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    viewUsage.usage = rhi::ToVkTextureUsage(desc.usage);
    createInfo.pNext = desc.usage == rhi::TextureUsageFlags::None ? nullptr : &viewUsage;
    return CreateTextureViewNative(desc.texture, createInfo);
}

rhi::TextureViewHandle VulkanRhiDevice::CreateTextureViewNative(rhi::TextureHandle texture,
                                                                const VkImageViewCreateInfo &createInfo)
{
    VkImageView view = VK_NULL_HANDLE;
    if (createInfo.viewType == VK_IMAGE_VIEW_TYPE_MAX_ENUM || createInfo.subresourceRange.aspectMask == 0 ||
        vkCreateImageView(m_device, &createInfo, nullptr, &view) != VK_SUCCESS)
        return {};
    return Register<rhi::TextureViewHandle>(m_textureViews, m_freeTextureView, TextureViewPayload{view, true, texture});
}

rhi::SamplerHandle VulkanRhiDevice::CreateSampler(const rhi::SamplerDesc &desc)
{
    if (m_device == VK_NULL_HANDLE || !std::isfinite(desc.minLod) || !std::isfinite(desc.maxLod) ||
        !std::isfinite(desc.maxAnisotropy) || desc.minLod < 0.0f || desc.maxLod < desc.minLod ||
        desc.maxAnisotropy < 1.0f)
        return {};
    if (desc.maxAnisotropy > 1.0f &&
        (!m_capabilities.features.samplerAnisotropy || desc.maxAnisotropy > m_capabilities.limits.maxSamplerAnisotropy))
        return {};
    VkSamplerCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    createInfo.magFilter = ToVkFilter(desc.magFilter);
    createInfo.minFilter = ToVkFilter(desc.minFilter);
    createInfo.mipmapMode = ToVkMipFilter(desc.mipFilter);
    createInfo.addressModeU = ToVkAddressMode(desc.addressU);
    createInfo.addressModeV = ToVkAddressMode(desc.addressV);
    createInfo.addressModeW = ToVkAddressMode(desc.addressW);
    createInfo.anisotropyEnable = desc.maxAnisotropy > 1.0f ? VK_TRUE : VK_FALSE;
    createInfo.maxAnisotropy = desc.maxAnisotropy;
    createInfo.compareEnable = desc.compareEnabled ? VK_TRUE : VK_FALSE;
    createInfo.compareOp = ToVkCompareOp(desc.compare);
    createInfo.minLod = desc.minLod;
    createInfo.maxLod = desc.maxLod;
    createInfo.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler sampler = VK_NULL_HANDLE;
    if (vkCreateSampler(m_device, &createInfo, nullptr, &sampler) != VK_SUCCESS)
        return {};
    return Register<rhi::SamplerHandle>(m_samplers, m_freeSampler, SamplerPayload{sampler, true});
}

rhi::ShaderModuleHandle VulkanRhiDevice::CreateShaderModule(const rhi::ShaderModuleDesc &desc)
{
    if (m_device == VK_NULL_HANDLE || desc.language != rhi::ShaderSourceLanguage::SpirV || !desc.code ||
        desc.byteSize == 0 || desc.byteSize % sizeof(uint32_t) != 0)
        return {};
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = desc.byteSize;
    createInfo.pCode = static_cast<const uint32_t *>(desc.code);
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &module) != VK_SUCCESS)
        return {};
    return Register<rhi::ShaderModuleHandle>(m_shaderModules, m_freeShaderModule, ShaderModulePayload{module, true});
}

rhi::BindingLayoutHandle VulkanRhiDevice::CreateBindingLayout(const rhi::BindingLayoutDesc &desc)
{
    return CreateBindingLayout(desc, std::nullopt);
}

rhi::BindingLayoutHandle VulkanRhiDevice::CreateBindingLayout(const rhi::BindingLayoutDesc &desc,
                                                              std::optional<uint32_t> dynamicUniformBinding)
{
    if (m_device == VK_NULL_HANDLE || desc.entryCount > desc.entries.size())
        return {};
    std::array<VkDescriptorSetLayoutBinding, rhi::BindingLayoutDesc::MaxEntries> bindings{};
    for (uint32_t index = 0; index < desc.entryCount; ++index) {
        const auto &entry = desc.entries[index];
        const bool isDynamicUniform =
            dynamicUniformBinding == entry.binding && entry.type == rhi::BindingType::UniformBuffer;
        const VkDescriptorType type =
            isDynamicUniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : ToVkDescriptorType(entry.type);
        if (type == VK_DESCRIPTOR_TYPE_MAX_ENUM || entry.count == 0 || entry.visibility == rhi::ShaderStage::None)
            return {};
        bindings[index] = {entry.binding, type, entry.count, rhi::ToVkShaderStages(entry.visibility), nullptr};
    }
    VkDescriptorSetLayoutCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    createInfo.bindingCount = desc.entryCount;
    createInfo.pBindings = desc.entryCount > 0 ? bindings.data() : nullptr;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(m_device, &createInfo, nullptr, &layout) != VK_SUCCESS)
        return {};
    return Register<rhi::BindingLayoutHandle>(m_bindingLayouts, m_freeBindingLayout,
                                              BindingLayoutPayload{layout, true, dynamicUniformBinding});
}

rhi::BindGroupHandle VulkanRhiDevice::CreateBindGroup(const rhi::BindGroupDesc &desc)
{
    if (m_device == VK_NULL_HANDLE || !desc.layout.IsValid() || desc.bufferCount > desc.buffers.size() ||
        desc.textureCount > desc.textures.size())
        return {};
    const auto *layoutPayload = Resolve(m_bindingLayouts, desc.layout);
    const VkDescriptorSetLayout layout = layoutPayload ? layoutPayload->layout : VK_NULL_HANDLE;
    if (layout == VK_NULL_HANDLE)
        return {};
    DescriptorArena arena = DescriptorArena::Persistent;
    if (desc.lifetime == rhi::BindGroupLifetime::FrameTransient)
        arena = DescriptorArena::FrameTransient;
    else if (desc.lifetime == rhi::BindGroupLifetime::ViewPersistent)
        arena = DescriptorArena::ViewPersistent;
    const auto lease = m_descriptorManager.Allocate(layout, arena);
    const VkDescriptorSet set = lease.set;
    if (!lease.IsValid())
        return {};

    std::array<VkDescriptorBufferInfo, rhi::BindGroupDesc::MaxBufferBindings> infos{};
    std::array<VkDescriptorImageInfo, rhi::BindGroupDesc::MaxTextureBindings> imageInfos{};
    std::array<VkWriteDescriptorSet, rhi::BindGroupDesc::MaxBufferBindings + rhi::BindGroupDesc::MaxTextureBindings>
        writes{};
    SubmissionReads uploadSources;
    for (uint32_t index = 0; index < desc.bufferCount; ++index) {
        const auto &binding = desc.buffers[index];
        if (binding.type != rhi::BindingType::StorageBuffer && binding.type != rhi::BindingType::UniformBuffer) {
            m_descriptorManager.Retire(lease);
            return {};
        }
        const auto *buffer = Resolve(m_buffers, binding.buffer);
        if (!buffer || buffer->buffer == VK_NULL_HANDLE ||
            (buffer->byteSize > 0 &&
             (binding.offset >= buffer->byteSize ||
              (binding.byteSize > 0 && binding.byteSize > buffer->byteSize - binding.offset)))) {
            INXLOG_ERROR("Bind group buffer is unavailable or out of range: binding=", binding.binding,
                         " offset=", binding.offset, " bytes=", binding.byteSize,
                         " buffer bytes=", buffer ? buffer->byteSize : 0);
            m_descriptorManager.Retire(lease);
            return {};
        }
        if (binding.type == rhi::BindingType::StorageBuffer) {
            const auto alignment = m_capabilities.limits.minStorageBufferOffsetAlignment;
            const auto maximum = m_capabilities.portable.maxStorageBufferBinding;
            uint64_t range = binding.byteSize;
            if (range == 0 && buffer->byteSize > binding.offset)
                range = buffer->byteSize - binding.offset;
            if (!m_capabilities.IsStorageBufferRangeValid(binding.offset, range)) {
                INXLOG_ERROR("Storage-buffer descriptor rejected: offset=", binding.offset, " range=", range,
                             " alignment=", alignment, " maximum=", maximum);
                m_descriptorManager.Retire(lease);
                return {};
            }
        }
        const bool isDynamicUniform =
            binding.type == rhi::BindingType::UniformBuffer && layoutPayload->dynamicUniformBinding == binding.binding;
        infos[index] = {buffer->buffer, binding.offset, binding.byteSize > 0 ? binding.byteSize : VK_WHOLE_SIZE};
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = set;
        writes[index].dstBinding = binding.binding;
        writes[index].descriptorCount = 1;
        writes[index].descriptorType =
            isDynamicUniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : ToVkDescriptorType(binding.type);
        writes[index].pBufferInfo = &infos[index];
        uploadSources.Add(buffer->uploadSubmission);
    }
    for (uint32_t index = 0; index < desc.textureCount; ++index) {
        const auto &binding = desc.textures[index];
        if (binding.type != rhi::BindingType::SampledTexture && binding.type != rhi::BindingType::StorageTexture &&
            binding.type != rhi::BindingType::Sampler && binding.type != rhi::BindingType::CombinedTextureSampler) {
            m_descriptorManager.Retire(lease);
            return {};
        }
        const bool needsTexture = binding.type != rhi::BindingType::Sampler;
        const bool needsSampler =
            binding.type == rhi::BindingType::Sampler || binding.type == rhi::BindingType::CombinedTextureSampler;
        const auto *view = needsTexture ? Resolve(m_textureViews, binding.texture) : nullptr;
        const VkImageView texture = view ? view->view : VK_NULL_HANDLE;
        const VkSampler sampler = needsSampler ? Resolve(binding.sampler) : VK_NULL_HANDLE;
        if ((needsTexture && texture == VK_NULL_HANDLE) || (needsSampler && sampler == VK_NULL_HANDLE)) {
            INXLOG_ERROR("Bind group texture or sampler is unavailable: binding=", binding.binding,
                         " texture ready=", !needsTexture || texture != VK_NULL_HANDLE,
                         " sampler ready=", !needsSampler || sampler != VK_NULL_HANDLE);
            m_descriptorManager.Retire(lease);
            return {};
        }
        auto &imageInfo = imageInfos[index];
        imageInfo.imageView = texture;
        imageInfo.sampler = sampler;
        imageInfo.imageLayout = binding.type == rhi::BindingType::StorageTexture
                                    ? VK_IMAGE_LAYOUT_GENERAL
                                    : (binding.depthRead ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                         : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        auto &write = writes[desc.bufferCount + index];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = binding.binding;
        write.descriptorCount = 1;
        write.descriptorType = ToVkDescriptorType(binding.type);
        write.pImageInfo = &imageInfo;
        if (view)
            uploadSources.Add(GetUploadSubmission(view->texture));
    }
    const uint32_t writeCount = desc.bufferCount + desc.textureCount;
    if (writeCount > 0)
        vkUpdateDescriptorSets(m_device, writeCount, writes.data(), 0, nullptr);
    m_descriptorManager.SetUploadSources(lease, uploadSources);
    return Register<rhi::BindGroupHandle>(m_bindGroups, m_freeBindGroup, BindGroupPayload{lease, true});
}

bool VulkanRhiDevice::WriteBuffer(rhi::BufferHandle handle, uint64_t offset, const void *data, uint64_t byteSize)
{
    if (!data)
        return false;
    void *mapped = MapBuffer(handle, offset, byteSize, rhi::BufferMapAccess::Write);
    if (!mapped)
        return false;
    std::memcpy(mapped, data, static_cast<size_t>(byteSize));
    return UnmapBuffer(handle, offset, byteSize, rhi::BufferMapAccess::Write);
}

void *VulkanRhiDevice::MapBuffer(rhi::BufferHandle handle, uint64_t offset, uint64_t byteSize,
                                 rhi::BufferMapAccess access)
{
    const auto *buffer = Resolve(m_buffers, handle);
    if (!buffer || !buffer->owned || !buffer->mappedData || buffer->memory == rhi::BufferMemory::DeviceLocal ||
        byteSize == 0 || offset > buffer->byteSize || byteSize > buffer->byteSize - offset)
        return nullptr;
    switch (access) {
    case rhi::BufferMapAccess::Write:
        break;
    case rhi::BufferMapAccess::Read:
    case rhi::BufferMapAccess::ReadWrite:
        if (buffer->memory != rhi::BufferMemory::Readback ||
            vmaInvalidateAllocation(m_allocator, buffer->allocation, offset, byteSize) != VK_SUCCESS)
            return nullptr;
        break;
    default:
        return nullptr;
    }
    return static_cast<std::byte *>(buffer->mappedData) + offset;
}

bool VulkanRhiDevice::UnmapBuffer(rhi::BufferHandle handle, uint64_t offset, uint64_t byteSize,
                                  rhi::BufferMapAccess access)
{
    const auto *buffer = Resolve(m_buffers, handle);
    if (!buffer || !buffer->owned || !buffer->mappedData || buffer->memory == rhi::BufferMemory::DeviceLocal ||
        byteSize == 0 || offset > buffer->byteSize || byteSize > buffer->byteSize - offset)
        return false;
    // VMA keeps host-visible allocations persistently mapped. End the logical
    // borrow here; only CPU writes require a cache flush, not a device wait.
    switch (access) {
    case rhi::BufferMapAccess::Read:
        return buffer->memory == rhi::BufferMemory::Readback;
    case rhi::BufferMapAccess::ReadWrite:
        if (buffer->memory != rhi::BufferMemory::Readback)
            return false;
        [[fallthrough]];
    case rhi::BufferMapAccess::Write:
        return vmaFlushAllocation(m_allocator, buffer->allocation, offset, byteSize) == VK_SUCCESS;
    default:
        return false;
    }
}

} // namespace infernux::vk
