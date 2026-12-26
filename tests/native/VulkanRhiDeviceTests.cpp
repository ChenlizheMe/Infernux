#include <function/renderer/vk/RhiVulkanTypes.h>
#include <function/renderer/vk/VulkanBindlessTextureTable.h>
#include <function/renderer/vk/VulkanRhiDevice.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <thread>
#include <type_traits>

#include "RhiIdentityTests.h"

using namespace infernux;

namespace
{

template <typename NativeHandle> NativeHandle FakeHandle(uintptr_t value)
{
    if constexpr (std::is_pointer_v<NativeHandle>)
        return reinterpret_cast<NativeHandle>(value);
    else
        return static_cast<NativeHandle>(value);
}

bool HasFeatureNode(const VkPhysicalDeviceFeatures2 &root, VkStructureType type)
{
    auto *node = reinterpret_cast<const VkBaseOutStructure *>(root.pNext);
    while (node != nullptr) {
        if (node->sType == type)
            return true;
        node = node->pNext;
    }
    return false;
}

void EnableCompleteBindless(VkPhysicalDeviceVulkan12Features &features)
{
    features.descriptorIndexing = VK_TRUE;
    features.runtimeDescriptorArray = VK_TRUE;
    features.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features.descriptorBindingPartiallyBound = VK_TRUE;
    features.descriptorBindingVariableDescriptorCount = VK_TRUE;
    features.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
    features.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    features.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
}

void EnableCompleteBindless(VkPhysicalDeviceDescriptorIndexingFeaturesEXT &features)
{
    features.runtimeDescriptorArray = VK_TRUE;
    features.descriptorBindingPartiallyBound = VK_TRUE;
    features.descriptorBindingVariableDescriptorCount = VK_TRUE;
    features.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
    features.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    features.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
}

void EnableCompleteBindless(vk::BindlessCapabilityStatus &status)
{
    const vk::DeviceCapabilityStatus enabled{true, true};
    status.descriptorIndexing = enabled;
    status.runtimeDescriptorArray = enabled;
    status.shaderSampledImageArrayNonUniformIndexing = enabled;
    status.descriptorBindingPartiallyBound = enabled;
    status.descriptorBindingVariableDescriptorCount = enabled;
    status.descriptorBindingSampledImageUpdateAfterBind = enabled;
}

void TestPrivateCapabilityPolicy()
{
    using namespace vk;
    VulkanFeatureState state;
    DeviceCapabilityRequest emptyRequest;
    assert(CheckDeviceCapabilities(state, emptyRequest).IsSupported());

    state.dynamicRendering.supported = true;
    const auto notEnabled = CheckDeviceCapability(state, DeviceCapability::DynamicRendering);
    assert(!notEnabled.IsSupported());
    assert(notEnabled.code == DeviceCapabilityDiagnosticCode::NotEnabled);

    state.dynamicRendering.enabled = true;
    assert(CheckDeviceCapability(state, DeviceCapability::DynamicRendering).IsSupported());

    DeviceCapabilityRequest bindlessRequest;
    bindlessRequest.descriptorIndexing = true;
    const auto incompleteBindless = CheckDeviceCapabilities(state, bindlessRequest);
    assert(!incompleteBindless.IsSupported());
    assert(incompleteBindless.code == DeviceCapabilityDiagnosticCode::IncompleteDescriptorIndexing);

    state.bindless.descriptorIndexing.supported = true;
    state.bindless.runtimeDescriptorArray.supported = true;
    state.bindless.shaderSampledImageArrayNonUniformIndexing.supported = true;
    state.bindless.descriptorBindingPartiallyBound.supported = true;
    state.bindless.descriptorBindingVariableDescriptorCount.supported = true;
    state.bindless.descriptorBindingSampledImageUpdateAfterBind.supported = true;
    assert(CheckDeviceCapabilities(state, bindlessRequest).code == DeviceCapabilityDiagnosticCode::NotEnabled);

    state.bindless.descriptorIndexing.enabled = true;
    state.bindless.runtimeDescriptorArray.enabled = true;
    state.bindless.shaderSampledImageArrayNonUniformIndexing.enabled = true;
    state.bindless.descriptorBindingPartiallyBound.enabled = true;
    state.bindless.descriptorBindingVariableDescriptorCount.enabled = true;
    state.bindless.descriptorBindingSampledImageUpdateAfterBind.enabled = true;
    assert(CheckDeviceCapabilities(state, bindlessRequest).IsSupported());

    DeviceCapabilityRequest syncRequest;
    syncRequest.synchronization2 = true;
    state.synchronization2 = {true, false};
    assert(CheckDeviceCapabilities(state, syncRequest).code == DeviceCapabilityDiagnosticCode::NotEnabled);
    state.synchronization2.enabled = true;
    assert(CheckDeviceCapabilities(state, syncRequest).IsSupported());

    VulkanFeatureState computeState;
    DeviceCapabilityRequest computeRequest;
    computeRequest.shaderFloat64 = true;
    auto computeCheck = CheckDeviceCapabilities(computeState, computeRequest);
    assert(computeCheck.code == DeviceCapabilityDiagnosticCode::Unsupported);
    assert(computeCheck.capability == DeviceCapability::ShaderFloat64);
    computeState.shaderFloat64.supported = true;
    assert(CheckDeviceCapabilities(computeState, computeRequest).code == DeviceCapabilityDiagnosticCode::NotEnabled);
    computeState.shaderFloat64.enabled = true;
    assert(CheckDeviceCapabilities(computeState, computeRequest).IsSupported());
    computeRequest.shaderInt16 = true;
    computeRequest.shaderInt64 = true;
    computeState.shaderInt16 = {true, true};
    computeState.shaderInt64 = {true, false};
    computeCheck = CheckDeviceCapabilities(computeState, computeRequest);
    assert(computeCheck.capability == DeviceCapability::ShaderInt64);
    assert(computeCheck.code == DeviceCapabilityDiagnosticCode::NotEnabled);
    computeState.shaderInt64.enabled = true;
    assert(CheckDeviceCapabilities(computeState, computeRequest).IsSupported());

    rhi::PortableCaps portable;
    VulkanFeatureState partial;
    partial.bindless.descriptorIndexing = {true, true};
    partial.PublishShaderCapabilities(portable);
    assert(!portable.bindlessSampledTextures);
    state.PublishShaderCapabilities(portable);
    assert(portable.bindlessSampledTextures);
    computeState.PublishShaderCapabilities(portable);
    assert(portable.shaderInt16 && portable.shaderInt64 && portable.shaderFloat64);
    const auto key = rhi::ComputeDeviceShaderContractKey(portable, "vulkan");
    computeState.dynamicRendering = {true, true};
    computeState.synchronization2 = {true, true};
    computeState.submit2 = {true, true};
    computeState.PublishShaderCapabilities(portable);
    assert(rhi::ComputeDeviceShaderContractKey(portable, "vulkan") == key);
}

void TestPhysicalDeviceSelection()
{
    vk::VulkanCapabilityProbeData core;
    core.apiVersion = VK_API_VERSION_1_3;
    core.properties.apiVersion = VK_API_VERSION_1_3;
    core.coreFeatures.samplerAnisotropy = VK_TRUE;
    core.vulkan13Features.dynamicRendering = VK_TRUE;
    core.vulkan13Features.synchronization2 = VK_TRUE;

    auto khr = core;
    // A 1.3 physical device on a 1.2 instance must use the KHR path.
    khr.apiVersion = VK_API_VERSION_1_2;
    khr.dynamicRenderingExtension = true;
    khr.synchronization2Extension = true;
    khr.dynamicRenderingFeaturesKHR.dynamicRendering = VK_TRUE;
    khr.synchronization2FeaturesKHR.synchronization2 = VK_TRUE;

    for (const auto &valid : {core, khr}) {
        assert(vk::MeetsVulkanDeviceRequirements(valid));
        vk::VulkanDeviceFeatureChain chain(vk::VulkanCapabilitySnapshot::FromProbe(valid));
        vk::DeviceCapabilityRequest request;
        request.dynamicRendering = true;
        request.synchronization2 = true;
        assert(chain.Enable(request));
    }

    std::vector<vk::VulkanCapabilityProbeData> invalid;
    auto broken = khr;
    broken.dynamicRenderingFeaturesKHR.dynamicRendering = VK_FALSE;
    invalid.push_back(broken);
    broken = khr;
    broken.synchronization2FeaturesKHR.synchronization2 = VK_FALSE;
    invalid.push_back(broken);
    broken = khr;
    broken.dynamicRenderingExtension = false;
    invalid.push_back(broken);
    broken = khr;
    broken.synchronization2Extension = false;
    invalid.push_back(broken);
    broken = core;
    broken.vulkan13Features.dynamicRendering = VK_FALSE;
    invalid.push_back(broken);
    broken = core;
    broken.vulkan13Features.synchronization2 = VK_FALSE;
    invalid.push_back(broken);
    broken = core;
    broken.coreFeatures.samplerAnisotropy = VK_FALSE;
    invalid.push_back(broken);
    broken = khr;
    broken.apiVersion = VK_API_VERSION_1_1;
    invalid.push_back(broken);
    broken = core;
    broken.apiVersion = VK_API_VERSION_1_2;
    invalid.push_back(broken); // Core 1.3 bits cannot replace absent KHR extensions.

    const auto fast = FakeHandle<VkPhysicalDevice>(1);
    const auto compatible = FakeHandle<VkPhysicalDevice>(2);
    for (const auto &unsupported : invalid) {
        assert(!vk::MeetsVulkanDeviceRequirements(unsupported));
        for (const auto &valid : {core, khr}) {
            std::vector<vk::VulkanPhysicalDeviceCandidate> candidates{{fast, 10000, unsupported},
                                                                      {compatible, 100, valid}};
            assert(vk::SelectVulkanPhysicalDevice(candidates)->device == compatible);
            std::swap(candidates[0], candidates[1]);
            assert(vk::SelectVulkanPhysicalDevice(candidates)->device == compatible);
        }
    }

    std::vector<vk::VulkanPhysicalDeviceCandidate> candidates{{fast, 10000, khr}, {compatible, 100, core}};
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == fast);
    std::swap(candidates[0], candidates[1]);
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == fast);
    candidates[0].score = 10000;
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == compatible); // Stable tie.
    candidates[0].probe = invalid[0];
    candidates[1].probe = invalid[1];
    assert(vk::SelectVulkanPhysicalDevice(candidates) == nullptr);
    candidates = {{VK_NULL_HANDLE, 10000, core}};
    assert(vk::SelectVulkanPhysicalDevice(candidates) == nullptr);
    assert(vk::SelectVulkanPhysicalDevice({}) == nullptr);

    // Shared system memory can make the integrated adapter's heap much
    // larger than the discrete GPU's dedicated memory on a hybrid laptop.
    auto integrated = core;
    integrated.properties.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    auto discrete = khr;
    discrete.properties.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    candidates = {{compatible, 16384 + 32768, integrated}, {fast, 16384 + 8192, discrete}};
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == fast);
    std::swap(candidates[0], candidates[1]);
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == fast);
    candidates[0].probe.synchronization2Extension = false;
    assert(vk::SelectVulkanPhysicalDevice(candidates)->device == compatible);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc > 1) {
        try {
            const std::string scenario = argv[1];
            if (scenario == "identity-release" || scenario == "identity-reset")
                rhi_identity_test::SlotExhaustion(scenario == "identity-reset");
            else if (scenario == "identity-device")
                rhi_identity_test::DeviceExhaustion();
            else
                throw std::invalid_argument("Unknown identity scenario");
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    TestPrivateCapabilityPolicy();
    TestPhysicalDeviceSelection();
    vk::VulkanCapabilityProbeData numericProbe;
    numericProbe.apiVersion = VK_API_VERSION_1_2;
    numericProbe.coreFeatures.shaderInt16 = VK_TRUE;
    numericProbe.coreFeatures.shaderInt64 = VK_TRUE;
    const auto numericSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(numericProbe);
    assert(numericSnapshot.supported.shaderInt64.supported);
    assert(!numericSnapshot.supported.shaderInt64.enabled);
    vk::VulkanDeviceFeatureChain numericChain(numericSnapshot);
    vk::DeviceCapabilityRequest numericRequest;
    numericRequest.shaderInt16 = true;
    numericRequest.shaderInt64 = true;
    assert(numericChain.Enable(numericRequest));
    assert(numericChain.GetFeatures2().features.shaderInt16 == VK_TRUE);
    assert(numericChain.GetFeatures2().features.shaderInt64 == VK_TRUE);
    assert(numericChain.GetFeatures2().features.shaderFloat64 == VK_FALSE);
    assert(vk::CheckDeviceCapabilities(numericChain.GetEnabledState(), numericRequest).IsSupported());
    numericRequest.shaderFloat64 = true;
    assert(!numericChain.Enable(numericRequest));
    assert(numericChain.GetFailure().capability == vk::DeviceCapability::ShaderFloat64);
    assert(numericChain.GetFeatures2().features.shaderInt64 == VK_FALSE);
    assert(!numericChain.GetEnabledState().shaderInt64.enabled);
    numericRequest = {};
    assert(numericChain.Enable(numericRequest));
    assert(!numericChain.GetEnabledState().shaderInt16.enabled);

    numericProbe.coreFeatures.shaderFloat64 = VK_TRUE;
    vk::VulkanDeviceFeatureChain fullNumericChain(vk::VulkanCapabilitySnapshot::FromProbe(numericProbe));
    numericRequest.shaderInt16 = true;
    numericRequest.shaderInt64 = true;
    numericRequest.shaderFloat64 = true;
    assert(fullNumericChain.Enable(numericRequest));
    assert(fullNumericChain.GetFeatures2().features.shaderFloat64 == VK_TRUE);
    assert(vk::CheckDeviceCapabilities(fullNumericChain.GetEnabledState(), numericRequest).IsSupported());

    vk::VulkanCapabilityProbeData drawProbe;
    drawProbe.apiVersion = VK_API_VERSION_1_2;
    drawProbe.shaderDrawParametersFeatures.shaderDrawParameters = VK_TRUE;
    const auto drawSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(drawProbe);
    assert(drawSnapshot.supported.shaderDrawParameters.supported);
    assert(!drawSnapshot.supported.shaderDrawParameters.enabled);
    vk::VulkanDeviceFeatureChain drawChain(drawSnapshot);
    vk::DeviceCapabilityRequest drawRequest;
    drawRequest.shaderDrawParameters = true;
    assert(drawChain.Enable(drawRequest));
    assert(vk::CheckDeviceCapabilities(drawChain.GetEnabledState(), drawRequest).IsSupported());
    const auto *drawFeature =
        static_cast<const VkPhysicalDeviceShaderDrawParametersFeatures *>(drawChain.GetFeatures2().pNext);
    assert(drawFeature && drawFeature->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES &&
           drawFeature->shaderDrawParameters == VK_TRUE && drawFeature->pNext == nullptr);
    assert(drawChain.Enable({}));
    assert(!drawChain.GetEnabledState().shaderDrawParameters.enabled);
    assert(drawChain.GetFeatures2().pNext == nullptr);
    drawProbe.shaderDrawParametersFeatures.shaderDrawParameters = VK_FALSE;
    vk::VulkanDeviceFeatureChain unsupportedDraw(vk::VulkanCapabilitySnapshot::FromProbe(drawProbe));
    assert(!unsupportedDraw.Enable(drawRequest));
    assert(unsupportedDraw.GetFailure().capability == vk::DeviceCapability::ShaderDrawParameters);
    assert(!unsupportedDraw.GetEnabledState().shaderDrawParameters.enabled);
    assert(unsupportedDraw.GetFeatures2().pNext == nullptr);

    vk::VulkanFeatureState noBindlessCapabilities{};
    assert(!vk::VulkanBindlessTextureTable::CanUseShaderABI(noBindlessCapabilities, false));
    assert(!vk::VulkanBindlessTextureTable::CanUseShaderABI(noBindlessCapabilities, true));
    assert(!vk::VulkanBindlessTextureTable::IsOrphanedPublication(false, false));
    assert(!vk::VulkanBindlessTextureTable::IsOrphanedPublication(false, true));
    assert(!vk::VulkanBindlessTextureTable::IsOrphanedPublication(true, true));
    assert(vk::VulkanBindlessTextureTable::IsOrphanedPublication(true, false));
    vk::VulkanFeatureState completeBindlessCapabilities{};
    EnableCompleteBindless(completeBindlessCapabilities.bindless);
    assert(!vk::VulkanBindlessTextureTable::CanUseShaderABI(completeBindlessCapabilities, false));
    assert(vk::VulkanBindlessTextureTable::CanUseShaderABI(completeBindlessCapabilities, true));

    vk::VulkanDescriptorLimits bindlessLimits{};
    bindlessLimits.maxUpdateAfterBindDescriptors = 32768;
    bindlessLimits.maxUpdateAfterBindResourcesPerStage = 24576;
    bindlessLimits.maxUpdateAfterBindSamplersPerStage = 16384;
    bindlessLimits.maxUpdateAfterBindSampledTexturesPerStage = 12000;
    bindlessLimits.maxUpdateAfterBindSamplersPerSet = 8192;
    bindlessLimits.maxUpdateAfterBindSampledTexturesPerSet = 10000;
    assert(vk::VulkanBindlessTextureTable::SelectCapacity(bindlessLimits) == 8192);
    assert(vk::VulkanBindlessTextureTable::SelectCapacity(bindlessLimits, 4096) == 4096);
    bindlessLimits.maxUpdateAfterBindSamplersPerSet = 1;
    assert(vk::VulkanBindlessTextureTable::SelectCapacity(bindlessLimits) == 0);

    vk::VulkanGraphicsCommandContext graphicsState;
    graphicsState.boundPipeline = {1, 1};
    graphicsState.boundGroups[0] = {2, 1};
    graphicsState.ResetBindingState();
    assert(!graphicsState.boundPipeline.IsValid());
    assert(!graphicsState.boundGroups[0].IsValid());

    vk::VulkanComputeCommandContext computeState;
    computeState.boundPipeline = {3, 1};
    computeState.boundGroups[7] = {4, 1};
    computeState.ResetBindingState();
    assert(!computeState.boundPipeline.IsValid());
    assert(!computeState.boundGroups[7].IsValid());

    static_assert(rhi::ToVkFormat(rhi::PixelFormat::RG32UInt) == VK_FORMAT_R32G32_UINT);
    static_assert(rhi::FromVkFormat(VK_FORMAT_R32G32_UINT) == rhi::PixelFormat::RG32UInt);
    static_assert(rhi::ToVkFormat(rhi::PixelFormat::BC5UNorm) == VK_FORMAT_BC5_UNORM_BLOCK);
    static_assert(rhi::FromVkFormat(VK_FORMAT_BC7_SRGB_BLOCK) == rhi::PixelFormat::BC7Srgb);
    static_assert(rhi::ToVkFormat(rhi::PixelFormat::RGBA4UNormPack16) == VK_FORMAT_R4G4B4A4_UNORM_PACK16);
    static_assert(rhi::ToVkFormat(rhi::PixelFormat::RGBA16UNorm) == VK_FORMAT_R16G16B16A16_UNORM);

    rhi::GraphicsRenderingSignature renderingSignature;
    renderingSignature.colorFormats[0] = rhi::PixelFormat::RGBA16SFloat;
    renderingSignature.colorFormatCount = 1;
    renderingSignature.depthFormat = rhi::PixelFormat::D32SFloat;
    renderingSignature.samples = rhi::SampleCount::Four;
    std::array<VkFormat, rhi::GraphicsRenderingSignature::MaxColorTargets> renderingFormats{};
    VkPipelineRenderingCreateInfo renderingInfo{};
    assert(rhi::BuildVkPipelineRenderingInfo(renderingSignature, renderingFormats, renderingInfo));
    assert(renderingInfo.sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
    assert(renderingInfo.colorAttachmentCount == 1);
    assert(renderingInfo.pColorAttachmentFormats == renderingFormats.data());
    assert(renderingInfo.pColorAttachmentFormats[0] == VK_FORMAT_R16G16B16A16_SFLOAT);
    assert(renderingInfo.depthAttachmentFormat == VK_FORMAT_D32_SFLOAT);
    assert(renderingInfo.stencilAttachmentFormat == VK_FORMAT_UNDEFINED);

    vk::VulkanRhiDevice device;
    vk::VulkanRhiDevice secondDevice;
    static constexpr char wgsl[] = "@compute @workgroup_size(1) fn main() {}";
    static constexpr auto wgslDescriptor = rhi::ShaderModuleDesc::FromWgsl(wgsl, sizeof(wgsl) - 1);
    static_assert(wgslDescriptor.language == rhi::ShaderSourceLanguage::Wgsl);
    static_assert(wgslDescriptor.byteSize == sizeof(wgsl) - 1);
    assert(wgslDescriptor.code == wgsl);
    assert(!device.CreateShaderModule(wgslDescriptor).IsValid());
    assert(device.GetDeviceId() != rhi::InvalidDeviceId);
    assert(secondDevice.GetDeviceId() != rhi::InvalidDeviceId);
    assert(device.GetDeviceId() != secondDevice.GetDeviceId());
    assert(!device.CreateGraphicsPipeline({}).IsValid());
    assert(!device.CreateComputePipeline({}).IsValid());

    const auto oldLifetime = device.GetLifetime();
    std::atomic_bool resetStarted{false};
    std::thread resetThread;
    {
        std::shared_lock lifetimeRead(oldLifetime->gate);
        resetThread = std::thread([&] {
            resetStarted.store(true, std::memory_order_release);
            device.Reset();
        });
        while (!resetStarted.load(std::memory_order_acquire))
            std::this_thread::yield();
        // Reset has announced itself but cannot pass the shared lease yet.
        assert(oldLifetime->alive.load(std::memory_order_acquire));
    }
    resetThread.join();
    assert(!oldLifetime->alive.load(std::memory_order_acquire));
    assert(device.GetLifetime() != oldLifetime);
    assert(device.GetLifetime()->alive.load(std::memory_order_acquire));

    rhi::TextureDesc nullTextureDesc;
    nullTextureDesc.format = rhi::PixelFormat::RGBA8UNorm;
    assert(!device.CreateTexture(nullTextureDesc).IsValid());

    rhi::TextureDesc depthTextureDesc;
    depthTextureDesc.format = rhi::PixelFormat::D32SFloat;
    depthTextureDesc.usage = rhi::TextureUsageFlags::Sampled;
    assert(!vk::VulkanRhiDevice::IsValidTextureDesc(depthTextureDesc));
    depthTextureDesc.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::DepthStencilAttachment;
    assert(vk::VulkanRhiDevice::IsValidTextureDesc(depthTextureDesc));
    depthTextureDesc.usage = rhi::TextureUsageFlags::ColorAttachment | rhi::TextureUsageFlags::DepthStencilAttachment;
    assert(!vk::VulkanRhiDevice::IsValidTextureDesc(depthTextureDesc));

    rhi::TextureDesc colorTextureDesc;
    colorTextureDesc.format = rhi::PixelFormat::RGBA8UNorm;
    colorTextureDesc.usage = rhi::TextureUsageFlags::ColorAttachment;
    assert(vk::VulkanRhiDevice::IsValidTextureDesc(colorTextureDesc));
    colorTextureDesc.usage = rhi::TextureUsageFlags::ColorAttachment | rhi::TextureUsageFlags::DepthStencilAttachment;
    assert(!vk::VulkanRhiDevice::IsValidTextureDesc(colorTextureDesc));

    assert(!device.CreateTextureView({}).IsValid());
    assert(!device.CreateSampler({}).IsValid());

    const VkImage nativeTexture = FakeHandle<VkImage>(0x91);
    const auto texture = device.RegisterTexture(nativeTexture);
    assert(texture.IsValid());
    assert(texture.Device() == device.GetDeviceId());
    assert(device.Resolve(texture) == nativeTexture);
    assert(secondDevice.Resolve(texture) == VK_NULL_HANDLE);
    secondDevice.Release(texture);
    assert(device.Resolve(texture) == nativeTexture);
    device.Release(texture);
    assert(device.Resolve(texture) == VK_NULL_HANDLE);

    const VkSampler nativeSampler = FakeHandle<VkSampler>(0x92);
    const auto sampler = device.RegisterSampler(nativeSampler);
    assert(sampler.IsValid());
    assert(device.Resolve(sampler) == nativeSampler);
    device.Release(sampler);
    assert(device.Resolve(sampler) == VK_NULL_HANDLE);

    const VkImageView firstNative = FakeHandle<VkImageView>(0x101);
    const auto first = device.RegisterTextureView(firstNative);
    assert(first.IsValid());
    assert(device.Resolve(first) == firstNative);

    device.Release(first);
    assert(device.Resolve(first) == VK_NULL_HANDLE);

    const VkImageView secondNative = FakeHandle<VkImageView>(0x202);
    const auto second = device.RegisterTextureView(secondNative);
    assert(second.IsValid());
    assert(second.index == first.index);
    assert(second.generation != first.generation);
    assert(device.Resolve(second) == secondNative);

    device.Release(first);
    assert(device.Resolve(second) == secondNative);

    device.Reset();
    assert(device.Resolve(second) == VK_NULL_HANDLE);

    const VkImageView thirdNative = FakeHandle<VkImageView>(0x303);
    const auto third = device.RegisterTextureView(thirdNative);
    assert(third.index == second.index);
    assert(third.generation != second.generation);
    assert(device.Resolve(third) == thirdNative);

    const VkBuffer nativeBuffer = FakeHandle<VkBuffer>(0x404);
    const auto buffer = device.RegisterBuffer(nativeBuffer);
    assert(buffer.IsValid());
    assert(device.Resolve(buffer) == nativeBuffer);
    device.Release(buffer);
    assert(device.Resolve(buffer) == VK_NULL_HANDLE);

    const VkPipeline nativeCompute = FakeHandle<VkPipeline>(0x505);
    const VkPipelineLayout nativeLayout = FakeHandle<VkPipelineLayout>(0x606);
    const auto compute = device.RegisterComputePipeline(nativeCompute, nativeLayout);
    assert(compute.IsValid());
    device.Release(compute);

    const auto replacementCompute = device.RegisterComputePipeline(nativeCompute, nativeLayout);
    assert(replacementCompute.index == compute.index);
    assert(replacementCompute.generation != compute.generation);

    vk::VulkanCapabilityProbeData coreProbe;
    coreProbe.apiVersion = VK_API_VERSION_1_3;
    coreProbe.properties.apiVersion = VK_API_VERSION_1_3;
    EnableCompleteBindless(coreProbe.vulkan12Features);
    coreProbe.vulkan12Features.timelineSemaphore = VK_TRUE;
    coreProbe.vulkan13Features.dynamicRendering = VK_TRUE;
    coreProbe.vulkan13Features.synchronization2 = VK_TRUE;
    const auto coreSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(coreProbe);
    assert(coreSnapshot.supported.bindless.IsSupported());
    assert(coreSnapshot.supported.timelineSemaphore.supported);
    assert(coreSnapshot.supported.dynamicRendering.supported);
    assert(coreSnapshot.supported.synchronization2.supported);
    assert(coreSnapshot.supported.submit2.supported);
    assert(!coreSnapshot.supported.dynamicRendering.enabled);
    assert(coreSnapshot.properties.apiVersion == VK_API_VERSION_1_3);

    vk::DeviceCapabilityRequest allModern;
    allModern.descriptorIndexing = true;
    allModern.timelineSemaphore = true;
    allModern.dynamicRendering = true;
    allModern.synchronization2 = true;
    allModern.submit2 = true;
    vk::VulkanDeviceFeatureChain coreChain(coreSnapshot);
    assert(coreChain.Enable(allModern));
    assert(coreChain.GetEnabledState().bindless.IsEnabled());
    assert(coreChain.GetEnabledState().timelineSemaphore.IsEnabled());
    assert(coreChain.GetEnabledState().dynamicRendering.IsEnabled());
    assert(coreChain.GetEnabledState().synchronization2.IsEnabled());
    assert(coreChain.GetEnabledState().submit2.IsEnabled());
    assert(vk::CheckDeviceCapabilities(coreChain.GetEnabledState(), allModern).IsSupported());
    assert(HasFeatureNode(coreChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES));
    assert(HasFeatureNode(coreChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES));

    vk::VulkanCapabilityProbeData khrProbe;
    khrProbe.apiVersion = VK_API_VERSION_1_1;
    khrProbe.descriptorIndexingExtension = true;
    khrProbe.timelineSemaphoreExtension = true;
    khrProbe.dynamicRenderingExtension = true;
    khrProbe.synchronization2Extension = true;
    EnableCompleteBindless(khrProbe.descriptorIndexingFeaturesEXT);
    khrProbe.timelineSemaphoreFeaturesKHR.timelineSemaphore = VK_TRUE;
    khrProbe.dynamicRenderingFeaturesKHR.dynamicRendering = VK_TRUE;
    khrProbe.synchronization2FeaturesKHR.synchronization2 = VK_TRUE;
    const auto khrSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(khrProbe);
    assert(khrSnapshot.supported.bindless.IsSupported());
    assert(khrSnapshot.supported.timelineSemaphore.supported);
    assert(khrSnapshot.supported.dynamicRendering.supported);
    assert(khrSnapshot.supported.synchronization2.supported);
    vk::VulkanDeviceFeatureChain khrChain(khrSnapshot);
    assert(vk::CheckDeviceCapabilities(khrChain.GetEnabledState(), allModern).code ==
           vk::DeviceCapabilityDiagnosticCode::NotEnabled);
    assert(khrChain.Enable(allModern));
    assert(HasFeatureNode(khrChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES_EXT));
    assert(HasFeatureNode(khrChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR));
    assert(HasFeatureNode(khrChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR));
    assert(HasFeatureNode(khrChain.GetFeatures2(), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR));
    assert(vk::CheckDeviceCapabilities(khrChain.GetEnabledState(), allModern).IsSupported());

    vk::VulkanCapabilityProbeData incompleteExtProbe;
    incompleteExtProbe.apiVersion = VK_API_VERSION_1_1;
    incompleteExtProbe.descriptorIndexingExtension = true;
    incompleteExtProbe.descriptorIndexingFeaturesEXT.runtimeDescriptorArray = VK_TRUE;
    incompleteExtProbe.descriptorIndexingFeaturesEXT.descriptorBindingPartiallyBound = VK_TRUE;
    incompleteExtProbe.descriptorIndexingFeaturesEXT.descriptorBindingVariableDescriptorCount = VK_TRUE;
    const auto incompleteExtSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(incompleteExtProbe);
    assert(!incompleteExtSnapshot.supported.bindless.IsSupported());
    vk::VulkanDeviceFeatureChain incompleteExtChain(incompleteExtSnapshot);
    vk::DeviceCapabilityRequest incompleteExtRequest;
    incompleteExtRequest.descriptorIndexing = true;
    assert(!incompleteExtChain.Enable(incompleteExtRequest));
    assert(incompleteExtChain.GetFeatures2().pNext == nullptr);

    vk::VulkanCapabilityProbeData incompleteProbe;
    incompleteProbe.apiVersion = VK_API_VERSION_1_3;
    incompleteProbe.vulkan12Features.descriptorIndexing = VK_TRUE;
    const auto incompleteSnapshot = vk::VulkanCapabilitySnapshot::FromProbe(incompleteProbe);
    vk::VulkanDeviceFeatureChain incompleteChain(incompleteSnapshot);
    vk::DeviceCapabilityRequest bindlessOnly;
    bindlessOnly.descriptorIndexing = true;
    assert(!incompleteChain.Enable(bindlessOnly));
    assert(incompleteChain.GetFailure().code == vk::DeviceCapabilityDiagnosticCode::IncompleteDescriptorIndexing);
    assert(incompleteChain.GetFeatures2().pNext == nullptr);
    assert(!incompleteChain.GetEnabledState().bindless.IsEnabled());
    rhi_identity_test::SlotExhaustion(false);
    rhi_identity_test::SlotExhaustion(true);
    // Last: this intentionally exhausts the process-wide device namespace.
    rhi_identity_test::DeviceExhaustion();
    return 0;
}
