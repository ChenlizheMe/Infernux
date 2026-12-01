#pragma once

#include <function/renderer/gui/ImGuiTextureAllocationLease.h>
#include <cstdint>
#include <vulkan/vulkan.h>

// Existing maintained backend extension, also used by atlas destruction.
void ImGui_ImplVulkan_SetTextureLinearColor(VkDescriptorSet descriptorSet, bool linearColor);
void ImGui_ImplVulkan_SetTextureRetirement(ImGuiTextureAllocationLease::Retire retire);
// The adapter records/submits on the existing graphics owner before frame
// recording. It must retain resources until that accepted upload completes.
using ImGuiVulkanTextureUpload = std::function<void(
    const std::function<void(void *)> &record, std::shared_ptr<void> resources, uint64_t bytes)>;
void ImGui_ImplVulkan_SetTextureUpload(ImGuiVulkanTextureUpload upload);
std::shared_ptr<ImGuiTextureAllocationLease> ImGui_ImplVulkan_AcquireAtlasAllocation(VkDescriptorSet descriptor);
// Called after the engine has stopped recording views and drained the device,
// before the backend's pools/device objects are destroyed.
void ImGui_ImplVulkan_ReleaseAtlasAllocations();
