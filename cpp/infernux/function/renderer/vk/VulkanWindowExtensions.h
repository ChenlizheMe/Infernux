#pragma once

#include <core/log/InxLog.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <vulkan/vulkan.h>

#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace infernux::vk
{

/// Validate the instance extensions returned by SDL against the selected
/// native video backend before Vulkan instance creation. SDL is the source of
/// truth for backend selection; unknown or custom backends keep their own
/// errors so future SDL drivers are not blocked.
inline bool ValidateVulkanWindowExtensions(std::string_view videoDriver,
                                           const std::vector<std::string_view> &extensions) noexcept
{
    const auto has = [&extensions](std::string_view name) {
        for (const auto extension : extensions) {
            if (extension == name)
                return true;
        }
        return false;
    };

    if (videoDriver.empty())
        return true;

    const bool knownBackend = videoDriver == "wayland" || videoDriver == "x11" || videoDriver == "windows" ||
                              videoDriver == "android" || videoDriver == "cocoa" || videoDriver == "kmsdrm";
    if (!knownBackend)
        return true;

    if (!has("VK_KHR_surface"))
        return false;

    if (videoDriver == "wayland")
        return has("VK_KHR_wayland_surface");
    if (videoDriver == "x11")
        return has("VK_KHR_xlib_surface") || has("VK_KHR_xcb_surface");
    if (videoDriver == "windows")
        return has("VK_KHR_win32_surface");
    if (videoDriver == "android")
        return has("VK_KHR_android_surface");
    if (videoDriver == "cocoa")
        return has("VK_EXT_metal_surface");
    if (videoDriver == "kmsdrm")
        return has("VK_KHR_display");

    return false;
}

/// Freeze the complete native-surface extension set before VkInstance
/// creation. SDL's X11 surface implementation may select Xlib or XCB when it
/// materializes the window surface, so an X11 instance must enable every
/// supported X11 surface extension reported by the active Vulkan loader.
inline std::vector<std::string_view> ResolveVulkanWindowExtensions(std::string_view videoDriver,
                                                                   const std::vector<std::string_view> &requested,
                                                                   const std::vector<std::string_view> &available)
{
    std::vector<std::string_view> result;
    result.reserve(requested.size() + 2);
    const auto appendUnique = [&result](std::string_view extension) {
        for (const auto existing : result) {
            if (existing == extension)
                return;
        }
        result.push_back(extension);
    };
    for (const auto extension : requested)
        appendUnique(extension);

    if (videoDriver == "x11") {
        for (const auto extension : available) {
            if (extension == "VK_KHR_xlib_surface" || extension == "VK_KHR_xcb_surface")
                appendUnique(extension);
        }
    }
    return result;
}

/// Collect the Vulkan instance extensions required by the window's SDL video
/// backend. Returns an empty list when the platform contract cannot be
/// satisfied; the caller reports the backend-specific failure.
inline std::vector<std::string> GetVulkanWindowInstanceExtensions()
{
    const char *requestedDriver = std::getenv("SDL_VIDEODRIVER");
    const char *selectedDriver = SDL_GetCurrentVideoDriver();
    const std::string_view videoDriver = selectedDriver ? selectedDriver : "";
    INXLOG_INFO("Vulkan window extensions: SDL_VIDEODRIVER=", requestedDriver ? requestedDriver : "<default>",
                ", selected backend=", videoDriver.empty() ? "<none>" : videoDriver);

    unsigned int extensionCount = 0;
    const char *const *extensions = SDL_Vulkan_GetInstanceExtensions(&extensionCount);
    if (!extensions)
        return {};

    std::vector<std::string_view> requested;
    requested.reserve(extensionCount);
    for (unsigned int index = 0; index < extensionCount; ++index) {
        const char *extension = extensions[index];
        if (!extension || *extension == '\0')
            return {};
        requested.emplace_back(extension);
    }

    std::vector<VkExtensionProperties> availableProperties;
    if (videoDriver == "x11") {
        const auto getInstanceProcAddr =
            reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
        const auto enumerateExtensions =
            getInstanceProcAddr ? reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
                                      getInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"))
                                : nullptr;
        uint32_t availableCount = 0;
        if (!enumerateExtensions || enumerateExtensions(nullptr, &availableCount, nullptr) != VK_SUCCESS)
            return {};
        availableProperties.resize(availableCount);
        if (enumerateExtensions(nullptr, &availableCount, availableProperties.data()) != VK_SUCCESS)
            return {};
    }
    std::vector<std::string_view> available;
    available.reserve(availableProperties.size());
    for (const auto &property : availableProperties)
        available.emplace_back(property.extensionName);

    const auto resolved = ResolveVulkanWindowExtensions(videoDriver, requested, available);
    if (!ValidateVulkanWindowExtensions(videoDriver, resolved)) {
        INXLOG_ERROR("SDL/Vulkan window backend contract rejected: backend=", videoDriver,
                     " does not provide the required native surface extensions");
        return {};
    }

    std::vector<std::string> names;
    names.reserve(resolved.size());
    for (const auto extension : resolved) {
        names.emplace_back(extension);
        INXLOG_DEBUG("  Enabled Vulkan instance extension: ", extension);
    }
    INXLOG_INFO("SDL/Vulkan window backend contract accepted: backend=", videoDriver,
                ", extensions=", names.size());
    return names;
}

} // namespace infernux::vk
