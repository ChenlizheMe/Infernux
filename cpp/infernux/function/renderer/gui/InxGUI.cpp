#include "InxGUI.h"
#include "../ProfileConfig.h"
#include "BuiltinUIProgram.h"
#include "EditorWindowBounds.h"
#include "EditorWindowPresentation.h"
#include "GuiPresentationGeometry.h"
#include "ImGuiVulkanExtensions.h"
#include "InxGUIContext.h"
#include "InxGUISemantics.h"
#include "InxTextLayout.h"
#include <function/editor/EditorShortcutInput.h>
#include <function/editor/EditorSurfacePattern.h>
#include <function/editor/EditorTheme.h>
#include <function/editor/EditorThemeDrawing.h>
#include <function/editor/EditorThemeRegistry.h>
#include <function/renderer/TextureUploadBuilder.h>
#include <function/renderer/vk/DescriptorBindTrace.h>
#include <function/renderer/vk/RhiVulkanTypes.h>
#include <function/renderer/vk/VkRenderUtils.h>
#include <function/renderer/vk/VkResourceManager.h>
#include <function/resources/InxFileLoader/InxTextureLoader.hpp>
#include <function/resources/InxTexture/TextureDecoder.h>
#include <platform/filesystem/InxPath.h>

#include <SDL3/SDL.h>
#include <algorithm>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>
#include <chrono>
#include <cmath>
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#include <cstring>
#include <imgui.h>
#include <imgui_internal.h>
#include <limits>
#include <memory>
#include <platform/input/InputManager.h>
#include <platform/window/EditorDisplayScale.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernux
{
namespace
{

struct EditorDpiState
{
    ImGuiStyle baseStyle;
    std::string uiFontPath;
    std::string uiCjkFontPath;
    std::string monoFontPath;
    float fontSize = 16.0f;
};

EditorDpiState &GetEditorDpiState()
{
    static EditorDpiState state;
    return state;
}

float RequireDisplayScale(SDL_Window *window)
{
    return ResolveEditorDisplayScale(SDL_GetWindowDisplayScale(window), SDL_GetWindowPixelDensity(window));
}

class ImGuiBuildFrameGuard
{
  public:
    ImGuiBuildFrameGuard() = default;
    ImGuiBuildFrameGuard(const ImGuiBuildFrameGuard &) = delete;
    ImGuiBuildFrameGuard &operator=(const ImGuiBuildFrameGuard &) = delete;

    ~ImGuiBuildFrameGuard()
    {
        if (!m_active)
            return;

        InxGUISemantics::AbortFrame();
        ImGuiContext *context = ImGui::GetCurrentContext();
        if (context != nullptr && context->WithinFrameScope)
            ImGui::EndFrame();
    }

    void Complete()
    {
        InxGUISemantics::EndFrame();
        m_active = false;
    }

  private:
    bool m_active = true;
};

} // namespace

InxGUI::InxGUI(InxVkCoreModular *vkCore) : m_vkCore_ptr(vkCore)
{
}

InxGUI::~InxGUI()
{
    Shutdown();

    textlayout::ClearFontCache();
    textlayout::SetDefaultFont(nullptr);
    InxGUIContext::s_monoFont = nullptr;
    ImGui::DestroyContext(m_imguiContext_ptr);
    m_imguiContext_ptr = nullptr;
}

void InxGUI::Init(SDL_Window *window)
{
    m_window_ptr = window;
    GetEditorDpiState() = {};

    // Authored UI units -> SDL window units. The SDL backend owns the separate
    // window -> framebuffer conversion, for both drawing and font rasterization.
    m_dpiScale = RequireDisplayScale(window);
    InxGUIContext::s_dpiScale = m_dpiScale;
    INXLOG_DEBUG("Display scale: ", m_dpiScale);

    IMGUI_CHECKVERSION();
    m_imguiContext_ptr = ImGui::CreateContext();
    m_guiContext = std::make_unique<InxGUIContext>();
    m_guiContext->resolveEditorIcon = [this](const std::string &name) { return GetEditorIconId(name); };
    m_guiContext->SetSurfaceRenderer([this] { DrawThemeSurface(); });
    ImGui::SetCurrentContext(m_imguiContext_ptr);
    m_imguiContext_ptr->ErrorCallback = [](ImGuiContext *context, void *, const char *message) {
        static thread_local bool handlingError = false;
        if (handlingError)
            return;
        handlingError = true;
        const char *windowName =
            context != nullptr && context->CurrentWindow != nullptr ? context->CurrentWindow->Name : "<no window>";
        INXLOG_ERROR("[ImGui] [Window: ", windowName, "] ", message ? message : "unknown recoverable error");
        handlingError = false;
    };
    ImGui::StyleColorsDark();

    // =========================================================================
    // Notion-style dark theme — matches launcher palette (style.py)
    // bg_base=#191919  bg_surface=#202020  bg_hover=#2a2a2a
    // bg_selected=#333333  border=#2f2f2f  text=#cfcfcf
    // text_secondary=#707070  text_muted=#555555  accent=white
    //
    // NOTE: Swapchain is VK_FORMAT_B8G8R8A8_UNORM — no hardware sRGB
    // encoding. ImGui colours are already in display (sRGB) space and
    // written directly to the framebuffer.
    // =========================================================================
    {
        ImGuiStyle &style = ImGui::GetStyle();
        // Editor palette is composed from the active theme (single source of
        // truth: EditorThemeRegistry / EditorThemeTable.inl). This themes every
        // built-in widget at once — C++ AND Python panels — and is what theme
        // switching re-applies. See EditorThemeRegistry::ApplyImGuiColors().
        EditorThemeRegistry::ApplyImGuiColors();

        // =====================================================================
        // Style dimensions — Notion-style clean, modern spacing
        // =====================================================================
        EditorThemeRegistry::ConfigureImGuiDimensions(style);
        GetEditorDpiState().baseStyle = style;

        // Scale all style dimensions for high-DPI displays
        if (std::abs(m_dpiScale - 1.0f) >= 0.01f) {
            style.ScaleAllSizes(m_dpiScale);
        }
    }

    ImGuiIO &io = ImGui::GetIO();
    // Python panel callbacks may throw through an unfinished ImGui window.
    // Recover the stack and report through the engine console without opening
    // ImGui's own error tooltip, which can recursively fail on the same stack.
    io.ConfigErrorRecovery = true;
    io.ConfigErrorRecoveryEnableAssert = false;
    io.ConfigErrorRecoveryEnableDebugLog = false;
    io.ConfigErrorRecoveryEnableTooltip = false;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable; // Enable Docking
    // io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable; // Enable Multi-Viewport (optional, can cause issues)

    // Docking configuration
    io.ConfigDockingWithShift = false;    // Dock without holding shift
    io.ConfigDockingAlwaysTabBar = true;  // Always show tab bar for docked windows
    io.ConfigDragClickToInputText = true; // Single click-release on DragFloat → text input
    // Graph nodes and other canvas tools use draw-list hit testing rather than
    // native ImGui items. Restrict floating-window movement to the title bar
    // so those content gestures cannot also move their parent window.
    io.ConfigWindowsMoveFromTitleBarOnly = true;

    ImGui_ImplSDL3_InitForVulkan(window);

    VkDevice device = m_vkCore_ptr->GetDevice();
    const auto &deviceContext = m_vkCore_ptr->GetDeviceContext();
    if (!deviceContext.GetRhiDevice().GetVulkanFeatures().dynamicRendering.IsEnabled() ||
        !rhi::ResolveDynamicRenderingCommands(device).IsValid()) {
        throw std::runtime_error("ImGui requires Vulkan Dynamic Rendering");
    }
    m_descriptorPool_vk = m_vkCore_ptr->GetDeviceContext().GetRhiDevice().GetDescriptorManager().AcquireExternalPool(
        vk::DescriptorArena::ImGuiExternal);
    if (m_descriptorPool_vk == VK_NULL_HANDLE) {
        INXLOG_FATAL("Failed to create descriptor pool for ImGui.");
        return;
    }

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.ApiVersion = deviceContext.GetInstanceApiVersion();
    initInfo.Instance = m_vkCore_ptr->GetInstance();
    initInfo.PhysicalDevice = m_vkCore_ptr->GetPhysicalDevice();
    initInfo.Device = device;
    initInfo.QueueFamily = m_vkCore_ptr->GetDeviceContext().GetQueueIndices().graphicsFamily.value();
    initInfo.Queue = m_vkCore_ptr->GetGraphicsQueue();
    initInfo.DescriptorPool = m_descriptorPool_vk;
    initInfo.MinImageCount = m_vkCore_ptr->GetSwapchainImageCount();
    initInfo.ImageCount = m_vkCore_ptr->GetSwapchainImageCount();
    initInfo.Allocator = nullptr;
    initInfo.CheckVkResultFn = nullptr;

    const auto ui = LoadBuiltinUIProgram(BuiltinUIProgram::Host);
    for (const auto &entry : ui.entries) {
        const auto vertex = entry.stage == rhi::ShaderStage::Vertex;
        auto &words = m_shaderBytecode[vertex ? 0 : 1];
        words.resize(entry.code.size() / sizeof(uint32_t));
        std::memcpy(words.data(), entry.code.data(), entry.code.size());
        auto &module = vertex ? initInfo.CustomShaderVertCreateInfo : initInfo.CustomShaderFragCreateInfo;
        module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module.codeSize = entry.code.size();
        module.pCode = words.data();
    }

    initInfo.PipelineInfoMain.Subpass = 0;
    initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

    VkFormat guiColorFormat = m_vkCore_ptr->GetSwapchainFormat();
    initInfo.UseDynamicRendering = true;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &guiColorFormat;

    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        INXLOG_FATAL("Failed to initialize ImGui Vulkan implementation.");
        return;
    }

    ImGui_ImplVulkan_SetTextureRetirement(
        [this](std::function<void()> destroy) { m_vkCore_ptr->GetRetirementQueue().Retire(std::move(destroy)); });

    // Font texture is now created automatically by the backend

    // Initialize resource preview manager
    m_resourcePreviewManager.SetGUI(this);
}

void InxGUI::SetEditorIconsDirectory(const std::string &path)
{
    m_editorIconsDirectory = path;
}

uint64_t InxGUI::GetEditorIconId(const std::string &name)
{
    auto it = m_editorIconTextures.find(name);
    if (it == m_editorIconTextures.end()) {
        const std::string path = JoinPath({m_editorIconsDirectory, name + ".png"});
        auto image = InxTextureLoader::LoadFromFile(path);
        if (!image.IsValid())
            throw std::runtime_error("Cannot load editor icon: " + path);
        const std::string texture = "__editor_icon__" + name;
        SubmitTextureForImGui(texture, image.pixels.data(), image.pixels.size(), image.width, image.height,
                              VK_FILTER_LINEAR, true);
        it = m_editorIconTextures.emplace(name, texture).first;
    }
    return GetImGuiTextureId(it->second);
}

void InxGUI::DrawThemeSurface()
{
    if (m_playerMode)
        return;
    const auto &appearance = theme_drawing::ActiveStyles().panel;
    const float grain = EditorThemeRegistry::Float("SURFACE_GRAIN_OPACITY");
    const float hex = EditorThemeRegistry::Float("SURFACE_HEX_OPACITY");
    const float pattern = EditorThemeRegistry::Float("SURFACE_PATTERN_OPACITY");
    const int patternKind = static_cast<int>(EditorThemeRegistry::Float("SURFACE_PATTERN_KIND"));
    if (grain <= 0.0f && hex <= 0.0f && pattern <= 0.0f && !appearance.HasFill() && !appearance.HasBorder())
        return;
    ImGuiWindow *window = ImGui::GetCurrentWindow();
    if (window->Flags & ImGuiWindowFlags_NoBackground)
        return;
    if ((window->Flags & ImGuiWindowFlags_ChildWindow) && ImGui::GetStyleColorVec4(ImGuiCol_ChildBg).w <= 0.0f)
        return;

    // Only top-level windows and explicitly bordered child panes get their
    // own chrome; transparent layout children do not stack extra frames.
    const bool framed =
        !(window->Flags & ImGuiWindowFlags_ChildWindow) || (window->ChildFlags & ImGuiChildFlags_Borders);
    auto *draw = ImGui::GetWindowDrawList();
    const auto bounds = window->InnerClipRect;
    draw->PushClipRect(bounds.Min, bounds.Max, true);
    if (framed)
        theme_drawing::Fill(draw, bounds, appearance, m_dpiScale);

    // Each procedural mask is published once and reused as a tinted texture.
    // Drawing underneath the content keeps text, images and hit targets intact.
    const auto tileSurface = [&](const char *key, const char *tintToken, float opacity, ImVec2 tile) {
        const uint64_t texture = GetImGuiTextureId(key);
        if (texture == 0)
            return; // Publication uses the existing async upload/frame request.
        auto tint = EditorThemeRegistry::Color(tintToken);
        tint.w *= opacity;
        const ImU32 color = theme_drawing::Color(tint);
        const float left = window->Pos.x + std::floor((bounds.Min.x - window->Pos.x) / tile.x) * tile.x;
        const float top = window->Pos.y + std::floor((bounds.Min.y - window->Pos.y) / tile.y) * tile.y;
        for (float y = top; y < bounds.Max.y; y += tile.y)
            for (float x = left; x < bounds.Max.x; x += tile.x)
                draw->AddImage(static_cast<ImTextureID>(texture), ImVec2(x, y), ImVec2(x + tile.x, y + tile.y),
                               ImVec2(0, 0), ImVec2(1, 1), color);
    };
    if (grain > 0.0f && m_surfaceGrainUpload == 0) {
        constexpr int size = 128;
        std::vector<unsigned char> pixels(size * size * 4, 255);
        const auto noise = [](uint32_t value) {
            value ^= value >> 16;
            value *= 0x7feb352dU;
            value ^= value >> 15;
            value *= 0x846ca68bU;
            return static_cast<float>((value ^ (value >> 16)) & 65535U) / 65535.0f;
        };
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float cloud = std::sin(x * 0.049087385f) * std::sin(y * 0.09817477f);
                const float fiber = noise(y * 31U) > 0.86f ? noise(x / 7U + y * 71U) * 0.30f : 0.0f;
                const float density = 0.08f + noise(x + y * size) * 0.40f + cloud * 0.07f + fiber;
                pixels[(y * size + x) * 4 + 3] = static_cast<unsigned char>(density * 255.0f);
            }
        }
        m_surfaceGrainUpload = SubmitTextureForImGui("EditorTheme/SurfaceGrain", pixels.data(), pixels.size(), size,
                                                     size, VK_FILTER_LINEAR, true);
    }
    if (grain > 0.0f) {
        const float tile = 256.0f * EditorThemeRegistry::Float("SURFACE_GRAIN_SCALE") * m_dpiScale;
        tileSurface("EditorTheme/SurfaceGrain", "SURFACE_GRAIN_TINT", grain, ImVec2(tile, tile));
    }
    if (hex > 0.0f && m_surfaceHexUpload == 0) {
        constexpr int width = 256, height = 224;
        std::vector<unsigned char> pixels(width * height * 4, 255);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float distance = std::numeric_limits<float>::max();
                float edge = 0.0f;
                const int row = static_cast<int>(std::round(y / 56.0f));
                for (int r = row - 1; r <= row + 1; ++r) {
                    const float shift = (r % 2 != 0) ? 32.0f : 0.0f;
                    const float centerX = std::round((x - shift) / 64.0f) * 64.0f + shift;
                    const float dx = std::abs(x - centerX), dy = std::abs(y - r * 56.0f);
                    if (dx * dx + dy * dy < distance) {
                        distance = dx * dx + dy * dy;
                        edge = std::max(dx / 32.0f, (dy + dx * (7.0f / 12.0f)) / (112.0f / 3.0f));
                    }
                }
                const float line = std::clamp(1.0f - std::abs(edge - 1.0f) * 24.0f, 0.0f, 1.0f);
                pixels[(y * width + x) * 4 + 3] = static_cast<unsigned char>(line * 255.0f);
            }
        }
        m_surfaceHexUpload = SubmitTextureForImGui("EditorTheme/SurfaceHex", pixels.data(), pixels.size(), width,
                                                   height, VK_FILTER_LINEAR, true);
    }
    if (hex > 0.0f) {
        const float scale = EditorThemeRegistry::Float("SURFACE_HEX_SCALE") * m_dpiScale;
        tileSurface("EditorTheme/SurfaceHex", "SURFACE_HEX_TINT", hex, ImVec2(256.0f * scale, 224.0f * scale));
    }
    if (pattern > 0.0f && patternKind != 0) {
        const std::string key = "EditorTheme/SurfacePattern/" + std::to_string(patternKind);
        if (m_surfacePatternUploads[patternKind] == 0) {
            const auto pixels = theme_drawing::BuildSurfacePattern(patternKind);
            m_surfacePatternUploads[patternKind] = SubmitTextureForImGui(
                key, pixels.data(), pixels.size(), theme_drawing::SurfacePatternSize, theme_drawing::SurfacePatternSize,
                patternKind == 3 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR, true);
        }
        const float tile =
            theme_drawing::SurfacePatternSize * EditorThemeRegistry::Float("SURFACE_PATTERN_SCALE") * m_dpiScale;
        tileSurface(key.c_str(), "SURFACE_PATTERN_TINT", pattern, ImVec2(tile, tile));
    }
    draw->PopClipRect();
    if (framed && appearance.HasBorder()) {
        const ImVec2 end(window->Pos.x + window->Size.x, window->Pos.y + window->Size.y);
        draw->PushClipRect(window->OuterRectClipped.Min, window->OuterRectClipped.Max, false);
        theme_drawing::Border(draw, ImRect(window->Pos, end), appearance, m_dpiScale);
        draw->PopClipRect();
    }
}

void InxGUI::SetGUIFonts(const std::string &uiFontPath, const std::string &uiCjkFontPath,
                         const std::string &monoFontPath, float fontSize)
{
    if (uiFontPath.empty() || uiCjkFontPath.empty() || fontSize <= 0.0f)
        throw std::invalid_argument("InxGUI::SetGUIFonts(): ui and ui CJK font paths and a positive size are required");
    if (monoFontPath.empty() && !m_playerMode)
        throw std::invalid_argument("InxGUI::SetGUIFonts(): the Editor requires a mono font path");
    if (ImGui::GetCurrentContext() == nullptr)
        throw std::logic_error("InxGUI::SetGUIFonts(): GUI is not initialized");

    EditorDpiState &dpiState = GetEditorDpiState();
    if (m_uiFont && dpiState.uiFontPath == uiFontPath && dpiState.uiCjkFontPath == uiCjkFontPath &&
        dpiState.monoFontPath == monoFontPath && dpiState.fontSize == fontSize)
        return;
    dpiState.uiFontPath = uiFontPath;
    dpiState.uiCjkFontPath = uiCjkFontPath;
    dpiState.monoFontPath = monoFontPath;
    dpiState.fontSize = fontSize;
    if (!ReloadGUIFont())
        throw std::runtime_error("InxGUI::SetGUIFonts(): engine fonts could not be loaded (ui='" + uiFontPath +
                                 "', cjk='" + uiCjkFontPath + "', mono='" + monoFontPath + "')");
}

void InxGUI::InvalidateFontAsset(const std::string &path)
{
    textlayout::InvalidateFontPath(path);
    RequestFrame();
}

bool InxGUI::ReloadGUIFont()
{
    EditorDpiState &dpiState = GetEditorDpiState();
    if (dpiState.uiFontPath.empty() || ImGui::GetCurrentContext() == nullptr)
        return false;

    ImGuiIO &io = ImGui::GetIO();
    textlayout::ClearFontCache();
    textlayout::SetDefaultFont(nullptr);
    InxGUIContext::s_monoFont = nullptr;
    m_uiFont = nullptr;
    io.Fonts->Clear();

    // Font size is in the same window units as layout and hit testing. ImGui
    // 1.92's renderer separately rasterizes at the viewport framebuffer density.
    float scaledSize = dpiState.fontSize * m_dpiScale;
    INXLOG_DEBUG("Loading fonts at ", scaledSize, "px (base ", dpiState.fontSize, " x scale ", m_dpiScale, ")");

    // The bundled face covers UI, numeric fields and gameplay text. A caller
    // can supply distinct custom faces without duplicating the default atlas.
    ImFont *uiFont = textlayout::LoadEngineFont(dpiState.uiFontPath, {dpiState.uiCjkFontPath}, scaledSize);
    ImFont *monoFont = uiFont;
    if (uiFont != nullptr && !dpiState.monoFontPath.empty() && dpiState.monoFontPath != dpiState.uiFontPath)
        monoFont = textlayout::LoadEngineFont(dpiState.monoFontPath, {}, scaledSize);
    if (uiFont == nullptr || monoFont == nullptr) {
        INXLOG_ERROR("InxGUI::ReloadGUIFont(): engine fonts failed to load; GUI text is unavailable");
        return false;
    }

    m_uiFont = uiFont;
    io.FontDefault = !m_playerMode && theme_drawing::ActiveStyles().monospace ? monoFont : uiFont;
    textlayout::SetDefaultFont(monoFont);
    InxGUIContext::s_monoFont = monoFont;

    // Clear() may restore the previous current font's size into FontSizeBase
    // (ImGui 1.92 UpdateCurrentFontSize). Publishing the new font alone then
    // leaves layout/text at that old size on a warm DPI or font-size change.
    ImGui::GetStyle().FontSizeBase = scaledSize;

    // Font texture is now created automatically by the backend
    // No need to manually call ImGui_ImplVulkan_CreateFontsTexture()
    return true;
}

void InxGUI::RefreshDisplayScale()
{
    if (m_window_ptr == nullptr || ImGui::GetCurrentContext() == nullptr)
        return;

    const float nextScale = RequireDisplayScale(m_window_ptr);
    if (std::abs(nextScale - m_dpiScale) < 0.01f)
        return;

    const float previousScale = m_dpiScale;
    m_dpiScale = nextScale;
    InxGUIContext::s_dpiScale = nextScale;

    ImGuiStyle &style = ImGui::GetStyle();
    ImVec4 activeColors[ImGuiCol_COUNT];
    std::copy_n(style.Colors, ImGuiCol_COUNT, activeColors);
    style = GetEditorDpiState().baseStyle;
    std::copy_n(activeColors, ImGuiCol_COUNT, style.Colors);
    style.ScaleAllSizes(nextScale);
    ReloadGUIFont();
    m_editorFrameScheduler.Request();
    INXLOG_DIAGNOSTIC("Display scale changed from ", previousScale, " to ", nextScale);
}

void InxGUI::SealTexturePublication(ImGuiTextureResource &resource)
{
    if (resource.publication)
        throw std::logic_error("GUI texture generation was already sealed");
    auto publication = std::make_shared<ScreenUITexturePublication>();
    publication->textureId = reinterpret_cast<uint64_t>(resource.descriptorSet);
    publication->generation = resource.uploadGeneration;
    publication->requiresDisplayEncoding = resource.requiresDisplayEncoding;
    resource.publicationRetiring = std::make_shared<bool>(false);
    auto &descriptors = m_vkCore_ptr->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
    auto retire = [this](std::function<void()> destroy) {
        m_vkCore_ptr->GetRetirementQueue().Retire(std::move(destroy));
    };
    auto destroy = [texture = resource.texture, view = resource.externalView, descriptor = resource.descriptorSet,
                    bytes = resource.residentBytes, retiring = resource.publicationRetiring,
                    residency = m_textureResidency, &descriptors] {
        descriptors.SetExternalUploadSource(descriptor, {});
        ImGui_ImplVulkan_RemoveTexture(descriptor);
        residency->heldBytes -= bytes;
        if (*retiring)
            residency->retiringBytes -= bytes;
    };
    publication->allocation = std::make_shared<ImGuiTextureAllocationLease>(std::move(retire), std::move(destroy));
    m_textureAllocationLeases.erase(std::remove_if(m_textureAllocationLeases.begin(), m_textureAllocationLeases.end(),
                                                   [](const auto &weak) { return weak.expired(); }),
                                    m_textureAllocationLeases.end());
    m_textureAllocationLeases.push_back(publication->allocation);
    resource.publication = std::move(publication);
}

void InxGUI::ReleaseTextureResource(ImGuiTextureResource &resource)
{
    if (resource.publication) {
        if (resource.residentBytes > m_textureResidency->heldBytes)
            throw std::logic_error("ImGui texture residency byte counter underflow");
        m_textureResidency->retiringBytes += resource.residentBytes;
        *resource.publicationRetiring = true;
        // The resource's publication also belongs to retained UI packets.
        // Their final lease, not GUI table membership, retires this descriptor.
        resource = {};
        return;
    }
    if (resource.residentBytes > m_textureResidency->heldBytes)
        throw std::logic_error("ImGui texture residency byte counter underflow");
    m_textureResidency->retiringBytes += resource.residentBytes;

    // GUI frame age only guarantees that panels stopped publishing the old
    // TexID. It says nothing about completion of Vulkan command buffers which
    // already consumed that draw data. Keep the descriptor and its backing
    // texture alive until the exact GPU completion epoch has retired.
    ImGuiTextureResource retired = std::move(resource);
    resource = {};
    auto &descriptors = m_vkCore_ptr->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
    m_vkCore_ptr->RetireGpuResource(
        [retired = std::move(retired), residency = m_textureResidency, &descriptors]() mutable {
            descriptors.SetExternalUploadSource(retired.descriptorSet, {});
            if (retired.descriptorSet != VK_NULL_HANDLE && ImGui::GetCurrentContext() != nullptr &&
                ImGui::GetIO().BackendRendererUserData != nullptr)
                ImGui_ImplVulkan_RemoveTexture(retired.descriptorSet);
            residency->heldBytes -= retired.residentBytes;
            residency->retiringBytes -= retired.residentBytes;
            retired = {};
        });
}

void InxGUI::DeferTextureRelease(ImGuiTextureResource resource)
{
    constexpr uint64_t TextureReleaseGraceFrames = 8;
    if ((!resource.texture && !resource.externalView) || resource.descriptorSet == VK_NULL_HANDLE)
        throw std::logic_error("cannot defer an invalid ImGui texture resource");
    m_deferredTextureReleases.push_back(
        DeferredTextureRelease{std::move(resource), m_guiFrameCounter + TextureReleaseGraceFrames});
}

void InxGUI::RegisterTextureUploadWork(FrameWorkOwner &owner)
{
    FrameWorkSource source;
    source.interactive = true;
    source.observe = source.refresh = [this] {
        if (!m_pendingTextureUploads.empty()) {
            m_vkCore_ptr->GetResourceManager().PollGpuUploads();
            PublishCompletedTextureUploads();
        }
    };
    source.describe = [this, &owner] {
        FrameWorkFacts facts;
        facts.pending = facts.observe = !m_pendingTextureUploads.empty();
        const auto &resources = m_vkCore_ptr->GetResourceManager();
        const auto count = m_pendingTextureUploads.size();
        for (size_t offset = 0; offset < count; ++offset) {
            const auto index = (m_nextTextureUpload + offset) % count;
            const auto &pending = m_pendingTextureUploads[index];
            facts.gpuBusy |= pending.ticket->IsPending();
            if (pending.pixels &&
                (!facts.gpu.ready || (pending.pinned && !m_pendingTextureUploads[facts.gpu.token].pinned)) &&
                resources.CanAppendTextureUpload(
                    *pending.ticket, pending.ticket->GetResidentBytes() - pending.ticket->GetSubmittedBytes(), owner))
                facts.gpu = {index, 0, true, false};
        }
        return facts;
    };
    source.advance = [this, &owner](bool gpu, uint64_t index) {
        if (!gpu || index >= m_pendingTextureUploads.size())
            return false;
        bool progressed = false;
        const auto count = m_pendingTextureUploads.size();
        const bool pinned = m_pendingTextureUploads[index].pinned;
        for (size_t offset = 0; offset < count && owner.Remaining(true) > 0; ++offset) {
            const auto current = (index + offset) % count;
            auto &pending = m_pendingTextureUploads[current];
            if (pending.pinned != pinned || !pending.pixels || pending.ticket->IsPending())
                continue;
            try {
                if (!RetireStaleTextureUpload(pending) && !AppendTextureUpload(pending, owner))
                    continue;
            } catch (const std::exception &error) {
                FailTextureUpload(pending, error.what());
            }
            progressed = true;
            m_nextTextureUpload = current + 1;
        }
        return progressed;
    };
    m_textureUploadWorkSource = owner.AddSource(std::move(source));
    m_textureUploadOwner = &owner;
}

bool InxGUI::RetireStaleTextureUpload(PendingTextureUpload &pending)
{
    if (pending.retired)
        return true;
    const auto generation = m_textureUploadGenerations.find(pending.name);
    if (generation == m_textureUploadGenerations.end() || generation->second != pending.generation) {
        pending.retired = true;
        pending.ReleaseSource();
    } else if (pending.canPublish && !pending.canPublish()) {
        FailTextureUpload(pending, nullptr);
    }
    return pending.retired;
}

void InxGUI::FailTextureUpload(PendingTextureUpload &pending, const char *error)
{
    if (error)
        INXLOG_ERROR("ImGui texture upload failed for '", pending.name, "': ", error);
    auto &failed = m_failedTextureUploadVersions[pending.name];
    failed = (std::max)(failed, pending.generation);
    pending.retired = true;
    pending.ReleaseSource();
}

bool InxGUI::AppendTextureUpload(PendingTextureUpload &pending, FrameWorkOwner &owner)
{
    if (!pending.pixels || pending.ticket->IsPending())
        return false;
    const auto submitted = pending.ticket->GetSubmittedBytes();
    const auto remaining = pending.ticket->GetResidentBytes() - submitted;
    auto &resources = m_vkCore_ptr->GetResourceManager();
    if (!resources.TryAppendTextureUpload(pending.ticket, pending.pixels->bytes.data() + submitted, remaining, &owner))
        return false;
    if (!submitted) {
        ++m_submittedTextureUploadCount;
        if (pending.ticket->IsAsync())
            ++m_asyncTextureUploadCount;
    }
    if (pending.ticket->GetSubmittedBytes() == pending.ticket->GetResidentBytes())
        pending.ReleaseSource();
    RequestFrame();
    return true;
}

void InxGUI::PublishCompletedTextureUploads()
{
    // An external immutable image may be republished after its World output
    // retired. Its weak sample producer must not become a permanent GUI row.
    for (const auto &[name, resource] : m_textures_umap)
        if (resource.requiresPixelLease && resource.pixelLease.expired() &&
            std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name) ==
                m_pendingTextureRemovals.end())
            RemoveImGuiTexture(name);
    if (m_pendingTextureUploads.empty())
        return;
    auto &resourceManager = m_vkCore_ptr->GetResourceManager();
    size_t writeIndex = 0;
    for (size_t index = 0; index < m_pendingTextureUploads.size(); ++index) {
        auto &pending = m_pendingTextureUploads[index];
        // Do not expose an ImGui descriptor until the transfer queue has
        // actually finished writing the texture. Timeline publication is
        // sufficient for renderer submissions that carry the matching wait,
        // but editor draw data can outlive the frame where it was built. A
        // descriptor published at that earlier point can therefore display
        // incomplete preview contents until a later authoring refresh uploads
        // the same pixels again.
        bool complete = false;
        try {
            RetireStaleTextureUpload(pending);
            complete = !pending.pixels && !pending.ticket->IsPending() &&
                       (pending.retired || resourceManager.TryPublishTextureUpload(pending.ticket));
        } catch (const std::exception &error) {
            FailTextureUpload(pending, error.what());
            complete = !pending.ticket->IsPending();
        }
        if (!complete) {
            if (pending.ticket->IsPending())
                RequestFrame();
            if (writeIndex != index)
                m_pendingTextureUploads[writeIndex] = std::move(pending);
            ++writeIndex;
            continue;
        }

        if (pending.ticket->GetSubmittedBytes())
            ++m_completedTextureUploadCount;
        const uint64_t pendingBytes = pending.ticket->GetResidentBytes();
        if (pendingBytes > m_pendingTextureUploadBytes)
            throw std::logic_error("pending ImGui texture byte counter underflow");
        m_pendingTextureUploadBytes -= pendingBytes;
        if (pending.retired)
            continue;

        auto texture = pending.ticket->GetTexture();
        if (!texture) {
            m_failedTextureUploadVersions[pending.name] = pending.generation;
            continue;
        }
        auto &rhiDevice = m_vkCore_ptr->GetDeviceContext().GetRhiDevice();
        rhi::TextureDesc description;
        if (!rhiDevice.GetTextureDesc(texture->GetTexture(), description)) {
            m_failedTextureUploadVersions[pending.name] = pending.generation;
            continue;
        }
        const VkSampler sampler = rhiDevice.Resolve(texture->GetSampler());
        const VkImageView view = rhiDevice.Resolve(texture->GetView());
        const VkDescriptorSet descriptor =
            ImGui_ImplVulkan_AddTexture(sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        if (descriptor == VK_NULL_HANDLE) {
            INXLOG_ERROR("Failed to allocate ImGui texture descriptor for '", pending.name, "'");
            m_failedTextureUploadVersions[pending.name] = pending.generation;
            continue;
        }

        auto existing = m_textures_umap.find(pending.name);
        if (existing != m_textures_umap.end()) {
            m_textureNamesByDescriptor.erase(existing->second.descriptorSet);
            DeferTextureRelease(std::move(existing->second));
            m_textures_umap.erase(existing);
        }

        const uint64_t residentBytes = texture->GetResidentBytes();
        if (residentBytes > std::numeric_limits<uint64_t>::max() - m_textureResidency->heldBytes) {
            ImGui_ImplVulkan_RemoveTexture(descriptor);
            throw std::overflow_error("ImGui texture residency byte counter overflow");
        }
        m_textureResidency->heldBytes += residentBytes;
        ImGuiTextureResource resource;
        resource.texture = std::move(texture);
        resource.descriptorSet = descriptor;
        resource.residentBytes = residentBytes;
        resource.lastUsedFrame = m_guiFrameCounter;
        resource.uploadGeneration = pending.generation;
        resource.width = static_cast<int>(description.width);
        resource.height = static_cast<int>(description.height);
        resource.pinned = pending.pinned;
        resource.requiresDisplayEncoding = pending.requiresDisplayEncoding;
        ImGui_ImplVulkan_SetTextureLinearColor(descriptor, resource.requiresDisplayEncoding);
        rhiDevice.GetDescriptorManager().SetExternalUploadSource(descriptor, resource.GetUploadSubmission());
        SealTexturePublication(resource);
        m_textures_umap.emplace(pending.name, std::move(resource));
        m_textureNamesByDescriptor[descriptor] = pending.name;
        RequestFrame();
    }
    m_pendingTextureUploads.resize(writeIndex);
}

void InxGUI::BuildFrame()
{
    (void)m_editorFrameScheduler.Consume(EditorGuiFrameScheduler::Clock::now(), true);
    BuildScheduledFrame();
}

bool InxGUI::ScheduleFrameBuild(bool force)
{
    // Geometry invalidation is level-triggered, unlike the scheduler's input
    // force edge. Consecutive resize/DPI events must not reuse an old layout
    // simply because the editor's 60 Hz UI budget has not elapsed yet.
    int width = 0, height = 0, pixelWidth = 0, pixelHeight = 0;
    if (SDL_GetWindowSize(m_window_ptr, &width, &height) &&
        SDL_GetWindowSizeInPixels(m_window_ptr, &pixelWidth, &pixelHeight) &&
        (!GuiDrawDataMatchesWindow(ImGui::GetDrawData(), width, height, pixelWidth, pixelHeight) ||
         std::abs(RequireDisplayScale(m_window_ptr) - m_dpiScale) >= 0.01f))
        m_editorFrameScheduler.Request();

    const auto now = EditorGuiFrameScheduler::Clock::now();
    if (m_playerMode) {
        (void)m_editorFrameScheduler.ConsumeUnthrottled(now, true);
    } else if (!m_editorFrameScheduler.Consume(now, force)) {
        return false;
    }

    return true;
}

void InxGUI::RequestFrame() noexcept
{
    m_editorFrameScheduler.Request();
}

void InxGUI::RequestSyntheticInputFrame() noexcept
{
    m_syntheticInputRearm.BeginBatch();
    m_editorFrameScheduler.Request();
}

void InxGUI::BuildScheduledFrame(bool canCollectRetiredFonts)
{
    auto &ctx = m_guiContext;
    ++m_guiFrameCounter;

    // ImGui invalidates the previous ImDrawData as soon as NewFrame() starts.
    // Do not let a render-graph submission reuse the stale publication while
    // this frame is being rebuilt (notably after a throttled editor refresh).
    m_hasDrawData = false;

    if (canCollectRetiredFonts && !textlayout::GetRetiredFonts().empty()) {
        // Asset publication never frees fonts referenced by recorded UI. A
        // rare font edit drains GPU consumers here before returning glyph
        // rectangles to the dynamic atlas. Ordinary frames perform no wait.
        m_vkCore_ptr->WaitForPresentation();
        m_vkCore_ptr->GetDeviceContext().WaitIdle();
        textlayout::CollectRetiredFonts();
    }

    // SDL reports per-monitor scale changes as the window crosses displays.
    // Poll here as well as processing the event so a throttled editor frame or
    // platform-specific event ordering cannot leave the UI at the old scale.
    RefreshDisplayScale();

    // Queue removals first, then release after a grace window.
    // Some panels may still emit one or two frames with stale cached TexID;
    // delaying descriptor destruction prevents invalid VkDescriptorSet binds.
    if (!m_pendingTextureRemovals.empty()) {
        for (const auto &name : m_pendingTextureRemovals) {
            auto it = m_textures_umap.find(name);
            if (it == m_textures_umap.end())
                continue;

            m_textureNamesByDescriptor.erase(it->second.descriptorSet);
            DeferTextureRelease(std::move(it->second));
            m_textures_umap.erase(it);
        }
        m_pendingTextureRemovals.clear();
    }

    if (!m_deferredTextureReleases.empty()) {
        std::vector<DeferredTextureRelease> stillDeferred;
        stillDeferred.reserve(m_deferredTextureReleases.size());

        for (auto &entry : m_deferredTextureReleases) {
            if (entry.releaseFrame > m_guiFrameCounter) {
                stillDeferred.push_back(std::move(entry));
                continue;
            }
            ReleaseTextureResource(entry.resource);
        }

        m_deferredTextureReleases.swap(stillDeferred);
    }

    auto &input = InputManager::Instance();
    auto &io = ImGui::GetIO();
    const auto configFlags = io.ConfigFlags;
    // InputManager owns the native pointer during Scene capture or a game
    // cursor override. Leave ImGui's cursor shape intact for the release.
    if (input.IsCursorHidden() && (SDL_GetWindowFlags(m_window_ptr) & SDL_WINDOW_INPUT_FOCUS) != 0) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        io.WantSetMousePos = false;
    }
    ImGui_ImplSDL3_NewFrame();
    io.ConfigFlags = configFlags;
    // The SDL backend zeroes DisplaySize when minimized for presentation.
    // Agent-only GUI frames still use the window's authoritative logical
    // dimensions; zero-sized docking would destroy the saved split ratios.
    int logicalWidth = 0, logicalHeight = 0;
    if (!SDL_GetWindowSize(m_window_ptr, &logicalWidth, &logicalHeight) || logicalWidth <= 0 || logicalHeight <= 0)
        throw std::runtime_error("GUI requires a valid logical SDL window size");
    ImGui::GetIO().DisplaySize = ImVec2(static_cast<float>(logicalWidth), static_cast<float>(logicalHeight));
    ImGui_ImplVulkan_NewFrame();

    // ImGui's SDL backend may append a physical-cursor fallback position while
    // starting a frame. Replay the trusted automation position afterwards so a
    // synthetic mouse release lands on the same widget as its press.
    float syntheticMouseX = 0.0f;
    float syntheticMouseY = 0.0f;
    if (InputManager::Instance().GetSyntheticMousePosition(syntheticMouseX, syntheticMouseY)) {
        ImGui::GetIO().AddMousePosEvent(syntheticMouseX, syntheticMouseY);
    }
    if (!m_playerMode && input.IsCursorLocked() && ImGui::GetCurrentContext()->OpenPopupStack.Size != 0)
        input.SetEditorCursorCaptureAllowed(false);
    EditorShortcutInput::PrepareFrame(input.IsCursorLocked());
    ImGui::GetIO().FontDefault =
        !m_playerMode && theme_drawing::ActiveStyles().monospace ? InxGUIContext::s_monoFont : m_uiFont;
    ImGui::NewFrame();
    // Dear ImGui may leave later transitions in InputEventsQueue. Only a synthetic input
    // batch may re-arm the scheduler, and it has a fixed four-build budget;
    // physical mouse movement cannot keep the editor permanently unthrottled.
    ImGuiContext *imguiContext = ImGui::GetCurrentContext();
    if (imguiContext != nullptr) {
        const bool hasPendingTransitions = !imguiContext->InputEventsQueue.empty();
        if (m_syntheticInputRearm.AfterBuild(hasPendingTransitions))
            m_editorFrameScheduler.Request();
    }
    ctx->BeginFrameInteractionState();
    InxGUISemantics::BeginFrame(m_guiFrameCounter);
    ImGuiBuildFrameGuard frameGuard;

    // In player mode, skip DockSpace/DockBuilder entirely — they are only
    // needed for the editor's multi-panel layout.  The player registers a
    // single full-screen renderable (PlayerGUI), so docking is wasted work.
    if (!m_playerMode) {
        // Create a full-screen DockSpace (reserve bottom strip for the Python status bar)
        const float kStatusBarHeight = 24.0f * m_dpiScale; // must match _HEIGHT in status_bar.py
        ImGuiViewport *viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - kStatusBarHeight));
        ImGui::SetNextWindowViewport(viewport->ID);

        ImGuiWindowFlags dockSpaceFlags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar |
                                          ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                                          ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus |
                                          ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBackground;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

        ImGui::Begin("DockSpaceWindow", nullptr, dockSpaceFlags);
        ImGui::PopStyleVar(3);

        // Check whether a saved layout already exists BEFORE DockSpace()
        // creates the node.  If the node doesn't exist yet (first launch or
        // imgui.ini was deleted by the Python layout-version mechanism), we
        // need to build the default Unity-style layout.
        ImGuiID dockspaceId = ImGui::GetID("MainDockSpace");
        bool needsDefaultLayout = (ImGui::DockBuilderGetNode(dockspaceId) == nullptr);
        RescaleDockspaceForViewport(dockspaceId, ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - kStatusBarHeight));

        ImGui::DockSpace(dockspaceId, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_None);

        // Setup default Unity-style layout only when no saved layout exists.
        // This preserves user customizations across restarts while still
        // providing the correct initial tab arrangement on first launch
        // (or after a layout-version bump that deletes imgui.ini).
        if (needsDefaultLayout) {

            ImGui::DockBuilderRemoveNode(dockspaceId);
            ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodeSize(dockspaceId,
                                          ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - kStatusBarHeight));

            // Split: Main area | Right panel (Inspector)
            ImGuiID dockMain;
            ImGuiID dockRight;
            ImGui::DockBuilderSplitNode(dockspaceId, ImGuiDir_Right, 0.25f, &dockRight, &dockMain);

            // Split main: Top area (Hierarchy+Scene) | Bottom (Console/Project)
            ImGuiID dockTop;
            ImGuiID dockBottom;
            ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Down, 0.30f, &dockBottom, &dockTop);

            // Split top: Left (Hierarchy) | Center (Scene/Game)
            ImGuiID dockLeft;
            ImGuiID dockCenterTop;
            ImGui::DockBuilderSplitNode(dockTop, ImGuiDir_Left, 0.20f, &dockLeft, &dockCenterTop);

            const ImGuiID dockScene = dockCenterTop;

            // Dock windows to their positions.
            // Window IDs use the ### separator so the docking layout is
            // independent of the displayed (localised) title.  The text
            // before ### is ignored for ID purposes; only the part after
            // ### must match what the Python panel passes to ImGui::Begin.
            ImGui::DockBuilderDockWindow("###hierarchy", dockLeft);
            ImGui::DockBuilderDockWindow("###inspector", dockRight);
            ImGui::DockBuilderDockWindow("###game_view", dockScene);
            ImGui::DockBuilderDockWindow("###ui_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animclip2d_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animfsm_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animtimeline_editor", dockScene);
            ImGui::DockBuilderDockWindow("###particle_graph_editor", dockScene);
            // Dock Scene last so it is the selected central tab on a fresh
            // workspace. UI Editor remains available as another view while
            // Hierarchy keeps one stable scene tree for every central tab.
            ImGui::DockBuilderDockWindow("###scene_view", dockScene);
            ImGui::DockBuilderDockWindow("###console", dockBottom);
            ImGui::DockBuilderDockWindow("###project", dockBottom);

            ImGui::DockBuilderFinish(dockspaceId);
        }

        ImGui::End();
    } // !m_playerMode

    using hrc = std::chrono::high_resolution_clock;
    m_lastPanelTimesMs.clear();
    m_lastPanelSubTimesMs.clear();

    // Render against a stable snapshot so Register/Unregister calls that
    // happen during panel rendering do not invalidate the active iteration.
    const auto renderableOrderSnapshot = m_renderableOrder;
    for (const auto &name : renderableOrderSnapshot) {
        auto it = m_renderables_umap.find(name);
        if (it == m_renderables_umap.end() || !it->second) {
            continue;
        }

        auto renderable = it->second;
        auto t0 = hrc::now();
        renderable->OnRender(ctx.get());
        auto t1 = hrc::now();
        m_lastPanelTimesMs[name] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto subTimes = renderable->ConsumeSubTimings();
        if (!subTimes.empty())
            m_lastPanelSubTimesMs.emplace(name, std::move(subTimes));
    }

    ApplyPendingDockTabSelections();
    PromoteActiveModal();

#ifndef IMGUI_DISABLE_DEBUG_TOOLS
    // Dear ImGui only shows duplicate-ID diagnostics in an on-screen tooltip.
    // Mirror the hovered conflict into the engine log so UI regressions remain
    // actionable in automated Editor validation runs.
    {
        static ImGuiID lastConflictId = 0;
        static std::string lastConflictWindow;
        ImGuiContext &imgui = *m_imguiContext_ptr;
        const ImGuiID conflictId = imgui.HoveredIdPreviousFrameItemCount > 1 ? imgui.HoveredIdPreviousFrame : 0;
        const char *windowName = imgui.HoveredWindow != nullptr ? imgui.HoveredWindow->Name : "<no window>";
        if (conflictId != 0 && (conflictId != lastConflictId || lastConflictWindow != windowName)) {
            INXLOG_ERROR("[ImGui] duplicate visible item ID=", conflictId,
                         " count=", imgui.HoveredIdPreviousFrameItemCount, " window='", windowName, "'");
            lastConflictId = conflictId;
            lastConflictWindow = windowName;
        } else if (conflictId == 0) {
            lastConflictId = 0;
            lastConflictWindow.clear();
        }
    }
#endif

    // ImGui normally renders modals in the regular window layer and relies on
    // root-window ordering alone. A floating dock host can still be emitted
    // over a close confirmation in that model. Use ImGui's overlay layer only
    // while draw data is assembled, then restore the semantic window flags so
    // modal layout and input behavior remain unchanged on the next frame.
    ImGuiWindow *activeModal = ImGui::GetTopMostPopupModal();
    const ImGuiWindowFlags activeModalFlags = activeModal != nullptr ? activeModal->Flags : ImGuiWindowFlags_None;
    if (activeModal != nullptr)
        activeModal->Flags |= ImGuiWindowFlags_Tooltip;

    frameGuard.Complete();
    ImGui::Render();
    if (activeModal != nullptr)
        activeModal->Flags = activeModalFlags;
    const ImDrawData *drawData = ImGui::GetDrawData();
    m_hasDrawData = drawData != nullptr && drawData->Valid;
    IndexDrawDataTextures();
    InvalidatePresentation();

    for (auto it = m_liveImageBindings.begin(); it != m_liveImageBindings.end();) {
        if (it->second.lastUsedFrame != m_guiFrameCounter) {
            RemoveImGuiTexture(it->second.name);
            it = m_liveImageBindings.erase(it);
        } else {
            ++it;
        }
    }

    // Reclaim only after panels have touched every texture referenced by this
    // frame. Resources are retired through the existing grace queue, so draw
    // data assembled above remains valid through GPU submission.
    (void)TrimImGuiTextureBudget();
}

void InxGUI::QueueDockTabSelection(const std::string &windowId, bool allowDuringModal)
{
    if (windowId.empty()) {
        return;
    }
    auto existing =
        std::find_if(m_pendingDockTabSelections.begin(), m_pendingDockTabSelections.end(),
                     [&windowId](const PendingDockTabSelection &selection) { return selection.windowId == windowId; });
    if (existing == m_pendingDockTabSelections.end()) {
        m_pendingDockTabSelections.push_back({windowId, allowDuringModal});
    } else if (allowDuringModal) {
        existing->allowDuringModal = true;
    }
    RequestFrame();
}

void InxGUI::ApplyPendingDockTabSelections()
{
    if (m_pendingDockTabSelections.empty()) {
        return;
    }

    const bool modalOpen = ImGui::GetTopMostPopupModal() != nullptr;
    std::vector<PendingDockTabSelection> pending;
    pending.swap(m_pendingDockTabSelections);

    for (const auto &selection : pending) {
        if (modalOpen && !selection.allowDuringModal) {
            m_pendingDockTabSelections.push_back(selection);
            continue;
        }
        const auto &windowId = selection.windowId;
        const std::string imguiName = "###" + windowId;
        ImGuiWindow *window = ImGui::FindWindowByName(imguiName.c_str());
        if (window == nullptr) {
            m_pendingDockTabSelections.push_back(selection);
            continue;
        }

        ImGuiDockNode *dockNode = window->DockNode;
        if (dockNode == nullptr) {
            // Ordinary floating editor windows have no dock node.  Treat the
            // same request as a presentation request and raise the root window
            // instead of retrying forever.  A docked tab whose close is being
            // vetoed can temporarily lose DockNode while retaining DockId;
            // that case still waits for the next Begin() to reattach it.
            if (window->DockId == 0) {
                ImGuiWindow *rootWindow = window->RootWindow != nullptr ? window->RootWindow : window;
                ImGui::FocusWindow(window);
                ImGui::BringWindowToFocusFront(rootWindow);
                BringDockTreeToDisplayFront(window);
                continue;
            }
            // A title-bar close removes the window from its dock node for the
            // remainder of that frame even when the application vetoes the
            // close. Keep the request alive until the next Begin() attaches
            // the restored panel again; consuming it here leaves a sibling
            // tab visible underneath the confirmation modal.
            m_pendingDockTabSelections.push_back(selection);
            continue;
        }

        if (selection.allowDuringModal) {
            // Docking records a title-bar close in WantCloseTabId and applies
            // it at the start of the next frame. Setting the caller-owned
            // p_open value back to true only vetoes Begin() for the current
            // frame; without clearing this native intent the tab is still
            // removed before its next Begin(). Confirmation sources use this
            // flag to complete the veto on both sides of the API boundary.
            if (dockNode->WantCloseTabId == window->TabId)
                dockNode->WantCloseTabId = 0;
            window->DockTabWantClose = false;
        }

        dockNode->SelectedTabId = window->TabId;
        dockNode->VisibleWindow = window;
        if (dockNode->TabBar != nullptr) {
            dockNode->TabBar->SelectedTabId = window->TabId;
            dockNode->TabBar->NextSelectedTabId = window->TabId;
            dockNode->TabBar->VisibleTabId = window->TabId;
        }
        ImGui::MarkIniSettingsDirty(window);

        // Selecting a dock tab is also a presentation request. A detached
        // editor window can overlap the main dock host, and DockSpaceWindow
        // deliberately carries NoBringToFrontOnFocus. FocusWindow() therefore
        // updates navigation focus without necessarily changing the visible
        // Z order. Present floating dock trees explicitly, while the main
        // workspace retains its background layer below floating panels.
        //
        // A close-confirmation source only needs its dock tab restored. The
        // modal is promoted immediately after this pass and remains the final
        // keyboard/input focus owner.
        if (!modalOpen) {
            ImGui::FocusWindow(window);
            BringDockTreeToDisplayFront(window);
        }
    }

    if (!m_pendingDockTabSelections.empty())
        RequestFrame();
}

void InxGUI::PromoteActiveModal()
{
    ImGuiWindow *modal = ImGui::GetTopMostPopupModal();
    if (modal == nullptr)
        return;

    // This is deliberately the final window-order operation before
    // ImGui::Render(). It makes modal ordering independent of renderable
    // registration order and of floating/docked panel focus transitions.
    ImGui::FocusWindow(modal);
    ImGui::BringWindowToFocusFront(modal->RootWindow);
    ImGui::BringWindowToDisplayFront(modal);
}

void InxGUI::PrepareRuntimeFontTextures()
{
    // Runtime extraction follows ImGui::Render(), so its newly requested
    // glyphs/atlas pages may not yet appear in that frame's PlatformIO list.
    // Consume the context-owned font atlases; texture destruction remains
    // owned by the normal backend frame/retirement path.
    for (ImFontAtlas *atlas : ImGui::GetCurrentContext()->FontAtlases) {
        for (ImTextureData *texture : atlas->TexList) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates)
                ImGui_ImplVulkan_UpdateTexture(texture);
        }
    }
}

void InxGUI::RecordCommand(VkCommandBuffer cmdBuf)
{
    ImDrawData *drawData = ImGui::GetDrawData();
    if (!m_hasDrawData || drawData == nullptr || !drawData->Valid)
        return;

    const VkExtent2D extent = m_vkCore_ptr->GetSwapchainExtent();
    if (extent.width == 0 || extent.height == 0 || drawData->DisplaySize.x <= 0 || drawData->DisplaySize.y <= 0)
        return;
    // ImGui ages texture requests by CPU GUI builds. A skipped draw does
    // not retire the GPU's references to an older atlas.
    auto *textures = drawData->Textures;
    if (textures) {
        const auto &queues = m_vkCore_ptr->GetBackendContext().Queues();
        for (ImTextureData *texture : *textures) {
            if (texture->Status == ImTextureStatus_WantDestroy) {
                const auto epoch =
                    m_atlasRetirementEpochs.try_emplace(texture, m_vkCore_ptr->GetLastSubmittedCompletionEpoch())
                        .first->second;
                if (epoch != rhi::InvalidSubmissionSerial && !queues.IsCompletionEpochComplete(epoch))
                    continue;
            }
            if (texture->Status != ImTextureStatus_OK)
                ImGui_ImplVulkan_UpdateTexture(texture);
            if (texture->Status != ImTextureStatus_WantDestroy && !m_atlasRetirementEpochs.empty())
                m_atlasRetirementEpochs.erase(texture);
        }
    }
    drawData->Textures = nullptr;
    const auto record = [&] {
        // Restore cached draw commands even if an image resolver fails. Only the
        // current native recording sees these IDs; Python keeps stable geometry.
        struct ImageScope
        {
            InxGUI &gui;
            ImageScope(InxGUI &owner) : gui(owner)
            {
                gui.m_recordingFrameImages = true;
            }
            ~ImageScope()
            {
                for (const auto &entry : gui.m_imageCommandOverrides) {
                    entry.command->TexRef = entry.texture;
                    entry.command->ClipRect = entry.clip;
                }
                gui.m_imageCommandOverrides.clear();
                gui.m_resolvedFrameImages.clear();
                gui.m_recordingFrameImages = false;
            }
        } imageScope(*this);
        auto &descriptors = m_vkCore_ptr->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
        const auto epoch = vkdebug::GetDescriptorRecordingSubmissionSerial();
        VkDescriptorSet last = VK_NULL_HANDLE;
        for (ImDrawList *list : drawData->CmdLists) {
            for (ImDrawCmd &draw : list->CmdBuffer) {
                if (draw.UserCallback || draw.ElemCount == 0)
                    continue;
                const auto clip = draw.ClipRect;
                const auto origin = drawData->DisplayPos;
                const auto scale = drawData->FramebufferScale;
                if (std::max(clip.x, origin.x) >= std::min(clip.z, origin.x + extent.width / scale.x) ||
                    std::max(clip.y, origin.y) >= std::min(clip.w, origin.y + extent.height / scale.y))
                    continue;
                const auto layoutId = static_cast<uint64_t>(draw.GetTexID());
                const auto live = m_liveImageBindings.find(layoutId);
                if (live != m_liveImageBindings.end()) {
                    auto image = std::find_if(m_resolvedFrameImages.begin(), m_resolvedFrameImages.end(),
                                              [layoutId](const auto &entry) { return entry.first == layoutId; });
                    if (image == m_resolvedFrameImages.end()) {
                        auto frame = live->second.resolve();
                        if (frame.pixels)
                            m_vkCore_ptr->GetRetirementQueue().RetireAfter(epoch, [pixels = frame.pixels] {});
                        m_resolvedFrameImages.emplace_back(layoutId, std::move(frame));
                        image = std::prev(m_resolvedFrameImages.end());
                    }
                    m_imageCommandOverrides.push_back({&draw, draw.TexRef, draw.ClipRect});
                    if (image->second.textureId == 0) {
                        draw.ClipRect = ImVec4(0, 0, 0, 0);
                        continue;
                    }
                    draw.TexRef = ImTextureRef(static_cast<ImTextureID>(image->second.textureId));
                }
                const auto set = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(draw.GetTexID()));
                if (set != last) {
                    descriptors.MarkUsed(&set, 1, epoch, cmdBuf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    last = set;
                }
            }
        }
        ImGui_ImplVulkan_RenderDrawData(drawData, cmdBuf);
    };
    const bool matches = GuiDrawDataMatchesFramebuffer(*drawData, extent.width, extent.height);
    if (!matches) {
        if (!m_presentationGeometryMismatch)
            INXLOG_DIAGNOSTIC("GUI presentation resized after layout: display=", drawData->DisplaySize.x, "x",
                              drawData->DisplaySize.y, " framebufferScale=", drawData->FramebufferScale.x, ",",
                              drawData->FramebufferScale.y, " swapchain=", extent.width, "x", extent.height);
        m_editorFrameScheduler.Request();
        ScopedGuiPresentationScale presentationScale(*drawData, extent.width, extent.height);
        record();
    } else {
        record();
    }
    drawData->Textures = textures;
    m_presentationGeometryMismatch = !matches;
}

void InxGUI::Shutdown()
{
    if (m_textureUploadOwner) {
        m_textureUploadOwner->RemoveSource(m_textureUploadWorkSource);
        m_textureUploadOwner = nullptr;
    }
    VkDevice device = m_vkCore_ptr->GetDevice();
    vkDeviceWaitIdle(device);

    m_liveImageBindings.clear();
    m_imageCommandOverrides.clear();
    m_resolvedFrameImages.clear();
    m_pendingTextureUploads.clear();
    m_pendingTextureUploadBytes = 0;
    for (auto &entry : m_deferredTextureReleases) {
        ReleaseTextureResource(entry.resource);
    }
    m_deferredTextureReleases.clear();
    m_pendingTextureRemovals.clear();
    m_atlasRetirementEpochs.clear();
    m_textureUploadGenerations.clear();
    m_failedTextureUploadVersions.clear();

    for (auto &[name, tex] : m_textures_umap) {
        (void)name;
        ReleaseTextureResource(tex);
    }
    m_textures_umap.clear();
    m_textureNamesByDescriptor.clear();

    for (const auto &weak : m_textureAllocationLeases)
        if (const auto lease = weak.lock())
            lease->Release();
    m_textureAllocationLeases.clear();
    ImGui_ImplVulkan_ReleaseAtlasAllocations();

    // The device is idle, so queued ImGui descriptor retirements are safe to
    // execute now. They must run before ImGui_ImplVulkan_Shutdown tears down
    // the backend state used by ImGui_ImplVulkan_RemoveTexture.
    m_vkCore_ptr->FlushRetiredGpuResources();

    // Shut down ImGui backends BEFORE destroying the descriptor pool —
    // ImGui_ImplVulkan_Shutdown() internally frees descriptor sets and
    // other resources that were allocated from m_descriptorPool_vk.
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();

    // The central descriptor manager owns the external pool. ImGui has
    // released its sets above; the pool survives until backend shutdown.
    m_descriptorPool_vk = VK_NULL_HANDLE;
    m_guiContext.reset();
}

void InxGUI::Register(const std::string &name, std::shared_ptr<InxGUIRenderable> renderable, int priority)
{
    if (name == "editor_shortcut_input")
        m_editorShortcutInput = std::dynamic_pointer_cast<EditorShortcutInput>(renderable);
    auto existing = m_renderables_umap.find(name);
    if (existing != m_renderables_umap.end()) {
        INXLOG_WARN("InxGUI::Register(): Renderable with name '", name, "' already exists. Overwriting.");
        const auto oldPriority = m_renderablePriorities.find(name);
        if (oldPriority != m_renderablePriorities.end() && oldPriority->second == priority) {
            existing->second = std::move(renderable);
            RequestFrame();
            return;
        }
        m_renderableOrder.erase(std::remove(m_renderableOrder.begin(), m_renderableOrder.end(), name),
                                m_renderableOrder.end());
    }

    // Submit normal panels first and global overlays last. Insertion remains
    // stable within one priority so dock/tab behavior is deterministic.
    const auto insertion = std::find_if(m_renderableOrder.begin(), m_renderableOrder.end(), [&](const auto &entry) {
        const auto found = m_renderablePriorities.find(entry);
        return found != m_renderablePriorities.end() && found->second > priority;
    });
    m_renderableOrder.insert(insertion, name);
    m_renderablePriorities[name] = priority;
    m_renderables_umap[name] = std::move(renderable);
    RequestFrame();
}

void InxGUI::Unregister(const std::string &name)
{
    if (name == "editor_shortcut_input")
        m_editorShortcutInput.reset();
    auto it = m_renderables_umap.find(name);
    if (it != m_renderables_umap.end()) {
        m_renderables_umap.erase(it);
        m_renderableOrder.erase(std::remove(m_renderableOrder.begin(), m_renderableOrder.end(), name),
                                m_renderableOrder.end());
        m_renderablePriorities.erase(name);
        RequestFrame();
    } else {
        INXLOG_WARN("InxGUI::Unregister(): Renderable with name '", name, "' does not exist.");
    }
}

void InxGUI::CompleteInputFrame()
{
    if (!m_playerMode && m_editorShortcutInput)
        m_editorShortcutInput->CompleteInputFrame();
}

uint64_t InxGUI::SubmitTextureForImGui(const std::string &name, const unsigned char *pixels, size_t byteCount,
                                       int width, int height, VkFilter filter, bool pinned,
                                       std::function<bool()> canPublish)
{
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("ImGui texture dimensions must be positive");
    auto cpuData = TextureDecoder::CreateRgba8(pixels, byteCount, static_cast<uint32_t>(width),
                                               static_cast<uint32_t>(height), false);
    return SubmitTextureForImGui(name, std::move(cpuData), filter, pinned, std::move(canPublish));
}

uint64_t InxGUI::SubmitTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                       VkFilter filter, bool pinned, std::function<bool()> canPublish,
                                       std::shared_ptr<FrameCpuStorageClaim> storage)
{
    return SubmitCpuTextureForImGui(name, std::move(pixels), filter, pinned, false, std::move(canPublish),
                                    std::move(storage));
}

uint64_t InxGUI::SubmitDocumentTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                               std::function<bool()> canPublish,
                                               std::shared_ptr<FrameCpuStorageClaim> storage)
{
    return SubmitCpuTextureForImGui(name, std::move(pixels), VK_FILTER_LINEAR, false, true, std::move(canPublish),
                                    std::move(storage));
}

uint64_t InxGUI::SubmitCpuTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                          VkFilter filter, bool pinned, bool displayEncoding,
                                          std::function<bool()> canPublish,
                                          std::shared_ptr<FrameCpuStorageClaim> storage)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    if (filter != VK_FILTER_LINEAR && filter != VK_FILTER_NEAREST)
        throw std::invalid_argument("ImGui texture filter must be linear or nearest");
    if (!pixels)
        throw std::invalid_argument("ImGui texture submission requires owned pixels");
    if (!m_textureUploadOwner)
        throw std::logic_error("ImGui texture submission requires registered frame work");
    uint64_t payloadBytes = 0;
    for (const auto &mip : pixels->mipLevels) {
        if (mip.byteOffset != payloadBytes || mip.byteSize > pixels->bytes.size() - payloadBytes)
            throw std::invalid_argument("ImGui texture upload requires contiguous mip bytes");
        payloadBytes += mip.byteSize;
    }
    if (payloadBytes != pixels->bytes.size())
        throw std::invalid_argument("ImGui texture upload payload does not match its mip chain");
    if (storage && storage->Bytes() < pixels->bytes.capacity())
        throw std::invalid_argument("ImGui texture pixels exceed their CPU storage reservation");
    if (!storage)
        storage = m_textureUploadOwner->TrackOwnedCpuStorage(pixels->bytes.capacity());
    const auto generationIt = m_textureUploadGenerations.find(name);
    const uint64_t previousGeneration = generationIt == m_textureUploadGenerations.end() ? 0 : generationIt->second;
    if (previousGeneration == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("ImGui texture upload version overflow");
    const uint64_t generation = previousGeneration + 1;

    // Editor previews are already rendered at their presentation resolution.
    // Keeping them single-mip makes the Inspector and the smaller Project-grid
    // thumbnail sample the exact same validated pixels. Runtime textures keep
    // their authored mip policy on the separate asset-texture upload path.
    rhi::SamplerDesc sampler;
    sampler.minFilter = sampler.magFilter = sampler.mipFilter =
        filter == VK_FILTER_NEAREST ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
    sampler.addressU = sampler.addressV = sampler.addressW = rhi::AddressMode::ClampToEdge;
    sampler.maxLod = 0.0f;
    TextureUploadBatch upload(*pixels, sampler);
    auto ticket = m_vkCore_ptr->GetResourceManager().CreateTextureUpload(upload.GetRequest());
    const uint64_t pendingBytes = ticket->GetResidentBytes();
    if (pendingBytes > std::numeric_limits<uint64_t>::max() - m_pendingTextureUploadBytes)
        throw std::overflow_error("pending ImGui texture byte counter overflow");

    m_textureUploadGenerations[name] = generation;
    m_pendingTextureUploads.push_back(PendingTextureUpload{name, generation, pinned, std::move(ticket), displayEncoding,
                                                           std::move(canPublish), std::move(storage),
                                                           std::move(pixels)});
    m_pendingTextureUploadBytes += pendingBytes;
    m_textureUploadOwner->Wake(m_textureUploadWorkSource);

    m_pendingTextureRemovals.erase(std::remove(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name),
                                   m_pendingTextureRemovals.end());
    RequestFrame();
    return generation;
}

uint64_t InxGUI::GetAllocatedImGuiTextureUploadBytes() const noexcept
{
    uint64_t bytes = 0;
    for (const auto &pending : m_pendingTextureUploads) {
        if (pending.ticket->GetSubmittedBytes())
            bytes += pending.ticket->GetResidentBytes();
    }
    return bytes;
}

uint64_t InxGUI::PublishTextureViewForImGui(const std::string &name, std::shared_ptr<const rhi::TextureGpuView> texture,
                                            bool pinned, uint64_t ownedBytes, bool displayEncoded)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    if (!texture || !texture->IsValid())
        return 0;

    const rhi::PixelFormat format = texture->GetFormat();
    const bool requiresDisplayEncoding = !displayEncoded && format != rhi::PixelFormat::Undefined &&
                                         !rhi::IsDepthFormat(format) && !rhi::IsIntegerFormat(format);
    auto existing = m_textures_umap.find(name);
    if (existing != m_textures_umap.end() && existing->second.externalView &&
        existing->second.externalView->GetSourceId() == texture->GetSourceId() &&
        existing->second.externalView->GetRevision() == texture->GetRevision() &&
        existing->second.externalView->GetView() == texture->GetView() &&
        existing->second.externalView->GetSampler() == texture->GetSampler() &&
        existing->second.externalView->GetFormat() == texture->GetFormat() &&
        existing->second.requiresDisplayEncoding == requiresDisplayEncoding &&
        existing->second.residentBytes == ownedBytes &&
        std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name) ==
            m_pendingTextureRemovals.end()) {
        ImGui_ImplVulkan_SetTextureLinearColor(existing->second.descriptorSet,
                                               existing->second.requiresDisplayEncoding);
        existing->second.lastUsedFrame = m_guiFrameCounter;
        return reinterpret_cast<uint64_t>(existing->second.descriptorSet);
    }

    auto &rhiDevice = m_vkCore_ptr->GetDeviceContext().GetRhiDevice();
    rhi::TextureDesc description;
    if (!rhiDevice.GetTextureDesc(texture->GetTexture(), description))
        throw std::logic_error("ImGui texture view requires its resident image description");
    const VkSampler sampler = rhiDevice.Resolve(texture->GetSampler());
    const VkImageView view = rhiDevice.Resolve(texture->GetView());
    // Preview the exact authored view used by materials. In particular, sRGB
    // decoding must happen before filtering and mip interpolation; sampling a
    // compatible UNORM alias would interpolate encoded values and diverge from
    // scene rendering. ImGui writes to a UNORM display target, so encode the
    // sampled linear color once in its fragment shader.
    const VkDescriptorSet descriptor =
        ImGui_ImplVulkan_AddTexture(sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (descriptor == VK_NULL_HANDLE) {
        throw std::runtime_error("failed to allocate ImGui descriptor for resident texture");
    }
    if (ownedBytes > std::numeric_limits<uint64_t>::max() - m_textureResidency->heldBytes) {
        ImGui_ImplVulkan_RemoveTexture(descriptor);
        throw std::overflow_error("ImGui texture residency byte counter overflow");
    }
    ImGui_ImplVulkan_SetTextureLinearColor(descriptor, requiresDisplayEncoding);

    SupersedePendingImGuiTextureUploads(name);
    auto &generation = m_textureUploadGenerations[name];
    if (generation == std::numeric_limits<uint64_t>::max()) {
        ImGui_ImplVulkan_RemoveTexture(descriptor);
        throw std::overflow_error("ImGui texture publication version overflow");
    }
    ++generation;

    if (existing != m_textures_umap.end()) {
        m_textureNamesByDescriptor.erase(existing->second.descriptorSet);
        DeferTextureRelease(std::move(existing->second));
        m_textures_umap.erase(existing);
    }

    ImGuiTextureResource resource;
    resource.descriptorSet = descriptor;
    resource.lastUsedFrame = m_guiFrameCounter;
    resource.uploadGeneration = generation;
    const auto baseMip = texture->GetViewDesc().baseMip;
    resource.width = static_cast<int>((std::max)(1u, description.width >> baseMip));
    resource.height = static_cast<int>((std::max)(1u, description.height >> baseMip));
    resource.pinned = pinned;
    resource.requiresDisplayEncoding = requiresDisplayEncoding;
    resource.externalView = std::move(texture);
    resource.residentBytes = ownedBytes;
    rhiDevice.GetDescriptorManager().SetExternalUploadSource(descriptor, resource.GetUploadSubmission());
    m_textureNamesByDescriptor[descriptor] = name;
    SealTexturePublication(resource);
    m_textures_umap.emplace(name, std::move(resource));
    m_textureResidency->heldBytes += ownedBytes;
    m_pendingTextureRemovals.erase(std::remove(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name),
                                   m_pendingTextureRemovals.end());
    // A texture emitted during this GUI build is already in its draw data.
    if (m_hasDrawData && !m_recordingFrameImages)
        RequestFrame();
    return reinterpret_cast<uint64_t>(descriptor);
}

std::shared_ptr<vk::ImageReadbackTicket> InxGUI::RequestTextureReadback(const std::string &name)
{
    if (!HasImGuiTexture(name))
        throw std::invalid_argument("GUI texture readback requires a resident publication");
    const auto &resource = m_textures_umap.at(name);
    const auto texture = resource.externalView ? resource.externalView->GetTexture() : resource.texture->GetTexture();
    const auto &view = resource.externalView ? resource.externalView->GetViewDesc() : resource.texture->GetViewDesc();
    auto &device = m_vkCore_ptr->GetDeviceContext().GetRhiDevice();
    rhi::TextureDesc description;
    if (!device.GetTextureDesc(texture, description) || description.dimension != rhi::TextureDimension::Texture2D ||
        description.samples != rhi::SampleCount::One || view.aspect != rhi::TextureAspect::Color || view.baseMip != 0 ||
        view.baseLayer != 0 || view.layerCount != 1 ||
        !rhi::HasTextureUsage(description.usage, rhi::TextureUsageFlags::TransferSource))
        throw std::invalid_argument("GUI readback requires a single-sample transfer-source 2D base color view");

    // A caller may replace/remove this GUI entry or cancel the CPU result
    // immediately. The accepted GPU copy still owns its original image.
    std::shared_ptr<const void> owner = resource.externalView ? std::shared_ptr<const void>(resource.externalView)
                                                              : std::shared_ptr<const void>(resource.texture);
    return m_vkCore_ptr->GetResourceManager().BeginImageReadback(
        device.Resolve(texture), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, description.width, description.height,
        rhi::ToVkFormat(description.format), [owner = std::move(owner)] {}, resource.GetUploadSubmission());
}

void InxGUI::SupersedePendingImGuiTextureUploads(const std::string &name)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    auto found = m_textureUploadGenerations.find(name);
    if (found == m_textureUploadGenerations.end())
        return;
    if (found->second == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("ImGui texture upload version overflow");
    ++found->second;
}

void InxGUI::RemoveImGuiTexture(const std::string &name)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    auto &generation = m_textureUploadGenerations[name];
    if (generation == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("ImGui texture upload version overflow");
    ++generation;

    const auto texture = m_textures_umap.find(name);
    if (texture == m_textures_umap.end() || std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(),
                                                      name) != m_pendingTextureRemovals.end())
        return;
    m_pendingTextureRemovals.push_back(name);
    // Stream fronts advance independently of the editor's GUI cadence. The
    // current draw data and pixel leases keep their sampled image resident.
    if (!texture->second.requiresPixelLease)
        RequestFrame();
}

bool InxGUI::HasImGuiTexture(const std::string &name) const
{
    if (m_textures_umap.find(name) == m_textures_umap.end())
        return false;
    // Treat pending-removal textures as absent
    for (const auto &pending : m_pendingTextureRemovals) {
        if (pending == name)
            return false;
    }
    return true;
}

uint64_t InxGUI::GetImGuiTextureId(const std::string &name)
{
    return GetImGuiTexturePublication(name).textureId;
}

ImGuiTexturePublication InxGUI::GetImGuiTexturePublication(const std::string &name)
{
    // Treat pending-removal textures as absent
    for (const auto &pending : m_pendingTextureRemovals) {
        if (pending == name)
            return {};
    }
    auto it = m_textures_umap.find(name);
    if (it != m_textures_umap.end()) {
        ImGui_ImplVulkan_SetTextureLinearColor(it->second.descriptorSet, it->second.requiresDisplayEncoding);
        it->second.lastUsedFrame = m_guiFrameCounter;
        const auto &resource = it->second;
        return {reinterpret_cast<uint64_t>(resource.descriptorSet), resource.uploadGeneration, resource.width,
                resource.height};
    }
    return {};
}

uint64_t InxGUI::PublishRenderTextureForImGui(const std::shared_ptr<rhi::RenderTexture> &texture, bool displayEncoded)
{
    const auto generation = texture->Acquire();
    const auto &sampled = generation->sampledColor;
    const std::string name = "RenderTextureUI/" + sampled->GetSourceId();
    const auto id = PublishTextureViewForImGui(name, sampled, false, 0, displayEncoded);
    auto &resource = m_textures_umap.at(name);
    resource.renderTexture = texture;
    if (resource.publication->renderTexture != texture || resource.publication->renderTextureGeneration != generation) {
        auto publication = std::make_shared<ScreenUITexturePublication>(*resource.publication);
        publication->renderTexture = texture;
        publication->renderTextureGeneration = generation;
        resource.publication = std::move(publication);
    }
    vk::RenderGraph::AddPersistentImageInitialization(m_renderTextureInitializations, generation);
    return id;
}

uint64_t InxGUI::PublishLiveImageForImGui(const std::string &name,
                                          std::shared_ptr<const rhi::TextureGpuView> initialView,
                                          std::function<FrameImage()> resolve,
                                          std::function<std::pair<uint64_t, uint64_t>()> revision)
{
    const auto existing = m_textures_umap.find(name);
    if (existing != m_textures_umap.end()) {
        const auto id = reinterpret_cast<uint64_t>(existing->second.descriptorSet);
        auto &binding = m_liveImageBindings.at(id);
        binding.revision = std::move(revision);
        binding.lastUsedFrame = m_guiFrameCounter;
        existing->second.lastUsedFrame = m_guiFrameCounter;
        return id;
    }
    // A genuine descriptor gives the opaque layout ID a collision-free lifetime.
    // It is never submitted: RecordCommand replaces it with completed pixels.
    const auto id = PublishTextureViewForImGui(name, std::move(initialView), true);
    m_liveImageBindings.emplace(
        id, LiveImageBinding{name, std::move(resolve), std::move(revision), {}, m_guiFrameCounter});
    return id;
}

vk::RenderGraph::PersistentImageInitializations InxGUI::TakeRenderTextureInitializations()
{
    return std::exchange(m_renderTextureInitializations, {});
}

bool InxGUI::ImGuiTextureNeedsDisplayEncoding(uint64_t textureId) const
{
    const auto descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(textureId));
    const auto name = m_textureNamesByDescriptor.find(descriptor);
    return name != m_textureNamesByDescriptor.end() && m_textures_umap.at(name->second).requiresDisplayEncoding;
}

std::shared_ptr<rhi::RenderTexture> InxGUI::ResolveImGuiRenderTexture(uint64_t textureId) const
{
    const auto descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(textureId));
    const auto name = m_textureNamesByDescriptor.find(descriptor);
    if (name == m_textureNamesByDescriptor.end())
        return nullptr;
    return m_textures_umap.at(name->second).renderTexture.lock();
}

std::shared_ptr<const ScreenUITexturePublication> InxGUI::AcquireScreenUITexturePublication(uint64_t textureId) const
{
    const auto descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(textureId));
    const auto name = m_textureNamesByDescriptor.find(descriptor);
    if (name != m_textureNamesByDescriptor.end()) {
        const auto &resource = m_textures_umap.at(name->second);
        if (!resource.requiresPixelLease)
            return resource.publication;
        if (const auto retained = resource.pixelPublication.lock())
            return retained;
        const auto pixels = resource.pixelLease.lock();
        if (!pixels)
            throw std::runtime_error("Immutable UI image source retired before its pixels were captured");
        auto publication = std::make_shared<ScreenUITexturePublication>(*resource.publication);
        publication->pixelLease = pixels;
        resource.pixelPublication = publication;
        return publication;
    }
    if (auto allocation = ImGui_ImplVulkan_AcquireAtlasAllocation(descriptor)) {
        auto publication = std::make_shared<ScreenUITexturePublication>();
        publication->textureId = textureId;
        publication->allocation = std::move(allocation);
        return publication;
    }
    // Foreign raw TexIDs retain their existing caller-owned lifetime contract.
    return {};
}

void InxGUI::SetImGuiTexturePixelLease(uint64_t textureId, std::weak_ptr<const void> pixelLease)
{
    const auto descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(textureId));
    const auto name = m_textureNamesByDescriptor.find(descriptor);
    if (name == m_textureNamesByDescriptor.end())
        throw std::invalid_argument("Pixel lease requires an engine-owned GUI texture publication");
    auto &resource = m_textures_umap.at(name->second);
    const auto next = pixelLease.lock();
    if (!next)
        throw std::invalid_argument("Pixel lease producer expired before publication");
    if (!resource.requiresPixelLease || resource.pixelLease.lock() != next)
        resource.pixelPublication.reset();
    resource.pixelLease = std::move(pixelLease);
    resource.requiresPixelLease = true;
}

bool InxGUI::TouchImGuiTextureId(uint64_t textureId)
{
    const auto descriptor = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(textureId));
    if (descriptor == VK_NULL_HANDLE)
        return false;

    const auto owner = m_textureNamesByDescriptor.find(descriptor);
    if (owner == m_textureNamesByDescriptor.end())
        return false;
    const auto resource = m_textures_umap.find(owner->second);
    if (resource == m_textures_umap.end() || resource->second.descriptorSet != descriptor)
        return false;
    if (std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), owner->second) !=
        m_pendingTextureRemovals.end())
        return false;

    ImGui_ImplVulkan_SetTextureLinearColor(descriptor, resource->second.requiresDisplayEncoding);
    resource->second.lastUsedFrame = m_guiFrameCounter;
    return true;
}

void InxGUI::IndexDrawDataTextures()
{
    m_drawTextureIds.clear();
    m_drawManagedTextures.clear();
    if (!m_hasDrawData)
        return;

    for (const ImGuiViewport *viewport : ImGui::GetPlatformIO().Viewports) {
        if (!viewport || !viewport->DrawData || !viewport->DrawData->Valid)
            continue;
        for (const ImDrawList *list : viewport->DrawData->CmdLists) {
            if (!list)
                continue;
            for (const auto &command : list->CmdBuffer) {
                const auto &texture = command.TexRef;
                // The backend can assign an atlas descriptor after ImGui::Render.
                if (texture._TexData)
                    m_drawManagedTextures.push_back(texture._TexData);
                else
                    m_drawTextureIds.push_back(static_cast<uint64_t>(texture._TexID));
            }
        }
    }
    const auto makeIndex = [](auto &values) {
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
    };
    makeIndex(m_drawTextureIds);
    makeIndex(m_drawManagedTextures);
}

bool InxGUI::IsTextureReferencedByCurrentDrawData(uint64_t textureId) const
{
    if (textureId == 0 || !m_hasDrawData || m_imguiContext_ptr == nullptr)
        return false;

    return std::binary_search(m_drawTextureIds.begin(), m_drawTextureIds.end(), textureId) ||
           std::any_of(
               m_drawManagedTextures.begin(), m_drawManagedTextures.end(),
               [textureId](const auto *texture) { return static_cast<uint64_t>(texture->TexID) == textureId; }) ||
           std::any_of(m_resolvedFrameImages.begin(), m_resolvedFrameImages.end(),
                       [textureId](const auto &image) { return image.second.textureId == textureId; });
}

uint64_t InxGUI::RefreshPresentationRevision()
{
    for (auto &[id, binding] : m_liveImageBindings) {
        if (!IsTextureReferencedByCurrentDrawData(id))
            continue;
        const auto revision = binding.revision();
        if (revision != binding.observedRevision) {
            binding.observedRevision = revision;
            InvalidatePresentation();
        }
    }
    return m_desktopPresentation.Revision();
}

bool InxGUI::IsRenderTextureReferencedByCurrentDrawData(const std::shared_ptr<rhi::RenderTexture> &texture) const
{
    if (!texture || !m_hasDrawData)
        return false;
    return std::any_of(m_drawTextureIds.begin(), m_drawTextureIds.end(), [this, &texture](uint64_t id) {
        return ResolveImGuiRenderTexture(id) == texture;
    });
}

uint64_t InxGUI::GetImGuiTextureVersion(const std::string &name) const
{
    if (std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name) !=
        m_pendingTextureRemovals.end())
        return 0;
    auto it = m_textures_umap.find(name);
    if (it == m_textures_umap.end())
        return 0;
    return it->second.uploadGeneration;
}

uint64_t InxGUI::GetFailedImGuiTextureVersion(const std::string &name) const
{
    auto it = m_failedTextureUploadVersions.find(name);
    return it == m_failedTextureUploadVersions.end() ? 0 : it->second;
}

void InxGUI::SetImGuiTextureBudgetBytes(uint64_t bytes)
{
    if (bytes == 0)
        throw std::invalid_argument("ImGui texture budget must be greater than zero");
    m_textureBudgetBytes = bytes;
    (void)TrimImGuiTextureBudget();
}

size_t InxGUI::TrimImGuiTextureBudget()
{
    size_t evicted = 0;
    // Planned releases reduce the eviction target, not physical allocation or
    // outstanding ownership. Repeated trims must not evict the entire cache.
    uint64_t projected = m_textureResidency->heldBytes - GetScheduledTextureReleaseBytes();
    while (projected > m_textureBudgetBytes) {
        auto candidate = m_textures_umap.end();
        for (auto entry = m_textures_umap.begin(); entry != m_textures_umap.end(); ++entry) {
            if (entry->second.pinned || entry->second.residentBytes == 0 ||
                entry->second.lastUsedFrame >= m_guiFrameCounter)
                continue;
            if (candidate == m_textures_umap.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
                candidate = entry;
        }
        if (candidate == m_textures_umap.end())
            break;
        projected -= candidate->second.residentBytes;
        m_textureNamesByDescriptor.erase(candidate->second.descriptorSet);
        DeferTextureRelease(std::move(candidate->second));
        m_textures_umap.erase(candidate);
        ++evicted;
        ++m_textureEvictionCount;
    }
    return evicted;
}

uint64_t InxGUI::GetScheduledTextureReleaseBytes() const noexcept
{
    uint64_t bytes = m_textureResidency->retiringBytes;
    for (const auto &release : m_deferredTextureReleases)
        bytes += release.resource.residentBytes;
    return bytes;
}

GpuEvictionCandidate InxGUI::PeekOldestImGuiTextureEvictable() const noexcept
{
    auto candidate = m_textures_umap.end();
    for (auto entry = m_textures_umap.begin(); entry != m_textures_umap.end(); ++entry) {
        if (entry->second.pinned || entry->second.lastUsedFrame >= m_guiFrameCounter)
            continue;
        if (candidate == m_textures_umap.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_textures_umap.end())
        return {};
    return {candidate->second.lastUsedFrame, candidate->second.residentBytes, true};
}

uint64_t InxGUI::EvictOldestImGuiTexture()
{
    auto candidate = m_textures_umap.end();
    for (auto entry = m_textures_umap.begin(); entry != m_textures_umap.end(); ++entry) {
        if (entry->second.pinned || entry->second.lastUsedFrame >= m_guiFrameCounter)
            continue;
        if (candidate == m_textures_umap.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_textures_umap.end())
        return 0;
    const uint64_t bytes = candidate->second.residentBytes;
    m_textureNamesByDescriptor.erase(candidate->second.descriptorSet);
    DeferTextureRelease(std::move(candidate->second));
    m_textures_umap.erase(candidate);
    ++m_textureEvictionCount;
    return bytes;
}

} // namespace infernux
