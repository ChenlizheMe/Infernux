#include "../InxVkCoreModular.h"
#include "backend/ImGuiTextureOwnership.h"
#include <function/editor/EditorShortcutInput.h>
#include <function/editor/EditorSurfacePattern.h>
#include <function/editor/EditorTheme.h>
#include <function/editor/EditorThemeDrawing.h>
#include <function/editor/EditorThemeRegistry.h>
#include <function/renderer/ProfileConfig.h>
#include <function/renderer/TextureUploadBuilder.h>
#include <function/renderer/gui/BuiltinUIProgram.h>
#include <function/renderer/gui/EditorWindowBounds.h>
#include <function/renderer/gui/EditorWindowPresentation.h>
#include <function/renderer/gui/GuiPresentationGeometry.h>
#include <function/renderer/gui/InxGUI.h>
#include <function/renderer/gui/InxGUIContext.h>
#include <function/renderer/gui/InxGUISemantics.h>
#include <function/renderer/gui/InxTextLayout.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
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
#include <type_traits>
#include <utility>

namespace infernux
{
namespace
{

template <typename HandleT = VkDescriptorSet> HandleT ToVkDescriptorSet(uint64_t id) noexcept
{
    if constexpr (std::is_pointer_v<HandleT>)
        return reinterpret_cast<HandleT>(static_cast<uintptr_t>(id));
    else
        return static_cast<HandleT>(id);
}

template <typename HandleT = VkDescriptorSet> uint64_t FromVkDescriptorSet(HandleT set) noexcept
{
    if constexpr (std::is_pointer_v<HandleT>)
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(set));
    else
        return static_cast<uint64_t>(set);
}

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

struct InxGUI::PendingTextureUpload
{
    std::string name;
    uint64_t generation = 0;
    bool pinned = false;
    std::shared_ptr<vk::TextureUploadTicket> ticket;
    bool requiresDisplayEncoding = false;
    std::function<bool()> canPublish;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::shared_ptr<const TextureCpuData> pixels;
    bool retired = false;

    void ReleaseSource() noexcept
    {
        pixels.reset();
        storage.reset();
    }
};

struct ManagedAtlasTexture
{
    ImTextureData *owner = nullptr;
    std::shared_ptr<rhi::TextureResource> resource;
    uint64_t descriptorId = 0;
    std::shared_ptr<ImGuiTextureAllocationLease> allocation;
};

struct InxGUI::BackendState
{
    InxVkCoreModular *vkCore = nullptr;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkFormat viewportFormat = VK_FORMAT_UNDEFINED;
    std::vector<ImageCommandOverride> platformImages;
    rhi::RenderTextureInitializations renderTextureInitializations;
    std::vector<PendingTextureUpload> pendingUploads;
    std::vector<std::unique_ptr<ManagedAtlasTexture>> atlasTextures;
    std::unordered_map<uint64_t, std::weak_ptr<ImGuiTextureAllocationLease>> atlasAllocations;
    std::vector<unsigned char> atlasUploadScratch;
};

struct InxGUIBackendAccess
{
    static rhi::RenderTextureInitializations TakeRenderTextureInitializations(InxGUI &gui)
    {
        return std::exchange(gui.m_backend->renderTextureInitializations, {});
    }
    static void UpdateAtlasTexture(InxGUI &gui, ImTextureData *tex);
};

rhi::RenderTextureInitializations TakeGuiRenderTextureInitializations(InxGUI &gui)
{
    return InxGUIBackendAccess::TakeRenderTextureInitializations(gui);
}

InxGUI::InxGUI(rhi::RendererBackendHost *backend) : m_backendHost(backend), m_backend(std::make_unique<BackendState>())
{
    m_backend->vkCore = static_cast<InxVkCoreModular *>(backend);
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

    {
        ImGuiStyle &style = ImGui::GetStyle();
        EditorThemeRegistry::ApplyImGuiColors();
        EditorThemeRegistry::ConfigureImGuiDimensions(style);
        GetEditorDpiState().baseStyle = style;

        if (std::abs(m_dpiScale - 1.0f) >= 0.01f) {
            style.ScaleAllSizes(m_dpiScale);
        }
    }

    ImGuiIO &io = ImGui::GetIO();
    io.ConfigErrorRecovery = true;
    io.ConfigErrorRecoveryEnableAssert = false;
    io.ConfigErrorRecoveryEnableDebugLog = false;
    io.ConfigErrorRecoveryEnableTooltip = false;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    io.ConfigDockingWithShift = false;
    io.ConfigDockingAlwaysTabBar = true;
    io.ConfigDragClickToInputText = true;
    io.ConfigWindowsMoveFromTitleBarOnly = true;

    ImGui_ImplSDL3_InitForVulkan(window);

    auto *vkCore = m_backend->vkCore;
    VkDevice device = vkCore->GetDevice();
    auto &deviceContext = vkCore->GetBackendContext().Device();
    if (!deviceContext.GetRhiDevice().GetVulkanFeatures().dynamicRendering.IsEnabled() ||
        !rhi::ResolveDynamicRenderingCommands(device).IsValid()) {
        throw std::runtime_error("ImGui requires Vulkan Dynamic Rendering");
    }
    m_backend->descriptorPool =
        deviceContext.GetRhiDevice().GetDescriptorManager().AcquireExternalPool(vk::DescriptorArena::ImGuiExternal);
    if (m_backend->descriptorPool == VK_NULL_HANDLE) {
        INXLOG_FATAL("Failed to create descriptor pool for ImGui.");
        return;
    }

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.ApiVersion = deviceContext.GetInstanceApiVersion();
    initInfo.Instance = vkCore->GetInstance();
    initInfo.PhysicalDevice = vkCore->GetPhysicalDevice();
    initInfo.Device = device;
    initInfo.QueueFamily = deviceContext.GetQueueIndices().graphicsFamily.value();
    initInfo.Queue = vkCore->GetGraphicsQueue();
    initInfo.DescriptorPool = m_backend->descriptorPool;
    initInfo.MinImageCount = vkCore->GetSwapchainImageCount();
    initInfo.ImageCount = vkCore->GetSwapchainImageCount();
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

    m_backend->viewportFormat = vkCore->GetSwapchainFormat();
    initInfo.UseDynamicRendering = true;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &m_backend->viewportFormat;
    initInfo.PipelineInfoForViewports = initInfo.PipelineInfoMain;

    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        INXLOG_FATAL("Failed to initialize ImGui Vulkan implementation.");
        return;
    }

    ImGui_ImplVulkan_SetTextureRetirement(
        [this](std::function<void()> destroy) { m_backend->vkCore->GetRetirementQueue().Retire(std::move(destroy)); });
    ImGui_ImplVulkan_SetTextureUpload([this](const std::function<void(void *)> &record, std::shared_ptr<void> resources,
                                             uint64_t bytes) {
        auto *core = m_backend->vkCore;
        auto *owner = core->GetFrameWorkOwner();
        if (core->IsShuttingDown() || (owner && !owner->IsAccepting()))
            throw std::runtime_error("Font atlas upload owner stopped before submission");
        const bool diagnostic = INXLOG_GET_LEVEL() == LOG_DEBUG;
        const auto started = diagnostic ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Construct the release owner before allocating a recording. Its
        // last reference follows this exact upload's graphics fence.
        std::function<void()> release = [resources = std::move(resources)] {};
        auto &manager = core->GetResourceManager();
        const auto commands = manager.BeginSingleTimeCommands();
        if (commands == VK_NULL_HANDLE)
            throw std::runtime_error("Failed to begin font atlas upload commands");
        try {
            record(static_cast<void *>(commands));
        } catch (...) {
            manager.DiscardSingleTimeCommands(commands);
            throw;
        }
        // Same graphics lane as every atlas consumer, through the device's
        // serialized reservation owner. No frame slot or queue-idle wait.
        (void)manager.EndSingleTimeCommandsAsync(commands, std::move(release));
        if (owner)
            (void)owner->RecordAcceptedResource(FrameWorkResource::Transfer, bytes);
        if (diagnostic) {
            const auto milliseconds =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            try {
                INXLOG_DIAGNOSTIC("[FontAtlas.Upload] bytes=", bytes, " submit_wall_ms=", milliseconds);
            } catch (...) {
                // The upload has been accepted. Diagnostics cannot turn
                // it into an apparently retryable source failure.
            }
        }
    });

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
                              rhi::FilterMode::Linear, true);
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

    const bool framed =
        !(window->Flags & ImGuiWindowFlags_ChildWindow) || (window->ChildFlags & ImGuiChildFlags_Borders);
    auto *draw = ImGui::GetWindowDrawList();
    const auto bounds = window->InnerClipRect;
    draw->PushClipRect(bounds.Min, bounds.Max, true);
    if (framed)
        theme_drawing::Fill(draw, bounds, appearance, m_dpiScale);

    const auto tileSurface = [&](const char *key, const char *tintToken, float opacity, ImVec2 tile) {
        const uint64_t texture = GetImGuiTextureId(key);
        if (texture == 0)
            return;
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
                                                     size, rhi::FilterMode::Linear, true);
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
                                                   height, rhi::FilterMode::Linear, true);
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
                patternKind == 3 ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear, true);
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
    m_retiredFonts.reset();
    io.Fonts->ClearFonts();
    io.Fonts->TexMinWidth = 2048;
    io.Fonts->TexMinHeight = 2048;
    // Captured draw lists can still upload dirty rectangles from the old
    // atlas until ImGui retires that texture on a subsequent frame.
    if (io.Fonts->TexData)
        ImFontAtlasTextureAdd(io.Fonts, io.Fonts->TexMinWidth, io.Fonts->TexMinHeight);

    float scaledSize = dpiState.fontSize * m_dpiScale;
    INXLOG_DEBUG("Loading fonts at ", scaledSize, "px (base ", dpiState.fontSize, " x scale ", m_dpiScale, ")");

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
    ImGui::GetStyle().FontSizeBase = scaledSize;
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
    publication->textureId = resource.descriptorId;
    publication->generation = resource.uploadGeneration;
    publication->requiresDisplayEncoding = resource.requiresDisplayEncoding;
    resource.publicationRetiring = std::make_shared<bool>(false);
    auto *vkCore = m_backend->vkCore;
    auto &descriptors = vkCore->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
    auto retire = [vkCore](std::function<void()> destroy) { vkCore->GetRetirementQueue().Retire(std::move(destroy)); };
    const VkDescriptorSet descriptor = ToVkDescriptorSet(resource.descriptorId);
    auto destroy = [texture = resource.texture, view = resource.externalView, descriptor,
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
        resource = {};
        return;
    }
    if (resource.residentBytes > m_textureResidency->heldBytes)
        throw std::logic_error("ImGui texture residency byte counter underflow");
    m_textureResidency->retiringBytes += resource.residentBytes;

    ImGuiTextureResource retired = std::move(resource);
    resource = {};
    auto *vkCore = m_backend->vkCore;
    auto &descriptors = vkCore->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
    vkCore->RetireGpuResource([retired = std::move(retired), residency = m_textureResidency, &descriptors]() mutable {
        const VkDescriptorSet descriptor = ToVkDescriptorSet(retired.descriptorId);
        descriptors.SetExternalUploadSource(descriptor, {});
        if (descriptor != VK_NULL_HANDLE && ImGui::GetCurrentContext() != nullptr &&
            ImGui::GetIO().BackendRendererUserData != nullptr)
            ImGui_ImplVulkan_RemoveTexture(descriptor);
        residency->heldBytes -= retired.residentBytes;
        residency->retiringBytes -= retired.residentBytes;
        retired = {};
    });
}

void InxGUI::DeferTextureRelease(ImGuiTextureResource resource)
{
    constexpr uint64_t TextureReleaseGraceFrames = 8;
    if ((!resource.texture && !resource.externalView) || resource.descriptorId == 0)
        throw std::logic_error("cannot defer an invalid ImGui texture resource");
    m_deferredTextureReleases.push_back(
        DeferredTextureRelease{std::move(resource), m_guiFrameCounter + TextureReleaseGraceFrames});
}

void InxGUI::RegisterTextureUploadWork(FrameWorkOwner &owner)
{
    auto *vkCore = m_backend->vkCore;
    FrameWorkSource source;
    source.interactive = true;
    source.observe = source.refresh = [this, vkCore] {
        if (!m_backend->pendingUploads.empty()) {
            vkCore->GetResourceManager().PollGpuUploads();
            PublishCompletedTextureUploads();
        }
    };
    source.describe = [this, vkCore, &owner] {
        FrameWorkFacts facts;
        auto &uploads = m_backend->pendingUploads;
        facts.pending = facts.observe = !uploads.empty();
        const auto &resources = vkCore->GetResourceManager();
        const auto count = uploads.size();
        for (size_t offset = 0; offset < count; ++offset) {
            const auto index = (m_nextTextureUpload + offset) % count;
            const auto &pending = uploads[index];
            facts.gpuBusy |= pending.ticket->IsPending();
            if (pending.pixels && (!facts.gpu.ready || (pending.pinned && !uploads[facts.gpu.token].pinned)) &&
                resources.CanAppendTextureUpload(
                    *pending.ticket, pending.ticket->GetResidentBytes() - pending.ticket->GetSubmittedBytes(), owner))
                facts.gpu = {index, 0, true, false};
        }
        return facts;
    };
    source.advance = [this, &owner](bool gpu, uint64_t index) {
        auto &uploads = m_backend->pendingUploads;
        if (!gpu || index >= uploads.size())
            return false;
        bool progressed = false;
        const auto count = uploads.size();
        const bool pinned = uploads[index].pinned;
        for (size_t offset = 0; offset < count && owner.Remaining(true) > 0; ++offset) {
            const auto current = (index + offset) % count;
            auto &pending = uploads[current];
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
    auto &resources = m_backend->vkCore->GetResourceManager();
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
    for (const auto &[name, resource] : m_textures_umap)
        if (resource.requiresPixelLease && resource.pixelLease.expired() &&
            std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name) ==
                m_pendingTextureRemovals.end())
            RemoveImGuiTexture(name);
    auto &uploads = m_backend->pendingUploads;
    if (uploads.empty())
        return;
    auto *vkCore = m_backend->vkCore;
    auto &resourceManager = vkCore->GetResourceManager();
    size_t writeIndex = 0;
    for (size_t index = 0; index < uploads.size(); ++index) {
        auto &pending = uploads[index];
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
                uploads[writeIndex] = std::move(pending);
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
        auto &rhiDevice = vkCore->GetDeviceContext().GetRhiDevice();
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
            m_textureNamesByDescriptor.erase(existing->second.descriptorId);
            DeferTextureRelease(std::move(existing->second));
            m_textures_umap.erase(existing);
        }

        const uint64_t residentBytes = texture->GetResidentBytes();
        if (residentBytes > std::numeric_limits<uint64_t>::max() - m_textureResidency->heldBytes) {
            ImGui_ImplVulkan_RemoveTexture(descriptor);
            throw std::overflow_error("ImGui texture residency byte counter overflow");
        }
        m_textureResidency->heldBytes += residentBytes;
        const uint64_t descriptorId = FromVkDescriptorSet(descriptor);
        ImGuiTextureResource resource;
        resource.texture = std::move(texture);
        resource.descriptorId = descriptorId;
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
        m_textureNamesByDescriptor[descriptorId] = pending.name;
        RequestFrame();
    }
    uploads.resize(writeIndex);
}

void InxGUI::BuildFrame()
{
    (void)m_editorFrameScheduler.Consume(EditorGuiFrameScheduler::Clock::now(), true);
    BuildScheduledFrame();
}

bool InxGUI::ScheduleFrameBuild(bool force)
{
    if (m_retiredFonts && m_retiredFonts->ready.load(std::memory_order_acquire))
        m_editorFrameScheduler.Request();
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

    m_hasDrawData = false;

    if (canCollectRetiredFonts) {
        // Remove fonts only as a new ImGui frame replaces cached draw data.
        if (m_retiredFonts && m_retiredFonts->ready.load(std::memory_order_acquire)) {
            for (auto *font : m_retiredFonts->fonts)
                font->OwnerAtlas->RemoveFont(font);
            m_retiredFonts.reset();
        }
        auto &pending = textlayout::GetRetiredFonts();
        if (!m_retiredFonts && !pending.empty()) {
            auto batch = std::make_shared<RetiredFontBatch>();
            batch->fonts.assign(pending.begin(), pending.end());
            m_backend->vkCore->GetRetirementQueue().Retire(
                [batch] { batch->ready.store(true, std::memory_order_release); });
            pending.clear();
            m_retiredFonts = std::move(batch);
        }
    }

    RefreshDisplayScale();

    if (!m_pendingTextureRemovals.empty()) {
        for (const auto &name : m_pendingTextureRemovals) {
            auto it = m_textures_umap.find(name);
            if (it == m_textures_umap.end())
                continue;

            m_textureNamesByDescriptor.erase(it->second.descriptorId);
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
    // Only the editor workspace installs the native shortcut host. Standalone
    // renderables and Player operate in window-local coordinates.
    if (!m_playerMode && m_editorShortcutInput && ImGui::GetFrameCount() == 0) {
        constexpr auto required = ImGuiBackendFlags_PlatformHasViewports | ImGuiBackendFlags_RendererHasViewports;
        const auto &queues = m_backend->vkCore->GetDeviceContext().GetQueueIndices();
        if ((io.BackendFlags & required) == required && queues.graphicsFamily == queues.presentFamily) {
            io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
            input.SetEditorDesktopCoordinates(true);
            io.ConfigViewportsNoTaskBarIcon = true;
            io.ConfigDockingTransparentPayload = true;
        }
    }
    const auto configFlags = io.ConfigFlags;
    auto *focus = SDL_GetKeyboardFocus();
    if (input.IsCursorHidden() && focus &&
        (focus == m_window_ptr || (configFlags & ImGuiConfigFlags_ViewportsEnable))) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        io.WantSetMousePos = false;
    }
    ImGui_ImplSDL3_NewFrame();
    io.ConfigFlags = configFlags;
    int logicalWidth = 0, logicalHeight = 0;
    if (!SDL_GetWindowSize(m_window_ptr, &logicalWidth, &logicalHeight) || logicalWidth <= 0 || logicalHeight <= 0)
        throw std::runtime_error("GUI requires a valid logical SDL window size");
    ImGui::GetIO().DisplaySize = ImVec2(static_cast<float>(logicalWidth), static_cast<float>(logicalHeight));
    ImGui_ImplVulkan_NewFrame();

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
    ImGuiContext *imguiContext = ImGui::GetCurrentContext();
    if (imguiContext != nullptr) {
        const bool hasPendingTransitions = !imguiContext->InputEventsQueue.empty();
        if (m_syntheticInputRearm.AfterBuild(hasPendingTransitions))
            m_editorFrameScheduler.Request();
    }
    ctx->BeginFrameInteractionState();
    InxGUISemantics::BeginFrame(m_guiFrameCounter);
    ImGuiBuildFrameGuard frameGuard;

    if (!m_playerMode) {
        const float kStatusBarHeight = 24.0f * m_dpiScale;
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

        ImGuiID dockspaceId = ImGui::GetID("MainDockSpace");
        bool needsDefaultLayout = (ImGui::DockBuilderGetNode(dockspaceId) == nullptr);
        RescaleDockspaceForViewport(dockspaceId, ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - kStatusBarHeight));

        ImGui::DockSpace(dockspaceId, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_None);

        if (needsDefaultLayout) {
            ImGui::DockBuilderRemoveNode(dockspaceId);
            ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodeSize(dockspaceId,
                                          ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - kStatusBarHeight));

            ImGuiID dockMain;
            ImGuiID dockRight;
            ImGui::DockBuilderSplitNode(dockspaceId, ImGuiDir_Right, 0.25f, &dockRight, &dockMain);

            ImGuiID dockTop;
            ImGuiID dockBottom;
            ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Down, 0.30f, &dockBottom, &dockTop);

            ImGuiID dockLeft;
            ImGuiID dockCenterTop;
            ImGui::DockBuilderSplitNode(dockTop, ImGuiDir_Left, 0.20f, &dockLeft, &dockCenterTop);

            const ImGuiID dockScene = dockCenterTop;

            ImGui::DockBuilderDockWindow("###hierarchy", dockLeft);
            ImGui::DockBuilderDockWindow("###inspector", dockRight);
            ImGui::DockBuilderDockWindow("###game_view", dockScene);
            ImGui::DockBuilderDockWindow("###ui_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animclip2d_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animfsm_editor", dockScene);
            ImGui::DockBuilderDockWindow("###animtimeline_editor", dockScene);
            ImGui::DockBuilderDockWindow("###particle_graph_editor", dockScene);
            ImGui::DockBuilderDockWindow("###scene_view", dockScene);
            ImGui::DockBuilderDockWindow("###console", dockBottom);
            ImGui::DockBuilderDockWindow("###project", dockBottom);

            ImGui::DockBuilderFinish(dockspaceId);
        }

        ImGui::End();
    }

    using hrc = std::chrono::high_resolution_clock;
    m_lastPanelTimesMs.clear();
    m_lastPanelSubTimesMs.clear();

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

    ImGuiWindow *activeModal = ImGui::GetTopMostPopupModal();
    const ImGuiWindowFlags activeModalFlags = activeModal != nullptr ? activeModal->Flags : ImGuiWindowFlags_None;
    if (activeModal != nullptr)
        activeModal->Flags |= ImGuiWindowFlags_Tooltip;

    frameGuard.Complete();
    ImGui::Render();
    if (activeModal != nullptr)
        activeModal->Flags = activeModalFlags;
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
        if (ImGui::GetCurrentContext()->Viewports.Size > 1) {
            auto lock = m_backend->vkCore->GetBackendContext().Queues().LockPlatformQueues();
            ImGui::UpdatePlatformWindows();
        } else {
            ImGui::UpdatePlatformWindows();
        }
    }
    const ImDrawData *drawData = ImGui::GetDrawData();
    m_hasDrawData = drawData != nullptr && drawData->Valid;
    // ImGui's full texture list can contain non-atlas user textures too. All
    // creates/updates must be submitted before frame batches reserve their
    // graphics serials; runtime captures publish their atlas edits separately.
    if (drawData && drawData->Textures)
        for (ImTextureData *texture : *drawData->Textures)
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates)
                InxGUIBackendAccess::UpdateAtlasTexture(*this, texture);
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
            if (window->DockId == 0) {
                ImGuiWindow *rootWindow = window->RootWindow != nullptr ? window->RootWindow : window;
                ImGui::FocusWindow(window);
                ImGui::BringWindowToFocusFront(rootWindow);
                BringDockTreeToDisplayFront(window);
                continue;
            }
            m_pendingDockTabSelections.push_back(selection);
            continue;
        }

        if (selection.allowDuringModal) {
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

    ImGui::FocusWindow(modal);
    ImGui::BringWindowToFocusFront(modal->RootWindow);
    ImGui::BringWindowToDisplayFront(modal);
}

void InxGUI::PrepareRuntimeFontTextures()
{
    for (ImFontAtlas *atlas : ImGui::GetCurrentContext()->FontAtlases) {
        for (ImTextureData *texture : atlas->TexList) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates)
                InxGUIBackendAccess::UpdateAtlasTexture(*this, texture);
        }
    }
}

void InxGUI::RecordCommand(rhi::CommandRecordingHandle command)
{
    const auto cmdBuf = static_cast<VkCommandBuffer>(command.native);
    ImDrawData *drawData = ImGui::GetDrawData();
    if (!m_hasDrawData || drawData == nullptr || !drawData->Valid || cmdBuf == VK_NULL_HANDLE)
        return;

    auto *vkCore = m_backend->vkCore;
    const VkExtent2D extent = vkCore->GetSwapchainExtent();
    if (extent.width == 0 || extent.height == 0 || drawData->DisplaySize.x <= 0 || drawData->DisplaySize.y <= 0)
        return;
    auto *textures = drawData->Textures;
    if (textures) {
        const auto &queues = vkCore->GetBackendContext().Queues();
        for (ImTextureData *texture : *textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates)
                throw std::logic_error("GUI texture upload reached frame recording without pre-submit publication");
            if (texture->Status == ImTextureStatus_WantDestroy) {
                const auto epoch =
                    m_atlasRetirementEpochs.try_emplace(texture, vkCore->GetLastSubmittedCompletionEpoch())
                        .first->second;
                if (epoch != rhi::InvalidSubmissionSerial && !queues.IsCompletionEpochComplete(epoch))
                    continue;
            }
            if (texture->Status == ImTextureStatus_WantDestroy)
                InxGUIBackendAccess::UpdateAtlasTexture(*this, texture);
            if (texture->Status != ImTextureStatus_WantDestroy && !m_atlasRetirementEpochs.empty())
                m_atlasRetirementEpochs.erase(texture);
        }
    }
    drawData->Textures = nullptr;
    const auto record = [&] {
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
        auto &descriptors = vkCore->GetDeviceContext().GetRhiDevice().GetDescriptorManager();
        const auto epoch = vkdebug::GetDescriptorRecordingSubmissionSerial();
        VkDescriptorSet last = VK_NULL_HANDLE;
        m_backend->platformImages.clear();
        const auto prepareImages = [&](ImDrawData *data) {
            for (ImDrawList *list : data->CmdLists) {
                for (ImDrawCmd &draw : list->CmdBuffer) {
                    if (draw.UserCallback || draw.ElemCount == 0)
                        continue;
                    const auto clip = draw.ClipRect;
                    const auto origin = data->DisplayPos;
                    if (std::max(clip.x, origin.x) >= std::min(clip.z, origin.x + data->DisplaySize.x) ||
                        std::max(clip.y, origin.y) >= std::min(clip.w, origin.y + data->DisplaySize.y))
                        continue;
                    const auto layoutId = static_cast<uint64_t>(draw.GetTexID());
                    const auto live = m_liveImageBindings.find(layoutId);
                    if (live != m_liveImageBindings.end()) {
                        auto image = std::find_if(m_resolvedFrameImages.begin(), m_resolvedFrameImages.end(),
                                                  [layoutId](const auto &entry) { return entry.first == layoutId; });
                        if (image == m_resolvedFrameImages.end()) {
                            auto frame = live->second.resolve();
                            if (frame.pixels)
                                vkCore->GetRetirementQueue().RetireAfter(epoch, [pixels = frame.pixels] {});
                            m_resolvedFrameImages.emplace_back(layoutId, std::move(frame));
                            image = std::prev(m_resolvedFrameImages.end());
                        }
                        m_imageCommandOverrides.push_back({&draw, draw.TexRef, draw.ClipRect});
                        if (image->second.textureId == 0)
                            draw.ClipRect = ImVec4(0, 0, 0, 0);
                        else
                            draw.TexRef = ImTextureRef(static_cast<ImTextureID>(image->second.textureId));
                        if (data != drawData)
                            m_backend->platformImages.push_back({&draw, draw.TexRef, draw.ClipRect});
                        if (image->second.textureId == 0)
                            continue;
                    }
                    const auto set = ToVkDescriptorSet(static_cast<uint64_t>(draw.GetTexID()));
                    if (set != last) {
                        descriptors.MarkUsed(&set, 1, epoch, cmdBuf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                        last = set;
                    }
                }
            }
        };
        prepareImages(drawData);
        const auto &viewports = ImGui::GetPlatformIO().Viewports;
        for (int i = 1; i < viewports.Size; ++i) {
            auto *data = viewports[i]->DrawData;
            if (data && data->Valid && !(viewports[i]->Flags & ImGuiViewportFlags_IsMinimized)) {
                data->Textures = nullptr; // Shared atlas updates belong to the main submission.
                prepareImages(data);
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

bool InxGUI::HasPlatformWindows() const
{
    return m_hasDrawData && ImGui::GetPlatformIO().Viewports.Size > 1;
}

void InxGUI::PresentPlatformWindows()
{
    const auto &viewports = ImGui::GetPlatformIO().Viewports;

    // Cached draw lists store stable layout IDs. Replay the exact frame images
    // selected during recording, then put those IDs back for the next frame.
    struct PlatformImages
    {
        std::vector<ImageCommandOverride> &images;
        void Swap()
        {
            for (auto &entry : images) {
                std::swap(entry.command->TexRef, entry.texture);
                std::swap(entry.command->ClipRect, entry.clip);
            }
        }
        ~PlatformImages()
        {
            Swap();
        }
    } scope{m_backend->platformImages};
    scope.Swap();
    auto *core = m_backend->vkCore;
    {
        auto lock = core->GetBackendContext().Queues().LockPlatformQueues();
        ImGui::RenderPlatformWindowsDefault();
    }
    // The backend's submissions share frame descriptors but have their own
    // fences. Finish those reads before the engine may recycle this epoch.
    for (int i = 1; i < viewports.Size; ++i) {
        if (viewports[i]->Flags & ImGuiViewportFlags_IsMinimized)
            continue;
        auto *window = ImGui_ImplVulkanH_GetWindowDataFromViewport(viewports[i]);
        if (window && window->FrameIndex < window->ImageCount) {
            const auto fence = window->Frames[window->FrameIndex].Fence;
            if (vkWaitForFences(core->GetDevice(), 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
                throw std::runtime_error("Failed to complete detached editor window rendering");
        }
    }
}

void InxGUI::Shutdown()
{
    if (m_textureUploadOwner) {
        m_textureUploadOwner->RemoveSource(m_textureUploadWorkSource);
        m_textureUploadOwner = nullptr;
    }
    auto *vkCore = m_backend ? m_backend->vkCore : nullptr;
    if (vkCore && vkCore->GetDevice() != VK_NULL_HANDLE)
        vkCore->GetDeviceContext().WaitIdleForShutdown();

    m_liveImageBindings.clear();
    m_imageCommandOverrides.clear();
    m_resolvedFrameImages.clear();
    if (m_backend)
        m_backend->pendingUploads.clear();
    m_pendingTextureUploadBytes = 0;
    for (auto &entry : m_deferredTextureReleases) {
        ReleaseTextureResource(entry.resource);
    }
    m_deferredTextureReleases.clear();
    m_pendingTextureRemovals.clear();
    m_retiredFonts.reset();
    m_atlasRetirementEpochs.clear();
    m_textureUploadGenerations.clear();
    m_failedTextureUploadVersions.clear();

    for (auto &[name, tex] : m_textures_umap) {
        (void)name;
        ReleaseTextureResource(tex);
    }
    m_textures_umap.clear();
    m_textureNamesByDescriptor.clear();

    if (m_backend) {
        for (const auto &entry : m_backend->atlasTextures) {
            ImGui_ImplVulkan_SetTextureLinearColor(ToVkDescriptorSet(entry->descriptorId), false);
            if (m_imguiContext_ptr != nullptr && entry->owner != nullptr) {
                entry->owner->SetTexID(ImTextureID_Invalid);
                entry->owner->BackendUserData = nullptr;
                entry->owner->SetStatus(ImTextureStatus_Destroyed);
            }
        }
        m_backend->atlasTextures.clear();
        m_backend->atlasAllocations.clear();
        m_backend->atlasUploadScratch.clear();
    }

    for (const auto &weak : m_textureAllocationLeases)
        if (const auto lease = weak.lock())
            lease->Release();
    m_textureAllocationLeases.clear();
    ImGui_ImplVulkan_ReleaseAtlasAllocations();

    if (vkCore)
        vkCore->FlushRetiredGpuResources();

    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();

    if (m_backend)
        m_backend->descriptorPool = VK_NULL_HANDLE;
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
                                       int width, int height, rhi::FilterMode filter, bool pinned,
                                       std::function<bool()> canPublish)
{
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("ImGui texture dimensions must be positive");
    auto cpuData = TextureDecoder::CreateRgba8(pixels, byteCount, static_cast<uint32_t>(width),
                                               static_cast<uint32_t>(height), false);
    return SubmitTextureForImGui(name, std::move(cpuData), filter, pinned, std::move(canPublish));
}

uint64_t InxGUI::SubmitTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                       rhi::FilterMode filter, bool pinned, std::function<bool()> canPublish,
                                       std::shared_ptr<FrameCpuStorageClaim> storage)
{
    return SubmitCpuTextureForImGui(name, std::move(pixels), filter, pinned, false, std::move(canPublish),
                                    std::move(storage));
}

uint64_t InxGUI::SubmitDocumentTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                               std::function<bool()> canPublish,
                                               std::shared_ptr<FrameCpuStorageClaim> storage)
{
    return SubmitCpuTextureForImGui(name, std::move(pixels), rhi::FilterMode::Linear, false, true,
                                    std::move(canPublish), std::move(storage));
}

uint64_t InxGUI::SubmitCpuTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                          rhi::FilterMode filter, bool pinned, bool displayEncoding,
                                          std::function<bool()> canPublish,
                                          std::shared_ptr<FrameCpuStorageClaim> storage)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    if (filter != rhi::FilterMode::Linear && filter != rhi::FilterMode::Nearest)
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

    rhi::SamplerDesc sampler;
    sampler.minFilter = sampler.magFilter = sampler.mipFilter = filter;
    sampler.addressU = sampler.addressV = sampler.addressW = rhi::AddressMode::ClampToEdge;
    sampler.maxLod = 0.0f;
    TextureUploadBatch upload(*pixels, sampler);
    auto ticket = m_backend->vkCore->GetResourceManager().CreateTextureUpload(upload.GetRequest());
    const uint64_t pendingBytes = ticket->GetResidentBytes();
    if (pendingBytes > std::numeric_limits<uint64_t>::max() - m_pendingTextureUploadBytes)
        throw std::overflow_error("pending ImGui texture byte counter overflow");

    m_textureUploadGenerations[name] = generation;
    m_backend->pendingUploads.push_back(PendingTextureUpload{name, generation, pinned, std::move(ticket),
                                                             displayEncoding, std::move(canPublish), std::move(storage),
                                                             std::move(pixels)});
    m_pendingTextureUploadBytes += pendingBytes;
    m_textureUploadOwner->Wake(m_textureUploadWorkSource);

    m_pendingTextureRemovals.erase(std::remove(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name),
                                   m_pendingTextureRemovals.end());
    RequestFrame();
    return generation;
}

namespace
{
std::shared_ptr<rhi::TextureResource> CreateImmediateGuiTextureResource(vk::VulkanRhiDevice &rhiDevice, int width,
                                                                        int height, uint64_t residentBytes,
                                                                        rhi::FilterMode filter)
{
    rhi::TextureDesc desc;
    desc.width = static_cast<uint32_t>(width);
    desc.height = static_cast<uint32_t>(height);
    desc.format = rhi::PixelFormat::RGBA8UNorm;
    desc.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::TransferDestination |
                 rhi::TextureUsageFlags::TransferSource;

    rhi::TextureHandle texture;
    rhi::TextureViewHandle view;
    rhi::SamplerHandle sampler;
    try {
        texture = rhiDevice.CreateTexture(desc);
        if (!texture.IsValid())
            throw std::runtime_error("Failed to allocate immediate ImGui RHI texture");
        rhi::TextureViewDesc viewDesc;
        viewDesc.texture = texture;
        viewDesc.format = desc.format;
        viewDesc.aspect = rhi::TextureAspect::Color;
        view = rhiDevice.CreateTextureView(viewDesc);
        if (!view.IsValid())
            throw std::runtime_error("Failed to allocate immediate ImGui RHI texture view");
        rhi::SamplerDesc samplerDesc;
        samplerDesc.minFilter = samplerDesc.magFilter = samplerDesc.mipFilter = filter;
        samplerDesc.addressU = samplerDesc.addressV = samplerDesc.addressW = rhi::AddressMode::ClampToEdge;
        samplerDesc.maxLod = 0.0f;
        sampler = rhiDevice.CreateSampler(samplerDesc);
        if (!sampler.IsValid())
            throw std::runtime_error("Failed to allocate immediate ImGui RHI sampler");
        return std::make_shared<rhi::TextureResource>(rhiDevice, texture, view, sampler, residentBytes, desc.format,
                                                      viewDesc);
    } catch (...) {
        rhiDevice.Release(sampler);
        rhiDevice.Release(view);
        rhiDevice.Release(texture);
        throw;
    }
}

void RecordBufferToGuiImageCopy(VkCommandBuffer cmd, VkBuffer srcBuffer, VkDeviceSize bufferOffset, VkImage dstImage,
                                uint32_t width, uint32_t height, bool memoryWriteBarrierBeforeTransfer)
{
    if (memoryWriteBarrierBeforeTransfer) {
        VkMemoryBarrier memBarrier{};
        memBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memBarrier, 0, nullptr, 0, nullptr);
    }

    VkImageMemoryBarrier toTransfer{};
    toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = dstImage;
    toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    toTransfer.srcAccessMask = 0;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &toTransfer);

    VkBufferImageCopy region{};
    region.bufferOffset = bufferOffset;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyBufferToImage(cmd, srcBuffer, dstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier toSampled = toTransfer;
    toSampled.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toSampled.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSampled.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toSampled.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &toSampled);
}
} // namespace

void InxGUIBackendAccess::UpdateAtlasTexture(InxGUI &gui, ImTextureData *tex)
{
    if (!tex || tex->Status == ImTextureStatus_OK || tex->Status == ImTextureStatus_Destroyed)
        return;

    auto &backend = *gui.m_backend;
    auto *core = backend.vkCore;
    if (!core)
        return;

    if (tex->Status == ImTextureStatus_WantDestroy) {
        if (tex->UnusedFrames < static_cast<int>(core->GetSwapchainImageCount()))
            return;
        auto it = std::find_if(backend.atlasTextures.begin(), backend.atlasTextures.end(),
                               [tex](const auto &item) { return item->owner == tex; });
        if (it != backend.atlasTextures.end()) {
            ImGui_ImplVulkan_SetTextureLinearColor(ToVkDescriptorSet((*it)->descriptorId), false);
            backend.atlasTextures.erase(it);
            tex->SetTexID(ImTextureID_Invalid);
            tex->BackendUserData = nullptr;
            tex->SetStatus(ImTextureStatus_Destroyed);
            return;
        }
        ImGui_ImplVulkan_UpdateTexture(tex);
        return;
    }

    if (tex->Status != ImTextureStatus_WantCreate && tex->Status != ImTextureStatus_WantUpdates)
        return;

    const bool create = (tex->Status == ImTextureStatus_WantCreate);
    if (tex->Format != ImTextureFormat_RGBA32 || tex->BytesPerPixel != 4 || tex->Width <= 0 || tex->Height <= 0) {
        ImGui_ImplVulkan_UpdateTexture(tex);
        return;
    }

    ManagedAtlasTexture *entry = nullptr;
    if (!create) {
        auto it = std::find_if(backend.atlasTextures.begin(), backend.atlasTextures.end(),
                               [tex](const auto &item) { return item->owner == tex; });
        if (it == backend.atlasTextures.end()) {
            ImGui_ImplVulkan_UpdateTexture(tex);
            return;
        }
        entry = it->get();
    }

    auto *owner = core->GetFrameWorkOwner();
    if (core->IsShuttingDown() || (owner && !owner->IsAccepting()))
        throw std::runtime_error("Font atlas upload owner stopped before submission");

    auto &rhiDevice = core->GetDeviceContext().GetRhiDevice();
    auto &resMgr = core->GetResourceManager();

    std::unique_ptr<ManagedAtlasTexture> createdEntry;
    if (create) {
        IM_ASSERT(tex->TexID == ImTextureID_Invalid && tex->BackendUserData == nullptr);
        const uint64_t fullBytes = static_cast<uint64_t>(tex->Width) * static_cast<uint64_t>(tex->Height) * 4u;
        auto texResource =
            CreateImmediateGuiTextureResource(rhiDevice, tex->Width, tex->Height, fullBytes, rhi::FilterMode::Linear);
        const auto descriptor =
            ImGui_ImplVulkan_AddTexture(rhiDevice.Resolve(texResource->GetSampler()),
                                        rhiDevice.Resolve(texResource->GetView()), vkrender::kShaderReadOnlyLayout);
        const uint64_t descriptorId = FromVkDescriptorSet(descriptor);
        if (descriptorId == 0)
            throw std::runtime_error("ImGui atlas descriptor allocation failed");

        auto retire = [core](std::function<void()> destroy) { core->GetRetirementQueue().Retire(std::move(destroy)); };
        auto destroy = [descriptorId, texResource, &descriptors = rhiDevice.GetDescriptorManager()] {
            descriptors.SetExternalUploadSource(ToVkDescriptorSet(descriptorId), {});
            ImGui_ImplVulkan_RemoveTexture(ToVkDescriptorSet(descriptorId));
        };
        auto allocation = std::make_shared<ImGuiTextureAllocationLease>(std::move(retire), std::move(destroy));
        createdEntry = std::make_unique<ManagedAtlasTexture>();
        createdEntry->owner = tex;
        createdEntry->resource = std::move(texResource);
        createdEntry->descriptorId = descriptorId;
        createdEntry->allocation = std::move(allocation);
        entry = createdEntry.get();
    }

    std::vector<vkrender::AtlasCopyRegion> regions;
    uint64_t totalBytes = 0;
    const void *uploadSource = nullptr;

    if (create) {
        totalBytes = static_cast<uint64_t>(tex->Width) * static_cast<uint64_t>(tex->Height) * 4u;
        uploadSource = tex->GetPixels();
        regions.push_back({0u, 0, 0, static_cast<uint32_t>(tex->Width), static_cast<uint32_t>(tex->Height)});
    } else {
        const ImTextureRect *rectPtr = nullptr;
        size_t rectCount = 0;
        ImTextureRect fallbackRect = tex->UpdateRect;
        if (!tex->Updates.empty()) {
            rectPtr = tex->Updates.Data;
            rectCount = static_cast<size_t>(tex->Updates.Size);
        } else if (fallbackRect.w > 0 && fallbackRect.h > 0) {
            rectPtr = &fallbackRect;
            rectCount = 1;
        }
        regions.reserve(rectCount);
        for (size_t i = 0; i < rectCount; ++i) {
            const auto &r = rectPtr[i];
            if (r.w == 0 || r.h == 0)
                continue;
            totalBytes = (totalBytes + 15u) & ~uint64_t{15u};
            totalBytes += static_cast<uint64_t>(r.w) * static_cast<uint64_t>(r.h) * 4u;
        }
        if (totalBytes == 0) {
            tex->Updates.resize(0);
            tex->UpdateRect = {static_cast<unsigned short>(~0u), static_cast<unsigned short>(~0u), 0, 0};
            tex->SetStatus(ImTextureStatus_OK);
            return;
        }
        auto &scratch = backend.atlasUploadScratch;
        if (scratch.size() < totalBytes)
            scratch.resize(static_cast<size_t>(totalBytes));
        uint64_t writeOffset = 0;
        for (size_t i = 0; i < rectCount; ++i) {
            const auto &r = rectPtr[i];
            if (r.w == 0 || r.h == 0)
                continue;
            writeOffset = (writeOffset + 15u) & ~uint64_t{15u};
            const size_t rowBytes = static_cast<size_t>(r.w) * 4u;
            unsigned char *dst = scratch.data() + writeOffset;
            for (int y = 0; y < static_cast<int>(r.h); ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * rowBytes,
                            tex->GetPixelsAt(static_cast<int>(r.x), static_cast<int>(r.y) + y), rowBytes);
            }
            regions.push_back({writeOffset, static_cast<int32_t>(r.x), static_cast<int32_t>(r.y),
                               static_cast<uint32_t>(r.w), static_cast<uint32_t>(r.h)});
            writeOffset += static_cast<uint64_t>(r.h) * rowBytes;
        }
        uploadSource = scratch.data();
    }

    vkrender::SubmitManagedAtlasUpload(rhiDevice, resMgr, *entry->resource, entry->descriptorId, create, regions.data(),
                                       regions.size(), uploadSource, totalBytes, entry->allocation);
    if (owner)
        (void)owner->RecordAcceptedResource(FrameWorkResource::Transfer, totalBytes);

    if (create) {
        for (auto it = backend.atlasAllocations.begin(); it != backend.atlasAllocations.end();) {
            if (it->second.expired())
                it = backend.atlasAllocations.erase(it);
            else
                ++it;
        }
        gui.m_textureAllocationLeases.erase(std::remove_if(gui.m_textureAllocationLeases.begin(),
                                                           gui.m_textureAllocationLeases.end(),
                                                           [](const auto &weak) { return weak.expired(); }),
                                            gui.m_textureAllocationLeases.end());
        backend.atlasAllocations[entry->descriptorId] = entry->allocation;
        gui.m_textureAllocationLeases.push_back(entry->allocation);
        tex->SetTexID(static_cast<ImTextureID>(entry->descriptorId));
        tex->BackendUserData = entry;
        backend.atlasTextures.push_back(std::move(createdEntry));
    }

    tex->Updates.resize(0);
    tex->UpdateRect = {static_cast<unsigned short>(~0u), static_cast<unsigned short>(~0u), 0, 0};
    tex->SetStatus(ImTextureStatus_OK);
}

uint64_t InxGUI::PublishImmediateRgba8TextureForImGui(const std::string &name, const unsigned char *pixels,
                                                      size_t byteCount, int width, int height, rhi::FilterMode filter,
                                                      bool pinned)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    if (!pixels || width <= 0 || height <= 0)
        throw std::invalid_argument(
            "Immediate ImGui texture publication requires non-null pixels and positive dimensions");
    if (filter != rhi::FilterMode::Linear && filter != rhi::FilterMode::Nearest)
        throw std::invalid_argument("ImGui texture filter must be linear or nearest");
    const uint64_t expectedBytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
    if (byteCount != expectedBytes)
        throw std::invalid_argument("Immediate ImGui RGBA8 byte count does not match width * height * 4");

    auto *vkCore = m_backend->vkCore;
    auto &rhiDevice = vkCore->GetDeviceContext().GetRhiDevice();
    auto &resMgr = vkCore->GetResourceManager();
    auto texResource = CreateImmediateGuiTextureResource(rhiDevice, width, height, expectedBytes, filter);
    auto staging = rhiDevice.AcquireStagingBuffer(expectedBytes, false);
    if (!staging)
        throw std::runtime_error("Failed to acquire staging buffer for immediate ImGui texture");
    staging->CopyFrom(pixels, expectedBytes, 0);

    VkCommandBuffer cmd = resMgr.BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE)
        throw std::runtime_error("Failed to begin single-time command buffer for immediate ImGui texture");
    RecordBufferToGuiImageCopy(cmd, staging->GetBuffer(), 0, rhiDevice.Resolve(texResource->GetTexture()),
                               static_cast<uint32_t>(width), static_cast<uint32_t>(height), false);
    auto submission = resMgr.EndSingleTimeCommandsAsync(cmd, [staging, texResource] {});
    const auto ticket = submission->GetSubmissionTicket();
    texResource->SetUploadSubmission(ticket);
    rhiDevice.SetUploadSubmission(texResource->GetTexture(), ticket);

    const uint64_t nextRevision = GetImGuiTextureVersion(name) + 1;
    auto gpuView = std::make_shared<const rhi::TextureGpuView>(name, nextRevision, texResource);
    return PublishTextureViewForImGui(name, std::move(gpuView), pinned, expectedBytes, /*displayEncoded=*/true);
}

uint64_t InxGUI::PublishComputeBufferTextureForImGui(const std::string &name,
                                                     const std::shared_ptr<rhi::ComputeBuffer> &buffer,
                                                     uint64_t byteOffset, int width, int height, rhi::FilterMode filter,
                                                     bool pinned)
{
    if (name.empty())
        throw std::invalid_argument("ImGui texture name cannot be empty");
    if (!buffer || width <= 0 || height <= 0)
        throw std::invalid_argument(
            "GPU buffer ImGui texture publication requires a valid ComputeBuffer and positive dimensions");
    if (filter != rhi::FilterMode::Linear && filter != rhi::FilterMode::Nearest)
        throw std::invalid_argument("ImGui texture filter must be linear or nearest");
    if (byteOffset % 4u != 0u)
        throw std::invalid_argument("GPU buffer ImGui texture byteOffset must be 4-byte aligned");
    const uint64_t expectedBytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
    const auto allocation = buffer->GetAllocation();
    if (!allocation || byteOffset > allocation->GetByteSize() || expectedBytes > allocation->GetByteSize() - byteOffset)
        throw std::invalid_argument("GPU ComputeBuffer range is smaller than width * height * 4");

    auto *vkCore = m_backend->vkCore;
    auto &rhiDevice = vkCore->GetDeviceContext().GetRhiDevice();
    auto &resMgr = vkCore->GetResourceManager();
    auto texResource = CreateImmediateGuiTextureResource(rhiDevice, width, height, expectedBytes, filter);

    std::vector<vk::SubmissionWait> dependencies;
    const auto lastWrite = allocation->GetLastWriteSubmission();
    if (lastWrite.IsValid()) {
        const auto wait =
            resMgr.UploadReadDependency(lastWrite, rhi::QueueRole::Graphics, VK_PIPELINE_STAGE_TRANSFER_BIT);
        if (wait.timeline != VK_NULL_HANDLE)
            dependencies.push_back(wait);
    }

    VkCommandBuffer cmd = resMgr.BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE)
        throw std::runtime_error("Failed to begin single-time command buffer for GPU buffer ImGui texture");
    RecordBufferToGuiImageCopy(cmd, rhiDevice.Resolve(allocation->GetBuffer()), byteOffset,
                               rhiDevice.Resolve(texResource->GetTexture()), static_cast<uint32_t>(width),
                               static_cast<uint32_t>(height), true);
    auto submission = resMgr.EndSingleTimeCommandsAsync(cmd, [allocation, texResource] {}, {}, dependencies);
    const auto ticket = submission->GetSubmissionTicket();
    texResource->SetUploadSubmission(ticket);
    rhiDevice.SetUploadSubmission(texResource->GetTexture(), ticket);

    const uint64_t nextRevision = GetImGuiTextureVersion(name) + 1;
    auto gpuView = std::make_shared<const rhi::TextureGpuView>(name, nextRevision, texResource);
    return PublishTextureViewForImGui(name, std::move(gpuView), pinned, expectedBytes, /*displayEncoded=*/true);
}

size_t InxGUI::GetPendingImGuiTextureUploadCount() const noexcept
{
    return m_backend ? m_backend->pendingUploads.size() : 0;
}

uint64_t InxGUI::GetAllocatedImGuiTextureUploadBytes() const noexcept
{
    if (!m_backend)
        return 0;
    uint64_t bytes = 0;
    for (const auto &pending : m_backend->pendingUploads) {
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
        ImGui_ImplVulkan_SetTextureLinearColor(ToVkDescriptorSet(existing->second.descriptorId),
                                               existing->second.requiresDisplayEncoding);
        existing->second.lastUsedFrame = m_guiFrameCounter;
        return existing->second.descriptorId;
    }

    auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    rhi::TextureDesc description;
    if (!rhiDevice.GetTextureDesc(texture->GetTexture(), description))
        throw std::logic_error("ImGui texture view requires its resident image description");
    const VkSampler sampler = rhiDevice.Resolve(texture->GetSampler());
    const VkImageView view = rhiDevice.Resolve(texture->GetView());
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
        m_textureNamesByDescriptor.erase(existing->second.descriptorId);
        DeferTextureRelease(std::move(existing->second));
        m_textures_umap.erase(existing);
    }

    const uint64_t descriptorId = FromVkDescriptorSet(descriptor);
    ImGuiTextureResource resource;
    resource.descriptorId = descriptorId;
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
    m_textureNamesByDescriptor[descriptorId] = name;
    SealTexturePublication(resource);
    m_textures_umap.emplace(name, std::move(resource));
    m_textureResidency->heldBytes += ownedBytes;
    m_pendingTextureRemovals.erase(std::remove(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), name),
                                   m_pendingTextureRemovals.end());
    if (m_hasDrawData && !m_recordingFrameImages)
        RequestFrame();
    return descriptorId;
}

std::shared_ptr<rhi::TextureReadbackTicket> InxGUI::RequestTextureReadback(const std::string &name)
{
    if (!HasImGuiTexture(name))
        throw std::invalid_argument("GUI texture readback requires a resident publication");
    const auto &resource = m_textures_umap.at(name);
    const auto texture = resource.externalView ? resource.externalView->GetTexture() : resource.texture->GetTexture();
    const auto &view = resource.externalView ? resource.externalView->GetViewDesc() : resource.texture->GetViewDesc();
    auto *vkCore = m_backend->vkCore;
    auto &device = vkCore->GetDeviceContext().GetRhiDevice();
    rhi::TextureDesc description;
    if (!device.GetTextureDesc(texture, description) || description.dimension != rhi::TextureDimension::Texture2D ||
        description.samples != rhi::SampleCount::One || view.aspect != rhi::TextureAspect::Color || view.baseMip != 0 ||
        view.baseLayer != 0 || view.layerCount != 1 ||
        !rhi::HasTextureUsage(description.usage, rhi::TextureUsageFlags::TransferSource))
        throw std::invalid_argument("GUI readback requires a single-sample transfer-source 2D base color view");

    std::shared_ptr<const void> owner = resource.externalView ? std::shared_ptr<const void>(resource.externalView)
                                                              : std::shared_ptr<const void>(resource.texture);
    return vkCore->GetResourceManager().BeginImageReadback(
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
    if (!texture->second.requiresPixelLease)
        RequestFrame();
}

bool InxGUI::HasImGuiTexture(const std::string &name) const
{
    if (m_textures_umap.find(name) == m_textures_umap.end())
        return false;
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
    for (const auto &pending : m_pendingTextureRemovals) {
        if (pending == name)
            return {};
    }
    auto it = m_textures_umap.find(name);
    if (it != m_textures_umap.end()) {
        ImGui_ImplVulkan_SetTextureLinearColor(ToVkDescriptorSet(it->second.descriptorId),
                                               it->second.requiresDisplayEncoding);
        it->second.lastUsedFrame = m_guiFrameCounter;
        const auto &resource = it->second;
        return {resource.descriptorId, resource.uploadGeneration, resource.width, resource.height};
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
    rhi::CollectRenderTextureInitialization(m_backend->renderTextureInitializations, generation);
    return id;
}

uint64_t InxGUI::PublishLiveImageForImGui(const std::string &name,
                                          std::shared_ptr<const rhi::TextureGpuView> initialView,
                                          std::function<FrameImage()> resolve,
                                          std::function<std::pair<uint64_t, uint64_t>()> revision)
{
    const auto existing = m_textures_umap.find(name);
    if (existing != m_textures_umap.end()) {
        const auto id = existing->second.descriptorId;
        auto &binding = m_liveImageBindings.at(id);
        binding.revision = std::move(revision);
        binding.lastUsedFrame = m_guiFrameCounter;
        existing->second.lastUsedFrame = m_guiFrameCounter;
        return id;
    }
    const auto id = PublishTextureViewForImGui(name, std::move(initialView), true);
    m_liveImageBindings.emplace(id,
                                LiveImageBinding{name, std::move(resolve), std::move(revision), {}, m_guiFrameCounter});
    return id;
}

bool InxGUI::ImGuiTextureNeedsDisplayEncoding(uint64_t textureId) const
{
    const auto name = m_textureNamesByDescriptor.find(textureId);
    return name != m_textureNamesByDescriptor.end() && m_textures_umap.at(name->second).requiresDisplayEncoding;
}

std::shared_ptr<rhi::RenderTexture> InxGUI::ResolveImGuiRenderTexture(uint64_t textureId) const
{
    const auto name = m_textureNamesByDescriptor.find(textureId);
    if (name == m_textureNamesByDescriptor.end())
        return nullptr;
    return m_textures_umap.at(name->second).renderTexture.lock();
}

std::shared_ptr<const ScreenUITexturePublication> InxGUI::AcquireScreenUITexturePublication(uint64_t textureId) const
{
    const auto name = m_textureNamesByDescriptor.find(textureId);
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
    if (m_backend) {
        const auto managed = m_backend->atlasAllocations.find(textureId);
        if (managed != m_backend->atlasAllocations.end()) {
            if (auto allocation = managed->second.lock()) {
                auto publication = std::make_shared<ScreenUITexturePublication>();
                publication->textureId = textureId;
                publication->allocation = std::move(allocation);
                return publication;
            }
        }
    }
    if (auto allocation = ImGui_ImplVulkan_AcquireAtlasAllocation(ToVkDescriptorSet(textureId))) {
        auto publication = std::make_shared<ScreenUITexturePublication>();
        publication->textureId = textureId;
        publication->allocation = std::move(allocation);
        return publication;
    }
    return {};
}

void InxGUI::SetImGuiTexturePixelLease(uint64_t textureId, std::weak_ptr<const void> pixelLease)
{
    const auto name = m_textureNamesByDescriptor.find(textureId);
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
    if (textureId == 0)
        return false;

    const auto owner = m_textureNamesByDescriptor.find(textureId);
    if (owner == m_textureNamesByDescriptor.end())
        return false;
    const auto resource = m_textures_umap.find(owner->second);
    if (resource == m_textures_umap.end() || resource->second.descriptorId != textureId)
        return false;
    if (std::find(m_pendingTextureRemovals.begin(), m_pendingTextureRemovals.end(), owner->second) !=
        m_pendingTextureRemovals.end())
        return false;

    ImGui_ImplVulkan_SetTextureLinearColor(ToVkDescriptorSet(textureId), resource->second.requiresDisplayEncoding);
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
    return std::any_of(m_drawTextureIds.begin(), m_drawTextureIds.end(),
                       [this, &texture](uint64_t id) { return ResolveImGuiRenderTexture(id) == texture; });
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
        m_textureNamesByDescriptor.erase(candidate->second.descriptorId);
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

} // namespace infernux
