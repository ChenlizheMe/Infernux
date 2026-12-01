#pragma once

#include "../GpuResidency.h"
#include "../InxRenderStruct.h"
#include "../rhi/RhiBackendHost.h"
#include "../rhi/RhiRenderTexture.h"
#include "DesktopPresentationState.h"
#include "EditorGuiFrameScheduler.h"
#include "InxGUIContext.h"
#include "InxGUIRenderable.h"
#include "InxResourcePreviewer.h"
#include "ScreenUITexturePublication.h"

#include <SDL3/SDL.h>
#include <array>
#include <atomic>
#include <backends/imgui_impl_sdl3.h>
#include <functional>
#include <imgui.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux
{
namespace rhi
{
class ComputeBuffer;
}
struct TextureCpuData;
class EditorShortcutInput;
class FrameCpuStorageClaim;
class FrameWorkOwner;
struct InxGUIBackendAccess;

class InxGUI
{
    friend struct InxGUIBackendAccess;

  public:
    explicit InxGUI(rhi::RendererBackendHost *backend);
    ~InxGUI();

    void Init(SDL_Window *window);

    void SetGUIFonts(const std::string &uiFontPath, const std::string &uiCjkFontPath, const std::string &monoFontPath,
                     float fontSize);
    void InvalidateFontAsset(const std::string &path);
    float GetDisplayScale() const
    {
        return m_dpiScale;
    }
    void BuildFrame();
    [[nodiscard]] bool ScheduleFrameBuild(bool force = false);
    void BuildScheduledFrame(bool canCollectRetiredFonts = true);
    void RegisterTextureUploadWork(FrameWorkOwner &owner);
    void PublishCompletedTextureUploads();
    void CompleteInputFrame();
    void RequestFrame() noexcept;
    void RequestSyntheticInputFrame() noexcept;
    [[nodiscard]] uint64_t GetFrameCounter() const noexcept
    {
        return m_guiFrameCounter;
    }
    [[nodiscard]] uint64_t RefreshPresentationRevision();
    [[nodiscard]] bool NeedsPresentation() const noexcept
    {
        return m_desktopPresentation.NeedsPresentation();
    }
    void InvalidatePresentation() noexcept
    {
        m_desktopPresentation.Invalidate();
    }
    void AcknowledgePresentation(uint64_t revision) noexcept
    {
        m_desktopPresentation.Acknowledge(revision);
    }
    [[nodiscard]] EditorGuiFrameScheduler::Snapshot GetFrameSchedulerSnapshot() const noexcept
    {
        return m_editorFrameScheduler.Inspect();
    }

    void RecordCommand(rhi::CommandRecordingHandle command);
    void PrepareRuntimeFontTextures();
    void Shutdown();

    void SetPlayerMode(bool enabled)
    {
        m_playerMode = enabled;
    }

    [[nodiscard]] const std::unordered_map<std::string, double> &GetLastPanelTimesMs() const
    {
        return m_lastPanelTimesMs;
    }

    [[nodiscard]] const std::vector<std::string> &GetRenderableOrder() const
    {
        return m_renderableOrder;
    }

    [[nodiscard]] const std::unordered_map<std::string, std::unordered_map<std::string, double>> &
    GetLastPanelSubTimesMs() const
    {
        return m_lastPanelSubTimesMs;
    }

    void Register(const std::string &name, std::shared_ptr<InxGUIRenderable> renderable, int priority = 0);
    void Unregister(const std::string &name);
    void QueueDockTabSelection(const std::string &windowId, bool allowDuringModal = false);

    uint64_t SubmitTextureForImGui(const std::string &name, const unsigned char *pixels, size_t byteCount, int width,
                                   int height, rhi::FilterMode filter = rhi::FilterMode::Linear, bool pinned = false,
                                   std::function<bool()> canPublish = {});
    uint64_t SubmitTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                   rhi::FilterMode filter, bool pinned, std::function<bool()> canPublish,
                                   std::shared_ptr<FrameCpuStorageClaim> storage = {});
    uint64_t PublishImmediateRgba8TextureForImGui(const std::string &name, const unsigned char *pixels,
                                                  size_t byteCount, int width, int height,
                                                  rhi::FilterMode filter = rhi::FilterMode::Linear,
                                                  bool pinned = false);
    uint64_t PublishComputeBufferTextureForImGui(const std::string &name,
                                                 const std::shared_ptr<rhi::ComputeBuffer> &buffer,
                                                 uint64_t byteOffset, int width, int height,
                                                 rhi::FilterMode filter = rhi::FilterMode::Linear,
                                                 bool pinned = false);

    uint64_t PublishTextureViewForImGui(const std::string &name, std::shared_ptr<const rhi::TextureGpuView> texture,
                                        bool pinned = false, uint64_t ownedBytes = 0, bool displayEncoded = false);
    uint64_t PublishRenderTextureForImGui(const std::shared_ptr<rhi::RenderTexture> &texture,
                                          bool displayEncoded = false);
    struct FrameImage
    {
        uint64_t textureId = 0;
        std::shared_ptr<const void> pixels;
    };
    uint64_t PublishLiveImageForImGui(const std::string &name, std::shared_ptr<const rhi::TextureGpuView> initialView,
                                      std::function<FrameImage()> resolve,
                                      std::function<std::pair<uint64_t, uint64_t>()> revision);
    std::shared_ptr<rhi::TextureReadbackTicket> RequestTextureReadback(const std::string &name);
    uint64_t SubmitDocumentTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                           std::function<bool()> canPublish,
                                           std::shared_ptr<FrameCpuStorageClaim> storage = {});
    std::shared_ptr<rhi::RenderTexture> ResolveImGuiRenderTexture(uint64_t textureId) const;

    void SupersedePendingImGuiTextureUploads(const std::string &name);
    void RemoveImGuiTexture(const std::string &name);
    bool HasImGuiTexture(const std::string &name) const;
    uint64_t GetImGuiTextureId(const std::string &name);
    void SetEditorIconsDirectory(const std::string &path);
    uint64_t GetEditorIconId(const std::string &name);
    [[nodiscard]] ImGuiTexturePublication GetImGuiTexturePublication(const std::string &name);
    bool TouchImGuiTextureId(uint64_t textureId);
    std::shared_ptr<const ScreenUITexturePublication> AcquireScreenUITexturePublication(uint64_t textureId) const;
    void SetImGuiTexturePixelLease(uint64_t textureId, std::weak_ptr<const void> pixelLease);
    bool ImGuiTextureNeedsDisplayEncoding(uint64_t textureId) const;
    [[nodiscard]] bool IsTextureReferencedByCurrentDrawData(uint64_t textureId) const;
    [[nodiscard]] bool
    IsRenderTextureReferencedByCurrentDrawData(const std::shared_ptr<rhi::RenderTexture> &texture) const;
    [[nodiscard]] uint64_t GetImGuiTextureVersion(const std::string &name) const;
    [[nodiscard]] uint64_t GetFailedImGuiTextureVersion(const std::string &name) const;

    void SetImGuiTextureBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimImGuiTextureBudget();
    [[nodiscard]] uint64_t GetImGuiTextureBudgetBytes() const noexcept
    {
        return m_textureBudgetBytes;
    }
    [[nodiscard]] uint64_t GetImGuiTextureResidentBytes() const noexcept
    {
        return m_textureResidency->heldBytes;
    }
    [[nodiscard]] size_t GetImGuiTextureEntryCount() const noexcept
    {
        return m_textures_umap.size();
    }
    [[nodiscard]] size_t GetPendingImGuiTextureUploadCount() const noexcept;
    [[nodiscard]] uint64_t GetPendingImGuiTextureUploadBytes() const noexcept
    {
        return m_pendingTextureUploadBytes;
    }
    [[nodiscard]] uint64_t GetAllocatedImGuiTextureUploadBytes() const noexcept;
    [[nodiscard]] uint64_t GetSubmittedImGuiTextureUploadCount() const noexcept
    {
        return m_submittedTextureUploadCount;
    }
    [[nodiscard]] uint64_t GetCompletedImGuiTextureUploadCount() const noexcept
    {
        return m_completedTextureUploadCount;
    }
    [[nodiscard]] uint64_t GetAsyncImGuiTextureUploadCount() const noexcept
    {
        return m_asyncTextureUploadCount;
    }
    [[nodiscard]] uint64_t GetImGuiTextureEvictionCount() const noexcept
    {
        return m_textureEvictionCount;
    }
    [[nodiscard]] uint64_t GetScheduledTextureReleaseBytes() const noexcept;
    [[nodiscard]] GpuEvictionCandidate PeekOldestImGuiTextureEvictable() const noexcept;
    [[nodiscard]] uint64_t EvictOldestImGuiTexture();

    ResourcePreviewManager &GetResourcePreviewManager()
    {
        return m_resourcePreviewManager;
    }

  private:
    struct BackendState;
    struct PendingTextureUpload;
    void DrawThemeSurface();
    uint64_t SubmitCpuTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                      rhi::FilterMode filter, bool pinned, bool displayEncoding,
                                      std::function<bool()> canPublish, std::shared_ptr<FrameCpuStorageClaim> storage);
    [[nodiscard]] bool RetireStaleTextureUpload(PendingTextureUpload &pending);
    void FailTextureUpload(PendingTextureUpload &pending, const char *error);
    bool AppendTextureUpload(PendingTextureUpload &pending, FrameWorkOwner &owner);
    void RefreshDisplayScale();
    bool ReloadGUIFont();

    struct ImGuiTextureResource
    {
        std::shared_ptr<rhi::TextureResource> texture;
        uint64_t descriptorId = 0;
        uint64_t residentBytes = 0;
        uint64_t lastUsedFrame = 0;
        uint64_t uploadGeneration = 0;
        int width = 0;
        int height = 0;
        bool pinned = false;
        bool requiresDisplayEncoding = false;
        std::shared_ptr<const rhi::TextureGpuView> externalView;
        std::weak_ptr<rhi::RenderTexture> renderTexture;
        std::shared_ptr<const ScreenUITexturePublication> publication;
        bool requiresPixelLease = false;
        std::weak_ptr<const void> pixelLease;
        mutable std::weak_ptr<const ScreenUITexturePublication> pixelPublication;
        std::shared_ptr<bool> publicationRetiring;

        [[nodiscard]] rhi::SubmissionTicket GetUploadSubmission() const noexcept
        {
            return externalView ? externalView->GetUploadSubmission() : texture->GetUploadSubmission();
        }
    };

    struct DeferredTextureRelease
    {
        ImGuiTextureResource resource;
        uint64_t releaseFrame = 0;
    };

    rhi::RendererBackendHost *m_backendHost = nullptr;
    std::unique_ptr<BackendState> m_backend;
    std::array<std::vector<uint32_t>, 2> m_shaderBytecode;
    SDL_Window *m_window_ptr = nullptr;
    ImGuiContext *m_imguiContext_ptr = nullptr;
    std::unique_ptr<InxGUIContext> m_guiContext;
    float m_dpiScale = 1.0f;

    std::unordered_map<std::string, std::shared_ptr<InxGUIRenderable>> m_renderables_umap;
    std::shared_ptr<EditorShortcutInput> m_editorShortcutInput;
    std::vector<std::string> m_renderableOrder;
    std::unordered_map<std::string, int> m_renderablePriorities;
    struct PendingDockTabSelection
    {
        std::string windowId;
        bool allowDuringModal = false;
    };
    std::vector<PendingDockTabSelection> m_pendingDockTabSelections;
    std::unordered_map<std::string, double> m_lastPanelTimesMs;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> m_lastPanelSubTimesMs;
    std::unordered_map<std::string, ImGuiTextureResource> m_textures_umap;
    std::string m_editorIconsDirectory;
    std::unordered_map<std::string, std::string> m_editorIconTextures;
    std::unordered_map<uint64_t, std::string> m_textureNamesByDescriptor;
    std::unordered_map<std::string, uint64_t> m_textureUploadGenerations;
    std::unordered_map<std::string, uint64_t> m_failedTextureUploadVersions;
    FrameWorkOwner *m_textureUploadOwner = nullptr;
    uint64_t m_textureUploadWorkSource = 0;
    size_t m_nextTextureUpload = 0;
    std::vector<std::string> m_pendingTextureRemovals;
    std::vector<DeferredTextureRelease> m_deferredTextureReleases;
    struct RetiredFontBatch
    {
        std::vector<ImFont *> fonts;
        std::atomic<bool> ready{false};
    };
    std::shared_ptr<RetiredFontBatch> m_retiredFonts;
    std::unordered_map<ImTextureData *, rhi::SubmissionSerial> m_atlasRetirementEpochs;
    uint64_t m_guiFrameCounter = 0;
    uint64_t m_textureBudgetBytes = 128ULL * 1024ULL * 1024ULL;
    struct TextureResidency
    {
        uint64_t heldBytes = 0;
        uint64_t retiringBytes = 0;
    };
    std::shared_ptr<TextureResidency> m_textureResidency = std::make_shared<TextureResidency>();
    uint64_t m_pendingTextureUploadBytes = 0;
    uint64_t m_submittedTextureUploadCount = 0;
    uint64_t m_completedTextureUploadCount = 0;
    uint64_t m_asyncTextureUploadCount = 0;
    uint64_t m_textureEvictionCount = 0;
    ResourcePreviewManager m_resourcePreviewManager;
    bool m_playerMode = false;
    uint64_t m_surfaceGrainUpload = 0;
    uint64_t m_surfaceHexUpload = 0;
    std::array<uint64_t, 4> m_surfacePatternUploads{};
    ImFont *m_uiFont = nullptr;
    bool m_hasDrawData = false;
    std::vector<uint64_t> m_drawTextureIds;
    std::vector<const ImTextureData *> m_drawManagedTextures;
    bool m_presentationGeometryMismatch = false;
    bool m_recordingFrameImages = false;
    struct LiveImageBinding
    {
        std::string name;
        std::function<FrameImage()> resolve;
        std::function<std::pair<uint64_t, uint64_t>()> revision;
        std::pair<uint64_t, uint64_t> observedRevision{};
        uint64_t lastUsedFrame = 0;
    };
    struct ImageCommandOverride
    {
        ImDrawCmd *command;
        ImTextureRef texture;
        ImVec4 clip;
    };
    std::unordered_map<uint64_t, LiveImageBinding> m_liveImageBindings;
    std::vector<ImageCommandOverride> m_imageCommandOverrides;
    std::vector<std::pair<uint64_t, FrameImage>> m_resolvedFrameImages;
    EditorGuiInputRearmBudget m_syntheticInputRearm;
    EditorGuiFrameScheduler m_editorFrameScheduler;
    DesktopPresentationState m_desktopPresentation;

    void IndexDrawDataTextures();
    void ApplyPendingDockTabSelections();
    void PromoteActiveModal();
    void DeferTextureRelease(ImGuiTextureResource resource);
    void ReleaseTextureResource(ImGuiTextureResource &resource);
    void SealTexturePublication(ImGuiTextureResource &resource);
    std::vector<std::weak_ptr<ImGuiTextureAllocationLease>> m_textureAllocationLeases;
};

} // namespace infernux
