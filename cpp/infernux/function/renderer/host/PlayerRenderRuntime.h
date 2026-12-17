#pragma once

#include <function/renderer/rhi/RhiTypes.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>

namespace infernux
{

class NeutralRenderHost;
class RenderPipelineCallback;
struct RenderWorldPublication;
class FullscreenPipeline;
class FullscreenPipelineCache;
class FullscreenProgram;
class RhiScreenUIRenderer;
struct FullscreenParameters;
struct FullscreenViewResources;
struct RhiSceneTextureCallbacks;
struct GraphCommandDesc;
struct MaterialPassPipelineDescriptor;
namespace rhi
{
class GraphicsCommandEncoder;
class TextureResource;
struct RasterPassDescription;
}

namespace rhi
{
class Presentation;
class RenderTexture;
}

/// Player-side frame orchestration on top of NeutralRenderHost.
///
/// Both the desktop Player and the Web host should call this entry instead of
/// owning a scene renderer and graph map directly. Capture still goes through
/// the shared `CaptureRenderWorldViews` callback contract; screen composition
/// and presentation are added incrementally.
class PlayerRenderRuntime final
{
  public:
    explicit PlayerRenderRuntime(NeutralRenderHost &host, rhi::Presentation *presentation = nullptr);
    ~PlayerRenderRuntime();

    /// Initialize the shared scene renderer (if the host does not have one) and
    /// the screen UI renderer. Hosts should call this once at startup.
    [[nodiscard]] bool Initialize(const RhiSceneTextureCallbacks &callbacks);

    void SetScreenTarget(std::shared_ptr<rhi::RenderTexture> target);
    [[nodiscard]] const std::shared_ptr<rhi::RenderTexture> &ScreenTarget() const noexcept
    {
        return m_screenTarget;
    }
    /// Create the screen target from PresentationInfo (extent and format).
    [[nodiscard]] bool EnsureScreenTarget();
    /// Create the scene target (views render here before screen composition).
    [[nodiscard]] bool EnsureSceneTarget();
    [[nodiscard]] const std::shared_ptr<rhi::RenderTexture> &SceneTarget() const noexcept
    {
        return m_sceneTarget;
    }
    /// Resize presentation and both targets from the surface extent.
    [[nodiscard]] bool Resize(uint32_t width, uint32_t height);
    /// The host injects its render-pipeline capture (ScriptableRenderContext /
    /// RenderPipelineCallback). Keeping it a callback avoids coupling the
    /// runtime to a specific pipeline implementation.
    using CaptureCallback = std::function<bool(RenderWorldPublication &, const RenderWorldPublication *)>;
    void SetCaptureCallback(CaptureCallback capture);

    [[nodiscard]] bool SubmitFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous);
    /// Capture with the shared scene renderer's services and fullscreen cache.
    [[nodiscard]] bool CaptureFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                    RenderPipelineCallback &pipeline);
    /// One-call host frame: capture, execute, compose and present.
    [[nodiscard]] bool RunFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                RenderPipelineCallback &pipeline);
    /// Consume the latest display publication for a world and run one frame.
    [[nodiscard]] bool RunPublishedFrame(uint64_t worldId, RenderPipelineCallback &pipeline);
    [[nodiscard]] bool WaitFrame(uint64_t timeoutNanoseconds = std::numeric_limits<uint64_t>::max());
    [[nodiscard]] bool Present();

    /// Prepare the screen blit/display-encode pipeline from a compiled
    /// fullscreen program. The host supplies the device/frame resources.
    [[nodiscard]] bool PrepareScreenComposition(std::shared_ptr<const FullscreenProgram> program,
                                                rhi::PixelFormat targetFormat);
    [[nodiscard]] bool ComposeScreen(const std::shared_ptr<rhi::RenderTexture> &source);
    [[nodiscard]] bool ComposeScreen(const std::shared_ptr<rhi::RenderTexture> &source,
                                     const FullscreenViewResources &resources);

    /// Create the shared screen/world UI renderer and attach it to the host.
    [[nodiscard]] bool InitializeScreenUI();

    /// Extend authored scene recording (ray pages, particles, custom UI) after
    /// the shared scene renderer recorded its part.
    using SceneRecordHook = std::function<void(const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                                               const rhi::RasterPassDescription &,
                                               const MaterialPassPipelineDescriptor &,
                                               const rhi::TextureResource *sunShadowMask)>;
    void SetSceneRecordHook(SceneRecordHook hook);
    [[nodiscard]] bool HasScreenComposition() const noexcept
    {
        return m_screenPipeline != nullptr && m_screenParameters != nullptr;
    }

  private:
    NeutralRenderHost &m_host;
    rhi::Presentation *m_presentation = nullptr;
    std::shared_ptr<rhi::RenderTexture> m_screenTarget;
    std::shared_ptr<rhi::RenderTexture> m_sceneTarget;
    CaptureCallback m_capture;
    std::shared_ptr<FullscreenPipelineCache> m_screenPipelineCache;
    std::shared_ptr<FullscreenPipelineCache> m_capturePipelineCache;
    std::shared_ptr<FullscreenPipeline> m_screenPipeline;
    std::unique_ptr<FullscreenParameters> m_screenParameters;
    std::unique_ptr<RhiScreenUIRenderer> m_screenUI;
};

} // namespace infernux
