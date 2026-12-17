#pragma once

#include <function/renderer/rhi/RhiComputeQueue.h>
#include <function/renderer/rhi/RhiRenderHost.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace infernux
{

class RhiSceneRenderer;
class RhiRenderGraph;
class SceneDepthResolveCache;
class FullscreenRenderer;
class FullscreenPipeline;
class FullscreenRendererHost;
class RhiScreenUIRenderer;
struct FullscreenParameters;
struct FullscreenViewResources;
struct GraphCommandDesc;
struct MaterialPassPipelineDescriptor;
struct RasterPassDescription;
namespace rhi
{
class GraphicsCommandEncoder;
class TextureResource;
}
struct RhiSceneTextureCallbacks;
struct RenderGraphDescription;
struct RenderViewPlan;
namespace rhi
{
class Backend;
class ComputeQueue;
class RenderTexture;
class TextureResource;
struct RenderTextureDesc;
struct TextureUploadRequest;
}

/// Backend-neutral Player renderer host.
///
/// Owns the shared scene renderer and the device-backed resources a Player
/// frame needs. It deliberately exposes only `rhi::RenderHost` plus the scene
/// renderer it owns; editor pipelines, previews and picking stay in the
/// desktop editor host until those services are ported.
///
/// Current state: device, residency and lifecycle are wired. Frame submission
/// (view scheduling, screen composition and present) is the next migration step;
/// see docs/development/rhi-backend.md.
class NeutralRenderHost final : public rhi::RenderHost
{
  public:
    NeutralRenderHost(rhi::Backend &backend, std::function<void()> waitIdle);
    ~NeutralRenderHost() override;

    NeutralRenderHost(const NeutralRenderHost &) = delete;
    NeutralRenderHost &operator=(const NeutralRenderHost &) = delete;

    /// Create device-backed renderer resources. Safe to call once.
    [[nodiscard]] bool Initialize();

    /// Attach the shared scene renderer. The caller supplies the texture
    /// upload/resolve hooks owned by the engine asset system; the host stays
    /// independent of project/asset lifecycle.
    [[nodiscard]] bool InitializeSceneRenderer(const RhiSceneTextureCallbacks &callbacks);

    [[nodiscard]] rhi::Device &GetRhiDevice() override;
    [[nodiscard]] const rhi::Device &GetRhiDevice() const override;
    [[nodiscard]] bool IsInitialized() const noexcept override;
    void WaitIdle() override;
    void SetWindowSize(uint32_t width, uint32_t height) override;
    [[nodiscard]] bool RefreshPresentationSize() override;
    void SuspendPresentation() override;

    [[nodiscard]] RhiSceneRenderer *SceneRenderer() noexcept
    {
        return m_sceneRenderer.get();
    }

    [[nodiscard]] std::shared_ptr<FullscreenRendererHost> FullscreenHost() const noexcept
    {
        return m_fullscreenHost;
    }

    /// Optional screen/world UI consumer recorded by ExecuteSceneView. The
    /// owner (PlayerRenderRuntime) keeps the renderer alive for the host.
    void SetScreenUIRenderer(RhiScreenUIRenderer *ui) noexcept
    {
        m_screenUI = ui;
    }

    /// Optional extra recording for authored commands (ray pages, particles,
    /// custom UI). Called after the shared scene renderer recorded its part.
    using SceneRecordHook = std::function<void(const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                                               const rhi::RasterPassDescription &,
                                               const MaterialPassPipelineDescriptor &,
                                               const rhi::TextureResource *sunShadowMask)>;
    void SetSceneRecordHook(SceneRecordHook hook);

    /// Create a persistent offscreen target on the backend device.
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture>
    CreateRenderTexture(const rhi::RenderTextureDesc &description) override;

    /// Upload CPU texture data with neutral RHI commands. Used as the default
    /// upload hook when the caller does not provide an asset-system uploader.
    [[nodiscard]] std::shared_ptr<rhi::TextureResource>
    UploadTexture(const rhi::TextureUploadRequest &request);

    /// Submit one neutral compute recording through the backend's compute host.
    /// This is the first half of Player frame submission; graphics submission
    /// follows once the neutral frame queue lands.
    [[nodiscard]] rhi::SubmissionTicket SubmitCompute(const rhi::ComputeQueue::Recorder &record,
                                                      rhi::ComputeSubmissionResources resources = {});
    void WaitCompute(rhi::SubmissionTicket ticket);

    /// Submit one neutral graphics recording through the backend's graphics
    /// queue. Vulkan currently completes synchronously; the contract is the
    /// same async interface a WebGPU frame queue will implement.
    [[nodiscard]] rhi::SubmissionTicket SubmitGraphics(const std::function<void(const rhi::CommandEncoder &)> &record);

    /// Compile and execute one authored graph into `output`. This is the first
    /// end-to-end neutral frame path: graph application, resource
    /// initialization, recording and submission all go through RHI contracts.
    [[nodiscard]] bool ExecuteGraph(const RenderGraphDescription &description,
                                    const std::shared_ptr<rhi::RenderTexture> &output);

    /// One view in a neutral frame. The graph stays owned by the caller; the
    /// host keeps the compiled per-view state.
    struct FrameView
    {
        uint64_t viewId = 0;
        std::shared_ptr<const RenderGraphDescription> graph;
        std::shared_ptr<rhi::RenderTexture> output;
    };

    /// Execute views in scheduled order with per-view compiled graphs. Reads
    /// and writes come from each compiled graph, so the shared view scheduler
    /// can order producers before consumers instead of relying on declaration
    /// order.
    [[nodiscard]] bool ExecuteFrame(const std::vector<FrameView> &views);

    /// View ids in the order used by the last successful ExecuteFrame. Empty
    /// until a frame executes; useful for diagnostics and tests.
    [[nodiscard]] const std::vector<uint64_t> &LastViewOrder() const noexcept
    {
        return m_lastViewOrder;
    }

    /// Wait for the frame submission produced by ExecuteGraph/ExecuteFrame.
    [[nodiscard]] bool WaitFrame(uint64_t timeoutNanoseconds = std::numeric_limits<uint64_t>::max());

    /// Record one captured scene view through the shared RhiSceneRenderer and
    /// submit it with the neutral frame ticket. This is the Player scene path
    /// shared by desktop and Web once the host owns the frame loop.
    [[nodiscard]] bool ExecuteSceneView(const RenderViewPlan &plan,
                                        const std::shared_ptr<rhi::RenderTexture> &output);

    /// Compose `source` into `target` with a caller-prepared fullscreen
    /// pipeline (screen blit / display encode). The pipeline and its
    /// parameters belong to the Player runtime; the host owns the recording
    /// and submission.
    [[nodiscard]] bool Composite(const std::shared_ptr<rhi::RenderTexture> &source,
                                 const std::shared_ptr<rhi::RenderTexture> &target,
                                 const FullscreenPipeline &pipeline, const FullscreenParameters &parameters,
                                 const FullscreenViewResources &resources);

  private:
    rhi::Backend &m_backend;
    rhi::Device &m_device;
    std::function<void()> m_waitIdle;
    std::unique_ptr<RhiSceneRenderer> m_sceneRenderer;
    RhiScreenUIRenderer *m_screenUI = nullptr;
    SceneRecordHook m_sceneRecordHook;
    std::unique_ptr<FullscreenRenderer> m_presentRenderer;
    std::shared_ptr<FullscreenRendererHost> m_fullscreenHost;
    std::unordered_map<uint64_t, std::unique_ptr<RhiRenderGraph>> m_viewGraphs;
    std::unordered_map<uint64_t, std::unique_ptr<SceneDepthResolveCache>> m_viewDepthPrograms;
    std::vector<uint64_t> m_lastViewOrder;
    rhi::SubmissionTicket m_lastFrameTicket;
    std::vector<rhi::SubmissionTicket> m_pendingFrameTickets;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_targetSequence = 0;
    bool m_initialized = false;
};

} // namespace infernux
