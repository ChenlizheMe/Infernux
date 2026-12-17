#pragma once

#include "RhiBackendContext.h"
#include "RhiCommand.h"
#include "RhiDevice.h"
#include "RhiPresentation.h"
#include "RhiRenderHost.h"
#include "RhiSubmission.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace infernux::rhi
{

class RendererBackendHost;

/// Version of the backend boundary. A backend module reports the version it was
/// built against so a stale plugin is rejected instead of silently linking
/// against a different engine ABI.
inline constexpr uint32_t kBackendApiVersion = 2;

/// Startup values that describe the process, not a graphics API. Validation,
/// queue policy and other backend knobs stay inside the backend module.
struct ComputeBackendInit
{
    std::string pipelineCacheDirectory;
};

/// Graphical backend startup. The window is opaque to the engine: the backend
/// creates the surface, device and queues, and the renderer host only consumes
/// the initialized device afterwards.
struct BackendInit
{
    void *nativeWindow = nullptr;
    /// Pre-created RHI device for platform layers that own device creation
    /// (the Web Player receives it from JavaScript). Desktop backends leave it
    /// null and create the device themselves.
    void *nativeDevice = nullptr;
    /// Platform-owned presentation surface (wgpu::Surface today). Vulkan
    /// creates its surface from nativeWindow and ignores this field.
    void *nativeSurface = nullptr;
    uint32_t presentationWidth = 0;
    uint32_t presentationHeight = 0;
    PixelFormat presentationFormat = PixelFormat::Undefined;
    std::string applicationName = "Infernux App";
    std::string engineName = "Infernux";
    std::string pipelineCacheDirectory;
    uint32_t framesInFlight = 2;
};

/// Owns the device and compute services of one graphics backend. The engine
/// keeps exactly this handle: backend lifetime, device access and renderer-host
/// creation are requested through it, so engine sources never include a
/// backend header or branch on a backend macro.
class Backend : public BackendContext
{
  public:
    ~Backend() override = default;

    /// Bring up the graphical device and window surface. Called once, after the
    /// platform window exists and before the renderer host prepares pipelines.
    [[nodiscard]] virtual bool Initialize(const BackendInit &init) = 0;

    /// Replace the window surface after a swapchain loss or platform surface
    /// reset. The device and queues stay alive.
    [[nodiscard]] virtual bool RecreateSurface(void *nativeWindow) = 0;

    /// Release the window surface while keeping device queues alive. Used when
    /// the platform window is suspended before the engine shuts down.
    virtual void ReleaseSurface() = 0;

    [[nodiscard]] virtual Device &GetDevice() = 0;

    /// Create the backend-neutral Player renderer host.
    ///
    /// This is the host a Player runtime should use: it exposes only the
    /// device/lifecycle/presentation contract shared by Vulkan and WebGPU.
    /// `CreateEditorRenderHost` remains transitional for the desktop editor,
    /// which still needs pipelines, previews and picking services.
    [[nodiscard]] virtual std::unique_ptr<RenderHost> CreateRenderHost(int framesInFlight) = 0;

    /// Create the full desktop editor renderer host (Vulkan today). Other
    /// backends return nullptr; they only need to implement the neutral host.
    /// Defined out of line so this interface does not include the editor host.
    [[nodiscard]] virtual std::unique_ptr<RendererBackendHost> CreateEditorRenderHost(int framesInFlight);

    /// Bring up device and compute services without a presentation surface.
    [[nodiscard]] virtual bool InitializeCompute(const ComputeBackendInit &init) = 0;

    /// Create the backend's window presentation. Backends without an
    /// initialized surface may return nullptr.
    [[nodiscard]] virtual std::unique_ptr<Presentation> CreatePresentation()
    {
        return nullptr;
    }

    /// Block until device work submitted through this backend has completed.
    /// Render hosts borrow this because idle is a queue/device property, not a
    /// property of the renderer contract.
    virtual void WaitIdle() = 0;

    /// Submit one backend-encoded graphics recording on the backend's graphics
    /// queue. The recorder receives a neutral encoder; the backend owns command
    /// buffers, queue synchronization and completion bookkeeping.
    ///
    /// The first Vulkan implementation is synchronous (submit + fence wait) so
    /// the neutral host can validate the contract. Async frame-slot submission
    /// moves behind this same interface without changing callers.
    using GraphicsRecorder = std::function<void(const CommandEncoder &)>;
    [[nodiscard]] virtual SubmissionTicket SubmitGraphics(const GraphicsRecorder &record,
                                                          std::shared_ptr<void> retained = {},
                                                          std::shared_ptr<WorkCompletionReceipt> receipt = {}) = 0;

    /// Wait for a previously submitted graphics ticket. Returns false on
    /// timeout or if the backend cannot observe that ticket.
    [[nodiscard]] virtual bool WaitSubmission(SubmissionTicket ticket, uint64_t timeoutNanoseconds) = 0;

    /// Drop the presentation surface while keeping device queues alive. Used by
    /// the host when its window is torn down before the engine.
    virtual void ReleasePresentation() = 0;
};

/// Implemented by the backend module selected for this build: the Vulkan
/// backend on desktop, the WebGPU backend inside the Web Player. The engine
/// links one definition of this symbol, which is how backend selection stays a
/// link/build decision instead of an #ifdef in engine code.
[[nodiscard]] std::unique_ptr<Backend> CreateBackend();

} // namespace infernux::rhi
