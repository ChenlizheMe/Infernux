#pragma once

#include <cstdint>
#include <memory>

namespace infernux::rhi
{

class Device;
class RenderTexture;
struct RenderTextureDesc;

/// Backend-neutral renderer-host lifecycle.
///
/// The full desktop renderer host also owns pipelines, previews and editor
/// services. Those are not part of the unified contract: a WebGPU host
/// implements only what a Player needs, and the engine keeps the richer
/// `RendererBackendHost` behind the editor until the neutral Player runtime is
/// migrated. Keeping this base small is what lets both backends answer the same
/// lifetime, device and presentation questions.
class RenderHost
{
  public:
    virtual ~RenderHost() = default;

    [[nodiscard]] virtual Device &GetRhiDevice() = 0;
    [[nodiscard]] virtual const Device &GetRhiDevice() const = 0;
    [[nodiscard]] virtual bool IsInitialized() const noexcept = 0;
    virtual void WaitIdle() = 0;

    virtual void SetWindowSize(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual bool RefreshPresentationSize() = 0;
    virtual void SuspendPresentation() = 0;

    /// Create a persistent offscreen target on this host's device. Backends
    /// that do not expose target creation return nullptr; the Player runtime
    /// only calls this through the neutral host contract.
    [[nodiscard]] virtual std::shared_ptr<RenderTexture> CreateRenderTexture(const RenderTextureDesc &)
    {
        return {};
    }
};

} // namespace infernux::rhi
