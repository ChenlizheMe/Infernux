#pragma once

#include "RhiHandles.h"
#include "RhiTypes.h"

#include <cstdint>
#include <memory>

namespace infernux::rhi
{

class RenderTexture;

struct PresentationInfo
{
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat format = PixelFormat::Undefined;
    bool valid = false;
};

/// Backend-neutral swapchain/presentation contract.
///
/// The host composes a screen-sized `RenderTexture` in the surface format and
/// hands it to Present. Surface creation/recreation, image acquisition and
/// queue synchronization stay inside the backend.
class Presentation
{
  public:
    virtual ~Presentation() = default;

    [[nodiscard]] virtual PresentationInfo GetInfo() const = 0;
    [[nodiscard]] virtual bool Resize(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual bool Present(const std::shared_ptr<RenderTexture> &source) = 0;
    virtual void Suspend() = 0;
};

} // namespace infernux::rhi
