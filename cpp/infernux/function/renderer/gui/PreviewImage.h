#pragma once

#include "../rhi/RhiReadback.h"
#include <memory>

namespace infernux
{
namespace rhi
{
class TextureGpuView;
}

// A private result of the original graphics submission. Allocation alone does
// not publish pixels; the request also checks its source generation at commit.
struct PreviewImage
{
    std::shared_ptr<const rhi::TextureGpuView> texture;
    std::shared_ptr<rhi::GraphicsSubmissionReceipt> submission;

    [[nodiscard]] bool IsComplete() const noexcept
    {
        return submission && submission->IsComplete();
    }
};
} // namespace infernux
