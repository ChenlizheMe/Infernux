#pragma once

#include "rhi/RhiCapabilities.h"
#include <function/resources/InxTexture/InxTexture.h>

#include <optional>

namespace infernux
{

/// Decode a block-compressed 2D texture into RGBA8 mip levels for RHI adapters
/// whose enabled device capabilities do not support native BC sampling.
[[nodiscard]] std::optional<TextureCpuData> DecodeBcTextureToRgba8(const TextureCpuData &source);

/// Return nullptr on invalid/unsupported compressed input, or either &source or
/// &decodedStorage depending on whether the target RHI device supports the format.
[[nodiscard]] const TextureCpuData *ResolveCompatibleTextureCpuData(const TextureCpuData &source,
                                                                    const rhi::DeviceCaps &capabilities,
                                                                    std::optional<TextureCpuData> &decodedStorage);

} // namespace infernux
