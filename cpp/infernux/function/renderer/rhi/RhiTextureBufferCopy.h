#pragma once

#include "RhiCommand.h"
#include <algorithm>
#include <optional>

namespace infernux::rhi
{

struct TextureBufferCopyLayout
{
    uint32_t mipWidth;
    uint32_t mipHeight;
    uint32_t rowBytes;
    uint32_t rowStride;
};

/// Validate the logical 2D copy before the backend chooses its native row layout.
[[nodiscard]] inline std::optional<TextureBufferCopyLayout>
PrepareTextureBufferCopy(const TextureDesc &texture, BufferUsageFlags usage, uint64_t bufferBytes,
                         const TextureBufferCopyRegion &region, bool toBuffer) noexcept
{
    const auto textureUsage = toBuffer ? TextureUsageFlags::TransferSource : TextureUsageFlags::TransferDestination;
    const auto bufferUsage = toBuffer ? BufferUsageFlags::TransferDestination : BufferUsageFlags::TransferSource;
    if (texture.dimension != TextureDimension::Texture2D || texture.samples != SampleCount::One ||
        !HasTextureUsage(texture.usage, textureUsage) || !HasBufferUsage(usage, bufferUsage) ||
        region.textureMip >= 32 || region.textureMip >= texture.mipLevels ||
        region.textureLayer >= texture.depthOrLayers || region.bufferOffset > bufferBytes ||
        !region.Fits(texture.format, bufferBytes - region.bufferOffset))
        return std::nullopt;

    const auto mipWidth = std::max(1u, texture.width >> region.textureMip);
    const auto mipHeight = std::max(1u, texture.height >> region.textureMip);
    const auto rowBytes = uint64_t{region.width} * TextureBufferCopyRegion::TexelBytes(texture.format);
    if (region.textureX > mipWidth || region.width > mipWidth - region.textureX || region.textureY > mipHeight ||
        region.height > mipHeight - region.textureY || rowBytes > UINT32_MAX)
        return std::nullopt;

    const auto row = static_cast<uint32_t>(rowBytes);
    return TextureBufferCopyLayout{mipWidth, mipHeight, row, region.bytesPerRow ? region.bytesPerRow : row};
}

} // namespace infernux::rhi
