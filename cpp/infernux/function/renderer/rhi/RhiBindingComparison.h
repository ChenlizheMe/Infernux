#pragma once

#include "RhiDescriptors.h"

namespace infernux::rhi
{

[[nodiscard]] inline bool SameBindGroupResources(const BindGroupDesc &a, const BindGroupDesc &b) noexcept
{
    if (a.layout != b.layout || a.bufferCount != b.bufferCount || a.textureCount != b.textureCount)
        return false;
    for (uint32_t i = 0; i < a.bufferCount; ++i) {
        const auto &x = a.buffers[i];
        const auto &y = b.buffers[i];
        if (x.binding != y.binding || x.type != y.type || x.buffer != y.buffer || x.offset != y.offset ||
            x.byteSize != y.byteSize)
            return false;
    }
    for (uint32_t i = 0; i < a.textureCount; ++i) {
        const auto &x = a.textures[i];
        const auto &y = b.textures[i];
        if (x.binding != y.binding || x.type != y.type || x.texture != y.texture || x.sampler != y.sampler ||
            x.depthRead != y.depthRead)
            return false;
    }
    return true;
}

} // namespace infernux::rhi
