#pragma once

#include <function/renderer/rhi/RhiDescriptors.h>

namespace infernux
{

inline constexpr uint32_t kSunShadowMaskViewBinding = 8;

inline rhi::TextureBinding SunShadowMaskBinding(rhi::TextureViewHandle view) noexcept
{
    return {kSunShadowMaskViewBinding, rhi::BindingType::SampledTexture, view};
}

/// Borrowed resources owned by one camera or light view. The frame buffer is
/// the engine's camera-local globals, shared by every shader in this view.
struct ShaderViewBindings
{
    rhi::BindingLayoutHandle layout;
    rhi::BindGroupHandle group;
    rhi::BufferHandle globals;
};

} // namespace infernux
