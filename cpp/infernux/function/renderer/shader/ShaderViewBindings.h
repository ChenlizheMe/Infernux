#pragma once

#include <function/renderer/rhi/RhiDescriptors.h>

namespace infernux
{

inline constexpr uint32_t kSunShadowMaskViewBinding = 8;

[[nodiscard]] inline rhi::BindingLayoutDesc SceneShaderViewLayout() noexcept
{
    using rhi::BindingType;
    using rhi::ShaderStage;
    rhi::BindingLayoutDesc layout;
    layout.entries[0] = {0, BindingType::SampledTexture, ShaderStage::Fragment};
    layout.entries[0].depthRead = true;
    for (uint32_t binding = 1; binding <= 3; ++binding) {
        layout.entries[binding] = {binding, BindingType::StorageBuffer, ShaderStage::Fragment};
        layout.entries[binding].readOnlyStorage = true;
    }
    layout.entries[4] = {4, BindingType::UniformBuffer, ShaderStage::Fragment};
    layout.entries[5] = {5, BindingType::UniformBuffer, ShaderStage::Vertex | ShaderStage::Fragment};
    layout.entries[6] = {6, BindingType::Sampler, ShaderStage::Fragment};
    layout.entries[6].samplerType = rhi::SamplerBindingType::NonFiltering;
    layout.entries[7] = {7, BindingType::UniformBuffer, ShaderStage::Vertex};
    layout.entries[kSunShadowMaskViewBinding] = {kSunShadowMaskViewBinding, BindingType::SampledTexture,
                                                 ShaderStage::Fragment};
    layout.entryCount = kSunShadowMaskViewBinding + 1;
    return layout;
}

inline rhi::TextureBinding SunShadowMaskBinding(rhi::TextureViewHandle view) noexcept
{
    return {kSunShadowMaskViewBinding, rhi::BindingType::SampledTexture, view};
}

/// The layout is device-owned and shared by camera and shadow views. The group
/// and the globals buffer belong to the individual view.
struct ShaderViewBindings
{
    rhi::BindingLayoutHandle layout;
    rhi::BindGroupHandle group;
    rhi::BufferHandle globals;
};

} // namespace infernux
