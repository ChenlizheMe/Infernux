#pragma once

#include "../MaterialSamplerState.h"
#include "../rhi/RhiDevice.h"
#include "../rhi/RhiTextureResolve.h"

namespace infernux
{

// Builtin UI textures have no asset GUID to resolve through the ordinary
// material texture path. Keep an overridden sampler alive with the image view
// retained by the UI descriptor, including while an old descriptor retires.
inline rhi::MaterialTextureResolution
ResolveBuiltinUIMaterialTexture(const std::shared_ptr<rhi::TextureGpuViewSlot> &slot, rhi::Device &device,
                                const MaterialTextureSampler *samplerOverride)
{
    const auto source = slot ? slot->Acquire() : nullptr;
    if (!source || !source->IsValid())
        return {rhi::MaterialTextureStatus::Pending};

    auto publication = source;
    if (samplerOverride && samplerOverride->HasOverrides()) {
        rhi::SamplerDesc desc; // Builtin solid-color textures use the RHI defaults.
        ApplyMaterialSamplerOverrides(desc, *samplerOverride);

        publication = rhi::WithTextureSampler(device, source, desc);
        if (!publication)
            return {rhi::MaterialTextureStatus::Failed};
    }

    return {rhi::MaterialTextureStatus::Ready, slot, std::move(publication), 1};
}

} // namespace infernux
