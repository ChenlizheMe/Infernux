#include "InxMesh.h"

#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <stdexcept>

namespace infernux
{
namespace
{
constexpr std::array<const char *, ModelTextureCount> TextureProperties{
    "albedo_map", "normal_map", "metallic_map", "smoothness_map", "occlusion_map", "emission_map"};
constexpr std::array<const char *, ModelTextureCount> TextureUvProperties{"base_color_uv_set", "normal_uv_set",
                                                                          "metallic_uv_set",   "smoothness_uv_set",
                                                                          "occlusion_uv_set",  "emission_uv_set"};

std::string TextureIdentity(const MaterialSlotData &data, size_t index)
{
    return data.textureGuids[index].empty() ? (index == static_cast<size_t>(ModelTexture::Normal) ? "normal" : "white")
                                            : data.textureGuids[index];
}

glm::vec4 MetallicChannels(const MaterialSlotData &data)
{
    return data.packedMetallicRoughness ? glm::vec4(0, 0, 1, 0) : glm::vec4(1, 0, 0, 0);
}

glm::vec4 RoughnessChannels(const MaterialSlotData &data)
{
    return data.packedMetallicRoughness ? glm::vec4(0, 1, 0, 0) : glm::vec4(1, 0, 0, 0);
}

int SmoothnessSource(const MaterialSlotData &data)
{
    return data.textureGuids[static_cast<size_t>(ModelTexture::Roughness)].empty() ? 2 : 3;
}

bool UsesEmission(const MaterialSlotData &data)
{
    return !data.textureGuids[static_cast<size_t>(ModelTexture::Emission)].empty() ||
           ((data.emissionColor.r > 0.0f || data.emissionColor.g > 0.0f || data.emissionColor.b > 0.0f) &&
            data.emissionColor.a != 0.0f);
}
glm::vec4 SourceBaseColor(const MaterialSlotData &data)
{
    auto baseColor = data.baseColor;
    if (data.alphaMode == ModelAlphaMode::Opaque)
        baseColor.a = 1.0f;
    return baseColor;
}

void ApplySourceSurface(RenderState &state, const MaterialSlotData &data)
{
    state.cullMode = data.doubleSided ? MaterialCullMode::None : MaterialCullMode::Back;
    state.blendEnable = data.alphaMode == ModelAlphaMode::Blend;
    state.depthWriteEnable = !state.blendEnable;
    state.alphaClipEnabled = data.alphaMode == ModelAlphaMode::Mask;
    state.alphaClipThreshold = data.alphaCutoff;
    state.renderQueue = state.blendEnable ? 3000 : (state.alphaClipEnabled ? 2450 : 2000);
    if (state.blendEnable) {
        state.srcColorBlendFactor = MaterialBlendFactor::SourceAlpha;
        state.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
        state.srcAlphaBlendFactor = MaterialBlendFactor::One;
        state.dstAlphaBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    }
}
} // namespace

bool InxMesh::MatchesMaterialCopy(uint32_t slot, const InxMaterial &material) const
{
    if (slot >= m_materialSlotData.size())
        return false;
    const auto &data = m_materialSlotData[slot];
    const auto matches = [&material](const char *key, const auto &expected) {
        const auto *property = material.GetProperty(key);
        const auto *value = property ? std::get_if<std::decay_t<decltype(expected)>>(&property->value) : nullptr;
        return value && *value == expected;
    };
    auto state = material.GetRenderState();
    ApplySourceSurface(state, data);
    const auto name = slot < m_materialSlotNames.size() && !m_materialSlotNames[slot].empty()
                          ? m_materialSlotNames[slot]
                          : "EmbeddedMaterial_" + std::to_string(slot);
    const auto path = m_filePath.empty() ? std::string() : m_filePath + "::submat:" + std::to_string(slot);
    for (size_t index = 0; index < ModelTextureCount; ++index) {
        if (!matches(TextureProperties[index], TextureIdentity(data, index)))
            return false;
        if (!matches(TextureUvProperties[index], static_cast<int>(data.textureUvSets[index])))
            return false;
        const auto *sampler = material.GetTextureSampler(TextureProperties[index]);
        if ((sampler == nullptr) != !data.textureSamplers[index].HasOverrides() ||
            (sampler && *sampler != data.textureSamplers[index]))
            return false;
    }
    return material.GetName() == name && material.GetFilePath() == path && state == material.GetRenderState() &&
           matches("base_color", SourceBaseColor(data)) && matches("emission_enabled", UsesEmission(data)) &&
           matches("emission_color", data.emissionColor) && matches("normal_scale", data.normalScale) &&
           matches("occlusion_strength", data.occlusionStrength) &&
           matches("metallic_channels", MetallicChannels(data)) &&
           matches("smoothness_channels", RoughnessChannels(data)) &&
           matches("smoothness_source", SmoothnessSource(data)) && matches("metallic", data.metallic) &&
           matches("smoothness", data.smoothness);
}

std::shared_ptr<InxMaterial> InxMesh::CreateMaterialCopy(uint32_t slot) const
{
    if (slot >= m_materialSlotData.size())
        throw std::out_of_range("model has no imported material at this slot");
    auto base = AssetRegistry::Instance().GetBuiltinMaterial("DefaultLit");
    if (!base)
        base = InxMaterial::CreateDefaultLit();
    auto material = base->Clone();
    const auto &data = m_materialSlotData[slot];
    material->SetColor("base_color", SourceBaseColor(data));
    material->SetBool("emission_enabled", UsesEmission(data));
    material->SetColor("emission_color", data.emissionColor);
    material->SetFloat("metallic", data.metallic);
    material->SetFloat("smoothness", data.smoothness);
    for (size_t index = 0; index < ModelTextureCount; ++index) {
        material->SetTextureGuid(TextureProperties[index], TextureIdentity(data, index));
        material->SetInt(TextureUvProperties[index], static_cast<int>(data.textureUvSets[index]));
        material->SetTextureSampler(TextureProperties[index], data.textureSamplers[index]);
    }
    material->SetFloat("normal_scale", data.normalScale);
    material->SetFloat("occlusion_strength", data.occlusionStrength);
    material->SetVector4("metallic_channels", MetallicChannels(data));
    material->SetVector4("smoothness_channels", RoughnessChannels(data));
    material->SetInt("smoothness_source", SmoothnessSource(data));
    auto state = material->GetRenderState();
    ApplySourceSurface(state, data);
    material->SetRenderState(state);
    material->SyncAlphaClipProperty();
    material->SetName(slot < m_materialSlotNames.size() && !m_materialSlotNames[slot].empty()
                          ? m_materialSlotNames[slot]
                          : "EmbeddedMaterial_" + std::to_string(slot));
    if (!m_filePath.empty())
        material->SetFilePath(m_filePath + "::submat:" + std::to_string(slot));
    return material;
}
} // namespace infernux
