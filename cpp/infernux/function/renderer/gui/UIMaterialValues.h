#pragma once

#include "UIRenderTypes.h"
#include <core/types/ShaderProgramArtifact.h>
#include <function/resources/InxMaterial/InxMaterial.h>

namespace infernux
{

inline void PrepareUIMaterialValues(InxMaterial &values, const ShaderProgramArtifact &artifact)
{
    for (const auto &property : artifact.properties) {
        const auto type = MaterialPropertyTypeFromName(property.type);
        if (!type)
            throw UIShaderMaterialError("Unsupported UI material property type: " + property.type);
        const auto *authored = values.GetProperty(property.name);
        if (authored && authored->type != *type)
            throw UIShaderMaterialError("UI material property has a mismatched type: " + property.name);
    }
    values.SynchronizeShaderPropertyDefaults(artifact);
}

inline std::string ResolveUIMaterialTextureGuid(const InxMaterial &values, const std::string &name)
{
    const auto &guid = values.GetTextureGuid(name);
    return guid.empty() ? std::string(values.GetTextureDefault(name)) : guid;
}

} // namespace infernux
