#pragma once

#include "InxRenderStruct.h"
#include "RenderGraphDescription.h"
#include "RendererSelection.h"
#include "shader/ShaderProgramCode.h"

#include <algorithm>
#include <array>
#include <core/types/ShaderProgramArtifact.h>
#include <functional>
#include <string_view>
#include <tuple>

namespace infernux
{

/// Properties describe every pass; dependencies belong only to selected entries.
[[nodiscard]] inline bool SceneMaterialPassReadsResource(const ShaderProgramArtifact &program,
                                                          ShaderCompileTarget pass, ShaderCodeTarget target,
                                                          std::string_view name) noexcept
{
    const auto *code = program.FindPassCode(pass, target);
    if (!code || !code->module)
        return false;
    for (const auto &resource : code->module->resources) {
        if (resource.set != 0 || resource.name != name)
            continue;
        const std::array<uint32_t, 2> binding{resource.set, resource.binding.binding};
        for (const auto *entry : {code->vertex, code->fragment})
            if (entry && std::find(entry->bindings.begin(), entry->bindings.end(), binding) != entry->bindings.end())
                return true;
    }
    return false;
}

[[nodiscard]] inline bool UsesUnorderedSceneMeshBatches(const GraphCommandDesc &command) noexcept
{
    return command.type == GraphCommandType::DrawRenderers && !command.rendererSelection &&
           command.overrideMaterial.empty() && !command.overrideMaterialValue && command.sortMode != "back_to_front" &&
           command.sortMode != "preserve";
}

// Use the source material for queue/tag selection. An override supplies only
// the program and values used to draw an accepted source.
[[nodiscard]] inline bool SceneDrawMatchesSource(int queue, std::string_view sourceTag, int queueMin, int queueMax,
                                                 std::string_view passTag, bool exactTag) noexcept
{
    return queue >= queueMin && queue <= queueMax &&
           (passTag.empty() || sourceTag == passTag || (!exactTag && sourceTag.empty()));
}

struct SceneDrawMaterialBinding
{
    const std::shared_ptr<InxMaterial> *material = nullptr;
    const std::shared_ptr<const RendererParameterBlock> *parameters = nullptr;
};

[[nodiscard]] inline SceneDrawMaterialBinding
ResolveSceneDrawMaterial(const DrawCall &draw, const std::shared_ptr<InxMaterial> &source,
                         const RendererSelection *selection,
                         const std::shared_ptr<InxMaterial> &overrideMaterial) noexcept
{
    if (selection) {
        const auto *parameters = selection->Find(draw.identity);
        return {parameters ? &selection->Material() : nullptr, parameters};
    }
    return overrideMaterial ? SceneDrawMaterialBinding{&overrideMaterial, nullptr}
                            : SceneDrawMaterialBinding{&source, &draw.parameterBlock};
}

[[nodiscard]] inline float SceneDrawViewDepth(const DrawCall &draw, const glm::mat4 &view) noexcept
{
    return (view * glm::vec4(glm::vec3(draw.worldMatrix[3]), 1.0f)).z;
}

template <class Draws, class Depth, class Source>
void SortSceneDrawsBackToFront(Draws &draws, Depth depth, Source source)
{
    // The extracted list may already be grouped by material address. Use
    // scene draw order at equal depth so allocation order cannot affect blending.
    const auto farther = [&](const auto &a, const auto &b) {
        const float aDepth = std::invoke(depth, a);
        const float bDepth = std::invoke(depth, b);
        if (aDepth != bDepth)
            return aDepth > bDepth;
        const DrawCall &aDraw = std::invoke(source, a);
        const DrawCall &bDraw = std::invoke(source, b);
        const int aQueue = aDraw.material ? aDraw.material->GetRenderQueue() : 0;
        const int bQueue = bDraw.material ? bDraw.material->GetRenderQueue() : 0;
        return std::tie(aQueue, aDraw.objectId, aDraw.identity.primitiveIndex) <
               std::tie(bQueue, bDraw.objectId, bDraw.identity.primitiveIndex);
    };
    if (!std::is_sorted(draws.begin(), draws.end(), farther))
        std::stable_sort(draws.begin(), draws.end(), farther);
}

[[nodiscard]] inline bool SceneDrawMatchesMaterial(GraphMaterialFilter filter,
                                                   const ShaderProgramArtifact *artifact) noexcept
{
    switch (filter) {
    case GraphMaterialFilter::All:
    case GraphMaterialFilter::DynamicMotion:
        return true;
    case GraphMaterialFilter::DeferredCompatible:
        return artifact && artifact->FindVariant(ShaderCompileTarget::GBuffer);
    case GraphMaterialFilter::DeferredUnsupported:
        return !artifact || !artifact->FindVariant(ShaderCompileTarget::GBuffer);
    }
    return false;
}

[[nodiscard]] inline SceneDrawMaterialBinding SelectScenePassDraw(const GraphCommandDesc &command, const DrawCall &draw,
                                                                  bool sky, bool gpuVisibility = false) noexcept
{
    const bool shadow = command.type == GraphCommandType::DrawShadowCasters;
    if (!draw.material || sky != (command.type == GraphCommandType::DrawSkybox) ||
        (shadow ? !draw.castsShadows : !gpuVisibility && !draw.frustumVisible))
        return {};
    const auto &source = draw.material;
    const bool hasOverride = command.rendererSelection || command.overrideMaterialValue;
    if (!sky && !SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), command.queueMin,
                                        command.queueMax, command.passTag, hasOverride))
        return {};
    const auto binding =
        ResolveSceneDrawMaterial(draw, source, command.rendererSelection.get(), command.overrideMaterialValue);
    if (!binding.material)
        return {};
    const auto &material = *binding.material;
    if (material->GetRenderState().cullMode == MaterialCullMode::FrontAndBack)
        return {};
    const auto &artifact = material->GetSelectedShaderArtifact();
    if (!artifact || (shadow && !artifact->FindVariant(ShaderCompileTarget::Shadow)) ||
        !SceneDrawMatchesMaterial(command.materialFilter, artifact.get()))
        return {};
    return binding;
}

} // namespace infernux
