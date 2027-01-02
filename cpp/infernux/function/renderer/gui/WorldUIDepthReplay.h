#pragma once

#include "../RenderGraphDescription.h"
#include <algorithm>
#include <optional>
#include <string_view>

namespace infernux
{

// A compiled replay owns its command. A newer Python graph may replace its
// source description while the old graph is still waiting to be retired.
struct WorldUIDepthReplay
{
    std::string passName;
    GraphCommandDesc draw;
    std::string fallbackPassName;

    // The deferred pair partitions the same queue by GBuffer support.
    [[nodiscard]] GraphMaterialFilter CombinedFilter() const noexcept
    {
        return fallbackPassName.empty() ? draw.materialFilter : GraphMaterialFilter::All;
    }
};

// Replay the camera depth at the requested UI stage. A cleared GBuffer may
// be followed by a forward draw of only the materials it could not render.
[[nodiscard]] inline std::optional<WorldUIDepthReplay> BuildWorldUIDepthReplay(const RenderGraphDescription &graph,
                                                                               bool preservesCameraDepth,
                                                                               std::string_view worldUIPassName)
{
    if (preservesCameraDepth)
        return std::nullopt;
    const auto depth = std::find_if(graph.textures.begin(), graph.textures.end(),
                                    [](const auto &texture) { return texture.IsViewDepth(); });
    if (depth == graph.textures.end())
        return std::nullopt;

    std::optional<WorldUIDepthReplay> source;
    for (const auto &pass : graph.passes) {
        const auto *command = pass.commands.empty() ? nullptr : &pass.commands.front();
        const bool writesViewDepth = pass.WritesTexture(depth->name);
        if (command && command->type == GraphCommandType::DrawWorldUI) {
            if (pass.name == worldUIPassName)
                return pass.commands.size() == 1 && writesViewDepth && !pass.clearDepth ? source : std::nullopt;
            // Ordinary UI only reads scene depth. Clearing it changes the
            // depth contract seen by a later stage and cannot be replayed.
            if (writesViewDepth && pass.clearDepth)
                return std::nullopt;
            continue;
        }
        if (!writesViewDepth)
            continue;
        if (!command || pass.type != GraphPassType::Raster || pass.commands.size() != 1 ||
            command->type != GraphCommandType::DrawRenderers || command->rendererSelection ||
            !command->overrideMaterial.empty() || command->overrideMaterialValue)
            return std::nullopt;
        const bool forward = command->shaderTarget == ShaderCompileTarget::Forward ||
                             command->shaderTarget == ShaderCompileTarget::ForwardPlus;
        if (!source) {
            const bool gbuffer = command->shaderTarget == ShaderCompileTarget::GBuffer &&
                                 command->materialFilter == GraphMaterialFilter::DeferredCompatible;
            if (!pass.clearDepth || pass.clearDepthValue != 0.0f ||
                !(gbuffer || (forward && command->materialFilter == GraphMaterialFilter::All)))
                return std::nullopt;
            source = WorldUIDepthReplay{pass.name, *command, {}};
            continue;
        }
        const auto &first = source->draw;
        if (first.shaderTarget != ShaderCompileTarget::GBuffer || !source->fallbackPassName.empty() ||
            pass.clearDepth || !forward || command->materialFilter != GraphMaterialFilter::DeferredUnsupported ||
            first.queueMin != command->queueMin || first.queueMax != command->queueMax ||
            first.passTag != command->passTag || first.sortMode != command->sortMode)
            return std::nullopt;
        source->fallbackPassName = pass.name;
    }
    return std::nullopt;
}

} // namespace infernux
