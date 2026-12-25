#include "RenderGraphDescription.h"
#include "FullscreenRenderer.h"
#include "MaterialPassPipeline.h"
#include "MsaaPolicy.h"
#include "RenderGraphFullscreen.h"
#include "RenderGraphPersistentTextures.h"
#include "RenderGraphWork.h"
#include "RendererSelection.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"
#include "rhi/RhiRenderTexture.h"
#include "shader/ShaderViewBindings.h"
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/Camera.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace infernux
{
std::vector<std::string> ResolveGraphFullscreenSources(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                       const GraphCommandDesc &command,
                                                       const std::vector<std::string> &inputNames,
                                                       const FullscreenParameters &parameters)
{
    const auto findTexture = [&](const std::string &name) {
        return std::find_if(graph.textures.begin(), graph.textures.end(),
                            [&](const auto &texture) { return texture.name == name; });
    };
    const auto bindingError = [&] {
        return std::invalid_argument("Fullscreen pass '" + pass.name + "' must bind every declared input exactly once");
    };
    std::vector<std::string> sources;
    if (!command.inputBindings.empty()) {
        if (command.inputBindings.size() != inputNames.size())
            throw bindingError();
        sources.resize(inputNames.size());
        for (const auto &[name, resource] : command.inputBindings) {
            const auto input = std::find(inputNames.begin(), inputNames.end(), name);
            if (input == inputNames.end())
                throw std::invalid_argument("Fullscreen pass '" + pass.name + "' has no shader input '" + name + "'");
            auto &slot = sources[input - inputNames.begin()];
            if (!slot.empty() || resource.empty())
                throw bindingError();
            slot = resource;
        }
    } else if (!inputNames.empty()) {
        // Existing positional readers bind ordinary color textures first and
        // the camera color last. Depth dependencies require explicit binding.
        std::vector<std::string> viewColors;
        for (const auto &name : pass.readTextures) {
            const auto texture = findTexture(name);
            if (texture == graph.textures.end())
                throw std::invalid_argument("Fullscreen texture is not declared: " + name);
            if (!texture->IsDepth())
                (texture->IsViewColor() ? viewColors : sources).push_back(name);
        }
        sources.insert(sources.end(), viewColors.begin(), viewColors.end());
        if (sources.size() != inputNames.size())
            throw bindingError();
    }
    for (const auto &history : parameters.histories) {
        const auto &source = sources.at(history.input);
        const auto texture = findTexture(source);
        if (texture == graph.textures.end() || texture->role != GraphTextureRole::TemporalRead)
            throw std::invalid_argument("History2D input requires a temporal history read resource: " +
                                        command.shaderName + "." + inputNames.at(history.input) + " <- " + source);
    }
    return sources;
}

static std::vector<GraphFullscreenInput> PrepareGraphFullscreenInputs(const RenderGraphDescription &graph,
                                                                      const GraphPassDesc &pass,
                                                                      const GraphCommandDesc &command,
                                                                      const FullscreenProgram &program,
                                                                      const FullscreenParameters &parameters)
{
    const auto schema = nlohmann::json::parse(program.schema);
    const auto &declared = schema.at("inputs");
    std::vector<std::string> inputNames;
    inputNames.reserve(declared.size());
    for (const auto &input : declared)
        inputNames.push_back(input.at("name").get<std::string>());
    const auto sources = ResolveGraphFullscreenSources(graph, pass, command, inputNames, parameters);
    std::vector<GraphFullscreenInput> result;
    result.reserve(sources.size());
    for (uint32_t index = 0; index < sources.size(); ++index) {
        const auto &name = inputNames[index];
        const auto &source = sources[index];
        const auto &kind = declared[index].at("kind");
        const bool storage = kind == "Buffer" || kind == "WorldBuffer";
        const auto &layout = program.code->resources;
        const auto reflected = std::find_if(layout.begin(), layout.end(), [&](const auto &entry) {
            return entry.name == name &&
                   entry.binding.type == (storage ? rhi::BindingType::StorageBuffer : rhi::BindingType::SampledTexture);
        });
        if (reflected == layout.end())
            throw std::invalid_argument("Fullscreen shader '" + command.shaderName +
                                        "' has no reflected resource for input '" + name + "'");

        GraphFullscreenInput input{&*reflected};
        if (storage) {
            const auto buffer = std::find_if(graph.buffers.begin(), graph.buffers.end(),
                                             [&](const auto &item) { return item.name == source; });
            if (buffer != graph.buffers.end()) {
                input.buffer = &*buffer;
                input.bufferLayout = PrepareGraphFullscreenBuffer(graph, *buffer, *reflected, parameters, index);
            }
        } else {
            const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                              [&](const auto &item) { return item.name == source; });
            if (texture != graph.textures.end())
                input.texture = &*texture;
            input.history = kind == "History2D";
        }
        if (!input.buffer && !input.texture)
            throw std::invalid_argument("Fullscreen pass '" + pass.name + "' has no matching " +
                                        (storage ? "buffer" : "texture") + " '" + source + "' for input '" + name +
                                        "'");
        result.push_back(input);
    }
    return result;
}

GraphFullscreenBindings PrepareGraphFullscreenBindings(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                       const GraphCommandDesc &command,
                                                       const FullscreenProgram &program)
{
    auto parameters = FullscreenRenderer::PrepareParameters(program, command.parameters);
    auto inputs = PrepareGraphFullscreenInputs(graph, pass, command, program, parameters);
    return {std::move(parameters), std::move(inputs)};
}

GraphFullscreenTextureUse ResolveGraphFullscreenTexture(const GraphFullscreenInput &input, rhi::PixelFormat format,
                                                        uint32_t frameSamples)
{
    const auto &texture = *input.texture;
    const auto &resource = *input.resource;
    texture.ValidateSampledInput(resource.binding, format, resource.name);
    const auto samples = texture.EffectiveSamples(frameSamples);
    if (!texture.NeedsSampleResolve(frameSamples, resource.binding.multisampled, format))
        return {format, samples, GraphSampleResolve::None};
    if (texture.IsDepth())
        return {rhi::PixelFormat::R32SFloat, samples, GraphSampleResolve::Depth};
    return {format, samples, GraphSampleResolve::Color};
}

FullscreenPipelineKey GraphFullscreenPipelineKey(const GraphPassDesc &pass, const GraphCommandDesc &command,
                                                 const MaterialPassPipelineDescriptor &attachments,
                                                 std::shared_ptr<const FullscreenProgram> program)
{
    FullscreenPipelineKey key;
    if (attachments.colorFormats.size() > key.colorFormats.size())
        throw std::invalid_argument("Fullscreen pass exceeds the color attachment limit: " + pass.name);
    key.shaderName = command.shaderName;
    key.program = std::move(program);
    key.samples = attachments.samples;
    key.depthFormat = attachments.depthFormat;
    key.depth = {command.depthTest, command.depthWrite, rhi::ReverseDepthCompare(command.depthCompare)};
    key.alphaBlend = command.alphaBlend;
    key.useDynamicRendering = true;
    key.colorCount = static_cast<uint32_t>(attachments.colorFormats.size());
    std::copy(attachments.colorFormats.begin(), attachments.colorFormats.end(), key.colorFormats.begin());
    return key;
}

bool GraphPassUsesForwardPlus(const GraphPassDesc &pass)
{
    return std::any_of(pass.commands.begin(), pass.commands.end(), [](const auto &command) {
        const auto &program = command.fullscreenProgram;
        return (command.type == GraphCommandType::DrawRenderers && IsForwardPlusMaterialPass(command.shaderTarget)) ||
               (program && (program->UsesViewBinding(2) || program->UsesViewBinding(3)));
    });
}

bool GraphUsesForwardPlus(const RenderGraphDescription &graph)
{
    return std::any_of(graph.passes.begin(), graph.passes.end(), GraphPassUsesForwardPlus);
}

std::shared_ptr<const ShaderTargetCode> ResolveGraphRayLitProgram(const RenderGraphDescription &graph)
{
    const auto isLitTable = [](const GraphBufferDesc &buffer) {
        return buffer.frameBuffer == GraphFrameBuffer::WorldRayLitMaterials;
    };
    const bool hasTables = std::any_of(graph.buffers.begin(), graph.buffers.end(), isLitTable);
    const bool hasPages = std::any_of(graph.textures.begin(), graph.textures.end(),
                                      [](const auto &texture) { return texture.IsWorldRayPage(); });
    if (!hasTables && !hasPages)
        return {};
    constexpr std::array bufferPorts{
        std::pair{"world_ray_geometry", GraphFrameBuffer::WorldRayGeometry},
        std::pair{"world_ray_meshes", GraphFrameBuffer::WorldRayMeshes},
        std::pair{"ray_lit_materials", GraphFrameBuffer::WorldRayLitMaterials},
    };
    constexpr std::array pagePorts{
        std::pair{"ray_color_pages", GraphTextureRole::WorldRayColorPages},
        std::pair{"ray_data_pages", GraphTextureRole::WorldRayDataPages},
    };

    std::shared_ptr<const ShaderTargetCode> program;
    const ShaderResourceLayout *layout = nullptr;
    for (const auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command ||
            (command->type != GraphCommandType::FullscreenQuad && command->type != GraphCommandType::ComputeWork))
            continue;
        const bool readsTables =
            std::any_of(command->inputBindings.begin(), command->inputBindings.end(), [&](const auto &binding) {
                return std::any_of(graph.buffers.begin(), graph.buffers.end(), [&](const auto &buffer) {
                    return isLitTable(buffer) && buffer.name == binding.second;
                });
            });
        if (!readsTables)
            continue;
        const auto bound = [&](const char *port) {
            const auto it = std::find_if(command->inputBindings.begin(), command->inputBindings.end(),
                                         [&](const auto &binding) { return binding.first == port; });
            return it == command->inputBindings.end() ? std::string_view{} : std::string_view(it->second);
        };
        for (const auto &[name, source] : bufferPorts) {
            const auto resource = bound(name);
            if (std::none_of(graph.buffers.begin(), graph.buffers.end(),
                             [&](const auto &item) { return item.frameBuffer == source && item.name == resource; }))
                throw std::invalid_argument("World ray Lit pass must bind its World buffer: " + std::string(name));
        }
        for (const auto &[name, source] : pagePorts) {
            const auto resource = bound(name);
            if (std::none_of(graph.textures.begin(), graph.textures.end(),
                             [&](const auto &item) { return item.role == source && item.name == resource; }))
                throw std::invalid_argument("World ray Lit pass must bind its World page: " + std::string(name));
        }
        std::vector<std::shared_ptr<const ShaderTargetCode>> candidates;
        if (command->type == GraphCommandType::FullscreenQuad) {
            if (!command->fullscreenProgram)
                throw std::invalid_argument("World ray Lit pass has no captured shader: " + pass.name);
            candidates.push_back(command->fullscreenProgram->code);
        } else {
            const auto *work = FindGraphWorkBinding(graph, command->workBinding);
            for (const auto &dispatch : work->recipe->GetDispatches()) {
                const auto &reads = dispatch.kernel->GetGraphReadBindings();
                if (std::any_of(reads.begin(), reads.end(),
                                [](const auto &resource) { return resource.name == "ray_lit_materials"; }))
                    candidates.push_back(dispatch.kernel->GetGraphProgram());
            }
            if (candidates.empty())
                throw std::invalid_argument("World ray Lit pass must read its material table: " + pass.name);
        }
        for (const auto &candidate : candidates) {
            const auto reflected =
                std::find_if(candidate->resources.begin(), candidate->resources.end(), [](const auto &r) {
                    return r.name == "ray_lit_materials" && r.set == 0 &&
                           r.binding.type == rhi::BindingType::StorageBuffer && r.binding.readOnlyStorage;
                });
            if (reflected == candidate->resources.end())
                throw std::invalid_argument("World ray Lit pass must read its material table: " + pass.name);
            if (!program) {
                program = candidate;
                layout = &*reflected;
                continue;
            }
            if (reflected->elementStride != layout->elementStride || !(reflected->value == layout->value))
                throw std::invalid_argument("World ray Lit pass uses a different table layout: " + pass.name);
        }
    }
    if (!program)
        throw std::invalid_argument("World ray Lit resources require a captured graphics or compute consumer");
    return program;
}

const GraphTextureDesc *FindViewShadowAtlas(const RenderGraphDescription &graph) noexcept
{
    for (const auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (command && command->type == GraphCommandType::DrawShadowCasters) {
            const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                              [&](const auto &entry) { return entry.name == pass.writeDepth; });
            return texture == graph.textures.end() ? nullptr : &*texture;
        }
    }
    return nullptr;
}

bool ReadsViewShadow(const GraphCommandDesc &command) noexcept
{
    if (command.type == GraphCommandType::FullscreenQuad)
        return command.fullscreenProgram && command.fullscreenProgram->UsesViewBinding(0);
    return command.type == GraphCommandType::DrawRenderers &&
           (command.shaderTarget == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(command.shaderTarget));
}

bool GraphFullscreenReplacesColor(const GraphCommandDesc *command) noexcept
{
    return command && command->type == GraphCommandType::FullscreenQuad && !command->alphaBlend && !command->depthTest;
}

bool UsesImplicitCameraColor(const GraphPassDesc &pass) noexcept
{
    if (pass.type != GraphPassType::Raster || !pass.writeColors.empty() || !pass.writeDepth.empty())
        return false;
    const auto *command = pass.PrimaryCommand();
    return !command || (command->type != GraphCommandType::DrawShadowCasters &&
                        (command->type != GraphCommandType::DrawRenderers ||
                         (command->shaderTarget != ShaderCompileTarget::Depth &&
                          command->shaderTarget != ShaderCompileTarget::Shadow)));
}

bool WritesCameraColor(const RenderGraphDescription &graph, const GraphPassDesc &pass)
{
    const auto view = std::find_if(graph.textures.begin(), graph.textures.end(),
                                   [](const auto &texture) { return texture.IsViewColor(); });
    return UsesImplicitCameraColor(pass) || (view != graph.textures.end() && pass.WritesTexture(view->name));
}

std::vector<std::string> ResolveGraphSunShadowMasks(const RenderGraphDescription &graph)
{
    std::vector<std::string> masks(graph.passes.size());
    std::unordered_set<std::string_view> produced;
    const std::string *latest = nullptr;
    const auto publish = [&](const std::string &name) {
        const std::string_view path = name;
        constexpr std::string_view suffix = "/sun_shadow_mask";
        if (path == "sun_shadow_mask" ||
            (path.size() >= suffix.size() && path.substr(path.size() - suffix.size()) == suffix)) {
            produced.insert(path);
            latest = &name;
        }
    };
    for (size_t i = 0; i < graph.passes.size(); ++i) {
        const auto &pass = graph.passes[i];
        if (pass.type == GraphPassType::Raster) {
            for (const auto &name : pass.readTextures)
                if (produced.find(name) != produced.end() && !pass.WritesTexture(name))
                    masks[i] = name;
            const bool fullscreenReadsMask = std::any_of(pass.commands.begin(), pass.commands.end(), [](const auto &c) {
                return c.type == GraphCommandType::FullscreenQuad && c.fullscreenProgram &&
                       c.fullscreenProgram->UsesViewBinding(kSunShadowMaskViewBinding);
            });
            if (masks[i].empty() && fullscreenReadsMask && latest && !pass.WritesTexture(*latest))
                masks[i] = *latest;
        }
        for (const auto &[slot, name] : pass.writeColors)
            publish(name);
        publish(pass.resolveColor);
        for (const auto &command : pass.commands)
            if (command.CopiesToTexture())
                publish(command.destinationResource);
    }
    return masks;
}

std::optional<GraphSunShadowElision> ResolveNeutralSunShadowElision(const RenderGraphDescription &graph,
                                                                    const std::vector<std::string> &sunMasks)
{
    const auto isProducer = [](const GraphPassDesc &pass, std::string_view shaderId) {
        const auto *command = pass.PrimaryCommand();
        return pass.type == GraphPassType::Raster && pass.commands.size() == 1 &&
               command->type == GraphCommandType::FullscreenQuad && command->shaderName == shaderId &&
               !pass.sideEffect && pass.events.empty() && pass.writeDepth.empty() && pass.resolveColor.empty() &&
               pass.workTextureWrites.empty() &&
               std::none_of(pass.bufferAccesses.begin(), pass.bufferAccesses.end(),
                            [](const auto &use) { return use.type != GraphBufferAccessType::StorageRead; });
    };
    const auto moments = std::find_if(graph.passes.begin(), graph.passes.end(), [&](const auto &pass) {
        return isProducer(pass, "infernux/internal/sun_shadow");
    });
    if (moments == graph.passes.end() || moments->writeColors.size() != 1 || moments->writeColors[0].first != 0)
        return {};
    const auto temporal = std::find_if(std::next(moments), graph.passes.end(), [&](const auto &pass) {
        return isProducer(pass, "infernux/internal/sun_shadow_temporal");
    });
    if (temporal == graph.passes.end() || temporal->writeColors.size() != 2)
        return {};

    const auto &raw = moments->writeColors.front().second;
    const auto &command = *temporal->PrimaryCommand();
    const auto input = [&](std::string_view slot) -> const std::string * {
        const auto it = std::find_if(command.inputBindings.begin(), command.inputBindings.end(),
                                     [&](const auto &binding) { return binding.first == slot; });
        return it != command.inputBindings.end() ? &it->second : nullptr;
    };
    const auto texture = [&](const std::string &name) -> const GraphTextureDesc * {
        const auto it = std::find_if(graph.textures.begin(), graph.textures.end(),
                                     [&](const auto &desc) { return desc.name == name; });
        return it != graph.textures.end() ? &*it : nullptr;
    };
    const auto &first = temporal->writeColors.front();
    const auto &last = temporal->writeColors.back();
    if (!((first.first == 0 && last.first == 1) || (first.first == 1 && last.first == 0)))
        return {};
    const auto &mask = first.first == 0 ? first.second : last.second;
    const auto &write = first.first == 0 ? last.second : first.second;
    const auto *rawInput = input("raw");
    const auto *read = input("history");
    const auto *rawTexture = texture(raw);
    const auto *maskTexture = texture(mask);
    const auto *readTexture = read ? texture(*read) : nullptr;
    const auto *writeTexture = texture(write);
    if (!rawInput || *rawInput != raw || !rawTexture || rawTexture->role != GraphTextureRole::Transient ||
        !maskTexture || maskTexture->role != GraphTextureRole::Transient || !readTexture || !writeTexture ||
        readTexture->role != GraphTextureRole::TemporalRead || writeTexture->role != GraphTextureRole::TemporalWrite ||
        readTexture->temporalKey != writeTexture->temporalKey)
        return {};

    const size_t momentsIndex = static_cast<size_t>(moments - graph.passes.begin());
    const size_t temporalIndex = static_cast<size_t>(temporal - graph.passes.begin());
    for (const auto *resource : {&raw, &mask, read, &write})
        if (*resource == graph.outputTexture || *resource == graph.linearOutputTexture)
            return {};

    for (size_t index = 0; index < graph.passes.size(); ++index) {
        const auto &pass = graph.passes[index];
        if ((index != momentsIndex && pass.WritesTexture(raw)) ||
            (index != temporalIndex && (pass.WritesTexture(mask) || pass.WritesTexture(write))) ||
            pass.WritesTexture(*read) || pass.ReadsTexture(write) ||
            (index != temporalIndex && (pass.ReadsTexture(raw) || pass.ReadsTexture(*read))))
            return {};
        if (!pass.ReadsTexture(mask) && sunMasks[index] != mask)
            continue;
        // The view binding is a lighting input. Explicit texture inputs can also observe receiver depth.
        const auto *consumer = pass.PrimaryCommand();
        if (pass.type != GraphPassType::Raster || pass.commands.size() != 1 || sunMasks[index] != mask ||
            !pass.events.empty() || consumer->BindsResource(mask) ||
            std::find(pass.workTextureReads.begin(), pass.workTextureReads.end(), mask) != pass.workTextureReads.end())
            return {};
        if (consumer->type == GraphCommandType::DrawRenderers)
            continue;
        if (consumer->type != GraphCommandType::FullscreenQuad ||
            (consumer->shaderName != "infernux/internal/deferred_lighting" &&
             consumer->shaderName != "infernux/internal/deferred_linear_lighting" &&
             consumer->shaderName != "infernux/internal/deferred_linear_lighting_mobile"))
            return {};
    }
    return GraphSunShadowElision{momentsIndex, temporalIndex, mask, readTexture->temporalKey};
}

bool PreservesCameraScreenColor(const glm::vec4 &rect, CameraClearFlags flags) noexcept
{
    return rect != glm::vec4(0, 0, 1, 1) || flags == CameraClearFlags::DepthOnly ||
           flags == CameraClearFlags::DontClear;
}

std::optional<GraphPassDesc> ResolveGraphCameraClear(const RenderGraphDescription &graph, CameraClearFlags flags,
                                                     const glm::vec4 &linearBackground, bool preview)
{
    const auto persistent = [&](const std::string &name) {
        return std::any_of(graph.textures.begin(), graph.textures.end(), [&](const auto &texture) {
            return texture.name == name && texture.role == GraphTextureRole::Persistent;
        });
    };
    if (preview && (flags == CameraClearFlags::DepthOnly || flags == CameraClearFlags::DontClear))
        flags = CameraClearFlags::SolidColor;
    // Guide captures (G-buffers, masks) may clear before the camera's color; the
    // background belongs to the first pass that clears the view color itself.
    const bool viewColorCleared = std::any_of(graph.passes.begin(), graph.passes.end(), [&](const auto &pass) {
        return pass.clearColor && WritesCameraColor(graph, pass);
    });
    for (const auto &pass : graph.passes) {
        if (!pass.clearColor || persistent(pass.writeDepth) || persistent(pass.resolveColor) ||
            std::any_of(pass.writeColors.begin(), pass.writeColors.end(),
                        [&](const auto &output) { return persistent(output.second); }))
            continue;
        if (viewColorCleared && !WritesCameraColor(graph, pass))
            continue;
        auto result = pass;
        result.clearDepth = !pass.writeDepth.empty() && flags != CameraClearFlags::DontClear;
        result.clearColor = flags == CameraClearFlags::SolidColor || flags == CameraClearFlags::Skybox;
        if (flags == CameraClearFlags::SolidColor) {
            result.clearColorR = linearBackground.r;
            result.clearColorG = linearBackground.g;
            result.clearColorB = linearBackground.b;
            result.clearColorA = linearBackground.a;
        }
        return result;
    }
    return std::nullopt;
}

namespace
{
GraphTextureDesc::RenderTextureLayout AttachmentLayout(const rhi::RenderTextureGeneration &generation) noexcept
{
    const auto &desc = generation.description;
    return {desc.colorFormat, desc.depthFormat, desc.samples, desc.filter, desc.storage, desc.sampledDepth};
}

uint32_t AttachmentSamples(const rhi::RenderTextureGeneration &generation, GraphTextureAttachment attachment) noexcept
{
    return attachment == GraphTextureAttachment::Resolve ? 1u : static_cast<uint32_t>(generation.description.samples);
}

bool BufferDescEquals(const GraphBufferDesc &a, const GraphBufferDesc &b)
{
    return a.name == b.name && a.byteSize == b.byteSize && a.byteOffset == b.byteOffset && a.usage == b.usage &&
           (a.inputAuthor ? a.inputAuthor : a.input) == (b.inputAuthor ? b.inputAuthor : b.input) &&
           (a.input || (a.bufferAuthor ? a.bufferAuthor : a.computeBuffer) ==
                           (b.bufferAuthor ? b.bufferAuthor : b.computeBuffer)) &&
           a.frameBuffer == b.frameBuffer && a.workBinding == b.workBinding && a.workSlot == b.workSlot &&
           a.exportLayout.has_value() == b.exportLayout.has_value() && a.exportShape == b.exportShape &&
           (!a.exportLayout || (a.exportLayout->elementCount == b.exportLayout->elementCount &&
                                a.exportLayout->scalarType == b.exportLayout->scalarType &&
                                a.exportLayout->lanes == b.exportLayout->lanes));
}

bool BufferAccessEquals(const GraphBufferAccessDesc &a, const GraphBufferAccessDesc &b)
{
    return a.resource == b.resource && a.type == b.type;
}

bool CommandDescEquals(const GraphCommandDesc &a, const GraphCommandDesc &b)
{
    const auto parameterLayoutEquals = [](const GraphCommandDesc &lhs, const GraphCommandDesc &rhs) {
        if (lhs.parameterBlock.empty())
            return lhs.parameters == rhs.parameters;
        if (lhs.parameters.size() != rhs.parameters.size())
            return false;
        for (size_t i = 0; i < lhs.parameters.size(); ++i) {
            if (lhs.parameters[i].first != rhs.parameters[i].first ||
                lhs.parameters[i].second.Kind() != rhs.parameters[i].second.Kind())
                return false;
        }
        return true;
    };
    return a.type == b.type && a.shaderTarget == b.shaderTarget && a.materialFilter == b.materialFilter &&
           a.queueMin == b.queueMin && a.queueMax == b.queueMax && a.sortMode == b.sortMode && a.passTag == b.passTag &&
           a.overrideMaterial == b.overrideMaterial &&
           (a.selectionAuthor ? a.selectionAuthor : a.rendererSelection) ==
               (b.selectionAuthor ? b.selectionAuthor : b.rendererSelection) &&
           a.depthTest == b.depthTest && a.depthWrite == b.depthWrite && a.depthCompare == b.depthCompare &&
           a.alphaBlend == b.alphaBlend && a.lightIndex == b.lightIndex && a.screenUIList == b.screenUIList &&
           a.worldUILayerMask == b.worldUILayerMask && a.shaderName == b.shaderName &&
           a.parameterBlock == b.parameterBlock && parameterLayoutEquals(a, b) && a.inputBindings == b.inputBindings &&
           a.completeTextureWrites == b.completeTextureWrites && a.sourceResource == b.sourceResource &&
           a.destinationResource == b.destinationResource && a.copyBytes == b.copyBytes && a.copyWidth == b.copyWidth &&
           a.copyHeight == b.copyHeight && a.copyBufferOffset == b.copyBufferOffset && a.workBinding == b.workBinding;
}

bool CommandListEquals(const std::vector<GraphCommandDesc> &a, const std::vector<GraphCommandDesc> &b)
{
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto &lhs, const auto &rhs) {
               return CommandDescEquals(lhs, rhs);
           });
}

bool PassDescEquals(const GraphPassDesc &a, const GraphPassDesc &b)
{
    return a.name == b.name && a.type == b.type && a.readTextures == b.readTextures && a.writeColors == b.writeColors &&
           a.workTextureReads == b.workTextureReads && a.workTextureWrites == b.workTextureWrites &&
           a.writeDepth == b.writeDepth && a.resolveColor == b.resolveColor && a.clearColor == b.clearColor &&
           a.clearDepth == b.clearDepth && a.clearColorR == b.clearColorR && a.clearColorG == b.clearColorG &&
           a.clearColorB == b.clearColorB && a.clearColorA == b.clearColorA && a.clearDepthValue == b.clearDepthValue &&
           a.sideEffect == b.sideEffect && a.asyncCompute == b.asyncCompute && a.events == b.events &&
           a.bufferAccesses.size() == b.bufferAccesses.size() &&
           std::equal(a.bufferAccesses.begin(), a.bufferAccesses.end(), b.bufferAccesses.begin(), BufferAccessEquals) &&
           CommandListEquals(a.commands, b.commands);
}
} // namespace

std::shared_ptr<const rhi::RenderTextureGeneration> GraphTextureDesc::AcquireRenderTextureGeneration() const
{
    return renderTextureGeneration ? renderTextureGeneration : renderTexture ? renderTexture->Acquire() : nullptr;
}

namespace
{
struct GraphCommandResources
{
    std::shared_ptr<const FullscreenProgram> program;
    std::shared_ptr<RendererSelection> selection;
    std::shared_ptr<InxMaterial> overrideMaterial;

    bool Matches(const GraphCommandDesc &command) const noexcept
    {
        return program == command.fullscreenProgram && selection == command.rendererSelection &&
               overrideMaterial == command.overrideMaterialValue;
    }

    void Publish(GraphCommandDesc &command)
    {
        command.fullscreenProgram = std::move(program);
        command.selectionAuthor = command.rendererSelection;
        command.rendererSelection = std::move(selection);
        command.overrideMaterialValue = std::move(overrideMaterial);
    }
};

struct GraphCaptureResources
{
    const std::function<void(const std::shared_ptr<InxMaterial> &)> &prepareMaterial;
    const std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> &acquireProgram;
    std::unordered_map<const RendererSelection *, std::shared_ptr<RendererSelection>> selections;
    std::unordered_map<std::string_view, std::shared_ptr<InxMaterial>> overrides;

    GraphCommandResources Resolve(const GraphCommandDesc &command, bool useAuthorSelection = false)
    {
        const auto &selection =
            useAuthorSelection && command.selectionAuthor ? command.selectionAuthor : command.rendererSelection;
        GraphCommandResources resources{command.fullscreenProgram, selection, command.overrideMaterialValue};
        if (command.type == GraphCommandType::FullscreenQuad)
            resources.program = acquireProgram(command.shaderName);
        if (selection) {
            auto &selected = selections[selection.get()];
            if (!selected) {
                prepareMaterial(selection->Material());
                selected = selection->CaptureRenderPublication();
            }
            resources.selection = selected;
        } else if (!command.overrideMaterial.empty()) {
            auto &value = overrides[command.overrideMaterial];
            if (!value) {
                auto &registry = AssetRegistry::Instance();
                auto material = registry.GetBuiltinMaterial(command.overrideMaterial);
                if (!material)
                    material = registry.LoadAsset<InxMaterial>(command.overrideMaterial, ResourceType::Material);
                if (!material)
                    throw std::invalid_argument("Render override material is unavailable: " + command.overrideMaterial);
                prepareMaterial(material);
                value = material->CaptureRenderPublication();
            }
            resources.overrideMaterial = value;
        }
        return resources;
    }
};

RenderGraphDescription CaptureRenderGraphDescription(const RenderGraphDescription &source,
                                                     GraphCaptureResources &resources)
{
    auto result = source;
    const auto capture = [](const std::shared_ptr<rhi::ComputeBuffer> &buffer) {
        return !buffer || buffer->GetAllocation()->IsGraphWritable() ? buffer : buffer->Freeze();
    };
    for (auto &texture : result.textures)
        if (texture.renderTexture)
            texture.renderTextureGeneration = texture.renderTexture->Acquire();
    for (auto &buffer : result.buffers) {
        if (buffer.input) {
            buffer.inputAuthor = buffer.input;
            buffer.input = std::make_shared<GraphBufferInput>(*buffer.input);
            buffer.computeBuffer = buffer.input->GetValue();
        } else if (buffer.computeBuffer) {
            buffer.bufferAuthor = buffer.computeBuffer;
            buffer.computeBuffer = capture(buffer.computeBuffer);
        }
    }
    for (auto &binding : result.workBindings) {
        binding.externalInputs.clear();
        for (const auto &slot : binding.recipe->GetSlots())
            binding.externalInputs.push_back(capture(slot.external));
    }
    std::vector<std::string> shaderGuids;
    for (auto &pass : result.passes)
        for (auto &command : pass.commands) {
            resources.Resolve(command).Publish(command);
            if (command.type == GraphCommandType::FullscreenQuad && command.fullscreenProgram &&
                !command.fullscreenProgram->assetGuid.empty())
                shaderGuids.push_back(command.fullscreenProgram->assetGuid);
        }
    result.fullscreenShaderGuids =
        shaderGuids.empty() ? nullptr : std::make_shared<const std::vector<std::string>>(std::move(shaderGuids));
    CaptureGraphWorkTextureAccesses(result);
    return result;
}
} // namespace

bool IsLightingGraphTransition(const RenderGraphDescription &previous, const RenderGraphDescription &next)
{
    const auto independent = [](const RenderGraphDescription &graph) {
        if (graph.name != "Pipeline+Stack" || !graph.workBindings.empty() ||
            std::any_of(graph.passes.begin(), graph.passes.end(),
                        [](const auto &pass) { return !pass.events.empty(); }) ||
            std::any_of(graph.buffers.begin(), graph.buffers.end(),
                        [](const auto &buffer) { return bool(buffer.input); }))
            return false;
        return std::none_of(graph.textures.begin(), graph.textures.end(), [](const auto &texture) {
            return texture.role == GraphTextureRole::Persistent || texture.requireCurrentWrite;
        });
    };
    const auto usesDiffuseTrace = [](const RenderGraphDescription &graph) {
        return std::any_of(graph.passes.begin(), graph.passes.end(),
                           [](const auto &pass) { return pass.name == "Ray Diffuse World Trace"; });
    };
    return previous.sourceRevision != next.sourceRevision && previous.msaaSamples == next.msaaSamples &&
           independent(previous) && independent(next) && (usesDiffuseTrace(previous) || usesDiffuseTrace(next));
}

std::shared_ptr<const RenderGraphDescription> AcquireRenderGraphPublication(
    const RenderGraphDescription &source,
    const std::function<void(const std::shared_ptr<InxMaterial> &)> &prepareMaterial,
    const std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> &acquireProgram)
{
    const auto hasExternalWorkInput = [](const GraphWorkBindingDesc &binding) {
        const auto &slots = binding.recipe->GetSlots();
        return std::any_of(slots.begin(), slots.end(), [](const auto &slot) { return slot.external != nullptr; });
    };
    const bool reusable = source.sourceRevision != 0 &&
                          std::none_of(source.workBindings.begin(), source.workBindings.end(), hasExternalWorkInput) &&
                          std::none_of(source.textures.begin(), source.textures.end(),
                                       [](const auto &texture) {
                                           return texture.role == GraphTextureRole::Persistent ||
                                                  texture.renderTexture || texture.renderTextureGeneration;
                                       }) &&
                          std::none_of(source.buffers.begin(), source.buffers.end(), [](const auto &buffer) {
                              return buffer.computeBuffer || buffer.input || buffer.bufferAuthor || buffer.inputAuthor;
                          });
    GraphCaptureResources resources{prepareMaterial, acquireProgram, {}, {}};
    if (reusable) {
        if (auto cached = source.captureCache.lock(); cached && cached->sourceRevision == source.sourceRevision) {
            if (cached->passes.size() != source.passes.size())
                throw std::invalid_argument("A RenderGraph revision cannot change its pass layout: " + source.name);
            bool current = true;
            for (size_t pass = 0; pass < source.passes.size(); ++pass) {
                if (cached->passes[pass].commands.size() != source.passes[pass].commands.size())
                    throw std::invalid_argument("A RenderGraph revision cannot change its command layout: " +
                                                source.name);
                for (size_t command = 0; command < source.passes[pass].commands.size(); ++command) {
                    current &= resources.Resolve(source.passes[pass].commands[command])
                                   .Matches(cached->passes[pass].commands[command]);
                }
            }
            if (current)
                return cached;
        }
    }
    auto captured = std::make_shared<RenderGraphDescription>(CaptureRenderGraphDescription(source, resources));
    captured->captureCache.reset();
    if (reusable)
        source.captureCache = captured;
    return captured;
}

bool IsRenderGraphPublicationCurrent(
    const RenderGraphDescription &published, uint64_t sourceRevision,
    const std::function<void(const std::shared_ptr<InxMaterial> &)> &prepareMaterial,
    const std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> &acquireProgram)
{
    if (sourceRevision == 0 || published.sourceRevision != sourceRevision || !published.RenderTextureLayoutsCurrent())
        return false;
    for (const auto &texture : published.textures) {
        if (texture.role == GraphTextureRole::Persistent || texture.renderTexture || texture.renderTextureGeneration) {
            if (!texture.renderTexture || texture.renderTexture->Acquire() != texture.renderTextureGeneration)
                return false;
        }
    }
    const auto matchesBufferCapture = [](const std::shared_ptr<rhi::ComputeBuffer> &author,
                                         const std::shared_ptr<rhi::ComputeBuffer> &captured) {
        if (!author)
            return !captured;
        if (!captured)
            return false;
        return author->GetAllocation() == captured->GetAllocation();
    };
    for (const auto &buffer : published.buffers) {
        if (buffer.inputAuthor) {
            if (!buffer.input || buffer.inputAuthor->IsWaitingForResult() ||
                buffer.inputAuthor->GetValue() != buffer.computeBuffer)
                return false;
        } else if (buffer.bufferAuthor) {
            if (!matchesBufferCapture(buffer.bufferAuthor, buffer.computeBuffer))
                return false;
        }
    }
    for (const auto &binding : published.workBindings) {
        if (!binding.recipe)
            return false;
        const auto &slots = binding.recipe->GetSlots();
        if (slots.size() != binding.externalInputs.size())
            return false;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!matchesBufferCapture(slots[i].external, binding.externalInputs[i]))
                return false;
        }
    }
    if (!prepareMaterial || !acquireProgram)
        return false;
    GraphCaptureResources resources{prepareMaterial, acquireProgram, {}, {}};
    for (const auto &pass : published.passes) {
        for (const auto &command : pass.commands) {
            if (!resources.Resolve(command, true).Matches(command))
                return false;
        }
    }
    return true;
}

GraphBufferInput::GraphBufferInput(const std::shared_ptr<rhi::ComputeBuffer> &value, uint64_t offset, uint64_t byteSize)
    : m_offset(offset), m_byteSize(byteSize)
{
    Publish(value);
}

void GraphBufferInput::Publish(const std::shared_ptr<rhi::ComputeBuffer> &value)
{
    if (!value || !value->GetHost().IsAlive() || !value->GetLastWriteSubmission().IsValid() ||
        !value->GetAllocation()->HasInitializedRange(m_offset, m_byteSize))
        throw std::invalid_argument("Render buffer input requires an accepted value for its full range");

    if (m_value) {
        const auto &layout = value->GetDesc();
        const auto &current = m_value->GetDesc();
        if (!value->GetHost().SharesServicesWith(m_value->GetHost()) || layout.elementCount != current.elementCount ||
            layout.scalarType != current.scalarType || layout.lanes != current.lanes)
            throw std::invalid_argument("Render buffer input publication must preserve its device and scalar layout");
        if (value->GetAllocation() == m_value->GetAllocation())
            return;
    }
    m_value = value->Freeze();
}

void GraphBufferInput::SetRequirement(bool pending, bool holdsStep,
                                      std::vector<std::shared_ptr<GraphBufferCapture>> sources)
{
    m_waiting = pending;
    m_holdsStep = holdsStep;
    if (!pending)
        m_cycle = false;
    m_sources = std::move(sources);
}

void GraphBufferInput::MarkResultCycle() noexcept
{
    m_cycle = true;
    m_sources.clear();
}

bool GraphCommandDesc::BindsResource(const std::string &name) const
{
    return std::any_of(inputBindings.begin(), inputBindings.end(),
                       [&](const auto &binding) { return binding.second == name; });
}

const GraphCommandDesc *GraphPassDesc::PrimaryCommand() const noexcept
{
    return commands.empty() ? nullptr : &commands.front();
}

bool GraphPassDesc::WritesTexture(const std::string &name) const
{
    return writeDepth == name || resolveColor == name ||
           std::find(workTextureWrites.begin(), workTextureWrites.end(), name) != workTextureWrites.end() ||
           std::any_of(writeColors.begin(), writeColors.end(),
                       [&](const auto &output) { return output.second == name; }) ||
           std::any_of(commands.begin(), commands.end(), [&](const auto &command) {
               return command.CopiesToTexture() && command.destinationResource == name;
           });
}

bool GraphPassDesc::ReadsTexture(const std::string &name) const
{
    return std::find(readTextures.begin(), readTextures.end(), name) != readTextures.end() ||
           std::find(workTextureReads.begin(), workTextureReads.end(), name) != workTextureReads.end() ||
           std::any_of(commands.begin(), commands.end(), [&](const auto &command) {
               const bool textureSource = command.type == GraphCommandType::CopyTexture ||
                                          command.type == GraphCommandType::CopyTextureToBuffer ||
                                          command.type == GraphCommandType::Present;
               return (textureSource && command.sourceResource == name) ||
                      (command.type != GraphCommandType::ComputeWork && command.BindsResource(name));
           });
}

bool GraphTextureDesc::operator==(const GraphTextureDesc &other) const
{
    return name == other.name && format == other.format && width == other.width && height == other.height &&
           sizeDivisor == other.sizeDivisor && samples == other.samples && role == other.role &&
           temporalKey == other.temporalKey && renderTexture == other.renderTexture && attachment == other.attachment &&
           requireCurrentWrite == other.requireCurrentWrite && assetGuid == other.assetGuid && depth == other.depth &&
           isVolume == other.isVolume && dependsOnRayWorld == other.dependsOnRayWorld &&
           respondsToLighting == other.respondsToLighting && renderTextureLayout == other.renderTextureLayout;
}

rhi::PixelFormat GraphTextureDesc::EffectiveFormat(const rhi::RenderViewContext &view) const noexcept
{
    if (!IsViewAttachment())
        return format;
    return IsDepth() ? view.depthFormat : view.colorFormat;
}

uint32_t GraphTextureDesc::EffectiveSamples(uint32_t frameSamples) const noexcept
{
    return samples == 0 ? frameSamples : samples;
}

rhi::TextureViewDimension GraphTextureDesc::SampledViewDimension() const noexcept
{
    if (IsWorldRayPage())
        return rhi::TextureViewDimension::Texture2DArray;
    return isVolume ? rhi::TextureViewDimension::Texture3D : rhi::TextureViewDimension::Texture2D;
}

void GraphTextureDesc::ValidateSampledInput(const rhi::BindingLayoutEntry &binding, rhi::PixelFormat effectiveFormat,
                                            std::string_view shaderInput) const
{
    if (SampledViewDimension() != binding.viewDimension)
        throw std::invalid_argument("Texture '" + name + "' has a different dimension from shader input '" +
                                    std::string(shaderInput) + "'");

    using SampleType = rhi::TextureSampleType;
    const bool isUnsigned = rhi::IsIntegerFormat(effectiveFormat);
    const bool matchesSampleType =
        isUnsigned ? binding.sampleType == SampleType::Uint
                   : binding.sampleType == SampleType::Float || binding.sampleType == SampleType::UnfilterableFloat;
    if (!matchesSampleType)
        throw std::invalid_argument("Texture '" + name + "' requires " +
                                    (isUnsigned ? "an unsigned integer" : "a floating-point") + " shader input for '" +
                                    std::string(shaderInput) + "'");
    if (binding.depthRead && !rhi::IsDepthFormat(effectiveFormat))
        throw std::invalid_argument("Texture '" + name + "' must have a depth format for shader input '" +
                                    std::string(shaderInput) + "'");
}

bool GraphTextureDesc::NeedsSampleResolve(uint32_t frameSamples, bool readsIndividualSamples,
                                          rhi::PixelFormat effectiveFormat) const
{
    const bool multisampled = EffectiveSamples(frameSamples) > 1;
    if (readsIndividualSamples && !multisampled)
        throw std::invalid_argument("Single-sample texture '" + name + "' cannot bind a Texture2DMS input");
    if (readsIndividualSamples || !multisampled)
        return false;
    if (rhi::IsIntegerFormat(effectiveFormat))
        throw std::invalid_argument("Integer multisample texture '" + name + "' requires a Texture2DMS input");
    return true;
}

void GraphTextureDesc::BindRenderTexture(std::shared_ptr<rhi::RenderTexture> owner, GraphTextureAttachment requested,
                                         std::optional<bool> requireWrite)
{
    const auto generation = owner ? owner->Acquire() : nullptr;
    if (!generation || !generation->color->IsValid())
        throw std::invalid_argument("Cannot import a RenderTexture whose device has been destroyed");
    if (requested == GraphTextureAttachment::Resolve && !generation->multisampleColor)
        requested = GraphTextureAttachment::Color;
    const auto *image = ResolveGraphTextureAttachment(*generation, requested);
    if (!image)
        throw std::invalid_argument("RenderTexture has no depth attachment");
    role = GraphTextureRole::Persistent;
    attachment = requested;
    renderTexture = std::move(owner);
    renderTextureLayout = AttachmentLayout(*generation);
    format = image->GetFormat();
    samples = AttachmentSamples(*generation, attachment);
    requireCurrentWrite = requireWrite.value_or(IsDepth() || samples > 1);
}

bool GraphTextureDesc::MatchesRenderTextureLayout(const rhi::RenderTextureGeneration &generation) const noexcept
{
    const auto *image = ResolveGraphTextureAttachment(generation, attachment);
    return image && image->IsValid() && format == image->GetFormat() &&
           samples == AttachmentSamples(generation, attachment) && renderTextureLayout == AttachmentLayout(generation);
}

bool RenderGraphDescription::RenderTextureLayoutsCurrent() const
{
    return std::all_of(textures.begin(), textures.end(), [](const auto &texture) {
        if (texture.role != GraphTextureRole::Persistent)
            return true;
        const auto generation = texture.AcquireRenderTextureGeneration();
        return generation && texture.MatchesRenderTextureLayout(*generation);
    });
}

std::pair<uint32_t, uint32_t> GraphTextureDesc::ResolveExtent(uint32_t viewWidth, uint32_t viewHeight) const noexcept
{
    if (role == GraphTextureRole::Persistent && renderTexture) {
        const auto generation = AcquireRenderTextureGeneration();
        return {generation->width, generation->height};
    }
    if (sizeDivisor > 0)
        return {viewWidth ? std::max(1u, viewWidth / sizeDivisor) : 0,
                viewHeight ? std::max(1u, viewHeight / sizeDivisor) : 0};
    return {width ? width : viewWidth, height ? height : viewHeight};
}

std::pair<uint32_t, uint32_t> ResolveGraphPassExtent(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                     uint32_t viewWidth, uint32_t viewHeight)
{
    std::string name = pass.writeDepth;
    if (!pass.writeColors.empty()) {
        const auto primary = std::min_element(pass.writeColors.begin(), pass.writeColors.end(),
                                              [](const auto &a, const auto &b) { return a.first < b.first; });
        name = primary->second;
    }
    const auto found = std::find_if(graph.textures.begin(), graph.textures.end(),
                                    [&](const auto &texture) { return texture.name == name; });
    return found == graph.textures.end() ? std::pair{viewWidth, viewHeight}
                                         : found->ResolveExtent(viewWidth, viewHeight);
}

const GraphTextureDesc *ResolveGraphReadOnlyDepth(const RenderGraphDescription &graph, const GraphPassDesc &pass)
{
    if (!pass.writeDepth.empty())
        return nullptr;
    const auto *command = pass.PrimaryCommand();
    for (const auto &name : pass.readTextures) {
        if (command && command->BindsResource(name))
            continue;
        const auto found = std::find_if(graph.textures.begin(), graph.textures.end(),
                                        [&](const auto &texture) { return texture.name == name; });
        if (found != graph.textures.end() && found->IsDepth())
            return &*found;
    }
    return nullptr;
}

const rhi::TextureResource *ResolveGraphTextureAttachment(const rhi::RenderTextureGeneration &generation,
                                                          GraphTextureAttachment attachment) noexcept
{
    return GraphPersistentTextureImport::ResolveAttachment(generation, attachment);
}

rhi::TextureHandle ResolveGraphTextureImport(const GraphTextureDesc &texture)
{
    if (texture.role != GraphTextureRole::Persistent || !texture.renderTexture)
        return {};
    const auto generation = texture.AcquireRenderTextureGeneration();
    const auto *attachment = ResolveGraphTextureAttachment(*generation, texture.attachment);
    return attachment ? attachment->GetTexture() : rhi::TextureHandle{};
}

const GraphTextureDesc *FindGraphOutputTextureAlias(const RenderGraphDescription &graph,
                                                    const rhi::RenderTextureGeneration &output)
{
    for (const auto &texture : graph.textures) {
        const auto image = ResolveGraphTextureImport(texture);
        if (image.IsValid() && (image == output.ColorAttachment().GetTexture() ||
                                (output.multisampleColor && image == output.color->GetTexture()) ||
                                (output.depth && image == output.depth->GetTexture())))
            return &texture;
    }
    return nullptr;
}

bool RenderGraphTopologyEquals(const RenderGraphDescription &a, const RenderGraphDescription &b)
{
    if (a.name != b.name || a.outputTexture != b.outputTexture || a.msaaSamples != b.msaaSamples ||
        a.outputDisplayEncoded != b.outputDisplayEncoded || a.temporalJitter != b.temporalJitter ||
        a.linearOutputTexture != b.linearOutputTexture || a.linearOutputPassCount != b.linearOutputPassCount ||
        a.textures != b.textures || a.buffers.size() != b.buffers.size() || a.passes.size() != b.passes.size() ||
        a.workBindings.size() != b.workBindings.size()) {
        return false;
    }

    for (size_t i = 0; i < a.workBindings.size(); ++i) {
        const auto &lhs = a.workBindings[i];
        const auto &rhs = b.workBindings[i];
        if (lhs.name != rhs.name || lhs.recipe != rhs.recipe || lhs.inputBindings != rhs.inputBindings)
            return false;
    }

    for (size_t i = 0; i < a.buffers.size(); ++i) {
        if (!BufferDescEquals(a.buffers[i], b.buffers[i])) {
            return false;
        }
    }

    for (size_t i = 0; i < a.passes.size(); ++i) {
        if (!PassDescEquals(a.passes[i], b.passes[i])) {
            return false;
        }
    }

    return true;
}

void CanonicalizeMaterialTextureReads(std::vector<MaterialTextureRead> &reads)
{
    std::sort(reads.begin(), reads.end(), [](const auto &a, const auto &b) {
        if (a.passName != b.passName)
            return a.passName < b.passName;
        if (a.texture != b.texture)
            return std::less<const rhi::RenderTexture *>{}(a.texture.get(), b.texture.get());
        return std::less<const rhi::RenderTextureGeneration *>{}(a.generation.get(), b.generation.get());
    });
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
}

bool HasLocalGraphTextureProducer(const RenderGraphDescription &description, const MaterialTextureRead &read)
{
    bool reachedReader = false, hasWriter = false, priorWriter = false;
    for (const auto &pass : description.passes) {
        const bool writes =
            std::any_of(description.textures.begin(), description.textures.end(), [&](const GraphTextureDesc &texture) {
                if (texture.role != GraphTextureRole::Persistent || texture.renderTexture != read.texture ||
                    !pass.WritesTexture(texture.name))
                    return false;
                const auto generation = texture.AcquireRenderTextureGeneration();
                return generation == read.generation &&
                       ResolveGraphTextureAttachment(*generation, texture.attachment) == generation->color.get();
            });
        if (pass.name == read.passName) {
            if (writes)
                throw std::invalid_argument("RenderTexture sampled and written by the same pass: " + read.passName);
            reachedReader = true;
        }
        if (writes) {
            hasWriter = true;
            priorWriter |= !reachedReader;
        }
    }
    if (!reachedReader)
        throw std::invalid_argument("RenderTexture reader pass is not in this graph: " + read.passName);
    if (hasWriter && !priorWriter)
        throw std::invalid_argument("RenderTexture sampled before its local producer completes: " + read.passName);
    return hasWriter;
}

const GraphWorkBindingDesc *FindGraphWorkBinding(const RenderGraphDescription &graph, const std::string &name)
{
    const auto found = std::find_if(graph.workBindings.begin(), graph.workBindings.end(),
                                    [&](const auto &binding) { return binding.name == name; });
    return found == graph.workBindings.end() ? nullptr : &*found;
}

bool RequiresGraphBufferOwners(const RenderGraphDescription &graph)
{
    return !graph.workBindings.empty() ||
           std::any_of(graph.buffers.begin(), graph.buffers.end(),
                       [](const auto &buffer) { return buffer.exportLayout.has_value(); });
}

bool RequiresGraphBufferProof(const RenderGraphDescription &graph)
{
    return RequiresGraphBufferOwners(graph) ||
           std::any_of(graph.passes.begin(), graph.passes.end(), [](const auto &pass) {
               const auto *command = pass.PrimaryCommand();
               return command && (command->type == GraphCommandType::CopyTextureToBuffer ||
                                  command->type == GraphCommandType::CopyBufferToTexture);
           });
}

std::unordered_set<std::string> FindGraphBufferWrites(const RenderGraphDescription &graph)
{
    std::unordered_set<std::string> writes;
    for (const auto &pass : graph.passes) {
        for (const auto &access : pass.bufferAccesses)
            if (access.type == GraphBufferAccessType::StorageWrite ||
                access.type == GraphBufferAccessType::TransferWrite)
                writes.insert(access.resource);
        const auto *command = pass.PrimaryCommand();
        if (!command)
            continue;
        if (command->type == GraphCommandType::CopyBuffer || command->type == GraphCommandType::CopyTextureToBuffer)
            writes.insert(command->destinationResource);
        if (command->type == GraphCommandType::ComputeWork) {
            const auto *work = FindGraphWorkBinding(graph, command->workBinding);
            for (const auto &dispatch : work->recipe->GetDispatches())
                for (const auto &binding : dispatch.bindings)
                    if (static_cast<uint8_t>(binding.access) & static_cast<uint8_t>(rhi::ComputeBufferAccess::Write))
                        for (const auto &buffer : graph.buffers)
                            if (buffer.workBinding == work->name && buffer.workSlot == binding.range.slot)
                                writes.insert(buffer.name);
        }
    }
    return writes;
}

const GraphBufferDesc &ResolveGraphBufferStorage(const RenderGraphDescription &graph, const GraphBufferDesc &buffer)
{
    const auto *storage = &buffer;
    while (!storage->workBinding.empty()) {
        const auto &work = *FindGraphWorkBinding(graph, storage->workBinding);
        const auto &ports = work.recipe->GetPorts();
        const auto input = std::find_if(work.inputBindings.begin(), work.inputBindings.end(), [&](const auto &binding) {
            return std::any_of(ports.begin(), ports.end(), [&](const auto &port) {
                return port.input && port.name == binding.first && port.range.slot == storage->workSlot;
            });
        });
        if (input == work.inputBindings.end())
            break;
        storage = &*std::find_if(graph.buffers.begin(), graph.buffers.end(),
                                 [&](const auto &item) { return item.name == input->second; });
    }
    return *storage;
}

const rhi::ComputeBufferDesc *ResolveGraphComputeBufferDesc(const RenderGraphDescription &graph,
                                                            const GraphBufferDesc &buffer)
{
    if (buffer.computeBuffer)
        return &buffer.computeBuffer->GetDesc();
    if (buffer.workBinding.empty() && buffer.exportLayout)
        return &*buffer.exportLayout;
    const auto *binding = FindGraphWorkBinding(graph, buffer.workBinding);
    if (!binding || !binding->recipe || buffer.workSlot >= binding->recipe->GetSlots().size())
        return nullptr;
    return &binding->recipe->GetSlots()[buffer.workSlot].allocation;
}

FullscreenBufferLayout PrepareGraphFullscreenBuffer(const RenderGraphDescription &graph, const GraphBufferDesc &buffer,
                                                    const ShaderResourceLayout &resource,
                                                    const FullscreenParameters &parameters, uint32_t inputIndex)
{
    if (!resource.binding.readOnlyStorage)
        throw std::invalid_argument("Fullscreen buffer input '" + resource.name + "' must be read-only");
    const auto span = std::find_if(parameters.buffers.begin(), parameters.buffers.end(),
                                   [inputIndex](const auto &item) { return item.input == inputIndex; });
    if (const auto *type = ResolveGraphComputeBufferDesc(graph, buffer)) {
        if (span == parameters.buffers.end() || type->scalarType != span->element.scalarType ||
            type->lanes != span->element.lanes)
            throw std::invalid_argument("Buffer '" + buffer.name +
                                        "' does not match the element type of shader input '" + resource.name + "'");
    }
    if (span != parameters.buffers.end())
        return {span->element.GetElementStride(), true};
    if (resource.elementStride == 0)
        throw std::logic_error("Fullscreen buffer input '" + resource.name + "' has no reflected element stride");
    return {resource.elementStride, false};
}

FullscreenBufferRange FullscreenBufferLayout::BindRange(const GraphBufferDesc &buffer, uint64_t byteSize,
                                                        const rhi::DeviceCaps &capabilities) const
{
    const auto alignment = capabilities.limits.minStorageBufferOffsetAlignment;
    constexpr auto maxShaderByteOffset = std::numeric_limits<uint32_t>::max();
    if (alignment == 0 || buffer.byteOffset % sizeof(uint32_t) != 0 || byteSize % stride != 0 ||
        byteSize > maxShaderByteOffset)
        throw std::invalid_argument("Fullscreen buffer '" + buffer.name + "' requires a packed 32-bit element span");
    const auto dataOffset = buffer.byteOffset % alignment;
    const auto bindingOffset = buffer.byteOffset - dataOffset;
    if ((!hasLogicalSpan && dataOffset != 0) || dataOffset > maxShaderByteOffset - byteSize ||
        !capabilities.IsStorageBufferRangeValid(bindingOffset, dataOffset + byteSize) || byteSize == 0)
        throw std::invalid_argument("Fullscreen buffer '" + buffer.name + "' has an unsupported binding range");
    return {bindingOffset, dataOffset + byteSize, static_cast<uint32_t>(dataOffset)};
}

namespace
{
bool IsDisplayTailPass(const GraphPassDesc &pass, std::string_view shader)
{
    if (pass.type != GraphPassType::Raster || pass.commands.size() != 1 || pass.readTextures.size() != 1 ||
        pass.writeColors.size() != 1 || pass.writeColors.front().first != 0 || !pass.writeDepth.empty() ||
        !pass.resolveColor.empty() || !pass.bufferAccesses.empty() || pass.sideEffect || !pass.events.empty() ||
        pass.clearColor || pass.clearDepth)
        return false;
    const auto &command = pass.commands.front();
    return command.type == GraphCommandType::FullscreenQuad && command.shaderName == shader && !command.depthTest &&
           !command.depthWrite && !command.alphaBlend && command.inputBindings.size() == 1 &&
           command.inputBindings.front().first == "source_tex" &&
           command.inputBindings.front().second == pass.readTextures.front();
}

bool IsFullResolutionHdr(const GraphTextureDesc &texture)
{
    return texture.format == rhi::PixelFormat::RGBA16SFloat && texture.width == 0 && texture.height == 0 &&
           texture.sizeDivisor <= 1 && texture.samples == 1 && !texture.isVolume;
}

bool ForwardResolvedColorToDisplay(RenderGraphDescription &desc, bool multisample)
{
    constexpr std::string_view copyShader = "infernux/internal/fullscreen_copy";
    const auto boundary = desc.linearOutputPassCount;
    if (!desc.outputDisplayEncoded || desc.linearOutputTexture != desc.outputTexture || boundary == 0 ||
        boundary >= desc.passes.size())
        return false;

    auto &passes = desc.passes;
    auto &toLinear = passes[boundary - 1];
    auto &encode = passes[boundary];
    if (encode.name != "_DisplayEncode" || !IsDisplayTailPass(toLinear, copyShader) ||
        !IsDisplayTailPass(encode, "infernux/internal/display_encode"))
        return false;

    const auto &color = desc.outputTexture;
    const auto resolved = toLinear.readTextures.front();
    if (toLinear.writeColors.front().second != color || encode.readTextures.front() != color)
        return false;

    const auto texture = [&](const std::string &name) {
        return std::find_if(desc.textures.begin(), desc.textures.end(),
                            [&](const auto &item) { return item.name == name; });
    };
    const auto camera = texture(color);
    const auto source = texture(resolved);
    if (camera == desc.textures.end() || !camera->IsViewColor() ||
        source == desc.textures.end() || !IsFullResolutionHdr(*source) ||
        (source->role != GraphTextureRole::Transient && source->role != GraphTextureRole::TemporalWrite))
        return false;

    // MSAA graphs already encode into the camera through a resolved input.
    // Copying a finished 1x FP16 post image to all samples only to resolve it
    // again would add a full-resolution write and read before this same draw.
    const auto intermediate = encode.writeColors.front().second;
    if (multisample) {
        if (intermediate != color)
            return false;
    } else {
        if (boundary + 1 >= passes.size())
            return false;
        const auto &toDisplay = passes[boundary + 1];
        const auto temporary = texture(intermediate);
        if (toDisplay.name != "_DisplayEncode_Commit" || !IsDisplayTailPass(toDisplay, copyShader) ||
            toDisplay.readTextures.front() != intermediate || toDisplay.writeColors.front().second != color ||
            temporary == desc.textures.end() || temporary->role != GraphTextureRole::Transient ||
            !IsFullResolutionHdr(*temporary) ||
            std::any_of(passes.begin(), passes.end(), [&](const auto &pass) {
                return &pass != &encode && &pass != &toDisplay &&
                       (pass.ReadsTexture(intermediate) || pass.WritesTexture(intermediate));
            }))
            return false;
        encode.writeColors.front().second = color;
        passes.erase(passes.begin() + boundary + 1);
        desc.textures.erase(temporary);
    }
    encode.readTextures.front() = resolved;
    encode.commands.front().inputBindings.front().second = resolved;
    passes.erase(passes.begin() + boundary - 1);
    desc.linearOutputTexture = resolved;
    --desc.linearOutputPassCount;
    return true;
}

void ForwardTemporalColorToPostEffects(RenderGraphDescription &desc)
{
    // The normalized display node already writes the camera attachment again.
    // Between TAA and that node only explicit reads in the final effect mount
    // can consume camera color. Forward equal FP16 texels from their producer.
    const auto boundary = desc.linearOutputPassCount;
    auto &passes = desc.passes;
    const auto &color = desc.outputTexture;
    if (boundary == 0 || boundary >= passes.size() || desc.linearOutputTexture == color ||
        passes[boundary].name != "_DisplayEncode" || !passes[boundary].WritesTexture(color))
        return;
    const auto encode = passes.begin() + boundary;
    const auto commit =
        std::find_if(passes.begin(), encode, [](const auto &pass) { return pass.name == "TAA_Commit"; });
    if (commit == passes.begin() || commit == encode ||
        !IsDisplayTailPass(*commit, "infernux/internal/fullscreen_copy") || commit->writeColors.front().second != color)
        return;
    const auto resolve = std::prev(commit);
    const auto &history = commit->readTextures.front();
    const auto *resolveCommand = resolve->PrimaryCommand();
    if (resolve->name != "TAA_Resolve" || !resolveCommand ||
        resolveCommand->shaderName != "infernux/post/temporal_aa" || !resolve->WritesTexture(history))
        return;
    const auto texture = std::find_if(desc.textures.begin(), desc.textures.end(),
                                      [&](const auto &item) { return item.name == history; });
    if (texture == desc.textures.end() || texture->role != GraphTextureRole::TemporalWrite ||
        !IsFullResolutionHdr(*texture))
        return;
    constexpr std::string_view finalMount = "effects/final/";
    for (auto pass = std::next(commit); pass != encode; ++pass) {
        const auto *command = pass->PrimaryCommand();
        if (pass->name.compare(0, finalMount.size(), finalMount) != 0 || pass->type != GraphPassType::Raster ||
            pass->commands.size() != 1 || command->type != GraphCommandType::FullscreenQuad || pass->sideEffect ||
            !pass->events.empty() || pass->WritesTexture(color) || pass->WritesTexture(history) ||
            (pass->ReadsTexture(color) && (!command->BindsResource(color) || pass->ReadsTexture(history))))
            return;
    }
    for (auto pass = std::next(commit); pass != encode; ++pass) {
        std::replace(pass->readTextures.begin(), pass->readTextures.end(), color, history);
        for (auto &binding : pass->commands.front().inputBindings)
            if (binding.second == color)
                binding.second = history;
    }
    passes.erase(commit);
    --desc.linearOutputPassCount;
}

void CommitCameraColor(
    RenderGraphDescription &desc, rhi::PixelFormat colorFormat,
    const std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> &acquireProgram)
{
    const auto source = std::find_if(desc.textures.begin(), desc.textures.end(),
                                     [&](const auto &texture) { return texture.name == desc.outputTexture; });
    if (source == desc.textures.end() || source->IsViewColor() || source->IsSampledImport() || source->IsDepth() ||
        source->isVolume || rhi::IsIntegerFormat(source->format) || rhi::IsIntegerFormat(colorFormat))
        return;

    const auto sourceName = source->name;
    const bool sameExtent = source->role != GraphTextureRole::Persistent && source->width == 0 && source->height == 0 &&
                            source->sizeDivisor <= 1;
    auto target = std::find_if(desc.textures.begin(), desc.textures.end(),
                               [](const auto &texture) { return texture.IsViewColor(); });
    if (target == desc.textures.end()) {
        auto &color = desc.textures.emplace_back();
        color.name = "__CameraOutputColor";
        color.role = GraphTextureRole::Camera;
        color.format = colorFormat;
        color.samples = 0;
        target = std::prev(desc.textures.end());
    }

    // Commit the local camera image before screen UI switches to the full
    // shared target. If the output is produced in the screen tail itself,
    // commit it there instead.
    const auto lastWriter = std::find_if(desc.passes.rbegin(), desc.passes.rend(),
                                         [&](const auto &pass) { return pass.WritesTexture(sourceName); });
    const auto boundary = std::find_if(lastWriter.base(), desc.passes.end(), [](const auto &pass) {
        const auto *command = pass.PrimaryCommand();
        return pass.type == GraphPassType::Present ||
               (command && command->type == GraphCommandType::DrawScreenUI && command->screenUIList != 0);
    });
    GraphPassDesc commit;
    commit.name = "__CommitCameraOutput";
    commit.readTextures = {sourceName};
    commit.writeColors = {{0, target->name}};
    auto &command = commit.commands.emplace_back();
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = sameExtent ? "infernux/internal/fullscreen_copy" : "infernux/internal/fullscreen_blit";
    command.fullscreenProgram = acquireProgram(command.shaderName);
    command.inputBindings = {{"source_tex", sourceName}};
    desc.passes.insert(boundary, std::move(commit));
    desc.outputTexture = target->name;
}
} // namespace

RenderGraphDescription NormalizeRenderGraphForOutput(
    RenderGraphDescription desc, bool hasOutputTexture, rhi::SampleCount actualSamples, rhi::PixelFormat colorFormat,
    const std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> &acquireProgram,
    bool forwardTemporalColor)
{
    if (hasOutputTexture) {
        desc.msaaSamples = static_cast<int>(actualSamples);
        if (!desc.linearOutputTexture.empty()) {
            if (desc.linearOutputPassCount > desc.passes.size())
                throw std::invalid_argument("RenderGraph linear output boundary exceeds its pass list");
            desc.passes.resize(desc.linearOutputPassCount);
            desc.outputTexture = desc.linearOutputTexture;
            desc.outputDisplayEncoded = false;
        }
        desc.passes.erase(std::remove_if(desc.passes.begin(), desc.passes.end(),
                                         [](const GraphPassDesc &pass) {
                                             const auto *command = pass.PrimaryCommand();
                                             return command && command->type == GraphCommandType::DrawScreenUI;
                                         }),
                          desc.passes.end());
    } else if (static_cast<int>(actualSamples) == desc.msaaSamples &&
               colorFormat == rhi::PixelFormat::RGBA16SFloat) {
        const bool multisample = actualSamples != rhi::SampleCount::One;
        if (ForwardResolvedColorToDisplay(desc, multisample) && !multisample && forwardTemporalColor)
            ForwardTemporalColorToPostEffects(desc);
    }
    CommitCameraColor(desc, colorFormat, acquireProgram);
    return desc;
}

MaterialPassPipelineDescriptor ResolveMaterialPass(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                   const rhi::RenderViewContext &view, bool invertCulling)
{
    MaterialPassPipelineDescriptor result;
    const auto *command = pass.PrimaryCommand();
    result.target = command ? command->shaderTarget : ShaderCompileTarget::Forward;
    // Light-space geometry is not reflected with the observing camera.
    result.invertCulling = invertCulling && command && command->type != GraphCommandType::DrawShadowCasters;
    result.samples = view.samples;
    const auto texture = [&](const std::string &name) -> const GraphTextureDesc & {
        const auto found = std::find_if(graph.textures.begin(), graph.textures.end(),
                                        [&](const GraphTextureDesc &item) { return item.name == name; });
        if (found == graph.textures.end())
            throw std::invalid_argument("Material pass references undeclared texture '" + name + "'");
        return *found;
    };
    const auto samples = [&](const GraphTextureDesc &item) {
        return ToRhiSampleCount(static_cast<int>(item.EffectiveSamples(static_cast<uint32_t>(view.samples))));
    };
    auto colors = pass.writeColors;
    std::sort(colors.begin(), colors.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[slot, name] : colors) {
        (void)slot;
        const auto &item = texture(name);
        result.colorFormats.push_back(item.EffectiveFormat(view));
        result.samples = samples(item);
    }
    // The topology builder's implicit color target applies only to a pass
    // without an explicit depth output; depth-only really means depth-only.
    if (UsesImplicitCameraColor(pass))
        result.colorFormats = {view.colorFormat};
    const auto setDepth = [&](const GraphTextureDesc &item) {
        result.depthFormat = item.EffectiveFormat(view);
        result.samples = samples(item);
    };
    if (!pass.writeDepth.empty()) {
        setDepth(texture(pass.writeDepth));
    } else if (const auto *depth = ResolveGraphReadOnlyDepth(graph, pass)) {
        setDepth(*depth);
        result.depthReadOnly = true;
    }
    return result;
}

} // namespace infernux
