#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/RenderGraphFullscreen.h>
#include <function/renderer/rhi/RenderViewContext.h>
#include <function/renderer/shader/DeviceShaderProgram.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/ShaderAsset/ShaderAuthorProgramCache.h>

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <pybind11/pybind11.h>
#include <unordered_map>

namespace infernux
{
namespace
{
using Json = nlohmann::json;

constexpr std::array<const char *, rhi::kPixelFormatCount> Formats{
    nullptr, "r8unorm", "rg8unorm", "rgba8unorm", "rgba8unorm-srgb", "bgra8unorm", "bgra8unorm-srgb",
    "r16float", "rg16float", "rgba16float", nullptr, "r32float", "rg32uint", "rgba32float",
    "rgb10a2unorm", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    "depth32float", "depth24plus-stencil8", "rgba32uint", nullptr
};

Json Binding(const rhi::BindingLayoutEntry &source)
{
    constexpr std::array dimensions{"1d", "", "2d", "2d-array", "3d", "cube", "cube-array"};
    constexpr std::array samples{"float", "unfilterable-float", "sint", "uint"};
    constexpr std::array samplers{"filtering", "non-filtering", "comparison"};
    constexpr std::array access{"write-only", "read-only", "read-write"};
    Json result = {{"binding", source.binding}, {"visibility", uint32_t(source.visibility)}};
    switch (source.type) {
    case rhi::BindingType::UniformBuffer:
    case rhi::BindingType::StorageBuffer: {
        const bool uniform = source.type == rhi::BindingType::UniformBuffer;
        const char *type = uniform ? "uniform" : (source.readOnlyStorage ? "read-only-storage" : "storage");
        result["buffer"] = {{"type", type}, {"hasDynamicOffset", false}, {"minBindingSize", source.minBufferBindingSize}};
        break;
    }
    case rhi::BindingType::SampledTexture:
        result["texture"] = {{"sampleType", source.depthRead ? "depth" : samples[size_t(source.sampleType)]},
                             {"viewDimension", dimensions[size_t(source.viewDimension)]},
                             {"multisampled", source.multisampled}};
        break;
    case rhi::BindingType::Sampler:
        result["sampler"] = {{"type", samplers[size_t(source.samplerType)]}};
        break;
    case rhi::BindingType::StorageTexture:
        result["storageTexture"] = {{"access", access[size_t(source.storageAccess)]},
                                    {"format", Formats[size_t(source.storageFormat)]},
                                    {"viewDimension", dimensions[size_t(source.viewDimension)]}};
        break;
    case rhi::BindingType::CombinedTextureSampler:
        return nullptr;
    }
    return result;
}

struct StartupGraphicsArchive
{
    Json entries = Json::array();
    std::unordered_map<std::string, size_t> indexes;

    Json Append(const char *method, Json descriptor)
    {
        auto [it, inserted] = indexes.try_emplace(std::string(method) + "=" + descriptor.dump(), entries.size());
        if (inserted)
            entries.push_back({{"method", method}, {"descriptor", std::move(descriptor)}});
        return {{"$ref", it->second}};
    }

    void Add(const FullscreenPipelineKey &key)
    {
        const auto state = DescribeFullscreenPipeline(key);
        const auto stages = SelectGraphicsShaderEntries(*key.program->code);
        const auto linked = LinkShaderStages(stages);
        const auto layouts = DescribeShaderBindingLayouts(linked);
        if (linked.rootConstants || state.renderingSignature.depthFormat != rhi::PixelFormat::Undefined ||
            std::any_of(state.colorTargets.begin(), state.colorTargets.begin() + state.colorTargetCount,
                        [](const auto &target) { return target.blendEnabled || !Formats[size_t(target.format)]; }))
            return;
        if (std::any_of(linked.resources.begin(), linked.resources.end(), [](const auto &resource) {
                const auto &binding = resource.binding;
                return binding.count != 1 || binding.type == rhi::BindingType::CombinedTextureSampler ||
                       binding.viewDimension == rhi::TextureViewDimension::Texture1DArray ||
                       (binding.type == rhi::BindingType::StorageTexture && !Formats[size_t(binding.storageFormat)]);
            }))
            return;

        Json groups = Json::array();
        for (const auto &layout : layouts) {
            Json bindings = Json::array();
            for (uint32_t index = 0; index < layout.entryCount; ++index)
                bindings.push_back(Binding(layout.entries[index]));
            groups.push_back(Append("createBindGroupLayout", {{"entries", std::move(bindings)}}));
        }
        Json desc = {{"layout", Append("createPipelineLayout", {{"bindGroupLayouts", std::move(groups)}})},
                     {"primitive", {{"cullMode", "none"}, {"frontFace", "cw"}, {"topology", "triangle-list"},
                                     {"unclippedDepth", false}}},
                     {"multisample", {{"count", uint32_t(state.samples)}, {"mask", UINT32_MAX},
                                       {"alphaToCoverageEnabled", false}}}};
        for (const auto &stage : stages) {
            const auto &entry = stage.program.entries[stage.entry];
            std::string code(reinterpret_cast<const char *>(entry.code.data()), entry.code.size());
            const char *name = entry.stage == rhi::ShaderStage::Vertex ? "vertex" : "fragment";
            desc[name] = {{"module", Append("createShaderModule", {{"code", std::move(code)}})},
                          {"entryPoint", entry.name}};
        }
        auto &targets = desc["fragment"]["targets"] = Json::array();
        for (uint32_t index = 0; index < state.colorTargetCount; ++index) {
            const auto &target = state.colorTargets[index];
            targets.push_back({{"format", Formats[size_t(target.format)]}, {"writeMask", target.writeMask}});
        }
        (void)Append("createRenderPipelineAsync", std::move(desc));
    }
};

std::string CookGraphics(const RenderGraphDescription &source, const std::string &contentRoot,
                         const std::string &resourceRoot, const std::string &catalog)
{
    AssetDatabase database;
    database.InitializeRuntime(contentRoot);
    database.AddReadOnlyScanRoot(resourceRoot);
    database.InstallRuntimeAssetCatalog(catalog, true);
    const auto surfaces = ShaderProjectSurfaceReader(database);
    std::unordered_map<std::string, std::shared_ptr<const FullscreenProgram>> programs;
    const auto acquire = [&](const std::string &name) -> std::shared_ptr<const FullscreenProgram> {
        auto [entry, inserted] = programs.try_emplace(name);
        if (!inserted)
            return entry->second;
        auto guid = database.GetGuidFromPath(name);
        if (guid.empty())
            guid = database.GetPathFromGuid(name).empty() ? database.FindShaderGuidById(name, "fragment") : name;
        if (guid.empty())
            return {};
        const auto selected = ShaderAuthorProgramSelection(guid, {}, ShaderCodeTarget::Wgsl);
        const auto record = FindShaderAuthorProgram(database, selected, surfaces);
        if (!record)
            return {};
        const auto &targets = record->compilation->targets;
        const auto target = std::find_if(targets.begin(), targets.end(), [](const auto &code) {
            return code.target == ShaderCodeTarget::Wgsl;
        });
        if (target == targets.end())
            return {};
        auto program = std::make_shared<FullscreenProgram>();
        program->shaderId = name;
        program->assetGuid = std::move(guid);
        program->code = std::shared_ptr<const ShaderTargetCode>(record->compilation, &*target);
        program->schema = record->schema;
        entry->second = std::move(program);
        return entry->second;
    };
    rhi::RenderViewContext view;
    view.colorFormat = rhi::PixelFormat::RGBA16SFloat;
    view.depthFormat = rhi::PixelFormat::D32SFloat;
    view.samples = static_cast<rhi::SampleCount>(std::max(1, source.msaaSamples));
    const auto graph = NormalizeRenderGraphForOutput(source, false, view.samples, view.colorFormat, acquire);
    StartupGraphicsArchive archive;
    for (const auto &pass : graph.passes) {
        if (pass.type != GraphPassType::Raster)
            continue;
        for (const auto &command : pass.commands) {
            if (command.type != GraphCommandType::FullscreenQuad)
                continue;
            if (auto program = acquire(command.shaderName)) {
                const auto attachments = ResolveMaterialPass(graph, pass, view);
                archive.Add(GraphFullscreenPipelineKey(pass, command, attachments, std::move(program)));
            }
        }
    }
    return archive.entries.empty() ? std::string{} : archive.entries.dump();
}
} // namespace

void RegisterWebStartupGraphicsCook(pybind11::module_ &module)
{
    module.def("_cook_web_startup_graphics", &CookGraphics, pybind11::call_guard<pybind11::gil_scoped_release>());
}
} // namespace infernux
