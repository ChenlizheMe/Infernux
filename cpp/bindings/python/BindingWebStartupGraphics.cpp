#include <core/threading/JobSystem.h>
#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/RenderGraphFullscreen.h>
#include <function/renderer/rhi/RenderViewContext.h>
#include <function/renderer/shader/DeviceShaderProgram.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <function/resources/ShaderAsset/ShaderAuthorProgramCache.h>

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <set>
#include <unordered_map>

namespace infernux
{
namespace
{
using Json = nlohmann::json;

constexpr std::array<const char *, rhi::kPixelFormatCount> Formats{nullptr,
                                                                   "r8unorm",
                                                                   "rg8unorm",
                                                                   "rgba8unorm",
                                                                   "rgba8unorm-srgb",
                                                                   "bgra8unorm",
                                                                   "bgra8unorm-srgb",
                                                                   "r16float",
                                                                   "rg16float",
                                                                   "rgba16float",
                                                                   nullptr,
                                                                   "r32float",
                                                                   "rg32uint",
                                                                   "rgba32float",
                                                                   "rgb10a2unorm",
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   nullptr,
                                                                   "depth32float",
                                                                   "depth24plus-stencil8",
                                                                   "rgba32uint",
                                                                   nullptr};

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
        result["buffer"] = {
            {"type", type}, {"hasDynamicOffset", false}, {"minBindingSize", source.minBufferBindingSize}};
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
        Json desc = {
            {"layout", Append("createPipelineLayout", {{"bindGroupLayouts", std::move(groups)}})},
            {"primitive",
             {{"cullMode", "none"}, {"frontFace", "cw"}, {"topology", "triangle-list"}, {"unclippedDepth", false}}},
            {"multisample",
             {{"count", uint32_t(state.samples)}, {"mask", UINT32_MAX}, {"alphaToCoverageEnabled", false}}}};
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

class CookedFullscreenPrograms : public FullscreenRendererHost
{
  public:
    CookedFullscreenPrograms(const std::string &contentRoot, const std::string &resourceRoot,
                             const std::string &catalog, ShaderCodeTarget target, rhi::Device *device = nullptr)
        : m_target(target), m_device(device)
    {
        m_database.InitializeRuntime(contentRoot);
        m_database.AddReadOnlyScanRoot(resourceRoot);
        m_database.InstallRuntimeAssetCatalog(catalog, true);
    }

    rhi::Device &GetRhiDevice() noexcept override
    {
        return *m_device;
    }
    uint32_t GetFrameCount() const noexcept override
    {
        return 1;
    }
    uint32_t GetCurrentFrame() const noexcept override
    {
        return 0;
    }

    std::shared_ptr<const FullscreenProgram> AcquireProgram(const std::string &name) override
    {
        auto [entry, inserted] = m_programs.try_emplace(name);
        if (!inserted)
            return entry->second;
        auto guid = m_database.GetGuidFromPath(name);
        if (guid.empty())
            guid = m_database.GetPathFromGuid(name).empty() ? m_database.FindShaderGuidById(name, "fragment") : name;
        if (guid.empty())
            return {};
        const auto selected = ShaderAuthorProgramSelection(guid, {}, m_target);
        const auto record = FindShaderAuthorProgram(m_database, selected, ShaderProjectSurfaceReader(m_database));
        if (!record)
            return {};
        const auto &targets = record->compilation->targets;
        const auto target =
            std::find_if(targets.begin(), targets.end(), [this](const auto &code) { return code.target == m_target; });
        if (target == targets.end())
            return {};
        auto program = std::make_shared<FullscreenProgram>();
        program->shaderId = name;
        program->assetGuid = std::move(guid);
        program->code = std::shared_ptr<const ShaderTargetCode>(record->compilation, &*target);
        program->SetSchema(record->schema);
        entry->second = std::move(program);
        return entry->second;
    }

  private:
    AssetDatabase m_database;
    std::unordered_map<std::string, std::shared_ptr<const FullscreenProgram>> m_programs;
    ShaderCodeTarget m_target;
    rhi::Device *m_device;
};

std::string CookGraphics(const RenderGraphDescription &source, const std::string &contentRoot,
                         const std::string &resourceRoot, const std::string &catalog)
{
    CookedFullscreenPrograms programs(contentRoot, resourceRoot, catalog, ShaderCodeTarget::Wgsl);
    const auto acquire = [&](const std::string &name) { return programs.AcquireProgram(name); };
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

std::string CookVulkanGraphics(const std::vector<RenderGraphDescription> &graphs, const std::string &contentRoot,
                               const std::string &resourceRoot, const std::string &catalog)
{
    CookedFullscreenPrograms programs(contentRoot, resourceRoot, catalog, ShaderCodeTarget::SpirV);
    std::set<std::string> signatures;
    Json pipelines = Json::array();
    for (const auto &graph : graphs) {
        rhi::RenderViewContext view;
        view.colorFormat = rhi::PixelFormat::RGBA16SFloat;
        view.depthFormat = rhi::PixelFormat::D32SFloat;
        view.samples = static_cast<rhi::SampleCount>(std::max(1, graph.msaaSamples));
        for (const auto &pass : graph.passes) {
            const auto *command = pass.PrimaryCommand();
            if (pass.type != GraphPassType::Raster || !command || command->type != GraphCommandType::FullscreenQuad)
                continue;
            const bool readsWorldRays =
                std::any_of(command->inputBindings.begin(), command->inputBindings.end(),
                            [](const auto &input) { return input.first == "ray_lit_materials"; });
            if (pass.writeColors.empty())
                continue;
            const auto attachments = ResolveMaterialPass(graph, pass, view);
            const auto key = GraphFullscreenPipelineKey(pass, *command, attachments, {});
            const auto program = programs.AcquireProgram(key.shaderName);
            // Only a cooked shader can be requested by asset identity before
            // the scene exists. Runtime-only programs stay with the graph.
            if (!readsWorldRays && !program)
                continue;
            size_t cost = 0;
            if (program) {
                for (const auto &entry : program->code->entries)
                    cost += entry.code.size();
            }
            Json entry = {{"shader", key.shaderName},
                          {"samples", key.samples},
                          {"colors", attachments.colorFormats},
                          {"depth", key.depthFormat},
                          {"depth_test", key.depth.testEnabled},
                          {"depth_write", key.depth.writeEnabled},
                          {"compare", key.depth.compare},
                          {"blend", key.alphaBlend},
                          {"write_mask", key.colorWriteMask},
                          {"cost", cost}};
            // World-ray pipelines use the desktop compiler workers. Ordinary
            // post passes are small enough for the renderer's async device queue.
            if (!readsWorldRays)
                entry["preload_guid"] = program->assetGuid;
            if (signatures.insert(entry.dump()).second)
                pipelines.push_back(std::move(entry));
        }
    }
    return pipelines.empty() ? std::string{} : pipelines.dump();
}

std::string CompileVulkanGraphicsCache(const std::string &document, const std::string &contentRoot,
                                       const std::string &resourceRoot, const std::string &catalog,
                                       const std::string &directory, uint32_t workers)
{
    struct WorkerJobs
    {
        explicit WorkerJobs(uint32_t count)
        {
            JobSystem::Initialize(count);
        }
        ~WorkerJobs()
        {
            JobSystem::Shutdown();
        }
    } jobs(workers);
    vk::VkDeviceContext context;
    vk::DeviceConfig config;
    config.presentation = false;
    config.compileGraphicsPipelines = true;
    config.pipelineCacheDirectory = directory;
    if (!context.InitializeInstance(config) || !context.InitializeDevice(VK_NULL_HANDLE, config))
        throw std::runtime_error("Could not initialize the Vulkan compile worker");

    auto &device = context.GetRhiDevice();
    auto programs = std::make_shared<CookedFullscreenPrograms>(contentRoot, resourceRoot, catalog,
                                                               ShaderCodeTarget::SpirV, &device);
    FullscreenPipelineCache cache(programs);
    std::vector<std::shared_ptr<FullscreenPipeline>> pending;
    for (auto &recipe : ReadFullscreenPipelineRecipes(document)) {
        auto &key = recipe.second;
        key.program = cache.AcquireProgram(key.shaderName);
        pending.push_back(cache.PreparePipeline(key));
    }
    for (const auto &pipeline : pending) {
        pipeline->WaitUntilReady();
        (void)pipeline->TryPublish();
    }
    device.FlushPipelineCache();
    return device.PipelineCachePath();
}
} // namespace

void RegisterWebStartupGraphicsCook(pybind11::module_ &module)
{
    module.def("_cook_web_startup_graphics", &CookGraphics, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("_cook_vulkan_startup_graphics", &CookVulkanGraphics,
               pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("_compile_vulkan_graphics_cache", &CompileVulkanGraphicsCache,
               pybind11::call_guard<pybind11::gil_scoped_release>());
}
} // namespace infernux
