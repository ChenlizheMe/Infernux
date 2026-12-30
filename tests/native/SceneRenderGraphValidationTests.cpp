#include <function/renderer/FullscreenRenderer.h>
#include <function/renderer/GameScreenOutput.h>
#include <function/renderer/RenderGraphFullscreen.h>
#include <function/renderer/RenderGraphTemporalHistory.h>
#include <function/renderer/RenderGraphTransfer.h>
#include <function/renderer/RenderGraphWork.h>
#include <function/renderer/RendererSelection.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/RhiRenderGraphProgram.h>
#include <function/renderer/SceneDrawRouting.h>
#include <function/renderer/SceneMaterialResourceVisits.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/SceneShadowMeshDemand.h>
#include <function/renderer/gui/WorldUIDepthReplay.h>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/scene/Camera.h>
#include <function/scene/Light.h>
#include <function/scene/LightingData.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace infernux;

namespace
{

void CheckMaterialResourceVisits()
{
    auto first = std::make_shared<InxMaterial>();
    auto other = std::make_shared<InxMaterial>();
    DrawCall draw;
    draw.material = first;
    draw.identity.domain = RenderDomain::SceneGeometry;
    SceneMaterialResourceVisits visits;
    draw.frustumVisible = false;
    assert(!visits.For(*first).IncludeDirect(draw));
    draw.frustumVisible = true;
    auto parameters = std::make_shared<RendererParameterBlock>();
    parameters->buffers.emplace("deformation", nullptr);
    draw.parameterBlock = parameters;
    assert(visits.For(*first).IncludeDirect(draw));
    draw.parameterBlock.reset();
    assert(visits.For(*first).IncludeDirect(draw));
    draw.material = other;
    assert(visits.For(*other).IncludeDirect(draw));
    draw.material = first;
    assert(!visits.For(*first).IncludeDirect(draw));
    draw.parameterBlock = parameters;
    assert(visits.For(*first).IncludeDirect(draw));
    draw.parameterBlock.reset();
    draw.identity.domain = RenderDomain::Skybox;
    assert(visits.For(*first).IncludeDirect(draw));
    assert(!visits.For(*first).IncludeDirect(draw));
    // Subsequent frames must choose from the current visible instances.
    SceneMaterialResourceVisits nextFrame;
    assert(nextFrame.For(*first).IncludeDirect(draw));
}

void CheckMaterialPassResourceReads()
{
    for (const auto target : {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl}) {
        auto module = std::make_shared<ShaderTargetCode>();
        module->target = target;
        module->entries.resize(3);
        auto &vertex = module->entries[0];
        auto &shadow = module->entries[1];
        auto &forward = module->entries[2];
        vertex.stage = rhi::ShaderStage::Vertex;
        shadow.stage = forward.stage = rhi::ShaderStage::Fragment;
        vertex.bindings = {{0, 9}};          // A real vertex deformation buffer.
        shadow.bindings = {{0, 1}};          // Alpha coverage samples only the cutout texture.
        forward.bindings = {{0, 3}, {0, 7}}; // Reflection texture and color-only buffer.
        const std::array<std::pair<const char *, uint32_t>, 4> resources{
            {{"coverage", 1}, {"reflection", 3}, {"color_data", 7}, {"deformation", 9}}};
        for (const auto &[name, binding] : resources) {
            ShaderResourceLayout resource;
            resource.name = name;
            resource.set = 0;
            resource.binding.binding = binding;
            module->resources.push_back(std::move(resource));
        }
        ShaderProgramArtifact program;
        program.variants.push_back({ShaderCompileTarget::Forward, 0, {{module, &vertex, &forward}}});
        program.variants.push_back({ShaderCompileTarget::Shadow, 0, {{module, &vertex, &shadow}}});
        assert(SceneMaterialPassReadsResource(program, ShaderCompileTarget::Forward, target, "reflection"));
        assert(!SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "reflection"));
        assert(!SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "color_data"));
        assert(SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "coverage"));
        assert(SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "deformation"));
        shadow.bindings.clear();
        assert(!SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "coverage"));
        assert(SceneMaterialPassReadsResource(program, ShaderCompileTarget::Shadow, target, "deformation"));
        assert(!SceneMaterialPassReadsResource(program, ShaderCompileTarget::Depth, target, "coverage"));
    }
}

void CheckComputeWorkDeclarations()
{
    using namespace rhi;
    using Usage = GraphResourceUsage;
    RhiRenderGraphProgram program;
    const auto image = program.AddPreparedResource({"Image", GraphResourceType::Texture2D, 1});
    const auto buffer = program.AddPreparedResource({"Arguments", GraphResourceType::Buffer, 1});
    auto &versions = program.ResourceVersions();
    const auto seed = program.AddPass({"Seed", GraphPassType::Raster, 1}).id;
    program.Declarations()[seed].writes.push_back(versions.Advance(image));

    const GraphWorkAccess uniform{"uniform", TextureLayout::Undefined, Access::UniformRead,
                                  PipelineStage::ComputeShader, false};
    const GraphWorkAccess indirect{"arguments", TextureLayout::Undefined, Access::IndirectRead,
                                   PipelineStage::DrawIndirect, false};
    const GraphWorkAccess output{"image", TextureLayout::General, Access::None, PipelineStage::None, true};
    const GraphWorkAccess outputAlias{"image_alias", TextureLayout::General, Access::None, PipelineStage::None, true};
    const auto resolve = [&](const GraphWorkAccess &use) {
        return versions.Latest(use.IsTexture() ? image.id : buffer.id);
    };
    const auto declare = [&](const char *name, GraphWorkNode node) {
        const auto pass = program.AddPass({name, GraphPassType::Compute, 1}).id;
        GraphWorkPassPlan work{QueueRole::Compute, false, {}};
        work.nodes.push_back(std::move(node));
        DeclareGraphWorkNode(program, pass, work, 0, resolve);
        return pass;
    };
    const auto partial =
        declare("Partial", {{{uniform, true}, {indirect, true}, {output, false}, {outputAlias, true}}});
    const auto &declared = program.Declarations()[partial];
    assert(declared.writes.size() == 1 && declared.writes.front().resource.version == 2);
    assert(declared.reads.size() == 2);
    assert(declared.reads[0].access == (Access::UniformRead | Access::IndirectRead));
    assert(declared.reads[0].stages == (PipelineStage::ComputeShader | PipelineStage::DrawIndirect));
    assert((declared.reads[0].usage & Usage::IndirectArgument) != Usage::None);
    assert(declared.reads[1].retainProducer);
    assert(program.PassQueue(partial) == QueueRole::Compute);
    assert((program.CompileDeclaredStructure(versions.Latest(image.id)).schedule.order ==
            std::vector<uint32_t>{seed, partial}));

    const auto clear = declare("Overwrite", {{{output, false}}});
    assert((program.Declarations()[clear].writes.front().usage & Usage::Discard) != Usage::None);
    assert(
        (program.CompileDeclaredStructure(versions.Latest(image.id)).schedule.order == std::vector<uint32_t>{clear}));

    GraphPassDesc authored;
    authored.name = "UserWork";
    authored.type = GraphPassType::Compute;
    authored.asyncCompute = true;
    authored.sideEffect = true;
    authored.commands.emplace_back().type = GraphCommandType::ComputeWork;
    RenderGraphWorkStorage storage;
    storage.passUses.emplace(authored.name, std::make_shared<const std::vector<GraphWorkDispatchUse>>(
                                                std::vector<GraphWorkDispatchUse>{{uniform}, {uniform, indirect}}));
    std::vector<uint32_t> dispatchNodes;
    DeclareAuthoredGraphWork(program, {}, authored, {}, 8,
                             {
                                 [&](const std::string &name, uint32_t dispatch) {
                                     assert(dispatch == dispatchNodes.size());
                                     const auto id = program.AddPass({name, GraphPassType::Compute, 1}).id;
                                     dispatchNodes.push_back(id);
                                     return id;
                                 },
                                 resolve,
                                 [&]() -> const RenderGraphWorkStorage & { return storage; },
                             });
    assert(dispatchNodes.size() == 2);
    for (uint32_t i = 0; i < dispatchNodes.size(); ++i) {
        const auto id = dispatchNodes[i];
        assert(program.Pass(id).name == "UserWork/" + std::to_string(i) && program.Pass(id).computeScope == 8);
        assert(program.PassQueue(id) == QueueRole::Compute && program.Declarations()[id].sideEffect);
        assert(std::holds_alternative<rhi::ComputePassExecuteCallback>(program.PassWork(id).commands));
    }
}

void CheckGroupedShadowCulling()
{
    using lighting::ShadowViewType;
    lighting::ShadowFrame frame;
    auto &directional = frame.views.emplace_back();
    directional.type = ShadowViewType::DirectionalCascade;
    directional.cullingMask = 3;
    directional.viewProjection = glm::mat4(1.0f);
    auto &spot = frame.views.emplace_back();
    spot.type = ShadowViewType::Spot;
    spot.cullingMask = 1;
    spot.viewProjection = glm::mat4(1.0f);

    std::vector<DrawCall> draws(200);
    for (size_t index = 0; index < draws.size(); ++index) {
        auto &draw = draws[index];
        const float x = index < 64 ? 0.25f : index < 128 ? 2.0f : 0.25f;
        const float z = index < 128 ? 0.5f : 2.0f;
        draw.castsShadows = true;
        draw.layerMask = 1;
        draw.worldBounds = {glm::vec3(x, 0.0f, z), glm::vec3(x + 0.1f, 0.1f, z + 0.1f)};
    }
    draws[129].castsShadows = false;
    draws[130].layerMask = 4;
    draws[131].worldBounds = {glm::vec3(1.0f), glm::vec3(-1.0f)};
    draws[132].devicePose.value = std::make_shared<RenderPoseValue>();

    SceneShadowMeshDemand demand;
    SceneShadowCasterGroups groups;
    std::vector<uint64_t> masks;
    const auto compare = [&] {
        demand.BuildViewMasks(draws, groups, masks);
        for (size_t index = 0; index < draws.size(); ++index)
            assert(masks[index] == demand.ViewMask(draws[index]));
    };
    assert(demand.Prepare(frame));
    assert(!demand.Prepare(frame));
    SceneShadowMeshDemand::PrepareGroups(draws, groups);
    compare();
    assert(masks[0] == 3 && masks[64] == 0 && masks[128] == 1);
    assert(masks[129] == 0 && masks[130] == 0 && masks[131] == 3 && masks[132] == 3);

    frame.views[0].cullingMask = 4;
    frame.views[1].viewProjection[3].x = -2.0f;
    assert(demand.Prepare(frame));
    compare();
    assert(masks[0] == 0 && masks[64] == 2 && masks[130] == 1);

    draws[64].worldBounds = draws[0].worldBounds;
    SceneShadowMeshDemand::PrepareGroups(draws, groups);
    compare();
    assert(masks[64] == 0);

    // Directional cascade frustum-extrusion planes must retain upstream casters
    // that project onto the camera slice while rejecting casters inside the
    // light-space ortho box whose shadow falls outside the camera slice.
    lighting::ShadowCamera cam{};
    cam.position = glm::vec3(0.0f, 2.0f, 0.0f);
    cam.forward = glm::vec3(0.0f, 0.0f, 1.0f);
    cam.right = glm::vec3(1.0f, 0.0f, 0.0f);
    cam.up = glm::vec3(0.0f, 1.0f, 0.0f);
    cam.verticalFovRadians = glm::radians(48.0f);
    cam.aspect = 16.0f / 9.0f;
    const glm::vec3 sunRayDir = glm::normalize(glm::vec3(0.6f, -0.7f, -0.35f));
    lighting::ShadowFrame dirFrame{};
    dirFrame.atlasSize = 4096;
    dirFrame.views.push_back(lighting::BuildStableDirectionalCascade(1u, 3u, cam, sunRayDir, 32.0f, 112.0f,
                                                                     lighting::ShadowAtlasRect{0, 0, 2048, 4}));
    assert(dirFrame.views[0].cullingPlaneCount >= 6u);
    SceneShadowMeshDemand dirDemand(dirFrame);
    DrawCall upstreamCaster{};
    upstreamCaster.castsShadows = true;
    upstreamCaster.layerMask = 1;
    const glm::vec3 receiverPt = cam.position + cam.forward * 60.0f;
    const glm::vec3 upstreamPt = receiverPt - sunRayDir * 40.0f;
    upstreamCaster.worldBounds = {upstreamPt - glm::vec3(0.5f), upstreamPt + glm::vec3(0.5f)};
    assert(dirDemand.Includes(upstreamCaster));

    // A caster near splitNear = 32m but shifted laterally to x = +55m (inside the
    // far-slice width of the light ortho box, yet outside the narrow near camera
    // frustum and downstream of the sun ray) cannot shadow the slice.
    DrawCall offSliceCaster{};
    offSliceCaster.castsShadows = true;
    offSliceCaster.layerMask = 1;
    const glm::vec3 offSlicePt = cam.position + cam.forward * 34.0f + cam.right * 62.0f + sunRayDir * 12.0f;
    offSliceCaster.worldBounds = {offSlicePt - glm::vec3(0.5f), offSlicePt + glm::vec3(0.5f)};
    assert(!dirDemand.Includes(offSliceCaster));
}

rhi::RenderViewContext FixtureView(uint32_t samples, uint32_t width, uint32_t height)
{
    rhi::RenderViewContext view;
    view.width = width;
    view.height = height;
    view.colorFormat = rhi::PixelFormat::RGBA16SFloat;
    view.depthFormat = rhi::PixelFormat::D32SFloat;
    view.samples = static_cast<rhi::SampleCount>(samples);
    return view;
}

bool ValidateRenderGraphDescription(const RenderGraphDescription &graph, uint32_t samples, uint32_t width = 0,
                                    uint32_t height = 0)
{
    return infernux::ValidateRenderGraphDescription(graph, FixtureView(samples, width, height));
}

GraphTextureDesc CameraAttachment(std::string name, rhi::PixelFormat format)
{
    GraphTextureDesc result{std::move(name), format};
    result.samples = 0;
    result.role = GraphTextureRole::Camera;
    return result;
}

void CheckScreenColorContract()
{
    using Issue = GameScreenColorIssue;
    const glm::vec4 full{0, 0, 1, 1}, half{0, 0, 0.5f, 1};
    assert(PreservesCameraScreenColor(half, CameraClearFlags::SolidColor));
    assert(PreservesCameraScreenColor(full, CameraClearFlags::DepthOnly));
    assert(PreservesCameraScreenColor(full, CameraClearFlags::DontClear));
    assert(!PreservesCameraScreenColor(full, CameraClearFlags::SolidColor));
    assert(!PreservesCameraScreenColor(full, CameraClearFlags::Skybox));

    GameScreenColorContract matching;
    matching.Append(true, true);
    matching.Append(true, true);
    assert(matching.Check(true) == Issue::None);
    assert(matching.Check(false) == Issue::PreservedFrame);

    GameScreenColorContract mixed;
    mixed.Append(true, false);
    mixed.Append(false, true);
    assert(mixed.Check() == Issue::MixedLayers);

    GameScreenColorContract replacement;
    replacement.Append(true, false);
    replacement.Append(false, false);
    assert(replacement.Check(true) == Issue::None && !replacement.displayEncoded);
}

void CheckMaterialGraphPublication()
{
    auto material = std::make_shared<InxMaterial>();
    material->SetName("initial");
    auto selection = std::make_shared<RendererSelection>(material);
    const auto renderer = RenderProxyHandle::FromScene({1, 1, 1}, {2, 1, 1});
    selection->Set(renderer);

    RenderGraphDescription graph;
    graph.sourceRevision = 1;
    auto &draw = graph.passes.emplace_back().commands.emplace_back();
    draw.type = GraphCommandType::DrawRenderers;
    draw.rendererSelection = selection;
    const auto publish = [&] { return AcquireRenderGraphPublication(graph, [](const auto &) {}, {}); };
    const auto captured = [](const auto &publication) {
        return publication->passes.front().commands.front().rendererSelection;
    };

    const auto initial = publish();
    assert(publish() == initial);

    material->SetName("updated");
    const auto updated = publish();
    assert(updated != initial && publish() == updated);
    assert(captured(initial)->Material()->GetName() == "initial");
    assert(captured(updated)->Material()->GetName() == "updated");

    selection->Remove(renderer);
    const auto removed = publish();
    assert(removed != updated && publish() == removed);
    assert(captured(updated)->Size() == 1 && captured(removed)->Size() == 0);
}

void CheckDisplayTailForwarding()
{
    constexpr auto hdr = rhi::PixelFormat::RGBA16SFloat;
    constexpr auto one = rhi::SampleCount::One;
    const auto program = [](const std::string &) { return std::shared_ptr<const FullscreenProgram>{}; };
    RenderGraphDescription graph;
    graph.msaaSamples = 1;
    graph.outputTexture = graph.linearOutputTexture = "color";
    graph.outputDisplayEncoded = true;
    graph.linearOutputPassCount = 2;
    graph.textures = {CameraAttachment("color", hdr), {"resolved_taa", hdr}, {"encoded", hdr}};
    graph.textures[1].role = GraphTextureRole::TemporalWrite;
    const auto fullscreen = [&](const char *name, const char *shader, const char *source, const char *destination) {
        auto &pass = graph.passes.emplace_back();
        pass.name = name;
        pass.readTextures = {source};
        pass.writeColors = {{0, destination}};
        auto &cmd = pass.commands.emplace_back();
        cmd.type = GraphCommandType::FullscreenQuad;
        cmd.shaderName = shader;
        cmd.inputBindings = {{"source_tex", source}};
    };
    fullscreen("TAA_Resolve", "infernux/post/temporal_aa", "color", "resolved_taa");
    fullscreen("TAA_Commit", "infernux/internal/fullscreen_copy", "resolved_taa", "color");
    fullscreen("_DisplayEncode", "infernux/internal/display_encode", "color", "encoded");
    fullscreen("_DisplayEncode_Commit", "infernux/internal/fullscreen_copy", "encoded", "color");
    auto &overlay = graph.passes.emplace_back();
    overlay.name = "custom overlay";
    overlay.writeColors = {{0, "color"}};

    const auto screen = NormalizeRenderGraphForOutput(graph, false, one, hdr, program);
    assert(screen.passes.size() == 3 && screen.textures.size() == 2);
    assert(screen.passes[1].name == "_DisplayEncode" && screen.passes[2].name == "custom overlay");
    assert(screen.passes[1].ReadsTexture("resolved_taa") && !screen.passes[1].ReadsTexture("color"));
    assert(screen.passes[1].WritesTexture("color") && screen.outputTexture == "color");
    assert(screen.linearOutputTexture == "resolved_taa" && screen.linearOutputPassCount == 1);

    const auto target = NormalizeRenderGraphForOutput(graph, true, one, hdr, program);
    assert(target.passes.size() == 2 && target.passes.back().name == "TAA_Commit");
    assert(target.outputTexture == "color" && !target.outputDisplayEncoded);

    const auto simple = graph;
    graph.passes.resize(2);
    graph.textures.push_back({"graded", hdr});
    fullscreen("effects/final/Grade", "infernux/post/color_adjustments", "color", "graded");
    fullscreen("effects/final/Commit", "infernux/internal/fullscreen_copy", "graded", "color");
    graph.linearOutputPassCount = 4;
    graph.passes.insert(graph.passes.end(), simple.passes.begin() + 2, simple.passes.end());
    const auto filtered = NormalizeRenderGraphForOutput(graph, false, one, hdr, program, true);
    assert(filtered.passes.size() == 4 && filtered.linearOutputPassCount == 2);
    assert(filtered.passes[0].WritesTexture("resolved_taa"));
    assert(filtered.passes[1].ReadsTexture("resolved_taa") && !filtered.passes[1].ReadsTexture("color"));
    assert(filtered.passes[1].PrimaryCommand()->inputBindings.front().second == "resolved_taa");
    assert(filtered.passes[2].ReadsTexture("graded") && filtered.passes[2].WritesTexture("color"));
    assert(graph.passes[2].ReadsTexture("color"));
    graph.passes[2].name = "Independent custom reader";
    const auto separate = NormalizeRenderGraphForOutput(graph, false, one, hdr, program, true);
    assert(separate.passes[1].name == "TAA_Commit" && separate.passes[2].ReadsTexture("color"));
    graph = simple;

    graph.passes[0].name = "ToneMap_Apply";
    graph.passes[0].commands.front().shaderName = "infernux/post/tonemapping";
    graph.passes[1].name = "effects/final/Commit";
    graph.textures[1].role = GraphTextureRole::Transient;
    const auto post = NormalizeRenderGraphForOutput(graph, false, one, hdr, program);
    assert(post.passes.size() == 3 && post.textures.size() == 2);
    assert(post.passes[1].ReadsTexture("resolved_taa") && post.passes[1].WritesTexture("color"));
    assert(post.linearOutputTexture == "resolved_taa" && post.linearOutputPassCount == 1);

    auto ms = graph;
    ms.msaaSamples = 4;
    ms.textures.pop_back();
    ms.passes[2].writeColors.front().second = "color";
    ms.passes.erase(ms.passes.begin() + 3);
    constexpr auto four = rhi::SampleCount::Four;
    const auto direct = NormalizeRenderGraphForOutput(ms, false, four, hdr, program);
    assert(direct.passes.size() == 3 && direct.passes[2].name == "custom overlay");
    assert(direct.passes[1].ReadsTexture("resolved_taa") && direct.passes[1].WritesTexture("color"));
    assert(direct.passes[1].commands.front().inputBindings.front().second == "resolved_taa");
    assert(direct.linearOutputPassCount == 1 && direct.linearOutputTexture == "resolved_taa");
    const auto linear = NormalizeRenderGraphForOutput(ms, true, four, hdr, program);
    assert(linear.passes.size() == 2 && linear.passes.back().name == "effects/final/Commit");
    assert(NormalizeRenderGraphForOutput(ms, false, one, hdr, program).passes.size() == 4);
    ms.passes[1].commands.front().alphaBlend = true;
    assert(NormalizeRenderGraphForOutput(ms, false, four, hdr, program).passes.size() == 4);
    ms.passes[1].commands.front().alphaBlend = false;
    ms.textures[1].sizeDivisor = 2;
    assert(NormalizeRenderGraphForOutput(ms, false, four, hdr, program).passes.size() == 4);

    graph.passes.back().readTextures = {"encoded"};
    const auto shared = NormalizeRenderGraphForOutput(graph, false, one, hdr, program);
    assert(shared.passes.size() == graph.passes.size() && shared.textures.size() == graph.textures.size());

    graph.passes.back().readTextures.clear();
    graph.textures[1].sizeDivisor = 2;
    const auto reduced = NormalizeRenderGraphForOutput(graph, false, one, hdr, program);
    assert(reduced.passes.size() == graph.passes.size());
}

void CheckFullscreenSourceBindings()
{
    RenderGraphDescription graph;
    graph.textures.push_back(CameraAttachment("CameraColor", rhi::PixelFormat::RGBA16SFloat));
    graph.textures.push_back(CameraAttachment("CameraDepth", rhi::PixelFormat::D32SFloat));
    graph.textures.push_back({"History", rhi::PixelFormat::RGBA16SFloat});
    graph.textures.back().role = GraphTextureRole::TemporalRead;
    GraphPassDesc pass;
    pass.name = "History composite";
    pass.readTextures = {"CameraColor", "CameraDepth", "History"};
    GraphCommandDesc command;
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = "test/history_composite";
    const std::vector<std::string> inputs = {"history_tex", "view_tex"};
    const std::vector<std::string> expected = {"History", "CameraColor"};
    FullscreenParameters parameters;
    parameters.histories = {{0, 0}};
    assert(ResolveGraphFullscreenSources(graph, pass, command, inputs, parameters) == expected);

    // Named bindings follow shader order. Only color reads consume positional
    // slots. Invalid history sources fail before the backend creates bindings.
    command.inputBindings = {{"view_tex", "CameraColor"}, {"history_tex", "History"}};
    assert(ResolveGraphFullscreenSources(graph, pass, command, inputs, parameters) == expected);
    command.inputBindings.back().second = "CameraColor";
    const auto rejects = [&] {
        try {
            ResolveGraphFullscreenSources(graph, pass, command, inputs, parameters);
            return false;
        } catch (const std::invalid_argument &) {
            return true;
        }
    };
    assert(rejects());
    command.inputBindings.back() = {"view_tex", "History"};
    assert(rejects());
    command.inputBindings.clear();
    pass.readTextures = {"CameraColor", "CameraDepth"};
    assert(rejects());
    assert(ResolveGraphFullscreenSources(graph, pass, command, {}, {}).empty());
}

void CheckCameraColorCommit()
{
    constexpr auto hdr = rhi::PixelFormat::RGBA16SFloat;
    constexpr auto one = rhi::SampleCount::One;
    RenderGraphDescription graph;
    graph.outputTexture = "effect";
    graph.outputDisplayEncoded = true;
    graph.textures = {CameraAttachment("color", hdr), {"effect", hdr}};
    graph.passes.emplace_back().writeColors = {{0, "effect"}};
    auto &overlay = graph.passes.emplace_back();
    overlay.name = "Overlay";
    overlay.writeColors = {{0, "color"}};
    auto &draw = overlay.commands.emplace_back();
    draw.type = GraphCommandType::DrawScreenUI;
    draw.screenUIList = 1;

    std::string linked;
    const auto acquire = [&](const std::string &name) {
        linked = name;
        return std::shared_ptr<const FullscreenProgram>{};
    };
    const auto local = NormalizeRenderGraphForOutput(graph, false, one, hdr, acquire);
    assert(local.outputTexture == "color" && local.outputDisplayEncoded);
    assert(local.passes.size() == 3 && local.passes[2].name == "Overlay");
    assert(local.passes[1].ReadsTexture("effect") && local.passes[1].WritesTexture("color"));
    assert(linked == "infernux/internal/fullscreen_copy");

    graph.textures[1].sizeDivisor = 2;
    const auto offscreen = NormalizeRenderGraphForOutput(graph, true, one, hdr, acquire);
    assert(offscreen.passes.size() == 2 && offscreen.outputTexture == "color");
    assert(linked == "infernux/internal/fullscreen_blit");
}

void CheckFullscreenSampleAccess()
{
    constexpr auto depth = rhi::PixelFormat::D32SFloat;
    constexpr auto ids = rhi::PixelFormat::RGBA32UInt;
    const auto texture = CameraAttachment("samples", depth);
    assert(!texture.NeedsSampleResolve(1, false, depth));
    assert(texture.NeedsSampleResolve(4, false, depth));
    assert(!texture.NeedsSampleResolve(4, true, depth));
    assert(!texture.NeedsSampleResolve(4, true, ids));

    const auto rejects = [&](uint32_t samples, bool raw, rhi::PixelFormat format) {
        try {
            (void)texture.NeedsSampleResolve(samples, raw, format);
            return false;
        } catch (const std::invalid_argument &error) {
            return std::string_view(error.what()).find(texture.name) != std::string_view::npos;
        }
    };
    assert(rejects(1, true, depth));
    assert(rejects(4, false, ids));

    ShaderResourceLayout shaderDepth;
    shaderDepth.name = "depth";
    const GraphFullscreenInput input{&shaderDepth, &texture};
    const auto resolvedDepth = ResolveGraphFullscreenTexture(input, depth, 4);
    assert(resolvedDepth.resolve == GraphSampleResolve::Depth);
    assert(resolvedDepth.sampledFormat == rhi::PixelFormat::R32SFloat && resolvedDepth.sourceSamples == 4);
    shaderDepth.binding.multisampled = true;
    const auto rawDepth = ResolveGraphFullscreenTexture(input, depth, 4);
    assert(rawDepth.resolve == GraphSampleResolve::None && rawDepth.sampledFormat == depth);
}

void CheckFullscreenTextureInput()
{
    using Dimension = rhi::TextureViewDimension;
    using SampleType = rhi::TextureSampleType;
    using Format = rhi::PixelFormat;
    GraphTextureDesc texture{"density"};
    texture.role = GraphTextureRole::Asset;
    texture.isVolume = true;
    rhi::BindingLayoutEntry binding;
    binding.viewDimension = Dimension::Texture3D;
    const auto rejects = [&](Format format, std::string_view expected) {
        try {
            texture.ValidateSampledInput(binding, format, "density");
            return false;
        } catch (const std::invalid_argument &error) {
            return std::string_view(error.what()).find(expected) != std::string_view::npos;
        }
    };
    texture.ValidateSampledInput(binding, Format::RGBA16SFloat, "density");
    binding.viewDimension = Dimension::Texture2D;
    assert(rejects(Format::RGBA16SFloat, "different dimension"));
    texture.isVolume = false;
    assert(rejects(Format::RGBA32UInt, "unsigned integer shader input"));
    binding.sampleType = SampleType::Uint;
    assert(rejects(Format::RGBA16SFloat, "floating-point shader input"));
    texture.ValidateSampledInput(binding, Format::RG32UInt, "density");
    binding.sampleType = SampleType::UnfilterableFloat;
    texture.ValidateSampledInput(binding, Format::R32SFloat, "density");
    texture.ValidateSampledInput(binding, Format::D32SFloat, "density");
    binding.depthRead = true;
    assert(rejects(Format::R32SFloat, "depth format"));
    texture.ValidateSampledInput(binding, Format::D32SFloat, "density");
    binding.depthRead = false;
    texture.role = GraphTextureRole::WorldRayDataPages;
    binding.viewDimension = Dimension::Texture2DArray;
    texture.ValidateSampledInput(binding, Format::RGBA8UNorm, "ray_data_pages");
}

void CheckFullscreenBufferInput()
{
    RenderGraphDescription graph;
    GraphBufferDesc source;
    source.name = "packed_values";
    source.byteOffset = 264;
    source.byteSize = 24;
    source.exportLayout = rhi::ComputeBufferDesc{2, rhi::ComputeScalarType::Float32, 3};
    ShaderResourceLayout input;
    input.name = "values";
    input.binding.type = rhi::BindingType::StorageBuffer;
    input.binding.readOnlyStorage = true;
    graph.buffers.push_back(source);
    GraphPassDesc pass;
    pass.name = "Read packed values";
    GraphCommandDesc command;
    command.shaderName = "tests/packed";
    command.inputBindings = {{"values", source.name}};
    auto code = std::make_shared<ShaderTargetCode>();
    code->resources.push_back(input);
    ShaderResourceLayout parameters;
    parameters.name = "inx_parameters";
    parameters.binding.type = rhi::BindingType::UniformBuffer;
    parameters.value.byteSize = 8;
    parameters.value.fields = {
        {"_inx_buffer_offset_values", ShaderValueKind::Scalar, ShaderScalarKind::UInt32, 0, 4},
        {"_inx_buffer_count_values", ShaderValueKind::Scalar, ShaderScalarKind::UInt32, 4, 4},
    };
    code->resources.push_back(std::move(parameters));
    FullscreenProgram program;
    program.code = std::move(code);
    program.SetSchema(
        R"({"domain":"fullscreen","inputs":[{"name":"values","kind":"Buffer","element":"float3"}],"parameters":[]})");
    rhi::DeviceCaps capabilities;
    capabilities.limits.minStorageBufferOffsetAlignment = 256;
    capabilities.portable.maxStorageBufferBinding = 256;

    const auto bindings = PrepareGraphFullscreenBindings(graph, pass, command, program);
    const auto &inputs = bindings.inputs;
    assert(inputs.size() == 1 && inputs[0].buffer == &graph.buffers[0]);
    const auto &layout = inputs[0].bufferLayout;
    const auto range = layout.BindRange(source, source.byteSize, capabilities);
    assert(range.offset == 256 && range.size == 32 && range.dataOffset == 8);
    assert((range.size - range.dataOffset) / layout.stride == 2);

    const GraphFullscreenBufferSource capturedSource{static_cast<uint32_t>(inputs[0].buffer - graph.buffers.data())};
    auto replacement = graph;
    assert(RenderGraphTopologyEquals(graph, replacement));
    // ApplyPythonGraph replaces the resource vector without rebuilding the
    // compiled commands. Keep and invalidate its old storage deterministically
    // so an accidentally captured address would no longer describe this input.
    auto retiredBuffers = std::move(graph.buffers);
    graph.buffers = std::move(replacement.buffers);
    retiredBuffers[0].name.clear();
    retiredBuffers[0].byteOffset = 1;
    const auto rebind = [&graph, capturedSource, layout, &capabilities](uint64_t liveBytes) {
        return layout.BindRange(capturedSource.Resolve(graph), liveBytes, capabilities);
    };
    const auto rebound = rebind(48);
    assert(capturedSource.Resolve(graph).name == "packed_values");
    assert(rebound.offset == 256 && rebound.size == 56 && rebound.dataOffset == 8);
    retiredBuffers.clear();
    retiredBuffers.shrink_to_fit();
    assert(rebind(24).size == 32);

    graph.buffers[0].exportLayout->scalarType = rhi::ComputeScalarType::UInt32;
    bool rejected = false;
    try {
        (void)PrepareGraphFullscreenBindings(graph, pass, command, program);
    } catch (const std::invalid_argument &error) {
        rejected = std::string_view(error.what()).find("does not match the element type") != std::string_view::npos;
    }
    assert(rejected);
}

void CheckGraphTransferPlan()
{
    RenderGraphDescription graph;
    GraphBufferDesc source;
    source.name = "source";
    source.byteSize = 32;
    GraphBufferDesc destination = source;
    destination.name = "destination";
    graph.buffers = {source, destination};
    GraphCommandDesc copy;
    copy.type = GraphCommandType::CopyBuffer;
    copy.sourceResource = source.name;
    copy.destinationResource = destination.name;
    const auto view = FixtureView(1, 20, 10);
    assert(PrepareGraphTransfer(graph, copy, view).overwritesDestination);
    graph.buffers.back().workBinding = "largerSharedAllocation";
    const auto subrange = PrepareGraphTransfer(graph, copy, view);
    assert(!subrange.overwritesDestination);
    assert(subrange.source == source.name && subrange.destination == destination.name);
    assert(std::get<rhi::BufferCopyRegion>(subrange.region).byteSize == 32);

    GraphTextureDesc texture;
    texture.name = "sourceImage";
    texture.format = rhi::PixelFormat::RGBA8UNorm;
    texture.width = 4;
    texture.height = 3;
    graph.textures.push_back(texture);
    copy.type = GraphCommandType::CopyTextureToBuffer;
    copy.sourceResource = texture.name;
    copy.copyWidth = 3;
    copy.copyHeight = 2;
    copy.copyBufferOffset = 4;
    const auto download = PrepareGraphTransfer(graph, copy, view);
    const auto region = std::get<rhi::TextureBufferCopyRegion>(download.region);
    assert(download.ReadsTexture() && !download.WritesTexture() && !download.overwritesDestination);
    assert(download.source == texture.name && download.destination == destination.name);
    assert(region.width == 3 && region.height == 2 && region.bufferOffset == 4 && region.bytesPerRow == 0);

    RhiRenderGraphProgram program;
    const auto input = program.AddPreparedResource({"Input", GraphResourceType::Buffer, 1});
    const auto target = program.AddPreparedResource({"Target", GraphResourceType::Buffer, 1});
    const auto seed = program.AddPass({"Seed", GraphPassType::Compute, 1}).id;
    const auto initialized = program.ResourceVersions().Advance(target);
    program.Declarations()[seed].writes.push_back(initialized);
    const auto partial = program.AddPass({"Copy part", GraphPassType::Copy, 1}).id;
    const auto modified = DeclareGraphTransfer(program, partial, subrange, input, initialized);
    const auto &partialUse = program.Declarations()[partial];
    assert(partialUse.reads.back().stages == rhi::PipelineStage::Transfer);
    assert(partialUse.writes.front().layout == rhi::TextureLayout::Undefined);
    assert((program.CompileDeclaredStructure(modified).schedule.order == std::vector<uint32_t>{seed, partial}));

    auto full = subrange;
    full.overwritesDestination = true;
    const auto overwrite = program.AddPass({"Copy all", GraphPassType::Copy, 1}).id;
    const auto copied = DeclareGraphTransfer(program, overwrite, full, input, modified);
    assert((program.CompileDeclaredStructure(copied).schedule.order == std::vector<uint32_t>{overwrite}));
}

void CheckWorldUIDepthReplay()
{
    RenderGraphDescription graph;
    graph.name = "Pipeline+Stack";
    graph.textures.push_back(CameraAttachment("view_depth", rhi::PixelFormat::D32SFloat));
    GraphPassDesc opaque;
    opaque.name = "OpaquePass";
    opaque.writeDepth = "view_depth";
    opaque.clearDepth = true;
    GraphCommandDesc draw;
    draw.queueMax = 2999;
    draw.sortMode = "front_to_back";
    draw.passTag = "Forward-replay-command-with-owned-string-storage";
    opaque.commands.push_back(draw);
    GraphPassDesc ui;
    ui.name = "_WorldUI";
    ui.writeDepth = "view_depth";
    GraphCommandDesc world;
    world.type = GraphCommandType::DrawWorldUI;
    ui.commands.push_back(world);
    graph.passes = {opaque, ui};
    const auto replay = BuildWorldUIDepthReplay(graph, false, "_WorldUI");
    assert(replay && replay->draw.queueMax == 2999 && replay->draw.sortMode == "front_to_back");
    assert(!BuildWorldUIDepthReplay(graph, true, "_WorldUI"));
    graph.name = "Default Forward";
    graph.passes[0].name = "Renamed depth producer";
    assert(BuildWorldUIDepthReplay(graph, false, "_WorldUI")); // Labels do not determine depth semantics.

    auto invalid = graph;
    invalid.passes.insert(invalid.passes.begin() + 1, opaque);
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI")); // Two writers cannot be replayed as one.
    invalid = graph;
    invalid.passes[0].clearDepth = false;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].clearDepthValue = 1.0f;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].commands[0].type = GraphCommandType::FullscreenQuad;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].commands[0].overrideMaterial = "custom-depth";
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].commands[0].shaderTarget = ShaderCompileTarget::Depth;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].commands[0].materialFilter = GraphMaterialFilter::DeferredCompatible;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[0].commands.push_back(draw);
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes[1].writeDepth = "other_depth";
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes.erase(invalid.passes.begin());
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.passes.pop_back();
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    invalid = graph;
    invalid.textures[0].role = GraphTextureRole::Transient;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI")); // Not the view depth attachment.

    // A later label stage must inspect its own depth history, rather than
    // returning the first World UI stage's replay unconditionally.
    GraphPassDesc late = ui;
    late.name = "LateLabels";
    late.commands[0].worldUILayerMask = 1u << 30;
    graph.passes.push_back(late);
    const auto lateReplay = BuildWorldUIDepthReplay(graph, false, "LateLabels");
    assert(lateReplay && lateReplay->passName == "Renamed depth producer");
    assert(!BuildWorldUIDepthReplay(graph, false, "MissingStage"));
    assert(!BuildWorldUIDepthReplay(graph, true, "LateLabels"));
    invalid = graph;
    GraphPassDesc customDepth = opaque;
    customDepth.name = "InterveningDepthWriter";
    customDepth.commands[0].type = GraphCommandType::FullscreenQuad;
    invalid.passes.insert(invalid.passes.end() - 1, customDepth);
    assert(BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));
    invalid = graph;
    invalid.passes[1].clearDepth = true;
    assert(!BuildWorldUIDepthReplay(invalid, false, "_WorldUI"));
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));
    invalid = graph;
    invalid.passes.back().writeDepth = "other_depth";
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));

    auto deferred = graph;
    auto &geometry = deferred.passes.front().commands.front();
    geometry.shaderTarget = ShaderCompileTarget::GBuffer;
    geometry.materialFilter = GraphMaterialFilter::DeferredCompatible;
    auto fallback = opaque;
    fallback.name = "Remaining materials";
    fallback.clearDepth = false;
    fallback.commands.front().materialFilter = GraphMaterialFilter::DeferredUnsupported;
    fallback.commands.front().shaderTarget = ShaderCompileTarget::ForwardPlus;
    deferred.passes.insert(deferred.passes.end() - 1, fallback);
    const auto beforeFallback = BuildWorldUIDepthReplay(deferred, false, "_WorldUI");
    assert(beforeFallback && beforeFallback->CombinedFilter() == GraphMaterialFilter::DeferredCompatible);
    const auto afterFallback = BuildWorldUIDepthReplay(deferred, false, "LateLabels");
    assert(afterFallback && afterFallback->CombinedFilter() == GraphMaterialFilter::All);
    assert(afterFallback->fallbackPassName == fallback.name);
    assert(!BuildWorldUIDepthReplay(deferred, true, "LateLabels"));
    invalid = deferred;
    invalid.passes[2].clearDepth = true;
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));
    invalid = deferred;
    invalid.passes[2].commands.front().queueMax++;
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));
    invalid = deferred;
    invalid.passes[2].commands.front().materialFilter = GraphMaterialFilter::All;
    assert(!BuildWorldUIDepthReplay(invalid, false, "LateLabels"));
    deferred.passes.insert(deferred.passes.end() - 1, fallback);
    assert(!BuildWorldUIDepthReplay(deferred, false, "LateLabels"));

    // Replacing a graph must not invalidate its compiled replay parameters.
    graph = {};
    assert(replay->passName == "OpaquePass");
    assert(replay->draw.passTag == "Forward-replay-command-with-owned-string-storage");
    assert(replay->draw.queueMax == 2999);
}

void CheckRayHistoryOwnership()
{
    // Dynamic TLAS publications may change every accepted pose while the
    // immutable mesh-slot layout and material evidence retain their owners.
    // Aliases deliberately have the same raw address: allocation ownership,
    // rather than BufferResource pointer equality, defines a history cut.
    RenderWorldFrame world;
    const auto meshSlots = std::make_shared<int>(0);
    const auto materialSlots = std::make_shared<int>(0);
    raytracing::RayWorldGeometryBinding geometry;
    geometry.meshes = std::shared_ptr<const rhi::BufferResource>(meshSlots, nullptr);
    auto materials = std::shared_ptr<const raytracing::RayWorldMaterialPublication>(materialSlots, nullptr);
    raytracing::RayHistoryWorldState state;
    assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::Reset);
    state.Accept();
    for (uint32_t pose = 1; pose <= 96; ++pose) {
        const auto tlas = std::make_shared<int>(0);
        geometry.buffer = std::shared_ptr<const rhi::BufferResource>(tlas, nullptr);
        geometry.visibilitySerial = pose;
        assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::None);
        assert(state.AcceptedGeometry() == pose - 1);
        assert(state.ViewFlags() == 0);
        state.Accept();
        assert(state.AcceptedGeometry() == pose);
    }
    const auto reboundSlots = std::make_shared<int>(0);
    const auto previousMeshes = geometry.meshes;
    geometry.meshes = std::shared_ptr<const rhi::BufferResource>(reboundSlots, nullptr);
    assert(geometry.meshes == previousMeshes);
    assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::Reset);
    state.Accept();
    assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::None);
    const auto reboundMaterials = std::make_shared<int>(0);
    materials = std::shared_ptr<const raytracing::RayWorldMaterialPublication>(reboundMaterials, nullptr);
    assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::Reset);
    state.Accept();
    assert(state.Update(world, geometry, materials) == raytracing::RayHistoryChange::None);

    RenderLightingSource day;
    day.lights.emplace_back();
    day.generation = 1;
    day.UpdateDiffuseHistory(nullptr);
    auto movingSun = day;
    movingSun.lights.front().direction = glm::normalize(glm::vec3(0.05f, 0.0f, 1.0f));
    movingSun.generation = 2;
    movingSun.UpdateDiffuseHistory(&day);
    assert(movingSun.diffuseCutGeneration == day.generation);
    auto dark = movingSun;
    dark.lights.front().intensity = 0.0f;
    dark.generation = 3;
    dark.UpdateDiffuseHistory(&movingSun);
    assert(dark.diffuseCutGeneration == dark.generation);

    auto lamp = day;
    lamp.lights.emplace_back().type = static_cast<uint32_t>(CanonicalLightType::Spot);
    lamp.generation = 4;
    lamp.UpdateDiffuseHistory(&day);
    assert(lamp.proposalCutGeneration == lamp.generation && lamp.diffuseCutGeneration == day.generation);
    auto movingLamp = lamp;
    movingLamp.lights.back().position.x += 1.0f;
    movingLamp.lights.back().intensity *= 0.92f;
    movingLamp.generation = 5;
    movingLamp.UpdateDiffuseHistory(&lamp);
    assert(movingLamp.proposalCutGeneration == lamp.generation);
    auto blueLamp = movingLamp;
    blueLamp.lights.back().linearColor = {0.0f, 0.0f, 1.0f};
    blueLamp.generation = 6;
    blueLamp.UpdateDiffuseHistory(&movingLamp);
    assert(blueLamp.proposalCutGeneration == blueLamp.generation && blueLamp.diffuseCutGeneration == day.generation);
    auto next = blueLamp;
    ++next.generation;
    next.UpdateDiffuseHistory(&blueLamp);
    assert(next.proposalCutGeneration == blueLamp.generation); // A view may skip the publication that changed color.

    std::unordered_map<std::string, GraphTemporalHistory> histories;
    auto &lighting = histories["studio/indirect"];
    auto &responsive = histories["studio/diffuse"];
    auto &exposure = histories["_ray_named_exposure"];
    lighting.dependsOnRayWorld = true;
    responsive.dependsOnRayWorld = responsive.respondsToLighting = true;
    lighting.Accept();
    responsive.Accept();
    exposure.Accept();
    raytracing::InvalidateRayHistories(histories, raytracing::RayHistoryChange::Lighting);
    assert(!lighting.valid && lighting.readIndex == 0);
    assert(responsive.valid && responsive.readIndex == 1);
    raytracing::InvalidateRayHistories(histories, raytracing::RayHistoryChange::Reset);
    assert(!responsive.valid && responsive.readIndex == 0);
    assert(exposure.valid && exposure.readIndex == 1);
}

void CheckCameraHistoryResetIsolation()
{
    Camera source, other;
    SceneRenderGraph firstView, secondViewOfSource, unrelatedView;
    const glm::mat4 identity(1.0f);
    glm::mat4 moved(1.0f);
    moved[3][0] = -0.25f; // Below automatic camera-cut detection.
    const auto capturedView = [&](const Camera &camera, const glm::mat4 &viewMatrix) {
        RenderViewData view;
        view.cameraId = &camera == &source ? 1 : 2;
        view.temporalHistoryRevision = camera.GetTemporalHistoryRevision();
        view.view = viewMatrix;
        view.projection = identity;
        view.viewProjection = identity * viewMatrix;
        view.valid = true;
        return view;
    };
    firstView.SetCachedCameraView(capturedView(source, identity));
    secondViewOfSource.SetCachedCameraView(capturedView(source, identity));
    unrelatedView.SetCachedCameraView(capturedView(other, identity));
    firstView.CommitCameraHistory();
    secondViewOfSource.CommitCameraHistory();
    unrelatedView.CommitCameraHistory();

    source.ResetHistory();
    source.ResetHistory(); // Several requests before a frame still reset once per view.
    assert(source.GetTemporalHistoryRevision() == 2);
    assert(other.GetTemporalHistoryRevision() == 0);
    firstView.SetCachedCameraView(capturedView(source, moved));
    assert(firstView.GetPreviousViewProj() == moved);
    // A second view cannot lose the request because the first rendered earlier.
    secondViewOfSource.SetCachedCameraView(capturedView(source, moved));
    assert(secondViewOfSource.GetPreviousViewProj() == moved);
    unrelatedView.SetCachedCameraView(capturedView(other, moved));
    assert(unrelatedView.GetPreviousViewProj() == identity);

    firstView.CommitCameraHistory();
    firstView.SetCachedCameraView(capturedView(source, identity));
    assert(firstView.GetPreviousViewProj() == moved); // Accumulation resumes.
    firstView.ClearCachedViewSubmission();
    source.ResetHistory();
    firstView.SetCachedCameraView(capturedView(source, moved));
    assert(firstView.GetPreviousViewProj() == moved);
}

void CheckFullscreenState()
{
    RenderGraphDescription graph;
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    graph.textures.push_back(CameraAttachment("depth", rhi::PixelFormat::D32SFloat));
    GraphPassDesc initialize;
    initialize.name = "initialize";
    initialize.writeColors = {{0, "color"}};
    initialize.writeDepth = "depth";
    initialize.clearColor = initialize.clearDepth = true;
    graph.passes.push_back(initialize);
    GraphPassDesc overlay;
    overlay.name = "overlay";
    overlay.writeColors = {{0, "color"}};
    overlay.writeDepth = "depth";
    GraphCommandDesc command;
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = "effect";
    command.depthTest = command.depthWrite = command.alphaBlend = true;
    command.depthCompare = rhi::CompareFunction::Always;
    overlay.commands.push_back(command);
    graph.passes.push_back(overlay);
    graph.outputTexture = "color";
    const auto valid = [](const auto &desc) { return ValidateRenderGraphDescription(desc, 1); };
    assert(valid(graph));
    auto broken = graph;
    broken.passes.erase(broken.passes.begin());
    assert(!valid(broken)); // No implicit first-use attachment load.
    broken.passes[0].clearColor = broken.passes[0].clearDepth = true;
    assert(valid(broken));
    broken = graph;
    broken.passes.back().commands[0].depthTest = false;
    assert(!valid(broken)); // Vulkan depth writes require enabled depth test.
    broken = graph;
    broken.passes.back().writeDepth.clear();
    assert(!valid(broken));
    broken = graph;
    broken.passes.back().readTextures = {"depth"};
    assert(!valid(broken));
    broken = graph;
    broken.passes.back().commands[0].inputBindings = {{"_Depth", "depth"}};
    assert(!valid(broken));
    broken = graph;
    broken.passes.back().commands[0].type = GraphCommandType::DrawRenderers;
    assert(!valid(broken));

    // Cache identity includes every explicit raster state, not just shader name.
    FullscreenPipelineKey key;
    key.shaderName = "effect";
    std::unordered_map<FullscreenPipelineKey, int, FullscreenPipelineKeyHash> variants;
    variants.emplace(key, 0);
    key.depthFormat = rhi::PixelFormat::D32SFloat;
    variants.emplace(key, 1);
    key.depth.testEnabled = true;
    variants.emplace(key, 2);
    key.depth.writeEnabled = true;
    variants.emplace(key, 3);
    key.depth.compare = rhi::CompareFunction::Always;
    variants.emplace(key, 4);
    key.alphaBlend = true;
    variants.emplace(key, 5);
    assert(variants.size() == 6 && variants.at(key) == 5);
}

void CheckFullscreenOutputs()
{
    using Format = rhi::PixelFormat;
    const Format packed[] = {Format::R8UNorm, Format::R32SFloat, Format::RGBA8UNorm, Format::RGBA32SFloat,
                             Format::R8UNorm};
    assert(FullscreenColorBytes(packed, 5) == 33);
    const Format aligned[] = {Format::R32SFloat, Format::RGBA8UNorm, Format::RGBA32SFloat, Format::R8UNorm,
                              Format::R8UNorm};
    assert(FullscreenColorBytes(aligned, 5) == 30);
    const Format integer[] = {Format::RGBA32UInt, Format::RGBA32UInt};
    assert(FullscreenColorBytes(integer, 2) == 32);

    auto code = std::make_shared<ShaderTargetCode>();
    ShaderEntryPointCode fragment;
    fragment.stage = rhi::ShaderStage::Fragment;
    fragment.outputs = {{"first", 0, ShaderScalarKind::UInt32, 4}, {"second", 1, ShaderScalarKind::UInt32, 4}};
    code->entries.push_back(fragment);
    auto program = std::make_shared<FullscreenProgram>();
    program->shaderId = "tests/mrt";
    program->code = code;
    program->SetSchema(R"({"domain":"fullscreen","inputs":[],"parameters":[]})");
    RenderGraphDescription graph;
    graph.textures = {{"first", integer[0]}, {"second", integer[1]}};
    GraphPassDesc pass;
    pass.name = "MRT";
    pass.writeColors = {{0, "first"}, {1, "second"}};
    pass.clearColor = true;
    GraphCommandDesc command;
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = program->shaderId;
    command.fullscreenProgram = program;
    pass.commands.push_back(command);
    graph.passes.push_back(pass);
    graph.outputTexture = "first";
    assert(ValidateRenderGraphDescription(graph, 1));
    auto broken = graph;
    broken.passes[0].writeColors.pop_back();
    assert(!ValidateRenderGraphDescription(broken, 1));
    broken = graph;
    broken.textures[1].format = Format::RGBA16SFloat;
    assert(!ValidateRenderGraphDescription(broken, 1));
    broken = graph;
    broken.passes[0].writeColors[1].first = 2;
    assert(!ValidateRenderGraphDescription(broken, 1));
    broken = graph;
    broken.passes[0].commands[0].alphaBlend = true;
    assert(!ValidateRenderGraphDescription(broken, 1));

    // An integer input must be rejected before any backend prepares the raster pass.
    ShaderResourceLayout sourceBinding;
    sourceBinding.name = "source_tex";
    sourceBinding.binding.type = rhi::BindingType::SampledTexture;
    sourceBinding.binding.sampleType = rhi::TextureSampleType::Uint;
    code->resources.push_back(sourceBinding);
    program->SetSchema(R"({"domain":"fullscreen","inputs":[{"name":"source_tex","kind":"UInt2D"}],"parameters":[]})");
    graph.textures.push_back({"source", Format::RGBA32UInt});
    graph.passes[0].readTextures = {"source"};
    graph.passes[0].commands[0].inputBindings = {{"source_tex", "source"}};
    GraphPassDesc producer;
    producer.name = "Input producer";
    producer.clearColor = true;
    producer.writeColors = {{0, "source"}};
    graph.passes.insert(graph.passes.begin(), producer);
    assert(ValidateRenderGraphDescription(graph, 1));
    broken = graph;
    broken.textures.back().format = Format::RGBA16SFloat;
    assert(!ValidateRenderGraphDescription(broken, 1));
    broken = graph;
    broken.textures.back().samples = 4;
    assert(!ValidateRenderGraphDescription(broken, 1));
    sourceBinding.binding.multisampled = true;
    code->resources.back() = sourceBinding;
    assert(ValidateRenderGraphDescription(broken, 1));
    assert(!ValidateRenderGraphDescription(graph, 1));

    FullscreenPipelineKey key;
    key.colorCount = 2;
    key.colorFormats = {integer[0], integer[1]};
    auto changed = key;
    changed.colorFormats[1] = Format::RGBA16SFloat;
    std::unordered_map<FullscreenPipelineKey, int, FullscreenPipelineKeyHash> variants;
    variants.emplace(key, 0);
    variants.emplace(changed, 1);
    assert(variants.size() == 2);
}

void CheckSunShadowMaskInputs()
{
    auto code = std::make_shared<ShaderTargetCode>();
    ShaderEntryPointCode fragment;
    fragment.bindings.push_back({1, kSunShadowMaskViewBinding});
    code->entries.push_back(fragment);
    auto program = std::make_shared<FullscreenProgram>();
    program->code = code;
    GraphCommandDesc fullscreen;
    fullscreen.type = GraphCommandType::FullscreenQuad;
    fullscreen.fullscreenProgram = program;
    GraphPassDesc implicit;
    implicit.commands.push_back(fullscreen);

    RenderGraphDescription graph;
    graph.passes.push_back(implicit);
    GraphPassDesc primary;
    primary.writeColors = {{0, "first/sun_shadow_mask"}};
    graph.passes.push_back(primary);
    graph.passes.push_back(implicit);
    auto rewrite = implicit;
    rewrite.writeColors = primary.writeColors;
    graph.passes.push_back(rewrite);
    GraphPassDesc second;
    second.resolveColor = "second/sun_shadow_mask";
    graph.passes.push_back(second);
    auto explicitRead = implicit;
    explicitRead.readTextures = {"first/sun_shadow_mask"};
    graph.passes.push_back(explicitRead);
    graph.passes.push_back(implicit);
    const auto masks = ResolveGraphSunShadowMasks(graph);
    assert(masks == (std::vector<std::string>{"", "", "first/sun_shadow_mask", "", "", "first/sun_shadow_mask",
                                              "second/sun_shadow_mask"}));
    auto pass = graph.passes[5];
    graph.textures.push_back({"first/sun_shadow_mask", rhi::PixelFormat::R16SFloat});
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    graph.textures.back().sizeDivisor = 2;
    graph.textures.push_back(CameraAttachment("depth", rhi::PixelFormat::D32SFloat));
    graph.textures.push_back({"historyDepth", rhi::PixelFormat::D32SFloat});
    pass.writeColors = {{0, "color"}};
    pass.readTextures.insert(pass.readTextures.end(), {"depth", "color"});
    pass.commands.front().inputBindings = {{"sampled_depth", "historyDepth"}, {"shadow", "first/sun_shadow_mask"}};
    pass.commands.front().alphaBlend = true;
    pass.bufferAccesses = {{"surfaceTable", GraphBufferAccessType::StorageRead},
                           {"drawArguments", GraphBufferAccessType::IndirectRead},
                           {"capture", GraphBufferAccessType::StorageWrite}};
    const auto layout = RhiRenderGraph::PrepareRasterPass(graph, pass, 124, 74, nullptr, masks[5]);
    assert(layout.sunShadowMask == "first/sun_shadow_mask");
    assert(layout.textureReads.size() == 2);
    assert(layout.textureReads[0].name == "first/sun_shadow_mask" && !layout.textureReads[0].depth);
    assert(layout.textureReads[1].name == "historyDepth" && layout.textureReads[1].depth);
    assert(layout.bufferAccesses.size() == 3);
    assert(layout.bufferAccesses[0].access == rhi::Access::ShaderRead && !layout.bufferAccesses[0].write);
    assert(layout.bufferAccesses[1].stages == rhi::PipelineStage::DrawIndirect && !layout.bufferAccesses[1].write);
    assert(layout.bufferAccesses[2].access == rhi::Access::ShaderWrite && layout.bufferAccesses[2].write);
    assert(layout.attachments.width == 62 && layout.attachments.height == 37);
    assert(layout.attachments.colorCount == 1 && layout.colorOutputs[0] == "color");
    assert(layout.attachments.colors[0].load == rhi::AttachmentLoad::Load);
    assert(layout.attachments.depth.readOnly && layout.depth == "depth");
}

void CheckNeutralSunShadowElision()
{
    auto code = std::make_shared<ShaderTargetCode>();
    ShaderEntryPointCode fragment;
    fragment.bindings.push_back({1, kSunShadowMaskViewBinding});
    code->entries.push_back(fragment);
    auto lightingProgram = std::make_shared<FullscreenProgram>();
    lightingProgram->code = code;
    const auto fullscreen = [&](const char *shader, bool observesMask = false) {
        GraphCommandDesc command;
        command.type = GraphCommandType::FullscreenQuad;
        command.shaderName = shader;
        if (observesMask)
            command.fullscreenProgram = lightingProgram;
        return command;
    };

    RenderGraphDescription stock;
    stock.textures.push_back({"sun/raw", rhi::PixelFormat::RGBA16SFloat});
    stock.textures.push_back({"sun_shadow_mask", rhi::PixelFormat::RG16SFloat});
    stock.textures.push_back({"sun/previous", rhi::PixelFormat::RGBA16SFloat});
    stock.textures.back().role = GraphTextureRole::TemporalRead;
    stock.textures.back().temporalKey = "sun/history";
    stock.textures.push_back({"sun/current", rhi::PixelFormat::RGBA16SFloat});
    stock.textures.back().role = GraphTextureRole::TemporalWrite;
    stock.textures.back().temporalKey = "sun/history";
    stock.textures.push_back({"color", rhi::PixelFormat::RGBA16SFloat});
    stock.outputTexture = "color";
    GraphPassDesc moments;
    moments.name = "Sun moments";
    moments.writeColors = {{0, "sun/raw"}};
    moments.commands.push_back(fullscreen("infernux/internal/sun_shadow"));
    stock.passes.push_back(moments);
    GraphPassDesc temporal;
    temporal.name = "Sun temporal";
    temporal.readTextures = {"sun/raw", "sun/previous"};
    temporal.writeColors = {{0, "sun_shadow_mask"}, {1, "sun/current"}};
    temporal.commands.push_back(fullscreen("infernux/internal/sun_shadow_temporal"));
    temporal.commands.front().inputBindings = {{"raw", "sun/raw"}, {"history", "sun/previous"}};
    stock.passes.push_back(temporal);
    GraphPassDesc lighting;
    lighting.name = "Deferred lighting";
    lighting.writeColors = {{0, "color"}};
    lighting.commands.push_back(fullscreen("infernux/internal/deferred_lighting", true));
    stock.passes.push_back(lighting);
    GraphPassDesc renderers;
    renderers.name = "Forward renderers";
    renderers.readTextures = {"sun_shadow_mask"};
    renderers.writeColors = {{0, "color"}};
    renderers.commands.emplace_back().type = GraphCommandType::DrawRenderers;
    stock.passes.push_back(renderers);
    const auto selected = ResolveNeutralSunShadowElision(stock, ResolveGraphSunShadowMasks(stock));
    assert(selected && selected->momentsPass == 0 && selected->temporalPass == 1);
    assert(selected->mask == "sun_shadow_mask" && selected->historyKey == "sun/history");

    RhiRenderGraph prepared;
    auto &histories = prepared.TemporalHistories().Entries();
    histories.emplace("sun/history", GraphTemporalHistory{});
    prepared.PrepareResourceHandoffs(stock);
    assert(prepared.ResourceHandoffs().textures.size() == 2);

    prepared.ConfigureScreenDirectionalShadow(stock);
    auto &history = histories.at("sun/history");
    auto &unrelated = histories["gi/history"];
    unrelated.Accept();
    std::vector<CanonicalLightData> lights(3, CanonicalLightData{});
    lights[1].metadata.z = static_cast<uint32_t>(LightShadows::Hard); // Has no atlas view.
    auto &sun = lights[2];
    sun.metadata.z = static_cast<uint32_t>(LightShadows::Soft);
    sun.shadowAndInnerCos.x = 1.0f;
    sun.identityAndShadow = {7, 1, 0, 4};
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 3);
    history.Accept();
    prepared.ConfigureScreenDirectionalShadow(stock);
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 3 && history.valid);
    ++sun.identityAndShadow.y;
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 3 && !history.valid);
    history.Accept();
    sun.metadata.z = static_cast<uint32_t>(LightShadows::Hard);
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 3 && !history.valid);
    history.Accept();
    assert(prepared.UpdateScreenDirectionalShadow({}) == 0 && !history.valid && unrelated.valid);

    auto mobile = stock;
    mobile.passes.front().commands.front().parameters.emplace_back("mobile_fast", true);
    history.Accept();
    prepared.ConfigureScreenDirectionalShadow(mobile);
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 0 && !history.valid);
    lights.front() = sun;
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 0);
    history.Accept();
    lights.front().metadata.z = static_cast<uint32_t>(LightShadows::None);
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 0 && !history.valid);

    histories.clear();
    prepared.PrepareResourceHandoffs(stock);
    assert(prepared.ResourceHandoffs().textures.empty());

    // Resolve implicit masks on the original graph: this unknown consumer sees
    // only the earlier custom mask, not the later built-in candidate.
    auto prefixed = stock;
    prefixed.textures.push_back({"custom/sun_shadow_mask", rhi::PixelFormat::RG16SFloat});
    GraphPassDesc custom;
    custom.name = "Custom mask";
    custom.writeColors = {{0, "custom/sun_shadow_mask"}};
    auto customConsumer = lighting;
    customConsumer.name = "Custom mask observer";
    customConsumer.commands.front() = fullscreen("test/custom_mask_observer", true);
    prefixed.passes.insert(prefixed.passes.begin(), {custom, customConsumer});
    const auto originalMasks = ResolveGraphSunShadowMasks(prefixed);
    assert(originalMasks[1] == "custom/sun_shadow_mask" && originalMasks[4] == "sun_shadow_mask");
    const auto later = ResolveNeutralSunShadowElision(prefixed, originalMasks);
    assert(later && later->momentsPass == 2 && later->temporalPass == 3 && later->mask == "sun_shadow_mask");
    prepared.ConfigureScreenDirectionalShadow(prefixed);
    assert(prepared.UpdateScreenDirectionalShadow(lights) == 0);

    const auto rejects = [](const RenderGraphDescription &graph) {
        assert(!ResolveNeutralSunShadowElision(graph, ResolveGraphSunShadowMasks(graph)));
    };
    auto changed = stock;
    changed.passes[2].commands.front() = fullscreen("test/custom_implicit_observer", true);
    rejects(changed);
    changed = stock;
    changed.passes[2].commands.front() = fullscreen("test/custom_explicit_observer");
    changed.passes[2].readTextures = {"sun_shadow_mask"};
    changed.passes[2].commands.front().inputBindings = {{"source", "sun_shadow_mask"}};
    rejects(changed);
    changed = stock;
    changed.passes[2].commands.front().inputBindings = {{"source", "sun_shadow_mask"}};
    rejects(changed); // Even a known lighting shader must not sample it as explicit data.
    for (const auto *resource : {"sun/raw", "sun/previous", "sun/current"}) {
        changed = stock;
        changed.passes[2].readTextures.push_back(resource);
        rejects(changed);
    }
    for (size_t producer = 0; producer < 2; ++producer) {
        changed = stock;
        changed.passes[producer].events.push_back({"sun producer observed"});
        rejects(changed);
        changed = stock;
        changed.passes[producer].sideEffect = true;
        rejects(changed);
    }
    for (const auto *resource : {"sun/raw", "sun_shadow_mask", "sun/current"}) {
        changed = stock;
        GraphPassDesc writer;
        writer.name = "Second writer";
        writer.writeColors = {{0, resource}};
        changed.passes.push_back(writer);
        rejects(changed);
    }
    changed = stock;
    changed.textures[3].temporalKey = "other/history";
    rejects(changed);
    changed = stock;
    changed.passes[0].writeColors[0].first = 1;
    rejects(changed);
    changed = stock;
    changed.passes[1].writeColors[1].first = 2;
    rejects(changed);
}

void CheckImplicitCameraColorPlan()
{
    RenderGraphDescription graph;
    graph.textures.push_back(CameraAttachment("camera", rhi::PixelFormat::RGBA8UNorm));
    graph.textures.push_back({"guide", rhi::PixelFormat::RGBA8UNorm});
    auto &guide = graph.passes.emplace_back();
    guide.name = "Guide";
    guide.clearColor = true;
    guide.writeColors = {{0, "guide"}};
    auto &camera = graph.passes.emplace_back();
    camera.name = "Camera";
    camera.clearColor = true;
    camera.commands.emplace_back().type = GraphCommandType::DrawRenderers;
    const auto clear = ResolveGraphCameraClear(graph, CameraClearFlags::SolidColor, {0.25f, 0.5f, 0.75f, 1}, false);
    assert(clear && clear->name == "Camera");
    const auto raster = RhiRenderGraph::PrepareRasterPass(graph, *clear, 124, 74, nullptr, {});
    assert(raster.implicitViewColor && raster.colorOutputs[0] == "camera" && raster.attachments.colorCount == 1);
    assert(raster.attachments.colors[0].load == rhi::AttachmentLoad::Clear);
    assert(raster.attachments.colors[0].clear[1] == 0.5f);
    camera.commands.front().shaderTarget = ShaderCompileTarget::Depth;
    const auto depthOnly = RhiRenderGraph::PrepareRasterPass(graph, camera, 124, 74, nullptr, {});
    assert(!depthOnly.implicitViewColor && depthOnly.attachments.colorCount == 0);
}

void CheckGraphBufferValidation()
{
    RenderGraphDescription graph;
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    graph.buffers.push_back(
        {"producer/data", 64,
         static_cast<uint32_t>(GraphBufferUsage::Storage) | static_cast<uint32_t>(GraphBufferUsage::TransferSource)});
    graph.buffers.push_back({"consumer/data", 64, static_cast<uint32_t>(GraphBufferUsage::TransferDestination)});
    GraphPassDesc clear;
    clear.name = "clear";
    clear.writeColors = {{0, "color"}};
    clear.clearColor = true;
    graph.passes.push_back(clear);
    GraphPassDesc copy;
    copy.name = "copy";
    copy.type = GraphPassType::Copy;
    copy.bufferAccesses.push_back({"producer/data", GraphBufferAccessType::TransferRead});
    copy.bufferAccesses.push_back({"consumer/data", GraphBufferAccessType::TransferWrite});
    GraphCommandDesc command;
    command.type = GraphCommandType::CopyBuffer;
    command.sourceResource = "producer/data";
    command.destinationResource = "consumer/data";
    command.copyBytes = 64;
    copy.commands.push_back(command);
    graph.passes.push_back(copy);
    graph.outputTexture = "color";

    const auto valid = [](const auto &desc) { return ValidateRenderGraphDescription(desc, 1); };
    assert(valid(graph));
    auto broken = graph;
    broken.passes.back().bufferAccesses[0].resource = "other_view/data";
    assert(!valid(broken));
    broken = graph;
    broken.buffers[0].usage = static_cast<uint32_t>(GraphBufferUsage::Storage);
    assert(!valid(broken));
    broken = graph;
    broken.passes.back().commands[0].copyBytes = 65;
    assert(!valid(broken));
}

void CheckViewLightListValidation()
{
    RenderGraphDescription graph;
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    GraphBufferDesc lightList;
    lightList.name = "light_list";
    lightList.byteSize = sizeof(uint32_t) * 4;
    lightList.usage = static_cast<uint32_t>(GraphBufferUsage::Storage);
    lightList.frameBuffer = GraphFrameBuffer::ViewLights;
    graph.buffers.push_back(lightList);

    GraphPassDesc pass;
    pass.name = "light-consumer";
    pass.writeColors = {{0, "color"}};
    pass.clearColor = true;
    pass.bufferAccesses.push_back({"light_list", GraphBufferAccessType::StorageRead});
    GraphCommandDesc command;
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = "light-consumer";
    command.inputBindings = {{"lightList", "light_list"}};
    pass.commands.push_back(command);
    graph.passes.push_back(pass);
    graph.outputTexture = "color";

    const auto valid = [](const auto &desc) { return ValidateRenderGraphDescription(desc, 1); };
    assert(valid(graph));

    auto writable = graph;
    writable.passes.back().bufferAccesses[0].type = GraphBufferAccessType::StorageWrite;
    assert(!valid(writable));

    auto wrongUsage = graph;
    wrongUsage.buffers[0].usage =
        static_cast<uint32_t>(GraphBufferUsage::Storage) | static_cast<uint32_t>(GraphBufferUsage::TransferDestination);
    assert(!valid(wrongUsage));

    auto duplicate = graph;
    auto second = lightList;
    second.name = "second_light_list";
    second.frameBuffer = GraphFrameBuffer::ViewLights;
    duplicate.buffers.push_back(second);
    assert(!valid(duplicate));
}

void CheckSampledAssetTextureValidation()
{
    RenderGraphDescription graph;
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    GraphTextureDesc volume;
    volume.name = "density";
    volume.role = GraphTextureRole::Asset;
    volume.assetGuid = "0123456789abcdef0123456789abcdef";
    volume.width = 8;
    volume.height = 8;
    volume.depth = 4;
    volume.isVolume = true;
    volume.samples = 1;
    graph.textures.push_back(volume);
    GraphPassDesc sample;
    sample.name = "sample";
    sample.writeColors = {{0, "color"}};
    sample.clearColor = true;
    GraphCommandDesc command;
    command.type = GraphCommandType::FullscreenQuad;
    command.shaderName = "Tests/VolumeInput";
    command.inputBindings = {{"density", "density"}};
    sample.commands.push_back(command);
    graph.passes.push_back(sample);
    graph.outputTexture = "color";

    const auto valid = [](const auto &desc) { return ValidateRenderGraphDescription(desc, 1); };
    assert(valid(graph));
    auto broken = graph;
    broken.textures[1].assetGuid.clear();
    assert(!valid(broken));
    broken = graph;
    broken.textures[1].depth = 0;
    assert(!valid(broken));
    broken = graph;
    broken.textures[1].isVolume = false;
    assert(!valid(broken));
    broken = graph;
    broken.textures[1].samples = 4;
    assert(!valid(broken));
    broken = graph;
    broken.passes[0].writeColors[0].second = "density";
    assert(!valid(broken));
    broken = graph;
    broken.passes[0].commands.clear();
    broken.passes[0].readTextures.clear();
    broken.passes[0].name = "copy";
    broken.passes[0].type = GraphPassType::Copy;
    GraphCommandDesc copy;
    copy.type = GraphCommandType::CopyTexture;
    copy.sourceResource = "density";
    copy.destinationResource = "color";
    broken.passes[0].commands.push_back(copy);
    assert(!valid(broken));
}

void CheckWorldUIPassAttachments()
{
    RenderGraphDescription graph;
    graph.textures.push_back({"color", rhi::PixelFormat::RGBA8UNorm});
    graph.textures.push_back(CameraAttachment("depth", rhi::PixelFormat::D32SFloat));
    graph.textures.push_back({"label_depth", rhi::PixelFormat::D32SFloat});
    GraphPassDesc ordinary;
    ordinary.name = "ordinary";
    ordinary.writeColors = {{0, "color"}};
    ordinary.writeDepth = "depth";
    ordinary.clearColor = ordinary.clearDepth = true;
    GraphCommandDesc command;
    command.type = GraphCommandType::DrawWorldUI;
    command.worldUILayerMask = 0xffffffffu ^ (1u << 30);
    ordinary.commands.push_back(command);
    graph.passes.push_back(ordinary);
    auto labels = ordinary;
    labels.name = "labels";
    labels.clearColor = false;
    labels.writeDepth = "label_depth";
    labels.commands[0].worldUILayerMask = 1u << 30;
    graph.passes.push_back(labels);
    graph.outputTexture = "color";
    const auto valid = [](const auto &desc) { return ValidateRenderGraphDescription(desc, 1); };
    assert(valid(graph));
    auto broken = graph;
    broken.passes.back().writeDepth.clear();
    broken.passes.back().clearDepth = false;
    assert(!valid(broken)); // A filtered UI pass still requires explicit depth.
    broken = graph;
    broken.passes.back().writeColors.clear();
    assert(!valid(broken));
    graph.passes.back().commands[0].worldUILayerMask = 0;
    assert(valid(graph)); // Empty selection is intentional, not an error.
}

void CheckViewResourceSchedule()
{
    int screen, monitor, reflection, missing;
    const auto forward =
        RenderViewSchedule::Build({{{&monitor}, {&screen}}, {{&reflection}, {&monitor}}, {{}, {&reflection}}});
    assert((forward.order == std::vector<uint32_t>{2, 1, 0}));
    assert((forward.predecessors[0] == std::vector<uint32_t>{1}));
    const auto layered =
        RenderViewSchedule::Build({{{&monitor}, {&screen}}, {{}, {&monitor}}, {{}, {&screen}}, {{}, {&monitor}}});
    assert((layered.order == std::vector<uint32_t>{1, 3, 0, 2}));
    const auto independent = RenderViewSchedule::Build({{{}, {&screen}}, {{}, {&monitor}}});
    assert((independent.order == std::vector<uint32_t>{0, 1}));
    assert(independent.predecessors[1].empty());
    const auto waiting = RenderViewSchedule::Build({{{&missing}, {&screen}}});
    assert(waiting.order.empty());
    assert((waiting.missingProducers == std::vector<uint32_t>{0}));
    for (const auto &invalid : std::vector<std::vector<RenderViewAccess>>{
             {{{&monitor}, {&monitor}}},
             {{{&monitor}, {&screen}}, {{&screen}, {&monitor}}},
         }) {
        bool rejected = false;
        try {
            (void)RenderViewSchedule::Build(invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    }
    // The camera's resource is consumed by several views; consumers are not
    // unnecessarily serialized against each other by unrelated Camera.depth.
    const auto fanout =
        RenderViewSchedule::Build({{{&monitor}, {&screen}}, {{&monitor}, {&reflection}}, {{}, {&monitor}}});
    assert((fanout.order == std::vector<uint32_t>{2, 0, 1}));
    assert(fanout.predecessors[0] == fanout.predecessors[1]);

    // A screen output owns its stack independently of the allocated image.
    std::vector<RenderViewAccess> screens(3);
    screens[0].screenOutputId = 10;
    screens[1].screenOutputId = 20;
    screens[2].screenOutputId = 10;
    screens[2].reads.emplace_back(&monitor);
    screens[1].writes.push_back(&monitor);
    const auto ordered = RenderViewSchedule::Build(screens);
    assert((ordered.predecessors[2] == std::vector<uint32_t>{0, 1}));
    assert(ordered.predecessors[1].empty());
    screens[2].admitted = false;
    assert((RenderViewSchedule::Build(screens).order == std::vector<uint32_t>{1}));
}

void CheckViewMaterialContracts()
{
    RenderGraphDescription graph;
    graph.msaaSamples = 8; // An authored request is not an allocated target.
    graph.textures.push_back(CameraAttachment("color", rhi::PixelFormat::RGBA16SFloat));
    graph.textures.push_back(CameraAttachment("view_depth", rhi::PixelFormat::D32SFloat));
    graph.textures.push_back({"fixed", rhi::PixelFormat::RGBA16SFloat, 37, 23, 0, 2});
    graph.textures.push_back({"fixedDepth", rhi::PixelFormat::D32SFloat, 37, 23, 0, 2});
    graph.textures.push_back({"reducedDepth", rhi::PixelFormat::D32SFloat, 0, 0, 2, 1});
    GraphPassDesc pass;
    pass.commands.push_back({GraphCommandType::DrawRenderers});
    pass.writeColors = {{0, "color"}};
    pass.writeDepth = "view_depth";
    rhi::RenderViewContext view;
    view.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    view.depthFormat = rhi::PixelFormat::D24UNormS8UInt;
    view.samples = rhi::SampleCount::One;
    const auto first = ResolveMaterialPass(graph, pass, view);
    assert(first.colorFormats == std::vector{rhi::PixelFormat::RGBA8UNorm});
    assert(first.depthFormat == rhi::PixelFormat::D24UNormS8UInt);
    assert(first.samples == rhi::SampleCount::One);
    assert(!first.depthReadOnly && first.IsValid());
    view.samples = rhi::SampleCount::Four;
    const auto second = ResolveMaterialPass(graph, pass, view);
    assert(second.samples == rhi::SampleCount::Four);
    assert(first.RenderingSignature() != second.RenderingSignature());
    view.samples = rhi::SampleCount::One;
    view.colorFormat = rhi::PixelFormat::RGBA16SFloat;
    const auto third = ResolveMaterialPass(graph, pass, view);
    assert(first.RenderingSignature() != third.RenderingSignature());
    assert(first.samples == rhi::SampleCount::One); // Other views were not mutated.

    // A viewport-sized mask is not the Camera depth just because its dimensions match.
    auto independentDepth = graph.textures[1];
    independentDepth.name = "depth";
    independentDepth.role = GraphTextureRole::Transient;
    independentDepth.samples = 1;
    assert(graph.textures[1].IsViewDepth() && !independentDepth.IsViewDepth());
    graph.textures.push_back(independentDepth);
    auto independentPass = pass;
    independentPass.writeColors = {{0, "fixed"}};
    independentPass.writeDepth = independentDepth.name;
    const auto independent = ResolveMaterialPass(graph, independentPass, view);
    assert(independent.depthFormat == rhi::PixelFormat::D32SFloat);
    assert(independent.samples == rhi::SampleCount::One);

    // World UI uses the same actual attachments as geometry, including an
    // offscreen camera's HDR/MSAA and depth-stencil contract.
    pass.commands[0].type = GraphCommandType::DrawWorldUI;
    for (const auto samples : {rhi::SampleCount::One, rhi::SampleCount::Four}) {
        view.samples = samples;
        const auto world = ResolveMaterialPass(graph, pass, view).RenderingSignature();
        assert(world.colorFormats[0] == view.colorFormat);
        assert(world.depthFormat == view.depthFormat);
        assert(world.stencilFormat == rhi::PixelFormat::D24UNormS8UInt);
        assert(world.samples == samples);
    }
    pass.commands[0].type = GraphCommandType::DrawRenderers;
    view.samples = rhi::SampleCount::One;

    // A custom raster attachment retains its own format/sample/depth contract.
    pass.writeColors = {{0, "fixed"}};
    pass.writeDepth = "fixedDepth";
    const auto fixed = ResolveMaterialPass(graph, pass, view);
    assert(fixed.colorFormats == std::vector{rhi::PixelFormat::RGBA16SFloat});
    assert(fixed.depthFormat == rhi::PixelFormat::D32SFloat);
    assert(fixed.samples == rhi::SampleCount::Two);

    // Skybox and transparency attach the view's depth read-only. Sampling it
    // instead must not accidentally attach it or turn on fixed-function depth.
    pass.commands[0].type = GraphCommandType::DrawSkybox;
    pass.writeColors = {{0, "color"}};
    pass.writeDepth.clear();
    pass.readTextures = {"view_depth"};
    auto read = ResolveMaterialPass(graph, pass, view);
    assert(read.depthFormat == view.depthFormat && read.depthReadOnly);
    pass.commands[0].inputBindings = {{"_Depth", "view_depth"}};
    read = ResolveMaterialPass(graph, pass, view);
    assert(read.depthFormat == rhi::PixelFormat::Undefined && !read.depthReadOnly);
    pass.commands[0].inputBindings.clear();
    pass.readTextures = {"reducedDepth"};
    read = ResolveMaterialPass(graph, pass, view);
    assert(read.depthFormat == rhi::PixelFormat::D32SFloat && read.depthReadOnly);

    pass.commands[0].type = GraphCommandType::DrawRenderers;
    pass.commands[0].shaderTarget = ShaderCompileTarget::Depth;
    pass.writeColors.clear();
    pass.readTextures.clear();
    pass.writeDepth = "fixedDepth";
    const auto depthOnly = ResolveMaterialPass(graph, pass, view);
    assert(depthOnly.colorFormats.empty() && depthOnly.IsValid());
    assert(depthOnly.samples == rhi::SampleCount::Two);
    const auto reflectedDepth = ResolveMaterialPass(graph, pass, view, true);
    assert(reflectedDepth.invertCulling && reflectedDepth != depthOnly);
    assert(reflectedDepth.RenderingSignature() == depthOnly.RenderingSignature());
    pass.commands[0].type = GraphCommandType::DrawShadowCasters;
    pass.commands[0].shaderTarget = ShaderCompileTarget::Shadow;
    const auto lightSpace = ResolveMaterialPass(graph, pass, view, true);
    assert(lightSpace.IsValid() && !lightSpace.invertCulling);
    pass.commands[0].type = GraphCommandType::DrawRenderers;

    // Attachment slots, not author declaration order, determine the signature.
    pass.commands[0].shaderTarget = ShaderCompileTarget::Forward;
    pass.writeDepth.clear();
    graph.textures[0].format = rhi::PixelFormat::RGBA8UNorm;
    graph.textures[0].role = GraphTextureRole::Transient;
    graph.textures[0].samples = 2;
    pass.writeColors = {{1, "fixed"}, {0, "color"}};
    const auto mrt = ResolveMaterialPass(graph, pass, view);
    assert((mrt.colorFormats == std::vector{rhi::PixelFormat::RGBA8UNorm, rhi::PixelFormat::RGBA16SFloat}));
    assert(mrt.samples == rhi::SampleCount::Two);
}

RenderGraphDescription MakeShadowGraph(ShaderCompileTarget target)
{
    RenderGraphDescription graph;
    graph.textures.push_back({"ShadowDepth", rhi::PixelFormat::D32SFloat, 16, 16, 0, 1});

    GraphPassDesc pass;
    pass.name = "ShadowCasters";
    pass.commands.push_back({GraphCommandType::DrawShadowCasters});
    pass.commands.front().shaderTarget = target;
    pass.writeDepth = "ShadowDepth";
    graph.passes.push_back(std::move(pass));
    return graph;
}

RenderGraphDescription MakeMotionGraph(rhi::PixelFormat colorFormat, bool readableDepth)
{
    RenderGraphDescription graph;
    graph.textures.push_back({"Motion", colorFormat, 0, 0, 0, 1});
    graph.textures.push_back({"Depth", rhi::PixelFormat::D32SFloat, 0, 0, 0, 1});

    GraphPassDesc pass;
    pass.name = "Motion";
    pass.commands.push_back({GraphCommandType::DrawRenderers});
    pass.commands.front().shaderTarget = ShaderCompileTarget::Motion;
    pass.writeColors.push_back({0, "Motion"});
    if (readableDepth)
        pass.readTextures.push_back("Depth");
    graph.passes.push_back(std::move(pass));
    graph.outputTexture = "Motion";
    return graph;
}

RenderGraphDescription MakeTemporalGraph(bool completePair, bool singleSample = true)
{
    RenderGraphDescription graph;
    GraphTextureDesc read{"HistoryRead", rhi::PixelFormat::RGBA16SFloat, 0, 0, 0, singleSample ? 1u : 4u};
    read.role = GraphTextureRole::TemporalRead;
    read.temporalKey = "taa";
    graph.textures.push_back(read);
    if (completePair) {
        GraphTextureDesc write{"HistoryWrite", rhi::PixelFormat::RGBA16SFloat, 0, 0, 0, 1};
        write.role = GraphTextureRole::TemporalWrite;
        write.temporalKey = "taa";
        graph.textures.push_back(write);
        GraphPassDesc commit;
        commit.name = "HistoryRasterWrite";
        commit.writeColors.emplace_back(0, write.name);
        commit.clearColor = true;
        graph.passes.push_back(commit);
    }
    return graph;
}

RenderGraphDescription MakeNormalGraph(rhi::PixelFormat colorFormat, bool readableDepth)
{
    RenderGraphDescription graph;
    graph.textures.push_back({"Normal", colorFormat, 0, 0, 0, 1});
    graph.textures.push_back({"Depth", rhi::PixelFormat::D32SFloat, 0, 0, 0, 1});

    GraphPassDesc pass;
    pass.name = "Normal";
    pass.commands.push_back({GraphCommandType::DrawRenderers});
    pass.commands.front().shaderTarget = ShaderCompileTarget::Normal;
    pass.writeColors.push_back({0, "Normal"});
    if (readableDepth)
        pass.readTextures.push_back("Depth");
    graph.passes.push_back(std::move(pass));
    graph.outputTexture = "Normal";
    return graph;
}

RenderGraphDescription MakeBaseColorGraph(rhi::PixelFormat colorFormat, bool readableDepth)
{
    RenderGraphDescription graph;
    graph.textures.push_back({"BaseColor", colorFormat, 0, 0, 0, 1});
    graph.textures.push_back({"Depth", rhi::PixelFormat::D32SFloat, 0, 0, 0, 1});

    GraphPassDesc pass;
    pass.name = "BaseColor";
    pass.commands.push_back({GraphCommandType::DrawRenderers});
    pass.commands.front().shaderTarget = ShaderCompileTarget::BaseColor;
    pass.writeColors.push_back({0, "BaseColor"});
    if (readableDepth)
        pass.readTextures.push_back("Depth");
    graph.passes.push_back(std::move(pass));
    graph.outputTexture = "BaseColor";
    return graph;
}

RenderGraphDescription MakeAttachmentGraph(int secondColorSlot, uint32_t readOnlyDepthCount, bool writesDepth)
{
    RenderGraphDescription graph;
    graph.textures.push_back({"Color0", rhi::PixelFormat::RGBA16SFloat, 0, 0, 0, 1});
    graph.textures.push_back({"Color1", rhi::PixelFormat::RGBA16SFloat, 0, 0, 0, 1});
    graph.textures.push_back({"Depth0", rhi::PixelFormat::D32SFloat, 0, 0, 0, 1});
    graph.textures.push_back({"Depth1", rhi::PixelFormat::D32SFloat, 0, 0, 0, 1});

    GraphPassDesc pass;
    pass.name = "AttachmentContract";
    pass.commands.push_back({GraphCommandType::DrawRenderers});
    pass.commands.front().shaderTarget = ShaderCompileTarget::Forward;
    pass.writeColors = {{0, "Color0"}, {secondColorSlot, "Color1"}};
    if (readOnlyDepthCount > 0)
        pass.readTextures.push_back("Depth0");
    if (readOnlyDepthCount > 1)
        pass.readTextures.push_back("Depth1");
    if (writesDepth)
        pass.writeDepth = "Depth1";
    graph.passes.push_back(std::move(pass));
    graph.outputTexture = "Color0";
    return graph;
}

} // namespace

int main(int argc, char **argv)
{
    CheckMaterialResourceVisits();
    CheckMaterialPassResourceReads();
    CheckComputeWorkDeclarations();
    CheckCameraColorCommit();
    CheckScreenColorContract();
    CheckMaterialGraphPublication();
    CheckDisplayTailForwarding();
    CheckFullscreenSourceBindings();
    CheckFullscreenSampleAccess();
    CheckFullscreenTextureInput();
    CheckFullscreenBufferInput();
    CheckGraphTransferPlan();
    if (argc == 2 && std::string_view(argv[1]) == "--graph-buffer-contract") {
        CheckGraphBufferValidation();
        return 0;
    }
    CheckCameraHistoryResetIsolation();
    CheckFullscreenState();
    CheckFullscreenOutputs();
    CheckSunShadowMaskInputs();
    CheckNeutralSunShadowElision();
    CheckGroupedShadowCulling();
    CheckImplicitCameraColorPlan();
    CheckGraphBufferValidation();
    CheckViewLightListValidation();
    CheckSampledAssetTextureValidation();
    CheckWorldUIPassAttachments();
    CheckWorldUIDepthReplay();
    CheckRayHistoryOwnership();
    CheckViewResourceSchedule();
    CheckViewMaterialContracts();
    const auto invalidTarget = MakeShadowGraph(ShaderCompileTarget::Forward);
    assert(!ValidateRenderGraphDescription(invalidTarget, 1));

    const auto validTarget = MakeShadowGraph(ShaderCompileTarget::Shadow);
    assert(ValidateRenderGraphDescription(validTarget, 1));

    assert(ValidateRenderGraphDescription(MakeMotionGraph(rhi::PixelFormat::RG16SFloat, true), 1));
    assert(!ValidateRenderGraphDescription(MakeMotionGraph(rhi::PixelFormat::RGBA8UNorm, true), 1));
    assert(!ValidateRenderGraphDescription(MakeMotionGraph(rhi::PixelFormat::RG16SFloat, false), 1));
    assert(ValidateRenderGraphDescription(MakeNormalGraph(rhi::PixelFormat::RGBA16SFloat, true), 1));
    assert(!ValidateRenderGraphDescription(MakeNormalGraph(rhi::PixelFormat::RGBA8UNorm, true), 1));
    assert(!ValidateRenderGraphDescription(MakeNormalGraph(rhi::PixelFormat::RGBA16SFloat, false), 1));
    assert(ValidateRenderGraphDescription(MakeBaseColorGraph(rhi::PixelFormat::RGBA16SFloat, true), 1));
    assert(!ValidateRenderGraphDescription(MakeBaseColorGraph(rhi::PixelFormat::RGBA8UNorm, true), 1));
    assert(!ValidateRenderGraphDescription(MakeBaseColorGraph(rhi::PixelFormat::RGBA16SFloat, false), 1));
    assert(ValidateRenderGraphDescription(MakeTemporalGraph(true), 1));
    assert(!ValidateRenderGraphDescription(MakeTemporalGraph(false), 1));
    assert(!ValidateRenderGraphDescription(MakeTemporalGraph(true, false), 1));
    auto historyContract = MakeTemporalGraph(true);
    for (auto &texture : historyContract.textures) {
        texture.width = 37;
        texture.height = 23;
    }
    assert(ValidateRenderGraphDescription(historyContract, 1));
    historyContract.textures[0].width = 38;
    assert(!ValidateRenderGraphDescription(historyContract, 1));
    historyContract = MakeTemporalGraph(true);
    historyContract.passes.clear();
    assert(!ValidateRenderGraphDescription(historyContract, 1));
    historyContract = MakeTemporalGraph(true);
    historyContract.passes[0].writeColors[0].second = "HistoryRead";
    assert(!ValidateRenderGraphDescription(historyContract, 1));
    historyContract = MakeTemporalGraph(true);
    GraphPassDesc readCurrent;
    readCurrent.name = "ReadCurrent";
    readCurrent.readTextures.push_back("HistoryWrite");
    historyContract.passes.push_back(readCurrent);
    assert(ValidateRenderGraphDescription(historyContract, 1));
    std::swap(historyContract.passes[0], historyContract.passes[1]);
    assert(!ValidateRenderGraphDescription(historyContract, 1));
    historyContract = MakeTemporalGraph(true);
    historyContract.passes[0].readTextures.push_back("HistoryWrite");
    assert(!ValidateRenderGraphDescription(historyContract, 1));
    assert(ValidateRenderGraphDescription(MakeAttachmentGraph(1, 1, false), 1));
    assert(!ValidateRenderGraphDescription(MakeAttachmentGraph(2, 1, false), 1));
    assert(!ValidateRenderGraphDescription(MakeAttachmentGraph(1, 2, false), 1));
    assert(!ValidateRenderGraphDescription(MakeAttachmentGraph(1, 1, true), 1));

    const auto jitterPixels = [](uint32_t phase) {
        return SceneRenderGraph::ComputeTemporalJitterNdc(phase, 200, 100) * glm::vec2(100, 50);
    };
    const glm::vec2 first = jitterPixels(0);
    const glm::vec2 second = jitterPixels(1);
    assert(first.x == 0.0f && std::abs(first.y + 1.0f / 6.0f) < 1e-6f);
    assert(std::abs(second.x - 0.25f) < 1e-6f && std::abs(second.y - 1.0f / 6.0f) < 1e-6f);
    assert(jitterPixels(8) != first && jitterPixels(64) != first);
    assert(jitterPixels(128) == first);
    for (uint32_t phase = 0; phase < 128; ++phase) {
        const glm::vec2 offset = jitterPixels(phase);
        assert(std::abs(offset.x) < 0.5f && std::abs(offset.y) < 0.5f);
    }
    assert(SceneRenderGraph::ComputeTemporalJitterNdc(0, 0, 100) == glm::vec2(0.0f));

    glm::mat4 perspective(1.0f);
    perspective[2][3] = -1.0f;
    const glm::vec2 offset{0.01f, -0.02f};
    const glm::mat4 jitteredPerspective = SceneRenderGraph::ApplyTemporalJitter(perspective, offset);
    assert(SceneRenderGraph::ProjectionForPass(perspective, offset, false) == jitteredPerspective);
    assert(SceneRenderGraph::ProjectionForPass(perspective, offset, true) == perspective);
    assert(std::abs(jitteredPerspective[2][0] + 0.01f) < 1e-7f);
    assert(std::abs(jitteredPerspective[2][1] - 0.02f) < 1e-7f);

    glm::mat4 orthographic(1.0f);
    const glm::mat4 jitteredOrthographic = SceneRenderGraph::ApplyTemporalJitter(orthographic, offset);
    assert(SceneRenderGraph::ProjectionForPass(orthographic, offset, false) == jitteredOrthographic);
    assert(SceneRenderGraph::ProjectionForPass(orthographic, offset, true) == orthographic);
    assert(std::abs(jitteredOrthographic[3][0] - 0.01f) < 1e-7f);
    assert(std::abs(jitteredOrthographic[3][1] + 0.02f) < 1e-7f);

    std::array<DrawCall, 4> transparent;
    transparent[0].objectId = 4;
    transparent[1].objectId = 2;
    transparent[1].identity.primitiveIndex = 1;
    transparent[2].objectId = 2;
    transparent[3].objectId = 8;
    transparent[3].worldMatrix[3].z = 1.0f;
    SortSceneDrawsBackToFront(
        transparent, [](const DrawCall &draw) { return SceneDrawViewDepth(draw, glm::mat4(1.0f)); },
        [](const DrawCall &draw) -> const DrawCall & { return draw; });
    assert(transparent[0].objectId == 8);
    assert(transparent[1].objectId == 2 && transparent[1].identity.primitiveIndex == 0);
    assert(transparent[2].objectId == 2 && transparent[2].identity.primitiveIndex == 1);
    assert(transparent[3].objectId == 4);

    DrawCall dynamicCaster;
    assert(SceneRenderGraph::ShadowCasterRequiresContinuousUpdate(dynamicCaster));
    dynamicCaster.isStatic = true;
    assert(!SceneRenderGraph::ShadowCasterRequiresContinuousUpdate(dynamicCaster));
    dynamicCaster.skinBoneMatrices = std::make_shared<const std::vector<glm::mat4>>(1, glm::mat4(1.0f));
    assert(SceneRenderGraph::ShadowCasterRequiresContinuousUpdate(dynamicCaster));

    SceneRenderGraph graph;
    graph.SetCachedRendererList(RendererList{});
    graph.SetCachedSubmissionSignature(42, {}, 7);
    assert(graph.CanReuseCachedSubmission(42, 7));
    assert(!graph.CanReuseCachedSubmission(42, 8));
    assert(!graph.CanReuseCachedSubmission(42, 0));
    assert(!graph.CanReuseCachedSubmission(0, 7));
    graph.ClearCachedViewSubmission();
    assert(!graph.HasCachedDrawCalls());
    assert(!graph.CanReuseCachedSubmission(42, 7));

    graph.SetCachedRendererList(RendererList{});
    graph.SetCachedSubmissionSignature(42, {}, 7);
    graph.InvalidateParticleViews();
    assert(graph.NeedsRebuild());
    assert(!graph.IsGraphBuilt());
    graph.ClearCachedFrameState();
    assert(!graph.HasCachedDrawCalls());
    assert(graph.NeedsRebuild());
    assert(!graph.IsGraphBuilt());
    return 0;
}
