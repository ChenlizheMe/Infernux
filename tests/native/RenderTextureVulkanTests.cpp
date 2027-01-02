#include "PreparedVulkanGraphFixture.h"
#include "SlangShaderFixture.h"
#include <SDL3/SDL.h>
#include <function/renderer/FullscreenRenderer.h>
#include <function/renderer/RenderGraphRegionCopy.h>
#include <function/renderer/RenderGraphWork.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/SceneDepthResolver.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/TextureRegionRenderer.h>
#include <function/renderer/particle/ParticleGpuRenderer.h>
#include <function/renderer/particle/ParticleViewGraph.h>
#include <function/renderer/raytracing/RayWorldGeometry.h>
#include <function/renderer/rhi/RenderTextureRegistry.h>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/shader/BuiltinSceneProgram.h>
#include <function/renderer/vk/RhiVulkanTypes.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanComputeQueue.h>
#include <function/renderer/vk/VulkanGraphBindings.h>
#include <function/renderer/vk/VulkanQueueManager.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAuthorInputs.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <nlohmann/json.hpp>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

using namespace infernux;

static void CheckViewportCopyAfterMove(rhi::Device &device)
{
    rhi::RenderTextureDesc description;
    description.width = 64;
    description.height = 48;
    description.depthFormat = rhi::PixelFormat::D32SFloat;
    description.samples = rhi::SampleCount::Four;
    const rhi::RenderTexture output(device, "ViewportCopy", description);
    const auto target = output.Acquire();
    rhi::CameraViewportTarget viewport;
    assert(viewport.Prepare(device, "ViewportWork", target, {0.125f, 0.25f, 0.5f, 0.5f}));
    const auto first = viewport.Work()->Acquire();
    const auto noClear = PlanGraphViewportCopies(viewport, GraphViewportCopyDirection::Restore);
    assert(noClear.color && !noClear.multisampleColor && noClear.depth);
    const auto depthClear = PlanGraphViewportCopies(viewport, GraphViewportCopyDirection::Restore, false, true);
    assert(depthClear.color && !depthClear.depth);
    const auto fullClear = PlanGraphViewportCopies(viewport, GraphViewportCopyDirection::Restore, true, true);
    assert(!fullClear.color && !fullClear.depth);
    const auto partialPublish = PlanGraphViewportCopies(viewport, GraphViewportCopyDirection::Publish);
    assert(partialPublish.color && partialPublish.multisampleColor && partialPublish.depth);
    rhi::TextureDesc localColor;
    rhi::TextureDesc outputColor;
    assert(device.GetTextureDesc(first->ColorAttachment().GetTexture(), localColor));
    assert(device.GetTextureDesc(target->ColorAttachment().GetTexture(), outputColor));
    assert(PrepareGraphViewportTransfer(viewport, rhi::TextureAspect::Color, GraphViewportCopyDirection::Restore,
                                        localColor)
               .overwritesDestination);
    const auto read = GraphViewportCopyRegion(viewport, rhi::TextureAspect::Color, GraphViewportCopyDirection::Restore);
    assert(read.sourceX == 8 && read.sourceY == 12 && read.destinationX == 0 && read.destinationY == 0);
    assert(read.width == 32 && read.height == 24);
    assert(!viewport.Prepare(device, "ViewportWork", target, {0.25f, 0.0f, 0.5f, 0.5f}));
    assert(viewport.Work()->Acquire() == first);
    const auto write =
        GraphViewportCopyRegion(viewport, rhi::TextureAspect::Color, GraphViewportCopyDirection::Publish);
    assert(write.destinationX == 16 && write.destinationY == 24 && write.sourceX == 0 && write.sourceY == 0);
    assert(write.width == read.width && write.height == read.height);
    assert(!PrepareGraphViewportTransfer(viewport, rhi::TextureAspect::Color, GraphViewportCopyDirection::Publish,
                                         outputColor)
                .overwritesDestination);
    assert(viewport.Prepare(device, "ViewportWork", target, {0, 0, 1, 1}));
    const auto fullPublish = PlanGraphViewportCopies(viewport, GraphViewportCopyDirection::Publish);
    assert(fullPublish.color && !fullPublish.multisampleColor && !fullPublish.depth);
}

static void CheckSceneWorkLiveness(rhi::Device &device)
{
    auto author = std::make_shared<RenderGraphDescription>();
    author->textures = {{"lighting", rhi::PixelFormat::RGBA8UNorm}, {"output", rhi::PixelFormat::RGBA8UNorm}};
    auto &lighting = author->passes.emplace_back();
    lighting.name = "Lighting";
    lighting.writeColors = {{0, "lighting"}};
    lighting.clearColor = true;
    lighting.commands.emplace_back().shaderTarget = ShaderCompileTarget::ForwardPlus;
    auto &output = author->passes.emplace_back();
    output.name = "Output";
    output.writeColors = {{0, "output"}};
    output.clearColor = true;
    author->outputTexture = "output";

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(device, {}, depthPrograms);
    rhi::RenderViewContext view;
    view.width = 32;
    view.height = 16;
    const auto checkOutputPublication = [&](const rhi::SubmissionBatch &batch, const char *producer) {
        const auto &program = graph.PreparedProgram();
        assert(batch.workItems.size() == 2 && program.Pass(batch.workItems.front()).name == producer);
        const auto exportPass = batch.workItems.back();
        assert(program.Pass(exportPass).name == "__SceneOutputExport");
        const auto *accesses = program.FindSynchronization(exportPass);
        assert(accesses && accesses->accesses.size() == 1);
        assert(accesses->accesses.front().layout == rhi::TextureLayout::ShaderReadOnly);
    };
    assert(graph.Apply(author, view));
    assert(graph.ExecutionOrder() == std::vector<uint32_t>{1});
    checkOutputPublication(graph.SubmissionPlan().batches.front(), "Output");

    auto live = std::make_shared<RenderGraphDescription>(*author);
    live->outputTexture = "lighting";
    assert(graph.Apply(live, view));
    assert(graph.ExecutionOrder() == std::vector<uint32_t>{0});
    const auto &batches = graph.SubmissionPlan().batches;
    assert(batches.size() == 2);
    const auto &compute = batches.front();
    const auto &raster = batches.back();
    assert(compute.queue == rhi::QueueRole::Compute && compute.workItems.size() == 5);
    assert(raster.queue == rhi::QueueRole::Graphics);
    checkOutputPublication(raster, "Lighting");
    assert(raster.waitsFor.size() == 1 && raster.waitsFor.front().sourceBatch == compute.index);
    const auto classify = compute.diagnosticName.find("MeshVisibility/Classify");
    const auto arguments = compute.diagnosticName.find("MeshVisibility/PrepareDraws");
    const auto scatter = compute.diagnosticName.find("MeshVisibility/Scatter");
    assert(classify < arguments && arguments < scatter && scatter != std::string::npos);
    assert(compute.diagnosticName.find("MeshVisibility/InitializeInstances") < classify);
    assert(compute.diagnosticName.find("ForwardPlus/Geometry/Build") != std::string::npos);
}

static void CheckPersistentImportsFollowPublishedGeneration(rhi::Device &device)
{
    rhi::RenderTextureDesc description;
    description.width = 32;
    description.height = 16;
    auto target = std::make_shared<rhi::RenderTexture>(device, "PersistentGraphOutput", description);
    auto unused = std::make_shared<rhi::RenderTexture>(device, "UnusedGraphImport", description);

    auto author = std::make_shared<RenderGraphDescription>();
    auto &color = author->textures.emplace_back();
    color.name = "output";
    color.BindRenderTexture(target, GraphTextureAttachment::Color);
    auto &ignored = author->textures.emplace_back();
    ignored.name = "unused";
    ignored.BindRenderTexture(unused, GraphTextureAttachment::Color);
    auto &draw = author->passes.emplace_back();
    draw.name = "WriteOutput";
    draw.clearColor = true;
    draw.writeColors = {{0, "output"}};
    author->outputTexture = "output";

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(device, {}, depthPrograms);
    rhi::RenderViewContext view;
    view.width = description.width;
    view.height = description.height;
    assert(graph.Apply(author, view));
    assert(!graph.Apply(author, view));

    const auto previous = target->Acquire();
    assert(graph.Output()->GetTexture() == previous->color->GetTexture());
    const auto scope = graph.PreparedProgram().ResourceVersions().Scope();
    // An absolute target ignores the scale, but reconfiguration publishes a new generation.
    description.widthScale = 0.75f;
    assert(target->Reconfigure(description));
    const auto compatible = target->Acquire();
    assert(compatible != previous && compatible->width == previous->width);
    assert(!graph.Apply(author, view));
    assert(graph.PreparedProgram().ResourceVersions().Scope() == scope);
    assert(graph.Output()->GetTexture() == compatible->color->GetTexture());
    rhi::RenderTextureInitializations pending;
    graph.CollectRenderTextureInitializations(pending);
    assert(pending == rhi::RenderTextureInitializations{compatible});

    description.width *= 2;
    assert(target->Reconfigure(description));
    const auto next = target->Acquire();

    pending.clear();
    graph.CollectRenderTextureInitializations(pending);
    assert(pending == rhi::RenderTextureInitializations{compatible});
    assert(graph.Apply(author, view));
    assert(graph.PreparedProgram().ResourceVersions().Scope() != scope);
    assert(graph.Output()->GetTexture() == next->color->GetTexture());
    pending.clear();
    graph.CollectRenderTextureInitializations(pending);
    assert(pending == rhi::RenderTextureInitializations{next});
}

static void CheckPortableBufferRebind(rhi::ComputeHost &host, vk::VulkanComputeQueue &compute)
{
    const rhi::ComputeBufferDesc layout{4, rhi::ComputeScalarType::UInt32};
    const auto original = std::make_shared<rhi::ComputeBuffer>(host, layout);
    const auto replacement = std::make_shared<rhi::ComputeBuffer>(host, layout);
    const auto split = std::make_shared<rhi::ComputeBuffer>(host, layout);
    const std::array<uint32_t, 4> initialized{1, 2, 3, 4};
    for (const auto &buffer : {original, replacement, split}) {
        buffer->SetData(0, initialized.data(), sizeof(initialized));
        compute.Wait(buffer->GetLastWriteSubmission());
    }
    RenderGraphDescription description;
    for (const auto *name : {"left", "right"}) {
        auto &buffer = description.buffers.emplace_back();
        buffer.name = name;
        buffer.byteSize = layout.GetByteSize();
        buffer.usage = static_cast<uint32_t>(rhi::BufferUsageFlags::Storage);
        buffer.input = std::make_shared<GraphBufferInput>(original, 0, buffer.byteSize);
    }
    description.outputTexture = "output";
    description.textures.emplace_back().name = "output";
    auto &clear = description.passes.emplace_back();
    clear.name = "ClearOutput";
    clear.clearColor = true;
    clear.writeColors = {{0, "output"}};

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(host.device, {}, depthPrograms, &host);
    rhi::RenderViewContext view;
    view.width = view.height = 8;
    const auto &program = graph.PreparedProgram();
    const auto resource = [&](const auto &buffer) {
        return program.BufferImports().Find(GraphStorageIdentity(buffer->GetBuffer()));
    };
    const auto current = [&] { return AcquireRenderGraphPublication(description, {}, {}); };
    assert(graph.Apply(current(), view));
    const auto scope = program.ResourceVersions().Scope();
    const auto id = resource(original);
    assert(id != GraphResourceHandle::InvalidId);

    for (const auto &buffer : description.buffers)
        buffer.input->Publish(replacement);
    assert(!graph.Apply(current(), view));
    assert(program.ResourceVersions().Scope() == scope && resource(replacement) == id);
    assert(resource(original) == GraphResourceHandle::InvalidId);

    description.buffers[1].input->Publish(split);
    assert(graph.Apply(current(), view));
    assert(program.ResourceVersions().Scope() != scope && resource(split) != resource(replacement));
    assert(resource(split) != GraphResourceHandle::InvalidId);
    description.buffers[1].input->Publish(replacement);
    assert(graph.Apply(current(), view));
    assert(resource(split) == GraphResourceHandle::InvalidId &&
           resource(replacement) != GraphResourceHandle::InvalidId);
}

static void CheckPortableBufferRebind(vk::VkDeviceContext &context)
{
    vk::VulkanQueueManager queues;
    assert(queues.Initialize(context, 2));
    vk::VulkanComputeQueue compute;
    assert(compute.Initialize(context, queues, 2));
    {
        rhi::ComputeHost host(context.GetRhiDevice(), compute);
        CheckPortableBufferRebind(host, compute);
    }
    compute.Destroy();
    queues.Destroy();
}

static void CheckIndependentWorkHistorySides(rhi::Device &device)
{
    GraphTemporalHistory diffuse, probes;
    GraphWorkReadCache<std::shared_ptr<int>> cache;
    cache.layout.emplace().histories = {&diffuse, &probes};
    const auto phase0 = std::make_shared<int>(0);
    const auto phase1 = std::make_shared<int>(1);
    const auto mixed = std::make_shared<int>(2);
    assert(!cache.Select());
    assert(!cache.Store(phase0));
    diffuse.Accept();
    probes.Accept();
    assert(!cache.Select());
    assert(!cache.Store(phase1));
    diffuse.Invalidate();
    assert(!cache.Select());
    assert(cache.Store(mixed) == phase0);
    assert(cache.Select() == mixed);
    diffuse.Accept();
    assert(cache.Select() == phase1);

    GraphWorkReadCache<std::shared_ptr<int>> slots;
    slots.layout.emplace().histories = {&diffuse};
    slots.layout->usesViewLights = true;
    rhi::BufferDesc lightBuffer;
    lightBuffer.usage = rhi::BufferUsageFlags::Storage;
    lightBuffer.byteSize = 256;
    std::array<std::shared_ptr<rhi::BufferResource>, 2> lights{rhi::BufferResource::Allocate(device, lightBuffer),
                                                               rhi::BufferResource::Allocate(device, lightBuffer)};
    assert(lights[0] && lights[1]);
    std::array<std::shared_ptr<int>, 4> snapshots;
    for (size_t history = 0; history < 2; ++history) {
        for (size_t slot = 0; slot < lights.size(); ++slot) {
            const auto index = history * lights.size() + slot;
            snapshots[index] = std::make_shared<int>(static_cast<int>(index));
            assert(!slots.Select({lights[slot], {}, 16}));
            assert(!slots.Store(snapshots[index]));
        }
        diffuse.Accept();
    }
    for (size_t history = 0; history < 2; ++history) {
        for (size_t slot = 0; slot < lights.size(); ++slot) {
            assert(slots.Select({lights[slot], {}, 16}) == snapshots[history * lights.size() + slot]);
            assert(!slots.Select({lights[slot], {}, 144}));
        }
        diffuse.Accept();
    }
}

static void CheckFrameBufferGroupBarriers(rhi::Device &device)
{
    using rhi::Access;
    using rhi::PipelineStage;
    std::vector<rhi::BufferBarrier> barriers;
    rhi::CommandEncoder::DispatchTable dispatch{
        [](void *, const rhi::RasterPassDescription &, const char *, void *, rhi::CommandEncoder::RasterCallback) {},
        [](void *, const char *, void *, rhi::CommandEncoder::ComputeCallback) {},
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {},
    };
    dispatch.transitionResources = [](void *context, const rhi::ResourceBarrierBatch &batch) {
        auto &record = *static_cast<std::vector<rhi::BufferBarrier> *>(context);
        for (uint32_t i = 0; i < batch.bufferCount; ++i)
            record.push_back(batch.buffers[i]);
    };
    const rhi::CommandEncoder encoder(&barriers, &dispatch);
    GraphFrameTransitions transitions(device, encoder);
    const rhi::BufferHandle first{1, 1}, second{2, 1};
    transitions.Require(first, Access::ShaderWrite, PipelineStage::ComputeShader, true);
    transitions.Require(second, Access::ShaderWrite, PipelineStage::ComputeShader, true);
    transitions.Flush(encoder);
    barriers.clear();
    GraphQueuePass pass;
    pass.accesses.push_back({0, rhi::TextureLayout::Undefined, Access::ShaderRead, PipelineStage::ComputeShader});
    const auto firstBinding = transitions.Bind(first);
    const auto group = transitions.BindBufferGroup({firstBinding, transitions.Bind(second), firstBinding});
    transitions.Require(pass, {group});
    transitions.Flush(encoder);
    assert(barriers.size() == 2 && barriers[0].buffer == first && barriers[1].buffer == second);
    for (const auto &barrier : barriers) {
        assert(rhi::HasAny(barrier.srcAccess, Access::ShaderWrite));
        assert(rhi::HasAny(barrier.dstAccess, Access::ShaderRead));
    }
}

static void CheckParticleAccessGates(rhi::Device &device)
{
    using Slot = particle::ParticleViewBuffer;
    using Operation = particle::ParticleViewStage::Operation;
    using rhi::Access;
    auto description = std::make_shared<RenderGraphDescription>();
    description->textures = {{"output", rhi::PixelFormat::RGBA8UNorm}};
    description->outputTexture = "output";
    auto &raster = description->passes.emplace_back();
    raster.name = "Draw";
    raster.writeColors = {{0, "output"}};
    raster.clearColor = true;
    auto &draw = raster.commands.emplace_back();
    draw.type = GraphCommandType::DrawRenderers;
    draw.sortMode = "preserve";

    auto emitters = std::make_shared<particle::ParticleViewGraphEmitters>();
    auto &emitter = emitters->emplace_back();
    emitter.entry.renderer = std::make_shared<particle::ParticleGpuRenderer>();
    emitter.renderQueue = draw.queueMin;
    emitter.entry.ownerLayerMask = 1;
    const auto makeBuffer = [&](Slot slot) {
        const auto buffer = device.CreateBuffer({16, rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Indirect});
        assert(buffer.IsValid());
        emitter.buffers[static_cast<size_t>(slot)].handle = buffer;
        return buffer;
    };
    const auto instances = makeBuffer(Slot::Instances);
    const auto indices = makeBuffer(Slot::SourceIndices);
    const auto args = makeBuffer(Slot::SourceIndirect);
    const auto culled = makeBuffer(Slot::Visibility);
    constexpr auto bit = particle::ParticleViewBit;
    emitter.stages = {
        {Operation::Reset, "ParticleReset", 0, bit(Slot::SourceIndirect)},
        {Operation::Cull, "ParticleCull", bit(Slot::Instances), bit(Slot::Visibility), bit(Slot::SourceIndirect)},
    };

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(device, {}, depthPrograms);
    rhi::RenderViewContext view;
    view.width = view.height = 8;
    assert(graph.Apply(description, view, {}, {}, {}, {0, 0, 1, 1}, false, {}, emitters));

    struct Replay
    {
        std::vector<std::string> stages;
        std::vector<rhi::BufferBarrier> barriers;
    } replay;
    rhi::CommandEncoder::DispatchTable dispatch{
        [](void *, const rhi::RasterPassDescription &, const char *, void *, rhi::CommandEncoder::RasterCallback) {},
        [](void *context, const char *name, void *, rhi::CommandEncoder::ComputeCallback) {
            static_cast<Replay *>(context)->stages.emplace_back(name);
        },
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {},
    };
    dispatch.transitionResources = [](void *context, const rhi::ResourceBarrierBatch &batch) {
        auto &record = *static_cast<Replay *>(context);
        for (uint32_t i = 0; i < batch.bufferCount; ++i)
            record.barriers.push_back(batch.buffers[i]);
    };
    const rhi::CommandEncoder encoder(&replay, &dispatch);
    particle::ParticleViewFrame frame{};
    const auto sawBarrier = [&](rhi::BufferHandle binding, Access mask) {
        return std::any_of(replay.barriers.begin(), replay.barriers.end(), [&](const auto &barrier) {
            return barrier.buffer == binding && rhi::HasAny(barrier.dstAccess, mask);
        });
    };
    frame.cullingMask = 1;
    graph.Record(encoder, {}, {}, nullptr, {}, nullptr, nullptr, &frame);
    assert((replay.stages == std::vector<std::string>{"ParticleReset", "ParticleCull"}));
    assert(sawBarrier(args, Access::IndirectRead) && sawBarrier(culled, Access::ShaderWrite));
    replay = {};
    frame.cullingMask = 0;
    graph.Record(encoder, {}, {}, nullptr, {}, nullptr, nullptr, &frame);
    assert((replay.stages == std::vector<std::string>{"ParticleReset"}));
    assert(sawBarrier(args, Access::ShaderWrite) && !sawBarrier(args, Access::IndirectRead));
    assert(!sawBarrier(culled, Access::ShaderWrite));
    device.Release(culled);
    device.Release(args);
    device.Release(indices);
    device.Release(instances);
}

static void CheckWorkHistorySnapshots(rhi::ComputeHost &host, const std::shared_ptr<rhi::ComputeWorkRecipe> &recipe)
{
    auto description = std::make_shared<RenderGraphDescription>();
    GraphTextureDesc previous;
    previous.name = "previous";
    previous.role = GraphTextureRole::TemporalRead;
    previous.temporalKey = "history";
    auto current = previous;
    current.name = "current";
    current.role = GraphTextureRole::TemporalWrite;
    description->textures = {previous, current};
    description->workBindings.push_back({"copy", recipe, {}, {}});
    auto &pass = description->passes.emplace_back();
    pass.name = "CopyHistory";
    pass.type = GraphPassType::Compute;
    auto &command = pass.commands.emplace_back();
    command.type = GraphCommandType::ComputeWork;
    command.workBinding = "copy";
    command.inputBindings = {{"source_tex", "previous"}, {"destination", "current"}};
    description->outputTexture = "current";
    CaptureGraphWorkTextureAccesses(*description);

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(host.device, {}, depthPrograms, &host);
    rhi::RenderViewContext view;
    view.width = 32;
    view.height = 20;
    assert(graph.Apply(description, view));
    const auto prepare = [&] {
        graph.PrepareWorkReads({}, {}, {});
        return graph.RetainWorkStorage();
    };
    const auto phase0 = prepare();
    graph.AcceptHistory();
    const auto phase1 = prepare();
    assert(phase0 && phase1 && phase0 != phase1);
    graph.AcceptHistory();
    assert(prepare() == phase0);
    graph.AcceptHistory();
    assert(prepare() == phase1);
    graph.InvalidateHistory();
    assert(prepare() == phase0);

    view.width = 37;
    assert(graph.Apply(description, view));
    const auto resized = prepare();
    assert(resized && resized != phase0 && resized != phase1);
}

static void CheckWorkTextureCopyCoverage(rhi::ComputeHost &host, rhi::ComputeWorkDispatch dispatch,
                                         vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence)
{
    // Dispatch over a separate image, copying only the write-only output.
    dispatch.textureDomain = "source_tex";
    auto recipe =
        std::make_shared<rhi::ComputeWorkRecipe>(host, std::vector<rhi::ComputeWorkSlot>{},
                                                 std::vector<rhi::ComputeWorkPort>{}, std::vector{std::move(dispatch)});
    RenderGraphDescription graph;
    GraphTextureDesc domain;
    domain.name = "domain";
    domain.width = 8;
    domain.height = 4;
    auto output = domain;
    output.name = "output";
    graph.textures = {domain, output};
    GraphBufferDesc packed;
    packed.name = "packed";
    packed.byteSize = 8 * 4 * 4;
    packed.usage = static_cast<uint32_t>(GraphBufferUsage::TransferDestination);
    graph.buffers.push_back(packed);
    graph.workBindings.push_back({"writer", std::move(recipe), {}, {}});
    graph.outputTexture = output.name;

    auto &clear = graph.passes.emplace_back();
    clear.name = "ClearDomain";
    clear.writeColors.emplace_back(0, domain.name);
    clear.clearColor = true;
    auto &work = graph.passes.emplace_back();
    work.name = "WriteOutput";
    work.type = GraphPassType::Compute;
    work.asyncCompute = true;
    work.commands.push_back({GraphCommandType::ComputeWork});
    work.commands.back().workBinding = "writer";
    work.commands.back().inputBindings = {{"source_tex", domain.name}, {"destination", output.name}};
    auto &copy = graph.passes.emplace_back();
    copy.name = "ReadPacked";
    copy.type = GraphPassType::Copy;
    copy.commands.push_back({GraphCommandType::CopyTextureToBuffer});
    copy.commands.back().sourceResource = output.name;
    copy.commands.back().destinationResource = packed.name;
    copy.commands.back().copyWidth = output.width;
    copy.commands.back().copyHeight = output.height;
    CaptureGraphWorkTextureAccesses(graph);

    assert(!ValidateRenderGraphDescription(graph, rhi::RenderViewContext{}));
    auto &writes = graph.passes[1].commands.front().completeTextureWrites;
    writes = {"source_tex"};
    assert(!ValidateRenderGraphDescription(graph, rhi::RenderViewContext{}));
    writes = {"destination"};
    assert(ValidateRenderGraphDescription(graph, rhi::RenderViewContext{}));
    ++graph.textures[0].width;
    assert(!ValidateRenderGraphDescription(graph, rhi::RenderViewContext{}));
    --graph.textures[0].width;

    auto &previousOutput = *graph.passes.insert(graph.passes.begin() + 1, GraphPassDesc{});
    previousOutput.name = "ClearOutput";
    previousOutput.writeColors.emplace_back(0, output.name);
    previousOutput.clearColor = true;
    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph runtime(host.device, {}, depthPrograms, &host);
    rhi::RenderViewContext view;
    view.width = 8;
    view.height = 4;
    const auto keepsPreviousOutput = [&] {
        assert(runtime.Apply(std::make_shared<RenderGraphDescription>(graph), view));
        const auto &order = runtime.ExecutionOrder();
        return std::find(order.begin(), order.end(), 1) != order.end();
    };
    assert(!keepsPreviousOutput());
    graph.passes[2].commands.front().completeTextureWrites.clear();
    assert(keepsPreviousOutput());

    // Record the Web Player's described graph on Vulkan. Two dispatches in
    // one authored pass communicate through a storage-written then sampled image.
    const auto filterCode = std::make_shared<ShaderTargetCode>(CompileSlangNativeModule({"filter", "filter.slang", R"(
        [vk::binding(0, 0)] Texture2D<float4> intermediate;
        [vk::binding(1, 0)] [format("rgba8")] WTexture2D<float4> filtered;
        [shader("compute")]
        [numthreads(8, 4, 1)]
        void filter(uint3 thread : SV_DispatchThreadID)
        {
            const float4 source = intermediate.Load(int3(thread.xy, 0));
            filtered.Store(thread.xy, float4(0.0, source.r, 0.0, source.a));
        }
    )"},
                                                                                        ShaderCodeTarget::SpirV));
    const auto &entry = filterCode->entries.front();
    const rhi::ShaderModuleDesc shader{rhi::ShaderSourceLanguage::SpirV, entry.code.data(), entry.code.size()};
    auto filterKernel =
        std::make_shared<rhi::ComputeKernel>(host, shader, entry.name, std::vector<rhi::ComputeBufferBinding>{}, 0,
                                             rhi::ComputeKernel::PipelineCreation::Immediate, filterCode);
    rhi::ComputeWorkDispatch filter;
    filter.kernel = std::move(filterKernel);
    filter.textureDomain = "filtered";
    auto &workBinding = graph.workBindings.front();
    auto stages = workBinding.recipe->GetDispatches();
    stages.push_back(std::move(filter));
    workBinding.recipe = std::make_shared<rhi::ComputeWorkRecipe>(
        host, std::vector<rhi::ComputeWorkSlot>{}, std::vector<rhi::ComputeWorkPort>{}, std::move(stages));

    graph.passes[0].clearColorR = 1.0f;
    graph.passes[0].clearColorA = 1.0f;
    auto &workCommand = graph.passes[2].commands.front();
    workCommand.inputBindings.emplace_back("intermediate", output.name);
    workCommand.inputBindings.emplace_back("filtered", "filtered");
    workCommand.completeTextureWrites = {"destination", "filtered"};
    graph.buffers[0].usage |= static_cast<uint32_t>(GraphBufferUsage::TransferSource);
    auto filtered = output;
    filtered.name = "filtered";
    graph.textures.push_back(filtered);
    graph.passes[3].commands.front().sourceResource = filtered.name;
    auto roundtrip = output;
    roundtrip.name = "roundtrip";
    graph.textures.push_back(roundtrip);
    auto &unpack = graph.passes.emplace_back();
    unpack.name = "UnpackOutput";
    unpack.type = GraphPassType::Copy;
    auto &unpackCommand = unpack.commands.emplace_back();
    unpackCommand.type = GraphCommandType::CopyBufferToTexture;
    unpackCommand.sourceResource = packed.name;
    unpackCommand.destinationResource = roundtrip.name;
    graph.outputTexture = roundtrip.name;
    CaptureGraphWorkTextureAccesses(graph);
    assert(runtime.Apply(std::make_shared<RenderGraphDescription>(graph), view));
    const auto &batches = runtime.SubmissionPlan().batches;
    assert(batches.size() == 3);
    assert(batches[0].queue == rhi::QueueRole::Graphics && batches[1].queue == rhi::QueueRole::Compute &&
           batches[2].queue == rhi::QueueRole::Graphics);
    assert(batches[1].workItems.size() == 2);
    assert(batches[1].waitsFor.size() == 1 && batches[1].waitsFor.front().sourceBatch == 0);
    assert(batches[2].waitsFor.size() == 1 && batches[2].waitsFor.front().sourceBatch == 1);
    runtime.PrepareWorkReads({}, {}, {});

    auto &device = context.GetRhiDevice();
    rhi::BufferDesc readbackDesc;
    readbackDesc.byteSize = packed.byteSize;
    readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
    readbackDesc.memory = rhi::BufferMemory::Readback;
    const auto readback = device.CreateBuffer(readbackDesc);
    assert(readback.IsValid());
    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    vk::VulkanCommandEncoderContext encoding;
    const auto encoder = device.MakeCommandEncoder(encoding, command);
    encoding.graphResourceTransitions = true;
    runtime.Record(encoder, {}, {}, nullptr, {});
    const auto image = runtime.Output()->GetTexture();
    const rhi::TextureBarrier imageBarrier{image, rhi::TextureAspect::Color, rhi::TextureLayout::ShaderReadOnly,
                                           rhi::TextureLayout::TransferSource};
    encoder.TransitionTextures(&imageBarrier, 1);
    encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
        assert(transfer.CopyTextureToBuffer(image, readback, {rhi::TextureAspect::Color, 0, 0, 8, 4}));
    });
    const rhi::BufferBarrier hostBarrier{readback,
                                         0,
                                         packed.byteSize,
                                         rhi::Access::TransferWrite,
                                         rhi::Access::HostRead,
                                         rhi::PipelineStage::Transfer,
                                         rhi::PipelineStage::Host};
    encoder.TransitionBuffers(&hostBarrier, 1);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    std::array<uint8_t, 8 * 4 * 4> pixels{};
    assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
    const std::array<uint8_t, 4> green{0, 255, 0, 255};
    for (size_t i = 0; i < pixels.size(); ++i)
        assert(pixels[i] == green[i % green.size()]);
    device.Release(readback);
    std::cout << "PASS described graph raster / compute / bidirectional texture-buffer transfer\n";
}

static void CheckCompiledViewportPublication(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence)
{
    auto &device = context.GetRhiDevice();
    rhi::RenderTextureDesc description;
    description.width = 16;
    description.height = 8;
    description.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    description.depthFormat = rhi::PixelFormat::Undefined;
    const rhi::RenderTexture target(device, "CompiledViewportOutput", description);
    const auto output = target.Acquire();
    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph full(device, {}, depthPrograms);
    RhiRenderGraph partial(device, {}, depthPrograms);
    auto makeGraph = [&](bool inset) {
        auto graph = std::make_shared<RenderGraphDescription>();
        auto &color = graph->textures.emplace_back();
        color.name = "Output";
        color.role = GraphTextureRole::Camera;
        color.samples = 0;
        auto &clear = graph->passes.emplace_back();
        clear.name = "Clear";
        clear.writeColors = {{0, color.name}};
        clear.clearColor = true;
        clear.clearColorR = inset ? 1.0f : 0.0f;
        clear.clearColorB = inset ? 0.0f : 1.0f;
        clear.clearColorA = 1.0f;
        graph->outputTexture = color.name;
        return graph;
    };
    rhi::RenderViewContext view;
    view.width = 16;
    view.height = 8;
    view.colorFormat = description.colorFormat;
    assert(full.Apply(makeGraph(false), view, {}, {}, output));
    view.width = 8;
    view.height = 4;
    assert(partial.Apply(makeGraph(true), view, {}, {}, output, {0.25f, 0.25f, 0.5f, 0.5f}));
    const auto &passes = partial.SubmissionPlan().batches.front().diagnosticName;
    assert(passes.find("__ViewportRestoreColor") < passes.find("Clear"));
    assert(passes.find("Clear") < passes.find("__ViewportPublishColor"));
    assert(passes.find("__ViewportPublishColor") < passes.find("__SceneOutputExport"));

    std::array<uint8_t, 16 * 8 * 4> pixels{};
    rhi::BufferDesc buffer;
    buffer.byteSize = pixels.size();
    buffer.usage = rhi::BufferUsageFlags::TransferDestination;
    buffer.memory = rhi::BufferMemory::Readback;
    const auto readback = device.CreateBuffer(buffer);
    assert(readback.IsValid());
    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    vk::VulkanCommandEncoderContext encoding;
    const auto encoder = device.MakeCommandEncoder(encoding, command);
    encoding.graphResourceTransitions = true;
    rhi::RenderTextureInitializations initializations;
    full.CollectRenderTextureInitializations(initializations);
    rhi::RecordRenderTextureInitializations(encoder, initializations);
    full.Record(encoder, {}, {}, nullptr, {});
    partial.Record(encoder, {}, {}, nullptr, {});
    const auto image = output->color->GetTexture();
    const rhi::TextureBarrier toCopy{image, rhi::TextureAspect::Color, rhi::TextureLayout::ShaderReadOnly,
                                     rhi::TextureLayout::TransferSource};
    encoder.TransitionTextures(&toCopy, 1);
    encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
        assert(transfer.CopyTextureToBuffer(image, readback, {rhi::TextureAspect::Color, 0, 0, 16, 8}));
    });
    const rhi::BufferBarrier toHost{readback,
                                    0,
                                    pixels.size(),
                                    rhi::Access::TransferWrite,
                                    rhi::Access::HostRead,
                                    rhi::PipelineStage::Transfer,
                                    rhi::PipelineStage::Host};
    encoder.TransitionBuffers(&toHost, 1);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    rhi::AcceptRenderTextureInitializations(initializations);
    assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
    for (uint32_t y = 0; y < 8; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            const bool inset = x >= 4 && x < 12 && y >= 2 && y < 6;
            const auto index = (y * 16 + x) * 4;
            assert(pixels[index] == (inset ? 255 : 0) && pixels[index + 1] == 0 &&
                   pixels[index + 2] == (inset ? 0 : 255) && pixels[index + 3] == 255);
        }
    }
    device.Release(readback);
}

static void CheckStorageTextureAliasing(vk::VkDeviceContext &context)
{
    for (bool preservePreviousContents : {false, true}) {
        infernux::RhiRenderGraph graphExecution;
        infernux::test::PreparedVulkanGraph graph{graphExecution};
        graph.Initialize(&context);
        std::array<vk::ResourceHandle, 2> images;
        for (size_t index = 0; index < images.size(); ++index) {
            graph.AddComputePass("First storage texture write", [&](vk::PassBuilder &builder) {
                const auto image =
                    graph.RegisterTransientTexture("Scratch" + std::to_string(index), 8, 4, VK_FORMAT_R8G8B8A8_UNORM);
                builder.SetQueueRole(rhi::QueueRole::Graphics);
                images[index] = builder.WriteStorageTexture(image, preservePreviousContents);
                builder.SetSideEffect();
                return [](vk::RenderContext &) {};
            });
        }
        assert(graph.Compile());
        assert(graph.GetTransientAllocationCount() == (preservePreviousContents ? 2 : 1));
        assert((graph.ResolveTextureView(images[0]) == graph.ResolveTextureView(images[1])) ==
               !preservePreviousContents);
    }
}

static void CheckGraphWorkTexturePublication(vk::VkDeviceContext &context, VkCommandBuffer recording, VkFence fence)
{
    auto &device = context.GetRhiDevice();
    rhi::TextureDesc parent;
    parent.width = 64;
    parent.height = 40;
    parent.mipLevels = 3;
    parent.format = rhi::PixelFormat::RGBA8UNorm;
    parent.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::Storage;
    parent.mutableFormat = true;
    const auto texture = device.CreateTexture(parent);
    assert(texture.IsValid());

    rhi::TextureViewDesc sampled;
    sampled.texture = texture;
    sampled.format = rhi::PixelFormat::RGBA8Srgb;
    sampled.baseMip = 2;
    sampled.usage = rhi::TextureUsageFlags::Sampled;
    const auto sampledView = device.CreateTextureView(sampled);
    assert(sampledView.IsValid());
    const auto owner = std::make_shared<rhi::TextureResource>(device, texture, sampledView, rhi::SamplerHandle{},
                                                              64u * 40u * 4u, sampled.format, sampled);

    rhi::TextureViewDesc storage;
    storage.texture = texture;
    storage.baseMip = 1;
    storage.usage = rhi::TextureUsageFlags::Storage;
    const auto storageView = device.CreateTextureView(storage);
    assert(storageView.IsValid());

    rhi::ComputeGraphReads reads;
    PublishGraphWorkTexture(reads, "sampled", device, sampled, sampledView, {}, owner);
    PublishGraphWorkTexture(reads, "storage", device, storage, storageView, {}, owner);
    const auto &input = reads.textures.at("sampled");
    assert(input.view == sampledView && input.owner == owner && input.format == rhi::PixelFormat::RGBA8Srgb);
    assert((input.extent == std::array<uint32_t, 3>{16, 10, 1}));
    assert(input.samples == rhi::SampleCount::One && input.usage == rhi::TextureUsageFlags::Sampled);
    const auto &output = reads.textures.at("storage");
    assert(output.view == storageView && output.format == rhi::PixelFormat::RGBA8UNorm &&
           output.usage == rhi::TextureUsageFlags::Storage);
    assert((output.extent == std::array<uint32_t, 3>{32, 20, 1}));

    const auto code = std::make_shared<ShaderTargetCode>(CompileSlangNativeModule({"view_usage", "view_usage.slang", R"(
        [vk::binding(0, 0)] Texture2D<float4> source_tex;
        [vk::binding(1, 0)] [format("rgba8")] WTexture2D<float4> destination;
        [shader("compute")]
        [numthreads(8, 4, 1)]
        void copyMip(uint3 thread : SV_DispatchThreadID)
        {
            destination.Store(thread.xy, source_tex.Load(int3(thread.xy / 2, 0)));
        }
    )"},
                                                                                  ShaderCodeTarget::SpirV));
    const auto &entry = code->entries.front();
    const rhi::ShaderModuleDesc shader{rhi::ShaderSourceLanguage::SpirV, entry.code.data(), entry.code.size()};
    vk::VulkanComputeQueue queue;
    rhi::ComputeHost host(device, queue);
    auto kernel =
        std::make_shared<rhi::ComputeKernel>(host, shader, entry.name, std::vector<rhi::ComputeBufferBinding>{}, 0,
                                             rhi::ComputeKernel::PipelineCreation::Immediate, code);
    rhi::ComputeWorkDispatch work;
    work.kernel = kernel;
    work.textureDomain = "destination";
    auto recipe = std::make_shared<rhi::ComputeWorkRecipe>(
        host, std::vector<rhi::ComputeWorkSlot>{}, std::vector<rhi::ComputeWorkPort>{}, std::vector{std::move(work)});
    RenderGraphDescription graph;
    graph.textures.resize(2);
    graph.textures[0].name = "sampled";
    graph.textures[1].name = "storage";
    auto &pass = graph.passes.emplace_back();
    pass.name = "CopyMip";
    pass.type = GraphPassType::Compute;
    auto &command = pass.commands.emplace_back();
    command.type = GraphCommandType::ComputeWork;
    command.workBinding = "copy";
    command.inputBindings = {{"source_tex", "sampled"}, {"destination", "storage"}};
    const GraphWorkSchedule live{{0}};
    {
        RenderGraphWorkStorage prepared;
        prepared.instances.emplace("copy", recipe->Instantiate());
        assert(BindRenderGraphWorkReads(graph, prepared, reads, live));
        const auto &dispatch = prepared.passInstances->at("CopyMip").current->GetDispatch(0);
        assert((dispatch.GetGroupCounts() == std::array<uint32_t, 3>{4, 5, 1}));
    }
    const auto requireRejected = [&](const char *name, const char *other, const char *message) {
        auto invalid = reads;
        invalid.textures.at(name) = invalid.textures.at(other);
        RenderGraphWorkStorage prepared;
        prepared.instances.emplace("copy", recipe->Instantiate());
        try {
            (void)BindRenderGraphWorkReads(graph, prepared, invalid, live);
            assert(false && "An incompatible texture view reached dispatch preparation");
        } catch (const std::invalid_argument &error) {
            assert(std::string_view(error.what()).find(message) != std::string_view::npos);
            assert(!prepared.passInstances);
        }
    };
    requireRejected("sampled", "storage", "CopyMip.source_tex' requires Sampled usage");
    requireRejected("storage", "sampled", "CopyMip.destination' requires Storage usage");
    CheckIndependentWorkHistorySides(device);
    CheckPortableBufferRebind(context);
    CheckWorkHistorySnapshots(host, recipe);
    CheckWorkTextureCopyCoverage(host, recipe->GetDispatches().front(), context, recording, fence);
    device.Release(storageView);
}

static void CheckDepthSamplingDeclaration(vk::VkDeviceContext &context)
{
    {
        rhi::RenderTextureRegistry registry;
        auto description = std::make_shared<rhi::RenderTextureDesc>();
        description->sizeMode = rhi::RenderTextureSizeMode::Relative;
        description->widthScale = description->heightScale = 0.5f;
        auto first = registry.Load(context.GetRhiDevice(), "shared-target", description, 1, 32, 24);
        auto second = registry.Load(context.GetRhiDevice(), "shared-target", description, 1, 32, 24);
        assert(first == second && first->Acquire()->width == 16 && first->Acquire()->height == 12);
        const auto previous = first->Acquire();
        registry.Resize(2, 128, 128);
        assert(first->Acquire() == previous);
        registry.Resize(1, 64, 48);
        assert(first->Acquire() != previous && first->Acquire()->width == 32 && previous->color->IsValid());
        auto replacement = std::make_shared<rhi::RenderTextureDesc>();
        replacement->width = 8;
        replacement->height = 4;
        assert(registry.Load(context.GetRhiDevice(), "shared-target", replacement, 1, 64, 48) == first);
        assert(first->Acquire()->width == 8 && first->Acquire()->height == 4);
        registry.Resize(1, 128, 128);
        assert(first->Acquire()->width == 8);
        first.reset();
        second.reset();
        assert(!registry.Find("shared-target"));
        assert(previous->color->IsValid());
    }
    for (const auto samples : {rhi::SampleCount::One, rhi::SampleCount::Four}) {
        for (const bool sampled : {false, true}) {
            rhi::RenderTextureDesc desc;
            desc.width = desc.height = 16;
            desc.depthFormat = rhi::PixelFormat::D32SFloat;
            desc.samples = samples;
            desc.sampledDepth = sampled;
            rhi::RenderTexture target(context.GetRhiDevice(), "depth-contract", desc);
            infernux::RhiRenderGraph graphExecution;
            infernux::test::PreparedVulkanGraph graph{graphExecution};
            graph.Initialize(&context);
            const auto attachments = graph.ImportRenderTexture("depth-contract", target.Acquire());
            graph.AddComputePass("depth-consumer", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(rhi::QueueRole::Graphics);
                builder.ReadSampledDepth(attachments.depth, rhi::PipelineStage::ComputeShader);
                builder.SetSideEffect();
                return [](vk::RenderContext &) {};
            });
            // Invalid authored usage must fail compilation, not throw from a native frame.
            assert(graph.Compile() == sampled);
        }
    }
}

static void CheckPersistentGraphContract(const std::shared_ptr<rhi::RenderTexture> &target)
{
    auto material = InxMaterial::CreateDefaultUnlit();
    material->SetTextureGuid("albedo_map", "white");
    const auto authored = material->Serialize();
    material->SetRenderTexture("albedo_map", target);
    assert(material->GetRenderTexture("albedo_map") == target);
    assert(material->Serialize() == authored); // Runtime owner never replaces the authored asset reference.
    auto clone = material->Clone();
    assert(clone->GetRenderTexture("albedo_map") == target);
    clone->ClearTexture("albedo_map");
    assert(!clone->GetRenderTexture("albedo_map") && material->GetRenderTexture("albedo_map") == target);
    material->SetTextureGuid("albedo_map", "white");
    assert(!material->GetRenderTexture("albedo_map"));
    material->SetRenderTexture("albedo_map", target);
    bool rejected = false;
    try {
        material->SetFloat("albedo_map", 1.0f);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected && material->GetRenderTexture("albedo_map") == target);
    assert(material->Serialize() == authored);
    material->ClearTexture("albedo_map");
    assert(!material->GetRenderTexture("albedo_map"));
    const auto generation = target->Acquire();
    RenderGraphDescription description;
    GraphTextureDesc texture;
    texture.name = "target";
    texture.BindRenderTexture(target, GraphTextureAttachment::Color);
    description.textures.push_back(texture);
    GraphPassDesc clear;
    clear.name = "clear";
    clear.writeColors.emplace_back(0, texture.name);
    clear.clearColor = true;
    if (generation->multisampleColor) {
        GraphTextureDesc resolve;
        resolve.name = "resolved";
        resolve.BindRenderTexture(target, GraphTextureAttachment::Resolve);
        description.textures.push_back(resolve);
        clear.resolveColor = resolve.name;
    }
    GraphTextureDesc depth;
    depth.name = "depth";
    depth.BindRenderTexture(target, GraphTextureAttachment::Depth);
    description.textures.push_back(depth);
    clear.writeDepth = depth.name;
    clear.clearDepth = true;
    description.passes.push_back(clear);
    description.outputTexture = generation->multisampleColor ? "resolved" : texture.name;
    assert(ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes[0].clearDepth = false;
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes[0].clearDepth = true;
    description.passes[0].clearColor = false;
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes[0].clearColor = true;
    description.passes[0].readTextures.push_back(texture.name);
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes[0].readTextures.clear();
    GraphPassDesc reader;
    reader.name = "reader";
    reader.readTextures.push_back(texture.name);
    description.passes.insert(description.passes.begin(), reader);
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes.erase(description.passes.begin());
    // An input-only import is resolved by the frame scheduler, not by a
    // fabricated local clear which would erase the producer camera's image.
    auto incoming = description;
    incoming.passes.clear();
    reader.readTextures = {incoming.outputTexture};
    incoming.passes.push_back(reader);
    assert(ValidateRenderGraphDescription(incoming, rhi::RenderViewContext{}));
    // Implicit material/UI reads obey the same local producer contract. An
    // MSAA consumer reads resolve, never the multisampled color attachment.
    const MaterialTextureRead implicitRead{"reader", target, generation};
    assert(!HasLocalGraphTextureProducer(incoming, implicitRead));
    auto local = description;
    GraphPassDesc implicitPass;
    implicitPass.name = "reader";
    local.passes.push_back(implicitPass);
    assert(HasLocalGraphTextureProducer(local, implicitRead));
    const auto rejectImplicit = [&](const RenderGraphDescription &candidate) {
        bool rejected = false;
        try {
            (void)HasLocalGraphTextureProducer(candidate, implicitRead);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    };
    std::swap(local.passes[0], local.passes[1]);
    rejectImplicit(local); // Cannot silently use previous-frame pixels.
    std::swap(local.passes[0], local.passes[1]);
    local.passes.back().writeColors.emplace_back(0, local.outputTexture);
    rejectImplicit(local); // Same sampled attachment read/write feedback.
    local.passes.back().writeColors.clear();
    auto rewritten = local.passes.front();
    rewritten.name = "rewrite";
    local.passes.push_back(rewritten);
    assert(HasLocalGraphTextureProducer(local, implicitRead));
    // Names are aliases, not independent resources.
    auto alias = local.textures[generation->multisampleColor ? 1 : 0];
    alias.name = "sample_alias";
    local.textures.push_back(alias);
    local.passes[1].writeColors.emplace_back(0, alias.name);
    rejectImplicit(local);
    if (!generation->multisampleColor) {
        // Single-sample resolve is another name for color, not a second image.
        local.textures.back().attachment = GraphTextureAttachment::Resolve;
        rejectImplicit(local);
        local.passes[1].writeColors.clear();
        local.passes[0].writeColors = {{0, alias.name}};
        local.passes.pop_back();
        assert(HasLocalGraphTextureProducer(local, implicitRead));
    }
    // A depth-only writer cannot supply sampled color from the same owner.
    local = incoming;
    auto depthOnly = clear;
    depthOnly.writeColors.clear();
    depthOnly.resolveColor.clear();
    local.passes.insert(local.passes.begin(), depthOnly);
    assert(!HasLocalGraphTextureProducer(local, implicitRead));
    // A transfer producer is a writer too: no clear is needed for a complete
    // copy, but reading the destination before the copy remains invalid.
    RenderGraphDescription copied;
    auto destination = description.textures[generation->multisampleColor ? 1 : 0];
    copied.textures.push_back(destination);
    auto source = destination;
    source.name = "copy_source";
    source.role = GraphTextureRole::Transient;
    source.renderTexture.reset();
    copied.textures.push_back(source);
    GraphPassDesc initialize;
    initialize.name = "initialize_source";
    initialize.writeColors.emplace_back(0, source.name);
    initialize.clearColor = true;
    copied.passes.push_back(initialize);
    GraphPassDesc copy;
    copy.name = "copy";
    copy.type = GraphPassType::Copy;
    copy.commands.push_back({GraphCommandType::CopyTexture});
    copy.commands[0].sourceResource = source.name;
    copy.commands[0].destinationResource = destination.name;
    copied.passes.push_back(copy);
    copied.outputTexture = destination.name;
    assert(ValidateRenderGraphDescription(copied, rhi::RenderViewContext{}));
    reader.readTextures = {destination.name};
    copied.passes.insert(copied.passes.begin(), reader);
    assert(!ValidateRenderGraphDescription(copied, rhi::RenderViewContext{}));
    description.textures[0].samples = texture.samples == 1 ? 4 : 1;
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.textures[0].samples = texture.samples;
    // Shader reads may consume resolved color; raw MSAA color/depth must not
    // be bound as a regular sampler2D. A depth attachment read is separate.
    reader.commands.push_back({GraphCommandType::DrawRenderers});
    reader.readTextures = {description.outputTexture};
    reader.commands[0].inputBindings = {{"color", description.outputTexture}};
    description.passes.push_back(reader);
    assert(ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes.back().readTextures = {"depth"};
    description.passes.back().commands[0].inputBindings = {{"depth", "depth"}};
    assert(ValidateRenderGraphDescription(description, rhi::RenderViewContext{}) ==
           (texture.samples == 1 && generation->description.sampledDepth));
    description.passes.back().commands[0].inputBindings.clear();
    assert(ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
    description.passes.pop_back();
    description.textures[0].renderTexture.reset();
    assert(!ValidateRenderGraphDescription(description, rhi::RenderViewContext{}));
}

static std::shared_ptr<const FullscreenProgram> CompileFullscreen(const std::string &fragment,
                                                                  const std::string &schema)
{
    const std::string vertex = R"slang(
struct Vertex { float4 position : SV_Position; };
[shader("vertex")]
Vertex vertex_main(uint id : SV_VulkanVertexID) {
    Vertex output;
    output.position = float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0.0, 1.0);
    return output;
}
)slang";
    auto compiled = SlangCompiler::Get().Compile({"fullscreen_test", "<test/fullscreen>", vertex + fragment}, {},
                                                 {ShaderCodeTarget::SpirV});
    std::vector<std::pair<std::string, std::string>> inputs;
    const auto author = nlohmann::json::parse(schema);
    for (const auto &input : author.at("inputs"))
        inputs.emplace_back(input.at("name").get<std::string>(), input.at("kind").get<std::string>());
    ApplyShaderAuthorResources(compiled, inputs);
    auto program = std::make_shared<FullscreenProgram>();
    program->code = std::make_shared<ShaderTargetCode>(std::move(compiled.targets.front()));
    program->SetSchema(schema);
    program->shaderId = "test/fullscreen";
    program->assetGuid = "test-fullscreen-guid";
    return program;
}

class FullscreenTestHost final : public FullscreenRendererHost
{
  public:
    FullscreenTestHost(vk::VulkanRhiDevice &device, std::shared_ptr<const FullscreenProgram> program)
        : device(device), program(std::move(program))
    {
    }
    std::shared_ptr<const FullscreenProgram> AcquireProgram(const std::string &) override
    {
        return program;
    }
    rhi::Device &GetRhiDevice() noexcept override
    {
        return device;
    }
    uint32_t GetFrameCount() const noexcept override
    {
        return 1;
    }
    uint32_t GetCurrentFrame() const noexcept override
    {
        return 0;
    }
    vk::VulkanRhiDevice &device;
    std::shared_ptr<const FullscreenProgram> program;
};

static void CheckAutomaticResolveVersions(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence)
{
    auto &device = context.GetRhiDevice();
    JobSystem::Initialize(2);
    struct StopWorkers
    {
        ~StopWorkers()
        {
            JobSystem::Shutdown();
        }
    } workers;

    const auto shader =
        CompileFullscreen(R"slang(
struct Image { Texture2D<float4> texture; SamplerState sampler; };
Image inx_author_resource_source;
[shader("fragment")]
float4 fragment_main(Vertex input) : SV_Target0 {
    return inx_author_resource_source.texture.Sample(inx_author_resource_source.sampler, float2(0.5, 0.5));
}
)slang",
                          R"({"domain":"fullscreen","inputs":[{"name":"source","kind":"Color2D"}],"parameters":[]})");
    auto description = std::make_shared<RenderGraphDescription>();
    description->textures = {{"camera", rhi::PixelFormat::RGBA8UNorm}, {"output", rhi::PixelFormat::RGBA8UNorm}};
    description->textures.front().role = GraphTextureRole::Camera;
    description->textures.front().samples = 0;
    description->outputTexture = "output";
    const auto clear = [&](const char *name, bool implicit) {
        auto &pass = description->passes.emplace_back();
        pass.name = name;
        pass.clearColor = true;
        if (!implicit)
            pass.writeColors = {{0, "camera"}};
    };
    const auto read = [&](const char *name) {
        auto &pass = description->passes.emplace_back();
        pass.name = name;
        pass.sideEffect = true;
        pass.writeColors = {{0, "output"}};
        pass.readTextures = {"camera"};
        auto &command = pass.commands.emplace_back();
        command.type = GraphCommandType::FullscreenQuad;
        command.fullscreenProgram = shader;
        command.shaderName = shader->shaderId;
        command.inputBindings = {{"source", "camera"}};
    };
    clear("WriteExplicit", false);
    read("ReadFirstVersion");
    read("ReadSameVersion");
    clear("WriteImplicit", true);
    read("ReadSecondVersion");

    SceneDepthResolveCache depthPrograms;
    RhiRenderGraph graph(device, std::make_shared<FullscreenTestHost>(device, shader), depthPrograms);
    rhi::RenderViewContext view;
    view.width = 32;
    view.height = 16;
    view.samples = rhi::SampleCount::Four;
    view.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    assert(graph.Apply(description, view));
    const auto &names = graph.SubmissionPlan().batches.front().diagnosticName;
    const auto first = names.find("ResolveColor");
    const auto second = names.find("ResolveColor", first + 1);
    assert(first != std::string::npos && second != std::string::npos);
    assert(names.find("ResolveColor", second + 1) == std::string::npos);
    assert(names.find("WriteExplicit") < first && first < names.find("WriteImplicit"));
    for (const std::string_view reader : {"ReadFirstVersion", "ReadSameVersion"})
        assert(first < names.find(reader) && names.find(reader) < second);
    assert(names.find("WriteImplicit") < second && second < names.find("ReadSecondVersion"));

    auto finalOutput = std::make_shared<RenderGraphDescription>(*description);
    finalOutput->outputTexture = "camera";
    finalOutput->passes.pop_back();
    assert(graph.Apply(finalOutput, view));
    const auto finalNames = graph.CompiledPassNames();
    assert(std::count(finalNames.begin(), finalNames.end(), "ResolveColor") == 1);
    const auto &program = graph.PreparedProgram();
    const auto *writer = program.FindRasterPass(program.FindPass("WriteImplicit"));
    assert(writer && writer->description.colors[0].resolve == graph.Output()->GetView());

    auto clearOnly = std::make_shared<RenderGraphDescription>();
    clearOnly->textures.push_back(description->textures.front());
    clearOnly->outputTexture = "camera";
    auto &red = clearOnly->passes.emplace_back();
    red.name = "ClearMsaa";
    red.clearColor = true;
    red.clearColorR = red.clearColorA = 1.0f;
    red.clearColorG = red.clearColorB = 0.0f;
    red.writeColors = {{0, "camera"}};
    assert(graph.Apply(clearOnly, view));
    const auto clearNames = graph.CompiledPassNames();
    assert(std::find(clearNames.begin(), clearNames.end(), "ResolveColor") == clearNames.end());

    constexpr uint64_t bytes = 32 * 16 * 4;
    const auto readback =
        device.CreateBuffer({bytes, rhi::BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback});
    assert(readback.IsValid() && vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    vk::VulkanCommandEncoderContext encoding;
    const auto encoder = device.MakeCommandEncoder(encoding, command);
    encoding.graphResourceTransitions = true;
    graph.Record(encoder, {}, {}, nullptr, {});
    const auto image = graph.Output()->GetTexture();
    const rhi::TextureBarrier toCopy{image, rhi::TextureAspect::Color, rhi::TextureLayout::ShaderReadOnly,
                                     rhi::TextureLayout::TransferSource};
    encoder.TransitionTextures(&toCopy, 1);
    encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
        assert(transfer.CopyTextureToBuffer(image, readback, {rhi::TextureAspect::Color, 0, 0, 32, 16}));
    });
    const rhi::BufferBarrier toHost{readback,
                                    0,
                                    bytes,
                                    rhi::Access::TransferWrite,
                                    rhi::Access::HostRead,
                                    rhi::PipelineStage::Transfer,
                                    rhi::PipelineStage::Host};
    encoder.TransitionBuffers(&toHost, 1);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS && vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    std::array<uint8_t, bytes> pixels{};
    assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
    for (size_t pixel = 0; pixel < pixels.size(); pixel += 4)
        assert(pixels[pixel] == 255 && pixels[pixel + 1] == 0 && pixels[pixel + 2] == 0 && pixels[pixel + 3] == 255);
    device.Release(readback);
}

static std::shared_ptr<const FullscreenProgram> CompileRasterState()
{
    return CompileFullscreen(
        R"slang(
struct Parameters { float4 color; float depth; };
ConstantBuffer<Parameters> inx_parameters;
struct Output { float4 color : SV_Target0; float depth : SV_Depth; };
[shader("fragment")]
Output fragment_main(Vertex input) {
    Output output;
    output.color = inx_parameters.color;
    output.depth = inx_parameters.depth;
    return output;
}
)slang",
        R"({"domain":"fullscreen","inputs":[],"parameters":[{"name":"color","kind":"vec4","default":[0,0,0,1]},{"name":"depth","kind":"float","default":0}]})");
}

static void CheckSharedFullscreenPipelines(vk::VkDeviceContext &context)
{
    JobSystem::Initialize(2);
    struct StopWorkers
    {
        ~StopWorkers()
        {
            JobSystem::Shutdown();
        }
    } workers;

    auto host = std::make_shared<FullscreenTestHost>(context.GetRhiDevice(), CompileRasterState());
    auto cache = std::make_shared<FullscreenPipelineCache>(host, 2);
    FullscreenPipelineKey first;
    first.shaderName = "shared-first";
    first.program = host->program;
    first.useDynamicRendering = true;
    rhi::GraphicsPipelineHandle initial;
    for (int scene = 0; scene < 60; ++scene) {
        FullscreenRenderer renderer;
        renderer.Initialize(host, cache);
        const auto pipeline = renderer.EnsurePipeline(first).pipeline;
        assert(pipeline.IsValid());
        if (scene == 0)
            initial = pipeline;
        assert(pipeline == initial);
    }
    auto second = first, third = first;
    second.shaderName = "shared-second";
    third.shaderName = "shared-third";
    assert(cache->EnsurePipeline(second).pipeline.IsValid());
    assert(cache->EnsurePipeline(first).pipeline == initial); // First is newest.
    assert(cache->EnsurePipeline(third).pipeline.IsValid());  // Retires second.
    assert(cache->EnsurePipeline(first).pipeline == initial);
    assert(cache->EnsurePipeline(second).pipeline.IsValid());
    cache->InvalidateShader(first.shaderName);
    assert(cache->EnsurePipeline(first).pipeline != initial);
    const auto replacement = cache->EnsurePipeline(first).pipeline;
    cache->InvalidateShader(first.program->assetGuid);
    assert(cache->EnsurePipeline(first).pipeline != replacement);

    cache->InvalidateShader(first.program->assetGuid);
    const auto active = cache->PreparePipeline(first);
    assert(cache->PreparePipeline(first) == active);
    assert(!active->Entry().pipeline.IsValid());
    const auto next = cache->PreparePipeline(second);
    const auto last = cache->PreparePipeline(third); // Evicts first's cache entry.
    const auto thirdHandle = cache->EnsurePipeline(third).pipeline;
    const auto secondHandle = cache->EnsurePipeline(second).pipeline;
    assert(thirdHandle.IsValid() && thirdHandle == last->Entry().pipeline);
    assert(secondHandle.IsValid() && secondHandle == next->Entry().pipeline);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!active->TryPublish() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    assert(active->Entry().pipeline.IsValid()); // The graph still owns its queued pipeline.
}

static void CheckFullscreenRasterState(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence,
                                       rhi::SubmissionSerial &epoch)
{
    auto &device = context.GetRhiDevice();
    const auto program = CompileRasterState();
    FullscreenRenderer renderer;
    renderer.Initialize(std::make_shared<FullscreenTestHost>(device, program));
    // Actual fragment-depth writes, disabled writes, rejected fragments and
    // straight-alpha blending on both depth formats and single/MSAA targets.
    for (auto depthFormat :
         {rhi::PixelFormat::D32SFloat, rhi::PixelFormat::D24UNormS8UInt, rhi::PixelFormat::D32SFloatS8UInt}) {
        for (auto samples : {rhi::SampleCount::One, rhi::SampleCount::Four}) {
            rhi::RenderTextureDesc desc;
            desc.width = 9;
            desc.height = 7;
            desc.colorFormat = rhi::PixelFormat::RGBA8UNorm;
            desc.depthFormat = depthFormat;
            desc.samples = samples;
            const auto &caps = device.GetCapabilities();
            const auto depthFeatures = rhi::FormatFeature::DepthStencilAttachment | rhi::FormatFeature::TransferSource |
                                       rhi::FormatFeature::TransferDestination;
            const bool supported = caps.CheckFormat(depthFormat, depthFeatures).IsSupported() &&
                                   caps.CheckSampleCount(depthFormat, samples).IsSupported();
            if (!supported) {
                // D24S8 is optional on Vulkan (including the CI SwiftShader
                // device). Verify explicit rejection, while D32 must exercise
                // the full raster/depth/blend contract at both sample counts.
                assert(depthFormat != rhi::PixelFormat::D32SFloat);
                bool rejected = false;
                try {
                    rhi::RenderTexture unsupported(device, "unsupported-depth", desc);
                } catch (const std::invalid_argument &) {
                    rejected = true;
                }
                assert(rejected);
                std::cout << "PASS unsupported depth format rejected before allocation\n";
                continue;
            }
            auto target = std::make_shared<rhi::RenderTexture>(device, "fullscreen-state", desc);
            infernux::RhiRenderGraph graphExecution;
            infernux::test::PreparedVulkanGraph graph{graphExecution};
            graph.Initialize(&context);
            const auto attachments = graph.ImportRenderTexture("fullscreen", target->Acquire());
            auto color = attachments.color;
            auto depth = attachments.depth;
            auto resolved = attachments.resolve;
            graph.AddPass("initialize", [&](vk::PassBuilder &builder) {
                color = builder.WriteColor(color);
                depth = builder.WriteDepth(depth);
                if (resolved.IsValid())
                    resolved = builder.WriteResolve(resolved);
                builder.SetClearColor(0, 0, 1, 1);
                builder.SetClearDepth(1, 0);
                builder.SetRenderArea(desc.width, desc.height);
                return [](vk::RenderContext &) {};
            });
            const auto snapshot =
                graph.RegisterTransientTexture("independent-depth-copy", desc.width, desc.height,
                                               rhi::ToVkFormat(depthFormat), rhi::ToVkSampleCount(samples), true);
            assert(snapshot.id != depth.id);
            graph.AddTransferPass("snapshot-before-overlays", [&](vk::PassBuilder &builder) {
                const auto sourceDepth = depth;
                builder.SetQueueRole(rhi::QueueRole::Graphics);
                builder.TransferRead(sourceDepth);
                const auto written = builder.TransferWrite(snapshot);
                builder.SetSideEffect();
                return [=](vk::RenderContext &render) {
                    render.GetTransferCommandEncoder().CopyTexture(
                        render.GetTextureHandle(sourceDepth), render.GetTextureHandle(written),
                        {rhi::TextureAspect::Depth, 0, 0, 0, 0, desc.width, desc.height, 1});
                };
            });
            const float coverage = samples == rhi::SampleCount::One ? .125f : .375f;
            const std::array<std::array<float, 5>, 6> values{{
                {1, 0, 0, .5f, .4f},            // Red over blue, depth becomes .4.
                {0, 1, 0, 1, .7f},              // Behind .4: reject, including alpha.
                {0, 1, 1, .5f, .2f},            // Cyan blends into the color attachment with depth writes disabled.
                {1, 1, 0, .5f, .3f},            // Passes .4; would fail if .2 were written.
                {0, 0, 0, coverage, .2f},       // Change one uniform while reusing this buffer slot.
                {.625f, .75f, .375f, .5f, .1f}, // RGB-only blend preserves fractional coverage.
            }};
            for (size_t i = 0; i < values.size(); ++i) {
                FullscreenPipelineKey key;
                key.program = program;
                key.shaderName = "Fullscreen state";
                key.useDynamicRendering = true;
                key.depthFormat = depthFormat;
                key.samples = samples;
                key.alphaBlend = i != 4;
                key.colorWriteMask = i == 4 ? 0x08 : i == 5 ? 0x07 : 0x0f;
                key.depth = {true, i != 2, i == 0 ? rhi::CompareFunction::Always : rhi::CompareFunction::Less};
                const auto pipeline = renderer.EnsurePipeline(key);
                assert(pipeline.pipeline.IsValid());
                assert(renderer.EnsurePipeline(key).pipeline == pipeline.pipeline);
                const auto parameters = FullscreenRenderer::PrepareParameters(
                    *program,
                    {
                        {"color", std::array<float, 4>{values[i][0], values[i][1], values[i][2], values[i][3]}},
                        {"depth", values[i][4]},
                    });
                graph.AddPass("overlay-" + std::to_string(i), [&](vk::PassBuilder &builder) {
                    color = builder.WriteColor(color);
                    depth = builder.WriteDepth(depth);
                    if (resolved.IsValid())
                        resolved = builder.WriteResolve(resolved);
                    builder.SetRenderArea(desc.width, desc.height);
                    return [&, pipeline, parameters](vk::RenderContext &render) {
                        renderer.DrawProgram(render.GetGraphicsCommandEncoder(), pipeline, nullptr, parameters);
                    };
                });
            }
            const auto source = resolved.IsValid() ? resolved : color;
            rhi::BufferDesc buffer;
            buffer.byteSize = desc.width * desc.height * 4;
            buffer.usage = rhi::BufferUsageFlags::TransferDestination;
            buffer.memory = rhi::BufferMemory::Readback;
            const auto output = device.CreateBuffer(buffer);
            assert(output.IsValid());
            graph.AddTransferPass("verify", [&](vk::PassBuilder &builder) {
                builder.TransferRead(source);
                builder.TransferWrite(builder.ImportBuffer("result", output, buffer.byteSize));
                builder.SetQueueRole(rhi::QueueRole::Graphics);
                builder.SetSideEffect();
                return [&](vk::RenderContext &render) {
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {desc.width, desc.height, 1};
                    vkCmdCopyImageToBuffer(render.GetCommandBuffer(), device.Resolve(render.GetTextureHandle(source)),
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(output), 1, &copy);
                };
            });
            assert(graph.Compile());
            // The previous submission completed before reusing the same
            // renderer frame slot and its parameter buffers.
            renderer.ResetPool();
            assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
            infernux::test::RecordPreparedGraph(graphExecution, graph, command);
            VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = device.Resolve(output);
            barrier.size = buffer.byteSize;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                                 &barrier, 0, nullptr);
            assert(vkEndCommandBuffer(command) == VK_SUCCESS);
            assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command;
            assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
            assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
            std::vector<uint8_t> result(buffer.byteSize);
            assert(device.ReadBuffer(output, 0, result.data(), result.size()));
            const std::array<float, 4> expected{.625f, .75f, .375f, coverage};
            for (size_t i = 0; i < result.size(); ++i)
                assert(std::abs(result[i] / 255.f - expected[i % 4]) < .008f);
            graph.Destroy();
            target.reset();
            device.Release(output);
            device.CollectResourceRetirements(epoch++);
            std::cout << "PASS fullscreen fragment-depth/write-disabled/blend/load depth=" << int(depthFormat)
                      << " samples=" << int(samples) << '\n';
        }
    }
    renderer.Destroy();
    device.CollectDescriptorRetirements(epoch);
    device.CollectResourceRetirements(epoch++);
}

static void CheckFullscreenSamples(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence,
                                   rhi::SubmissionSerial &epoch)
{
    if (!context.GetDeviceFeatures().sampleRateShading) {
        std::cout << "SKIP sample-frequency shader: device does not support sampleRateShading\n";
        return;
    }
    auto &device = context.GetRhiDevice();
    const auto writeProgram = CompileFullscreen(R"slang(
struct Output { float4 color : SV_Target0; float depth : SV_Depth; };
[shader("fragment")]
Output fragment_main(Vertex input, uint sample : SV_SampleIndex) {
    Output output;
    output.color = float4(sample < 2 ? 1.0 : 9.0, 0.0, 0.0, 1.0);
    output.depth = 0.2 + 0.15 * float(sample);
    return output;
}
)slang",
                                                R"({"domain":"fullscreen","inputs":[],"parameters":[]})");
    const auto readProgram = CompileFullscreen(
        R"slang(
struct Color { Texture2DMS<float4> texture; };
struct Depth { Texture2DMS<float> texture; };
Color inx_author_resource_owners;
Depth inx_author_resource_depths;
[shader("fragment")]
float4 fragment_main(Vertex input, uint sample : SV_SampleIndex) : SV_Target0 {
    int2 pixel = int2(input.position.xy);
    float owner = inx_author_resource_owners.texture.Load(pixel, sample).x;
    float depth = inx_author_resource_depths.texture.Load(pixel, sample);
    bool correct = abs(owner - (sample < 2 ? 1.0 : 9.0)) < 0.01 &&
                   abs(depth - (0.2 + 0.15 * float(sample))) < 0.001;
    return !correct ? float4(0,1,0,1) : owner == 1.0 ? float4(1,0,0,1) : float4(0,0,1,1);
}
)slang",
        R"({"domain":"fullscreen","inputs":[{"name":"owners","kind":"Color2DMS"},{"name":"depths","kind":"Depth2DMS"}],"parameters":[]})");
    assert(readProgram->code->resources.size() == 2);
    for (const auto &resource : readProgram->code->resources)
        assert(resource.binding.multisampled);
    const auto fragment = std::find_if(readProgram->code->entries.begin(), readProgram->code->entries.end(),
                                       [](const auto &entry) { return entry.stage == rhi::ShaderStage::Fragment; });
    assert(fragment != readProgram->code->entries.end() && fragment->sampleRateShading);
    FullscreenRenderer writer, reader;
    writer.Initialize(std::make_shared<FullscreenTestHost>(device, writeProgram));
    reader.Initialize(std::make_shared<FullscreenTestHost>(device, readProgram));

    rhi::RenderTextureDesc desc;
    desc.width = 9;
    desc.height = 7;
    desc.samples = rhi::SampleCount::Four;
    desc.colorFormat = rhi::PixelFormat::RGBA32SFloat;
    desc.depthFormat = rhi::PixelFormat::D32SFloat;
    desc.sampledDepth = true;
    auto owners = std::make_shared<rhi::RenderTexture>(device, "sample-identities", desc);
    auto copied = std::make_shared<rhi::RenderTexture>(device, "sample-region-copy", desc);
    TextureRegionRenderer colorCopy(device, LoadBuiltinTextureRegionProgram(desc.colorFormat, desc.samples),
                                    desc.colorFormat, desc.samples);
    TextureRegionRenderer depthCopy(device, LoadBuiltinTextureRegionProgram(desc.depthFormat, desc.samples),
                                    desc.depthFormat, desc.samples);
    desc.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    auto result = std::make_shared<rhi::RenderTexture>(device, "sample-colors", desc);
    infernux::RhiRenderGraph graphExecution;
    infernux::test::PreparedVulkanGraph graph{graphExecution};
    graph.Initialize(&context);
    const auto source = graph.ImportRenderTexture("owners", owners->Acquire());
    const auto copyTarget = graph.ImportRenderTexture("copied", copied->Acquire());
    auto copiedColor = copyTarget.color, copiedDepth = copyTarget.depth;
    const auto destination = graph.ImportRenderTexture("result", result->Acquire());
    auto color = source.color, depth = source.depth, resolved = destination.resolve;
    FullscreenPipelineKey key;
    key.shaderName = "sample-write";
    key.program = writeProgram;
    key.useDynamicRendering = true;
    key.samples = rhi::SampleCount::Four;
    key.colorFormats[0] = rhi::PixelFormat::RGBA32SFloat;
    key.depthFormat = desc.depthFormat;
    key.depth = {true, true, rhi::CompareFunction::Always};
    const auto writePipeline = writer.EnsurePipeline(key);
    assert(writePipeline.pipeline.IsValid());
    graph.AddPass("write-samples", [&](vk::PassBuilder &builder) {
        color = builder.WriteColor(color);
        depth = builder.WriteDepth(depth);
        builder.SetClearColor(0, 0, 0, 0);
        builder.SetClearDepth(1, 0);
        builder.SetRenderArea(desc.width, desc.height);
        return [&, writePipeline](vk::RenderContext &ctx) {
            writer.DrawProgram(ctx.GetGraphicsCommandEncoder(), writePipeline, nullptr, {});
        };
    });
    graph.AddPass("copy-color-samples", [&](vk::PassBuilder &builder) {
        builder.Read(color);
        builder.Read(color, rhi::PipelineStage::VertexShader);
        copiedColor = builder.WriteColor(copiedColor);
        builder.SetRenderArea(desc.width, desc.height);
        return [&](vk::RenderContext &ctx) {
            colorCopy.Record(ctx.GetGraphicsCommandEncoder(), owners->Acquire()->multisampleColor, 0, 0, 0, 0);
        };
    });
    graph.AddPass("copy-depth-samples", [&](vk::PassBuilder &builder) {
        builder.ReadSampledDepth(depth);
        copiedDepth = builder.WriteDepth(copiedDepth);
        builder.SetRenderArea(desc.width, desc.height);
        return [&](vk::RenderContext &ctx) {
            depthCopy.Record(ctx.GetGraphicsCommandEncoder(), owners->Acquire()->depth, 0, 0, 0, 0);
        };
    });
    color = copiedColor;
    depth = copiedDepth;
    key.shaderName = "sample-read";
    key.program = readProgram;
    key.colorFormats[0] = desc.colorFormat;
    key.depthFormat = rhi::PixelFormat::Undefined;
    key.depth = {};
    const auto readPipeline = reader.EnsurePipeline(key);
    assert(readPipeline.pipeline.IsValid());
    graph.AddPass("shade-samples", [&](vk::PassBuilder &builder) {
        builder.Read(color);
        builder.ReadSampledDepth(depth);
        builder.WriteColor(destination.color);
        resolved = builder.WriteResolve(resolved);
        builder.SetClearColor(0, 0, 0, 0);
        builder.SetRenderArea(desc.width, desc.height);
        return [&, readPipeline](vk::RenderContext &ctx) {
            const FullscreenResourceInput inputs[] = {
                {ctx.GetTextureView(color), rhi::PixelFormat::RGBA32SFloat, false},
                {ctx.GetTextureView(depth), rhi::PixelFormat::D32SFloat, true}};
            reader.DrawProgram(ctx.GetGraphicsCommandEncoder(), readPipeline, inputs, {});
        };
    });
    rhi::BufferDesc buffer;
    buffer.byteSize = desc.width * desc.height * 4;
    buffer.usage = rhi::BufferUsageFlags::TransferDestination;
    buffer.memory = rhi::BufferMemory::Readback;
    const auto output = device.CreateBuffer(buffer);
    graph.AddTransferPass("readback", [&](vk::PassBuilder &builder) {
        builder.TransferRead(resolved);
        builder.TransferWrite(builder.ImportBuffer("pixels", output, buffer.byteSize));
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.SetSideEffect();
        return [&](vk::RenderContext &ctx) {
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {desc.width, desc.height, 1};
            vkCmdCopyImageToBuffer(ctx.GetCommandBuffer(), device.Resolve(ctx.GetTextureHandle(resolved)),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(output), 1, &copy);
        };
    });
    assert(graph.Compile());
    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    infernux::test::RecordPreparedGraph(graphExecution, graph, command);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = device.Resolve(output);
    barrier.size = buffer.byteSize;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                         &barrier, 0, nullptr);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    std::vector<uint8_t> pixels(buffer.byteSize);
    assert(device.ReadBuffer(output, 0, pixels.data(), pixels.size()));
    const int expected[] = {128, 0, 128, 255};
    for (size_t i = 0; i < pixels.size(); ++i) {
        if (std::abs(int(pixels[i]) - expected[i % 4]) > 1)
            std::cerr << "Sample resolve mismatch byte=" << i << " actual=" << int(pixels[i])
                      << " expected=" << expected[i % 4] << " first RGBA=" << int(pixels[0]) << ',' << int(pixels[1])
                      << ',' << int(pixels[2]) << ',' << int(pixels[3]) << '\n';
        assert(std::abs(int(pixels[i]) - expected[i % 4]) <= 1);
    }
    graph.Destroy();
    owners.reset();
    result.reset();
    device.Release(output);
    reader.Destroy();
    writer.Destroy();
    device.CollectDescriptorRetirements(epoch);
    device.CollectResourceRetirements(epoch++);
    std::cout << "PASS per-sample owner/depth identity -> per-sample color -> 4x coverage resolve\n";
}

static void CheckFullscreenStorageRead(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence,
                                       rhi::SubmissionSerial &epoch)
{
    const auto program = CompileFullscreen(
        R"slang(
ByteAddressBuffer inx_author_resource_values;
[shader("fragment")]
float4 fragment_main(Vertex input) : SV_Target0 {
    return float4(float(inx_author_resource_values.Load(0)) / 255.0, 0.0, 0.0, 1.0);
}
)slang",
        R"({"domain":"fullscreen","inputs":[{"name":"values","kind":"Buffer","element":"uint"}],"parameters":[]})");
    assert(program->code->resources.size() == 1);
    assert(program->code->resources[0].binding.type == rhi::BindingType::StorageBuffer);
    assert(program->code->resources[0].binding.readOnlyStorage);
    auto &device = context.GetRhiDevice();
    rhi::BufferDesc sourceDesc;
    sourceDesc.byteSize = sizeof(uint32_t);
    sourceDesc.usage = rhi::BufferUsageFlags::Storage;
    sourceDesc.memory = rhi::BufferMemory::Upload;
    assert(sourceDesc.byteSize <= context.GetDeviceProperties().limits.maxStorageBufferRange);
    const auto source = device.CreateBuffer(sourceDesc);
    const uint32_t value = 128;
    assert(source.IsValid() && device.WriteBuffer(source, 0, &value, sizeof(value)));

    rhi::RenderTextureDesc imageDesc;
    imageDesc.width = imageDesc.height = 2;
    imageDesc.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    auto target = std::make_shared<rhi::RenderTexture>(device, "fullscreen-storage", imageDesc);
    rhi::BufferDesc readbackDesc;
    readbackDesc.byteSize = 16;
    readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
    readbackDesc.memory = rhi::BufferMemory::Readback;
    const auto readback = device.CreateBuffer(readbackDesc);
    assert(readback.IsValid());

    FullscreenRenderer renderer;
    renderer.Initialize(std::make_shared<FullscreenTestHost>(device, program));
    FullscreenPipelineKey key;
    key.shaderName = "storage-read";
    key.program = program;
    key.useDynamicRendering = true;
    key.colorFormats[0] = imageDesc.colorFormat;
    const auto pipeline = renderer.EnsurePipeline(key);
    assert(pipeline.pipeline.IsValid());

    infernux::RhiRenderGraph graphExecution;
    infernux::test::PreparedVulkanGraph graph{graphExecution};
    graph.Initialize(&context);
    auto color = graph.ImportRenderTexture("storage-result", target->Acquire()).color;
    graph.AddPass("storage-fragment", [&](vk::PassBuilder &builder) {
        const auto imported = builder.ImportBuffer("storage-source", source, sourceDesc.byteSize);
        builder.ReadStorageBuffer(imported, rhi::PipelineStage::FragmentShader);
        color = builder.WriteColor(color);
        builder.SetClearColor(0, 0, 0, 1);
        builder.SetRenderArea(2, 2);
        return [&, imported, pipeline](vk::RenderContext &render) {
            FullscreenResourceInput input{};
            input.buffer = render.GetBufferHandle(imported);
            input.byteSize = sourceDesc.byteSize;
            renderer.DrawProgram(render.GetGraphicsCommandEncoder(), pipeline, &input, {});
        };
    });
    graph.AddTransferPass("storage-readback", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.TransferRead(color);
        builder.TransferWrite(builder.ImportBuffer("storage-pixels", readback, readbackDesc.byteSize));
        builder.SetSideEffect();
        return [&](vk::RenderContext &render) {
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {2, 2, 1};
            vkCmdCopyImageToBuffer(render.GetCommandBuffer(), device.Resolve(render.GetTextureHandle(color)),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(readback), 1, &copy);
        };
    });
    assert(graph.Compile());
    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    infernux::test::RecordPreparedGraph(graphExecution, graph, command);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    std::array<uint8_t, 16> pixels{};
    assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (std::abs(int(pixels[i]) - 128) > 1 || pixels[i + 1] || pixels[i + 2] || pixels[i + 3] != 255)
            std::cerr << "Storage pixel=" << int(pixels[i]) << ',' << int(pixels[i + 1]) << ',' << int(pixels[i + 2])
                      << ',' << int(pixels[i + 3]) << '\n';
        assert(std::abs(int(pixels[i]) - 128) <= 1 && pixels[i + 1] == 0 && pixels[i + 2] == 0 && pixels[i + 3] == 255);
    }
    graph.Destroy();
    renderer.Destroy();
    target.reset();
    device.Release(readback);
    device.Release(source);
    device.CollectDescriptorRetirements(epoch);
    device.CollectResourceRetirements(epoch++);
    std::cout << "PASS fullscreen storage-buffer GPU read -> color output\n";
}

static void CheckFullscreenVolumeRead(vk::VkDeviceContext &context, VkCommandBuffer command, VkFence fence,
                                      rhi::SubmissionSerial &epoch)
{
    auto &device = context.GetRhiDevice();
    constexpr uint32_t width = 2;
    constexpr uint32_t height = 2;
    constexpr uint32_t depth = 2;
    std::array<uint8_t, width * height * depth * 4> texels{};
    for (uint32_t z = 0; z < depth; ++z) {
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const size_t offset = ((z * height + y) * width + x) * 4;
                texels[offset + 0] = z == 0 ? 255 : 0;
                texels[offset + 2] = z == 1 ? 255 : 0;
                texels[offset + 3] = 255;
            }
        }
    }
    rhi::TextureDesc volumeDesc;
    volumeDesc.dimension = rhi::TextureDimension::Texture3D;
    volumeDesc.width = width;
    volumeDesc.height = height;
    volumeDesc.depthOrLayers = depth;
    volumeDesc.format = rhi::PixelFormat::RGBA8UNorm;
    volumeDesc.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::TransferDestination;
    const auto volume = device.CreateTexture(volumeDesc);
    rhi::TextureViewDesc viewDesc;
    viewDesc.texture = volume;
    viewDesc.dimension = rhi::TextureViewDimension::Texture3D;
    const auto volumeView = device.CreateTextureView(viewDesc);
    rhi::BufferDesc uploadDesc;
    uploadDesc.byteSize = texels.size();
    uploadDesc.usage = rhi::BufferUsageFlags::TransferSource;
    uploadDesc.memory = rhi::BufferMemory::Upload;
    const auto upload = device.CreateBuffer(uploadDesc);
    assert(volume.IsValid() && volumeView.IsValid() && upload.IsValid());
    assert(device.WriteBuffer(upload, 0, texels.data(), texels.size()));

    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = device.Resolve(volume);
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {width, height, depth};
    vkCmdCopyBufferToImage(command, device.Resolve(upload), device.Resolve(volume),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &barrier);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);

    rhi::RenderTextureDesc targetDesc;
    targetDesc.width = width;
    targetDesc.height = height;
    targetDesc.colorFormat = rhi::PixelFormat::RGBA8UNorm;
    auto target = std::make_shared<rhi::RenderTexture>(device, "fullscreen-volume", targetDesc);
    rhi::BufferDesc readbackDesc;
    readbackDesc.byteSize = width * height * 4;
    readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
    readbackDesc.memory = rhi::BufferMemory::Readback;
    const auto readback = device.CreateBuffer(readbackDesc);
    assert(readback.IsValid());
    rhi::SamplerDesc samplerDesc;
    samplerDesc.minFilter = rhi::FilterMode::Nearest;
    samplerDesc.magFilter = rhi::FilterMode::Nearest;
    samplerDesc.mipFilter = rhi::FilterMode::Nearest;
    samplerDesc.addressU = samplerDesc.addressV = samplerDesc.addressW = rhi::AddressMode::ClampToEdge;
    const auto sampler = device.CreateSampler(samplerDesc);
    assert(sampler.IsValid());
    const auto program =
        CompileFullscreen(R"slang(
struct Image { Texture3D<float4> texture; SamplerState sampler; };
Image inx_author_resource_volume;
[shader("fragment")]
float4 fragment_main(Vertex input) : SV_Target0 {
    float z = input.position.x < 1.0 ? 0.25 : 0.75;
    return inx_author_resource_volume.texture.Sample(inx_author_resource_volume.sampler, float3(0.25, 0.25, z));
}
)slang",
                          R"({"domain":"fullscreen","inputs":[{"name":"volume","kind":"Color3D"}],"parameters":[]})");
    FullscreenRenderer renderer;
    renderer.Initialize(std::make_shared<FullscreenTestHost>(device, program));
    FullscreenPipelineKey key;
    key.shaderName = "volume-read";
    key.program = renderer.AcquireProgram(key.shaderName);
    key.useDynamicRendering = true;
    key.colorFormats[0] = targetDesc.colorFormat;
    const auto pipeline = renderer.EnsurePipeline(key);
    assert(pipeline.pipeline.IsValid());

    infernux::RhiRenderGraph graphExecution;
    infernux::test::PreparedVulkanGraph graph{graphExecution};
    graph.Initialize(&context);
    const auto input = graph.ImportTexture("volume", volume, volumeView, VK_FORMAT_R8G8B8A8_UNORM, width, height,
                                           VK_SAMPLE_COUNT_1_BIT, depth, true);
    assert(input.IsValid());
    graph.SetResourceInitialState(input, rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                  rhi::PipelineStage::FragmentShader);
    auto color = graph.ImportRenderTexture("volume-result", target->Acquire()).color;
    graph.AddPass("sample-volume", [&](vk::PassBuilder &builder) {
        builder.Read(input, rhi::PipelineStage::FragmentShader);
        color = builder.WriteColor(color);
        builder.SetClearColor(0, 0, 0, 1);
        builder.SetRenderArea(width, height);
        return [&, pipeline](vk::RenderContext &render) {
            FullscreenResourceInput resource{};
            resource.view = render.GetTextureView(input);
            resource.format = rhi::PixelFormat::RGBA8UNorm;
            resource.sampler = sampler;
            renderer.DrawProgram(render.GetGraphicsCommandEncoder(), pipeline, &resource, {});
        };
    });
    graph.AddTransferPass("volume-readback", [&](vk::PassBuilder &builder) {
        builder.TransferRead(color);
        builder.TransferWrite(builder.ImportBuffer("volume-pixels", readback, readbackDesc.byteSize));
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.SetSideEffect();
        return [&](vk::RenderContext &render) {
            VkBufferImageCopy resultCopy{};
            resultCopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            resultCopy.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(render.GetCommandBuffer(), device.Resolve(render.GetTextureHandle(color)),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(readback), 1, &resultCopy);
        };
    });
    assert(graph.Compile());
    assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
    assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
    infernux::test::RecordPreparedGraph(graphExecution, graph, command);
    VkBufferMemoryBarrier readbackBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readbackBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readbackBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readbackBarrier.srcQueueFamilyIndex = readbackBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readbackBarrier.buffer = device.Resolve(readback);
    readbackBarrier.size = readbackDesc.byteSize;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                         &readbackBarrier, 0, nullptr);
    assert(vkEndCommandBuffer(command) == VK_SUCCESS);
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    std::array<uint8_t, width * height * 4> pixels{};
    assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t offset = (y * width + x) * 4;
            const std::array<uint8_t, 4> expected =
                x == 0 ? std::array<uint8_t, 4>{255, 0, 0, 255} : std::array<uint8_t, 4>{0, 0, 255, 255};
            if (!std::equal(expected.begin(), expected.end(), pixels.begin() + offset))
                std::cerr << "Volume pixel (" << x << ',' << y << ")=" << int(pixels[offset]) << ','
                          << int(pixels[offset + 1]) << ',' << int(pixels[offset + 2]) << ',' << int(pixels[offset + 3])
                          << '\n';
            assert(std::equal(expected.begin(), expected.end(), pixels.begin() + offset));
        }
    }
    graph.Destroy();
    renderer.Destroy();
    target.reset();
    device.Release(sampler);
    device.Release(readback);
    device.Release(upload);
    device.Release(volumeView);
    device.Release(volume);
    device.CollectDescriptorRetirements(epoch);
    device.CollectResourceRetirements(epoch++);
    std::cout << "PASS imported Texture3D -> Slang fullscreen program -> two depth slices -> GPU readback\n";
}

static int RunTests(int argc, char **argv)
{
    const bool sampleRegionsOnly = argc == 2 && std::string_view(argv[1]) == "--sample-regions";
    assert(argc == 2);

    assert(SDL_Init(SDL_INIT_VIDEO));
    auto *window = SDL_CreateWindow("RenderTexture GPU regression", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    assert(window);
    vk::VkDeviceContext context;
    vk::DeviceConfig config;
    config.appName = "RenderTexture GPU regression";
    config.enableValidationLayers = true;
    assert(context.Initialize(window, config));
    auto &device = context.GetRhiDevice();
    rhi::SubmissionSerial epoch = 1;
    device.UseSubmissionSerials([&] { return epoch; });

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.queueFamilyIndex = context.GetQueueIndices().graphicsFamily.value();
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    assert(vkCreateCommandPool(context.GetDevice(), &poolInfo, nullptr, &pool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer command = VK_NULL_HANDLE;
    assert(vkAllocateCommandBuffers(context.GetDevice(), &allocate, &command) == VK_SUCCESS);
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    assert(vkCreateFence(context.GetDevice(), &fenceInfo, nullptr, &fence) == VK_SUCCESS);

    const auto finish = [&] {
        device.CollectDescriptorRetirements(epoch);
        device.CollectResourceRetirements(epoch);
        vkDestroyFence(context.GetDevice(), fence, nullptr);
        vkDestroyCommandPool(context.GetDevice(), pool, nullptr);
        context.Destroy();
        SDL_DestroyWindow(window);
        SDL_Quit();
    };
    if (sampleRegionsOnly) {
        CheckFullscreenSamples(context, command, fence, epoch);
        finish();
        return 0;
    }

    CheckViewportCopyAfterMove(device);
    CheckSceneWorkLiveness(device);
    CheckCompiledViewportPublication(context, command, fence);
    CheckPersistentImportsFollowPublishedGeneration(device);
    CheckFrameBufferGroupBarriers(device);
    CheckParticleAccessGates(device);
    CheckAutomaticResolveVersions(context, command, fence);

    const auto code = infernux::test::FixtureSpirv(argv[1]);
    const auto shader = device.CreateShaderModule(rhi::ShaderModuleDesc::FromSpirV(code.data(), code.size()));
    rhi::BindingLayoutDesc layoutDesc;
    layoutDesc.entries[0] = {0, rhi::BindingType::CombinedTextureSampler, rhi::ShaderStage::Compute, 1};
    layoutDesc.entries[1] = {1, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute, 1};
    layoutDesc.entryCount = 2;
    const auto layout = device.CreateBindingLayout(layoutDesc);
    rhi::ComputePipelineDesc pipelineDesc;
    pipelineDesc.computeShader = shader;
    pipelineDesc.bindingLayouts[0] = layout;
    pipelineDesc.bindingLayoutCount = 1;
    const auto pipeline = device.CreateComputePipeline(pipelineDesc);
    assert(shader.IsValid() && layout.IsValid() && pipeline.IsValid());

    CheckDepthSamplingDeclaration(context);
    CheckGraphWorkTexturePublication(context, command, fence);
    CheckStorageTextureAliasing(context);
    CheckSharedFullscreenPipelines(context);
    CheckFullscreenRasterState(context, command, fence, epoch);
    CheckFullscreenSamples(context, command, fence, epoch);
    CheckFullscreenStorageRead(context, command, fence, epoch);
    CheckFullscreenVolumeRead(context, command, fence, epoch);

    // Alternate independent targets and formats. Each recorded generation must
    // remain usable after resize and after both the target and graph are gone.
    for (int caseIndex = 0; caseIndex != 6; ++caseIndex) {
        const bool msaa = (caseIndex % 2) != 0;
        rhi::RenderTextureDesc desc;
        desc.width = 17 + caseIndex * 3;
        desc.height = 11 + caseIndex * 2;
        desc.colorFormat = msaa ? rhi::PixelFormat::RGBA16SFloat : rhi::PixelFormat::RGBA8UNorm;
        desc.depthFormat = rhi::PixelFormat::D32SFloat;
        desc.sampledDepth = true;
        desc.samples = msaa ? rhi::SampleCount::Four : rhi::SampleCount::One;
        auto target = std::make_shared<rhi::RenderTexture>(device, "monitor-" + std::to_string(caseIndex), desc);
        CheckPersistentGraphContract(target);
        auto generation = target->Acquire();
        const auto width = generation->width;
        const auto height = generation->height;
        const auto oldImage = generation->color->GetTexture();
        std::weak_ptr<const rhi::RenderTextureGeneration> weakGeneration = generation;
        const float expected[4] = {msaa ? 2.0f : 1.0f, 0.0f, (caseIndex % 3) == 0 ? 1.0f : 0.0f, 1.0f};
        const float beforeRewrite[4] = {0.125f, 0.5f, 0.75f, 1.0f};
        const uint64_t outputBytes = uint64_t(width) * height * 4 * sizeof(float);
        rhi::BufferDesc outputDesc;
        outputDesc.byteSize = outputBytes;
        outputDesc.usage = rhi::BufferUsageFlags::Storage;
        outputDesc.memory = rhi::BufferMemory::Readback;
        const auto output = device.CreateBuffer(outputDesc);
        const auto beforeOutput = device.CreateBuffer(outputDesc);
        assert(output.IsValid() && beforeOutput.IsValid());
        rhi::BindGroupDesc groupDesc;
        groupDesc.layout = layout;
        groupDesc.textures[0] = {0, rhi::BindingType::CombinedTextureSampler, generation->color->GetView(),
                                 generation->color->GetSampler()};
        groupDesc.textureCount = 1;
        groupDesc.buffers[0] = {1, rhi::BindingType::StorageBuffer, output, 0, outputBytes};
        groupDesc.bufferCount = 1;
        const auto group = device.CreateBindGroup(groupDesc);
        groupDesc.buffers[0].buffer = beforeOutput;
        const auto beforeGroup = device.CreateBindGroup(groupDesc);
        assert(group.IsValid() && beforeGroup.IsValid());

        infernux::RhiRenderGraph graphExecution;
        infernux::test::PreparedVulkanGraph graph{graphExecution};
        graph.Initialize(&context);
        auto attachments = graph.ImportRenderTexture("monitor", generation);
        assert(graph.ResolveRhiTexture(attachments.color) == generation->ColorAttachment().GetTexture());
        assert(graph.ResolveRhiTextureView(attachments.depth) == generation->depth->GetView());
        if (msaa)
            assert(graph.ResolveRhiTexture(attachments.resolve) == oldImage);
        graph.AddPass("clear-monitor", [&](vk::PassBuilder &builder) {
            attachments.color = builder.WriteColor(attachments.color);
            attachments.depth = builder.WriteDepth(attachments.depth);
            if (msaa)
                attachments.resolve = builder.WriteResolve(attachments.resolve);
            builder.SetRenderArea(width, height);
            builder.SetClearColor(beforeRewrite[0], beforeRewrite[1], beforeRewrite[2], beforeRewrite[3]);
            builder.SetClearDepth(0.25f);
            return [](vk::RenderContext &) {};
        });
        const auto resourceCount = graph.GetResourceCount();
        const auto consumer = graph.ImportRenderTexture("another-consumer", generation);
        assert(graph.GetResourceCount() == resourceCount);
        assert(consumer.color == attachments.color && consumer.depth == attachments.depth);
        assert(consumer.resolve == attachments.resolve);
        graph.AddPass("sample-before-rewrite", [&](vk::PassBuilder &builder) {
            builder.Read(msaa ? consumer.resolve : consumer.color, rhi::PipelineStage::ComputeShader);
            builder.WriteStorageBuffer(builder.ImportBuffer("before-readback", beforeOutput, outputBytes));
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            builder.SetSideEffect();
            return [=](vk::RenderContext &render) {
                auto &encoder = render.GetComputeCommandEncoder();
                encoder.BindPipeline(pipeline);
                encoder.BindGroup(pipeline, 0, beforeGroup);
                encoder.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            };
        });
        graph.AddPass("rewrite-monitor", [&](vk::PassBuilder &builder) {
            attachments.color = builder.WriteColor(attachments.color);
            if (msaa)
                attachments.resolve = builder.WriteResolve(attachments.resolve);
            builder.SetRenderArea(width, height);
            builder.SetClearColor(expected[0], expected[1], expected[2], expected[3]);
            return [](vk::RenderContext &) {};
        });
        // One physical image, two logical versions: earlier readers must finish
        // before the overwrite, and later imports must acquire its new version.
        const auto latest = graph.ImportRenderTexture("after-rewrite", generation);
        assert(graph.GetResourceCount() == resourceCount + 1); // Only the readback buffer was added.
        assert(latest.color == attachments.color && latest.color != consumer.color);
        assert(latest.resolve == attachments.resolve);
        const auto sample = msaa ? latest.resolve : latest.color;
        graph.AddPass("export-monitor", [&](vk::PassBuilder &builder) {
            builder.Read(sample, rhi::PipelineStage::ComputeShader);
            builder.SetSideEffect();
            return [](vk::RenderContext &) {};
        });
        infernux::RhiRenderGraph overlayGraphExecution;
        infernux::test::PreparedVulkanGraph overlayGraph{overlayGraphExecution};
        overlayGraph.Initialize(&context);
        auto overlay = overlayGraph.ImportRenderTexture("shared-output", generation);
        overlayGraph.AddPass("preserve-output", [&](vk::PassBuilder &builder) {
            overlay.color = builder.WriteColor(overlay.color);
            if (msaa)
                overlay.resolve = builder.WriteResolve(overlay.resolve);
            builder.SetRenderArea(width, height);
            // No clear: rebinding a second writer must preserve the first.
            return [](vk::RenderContext &) {};
        });
        overlayGraph.AddPass("export-preserved", [&](vk::PassBuilder &builder) {
            builder.Read(msaa ? overlay.resolve : overlay.color, rhi::PipelineStage::ComputeShader);
            builder.SetSideEffect();
            return [](vk::RenderContext &) {};
        });
        // Consume this execution's image in a different graph, without a
        // readback, intermediate color copy, or previous-frame substitution.
        infernux::RhiRenderGraph readerGraphExecution;
        infernux::test::PreparedVulkanGraph readerGraph{readerGraphExecution};
        readerGraph.Initialize(&context);
        const auto imported = readerGraph.ImportRenderTexture("camera-output", generation);
        const auto incoming = msaa ? imported.resolve : imported.color;
        readerGraph.SetResourceInitialState(incoming, rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                            rhi::PipelineStage::ComputeShader);
        readerGraph.AddPass("sample-monitor", [&](vk::PassBuilder &builder) {
            builder.Read(incoming, rhi::PipelineStage::ComputeShader);
            builder.WriteStorageBuffer(builder.ImportBuffer("sample-readback", output, outputBytes));
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            builder.SetSideEffect();
            return [=](vk::RenderContext &render) {
                auto &encoder = render.GetComputeCommandEncoder();
                encoder.BindPipeline(pipeline);
                encoder.BindGroup(pipeline, 0, group);
                encoder.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            };
        });
        assert(graph.Compile());
        assert(overlayGraph.Compile());
        assert(readerGraph.Compile());
        const auto signature = graph.CompiledGraph().PassRenderingContract("clear-monitor").attachments;
        assert(signature.samples == desc.samples && signature.depthFormat == desc.depthFormat);
        assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
        rhi::RenderTextureInitializations images;
        graph.CollectPersistentImageInitializations(images);
        readerGraph.CollectPersistentImageInitializations(images);
        assert(images.size() == 1 && images.front() == generation);
        images.clear();
        infernux::test::RecordPreparedGraph(graphExecution, graph, command);
        assert(generation->graphLayoutsInitialized);
        overlayGraph.CollectPersistentImageInitializations(images);
        readerGraph.CollectPersistentImageInitializations(images);
        assert(images.empty());
        infernux::test::RecordPreparedGraph(overlayGraphExecution, overlayGraph, command);
        infernux::test::RecordPreparedGraph(readerGraphExecution, readerGraph, command);
        VkBufferMemoryBarrier hostBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        hostBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarrier.buffer = device.Resolve(output);
        hostBarrier.size = outputBytes;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                             1, &hostBarrier, 0, nullptr);
        hostBarrier.buffer = device.Resolve(beforeOutput);
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                             1, &hostBarrier, 0, nullptr);
        assert(vkEndCommandBuffer(command) == VK_SUCCESS);

        desc.width += 5;
        assert(target->Reconfigure(desc));
        assert(!target->Acquire()->graphLayoutsInitialized);
        assert(target->Acquire()->color->GetTexture() != oldImage);
        generation.reset();
        target.reset();
        assert(!weakGeneration.expired()); // Graph still owns the recorded allocation.
        graph.Destroy();
        overlayGraph.Destroy();
        assert(!weakGeneration.expired());
        assert(device.Resolve(oldImage) != VK_NULL_HANDLE);
        readerGraph.Destroy();
        assert(weakGeneration.expired());
        assert(device.Resolve(oldImage) == VK_NULL_HANDLE); // Handle retired, allocation not freed yet.
        device.Release(group);
        device.Release(beforeGroup);
        assert(device.CollectResourceRetirements(epoch - 1) == 0);
        assert(device.CollectDescriptorRetirements(epoch - 1) == 0);

        assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
        assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
        std::vector<float> pixels(width * height * 4);
        assert(device.ReadBuffer(output, 0, pixels.data(), outputBytes));
        for (size_t i = 0; i < pixels.size(); ++i)
            assert(std::abs(pixels[i] - expected[i % 4]) < 0.002f);
        assert(device.ReadBuffer(beforeOutput, 0, pixels.data(), outputBytes));
        for (size_t i = 0; i < pixels.size(); ++i)
            assert(std::abs(pixels[i] - beforeRewrite[i % 4]) < 0.002f);
        device.Release(output);
        device.Release(beforeOutput);
        device.CollectDescriptorRetirements(epoch);
        assert(device.CollectResourceRetirements(epoch) > 0);
        ++epoch;
        std::cout << "PASS RT " << width << 'x' << height << (msaa ? " HDR MSAA4" : " UNORM")
                  << " initialize/clear/resolve/read-rewrite-read/shared-load/readback/retirement\n";
    }
    {
        rhi::RenderTextureDesc desc;
        desc.width = 3;
        desc.height = 2;
        std::array<std::shared_ptr<rhi::RenderTexture>, 2> histories;
        for (auto &history : histories)
            history = std::make_shared<rhi::RenderTexture>(device, "ping-pong", desc);
        rhi::BufferDesc readbackDesc;
        readbackDesc.byteSize = 48; // Two RGBA8 3x2 images.
        readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
        readbackDesc.memory = rhi::BufferMemory::Readback;
        const auto output = device.CreateBuffer(readbackDesc);
        assert(output.IsValid());
        infernux::RhiRenderGraph graphExecution;
        infernux::test::PreparedVulkanGraph graph{graphExecution};
        graph.Initialize(&context);
        const auto readSlot = graph.ImportRenderTexture("read", histories[0]->Acquire()).color;
        const auto writeSlot = graph.ImportRenderTexture("write", histories[1]->Acquire()).color;
        vk::ResourceHandle initialized, written;
        bool reset = true;
        graph.AddTransferPass("initialize-history", [&](vk::PassBuilder &builder) {
            initialized = builder.TransferWrite(readSlot);
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            return [&](vk::RenderContext &render) {
                if (!reset)
                    return;
                const VkClearColorValue zero{};
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(render.GetCommandBuffer(), device.Resolve(render.GetTextureHandle(readSlot)),
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            };
        });
        graph.AddPass("write-history", [&](vk::PassBuilder &builder) {
            written = builder.WriteColor(writeSlot);
            builder.SetClearColor(1, 0, 0, 1);
            builder.SetRenderArea(3, 2);
            return [](vk::RenderContext &) {};
        });
        graph.AddTransferPass("read-history-pair", [&](vk::PassBuilder &builder) {
            builder.TransferRead(initialized);
            builder.TransferRead(written);
            builder.TransferWrite(builder.ImportBuffer("readback", output, 48));
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            builder.SetSideEffect();
            return [&](vk::RenderContext &render) {
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {3, 2, 1};
                for (const auto source : {initialized, written}) {
                    vkCmdCopyImageToBuffer(render.GetCommandBuffer(), device.Resolve(render.GetTextureHandle(source)),
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(output), 1, &copy);
                    copy.bufferOffset += 24;
                }
            };
        });
        graph.AddPass("export-history-pair", [&](vk::PassBuilder &builder) {
            builder.Read(initialized);
            builder.Read(written);
            builder.SetSideEffect();
            return [](vk::RenderContext &) {};
        });
        assert(graph.Compile());
        std::array<uint8_t, 4> previous{};
        for (uint32_t frame = 0; frame != 8; ++frame) {
            reset = frame == 0 || frame == 4;
            if (reset)
                previous = {};
            graph.UpdateImportedRenderTextureColor(readSlot, histories[frame % 2]->Acquire());
            graph.UpdateImportedRenderTextureColor(writeSlot, histories[(frame % 2) ^ 1]->Acquire());
            assert(graph.ResolveRhiTexture(readSlot) == histories[frame % 2]->Acquire()->color->GetTexture());
            assert(graph.ResolveRhiTexture(writeSlot) == histories[(frame % 2) ^ 1]->Acquire()->color->GetTexture());
            const std::array<uint8_t, 4> current{uint8_t(frame % 2 ? 255 : 0), uint8_t(frame % 3 ? 255 : 0), 255, 255};
            graph.UpdatePassClearColor("write-history", current[0] / 255.f, current[1] / 255.f, 1, 1);
            assert(vkResetCommandBuffer(command, 0) == VK_SUCCESS);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            assert(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS);
            infernux::test::RecordPreparedGraph(graphExecution, graph, command);
            VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = device.Resolve(output);
            barrier.size = 48;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                                 &barrier, 0, nullptr);
            assert(vkEndCommandBuffer(command) == VK_SUCCESS);
            assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command;
            assert(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, fence) == VK_SUCCESS);
            assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
            std::array<uint8_t, 48> pixels{};
            assert(device.ReadBuffer(output, 0, pixels.data(), pixels.size()));
            std::cerr << "history frame " << frame << " read=" << int(pixels[0]) << ',' << int(pixels[1]) << ','
                      << int(pixels[2]) << ',' << int(pixels[3]) << " write=" << int(pixels[24]) << ','
                      << int(pixels[25]) << ',' << int(pixels[26]) << ',' << int(pixels[27]) << '\n';
            for (size_t i = 0; i < 24; ++i) {
                assert(pixels[i] == previous[i % 4]);
                assert(pixels[i + 24] == current[i % 4]);
            }
            previous = current;
            device.CollectResourceRetirements(epoch++);
        }
        graph.Destroy();
        device.Release(output);
        std::cout << "PASS history raster-write/copy-read/rebind/zero-reset across 8 executions\n";
    }
    device.Release(pipeline);
    device.Release(layout);
    device.Release(shader);
    finish();
    return 0;
}

int main(int argc, char **argv)
{
    try {
        return RunTests(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << "RenderTexture Vulkan test failed: " << error.what() << '\n';
        return 1;
    }
}
