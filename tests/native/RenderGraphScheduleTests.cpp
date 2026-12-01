#include <function/renderer/RenderGraphQueueOwnership.h>
#include <function/renderer/RenderGraphSchedule.h>
#include <function/renderer/RenderGraphRaster.h>
#include <function/renderer/RenderGraphSampleResolve.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/RhiRenderGraphProgram.h>
#include <function/renderer/rhi/ComputePassContext.h>

#include <cassert>
#include <iostream>

static void CheckSharedResourceVersions()
{
    using namespace infernux;
    RhiRenderGraphProgram first;
    RhiRenderGraphProgram second;
    auto &versions = first.ResourceVersions();
    const auto original = first.AddPreparedResource({"History", GraphResourceType::Texture2D, 4});
    first.Resource(original.id).texture.width = 256;
    const auto written = versions.Advance(original);
    assert(written.version == 1 && versions.Latest(original.id) == written);
    assert(versions.Latest(original) == written);
    assert(versions.Owns(original) && !versions.Advance(original).IsValid());
    assert(!second.ResourceVersions().Owns(written));
    assert(!second.ResourceVersions().Latest(written).IsValid());
    const auto buffer = GraphStorageIdentity(rhi::BufferHandle{0, rhi::ComposeHandleGeneration(4, 1)});
    const auto imported = first.ImportBuffer(buffer);
    const auto importedWrite = versions.Advance(imported);
    assert(first.ImportBuffer(buffer) == importedWrite);
    assert(first.ImportTexture(buffer).id != imported.id);
    const auto otherBuffer = buffer + 1;
    const auto otherImport = first.ImportBuffer(otherBuffer);
    const auto &table = first.BufferImports();
    GraphResourceImports staged;
    const auto thirdBuffer = buffer + 2;
    assert(!table.PrepareRebind({{imported.id, buffer, thirdBuffer}}, staged));
    assert(!table.PrepareRebind({{imported.id, buffer, otherBuffer, 2}}, staged));
    assert(!table.PrepareRebind({{imported.id, buffer, otherBuffer}, {imported.id, buffer, thirdBuffer}}, staged));
    assert(table.PrepareRebind({{imported.id, buffer, otherBuffer}, {otherImport.id, otherBuffer, buffer},
                                {imported.id, buffer, otherBuffer}}, staged));
    assert(table.Find(buffer) == imported.id && table.Find(otherBuffer) == otherImport.id);
    assert(staged.Find(otherBuffer) == imported.id && staged.Find(buffer) == otherImport.id);
    assert(!staged.PrepareRebind({{imported.id, otherBuffer, thirdBuffer}}, staged));
    first.BufferImports() = std::move(staged);
    assert(first.ImportBuffer(otherBuffer) == importedWrite);

    first.Clear();
    assert(versions.Latest(written.id) == written);
    assert(first.Resource(written.id).name == "History" && first.TextureStorage(written.id).width == 256);
    first.ResetDeclarations();
    const auto replacement = first.AddPreparedResource({"Color", GraphResourceType::Texture2D, 4});
    assert(replacement.id == original.id && replacement.version == 0);
    assert(replacement.scope != original.scope && !versions.Owns(original) && !versions.Owns(written));
    assert(!versions.Latest(original).IsValid());
    assert(first.Resource(replacement.id).name == "Color" && first.TextureStorage(replacement.id).width == 1);
    assert(first.BufferImports().Find(buffer) == GraphResourceHandle::InvalidId);
    assert(!versions.Owns(imported) && versions.Owns(first.ImportBuffer(buffer)));
}

static void CheckPreparedCompilation()
{
    using namespace infernux;
    using Mode = GraphPreparedBindings::RecordingMode;
    constexpr rhi::DeviceId device = 1;
    for (const auto mode : {Mode::BorrowedEncoder, Mode::CompiledQueues}) {
        RhiRenderGraph graph;
        auto &program = graph.PreparedProgram();
        const auto color = program.AddPreparedResource({"Target", GraphResourceType::Texture2D, device});
        const auto pruned = program.AddPreparedResource({"Pruned", GraphResourceType::Texture2D, device});
        const auto unused = program.AddPass({"Unused", GraphPassType::Raster, device});
        const auto draw = program.AddPass({"Draw", GraphPassType::Raster, device});
        const auto output = program.ResourceVersions().Advance(color);
        program.DeclareRasterAttachmentWrite(unused.id, pruned, program.ResourceVersions().Advance(pruned),
                                             GraphRasterAccess::Color);
        program.DeclareRasterAttachmentWrite(draw.id, color, output, GraphRasterAccess::Color);
        auto &raster = program.DeclareRasterPass(draw.id);
        raster.description.width = raster.description.height = 8;
        raster.description.colors[0].load = rhi::AttachmentLoad::Clear;
        raster.colors = {{output, 0, {8, 8}}};
        uint32_t allocated = 0, resolved = 0, bound = 0;
        GraphPreparedBindings bindings;
        bindings.recording = mode;
        bindings.rasterAttachmentBindings = 1;
        bindings.allocate = [&] {
            assert(program.IsPassCulled(unused.id) && !program.IsPassCulled(draw.id));
            assert(program.StructureCompiler().Result().lifetimes[color.id].last == 0);
            ++allocated;
            return true;
        };
        bindings.rasterImage = [&](const GraphRasterTarget &target) {
            assert(allocated == 1 && target.resource == output);
            ++resolved;
            return GraphRasterImage{output.id, {0, rhi::ComposeHandleGeneration(device, 1)},
                                    rhi::PixelFormat::RGBA8UNorm, rhi::SampleCount::One, 8, 8, false, target.binding};
        };
        if (mode == Mode::CompiledQueues) {
            GraphQueueTopology topology{};
            topology[static_cast<size_t>(rhi::QueueRole::Graphics)] = {0, 0};
            program.SetTopology(topology);
            bindings.bindRaster = [&](uint32_t pass, const GraphCompiledRasterPass &compiled) {
                assert(resolved == 1 && pass == draw.id && compiled.description.colorCount == 1);
                ++bound;
                return true;
            };
        }
        bindings.storage = [](uint32_t id) { return id; };
        std::string error;
        assert(graph.CompilePrepared(device, output, bindings, error) && error.empty());
        assert(allocated == 1 && resolved == 1 && bound == (mode == Mode::CompiledQueues ? 1u : 0u));
        assert(graph.SubmissionPlan().batches.front().workItems == std::vector<uint32_t>{draw.id});
        assert(graph.CompiledPassOrder() == std::vector<uint32_t>{draw.id});
        assert(graph.CompiledPassNames() == std::vector<std::string>{"Draw"});
        assert(program.ResourceAccesses(color.id).written && !program.ResourceAccesses(pruned.id).written);
        const auto passes = graph.PassCompileInfos();
        assert(passes.size() == 2 && passes[0].culled && !passes[1].culled);
        const auto contract = graph.PassRenderingContract("Draw");
        assert(contract.found && !contract.culled && contract.attachments.colorFormatCount == 1);
        assert(program.FindRasterPass(draw.id) && program.FindSynchronization(draw.id));
        program.BeginFrame(mode == Mode::BorrowedEncoder ? rhi::QueueRole::Graphics : rhi::QueueRole::Count);

        GraphPreparedBindings missingImage;
        missingImage.recording = mode;
        assert(!graph.CompilePrepared(device, output, missingImage, error));
        assert(!program.IsCompiled() && error == "Draw: Raster attachments have no image binding resolver");
        allocated = resolved = bound = 0;
        assert(graph.CompilePrepared(device, output, bindings, error) && error.empty());

        program.Resource(color.id).device = 2;
        assert(!graph.CompilePrepared(device, output, bindings, error));
        assert(allocated == 1 && error.find("different device") != std::string::npos);
    }
}

static void CheckBorrowedRecording()
{
    using namespace infernux;
    using rhi::PipelineStage;
    using rhi::QueueRole;
    RhiRenderGraphProgram program;
    std::string error;
    auto &declarations = program.Declarations();
    for (uint32_t id = 0; id < 14; ++id) {
        const bool compute = id >= 12;
        const auto pass = program.AddPass({compute ? "Compute" : "Graphics",
                                           compute ? GraphPassType::Compute : GraphPassType::Raster, 1, 1});
        assert(pass.id == id);
    }
    declarations[8].sideEffect = declarations[12].sideEffect = declarations[13].sideEffect = true;
    program.Pass(8).waitStages = PipelineStage::ColorOutput;
    program.AddDependency(12, 8);
    program.AddDependency(13, 12);
    assert(program.CompileDeclaredStructure({}).schedule.unresolved.empty());
    assert(program.CompileSubmissions(error));
    assert(program.Plan().batches.size() == 2);
    assert(program.FindPass("Compute") == 12);
    const auto &waits = program.Plan().batches[1].waitsFor;
    assert(waits.size() == 1 && waits.front().waitStages == PipelineStage::ComputeShader);
    program.Begin(QueueRole::Count);

    size_t recorded = 0;
    size_t releases = 0;
    const auto release = [&](uint32_t batch) {
        assert(batch == 1 && recorded == 4);
        ++releases;
    };
    const auto record = [&](uint32_t pass, GraphRecordingScope scope) {
        assert(pass == 12 + recorded % 2);
        assert(scope.queue == (recorded < 2 ? QueueRole::Graphics : QueueRole::Compute));
        assert(scope.recordOwnership == (recorded >= 2));
        ++recorded;
    };
    assert(program.RecordBatch(1, QueueRole::Graphics, record, release));
    assert(releases == 0);
    assert(program.RecordBatch(1, QueueRole::Count, record, release));
    assert(!program.RecordBatch(2, QueueRole::Count, record, release));
    assert(recorded == 4 && releases == 1);
}

static void CheckBorrowedComputeBarriers()
{
    using namespace infernux;
    using rhi::Access;
    using rhi::PipelineStage;
    const rhi::BufferHandle buffer{0, rhi::ComposeHandleGeneration(4, 1)};
    const auto resolve = [&](uint32_t) { return GraphQueueResourceBinding{buffer, 64}; };
    std::vector<GraphResourceState> states(1);
    std::vector<rhi::BufferBarrier> barriers;
    uint32_t nextPass = 0;
    const auto compile = [&](Access access, PipelineStage stages, bool write) {
        GraphQueuePass pass;
        pass.id = nextPass++;
        pass.accesses.push_back({0, rhi::TextureLayout::Undefined, access, stages, write});
        CompileBorrowedComputeBarriers(pass, resolve, states, barriers);
    };
    compile(Access::ShaderWrite, PipelineStage::ComputeShader, true);
    assert(barriers.empty());
    compile(Access::IndirectRead, PipelineStage::DrawIndirect, false);
    assert(barriers.size() == 1 && barriers.front().srcAccess == Access::ShaderWrite &&
           barriers.front().dstStage == PipelineStage::DrawIndirect);
    compile(Access::IndirectRead, PipelineStage::DrawIndirect, false);
    assert(barriers.empty());
    GraphQueuePass readWrite;
    readWrite.id = nextPass;
    readWrite.accesses = {
        {0, rhi::TextureLayout::Undefined, Access::ShaderRead, PipelineStage::ComputeShader},
        {0, rhi::TextureLayout::Undefined, Access::IndirectRead, PipelineStage::DrawIndirect},
        {0, rhi::TextureLayout::Undefined, Access::ShaderWrite, PipelineStage::ComputeShader, true},
    };
    CompileBorrowedComputeBarriers(readWrite, resolve, states, barriers);
    assert(barriers.size() == 1 && rhi::HasAny(barriers.front().srcStage, PipelineStage::DrawIndirect) &&
           barriers.front().dstAccess == (Access::ShaderRead | Access::IndirectRead | Access::ShaderWrite) &&
           barriers.front().dstStage == (PipelineStage::ComputeShader | PipelineStage::DrawIndirect));
}

static void CheckReadVisibilityRetention()
{
    using namespace infernux;
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::QueueRole;
    using rhi::TextureLayout;
    std::vector<rhi::TextureAccessBarrier> barriers;
    std::vector<rhi::BufferBarrier> bufferBarriers;
    struct Capture
    {
        std::vector<rhi::TextureAccessBarrier> &images;
        std::vector<rhi::BufferBarrier> &buffers;
    } capture{barriers, bufferBarriers};
    rhi::CommandEncoder::DispatchTable dispatch{
        [](void *, const rhi::RasterPassDescription &, const char *, void *, rhi::CommandEncoder::RasterCallback) {},
        [](void *, const char *, void *, rhi::CommandEncoder::ComputeCallback) {},
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {},
    };
    dispatch.transitionResources = [](void *context, const rhi::ResourceBarrierBatch &batch) {
        auto &result = *static_cast<Capture *>(context);
        for (uint32_t index = 0; index < batch.textureCount; ++index)
            result.images.push_back(batch.textures[index]);
        for (uint32_t index = 0; index < batch.bufferCount; ++index)
            result.buffers.push_back(batch.buffers[index]);
    };
    const rhi::CommandEncoder encoder(&capture, &dispatch);
    GraphQueueTopology topology{};
    topology[static_cast<size_t>(QueueRole::Graphics)] = {3, 7};
    topology[static_cast<size_t>(QueueRole::Compute)] = {3, 7};
    topology[static_cast<size_t>(QueueRole::Transfer)] = {4, 9};
    std::vector<GraphResourceState> states(1);
    GraphQueueBarrierStorage scratch;
    bool useBuffer = false;
    const auto resolve = [&](uint32_t resource) {
        assert(resource == 0);
        GraphQueueResourceBinding binding;
        if (useBuffer) {
            binding.buffer = {1, 1};
            binding.bufferBytes = 64;
        } else {
            binding.texture = {1, 1};
            binding.aspect = rhi::TextureAspect::Depth;
        }
        return binding;
    };
    uint32_t nextPass = 0;
    const auto record = [&](Access access, PipelineStage stages, TextureLayout layout, bool write = false,
                            QueueRole queue = QueueRole::Graphics) {
        barriers.clear();
        bufferBarriers.clear();
        GraphQueuePass pass;
        pass.id = nextPass++;
        pass.queue = queue;
        pass.accesses = {{0, layout, access, stages, write}};
        pass.readCount = write ? 0 : 1;
        PrepareGraphQueuePass(pass);
        RecordGraphQueuePassBarriers(encoder, pass, topology, queue, true, resolve, states, scratch);
    };
    constexpr auto depthStages = PipelineStage::EarlyDepth | PipelineStage::LateDepth;
    const auto writeDepth = [&] {
        record(Access::DepthRead | Access::DepthWrite, depthStages, TextureLayout::DepthStencilAttachment, true);
    };
    writeDepth();
    record(Access::DepthRead, depthStages, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);
    // Motion's depth test and later shader sampling must both remain visible
    // when the skybox returns to the same read-only depth attachment.
    record(Access::DepthRead, depthStages, TextureLayout::DepthStencilReadOnly);
    assert(barriers.empty());
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly);
    assert(barriers.empty());
    // A role change that aliases the same native lane retains visibility.
    record(Access::DepthRead, depthStages, TextureLayout::DepthStencilReadOnly, false, QueueRole::Compute);
    assert(barriers.empty());

    // The next writer still waits for all accumulated readers (WAR).
    writeDepth();
    assert(barriers.size() == 1 && rhi::HasAny(barriers.front().srcStage, PipelineStage::FragmentShader));
    assert(rhi::HasAny(barriers.front().srcAccess, Access::ShaderRead));
    record(Access::DepthRead, depthStages, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);

    // Independently established access/stage pairs cannot create the crossed
    // pairs: ShaderRead/Fragment + UniformRead/Vertex is not ShaderRead/Vertex.
    states[0] = {};
    useBuffer = true;
    record(Access::ShaderWrite, PipelineStage::ComputeShader, TextureLayout::Undefined, true);
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);
    record(Access::UniformRead, PipelineStage::VertexShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);
    record(Access::ShaderRead, PipelineStage::VertexShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);
    record(Access::UniformRead, PipelineStage::FragmentShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);
    record(Access::ShaderRead | Access::UniformRead,
           PipelineStage::VertexShader | PipelineStage::FragmentShader, TextureLayout::Undefined);
    assert(bufferBarriers.empty());
    // A new write with the same layout invalidates all retained read pairs.
    record(Access::ShaderWrite, PipelineStage::ComputeShader, TextureLayout::Undefined, true);
    assert(bufferBarriers.size() == 1 &&
           rhi::HasAny(bufferBarriers.front().srcStage, PipelineStage::VertexShader) &&
           rhi::HasAny(bufferBarriers.front().srcStage, PipelineStage::FragmentShader));
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);
    record(Access::UniformRead, PipelineStage::VertexShader, TextureLayout::Undefined);
    assert(bufferBarriers.size() == 1);

    // A layout transition invalidates old pairs; sampling after returning to
    // read-only depth must establish visibility again.
    states[0] = {};
    useBuffer = false;
    writeDepth();
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly);
    record(Access::DepthRead, depthStages, TextureLayout::General);
    assert(barriers.size() == 1);
    record(Access::DepthRead, depthStages, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly);
    assert(barriers.size() == 1);

    // Neither an independent same-family lane nor a family transfer can use
    // the old lane's read-visibility proof instead of its acquire dependency.
    topology[static_cast<size_t>(QueueRole::Compute)] = {3, 8};
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly,
           false, QueueRole::Compute);
    assert(barriers.size() == 1 && barriers.front().srcAccess == Access::None);
    record(Access::ShaderRead, PipelineStage::FragmentShader, TextureLayout::DepthStencilReadOnly,
           false, QueueRole::Transfer);
    assert(barriers.size() == 1 && barriers.front().ownership.source == 3 &&
           barriers.front().ownership.destination == 4);
}

static void CheckRecordingRanges()
{
    using namespace infernux;
    using rhi::PipelineStage;
    using rhi::QueueRole;
    using rhi::TextureLayout;
    RhiRenderGraphProgram program;
    auto &versions = program.ResourceVersions();
    const auto input = versions.Add();
    const auto output = versions.Add();
    const auto unused = versions.Add();
    const auto write = versions.Advance(output);
    auto &declarations = program.Declarations();
    for (uint32_t pass = 0; pass < 6; ++pass) {
        const auto kind = pass == 5 ? GraphPassType::Raster : GraphPassType::Compute;
        (void)program.AddPass({"Pass", kind, 1, 1});
        auto &metadata = program.Pass(pass);
        metadata.waitStages = pass == 5 ? PipelineStage::VertexInput : PipelineStage::ComputeShader;
        metadata.computeScope = 0;
        declarations[pass].sideEffect = true;
        if (pass)
            program.AddDependency(pass, pass - 1);
    }
    // Two reads share one scope, while a layout change and each subsequent
    // write hazard require the graph to open a new compute scope.
    using Usage = GraphResourceUsage;
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const auto layout = pass == 2 ? TextureLayout::General : TextureLayout::ShaderReadOnly;
        declarations[pass].reads.emplace_back(input, pass == 2 ? Usage::Storage : Usage::ShaderRead,
                                               PipelineStage::ComputeShader, rhi::Access::ShaderRead, layout);
    }
    declarations[1].reads.emplace_back(unused, Usage::Transfer, PipelineStage::Transfer, rhi::Access::TransferRead);
    declarations[2].writes.emplace_back(write, Usage::Storage, PipelineStage::ComputeShader, rhi::Access::ShaderWrite,
                                         TextureLayout::General);
    declarations[3].reads.push_back({write});
    declarations[4].submissionBoundary = true;

    assert(program.CompileDeclaredStructure({}).schedule.unresolved.empty());
    std::string error;
    assert(program.CompileSubmissions(error));
    const auto &ranges = program.RecordingRanges();
    assert((ranges.passAtPosition == std::vector<uint32_t>{0, 0, 2, 3, 4, 5}));
    assert(ranges.byPass[0].begin == 0 && ranges.byPass[0].end == 2);
    const auto &plan = program.Plan();
    assert(plan.batches.size() == 3);
    assert((plan.batches[0].workItems == std::vector<uint32_t>{0, 2, 3}));
    assert((plan.batches[1].workItems == std::vector<uint32_t>{4}));
    assert((plan.batches[2].workItems == std::vector<uint32_t>{5}));
    assert(plan.batches[2].waitsFor.size() == 1);
    assert(plan.batches[2].waitsFor[0].sourceBatch == 1);
    assert(plan.batches[2].waitsFor[0].waitStages == PipelineStage::VertexInput);
    using Texture = rhi::TextureUsageFlags;
    const auto &inputUses = program.ResourceAccesses(input.id);
    assert(inputUses.textureUsage == (Texture::Sampled | Texture::Storage));
    assert(inputUses.stages == PipelineStage::ComputeShader);
    assert(inputUses.queueStages[static_cast<size_t>(QueueRole::Graphics)] == PipelineStage::None);
    assert(program.ResourceAccesses(unused.id).textureUsage == Texture::TransferSource);
    assert(program.ResourceAccesses(write.id).textureUsage == Texture::Storage);

    program.PrepareDeclaredSynchronization([](uint32_t id) { return id; });
    const auto &barrierScopes = program.SynchronizationPasses();
    assert(barrierScopes.size() == 5 && barrierScopes[0].id == 0 && barrierScopes[1].id == 2);
    assert(barrierScopes[0].readCount == 3 && barrierScopes[0].accesses[2].resource == unused.id);

    uint32_t computeScopes = 0;
    const rhi::CommandEncoder::DispatchTable encoding{
        [](void *, const rhi::RasterPassDescription &, const char *, void *, rhi::CommandEncoder::RasterCallback) {
            assert(false && "Work must use a compute encoder");
        },
        [](void *state, const char *, void *body, rhi::CommandEncoder::ComputeCallback callback) {
            ++*static_cast<uint32_t *>(state);
            callback(body, {});
        },
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {
            assert(false && "Work must use a compute encoder");
        },
    };
    const rhi::CommandEncoder encoder(&computeScopes, &encoding);
    std::vector<uint32_t> recorded;
    for (uint32_t pass = 0; pass < 2; ++pass)
        program.DeclarePassWork(pass).commands = rhi::ComputePassExecuteCallback(
            [&, pass](rhi::ComputePassContext &) { recorded.push_back(pass); });
    program.RecordPassWork(0, encoder, "SharedWork", nullptr, {}, {});
    assert(computeScopes == 1 && (recorded == std::vector<uint32_t>{0, 1}));

    GraphQueuePass compute;
    LowerGraphQueuePass(compute, declarations[2], [&](uint32_t binding) { return input.id + binding; });
    assert(compute.queue == QueueRole::Compute && compute.readCount == 1 && compute.accesses.size() == 2);
    assert(!compute.accesses[0].write && compute.accesses[0].binding == input.id);
    assert(compute.accesses[1].write && compute.accesses[1].binding == write.id);
    assert(compute.accesses[1].access == rhi::Access::ShaderWrite);

    declarations[2].reads.front().binding = unused.id;
    LowerGraphQueuePass(compute, declarations[2], [&](uint32_t binding) { return input.id + binding; });
    assert(declarations[2].reads.front().resource == input);
    assert(compute.accesses[0].binding == unused.id && compute.accesses[0].resource == input.id + unused.id);
}

static void CheckStructureCache()
{
    using namespace infernux;
    RenderGraphIdentitySource identity;
    RenderGraphStructureCompiler compiler;
    std::vector<GraphSchedulePass> passes(2);
    const auto build = [&]() {
        const GraphResourceHandle input{identity.Current(), 0, 1};
        const GraphResourceHandle output{identity.Current(), 1, 1};
        passes[0].writes = {input};
        passes[1].reads = {{input}};
        passes[1].writes = {output};
        return output;
    };

    const auto &first = compiler.Compile(passes, build(), 2);
    assert((first.schedule.order == std::vector<uint32_t>{0, 1}));
    assert(first.lifetimes[0].first == 0 && first.lifetimes[0].last == 1);
    compiler.Reset();
    assert(compiler.Result().schedule.order.empty());
    identity.AdvanceEpoch();
    const auto output = build();
    assert(&compiler.Compile(passes, output, 2) == &first);
    assert(compiler.Hits() == 1 && compiler.Misses() == 1);

    // Equal ids from distinct scopes must not reconnect the previous producer.
    RenderGraphIdentitySource other;
    passes[1].reads.front().resource.scope = other.Current();
    const auto &disconnected = compiler.Compile(passes, output, 2);
    assert((disconnected.schedule.order == std::vector<uint32_t>{1}));
    assert(disconnected.lifetimes[0].first == 0 && disconnected.lifetimes[0].firstUseReadsContents);
    assert(compiler.Hits() == 1 && compiler.Misses() == 2);
}

static void CheckSharedPassRecording()
{
    using namespace infernux;
    struct Recording
    {
        uint32_t raster = 0;
        uint32_t compute = 0;
    } recording;
    const rhi::CommandEncoder::DispatchTable dispatch{
        [](void *state, const rhi::RasterPassDescription &, const char *, void *body,
           rhi::CommandEncoder::RasterCallback callback) {
            ++static_cast<Recording *>(state)->raster;
            callback(body, {});
        },
        [](void *state, const char *, void *body, rhi::CommandEncoder::ComputeCallback callback) {
            ++static_cast<Recording *>(state)->compute;
            callback(body, {});
        },
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {},
    };
    const rhi::CommandEncoder encoder(&recording, &dispatch);
    rhi::RasterPassDescription attachments;
    attachments.colorCount = 1;
    uint32_t callbacks = 0;
    bool enabled = true;
    bool drawAllowed = true;
    GraphPassWork work;
    work.commands = GraphPassWork::AdapterCommands([](const GraphPassCommandsContext &context) {
        ++*static_cast<uint32_t *>(context.adapter);
    });
    work.executionGate = [&](const void *adapter) { return enabled && adapter == &callbacks; };
    work.drawCondition = [&] { return drawAllowed; };
    const auto raster = [&](bool usePass, bool hasDraws) {
        enabled = usePass;
        const auto replay = work.Prepare("Raster", &attachments, work.Enabled(&callbacks), [&] { return hasDraws; });
        ReplayGraphPass(encoder, replay, [&](const rhi::GraphicsCommandEncoder &, bool hasCommands) {
            if (hasCommands)
                work.Record(encoder, "Raster", &callbacks);
        });
    };
    raster(true, false);
    assert(recording.raster == 0 && callbacks == 0);
    attachments.colors[0].load = rhi::AttachmentLoad::Clear;
    raster(false, true);
    assert(recording.raster == 0 && callbacks == 0);
    raster(true, false);
    assert(recording.raster == 1 && callbacks == 0);
    attachments.colors[0].load = rhi::AttachmentLoad::Load;
    attachments.colors[0].resolve = {1, 1};
    raster(true, false);
    assert(recording.raster == 2 && callbacks == 0);
    attachments.colors[0].resolve = {};
    attachments.depth.view = {2, 1};
    attachments.depth.load = rhi::AttachmentLoad::Clear;
    attachments.depth.readOnly = true;
    raster(true, false);
    assert(recording.raster == 2);
    attachments.depth.readOnly = false;
    raster(true, false);
    raster(true, true);
    assert(recording.raster == 4 && callbacks == 1);
    drawAllowed = false;
    raster(true, true);
    assert(recording.raster == 5 && callbacks == 1);

    uint64_t observed = 0;
    work.commands = rhi::ComputePassExecuteCallback([](rhi::ComputePassContext &pass) {
        pass.RecordComputeDispatch(2, 1, 1, 16);
    });
    work.Record(encoder, "Compute", nullptr, {},
                [&](uint32_t x, uint32_t, uint32_t, uint64_t count, bool) { observed = x * count; });
    assert(recording.compute == 1 && observed == 32);
}

static void CheckGraphUploadWaits()
{
    using namespace infernux;
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    struct Recorded
    {
        uint32_t buffers = 0;
        uint32_t textures = 0;
        PipelineStage bufferStages = PipelineStage::None;
    } recorded;
    rhi::CommandEncoder::DispatchTable dispatch{
        [](void *, const rhi::RasterPassDescription &, const char *, void *, rhi::CommandEncoder::RasterCallback) {},
        [](void *, const char *, void *, rhi::CommandEncoder::ComputeCallback) {},
        [](void *, void *, rhi::CommandEncoder::TransferCallback) {},
    };
    dispatch.requireBufferUpload = [](void *context, rhi::BufferHandle buffer, PipelineStage stages) {
        auto &result = *static_cast<Recorded *>(context);
        assert(buffer == (rhi::BufferHandle{1, 1}));
        ++result.buffers;
        result.bufferStages = stages;
    };
    dispatch.requireTextureUpload = [](void *context, rhi::TextureHandle texture) {
        assert(texture == (rhi::TextureHandle{2, 1}));
        ++static_cast<Recorded *>(context)->textures;
    };
    dispatch.transitionResources = [](void *context, const rhi::ResourceBarrierBatch &) {
        const auto &result = *static_cast<const Recorded *>(context);
        assert(result.buffers == 1 && result.textures == 1);
    };
    const rhi::CommandEncoder encoder(&recorded, &dispatch);
    const std::vector<GraphQueueResource> resources{
        {"buffer", {}, true},
        {"texture", {}, true},
        {"transient", {}, false},
        {"version only", {}, true},
    };
    std::array<GraphQueueResourceBinding, 4> bindings{};
    bindings[0].buffer = {1, 1};
    bindings[1].texture = {2, 1};
    bindings[2].buffer = {3, 1};
    bindings[3].buffer = {4, 1};
    RhiRenderGraphProgram program;
    const auto first = program.AddPass({"First", GraphPassType::Compute, 1, 1});
    const auto second = program.AddPass({"Second", GraphPassType::Compute, 1, 1});
    program.Declarations()[first.id].sideEffect = true;
    program.Declarations()[second.id].sideEffect = true;
    program.AddDependency(second.id, first.id);
    for (const auto &resource : resources)
        (void)program.AddPreparedResource({std::string(resource.name)});
    assert(program.CompileDeclaredStructure({}).schedule.unresolved.empty());
    std::string error;
    assert(program.CompileSubmissions(error) && program.Plan().batches.size() == 1);
    auto &synchronization = program.SynchronizationPasses();
    synchronization.resize(2);
    auto &pass = synchronization[0];
    pass.id = first.id;
    pass.queue = rhi::QueueRole::Compute;
    pass.accesses = {
        {0, TextureLayout::Undefined, Access::ShaderRead, PipelineStage::ComputeShader},
        {1, TextureLayout::ShaderReadOnly, Access::ShaderRead, PipelineStage::ComputeShader},
        {2, TextureLayout::Undefined, Access::ShaderRead, PipelineStage::ComputeShader},
        {3, TextureLayout::Undefined},
        {0, TextureLayout::Undefined, Access::ShaderWrite, PipelineStage::ComputeShader | PipelineStage::Transfer,
         true},
    };
    pass.readCount = 4;
    auto &next = synchronization[1];
    next.id = second.id;
    next.queue = rhi::QueueRole::Compute;
    next.accesses = {{0, TextureLayout::Undefined, Access::IndirectRead, PipelineStage::DrawIndirect},
                     {1, TextureLayout::ShaderReadOnly, Access::ShaderRead, PipelineStage::ComputeShader}};
    next.readCount = next.accesses.size();
    GraphQueueTopology topology{};
    topology[static_cast<size_t>(rhi::QueueRole::Compute)] = {0, 0};
    program.SetTopology(topology);
    assert(program.CompileSynchronization(resources, error, {}));
    std::vector<GraphResourceState> states(resources.size());
    GraphQueueBarrierStorage scratch;
    std::array<uint32_t, 4> resolutions{};
    const auto resolve = [&](uint32_t id) {
        ++resolutions[id];
        return bindings[id];
    };
    program.RecordBatchUploads(0, encoder, resolve);
    for (const auto &node : synchronization)
        RecordGraphQueuePassBarriers(encoder, node, topology, rhi::QueueRole::Compute, false, resolve, states, scratch);
    assert(recorded.buffers == 1 && recorded.textures == 1);
    assert(recorded.bufferStages == (PipelineStage::ComputeShader | PipelineStage::Transfer |
                                     PipelineStage::DrawIndirect));
    // The second texture read is already visible on this lane.
    assert((resolutions == std::array<uint32_t, 4>{3, 2, 0, 0}));
}

static void CheckSharedRasterAttachments()
{
    using namespace infernux;
    RhiRenderGraphProgram program;
    auto &versions = program.ResourceVersions();
    const auto color = versions.Advance(versions.Add());
    const auto depth = versions.Advance(versions.Add());
    const auto resolve = versions.Advance(versions.Add());
    auto &passes = program.Declarations();
    passes.resize(1);
    passes[0].writes = {color, depth, resolve};
    (void)program.CompileDeclaredStructure(resolve);
    program.ResetRasterPasses(passes.size(), 3);

    const auto view = [](uint32_t index) {
        return rhi::TextureViewHandle{index, rhi::ComposeHandleGeneration(1, 1)};
    };
    using rhi::PixelFormat;
    using rhi::SampleCount;
    std::array<GraphRasterImage, rhi::RasterPassDescription::MaxColorTargets> colors;
    colors[0] = {color.id, view(0), PixelFormat::RGBA8UNorm, SampleCount::Four, 128, 72, true, 2};
    GraphRasterImage depthImage{depth.id, view(1), PixelFormat::D24UNormS8UInt, SampleCount::Four, 128, 72, false, 0};
    GraphRasterImage resolveImage{resolve.id, view(2), PixelFormat::RGBA8UNorm, SampleCount::One, 128, 72, false, 1};
    auto &declaration = program.DeclareRasterPass(0);
    declaration.colors = {{color, 2}};
    declaration.depthOutput = {depth, 0};
    declaration.resolveOutput = {resolve, 1};
    auto &raster = declaration.description;
    raster.width = 128;
    raster.height = 72;
    raster.colors[0].load = rhi::AttachmentLoad::Clear;
    raster.depth.load = rhi::AttachmentLoad::Clear;
    const auto bind = [&](const GraphRasterTarget &target) {
        switch (target.binding) {
        case 0:
            assert(target.resource == depth);
            return depthImage;
        case 1:
            assert(target.resource == resolve);
            return resolveImage;
        default:
            assert(target.resource == color);
            return colors[0];
        }
    };
    program.CompileDeclaredRasterPass(0, 0, bind);
    const auto *prepared = program.FindRasterPass(0);
    assert(prepared->signature.samples == SampleCount::Four && prepared->signature.stencilFormat == depthImage.format);
    assert(prepared->description.colors[0].resolve == resolveImage.view);
    assert(prepared->description.colors[0].store == rhi::AttachmentStore::Discard);
    assert(prepared->description.depth.store == rhi::AttachmentStore::Store);
    program.RebindRasterAttachment(1, view(3));
    program.RebindRasterAttachment(0, view(4));
    assert(prepared->description.colors[0].view == colors[0].view);
    assert(prepared->description.colors[0].resolve == view(3));
    assert(prepared->description.depth.view == view(4));
    const std::array clear{0.1f, 0.2f, 0.3f, 0.4f};
    program.UpdateRasterClearColor(0, clear);
    program.UpdateRasterClearDepth(0, 0.5f, 1);
    assert(prepared->description.colors[0].clear == clear && prepared->description.depth.clear == 0.5f);

    program.ResetRasterPasses(passes.size(), 3);
    raster.width = 64;
    program.CompileDeclaredRasterPass(0, 0, bind);
    assert(program.FindRasterPass(0)->description.colors[0].store == rhi::AttachmentStore::Store);
    assert(program.FindRasterPass(0)->description.colors[0].clear == clear);
    assert(program.FindRasterPass(0)->description.depth.clearStencil == 1);
    resolveImage.samples = SampleCount::Four;
    bool rejected = false;
    try {
        program.CompileDeclaredRasterPass(0, 0, bind);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}

static void CheckRasterVersionDependencies()
{
    using namespace infernux;
    RhiRenderGraphProgram program;
    GraphResourceDeclaration image{"Color", GraphResourceType::Texture2D, 1};
    image.texture.width = 128;
    image.texture.height = 72;
    image.transientAttachment = true;
    const auto original = program.AddPreparedResource(image);
    auto &versions = program.ResourceVersions();
    const auto before = versions.Advance(original);
    const auto after = versions.Advance(before);
    const auto producer = program.AddPass({"Producer", GraphPassType::Raster, 1}).id;
    const auto consumer = program.AddPass({"Consumer", GraphPassType::Raster, 1}).id;
    program.Declarations()[producer].writes = {before};
    program.DeclareRasterAttachmentWrite(consumer, before, after, GraphRasterAccess::Color);

    auto &raster = program.DeclareRasterPass(consumer);
    raster.colors = {program.RasterTarget(after)};
    raster.description.width = 128;
    raster.description.height = 72;
    raster.description.colors[0].load = rhi::AttachmentLoad::Clear;
    const auto retainsProducer = [&] {
        const auto &schedule = program.CompileDeclaredStructure(after).schedule;
        assert(schedule.unresolved.empty());
        return schedule.retention[producer] != GraphPassRetention::Unreachable;
    };
    assert(!retainsProducer());
    assert(program.DescribeTransientStorage(original.id, false).allowAliasing);
    assert(!program.DescribeTransientStorage(original.id, true).allowAliasing);
    auto &work = program.DeclarePassWork(consumer);
    work.executionGate = [](const void *) { return false; };
    assert(!program.DescribeTransientStorage(original.id, false).allowAliasing);
    work.executionGate = {};
    raster.description.width = 64;
    assert(retainsProducer());
    assert(!program.DescribeTransientStorage(original.id, false).allowAliasing);
    GraphQueuePass synchronization;
    const auto bind = [](uint32_t id) { return id; };
    auto &overwrite = program.Declarations()[consumer];
    LowerGraphQueuePass(synchronization, overwrite, bind);
    assert(synchronization.readCount == 0 && !synchronization.splitReadWriteBarriers);
    const auto alias = program.AddPreparedResource(image);
    overwrite.reads.emplace_back(alias, GraphResourceUsage::ShaderRead, rhi::PipelineStage::FragmentShader,
                                 rhi::Access::ShaderRead, rhi::TextureLayout::ShaderReadOnly);
    LowerGraphQueuePass(synchronization, overwrite, [&](uint32_t) { return original.id; });
    assert(synchronization.readCount == 1 && synchronization.splitReadWriteBarriers);
    overwrite.reads.pop_back();

    raster.description.width = 128;
    raster.description.colors[0].load = rhi::AttachmentLoad::Load;
    assert(retainsProducer());

    raster.resolveOutput = raster.colors.front();
    raster.colors.clear();
    assert(!retainsProducer());
    raster.description.height = 36;
    assert(retainsProducer());

    auto &resource = program.Resource(original.id);
    resource.observableWrites = true;
    auto &pass = program.Declarations()[producer];
    assert(program.CompileDeclaredStructure({}).schedule.retention[producer] == GraphPassRetention::ExternalWrite);
    resource.graphLocalBuffer = true;
    assert(program.CompileDeclaredStructure({}).schedule.order.empty());
    pass.externalWrite = true;
    assert(program.CompileDeclaredStructure({}).schedule.order == std::vector<uint32_t>{producer});
}

static void CheckRasterShaderReads()
{
    using namespace infernux;
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    GraphResourceVersions versions;
    const auto buffer = versions.Add();
    const auto depth = versions.Add();
    GraphSchedulePass pass;
    pass.reads.push_back(DescribeGraphSampledRead(depth, true));
    DeclareGraphBufferRead(pass, DescribeGraphBufferAccess(buffer, Access::ShaderRead, PipelineStage::FragmentShader));
    DeclareGraphBufferRead(pass, DescribeGraphBufferAccess(buffer, Access::IndirectRead, PipelineStage::DrawIndirect));

    assert(pass.reads.size() == 2);
    assert(pass.reads.front().layout == TextureLayout::DepthStencilReadOnly);
    assert(pass.reads.front().usage == (GraphResourceUsage::Read | GraphResourceUsage::DepthRead |
                                       GraphResourceUsage::ShaderRead));
    assert(pass.reads.back().access == (Access::ShaderRead | Access::IndirectRead));
    assert(pass.reads.back().stages == (PipelineStage::FragmentShader | PipelineStage::DrawIndirect));
    assert(pass.reads.back().usage == (GraphResourceUsage::Read | GraphResourceUsage::ShaderRead |
                                      GraphResourceUsage::IndirectArgument));
}

static void CheckSampleResolveVersions()
{
    using namespace infernux;
    RhiRenderGraphProgram program;
    GraphSampleResolves resolves;
    SceneDepthResolver depthResolver;
    const auto source = program.ResourceVersions().Add();
    const std::pair<uint32_t, uint32_t> extent{32, 32};
    const auto resolve = [&](GraphResourceHandle version, GraphRasterTarget target = {}) {
        return resolves.Get(source.id, version, target, [&](GraphRasterTarget output) {
            if (!output.resource.IsValid())
                output = {program.ResourceVersions().Add(), 1, extent};
            const auto pass = program.AddPass({"Resolve", GraphPassType::Raster, 7}).id;
            (void)program.DeclarePassWork(pass);
            return DeclareGraphSampleResolve(program, pass, GraphResolveEncoding::ColorAttachment,
                                             {version, 0, extent}, output, 4, depthResolver,
                                             [](GraphResourceHandle, bool) { return GraphSampleResolveImage{}; });
        });
    };
    const auto first = resolve(source);
    assert(resolve(source).pass == first.pass);
    const auto nextSource = program.ResourceVersions().Advance(source);
    const auto second = resolve(nextSource);
    assert(second.pass != first.pass && second.output.resource.id == first.output.resource.id);
    assert(second.output.resource.version == first.output.resource.version + 1);
    assert(program.Declarations()[second.pass].reads.front().resource == nextSource);
    const GraphRasterTarget newTarget{program.ResourceVersions().Add(), 2, extent};
    assert(resolve(nextSource, newTarget).output.resource.id == newTarget.resource.id);
}

int main()
{
    CheckBorrowedRecording();
    CheckPreparedCompilation();
    CheckBorrowedComputeBarriers();
    CheckReadVisibilityRetention();
    CheckRecordingRanges();
    CheckSharedPassRecording();
    CheckSharedRasterAttachments();
    CheckSampleResolveVersions();
    CheckRasterVersionDependencies();
    CheckRasterShaderReads();
    CheckGraphUploadWaits();
    CheckSharedResourceVersions();
    CheckStructureCache();
    using namespace infernux;
    RenderGraphIdentitySource identity;
    const GraphResourceHandle oldValue{identity.Current(), 0, 1};
    const GraphResourceHandle newValue{identity.Current(), 0, 2};
    const GraphResourceHandle output{identity.Current(), 1, 1};
    std::vector<GraphSchedulePass> passes(4);
    passes[0].writes = {oldValue};
    passes[1].reads = {{oldValue, false}};
    passes[1].writes = {newValue};
    passes[1].externalWrite = true;
    passes[2].reads = {{oldValue}};
    passes[2].writes = {output};
    passes[3].writes = {GraphResourceHandle{identity.Current(), 2, 1}};
    const auto branch = CompileRenderGraphSchedule(passes, output);
    // A later-declared reader must see the old version before the same storage
    // is cleared, while an unreachable branch must never execute.
    assert((branch.order == std::vector<uint32_t>{0, 2, 1}));
    assert(branch.retention[3] == GraphPassRetention::Unreachable);

    passes[2].reads.clear();
    const auto clear = CompileRenderGraphSchedule(passes, newValue);
    assert((clear.order == std::vector<uint32_t>{1}));
    assert(clear.retention[0] == GraphPassRetention::Unreachable);
    passes[3].sideEffect = true;
    const auto sideEffect = CompileRenderGraphSchedule(passes, newValue);
    assert((sideEffect.order == std::vector<uint32_t>{1, 3}));

    const GraphResourceHandle latestValue{identity.Current(), 0, 3};
    std::vector<GraphSchedulePass> withDeadVersion(4);
    withDeadVersion[0].writes = {oldValue};
    withDeadVersion[1].writes = {newValue};
    withDeadVersion[2].writes = {latestValue};
    withDeadVersion[2].externalWrite = true;
    withDeadVersion[3].reads = {{oldValue}};
    withDeadVersion[3].writes = {output};
    const auto gap = CompileRenderGraphSchedule(withDeadVersion, output);
    assert((gap.order == std::vector<uint32_t>{0, 3, 2}));

    passes[2].reads = {{oldValue}};
    passes[0].reads = {{output}};
    const auto cycle = CompileRenderGraphSchedule(passes, output);
    assert(cycle.order.empty());
    assert((cycle.unresolved == std::vector<uint32_t>{0, 1, 2}));

    const GraphResourceHandle firstScratch{identity.Current(), 0, 1};
    const GraphResourceHandle secondScratch{identity.Current(), 1, 1};
    const GraphResourceHandle firstResult{identity.Current(), 2, 1};
    const GraphResourceHandle secondResult{identity.Current(), 3, 1};
    const GraphResourceHandle joined{identity.Current(), 4, 1};
    std::vector<GraphSchedulePass> independent(5);
    independent[0].writes = {firstScratch};
    independent[1].writes = {secondScratch};
    independent[2].reads = {{firstScratch}};
    independent[2].writes = {firstResult};
    independent[3].reads = {{secondScratch}};
    independent[3].writes = {secondResult};
    independent[4].reads = {{firstResult}, {secondResult}};
    independent[4].writes = {joined};
    const auto local = CompileRenderGraphSchedule(independent, joined);
    assert((local.order == std::vector<uint32_t>{0, 2, 1, 3, 4}));
    const auto lifetimes = FindRenderGraphLifetimes(independent, local.order, 5);
    assert(lifetimes[0].first == 0 && lifetimes[0].last == 1 && !lifetimes[0].firstUseReadsContents);
    assert(lifetimes[1].first == 2 && lifetimes[1].last == 3 && !lifetimes[1].firstUseReadsContents);
    const std::array<uint64_t, 5> rgba{1, 640, 360, 1, 3};
    const std::array<uint64_t, 5> depth{2, 640, 360, 1, 3};
    const auto owners = PlanRenderGraphTransientAllocations(
        {{1, lifetimes[1].first, lifetimes[1].last, rgba}, {0, lifetimes[0].first, lifetimes[0].last, rgba},
         {2, 3, 4, rgba}, {3, 4, 5, depth}}, 5);
    assert((owners == std::vector<uint32_t>{0, 0, 2, 3, 4}));
    const auto orderedOwners = PlanRenderGraphTransientAllocations(
        {{0, 0, 1, rgba}, {1, 1, 2, rgba}, {2, 3, 4, rgba}}, 3,
        [](uint32_t before, uint32_t after) { return before == 2 && after == 3; });
    assert((orderedOwners == std::vector<uint32_t>{0, 1, 1}));
    using rhi::QueueRole;
    const std::vector<QueueRole> queues{QueueRole::Graphics, QueueRole::Compute, QueueRole::Graphics,
                                        QueueRole::Compute, QueueRole::Graphics};
    GraphQueueTopology topology{};
    topology[static_cast<size_t>(QueueRole::Graphics)] = {0, 0};
    topology[static_cast<size_t>(QueueRole::Compute)] = {0, 1};
    GraphQueueLifetimeOrder parallel(local, queues, topology, 5);
    parallel.RecordUse(0, 0);
    parallel.RecordUse(1, 0);
    assert(parallel.EndsAt(0, 1));
    assert(!parallel.Precedes(1, 2));  // Independent branches on different lanes may overlap.
    assert(parallel.Precedes(1, 4));   // The join waits for both branches.
    const auto canReuse = [&](uint32_t before, uint32_t after) { return parallel.Precedes(before, after); };
    assert((PlanRenderGraphTransientAllocations({{0, 0, 1, rgba}, {1, 2, 3, rgba}, {2, 4, 4, rgba}}, 3,
                                               canReuse) == std::vector<uint32_t>{0, 1, 0}));
    parallel.RecordUse(3, 0); // A later compute read has no dependency on the graphics read.
    assert(!parallel.EndsAt(0, 3));
    assert(parallel.EndsAt(0, 4));

    topology[static_cast<size_t>(QueueRole::Compute)] = topology[static_cast<size_t>(QueueRole::Graphics)];
    GraphQueueLifetimeOrder sameQueue(local, queues, topology, 5);
    sameQueue.RecordUse(1, 0);
    sameQueue.RecordUse(3, 0);
    assert(sameQueue.EndsAt(0, 3));
    assert(sameQueue.Precedes(1, 2));

    independent[2].queue = 1;
    const auto crossQueue = CompileRenderGraphSchedule(independent, joined);
    assert((crossQueue.order == std::vector<uint32_t>{0, 1, 2, 3, 4}));

    RenderGraphStructureCompiler storageCompiler;
    const auto &storageGraph = storageCompiler.Compile(independent, joined, 5);
    GraphRecordingRanges storageRanges{{}, storageGraph.schedule.order};
    rhi::TextureDesc image;
    image.format = rhi::PixelFormat::RGBA8UNorm;
    const auto storageOwners = [&](const GraphQueueTopology &lanes, const auto &first, const auto &second) {
        return PlanRenderGraphTransientStorage(storageGraph, lanes, storageRanges, {{0, first}, {1, second}});
    };
    assert(storageOwners(topology, image, image)[1] == 1); // The actual pass intervals overlap.

    independent[2].queue = 0;
    const auto &serialStorage = storageCompiler.Compile(independent, joined, 7);
    storageRanges.passAtPosition = serialStorage.schedule.order;
    const auto serialOwners = [&](const auto &first, const auto &second) {
        return PlanRenderGraphTransientStorage(serialStorage, topology, storageRanges, {{0, first}, {1, second}});
    };
    assert(serialOwners(image, image)[1] == 0);
    storageRanges.passAtPosition[2] = storageRanges.passAtPosition[1];
    assert(serialOwners(image, image)[1] == 1); // Cannot transition an alias inside an encoder scope.
    storageRanges.passAtPosition = serialStorage.schedule.order;
    auto layeredImage = image;
    layeredImage.depthOrLayers = 2;
    assert(serialOwners(layeredImage, layeredImage)[1] == 1);
    rhi::BufferDesc buffer{256, rhi::BufferUsageFlags::Storage};
    assert(serialOwners(buffer, buffer)[1] == 0);
    assert(serialOwners(image, buffer)[1] == 1);
    auto initialized = buffer;
    initialized.initialDataBytes = sizeof(uint32_t);
    assert(serialOwners(buffer, initialized)[1] == 1);

    const auto plan = CompileRenderGraphTransientStorage(serialStorage, topology, storageRanges, {
        {0, image}, {1, image, true, false, true}, {5, image, false, true}, {6, image, false},
    });
    assert(plan.owners[0] == 0 && plan.owners[1] == 1);
    assert(plan.allocations.size() == 2);
    assert(plan.allocations[0].resource == 0 && plan.allocations[1].resource == 5);

    RhiRenderGraphProgram borrowed;
    const auto rasterScratch = borrowed.AddPreparedResource({"Raster transient", GraphResourceType::Texture2D, 1});
    const auto computeScratch = borrowed.AddPreparedResource({"Compute transient", GraphResourceType::Texture2D, 1});
    const auto raster = borrowed.AddPass({"Raster", GraphPassType::Raster, 1});
    const auto compute = borrowed.AddPass({"Compute", GraphPassType::Compute, 1});
    auto &borrowedPasses = borrowed.Declarations();
    borrowedPasses[raster.id].sideEffect = borrowedPasses[compute.id].sideEffect = true;
    borrowedPasses[raster.id].writes = {borrowed.ResourceVersions().Advance(rasterScratch)};
    borrowedPasses[compute.id].writes = {borrowed.ResourceVersions().Advance(computeScratch)};
    assert(borrowed.CompileDeclaredStructure({}).schedule.unresolved.empty());
    std::string error;
    assert(borrowed.CompileSubmissions(error));
    const std::vector<GraphTransientStorage> sharedClass{{rasterScratch.id, image}, {computeScratch.id, image}};
    assert(borrowed.PlanTransientStorage(sharedClass).allocations.size() == 2);
    const auto serial = borrowed.PlanTransientStorage(sharedClass, GraphPreparedBindings::RecordingMode::BorrowedEncoder);
    assert(serial.allocations.size() == 1 && serial.owners[computeScratch.id] == rasterScratch.id);
    assert(borrowed.Plan().batches.back().queue == QueueRole::Compute);
    std::cout << "PASS shared graph schedule: version branches, clears, dead passes, side effects and cycles\n";
}
