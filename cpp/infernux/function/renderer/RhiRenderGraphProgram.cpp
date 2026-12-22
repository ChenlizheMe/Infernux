#include "RhiRenderGraphProgram.h"

namespace infernux
{

bool RhiRenderGraphProgram::CompilePrepared(rhi::DeviceId device, GraphResourceHandle output,
                                            const GraphPreparedBindings &bindings, std::string &error)
{
    m_compiled = false;
    error.clear();
    if (!ValidatePreparedDevice(device, error) || !CompilePlan(output, error))
        return false;
    if (bindings.allocate && !bindings.allocate()) {
        error = "Could not allocate transient render graph resources";
        return false;
    }
    try {
        CompileRasterPasses(bindings.rasterAttachmentBindings, bindings.rasterImage);
    } catch (const std::invalid_argument &invalid) {
        error = invalid.what();
        return false;
    }
    if (bindings.bindRaster) {
        for (const auto pass : m_structure.Result().schedule.order) {
            if (const auto *raster = FindRasterPass(pass); raster && !bindings.bindRaster(pass, *raster)) {
                error = "Could not bind raster attachments for '" + Pass(pass).name + "'";
                return false;
            }
        }
    }
    PrepareDeclaredSynchronization(bindings.storage);
    m_fixedBufferBarriers.clear();
    if (bindings.recording == GraphPreparedBindings::RecordingMode::BorrowedEncoder) {
        m_ownership = {};
        m_batchUploads.clear();
        m_external.clear();
        m_concurrent.clear();
        IndexSynchronizationPasses();
        if (bindings.fixedBorrowedBuffers) {
            std::vector<GraphResourceState> states(m_versions.Size());
            m_fixedBufferBarriers.resize(m_declarations.size());
            for (auto &pass : m_passes)
                CompileBorrowedComputeBarriers(pass, bindings.fixedBorrowedBuffers, states,
                                               m_fixedBufferBarriers[pass.id]);
            CompileBatchUploads([&](uint32_t binding) { return m_resources[binding].imported; });
        }
        m_compiled = true;
        return true;
    }
    std::vector<GraphQueueResource> resources;
    resources.reserve(m_resources.size());
    for (uint32_t id = 0; id < m_resources.size(); ++id) {
        const auto &resource = m_resources[id];
        resources.push_back({resource.name, m_initialStates[id],
                             resource.imported || resource.type == GraphResourceType::RendererList,
                             resource.concurrentQueueSharing});
    }
    m_compiled = CompileSynchronization(resources, error, bindings.supportsStages);
    return m_compiled;
}

bool RhiRenderGraphProgram::ValidatePreparedDevice(rhi::DeviceId device, std::string &error) const
{
    if (device == rhi::InvalidDeviceId) {
        error = "Graph has no owning render device";
        return false;
    }
    if (m_resources.size() != m_versions.Size()) {
        error = "Graph has resources without a storage declaration";
        return false;
    }
    for (size_t id = 0; id < m_passDeclarations.size(); ++id) {
        const auto &pass = m_passDeclarations[id];
        if (pass.device != device) {
            error = "Pass '" + pass.name + "' belongs to a different device";
            return false;
        }
        for (const auto &read : m_declarations[id].reads) {
            const auto *attachment = m_persistentTextures.Find(read.resource.id);
            if (attachment && attachment->attachment == GraphTextureAttachment::Depth &&
                (read.usage & GraphResourceUsage::ShaderRead) != GraphResourceUsage::None &&
                !attachment->generation->description.sampledDepth) {
                error =
                    "RenderTexture depth sampling requires sampled_depth=True: " + m_resources[read.resource.id].name;
                return false;
            }
        }
    }
    for (const auto &resource : m_resources) {
        if (resource.device != device) {
            error = "Resource '" + resource.name + "' belongs to a different device";
            return false;
        }
    }
    return true;
}

bool RhiRenderGraphProgram::CompilePlan(GraphResourceHandle output, std::string &error)
{
    const auto &schedule = CompileDeclaredStructure(output).schedule;
    if (!schedule.unresolved.empty()) {
        error = "Render graph contains a dependency cycle";
        for (const auto pass : schedule.unresolved)
            error += "\n  [" + std::to_string(pass) + "] " + Pass(pass).name;
        return false;
    }
    return CompileSubmissions(error);
}

const RenderGraphStructure &RhiRenderGraphProgram::CompileDeclaredStructure(GraphResourceHandle output)
{
    for (auto &pass : m_declarations) {
        pass.writesObservableResource = std::any_of(pass.writes.begin(), pass.writes.end(), [&](const auto &write) {
            const auto id = write.resource.id;
            return id < m_resources.size() && m_resources[id].observableWrites && !m_resources[id].graphLocalBuffer;
        });
    }
    for (const auto &[pass, raster] : m_rasterDeclarations) {
        for (auto &read : m_declarations[pass].reads) {
            if ((read.usage & GraphResourceUsage::AttachmentDependency) == GraphResourceUsage::None)
                continue;
            const auto follows = [&](GraphResourceHandle target) {
                return target.id == read.resource.id && target.version == read.resource.version + 1;
            };
            // Keep the order against the previous version even for complete overwrites.
            read.retainProducer = !raster.OverwritesContents(follows, true);
        }
    }
    return m_structure.Compile(m_declarations, output, m_versions.Size(), m_dependencies);
}

bool RhiRenderGraphProgram::CompileSubmissions(std::string &error)
{
    const auto &schedule = m_structure.Result().schedule;
    std::vector<GraphSubmissionPass> passes(m_passDeclarations.size());
    bool groupComputeScopes = false;
    for (const auto pass : schedule.order) {
        const auto &declaration = m_passDeclarations[pass];
        const auto &accesses = m_declarations[pass];
        rhi::PipelineStage waitStages = rhi::PipelineStage::None;
        if (declaration.waitStages) {
            waitStages = *declaration.waitStages;
        } else {
            for (const auto &read : accesses.reads)
                waitStages = waitStages | read.stages;
            if (waitStages == rhi::PipelineStage::None)
                waitStages = DefaultWaitStages(declaration.type);
        }
        passes[pass] = {declaration.name,
                        declaration.device,
                        PassQueue(pass),
                        declaration.domain,
                        declaration.view,
                        waitStages,
                        accesses.submissionBoundary,
                        declaration.computeScope};
        groupComputeScopes |= declaration.computeScope != UINT32_MAX;
    }
    if (!CompileRenderGraphSubmissions(schedule, m_versions.Size(), passes,
                                       groupComputeScopes ? &m_declarations : nullptr, m_ranges, m_plan, error)) {
        m_resourceAccesses.clear();
        return false;
    }
    SummarizeRenderGraphAccesses(m_declarations, schedule, m_plan, m_ranges, m_versions.Size(), m_resourceAccesses);
    return true;
}

void RhiRenderGraphProgram::CompileRasterPasses(size_t attachmentBindings,
                                                const GraphPreparedBindings::ResolveRasterImage &resolve)
{
    ResetRasterPasses(m_declarations.size(), attachmentBindings);
    const auto &order = m_structure.Result().schedule.order;
    for (uint32_t position = 0; position < order.size(); ++position) {
        const auto pass = order[position];
        if (Pass(pass).type != GraphPassType::Raster || !FindRasterDeclaration(pass))
            continue;
        try {
            CompileDeclaredRasterPass(pass, position, resolve);
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument(Pass(pass).name + ": " + error.what());
        }
    }
}

void RhiRenderGraphProgram::CompileDeclaredRasterPass(uint32_t pass, uint32_t position,
                                                      const GraphPreparedBindings::ResolveRasterImage &resolve)
{
    const auto *raster = FindRasterDeclaration(pass);
    if (!raster)
        return;
    auto description = raster->description;
    std::array<GraphRasterImage, rhi::RasterPassDescription::MaxColorTargets> colors;
    if (raster->colors.size() > colors.size())
        throw std::invalid_argument("Too many raster color attachments");
    const auto &depthTarget = raster->Depth();
    const auto &resolveTarget = raster->resolveOutput;
    const bool hasDepth = depthTarget.resource.IsValid();
    const bool hasResolve = resolveTarget.resource.IsValid();
    if ((!raster->colors.empty() || hasDepth || hasResolve) && !resolve)
        throw std::invalid_argument("Raster attachments have no image binding resolver");
    description.colorCount = static_cast<uint32_t>(raster->colors.size());
    for (uint32_t slot = 0; slot < description.colorCount; ++slot) {
        const auto &target = raster->colors[slot];
        if (!target.resource.IsValid())
            throw std::invalid_argument("Invalid raster color attachment");
        colors[slot] = resolve(target);
    }
    description.depth.readOnly = raster->DepthReadOnly();
    const auto depth = hasDepth ? resolve(depthTarget) : GraphRasterImage{};
    const auto resolveImage = hasResolve ? resolve(resolveTarget) : GraphRasterImage{};
    CompileRasterPass(pass, position, description, colors, hasDepth ? &depth : nullptr,
                      hasResolve ? &resolveImage : nullptr);
}

void RhiRenderGraphProgram::CompileRasterPass(
    uint32_t pass, uint32_t position, rhi::RasterPassDescription description,
    const std::array<GraphRasterImage, rhi::RasterPassDescription::MaxColorTargets> &colors,
    const GraphRasterImage *depth, const GraphRasterImage *resolve)
{
    if (!description.colorCount && !depth && !resolve)
        return;
    rhi::GraphicsRenderingSignature signature;
    signature.colorFormatCount = description.colorCount;
    signature.samples = description.colorCount ? colors.front().samples
                        : depth                ? depth->samples
                                               : rhi::SampleCount::One;
    if (description.colorCount > colors.size())
        throw std::invalid_argument("Too many raster color attachments");
    const auto checkAttachment = [&](const GraphRasterImage &image) {
        if (image.width < description.width || image.height < description.height)
            throw std::invalid_argument("Raster pass exceeds its attachment extent");
        if (image.samples != signature.samples)
            throw std::invalid_argument("Raster pass mixes attachment sample counts");
    };
    const auto store = [&](const GraphRasterImage &image, bool replacesContents) {
        const auto &lifetime = m_structure.Result().lifetimes[image.resource];
        const bool overwritten = GraphOverwritesAttachment(replacesContents, {description.width, description.height},
                                                           {image.width, image.height});
        return GraphCanDiscardAttachmentStore(lifetime.first, lifetime.last, position, overwritten,
                                              image.transient && !lifetime.firstUseReadsContents)
                   ? rhi::AttachmentStore::Discard
                   : rhi::AttachmentStore::Store;
    };
    for (uint32_t slot = 0; slot < description.colorCount; ++slot) {
        const auto &image = colors[slot];
        checkAttachment(image);
        auto &attachment = description.colors[slot];
        attachment.view = image.view;
        attachment.format = signature.colorFormats[slot] = image.format;
        attachment.store = store(image, attachment.load != rhi::AttachmentLoad::Load);
    }
    if (depth) {
        checkAttachment(*depth);
        auto &attachment = description.depth;
        attachment.view = depth->view;
        attachment.format = signature.depthFormat = depth->format;
        if (rhi::IsStencilFormat(depth->format))
            signature.stencilFormat = depth->format;
        attachment.store = store(*depth, !attachment.readOnly && attachment.load == rhi::AttachmentLoad::Clear);
    }
    if (resolve) {
        const auto &source = colors.front();
        if (description.colorCount != 1 || source.samples == rhi::SampleCount::One ||
            resolve->samples != rhi::SampleCount::One || resolve->format != source.format ||
            resolve->width != source.width || resolve->height != source.height)
            throw std::invalid_argument("Incompatible multisampled color resolve attachment");
        description.colors.front().resolve = resolve->view;
    }
    if (!signature.IsValid())
        throw std::invalid_argument("Invalid raster attachment formats");
    m_rasterByPass[pass] = static_cast<uint32_t>(m_rasterPasses.size());
    m_rasterPasses.push_back({description, signature});

    const auto track = [&](const GraphRasterImage &image, uint32_t slot, GraphRasterAttachmentUse::Kind kind) {
        if (image.binding != UINT32_MAX)
            m_rasterUses[image.binding].push_back({pass, slot, kind});
    };
    using Kind = GraphRasterAttachmentUse::Kind;
    for (uint32_t slot = 0; slot < description.colorCount; ++slot)
        track(colors[slot], slot, Kind::Color);
    if (depth)
        track(*depth, 0, Kind::Depth);
    if (resolve)
        track(*resolve, 0, Kind::Resolve);
}

void RhiRenderGraphProgram::PrepareDeclaredSynchronization(const std::function<uint32_t(uint32_t)> &resolveStorage)
{
    const auto &structure = m_structure.Result();
    const auto &order = structure.schedule.order;
    m_passes.clear();
    m_passes.reserve(order.size());
    GraphSchedulePass group;
    for (size_t position = 0; position < order.size();) {
        const auto head = order[position];
        const auto end = m_ranges.byPass[head].end;
        auto &sync = m_passes.emplace_back();
        sync.id = head;
        sync.name = m_passDeclarations[head].name;
        if (end == position + 1) {
            const auto *raster = FindRasterDeclaration(head);
            const auto depth = raster && raster->DepthReadOnly() ? raster->depthInput.resource : GraphResourceHandle{};
            LowerGraphQueuePass(sync, m_declarations[head], resolveStorage, depth, structure.lifetimes);
        } else {
            group.queue = m_declarations[head].queue;
            group.reads.clear();
            group.writes.clear();
            VisitRecordingPasses(head, [&](uint32_t pass) {
                const auto &use = m_declarations[pass];
                group.reads.insert(group.reads.end(), use.reads.begin(), use.reads.end());
                group.writes.insert(group.writes.end(), use.writes.begin(), use.writes.end());
            });
            LowerGraphQueuePass(sync, group, resolveStorage, {}, structure.lifetimes);
        }
        position = end;
    }
}

void RhiRenderGraphProgram::IndexSynchronizationPasses()
{
    m_synchronizationByPass.assign(m_ranges.byPass.size(), UINT32_MAX);
    for (uint32_t index = 0; index < m_passes.size(); ++index)
        m_synchronizationByPass[m_passes[index].id] = index;
}

bool RhiRenderGraphProgram::CompileSynchronization(const std::vector<GraphQueueResource> &resources, std::string &error,
                                                   const GraphQueueStageSupport &supportsStages)
{
    m_external.clear();
    m_external.reserve(resources.size());
    m_concurrent.clear();
    m_concurrent.reserve(resources.size());
    for (const auto &resource : resources) {
        m_external.push_back(resource.external);
        m_concurrent.push_back(resource.concurrent);
    }
    IndexSynchronizationPasses();
    for (auto &pass : m_passes)
        PrepareGraphQueuePass(pass);
    CompileBatchUploads([&](uint32_t binding) { return resources[binding].external; });
    return CompileGraphQueueOwnership(m_passes, resources, m_topology, m_plan, m_ownership, error, supportsStages);
}

template <typename IsExternal> void RhiRenderGraphProgram::CompileBatchUploads(const IsExternal &isExternal)
{
    m_batchUploads.clear();
    m_batchUploads.resize(m_plan.batches.size());
    std::unordered_map<uint32_t, size_t> positions;
    for (const auto &batch : m_plan.batches) {
        auto &uploads = m_batchUploads[batch.index];
        positions.clear();
        const auto add = [&](uint32_t binding, rhi::PipelineStage stages) {
            const auto [entry, inserted] = positions.try_emplace(binding, uploads.size());
            if (inserted)
                uploads.push_back({binding, stages});
            else
                uploads[entry->second].stages = uploads[entry->second].stages | stages;
        };
        for (const auto pass : batch.workItems) {
            const auto *synchronization = FindSynchronization(pass);
            if (!synchronization)
                continue;
            for (const auto &access : synchronization->accesses) {
                const auto binding = access.binding == UINT32_MAX ? access.resource : access.binding;
                if ((access.present || access.access != rhi::Access::None) && isExternal(binding))
                    add(binding, access.stages);
            }
        }
    }
}

} // namespace infernux
