// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// GPU spatial query batch preparation: pair penetration, raycasts, volume overlaps, closest points, and shape casts.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu
{
using namespace detail;

InxPhyGpuPairQuery::InxPhyGpuPairQuery(rhi::ComputeHost &host, ShaderCodeTarget target)
{
    StepBuilder builder(host, target, 1);
    const auto data = builder.Slot(9 * 4, BufferUsageFlags::TransferDestination);
    // One EPA worker. Two records per vertex, then its faces and separate horizon indices.
    const auto scratch = builder.Slot((2 * 101 + 1158) * 4);
    const auto horizon = builder.Slot(512);
    const auto result = builder.Slot(3 * 4, BufferUsageFlags::TransferSource);
    auto dispatch = builder.Dispatch("pair_query", "compute_penetration", 1,
                                     {{0, data, R}, {1, scratch, W}, {2, horizon, W}, {3, result, W, true}});
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> buffers;
    for (const auto &slot : builder.slots) {
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, slot.allocation);
        if (!buffer)
            throw std::runtime_error("Could not allocate inxphygpu pair query storage");
        buffers.push_back(std::move(buffer));
    }
    m_dispatch = BindDispatch(std::move(dispatch), buffers);
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuPairQuery::Prepare(rhi::ComputeHost &host,
                                                                       const std::vector<ModelWords> &data)
{
    const auto bytes = data.size() * sizeof(ModelWords);
    auto &input = m_dispatch.buffers[0];
    if (bytes > input->GetByteSize()) {
        auto desc = input->GetDesc();
        desc.elementCount = bytes / sizeof(uint32_t);
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, desc);
        if (!buffer)
            throw std::runtime_error("Could not allocate inxphygpu pair geometry");
        input = std::move(buffer);
    }
    auto dispatch = m_dispatch;
    dispatch.proof->reads.front().byteSize = bytes;
    std::vector<rhi::ComputeBufferUpdate> updates(1);
    auto &upload = updates.front();
    upload.buffer = input;
    upload.data.resize(bytes);
    std::memcpy(upload.data.data(), data.data(), bytes);
    return rhi::PrepareComputeBatch(host, std::move(updates), {std::move(dispatch)},
                                    {{m_dispatch.buffers[3], 0, 3 * sizeof(ModelVector)}});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PrepareRays(bool publish, std::vector<rhi::ComputeBufferUpdate> updates) const
{
    if (!m_rays.hits)
        throw std::logic_error("inxphygpu step has no ray query layout");
    std::vector<rhi::ComputeBufferRead> reads;
    if (publish)
        reads.push_back({m_rays.hits, 0, m_rays.hits->GetByteSize()});
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, std::move(updates), m_rayWork, std::move(reads));
}

InxPhyGpuPreparedRayBatch
InxPhyGpuStep::PreparePublishedRays(const PhysicsGpuPoseSource &source, uint32_t rayCount, bool publish,
                                    std::vector<rhi::ComputeBufferUpdate> updates,
                                    const InxPhyGpuDeviceRays *deviceRays, const PhysicsDeviceRayOutputs *outputs,
                                    uint32_t allHitCapacity, const std::vector<InxPhyGpuRay> *hostRays) const
{
    auto host = m_work->GetRecipe().GetHost();
    return m_publishedRays.Prepare(host, source, rayCount, publish, std::move(updates), deviceRays, outputs,
                                   allHitCapacity, hostRays);
}

void InxPhyGpuPublishedRayQuery::AppendGeometry(std::vector<rhi::ComputeDispatchDesc> &dispatches,
                                                const PhysicsGpuPoseSource &source) const
{
    if (!m_geometry.kernel)
        return;
    constexpr auto wordsPerRow = PhysicsGpuPoseSource::RowWords;
    const uint64_t maxRows = UINT32_MAX / wordsPerRow;
    constexpr uint64_t rowBytes = PhysicsGpuPoseSource::RowBytes;
    if (!source.states || source.bodyCount != m_bodyCount || source.firstRow > maxRows ||
        source.bodyCount > maxRows - source.firstRow ||
        (source.firstRow + source.bodyCount) * rowBytes > source.states->GetByteSize())
        throw std::invalid_argument("inxphygpu query requires a complete published body slot range");
    auto &geometry = dispatches.emplace_back(m_geometry);
    geometry.groupCountY = 1;
    geometry.buffers[2] = source.states;
    geometry.proof->reads[1] = {2, source.firstRow * rowBytes, source.bodyCount * rowBytes};
    geometry.proof->writes.front().byteSize = 4 * sizeof(ModelVector) * m_geometryCount;
}

InxPhyGpuPreparedBodyBounds InxPhyGpuStep::PreparePublishedBodyBounds(const PhysicsGpuPoseSource &source,
                                                                      const ModelVector &minimum,
                                                                      const ModelVector &maximum, uint32_t layers,
                                                                      bool triggers) const
{
    auto host = m_work->GetRecipe().GetHost();
    return m_publishedRays.PrepareBodyBounds(host, source, minimum, maximum, layers, triggers, {});
}

InxPhyGpuPreparedBodyBounds
InxPhyGpuPublishedRayQuery::PrepareBodyBounds(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source,
                                              const ModelVector &minimum, const ModelVector &maximum, uint32_t layers,
                                              bool triggers, std::vector<rhi::ComputeBufferUpdate> updates) const
{
    if (!m_selectBounds.kernel)
        return {};
    const ModelWords settings{m_geometryCount, 0, 0, static_cast<uint32_t>(source.firstRow)};
    auto &frame = updates.emplace_back(rhi::ComputeBufferUpdate{m_settings, 0, std::vector<uint8_t>(sizeof(settings))});
    std::memcpy(frame.data.data(), settings.data(), sizeof(settings));
    const ModelWords filter{static_cast<uint32_t>(m_bodyBoundsRows->size()), layers, static_cast<uint32_t>(triggers),
                            0};
    auto &request = updates.emplace_back(
        rhi::ComputeBufferUpdate{m_boundsRequest, 0, std::vector<uint8_t>(2 * sizeof(ModelVector) + sizeof(filter))});
    std::memcpy(request.data.data(), minimum.data(), sizeof(ModelVector));
    std::memcpy(request.data.data() + sizeof(ModelVector), maximum.data(), sizeof(ModelVector));
    std::memcpy(request.data.data() + 2 * sizeof(ModelVector), filter.data(), sizeof(filter));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    AppendGeometry(dispatches, source);
    dispatches.push_back(m_selectBounds);
    return {rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches),
                                     {{m_boundsMask, 0, m_boundsMask->GetByteSize()}}),
            m_bodyBoundsRows};
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PreparePublishedClosestPoint(const PhysicsGpuPoseSource &source, const ModelVector &point,
                                            uint32_t first, uint32_t end, bool closedMesh) const
{
    auto host = m_work->GetRecipe().GetHost();
    return m_publishedRays.PrepareClosestPoint(host, source, point, first, end, closedMesh, {});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuPublishedRayQuery::PrepareClosestPoint(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source,
                                                const ModelVector &point, uint32_t first, uint32_t end, bool closedMesh,
                                                std::vector<rhi::ComputeBufferUpdate> updates) const
{
    const ModelWords settings{m_geometryCount, 0, 0, static_cast<uint32_t>(source.firstRow)};
    auto &frame = updates.emplace_back(rhi::ComputeBufferUpdate{m_settings, 0, std::vector<uint8_t>(sizeof(settings))});
    std::memcpy(frame.data.data(), settings.data(), sizeof(settings));
    const ModelWords target{first, end, static_cast<uint32_t>(closedMesh), 0};
    auto &request = updates.emplace_back(
        rhi::ComputeBufferUpdate{m_closestRequest, 0, std::vector<uint8_t>(sizeof(point) + sizeof(target))});
    std::memcpy(request.data.data(), point.data(), sizeof(point));
    std::memcpy(request.data.data() + sizeof(point), target.data(), sizeof(target));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    AppendGeometry(dispatches, source);
    dispatches.push_back(m_closest);
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches),
                                    {{m_closestResult, 0, sizeof(ModelVector)}});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuPublishedRayQuery::PrepareOverlap(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source,
                                           const InxPhyGpuQueryVolume &query,
                                           std::vector<rhi::ComputeBufferUpdate> updates) const
{
    if (!m_overlap.kernel || !query.layers)
        return {};
    const ModelWords settings{m_geometryCount, 0, 0, static_cast<uint32_t>(source.firstRow)};
    auto &frame = updates.emplace_back(rhi::ComputeBufferUpdate{m_settings, 0, std::vector<uint8_t>(sizeof(settings))});
    std::memcpy(frame.data.data(), settings.data(), sizeof(settings));
    const ModelWords filter{m_geometryCount, query.layers, static_cast<uint32_t>(query.triggers), query.type};
    auto &request = updates.emplace_back(rhi::ComputeBufferUpdate{
        m_overlapRequest, 0, std::vector<uint8_t>(sizeof(query.pose) + sizeof(query.size) + sizeof(filter))});
    std::memcpy(request.data.data(), &query.pose, sizeof(query.pose));
    std::memcpy(request.data.data() + sizeof(query.pose), query.size.data(), sizeof(query.size));
    std::memcpy(request.data.data() + sizeof(query.pose) + sizeof(query.size), filter.data(), sizeof(filter));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    AppendGeometry(dispatches, source);
    dispatches.push_back(m_overlap);
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches),
                                    {{m_overlapMask, 0, m_overlapMask->GetByteSize()}});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PreparePublishedOverlap(const PhysicsGpuPoseSource &source, const InxPhyGpuQueryVolume &volume) const
{
    auto host = m_work->GetRecipe().GetHost();
    return m_publishedRays.PrepareOverlap(host, source, volume, {});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PreparePublishedShapeCast(ShaderCodeTarget target, const PhysicsGpuPoseSource &source,
                                         const InxPhyGpuQueryVolume &volume, const ModelVector &direction,
                                         float maximum, const std::vector<ModelWords> &exclusions,
                                         const std::function<uint32_t(uint32_t)> &bodyId) const
{
    auto host = m_work->GetRecipe().GetHost();
    return m_publishedRays.PrepareShapeCast(host, target, source, volume, direction, maximum, exclusions, bodyId, {});
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuPublishedRayQuery::PrepareShapeCast(
    rhi::ComputeHost &host, ShaderCodeTarget target, const PhysicsGpuPoseSource &source,
    const InxPhyGpuQueryVolume &volume, const ModelVector &direction, float maximum,
    const std::vector<ModelWords> &exclusions, const std::function<uint32_t(uint32_t)> &bodyId,
    std::vector<rhi::ComputeBufferUpdate> updates) const
{
    struct Parameters
    {
        ModelPose originLimit;
        ModelVector size, direction;
        ModelWords filter;
    };
    if (!m_overlap.kernel || !volume.layers)
        return {};
    Parameters request{volume.pose,
                       volume.size,
                       direction,
                       {m_geometryCount, volume.layers,
                        static_cast<uint32_t>(volume.triggers) | (exclusions.empty() ? 0u : 2u), volume.type}};
    request.originLimit.position[3] = maximum;
    const auto allocate = [&](uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None) {
        auto buffer = ComputeBuffer::TryCreatePrivate(host, {words, ComputeScalarType::UInt32, 1, usage});
        if (!buffer)
            throw std::runtime_error("Could not allocate inxphygpu shape cast storage");
        return buffer;
    };
    // Stable body IDs follow the request and the optional per-row exclusion bits.
    const uint64_t identityOffset = sizeof(Parameters) + sizeof(ModelWords) * ((uint64_t{m_geometryCount} + 127) / 128);
    const uint64_t identityBytes = sizeof(ModelWords) * ((uint64_t{m_geometryCount} + 3) / 4);
    if (!m_shapeCast.kernel) {
        constexpr uint32_t workers = 16, records = 2 * 101 + 1158, horizon = 512;
        const auto result =
            allocate(sizeof(InxPhyGpuShapeCastHit) / sizeof(uint32_t), BufferUsageFlags::TransferSource);
        ComputeDispatchDesc dispatch;
        // The accepted geometry prefix is shared by overlaps and casts.
        dispatch.buffers.assign(m_overlap.buffers.begin(), m_overlap.buffers.begin() + 4);
        dispatch.buffers.emplace_back();
        dispatch.buffers.push_back(result);
        dispatch.buffers.push_back(allocate(workers * records * 4));
        dispatch.buffers.push_back(allocate(workers * horizon));
        dispatch.bufferAccesses = {R, R, R, R, R, W, W, W};
        dispatch.proof.emplace();
        dispatch.proof->reads.assign(m_overlap.proof->reads.begin(), m_overlap.proof->reads.begin() + 4);
        dispatch.proof->reads.push_back({4, identityOffset, identityBytes});
        dispatch.proof->reads.push_back({4, 0, sizeof(Parameters)});
        dispatch.proof->writes.push_back({5, 0, result->GetByteSize()});
        StepBuilder builder(host, target, 1);
        dispatch.kernel = builder.Kernel("shape_cast", "cast_scene_shapes", {0, 1, 2, 3, 4, 5, 6, 7});
        m_shapeCast = std::move(dispatch);
    }
    // Clone worlds share numerical buffers, but each owns different public IDs.
    auto &requestBuffer = m_shapeCastRequests[source.firstRow];
    if (!requestBuffer)
        requestBuffer =
            allocate((identityOffset + identityBytes) / sizeof(uint32_t), BufferUsageFlags::TransferDestination);
    if (!requestBuffer->GetLastWriteSubmission().IsValid()) {
        auto &identity = updates.emplace_back(
            ComputeBufferUpdate{requestBuffer, identityOffset, std::vector<uint8_t>(identityBytes)});
        for (uint32_t row = 0; row < m_geometryCount; ++row) {
            const uint32_t id = bodyId(row);
            std::memcpy(identity.data.data() + row * sizeof(id), &id, sizeof(id));
        }
    }
    auto cast = m_shapeCast;
    cast.buffers[4] = requestBuffer;
    const size_t requestBytes = sizeof(request) + exclusions.size() * sizeof(ModelWords);
    cast.proof->reads.back().byteSize = requestBytes;
    auto &parameters =
        updates.emplace_back(ComputeBufferUpdate{cast.buffers[4], 0, std::vector<uint8_t>(requestBytes)});
    std::memcpy(parameters.data.data(), &request, sizeof(request));
    if (!exclusions.empty())
        std::memcpy(parameters.data.data() + sizeof(request), exclusions.data(),
                    exclusions.size() * sizeof(ModelWords));
    const ModelWords settings{m_geometryCount, 0, 0, static_cast<uint32_t>(source.firstRow)};
    auto &frame = updates.emplace_back(ComputeBufferUpdate{m_settings, 0, std::vector<uint8_t>(sizeof(settings))});
    std::memcpy(frame.data.data(), settings.data(), sizeof(settings));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    AppendGeometry(dispatches, source);
    const auto result = cast.buffers[5];
    dispatches.push_back(std::move(cast));
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches),
                                    {{result, 0, sizeof(InxPhyGpuShapeCastHit)}});
}

std::vector<uint32_t> ReadInxPhyGpuSelection(const rhi::PreparedComputeBatch &packet, uint32_t count)
{
    std::vector<uint32_t> mask((uint64_t{count} + 31) / 32);
    packet.Readback(0)->ReadInto(mask.data(), mask.size() * sizeof(uint32_t));
    std::vector<uint32_t> matches;
    for (size_t word = 0; word < mask.size(); ++word) {
        auto row = word * 32;
        for (auto bits = mask[word]; bits != 0; bits >>= 1, ++row)
            if (bits & 1u)
                matches.push_back(static_cast<uint32_t>(row));
    }
    return matches;
}

std::vector<uint32_t> InxPhyGpuPreparedBodyBounds::ReadMatchingRows() const
{
    if (!packet)
        return {};
    auto matches = ReadInxPhyGpuSelection(*packet, static_cast<uint32_t>(rows->size()));
    for (auto &index : matches)
        index = (*rows)[index];
    return matches;
}

void InxPhyGpuPublishedRayQuery::EnsureRayWork(rhi::ComputeHost &host,
                                               std::vector<rhi::ComputeBufferUpdate> &updates) const
{
    if (!m_lazyRays)
        return;
    std::lock_guard<std::mutex> lock(m_lazyRays->mutex);
    if (!m_lazyRays->built) {
        PhysicsRayIndex index = m_lazyRays->prebuiltIndex ? std::move(*m_lazyRays->prebuiltIndex)
                                                          : BuildRayIndexFromLazySource(*m_lazyRays->source);
        m_lazyRays->prebuiltIndex.reset();
        m_lazyRays->source.reset();

        const auto allocate = [&](uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None) {
            auto buffer = ComputeBuffer::TryCreatePrivate(
                host, {std::max<uint64_t>(1u, words), ComputeScalarType::UInt32, 1, BufferUsageFlags::Storage | usage});
            if (!buffer)
                throw std::runtime_error("Could not allocate inxphygpu lazy ray query storage");
            return buffer;
        };

        const auto inputRows = m_lazyRays->layout.sharedRays ? 1u : 1u;
        m_inputs = allocate(12 * uint64_t{m_capacity} * inputRows, BufferUsageFlags::TransferDestination);
        auto dummyHits = allocate(8, BufferUsageFlags::TransferSource);
        m_inputSettings = allocate(8, BufferUsageFlags::TransferDestination);
        m_outputSettings = allocate(8, BufferUsageFlags::TransferDestination);

        const uint64_t nodeWords = std::max<size_t>(1u, index.records.size()) * 4u;
        m_lazyRays->nodesBuffer = allocate(nodeWords, BufferUsageFlags::TransferDestination);
        m_lazyRays->nodesUpload.assign(nodeWords * sizeof(uint32_t), 0u);
        if (!index.records.empty()) {
            std::memcpy(m_lazyRays->nodesUpload.data(), index.records.data(),
                        index.records.size() * sizeof(RayIndexWord));
        }

        StepBuilder b(host, m_lazyRays->shaderTarget, 1);
        std::vector<std::shared_ptr<ComputeBuffer>> lazyBuffers;
        const auto importBuffer = [&](const std::shared_ptr<ComputeBuffer> &buf) {
            const auto slot = static_cast<uint32_t>(b.slots.size());
            b.slots.push_back({buf->GetDesc(), {}, false});
            lazyBuffers.push_back(buf);
            return slot;
        };
        const auto importPlaceholderSlot = [&](uint64_t words) {
            const auto slot = b.Slot(words);
            lazyBuffers.push_back(nullptr);
            return slot;
        };

        const uint32_t geometryCount = m_lazyRays->geometryCount;
        const uint32_t boundsSlot = importBuffer(m_lazyRays->localBounds);
        const uint32_t framesSlot = importBuffer(m_lazyRays->geometryFrames);
        const uint32_t shapesSlot = importBuffer(m_lazyRays->collisionShapes);
        const uint32_t metadataSlot = importBuffer(m_lazyRays->rayMetadata);
        const uint32_t dataSlot = importBuffer(m_lazyRays->convexData);
        const uint32_t querySlot = importBuffer(m_settings);
        const uint32_t inputsSlot = importBuffer(m_inputs);
        const uint32_t hitsSlot = importBuffer(dummyHits);
        const uint32_t nodesSlot = importBuffer(m_lazyRays->nodesBuffer);
        const uint32_t rayBoundsSlot = importPlaceholderSlot(8 * uint64_t{std::max(1u, index.nodeCount)});
        const uint32_t inputSettingsSlot = importBuffer(m_inputSettings);
        const uint32_t outputSettingsSlot = importBuffer(m_outputSettings);

        const auto describeFrames = [&](ComputeWorkDispatch &dispatch) {
            if (geometryCount == 0)
                return;
            for (auto &binding : dispatch.bindings)
                if (binding.range.slot == framesSlot)
                    binding.range.byteSize = uint64_t{geometryCount} * 4 * sizeof(ModelVector);
        };

        std::vector<ComputeWorkDispatch> rawRayWork;
        if (index.refitSubtrees != 0) {
            m_lazyRays->refitSubtreesWords = {geometryCount, 0u, 0u, 0u};
            m_lazyRays->refitSubtreesBuffer = allocate(4, BufferUsageFlags::TransferDestination);
            const uint32_t subSlot = importBuffer(m_lazyRays->refitSubtreesBuffer);
            rawRayWork.push_back(b.Dispatch("ray_bvh_refit", "refit_ray_bvh", index.refitSubtrees,
                                            {{0, subSlot, R},
                                             {1, boundsSlot, R},
                                             {2, nodesSlot, R},
                                             {3, rayBoundsSlot, RW, !index.refitRoot},
                                             {4, framesSlot, R}},
                                            true));
            describeFrames(rawRayWork.back());
            if (index.refitRoot) {
                m_lazyRays->refitRootWords = {geometryCount, index.refitSubtrees, 0u, 0u};
                m_lazyRays->refitRootBuffer = allocate(4, BufferUsageFlags::TransferDestination);
                const uint32_t rootSlot = importBuffer(m_lazyRays->refitRootBuffer);
                rawRayWork.push_back(b.Dispatch("ray_bvh_refit", "refit_ray_bvh", 1,
                                                {{0, rootSlot, R},
                                                 {1, boundsSlot, R},
                                                 {2, nodesSlot, R},
                                                 {3, rayBoundsSlot, RW, true},
                                                 {4, framesSlot, R}},
                                                true));
                describeFrames(rawRayWork.back());
            }
        }

        const auto trace = [&](const char *entry, uint32_t count) {
            auto dispatch = b.Dispatch("ray_queries", entry, count,
                                       {{0, querySlot, R},
                                        {1, inputsSlot, R},
                                        {2, framesSlot, R},
                                        {3, shapesSlot, R},
                                        {4, metadataSlot, R},
                                        {5, dataSlot, R},
                                        {7, hitsSlot, W, true},
                                        {8, nodesSlot, R},
                                        {9, rayBoundsSlot, R}});
            describeFrames(dispatch);
            return dispatch;
        };
        rawRayWork.push_back(trace("raycast_worlds", m_capacity));

        m_rayWork.reserve(rawRayWork.size());
        for (auto &dispatch : rawRayWork)
            m_rayWork.push_back(BindDispatch(std::move(dispatch), lazyBuffers));
        m_traceAll = BindDispatch(trace("raycast_world_all", 1), lazyBuffers);
        m_pack = BindDispatch(
            b.Dispatch(
                "ray_queries", "pack_scene_rays", m_capacity,
                {{10, inputSettingsSlot, R}, {11, inputsSlot, R}, {12, inputsSlot, R}, {13, inputsSlot, W, true}}),
            lazyBuffers);
        m_project = BindDispatch(b.Dispatch("ray_queries", "project_scene_hits", m_capacity,
                                            {{14, outputSettingsSlot, R},
                                             {1, inputsSlot, R},
                                             {15, hitsSlot, R},
                                             {16, hitsSlot, W, true},
                                             {17, hitsSlot, W, true},
                                             {18, hitsSlot, W, true},
                                             {19, hitsSlot, W, true}}),
                                 lazyBuffers);
        m_lazyRays->built = true;
    }

    if (!m_lazyRays->nodesBuffer->GetLastWriteSubmission().IsValid())
        updates.push_back({m_lazyRays->nodesBuffer, 0, m_lazyRays->nodesUpload});
    if (m_lazyRays->refitSubtreesBuffer && !m_lazyRays->refitSubtreesBuffer->GetLastWriteSubmission().IsValid()) {
        std::vector<uint8_t> bytes(sizeof(ModelWords));
        std::memcpy(bytes.data(), m_lazyRays->refitSubtreesWords.data(), sizeof(ModelWords));
        updates.push_back({m_lazyRays->refitSubtreesBuffer, 0, std::move(bytes)});
    }
    if (m_lazyRays->refitRootBuffer && !m_lazyRays->refitRootBuffer->GetLastWriteSubmission().IsValid()) {
        std::vector<uint8_t> bytes(sizeof(ModelWords));
        std::memcpy(bytes.data(), m_lazyRays->refitRootWords.data(), sizeof(ModelWords));
        updates.push_back({m_lazyRays->refitRootBuffer, 0, std::move(bytes)});
    }
}

InxPhyGpuPreparedRayBatch
InxPhyGpuPublishedRayQuery::Prepare(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source, uint32_t rayCount,
                                    bool publish, std::vector<rhi::ComputeBufferUpdate> updates,
                                    const InxPhyGpuDeviceRays *deviceRays, const PhysicsDeviceRayOutputs *outputs,
                                    uint32_t allHitCapacity, const std::vector<InxPhyGpuRay> *hostRays) const
{
    if (!m_settings || rayCount == 0 || (rayCount > m_capacity && !hostRays && !deviceRays))
        throw std::invalid_argument("inxphygpu published ray batch exceeds the scene query layout");
    EnsureRayWork(host, updates);
    const auto inputBytes = uint64_t{rayCount} * sizeof(InxPhyGpuRay);
    auto input = m_inputs;
    if (rayCount > m_capacity) {
        if (!m_inputScratch || m_inputScratch->GetByteSize() < inputBytes)
            m_inputScratch = std::make_shared<rhi::ComputeBuffer>(
                host, rhi::ComputeBufferDesc{inputBytes / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1,
                                             BufferUsageFlags::Storage | BufferUsageFlags::TransferDestination});
        input = m_inputScratch;
    }
    if (hostRays) {
        auto &upload = updates.emplace_back(rhi::ComputeBufferUpdate{input, 0, std::vector<uint8_t>(inputBytes)});
        std::memcpy(upload.data.data(), hostRays->data(), upload.data.size());
    }
    const ModelWords settings{m_geometryCount, rayCount, allHitCapacity ? allHitCapacity : 1u,
                              static_cast<uint32_t>(source.firstRow)};
    auto &params =
        updates.emplace_back(rhi::ComputeBufferUpdate{m_settings, 0, std::vector<uint8_t>(sizeof(settings))});
    std::memcpy(params.data.data(), settings.data(), params.data.size());

    std::vector<rhi::ComputeDispatchDesc> dispatches;
    dispatches.reserve(m_rayWork.size() + size_t(bool(m_geometry.kernel)) + size_t(deviceRays != nullptr) +
                       size_t(outputs != nullptr));
    const auto scalarOffset = [&host](const PhysicsDeviceBufferRange &view, uint64_t bytes, ComputeScalarType scalar) {
        const auto end = view.buffer ? std::min(view.byteEnd, view.buffer->GetByteSize()) : 0u;
        if (!view.buffer || !host.SharesServicesWith(view.buffer->GetHost()) ||
            view.buffer->GetDesc().scalarType != scalar || view.byteOffset % sizeof(uint32_t) != 0 ||
            view.byteOffset > end || bytes > end - view.byteOffset ||
            (view.byteOffset + bytes) / sizeof(uint32_t) > UINT32_MAX)
            throw std::invalid_argument("Device raycast requires a complete scalar-aligned buffer range");
        return static_cast<uint32_t>(view.byteOffset / sizeof(uint32_t));
    };
    if (deviceRays) {
        const auto &rays = *deviceRays;
        if (!std::isfinite(rays.maxDistance) || rays.maxDistance <= 0)
            throw std::invalid_argument("Device raycast requires a positive finite maximum distance");
        const auto vectorBytes = uint64_t{rayCount} * 3 * sizeof(float);
        std::array<ModelWords, 2> inputSettings{
            ModelWords{rayCount, scalarOffset(rays.origins, vectorBytes, ComputeScalarType::Float32),
                       scalarOffset(rays.directions, vectorBytes, ComputeScalarType::Float32), 0},
            rays.filter};
        std::memcpy(&inputSettings[0][3], &rays.maxDistance, sizeof(float));
        auto &upload = updates.emplace_back(
            rhi::ComputeBufferUpdate{m_inputSettings, 0, std::vector<uint8_t>(sizeof(inputSettings))});
        std::memcpy(upload.data.data(), inputSettings.data(), upload.data.size());
        auto &pack = dispatches.emplace_back(m_pack);
        pack.groupCountX = (rayCount - 1) / 64 + 1;
        pack.buffers[1] = rays.origins.buffer;
        pack.buffers[2] = rays.directions.buffer;
        pack.buffers[3] = input;
        pack.proof->reads[1] = {1, rays.origins.byteOffset, vectorBytes};
        pack.proof->reads[2] = {2, rays.directions.byteOffset, vectorBytes};
        pack.proof->writes.front().byteSize = inputBytes;
    }
    // Give rays their own published geometry. Collision and volume queries
    // continue using the solver's scratch; neither can overwrite a ray snapshot.
    RayGeometry *geometry = nullptr;
    if (m_geometry.kernel) {
        geometry = &m_rayGeometry[source.firstRow];
        const auto poseWrite = source.states->GetLastWriteSubmission();
        if (geometry->poses.lock() != source.states || !(geometry->poseWrite == poseWrite) || !geometry->frames ||
            geometry->frames->GetLastWriteSubmission() == geometry->framesBeforeProjection) {
            // Prepared queries can still be awaiting submission. Give the new
            // projection other storage while any of those packets retains it.
            const auto reuse = [&host](auto &buffer, uint64_t bytes) {
                if (!buffer || buffer.use_count() != 1)
                    buffer = std::make_shared<rhi::ComputeBuffer>(
                        host, rhi::ComputeBufferDesc{bytes / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1});
            };
            const auto &trace = m_rayWork.back();
            reuse(geometry->frames, uint64_t{m_geometryCount} * 4 * sizeof(ModelVector));
            const auto boundsBytes = trace.proof->reads.back().byteSize;
            reuse(geometry->bounds, boundsBytes);
            // Refit reads the subtree results within and between dispatches.
            // Initialize the new buffer once so the RHI's read proof covers it.
            if (!geometry->bounds->GetLastWriteSubmission().IsValid())
                updates.push_back({geometry->bounds, 0, std::vector<uint8_t>(boundsBytes)});
            geometry->poses = source.states;
            geometry->poseWrite = poseWrite;
            geometry->framesBeforeProjection = geometry->frames->GetLastWriteSubmission();

            AppendGeometry(dispatches, source);
            dispatches.back().buffers[1] = geometry->frames;
            for (auto pass = m_rayWork.begin(); pass != m_rayWork.end() - 1; ++pass) {
                auto &refit = dispatches.emplace_back(*pass);
                refit.buffers[3] = geometry->bounds;
                refit.buffers[4] = geometry->frames;
            }
        }
    }
    dispatches.push_back(allHitCapacity ? m_traceAll : m_rayWork.back());
    for (auto &dispatch : dispatches)
        dispatch.groupCountY = 1;

    const auto rows = allHitCapacity ? uint64_t{allHitCapacity} + 1 : uint64_t{rayCount};
    const auto bytes = rows * sizeof(InxPhyGpuRayHit);
    if (!m_output || m_output.use_count() != 1 || m_output->GetByteSize() < bytes)
        m_output = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{bytes / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1,
                                         rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSource});
    auto &trace = dispatches.back();
    if (geometry) {
        trace.buffers[2] = geometry->frames;
        trace.buffers[8] = geometry->bounds;
    }
    if (!allHitCapacity)
        trace.groupCountX = (rayCount - 1) / 64 + 1;
    trace.buffers[1] = input;
    trace.buffers[6] = m_output;
    trace.proof->reads[1].byteSize = inputBytes;
    trace.proof->writes.front().byteSize = bytes;
    if (outputs) {
        const std::array<const PhysicsDeviceBufferRange *, 4> views{&outputs->point, &outputs->normal,
                                                                    &outputs->distance, &outputs->hit};
        constexpr std::array<uint32_t, 4> lanes{3, 3, 1, 1};
        std::array<uint32_t, 4> offsets{};
        auto &project = dispatches.emplace_back(m_project);
        project.groupCountX = (rayCount - 1) / 64 + 1;
        project.groupCountY = 1;
        project.buffers[1] = input;
        project.buffers[2] = m_output;
        project.proof->reads[1].byteSize = inputBytes;
        project.proof->reads[2].byteSize = bytes;
        for (uint32_t field = 0; field < views.size(); ++field) {
            const auto &view = *views[field];
            const auto size = uint64_t{rayCount} * lanes[field] * sizeof(uint32_t);
            const auto scalar = field == 3 ? ComputeScalarType::UInt32 : ComputeScalarType::Float32;
            offsets[field] = scalarOffset(view, size, scalar);
            if (view.buffer->IsFrozen())
                throw std::invalid_argument("Device raycast destinations must be writable");
            for (uint32_t prior = 0; prior < field; ++prior)
                if (view.buffer->GetAllocation() == views[prior]->buffer->GetAllocation() &&
                    offsets[field] < offsets[prior] + rayCount * lanes[prior] &&
                    offsets[prior] < offsets[field] + rayCount * lanes[field])
                    throw std::invalid_argument("Device raycast destinations must not overlap");
            project.buffers[field + 3] = view.buffer;
            project.proof->writes[field] = {field + 3, view.byteOffset, size};
        }
        const std::array<ModelWords, 2> outputSettings{ModelWords{rayCount, offsets[0], offsets[1], offsets[2]},
                                                       ModelWords{offsets[3], 0, 0, 0}};
        auto &upload = updates.emplace_back(
            rhi::ComputeBufferUpdate{m_outputSettings, 0, std::vector<uint8_t>(sizeof(outputSettings))});
        std::memcpy(upload.data.data(), outputSettings.data(), upload.data.size());
    }
    std::vector<rhi::ComputeBufferRead> reads;
    if (publish)
        reads.push_back({m_output, 0, bytes});
    InxPhyGpuPreparedRayBatch result{
        rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads)), m_output,
        rayCount};
    if (geometry)
        result.geometry = {geometry->frames, geometry->bounds};
    return result;
}

} // namespace infernux::physics::inxphygpu
