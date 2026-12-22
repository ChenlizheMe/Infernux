// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// GPU particle collision scene projection, spatial grid counting, and frozen payload publication.

#include "InxPhyGpuStepBuilder.h"
#include <function/scene/Scene.h>

namespace infernux::physics::inxphygpu
{
using namespace detail;

struct InxPhyGpuParticleExport::Work::CachedInputs
{
    std::weak_ptr<const void> retained;
    std::weak_ptr<const particle::GpuParticleCollisionDevicePayload> previousPayload;
    uint64_t worldId = 0;
    uint64_t simulationEpoch = 0;
    const Scene *scene = nullptr;
    uint64_t sceneStructureVersion = 0;
    size_t sourceSurfaceCount = 0;
    uint32_t staticCount = 0;
    uint64_t topologyRevision = 0;
    bool hasHistory = false;
    bool sameRowOrder = false;
    std::vector<particle::GpuParticleCollisionRowKey> rowKeys;
    std::shared_ptr<rhi::ComputeBuffer> inputs;
};

namespace
{
std::shared_ptr<rhi::ComputeBuffer> AllocateParticleWords(rhi::ComputeHost &host, uint64_t bytes)
{
    auto buffer =
        rhi::ComputeBuffer::TryCreatePrivate(host, {bytes / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1});
    if (!buffer)
        throw std::runtime_error("inxphygpu could not allocate particle collision storage");
    return buffer;
}

template <class T> std::vector<uint8_t> ParticleBytes(const T *value, size_t count = 1)
{
    std::vector<uint8_t> result(count * sizeof(T));
    std::memcpy(result.data(), value, result.size());
    return result;
}

rhi::ComputeDispatchDesc
ParticleDispatch(std::shared_ptr<rhi::ComputeKernel> kernel, uint32_t groups,
                 std::initializer_list<std::pair<std::shared_ptr<rhi::ComputeBuffer>, Access>> buffers)
{
    rhi::ComputeDispatchDesc result;
    result.kernel = std::move(kernel);
    result.groupCountX = groups;
    result.proof.emplace();
    for (const auto &[buffer, access] : buffers) {
        const auto bind = static_cast<uint32_t>(result.buffers.size());
        result.buffers.push_back(buffer);
        result.bufferAccesses.push_back(access);
        if (access != W)
            result.proof->reads.push_back({bind, 0, buffer->GetByteSize()});
        if (access != R)
            result.proof->writes.push_back({bind, 0, buffer->GetByteSize()});
    }
    return result;
}
} // namespace

InxPhyGpuParticleExport::InxPhyGpuParticleExport(rhi::ComputeHost &host, ShaderCodeTarget target)
{
    StepBuilder builder(host, target, 1);
    m_project = builder.Kernel("particle_collision", "particle_collision_project", {0, 1, 2, 3, 4, 5, 6, 10});
    m_count = builder.Kernel("particle_collision", "particle_collision_count", {0, 6, 7, 8, 10});
    m_scatter = builder.Kernel("particle_collision", "particle_collision_scatter", {0, 6, 7, 8, 9, 10});
}

std::shared_ptr<InxPhyGpuParticleExport::Work::CachedInputs> InxPhyGpuParticleExport::FindCachedInputs(
    const Source &source, const Scene *scene, uint64_t sceneStructureVersion,
    const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous) const
{
    if (!source.retained)
        return {};
    const bool hasHistory = previous && previous->worldId == source.identity.worldId &&
                            previous->simulationEpoch == source.identity.simulationEpoch;
    for (const auto &entry : m_cachedInputs) {
        if (!entry || !entry->inputs || entry->hasHistory != hasHistory || entry->retained.lock() != source.retained ||
            entry->worldId != source.identity.worldId || entry->simulationEpoch != source.identity.simulationEpoch ||
            entry->scene != scene || entry->sceneStructureVersion != sceneStructureVersion ||
            entry->sourceSurfaceCount != source.surfaces.size())
            continue;
        if (!hasHistory)
            return entry;
        if (entry->previousPayload.lock() == previous)
            return entry;
        if (entry->sameRowOrder && previous->retained == source.retained &&
            previous->rows.size() == entry->rowKeys.size() && previous->staticCount == entry->staticCount &&
            previous->topologyRevision == entry->topologyRevision)
            return entry;
    }
    return {};
}

void InxPhyGpuParticleExport::StoreCachedInputs(std::shared_ptr<Work::CachedInputs> entry) const
{
    if (!entry || !entry->inputs)
        return;
    const auto retained = entry->retained.lock();
    const auto previous = entry->previousPayload.lock();
    for (auto &slot : m_cachedInputs) {
        if (!slot || slot->retained.expired())
            continue;
        if (slot->hasHistory == entry->hasHistory && slot->retained.lock() == retained &&
            slot->worldId == entry->worldId && slot->simulationEpoch == entry->simulationEpoch &&
            slot->scene == entry->scene && slot->sceneStructureVersion == entry->sceneStructureVersion &&
            slot->sourceSurfaceCount == entry->sourceSurfaceCount) {
            if (!entry->hasHistory ||
                (entry->sameRowOrder && slot->sameRowOrder && slot->topologyRevision == entry->topologyRevision) ||
                (!entry->sameRowOrder && previous && slot->previousPayload.lock() == previous)) {
                slot = std::move(entry);
                return;
            }
        }
    }
    for (auto &slot : m_cachedInputs) {
        if (!slot || slot->retained.expired() ||
            (slot->hasHistory && !slot->sameRowOrder && slot->previousPayload.expired())) {
            slot = std::move(entry);
            return;
        }
    }
    m_cachedInputs[m_nextCacheSlot % InputCacheSlots] = std::move(entry);
    ++m_nextCacheSlot;
}

InxPhyGpuParticleExport::Work
InxPhyGpuParticleExport::Prepare(rhi::ComputeHost &host, const Source &source, const Scene *scene,
                                 const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous,
                                 uint64_t revision, std::vector<rhi::ComputeBufferUpdate> updates,
                                 std::vector<rhi::ComputeDispatchDesc> initialize) const
{
    auto payload = std::make_shared<particle::GpuParticleCollisionDevicePayload>();
    payload->worldId = source.identity.worldId;
    payload->simulationEpoch = source.identity.simulationEpoch;
    payload->revision = revision;
    payload->retained = source.retained;
    const bool hasHistory =
        previous && previous->worldId == payload->worldId && previous->simulationEpoch == payload->simulationEpoch;
    const uint64_t sceneStructureVersion = scene ? scene->GetStructureVersion() : 0;
    const auto cachedInputs = FindCachedInputs(source, scene, sceneStructureVersion, previous);
    const bool reuseCachedRows = static_cast<bool>(cachedInputs);

    std::vector<InxPhyGpuParticleRow> rows;
    bool sameRowOrder = false;
    if (reuseCachedRows) {
        sameRowOrder = cachedInputs->sameRowOrder;
        payload->staticCount = cachedInputs->staticCount;
        payload->rows = cachedInputs->rowKeys;
        payload->topologyRevision = hasHistory ? previous->topologyRevision + static_cast<uint64_t>(!sameRowOrder) : 1u;
    } else {
        std::map<particle::GpuParticleCollisionRowKey, uint32_t> history;
        bool builtHistoryMap = false;
        std::array<std::vector<const InxPhyGpuParticleSurface *>, 2> ordered;
        ordered[0].reserve(source.surfaces.size());
        ordered[1].reserve(source.surfaces.size());
        for (const auto &surface : source.surfaces) {
            const auto *owner = scene ? surface.target.GetGameObject() : nullptr;
            if (!scene || (owner && owner->GetScene() == scene))
                ordered[surface.isStatic ? 0 : 1].push_back(&surface);
        }
        payload->staticCount = static_cast<uint32_t>(ordered[0].size());
        const auto size = ordered[0].size() + ordered[1].size();
        rows.reserve(size);
        payload->rows.reserve(size);
        sameRowOrder = hasHistory && previous->rows.size() == size && previous->staticCount == payload->staticCount;
        for (const auto &range : ordered)
            for (const auto *surface : range) {
                const uint32_t outIndex = static_cast<uint32_t>(payload->rows.size());
                payload->rows.push_back(surface->identity);
                auto &record = rows.emplace_back(surface->row);
                if (hasHistory) {
                    if (outIndex < previous->rows.size() && previous->rows[outIndex] == surface->identity) {
                        record.selection[1] = outIndex;
                    } else {
                        sameRowOrder = false;
                        if (!builtHistoryMap) {
                            for (uint32_t row = 0; row < previous->rows.size(); ++row)
                                history.emplace(previous->rows[row], row);
                            builtHistoryMap = true;
                        }
                        if (const auto prior = history.find(surface->identity); prior != history.end())
                            record.selection[1] = prior->second;
                    }
                }
            }
        payload->topologyRevision = hasHistory ? previous->topologyRevision + static_cast<uint64_t>(!sameRowOrder) : 1u;
    }

    const auto &poses = source.poses;
    const auto &geometry = source.geometry;
    static_assert(sizeof(InxPhyGpuParticleRow) == 96);
    constexpr auto width = PhysicsGpuPoseSource::RowWords;
    constexpr auto rowBytes = PhysicsGpuPoseSource::RowBytes;
    const auto rowCountSize = reuseCachedRows ? payload->rows.size() : rows.size();
    const auto count = static_cast<uint32_t>(rowCountSize);
    const uint32_t groups = (count + 63u) / 64u;
    if (rowCountSize > UINT32_MAX / 512u || groups > host.device.GetCapabilities().limits.maxComputeWorkgroupCount[0] ||
        (count && (!poses.states || poses.firstRow + poses.bodyCount > UINT32_MAX / width)))
        throw std::invalid_argument("inxphygpu particle export source exceeds its indexed ranges");
    const uint64_t maxInlineRefs =
        std::max<uint64_t>(64ull, std::min<uint64_t>(particle::ParticleGpuCollisionScene::MaxGridReferenceCount,
                                                     uint64_t{std::max(1u, count)} * 512ull));
    const uint64_t syncDefaultRefs =
        std::max<uint64_t>(hasHistory && previous->gridRefCount ? uint64_t{previous->gridRefCount} * 16ull : 0ull,
                           uint64_t{count} * 128ull);
    const uint32_t inlineRefCapacity =
        static_cast<uint32_t>(std::clamp<uint64_t>(syncDefaultRefs, 64ull, maxInlineRefs));
    const std::array<ModelWords, 2> parameters{
        {{count, payload->staticCount, static_cast<uint32_t>(poses.firstRow), inlineRefCapacity},
         {static_cast<uint32_t>(payload->revision), static_cast<uint32_t>(payload->revision >> 32u),
          static_cast<uint32_t>(payload->topologyRevision), static_cast<uint32_t>(payload->topologyRevision >> 32u)}}};
    const auto upload = [&](std::vector<uint8_t> data) {
        auto buffer = AllocateParticleWords(host, data.size());
        updates.push_back({buffer, 0, std::move(data)});
        return buffer;
    };
    const auto settings = upload(ParticleBytes(&parameters));
    const ModelWords initialStatus{0u, 0u, count, 1u};
    const auto status = upload(ParticleBytes(&initialStatus));
    payload->geometry = geometry.cold;
    payload->rowCount = count;
    using Record = particle::GpuParticleColliderRecord;
    payload->records = AllocateParticleWords(host, sizeof(Record) * uint64_t{std::max(count, 1u)});
    payload->header = AllocateParticleWords(host, sizeof(particle::GpuParticleCollisionSceneHeader));
    payload->gridOffsets = AllocateParticleWords(host, 513u * sizeof(uint32_t));
    payload->gridRefs = AllocateParticleWords(host, uint64_t{inlineRefCapacity} * sizeof(uint32_t));
    std::shared_ptr<rhi::ComputeBuffer> pendingInputs;
    std::shared_ptr<Work::CachedInputs> pendingCacheEntry;
    if (count) {
        const auto inputs = reuseCachedRows ? cachedInputs->inputs : upload(ParticleBytes(rows.data(), rows.size()));
        if (!reuseCachedRows && source.retained) {
            pendingInputs = inputs;
            pendingCacheEntry = std::make_shared<Work::CachedInputs>();
            pendingCacheEntry->retained = source.retained;
            pendingCacheEntry->previousPayload = previous;
            pendingCacheEntry->worldId = payload->worldId;
            pendingCacheEntry->simulationEpoch = payload->simulationEpoch;
            pendingCacheEntry->scene = scene;
            pendingCacheEntry->sceneStructureVersion = sceneStructureVersion;
            pendingCacheEntry->sourceSurfaceCount = source.surfaces.size();
            pendingCacheEntry->staticCount = payload->staticCount;
            pendingCacheEntry->topologyRevision = payload->topologyRevision;
            pendingCacheEntry->hasHistory = hasHistory;
            pendingCacheEntry->sameRowOrder = sameRowOrder;
            pendingCacheEntry->rowKeys = payload->rows;
        }
        const auto previousRecords = hasHistory ? previous->records : upload(std::vector<uint8_t>(sizeof(Record)));
        auto project = ParticleDispatch(m_project, groups,
                                        {{settings, R},
                                         {inputs, R},
                                         {previousRecords, R},
                                         {geometry.localPoses, R},
                                         {geometry.shapes, R},
                                         {poses.states, R},
                                         {payload->records, W},
                                         {status, RW}});
        project.proof->reads[5] = {5, poses.firstRow * rowBytes, uint64_t{poses.bodyCount} * rowBytes};
        project.proof->writes.back() = {7, sizeof(uint32_t), sizeof(uint32_t)};
        initialize.push_back(std::move(project));
    } else {
        updates.push_back({payload->records, 0, std::vector<uint8_t>(sizeof(Record))});
    }
    auto countGrid = ParticleDispatch(
        m_count, 1,
        {{settings, R}, {payload->records, R}, {payload->header, W}, {payload->gridOffsets, W}, {status, RW}});
    countGrid.proof->reads.back() = {4, sizeof(uint32_t), sizeof(uint32_t)};
    initialize.push_back(std::move(countGrid));
    auto scatterInline = ParticleDispatch(m_scatter, 8,
                                          {{settings, R},
                                           {payload->records, R},
                                           {payload->header, R},
                                           {payload->gridOffsets, R},
                                           {payload->gridRefs, W},
                                           {status, RW}});
    scatterInline.proof->reads.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
    scatterInline.proof->writes.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
    initialize.push_back(std::move(scatterInline));
    Work result;
    result.payload = std::move(payload);
    result.status = status;
    result.pendingInputs = std::move(pendingInputs);
    result.pendingCacheEntry = std::move(pendingCacheEntry);
    result.owner = result.pendingCacheEntry ? this : nullptr;
    result.parameters = parameters;
    result.inlineRefCapacity = inlineRefCapacity;
    result.packet =
        rhi::PrepareComputeBatch(host, std::move(updates), std::move(initialize), {{status, 0, sizeof(ModelWords)}});
    result.scatter.kernel = m_scatter;
    result.scatter.buffers = {settings, result.payload->records, result.payload->header, result.payload->gridOffsets};
    return result;
}

InxPhyGpuParticleExport::Work InxPhyGpuParticleExport::PrepareInline(
    rhi::ComputeHost &host, const Source &source, const Scene *scene,
    const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous, uint64_t revision,
    uint32_t estimatedGridRefCount, std::vector<rhi::ComputeBufferUpdate> &updates,
    std::vector<rhi::ComputeDispatchDesc> &dispatches, std::vector<rhi::ComputeBufferRead> &reads,
    uint32_t minRefsPerRow, uint32_t refMultiplier) const
{
    auto payload = std::make_shared<particle::GpuParticleCollisionDevicePayload>();
    payload->worldId = source.identity.worldId;
    payload->simulationEpoch = source.identity.simulationEpoch;
    payload->revision = revision;
    payload->retained = source.retained;
    const bool hasHistory =
        previous && previous->worldId == payload->worldId && previous->simulationEpoch == payload->simulationEpoch;
    const uint64_t sceneStructureVersion = scene ? scene->GetStructureVersion() : 0;
    const auto cachedInputs = FindCachedInputs(source, scene, sceneStructureVersion, previous);
    const bool reuseCachedRows = static_cast<bool>(cachedInputs);

    std::vector<InxPhyGpuParticleRow> rows;
    bool sameRowOrder = false;
    if (reuseCachedRows) {
        sameRowOrder = cachedInputs->sameRowOrder;
        payload->staticCount = cachedInputs->staticCount;
        payload->rows = cachedInputs->rowKeys;
        payload->topologyRevision = hasHistory ? previous->topologyRevision + static_cast<uint64_t>(!sameRowOrder) : 1u;
    } else {
        std::map<particle::GpuParticleCollisionRowKey, uint32_t> history;
        bool builtHistoryMap = false;
        std::array<std::vector<const InxPhyGpuParticleSurface *>, 2> ordered;
        ordered[0].reserve(source.surfaces.size());
        ordered[1].reserve(source.surfaces.size());
        for (const auto &surface : source.surfaces) {
            const auto *owner = scene ? surface.target.GetGameObject() : nullptr;
            if (!scene || (owner && owner->GetScene() == scene))
                ordered[surface.isStatic ? 0 : 1].push_back(&surface);
        }
        payload->staticCount = static_cast<uint32_t>(ordered[0].size());
        const auto size = ordered[0].size() + ordered[1].size();
        rows.reserve(size);
        payload->rows.reserve(size);
        sameRowOrder = hasHistory && previous->rows.size() == size && previous->staticCount == payload->staticCount;
        for (const auto &range : ordered)
            for (const auto *surface : range) {
                const uint32_t outIndex = static_cast<uint32_t>(payload->rows.size());
                payload->rows.push_back(surface->identity);
                auto &record = rows.emplace_back(surface->row);
                if (hasHistory) {
                    if (outIndex < previous->rows.size() && previous->rows[outIndex] == surface->identity) {
                        record.selection[1] = outIndex;
                    } else {
                        sameRowOrder = false;
                        if (!builtHistoryMap) {
                            for (uint32_t row = 0; row < previous->rows.size(); ++row)
                                history.emplace(previous->rows[row], row);
                            builtHistoryMap = true;
                        }
                        if (const auto prior = history.find(surface->identity); prior != history.end())
                            record.selection[1] = prior->second;
                    }
                }
            }
        payload->topologyRevision = hasHistory ? previous->topologyRevision + static_cast<uint64_t>(!sameRowOrder) : 1u;
    }

    const auto &poses = source.poses;
    const auto &geometry = source.geometry;
    constexpr auto width = PhysicsGpuPoseSource::RowWords;
    constexpr auto rowBytes = PhysicsGpuPoseSource::RowBytes;
    const auto rowCountSize = reuseCachedRows ? payload->rows.size() : rows.size();
    const auto count = static_cast<uint32_t>(rowCountSize);
    const uint32_t groups = (count + 63u) / 64u;
    if (rowCountSize > UINT32_MAX / 512u || groups > host.device.GetCapabilities().limits.maxComputeWorkgroupCount[0] ||
        (count && (!poses.states || poses.firstRow + poses.bodyCount > UINT32_MAX / width)))
        throw std::invalid_argument("inxphygpu particle export source exceeds its indexed ranges");
    const uint64_t maxInlineRefs =
        std::max<uint64_t>(64ull, std::min<uint64_t>(particle::ParticleGpuCollisionScene::MaxGridReferenceCount,
                                                     uint64_t{std::max(1u, count)} * 512ull));
    const uint32_t estRefs = hasHistory && previous->gridRefCount ? previous->gridRefCount : estimatedGridRefCount;
    const uint64_t requestedRefs = std::max<uint64_t>(uint64_t{estRefs} * std::max(1u, refMultiplier),
                                                      uint64_t{count} * std::max(8u, minRefsPerRow));
    const uint32_t inlineRefCapacity = static_cast<uint32_t>(std::clamp<uint64_t>(requestedRefs, 64ull, maxInlineRefs));
    const std::array<ModelWords, 2> parameters{
        {{count, payload->staticCount, static_cast<uint32_t>(poses.firstRow), inlineRefCapacity},
         {static_cast<uint32_t>(payload->revision), static_cast<uint32_t>(payload->revision >> 32u),
          static_cast<uint32_t>(payload->topologyRevision), static_cast<uint32_t>(payload->topologyRevision >> 32u)}}};
    const auto upload = [&](std::vector<uint8_t> data) {
        auto buffer = AllocateParticleWords(host, data.size());
        updates.push_back({buffer, 0, std::move(data)});
        return buffer;
    };
    const auto settings = upload(ParticleBytes(&parameters));
    const ModelWords initialStatus{0u, 0u, count, 1u};
    const auto status = upload(ParticleBytes(&initialStatus));
    payload->geometry = geometry.cold;
    payload->rowCount = count;
    using Record = particle::GpuParticleColliderRecord;
    payload->records = AllocateParticleWords(host, sizeof(Record) * uint64_t{std::max(count, 1u)});
    payload->header = AllocateParticleWords(host, sizeof(particle::GpuParticleCollisionSceneHeader));
    payload->gridOffsets = AllocateParticleWords(host, 513u * sizeof(uint32_t));
    payload->gridRefs = AllocateParticleWords(host, uint64_t{inlineRefCapacity} * sizeof(uint32_t));
    std::shared_ptr<rhi::ComputeBuffer> pendingInputs;
    std::shared_ptr<Work::CachedInputs> pendingCacheEntry;
    if (count) {
        const auto inputs = reuseCachedRows ? cachedInputs->inputs : upload(ParticleBytes(rows.data(), rows.size()));
        if (!reuseCachedRows && source.retained) {
            pendingInputs = inputs;
            pendingCacheEntry = std::make_shared<Work::CachedInputs>();
            pendingCacheEntry->retained = source.retained;
            pendingCacheEntry->previousPayload = previous;
            pendingCacheEntry->worldId = payload->worldId;
            pendingCacheEntry->simulationEpoch = payload->simulationEpoch;
            pendingCacheEntry->scene = scene;
            pendingCacheEntry->sceneStructureVersion = sceneStructureVersion;
            pendingCacheEntry->sourceSurfaceCount = source.surfaces.size();
            pendingCacheEntry->staticCount = payload->staticCount;
            pendingCacheEntry->topologyRevision = payload->topologyRevision;
            pendingCacheEntry->hasHistory = hasHistory;
            pendingCacheEntry->sameRowOrder = sameRowOrder;
            pendingCacheEntry->rowKeys = payload->rows;
        }
        const auto previousRecords = hasHistory ? previous->records : upload(std::vector<uint8_t>(sizeof(Record)));
        auto project = ParticleDispatch(m_project, groups,
                                        {{settings, R},
                                         {inputs, R},
                                         {previousRecords, R},
                                         {geometry.localPoses, R},
                                         {geometry.shapes, R},
                                         {poses.states, R},
                                         {payload->records, W},
                                         {status, RW}});
        project.proof->reads[5] = {5, poses.firstRow * rowBytes, uint64_t{poses.bodyCount} * rowBytes};
        project.proof->writes.back() = {7, sizeof(uint32_t), sizeof(uint32_t)};
        dispatches.push_back(std::move(project));
    } else {
        updates.push_back({payload->records, 0, std::vector<uint8_t>(sizeof(Record))});
    }
    auto countGrid = ParticleDispatch(
        m_count, 1,
        {{settings, R}, {payload->records, R}, {payload->header, W}, {payload->gridOffsets, W}, {status, RW}});
    countGrid.proof->reads.back() = {4, sizeof(uint32_t), sizeof(uint32_t)};
    dispatches.push_back(std::move(countGrid));
    auto scatterInline = ParticleDispatch(m_scatter, 8,
                                          {{settings, R},
                                           {payload->records, R},
                                           {payload->header, R},
                                           {payload->gridOffsets, R},
                                           {payload->gridRefs, W},
                                           {status, RW}});
    scatterInline.proof->reads.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
    scatterInline.proof->writes.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
    dispatches.push_back(std::move(scatterInline));

    Work result;
    result.payload = std::move(payload);
    result.status = status;
    result.pendingInputs = std::move(pendingInputs);
    result.pendingCacheEntry = std::move(pendingCacheEntry);
    result.owner = result.pendingCacheEntry ? this : nullptr;
    result.parameters = parameters;
    result.inlineRefCapacity = inlineRefCapacity;
    result.readbackIndex = reads.size();
    reads.push_back({status, 0, sizeof(ModelWords)});
    return result;
}

std::shared_ptr<particle::GpuParticleCollisionDevicePayload>
InxPhyGpuParticleExport::Work::TryFinishInline(const rhi::PreparedComputeBatch &batch)
{
    batch.Readback(readbackIndex)->ReadInto(inlineInfo.data(), sizeof(inlineInfo));
    const auto [references, error, count, cells] = inlineInfo;
    if (!error && pendingInputs && pendingCacheEntry && owner) {
        pendingInputs = pendingInputs->Freeze();
        pendingInputs->PublishStorage();
        pendingCacheEntry->inputs = std::move(pendingInputs);
        owner->StoreCachedInputs(std::move(pendingCacheEntry));
    }
    if (error || count != payload->rowCount || cells == 0 || cells > 512 || references > inlineRefCapacity)
        return nullptr;
    payload->gridRefCount = references;
    completedInline = true;
    return Finish();
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuParticleExport::Work::PrepareGrid(rhi::ComputeHost &host)
{
    packet->Readback(0)->ReadInto(inlineInfo.data(), sizeof(inlineInfo));
    const auto [references, error, count, cells] = inlineInfo;
    if (error) {
        completedInline = true;
        return {};
    }
    if (count != payload->rowCount || cells == 0 || cells > 512 || references > uint64_t{count} * 512u)
        throw std::runtime_error("inxphygpu returned invalid particle collision grid metadata");
    payload->gridRefCount = references;
    if (references <= inlineRefCapacity) {
        completedInline = true;
        return {};
    }
    completedInline = false;
    const uint32_t exactCapacity = std::max(1u, references);
    payload->gridRefs = AllocateParticleWords(host, uint64_t{exactCapacity} * sizeof(uint32_t));
    std::vector<rhi::ComputeBufferUpdate> updates;
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    if (references) {
        auto overflowParams = parameters;
        overflowParams[0][3] = exactCapacity;
        auto overflowSettings = AllocateParticleWords(host, sizeof(overflowParams));
        updates.push_back({overflowSettings, 0, ParticleBytes(&overflowParams)});
        auto &b = scatter.buffers;
        auto dispatch = ParticleDispatch(
            scatter.kernel, 8,
            {{overflowSettings, R}, {b[1], R}, {b[2], R}, {b[3], R}, {payload->gridRefs, W}, {status, RW}});
        dispatch.proof->reads.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
        dispatch.proof->writes.back() = {5, sizeof(uint32_t), sizeof(uint32_t)};
        dispatches.push_back(std::move(dispatch));
    } else {
        const uint32_t invalid = NoModelIndex;
        updates.push_back({payload->gridRefs, 0, ParticleBytes(&invalid)});
    }
    packet =
        rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), {{status, 0, sizeof(ModelWords)}});
    return packet;
}

std::shared_ptr<particle::GpuParticleCollisionDevicePayload> InxPhyGpuParticleExport::Work::Finish()
{
    ModelWords info = inlineInfo;
    if (!completedInline)
        packet->Readback(0)->ReadInto(info.data(), sizeof(info));
    if (info[1] || info[0] != payload->gridRefCount)
        throw std::runtime_error("inxphygpu particle collision data could not be published");
    for (auto *buffer :
         {&payload->records, &payload->header, &payload->gridOffsets, &payload->gridRefs, &payload->geometry}) {
        *buffer = (*buffer)->Freeze();
        (*buffer)->PublishStorage();
    }
    if (pendingInputs && pendingCacheEntry && owner) {
        pendingInputs = pendingInputs->Freeze();
        pendingInputs->PublishStorage();
        pendingCacheEntry->inputs = std::move(pendingInputs);
        owner->StoreCachedInputs(std::move(pendingCacheEntry));
    }
    payload->geometryLease = payload->geometry;
    payload->geometryWordRanges = {{0u, payload->geometry->GetByteSize() / sizeof(ModelWords)}};
    return std::move(payload);
}

InxPhyGpuParticleGeometry InxPhyGpuPublishedRayQuery::ParticleGeometry() const
{
    return {m_particlePoses, m_particleShapes, m_particleCold};
}

InxPhyGpuParticleGeometry InxPhyGpuStep::PublishedParticleGeometry() const
{
    return m_publishedRays.ParticleGeometry();
}
} // namespace infernux::physics::inxphygpu
