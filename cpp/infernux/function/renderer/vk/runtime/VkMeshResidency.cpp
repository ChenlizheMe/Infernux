#include "InxVkCoreModular.h"
#include "SceneShadowMeshDemand.h"
#include "raytracing/RayWorldGeometry.h"
#include "raytracing/RayWorldMaterials.h"

#include <core/threading/FrameWorkOwner.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/scene/SceneRenderBridge.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace infernux
{

namespace
{
struct RequiredMeshScope
{
    explicit RequiredMeshScope(bool &flag) : only(flag), previous(std::exchange(flag, true))
    {
    }
    ~RequiredMeshScope()
    {
        only = previous;
    }
    bool &only;
    bool previous;
};

struct DeferredViewMeshAdvanceScope
{
    DeferredViewMeshAdvanceScope(bool &deferFlag, bool &neededFlag)
        : defer(deferFlag), needed(neededFlag), previousDefer(std::exchange(deferFlag, true)),
          previousNeeded(std::exchange(neededFlag, false))
    {
    }
    ~DeferredViewMeshAdvanceScope()
    {
        defer = previousDefer;
        needed = previousNeeded;
    }
    bool &defer;
    bool &needed;
    bool previousDefer;
    bool previousNeeded;
};

bool IsPackagedPlayerRuntime()
{
    const char *playerMode = std::getenv("_INFERNUX_PLAYER_MODE");
    return playerMode != nullptr && std::strcmp(playerMode, "1") == 0;
}
} // namespace

// ============================================================================
// Per-object buffer management
// ============================================================================

VkIndexType InxVkCoreModular::ToVkMeshIndexType(MeshIndexFormat format)
{
    if (format == MeshIndexFormat::UInt16)
        return VK_INDEX_TYPE_UINT16;
    if (format == MeshIndexFormat::UInt32)
        return VK_INDEX_TYPE_UINT32;
    throw std::logic_error("Vulkan draw received an unresolved mesh index format");
}

void InxVkCoreModular::RegisterMeshUploadWork(FrameWorkOwner &owner)
{
    FrameWorkSource source;
    source.observe = [this] { PumpPendingMeshUploads(); };
    source.refresh = source.observe;
    source.describe = [this, &owner] {
        FrameWorkFacts facts;
        facts.pending = !m_pendingSharedMeshBuffers.empty();
        for (const auto &[key, upload] : m_pendingSharedMeshBuffers) {
            if (m_requiredMeshOnly && upload.requiredFrame != m_ensureFrameCounter)
                continue;
            const bool vertex = upload.vertexUpload->GetSubmittedBytes() != upload.vertexUpload->GetSize();
            const auto &ticket = vertex ? upload.vertexUpload : upload.indexUpload;
            const auto unit = vertex ? sizeof(float) : key.IndexBytes();
            const auto order = [this](uint64_t token) { return std::pair(token <= m_lastMeshGpuToken, token); };
            if (m_resourceManager.PlanBufferUploadBlock(*ticket, owner, unit) &&
                (!facts.gpu.ready || order(upload.token) < order(facts.gpu.token)))
                facts.gpu = {upload.token, 0, true, false};
        }
        return facts;
    };
    source.advance = [this, &owner](bool, uint64_t token) {
        auto batch = m_resourceManager.OpenUploadBatchScope(&owner, 1024 * 1024);
        bool progressed = false;
        constexpr size_t kMaxBatchedBlocksPerQuantum = 2048;
        size_t appendedBlocks = 0;

        const auto advanceEntry = [&](const SharedMeshKey &key, PendingSharedMeshBuffers &upload) {
            bool entryProgressed = false;
            for (const bool vertex : {true, false}) {
                if (appendedBlocks >= kMaxBatchedBlocksPerQuantum)
                    break;
                if (progressed && owner.ServiceRemaining() <= 0)
                    break;
                const auto &ticket = vertex ? upload.vertexUpload : upload.indexUpload;
                if (ticket->IsPending() || ticket->GetSubmittedBytes() == ticket->GetSize())
                    continue;
                const auto unit = vertex ? sizeof(float) : key.IndexBytes();
                const auto bytes = m_resourceManager.PlanBufferUploadBlock(*ticket, owner, unit);
                if (!bytes || !AppendMeshUploadBlock(key, upload, vertex, bytes, &owner))
                    break;
                m_lastMeshGpuToken = upload.token;
                progressed = true;
                entryProgressed = true;
                ++appendedBlocks;
            }
            return entryProgressed;
        };

        for (auto &[key, upload] : m_pendingSharedMeshBuffers) {
            if (upload.token != token)
                continue;
            if (!advanceEntry(key, upload))
                return false;
            break;
        }
        if (!progressed)
            return false;

        if (appendedBlocks < kMaxBatchedBlocksPerQuantum && m_pendingSharedMeshBuffers.size() > 1 &&
            owner.ServiceRemaining() > 0) {
            using PendingPair = std::pair<const SharedMeshKey, PendingSharedMeshBuffers>;
            std::vector<PendingPair *> candidates;
            candidates.reserve(m_pendingSharedMeshBuffers.size() - 1);
            for (auto &entry : m_pendingSharedMeshBuffers) {
                auto &upload = entry.second;
                if (upload.token == token)
                    continue;
                if (m_requiredMeshOnly && upload.requiredFrame != m_ensureFrameCounter)
                    continue;
                const bool hasRemaining =
                    (!upload.vertexUpload->IsPending() &&
                     upload.vertexUpload->GetSubmittedBytes() != upload.vertexUpload->GetSize()) ||
                    (!upload.indexUpload->IsPending() &&
                     upload.indexUpload->GetSubmittedBytes() != upload.indexUpload->GetSize());
                if (hasRemaining)
                    candidates.push_back(&entry);
            }
            std::sort(candidates.begin(), candidates.end(), [token](const PendingPair *lhs, const PendingPair *rhs) {
                return std::pair(lhs->second.token <= token, lhs->second.token) <
                       std::pair(rhs->second.token <= token, rhs->second.token);
            });
            for (PendingPair *candidate : candidates) {
                if (appendedBlocks >= kMaxBatchedBlocksPerQuantum || owner.ServiceRemaining() <= 0)
                    break;
                if (!advanceEntry(candidate->first, candidate->second))
                    break;
            }
        }
        batch.Flush();
        return progressed;
    };
    m_meshWorkSource = owner.AddSource(std::move(source));
}

bool InxVkCoreModular::AdvanceRequiredViewResources(const std::function<FrameGpuAvailability()> &gpuAvailability)
{
    const auto required = [this](const auto &entry) { return entry.second.requiredFrame == m_ensureFrameCounter; };
    bool pending = false;
    if (std::any_of(m_pendingSharedMeshBuffers.begin(), m_pendingSharedMeshBuffers.end(), required)) {
        const RequiredMeshScope scope(m_requiredMeshOnly);
        // Only meshes needed by a view on the previous opportunity are required here.
        (void)m_frameWorkOwner->AdvanceRequired(m_meshWorkSource, gpuAvailability);
        pending = std::any_of(m_pendingSharedMeshBuffers.begin(), m_pendingSharedMeshBuffers.end(), required);
    }
    // World ray requests originate in admitted views. Their resources must be
    // serviced before gameplay can consume the remaining host allowance.
    if (m_worldRayGeometry)
        pending |= m_frameWorkOwner->AdvanceRequired(m_worldRayGeometry->PreparationSource(), gpuAvailability);
    if (m_worldRayMaterials)
        pending |= m_frameWorkOwner->AdvanceRequired(m_worldRayMaterials->PreparationSource(), gpuAvailability);
    return pending;
}

bool InxVkCoreModular::AppendMeshUploadBlock(const SharedMeshKey &key, PendingSharedMeshBuffers &upload, bool vertex,
                                             VkDeviceSize bytes, FrameWorkOwner *owner)
{
    const auto &ticket = vertex ? upload.vertexUpload : upload.indexUpload;
    const auto offset = ticket->GetSubmittedBytes();
    const auto unit = vertex ? sizeof(float) : key.IndexBytes();
    if (!vertex && key.indexFormat == MeshIndexFormat::UInt16)
        return m_resourceManager.TryAppendIndex16Upload(ticket, upload.indices->data() + offset / unit, bytes, owner);

    const auto *data = vertex ? reinterpret_cast<const std::byte *>(upload.vertices->data())
                              : reinterpret_cast<const std::byte *>(upload.indices->data());
    if (!m_resourceManager.TryAppendBufferUpload(ticket, data + offset, bytes, owner, bytes == unit, unit,
                                                 {vertex ? upload.indexUpload.get() : nullptr}))
        return false;
    if (vertex && offset == 0) {
        ++m_submittedMeshUploadCount;
        m_asyncMeshUploadCount += ticket->IsAsync();
    }
    return true;
}

void InxVkCoreModular::PrepareSceneAssets(const std::vector<const DrawCall *> &draws, bool waitForMeshUploads)
{
    if (waitForMeshUploads)
        AdvanceEnsureFrame();
    std::unordered_set<uint64_t> geometry;
    std::unordered_set<InxMaterial *> materials;
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    if (!draws.empty() && m_frameWorkOwner && m_frameWorkOwner->IsActive() && !m_frameWorkOwner->IsLate() &&
        !waitForMeshUploads) {
        std::vector<const DrawCall *> geometryDraws;
        geometryDraws.reserve(draws.size());
        for (const auto *candidate : draws) {
            if (candidate && candidate->meshVertices && candidate->meshIndices &&
                geometry.insert(candidate->objectId).second)
                geometryDraws.push_back(candidate);
        }
        (void)PrepareObjectBuffersPointersBatch(geometryDraws);
    }
    for (const auto *candidate : draws) {
        const auto &draw = *candidate;
        if (draw.meshVertices && draw.meshIndices && geometry.insert(draw.objectId).second)
            (void)PrepareObjectBuffers(draw);
        const auto &material = draw.material;
        if (!material || !materials.insert(material.get()).second)
            continue;
        PrepareMaterialTextureAssets(material);
        for (const auto &[name, property] : material->GetAllProperties()) {
            if (property.type != MaterialPropertyType::Texture2D || material->HasRuntimeTextureOverride(name))
                continue;
            const auto &guid = std::get<std::string>(property.value);
            const auto metadata = database->GetMetaByGuid(guid);
            if (metadata && metadata->GetResourceType() == ResourceType::Texture)
                (void)ResolveTextureForMaterial(guid, name, material->GetTextureSampler(name), waitForMeshUploads);
        }
    }

    if (!waitForMeshUploads)
        return;

    // The explicit scene-open operation can wait for transfers. Reuse the
    // incremental uploader and bound each batch by its staging footprint.
    for (;;) {
        PumpPendingMeshUploads();
        VkDeviceSize remaining = rhi::UploadStagingPoolBytes;
        bool hasWork = false;
        {
            auto batch = m_resourceManager.OpenUploadBatchScope(nullptr, 1024 * 1024);
            for (auto &[key, upload] : m_pendingSharedMeshBuffers) {
                if (upload.requestedFrame != m_ensureFrameCounter)
                    continue;
                hasWork = true;
                for (const bool vertex : {true, false}) {
                    const auto &ticket = vertex ? upload.vertexUpload : upload.indexUpload;
                    if (ticket->GetSubmittedBytes() == ticket->GetSize())
                        continue;
                    if (ticket->IsPending())
                        break;
                    const auto bytes = (std::min)(ticket->GetSize() - ticket->GetSubmittedBytes(),
                                                  VkDeviceSize{rhi::MaxPooledUploadStagingClass});
                    const auto staging = vk::VkResourceManager::GetUploadStagingBytes(bytes);
                    if (staging > remaining)
                        break;
                    if (AppendMeshUploadBlock(key, upload, vertex, bytes, nullptr))
                        remaining -= staging;
                    if (ticket->GetSubmittedBytes() != ticket->GetSize())
                        break;
                }
            }
            batch.Flush();
        }
        if (!hasWork)
            break;
        m_resourceManager.DrainBufferUploads();
        if (m_resourceManager.GetPendingGpuTransferCount())
            throw std::runtime_error("Scene uploads did not finish");
    }

    // Graphics pipelines belong to the captured view graph. Its compiled live
    // pass contracts prepare only the required targets and keep the first
    // output pending until every demanded pipeline is published.
}

void InxVkCoreModular::PumpPendingMeshUploads()
{
    if (m_pendingSharedMeshBuffers.empty())
        return;
    // Pending uploads own CPU source storage until their accepted copies
    // finish. Count those internal owners separately from actual draw/world
    // publications only when a registry asset generation actually changed.
    auto &registry = AssetRegistry::Instance();
    for (auto pending = m_pendingSharedMeshBuffers.begin(); pending != m_pendingSharedMeshBuffers.end();) {
        const auto &key = pending->first;
        if (key.IsRegistryAsset() && key.runtimeVersion != registry.GetAssetVersion(key.assetGuid)) {
            const void *sourcePtr = pending->second.source.get();
            long internalOwners = 0;
            for (const auto &[otherKey, otherUpload] : m_pendingSharedMeshBuffers) {
                (void)otherKey;
                if (otherUpload.source.get() == sourcePtr)
                    ++internalOwners;
            }
            if (pending->second.source.use_count() == internalOwners) {
                m_assetMeshViewKeys.erase({key.assetGuid, key.runtimeVersion, key.geometryView});
                // Accepted copies remain owned by VkResourceManager until their
                // fences retire. Unsubmitted blocks no longer have a consumer.
                pending = m_pendingSharedMeshBuffers.erase(pending);
                continue;
            }
        }
        ++pending;
    }
    m_resourceManager.PollGpuUploads();
    bool publishedRuntimeMesh = false;
    for (auto pending = m_pendingSharedMeshBuffers.begin(); pending != m_pendingSharedMeshBuffers.end();) {
        const auto &key = pending->first;
        const bool vertexReady = m_resourceManager.TryPublishBufferUpload(pending->second.vertexUpload, false);
        const bool indexReady = m_resourceManager.TryPublishBufferUpload(pending->second.indexUpload, false);
        if (!vertexReady || !indexReady) {
            ++pending;
            continue;
        }

        SharedMeshBuffers buffers;
        buffers.vertexBuffer = pending->second.vertexUpload->GetBuffer();
        buffers.indexBuffer = pending->second.indexUpload->GetBuffer();
        buffers.vertexCount = key.vertexCount;
        buffers.indexCount = key.indexCount;
        buffers.indexFormat = key.indexFormat;
        PublishSharedMeshBuffers(key, std::move(buffers));
        publishedRuntimeMesh |= key.dynamicObjectId != 0;
        pending = m_pendingSharedMeshBuffers.erase(pending);
        ++m_completedMeshUploadCount;
    }
    // A runtime upload can arrive after its last view stopped using it.
    // Recheck the bindings and retire unclaimed generations after preparation.
    if (publishedRuntimeMesh)
        ++m_objectBufferRevision;
}

bool InxVkCoreModular::QueueSharedMeshUpload(const SharedMeshKey &key, const std::vector<Vertex> &vertices,
                                             const std::vector<uint32_t> &indices, std::shared_ptr<const void> source)
{
    if (const auto pending = m_pendingSharedMeshBuffers.find(key); pending != m_pendingSharedMeshBuffers.end()) {
        pending->second.requestedFrame = m_ensureFrameCounter;
        return true;
    }
    if (key.IsRegistryAsset() && !source)
        throw std::logic_error("Asset mesh upload requires its immutable geometry generation");
    PendingSharedMeshBuffers upload;
    upload.vertices = &vertices;
    upload.indices = &indices;
    upload.source = std::move(source);
    if (key.assetGuid.empty()) {
        const auto bytes = (upload.source ? vertices.capacity() : vertices.size()) * sizeof(Vertex) +
                           (upload.source ? indices.capacity() : indices.size()) * sizeof(uint32_t);
        upload.sourceStorage = m_frameWorkOwner->TryReserveCpuStorage(bytes);
        if (!upload.sourceStorage)
            return false;
    }
    if (!upload.source && key.assetGuid.empty()) {
        // Editor tools borrow mutable arrays for the current render only.
        auto snapshot = std::make_shared<MeshGeometry>();
        snapshot->vertices = vertices;
        snapshot->indices = indices;
        upload.vertices = &snapshot->vertices;
        upload.indices = &snapshot->indices;
        upload.source = std::move(snapshot);
    }
    upload.vertexUpload =
        m_resourceManager.CreateBufferUpload(vertices.size() * sizeof(Vertex), rhi::BufferUsageFlags::Vertex);
    upload.indexUpload =
        m_resourceManager.CreateBufferUpload(indices.size() * key.IndexBytes(), rhi::BufferUsageFlags::Index);
    if (!key.assetGuid.empty()) {
        const AssetMeshViewIdentity identity{key.assetGuid, key.runtimeVersion, key.geometryView};
        const auto [published, inserted] = m_assetMeshViewKeys.emplace(identity, key);
        if (!inserted && !(published->second == key))
            throw std::logic_error("Asset mesh view identity changed inside one runtime generation");
    }
    upload.token = ++m_meshWorkToken;
    upload.requestedFrame = m_ensureFrameCounter;
    m_pendingSharedMeshBuffers.emplace(key, std::move(upload));
    m_frameWorkOwner->Wake(m_meshWorkSource);
    return true;
}

void InxVkCoreModular::PrefetchMeshes(const std::vector<std::string> &guids)
{
    // Queue immutable geometry only. No fake visible object, no synchronous
    // submission. First use promotes the same pending tickets to required.
    auto &registry = AssetRegistry::Instance();
    for (const auto &guid : guids) {
        if (guid.empty() || !registry.IsLoaded(guid))
            continue;
        QueueAssetMeshView(guid, registry.GetAssetVersion(guid), MeshGeometryView::MergedModelSpace);
    }
}

void InxVkCoreModular::QueueHierarchyCompanionView(const std::string &assetGuid, uint64_t runtimeVersion,
                                                   MeshGeometryView currentView)
{
    if (assetGuid.empty())
        return;
    const MeshGeometryView companionView = currentView == MeshGeometryView::MergedModelSpace
                                               ? MeshGeometryView::NodeLocal
                                               : MeshGeometryView::MergedModelSpace;
    QueueAssetMeshView(assetGuid, runtimeVersion, companionView);
}

void InxVkCoreModular::QueueAssetMeshView(const std::string &assetGuid, uint64_t runtimeVersion, MeshGeometryView view)
{
    const AssetMeshViewIdentity identity{assetGuid, runtimeVersion, view};
    if (const auto known = m_assetMeshViewKeys.find(identity); known != m_assetMeshViewKeys.end()) {
        if (m_sharedMeshBuffers.find(known->second) != m_sharedMeshBuffers.end() ||
            m_pendingSharedMeshBuffers.find(known->second) != m_pendingSharedMeshBuffers.end())
            return;
        m_assetMeshViewKeys.erase(known);
    }
    auto &registry = AssetRegistry::Instance();
    if (!registry.IsLoaded(assetGuid) || registry.GetAssetVersion(assetGuid) != runtimeVersion)
        return;
    const uint8_t viewBit = view == MeshGeometryView::MergedModelSpace ? uint8_t{1} : uint8_t{2};
    if ((registry.GetMeshGpuViewResidencyMask(assetGuid, runtimeVersion) & viewBit) != 0)
        return;
    const auto mesh = registry.GetAsset<InxMesh>(assetGuid);
    if (!mesh)
        return;
    const auto source = mesh->GetModelSourceGeometry();
    if (!source && view == MeshGeometryView::NodeLocal)
        return;
    const auto geometry = view == MeshGeometryView::NodeLocal ? source : mesh->GetGeometrySnapshot();
    if (!geometry || geometry->vertices.empty() || geometry->indices.empty())
        throw std::logic_error("Mesh geometry is unavailable before GPU publication");
    const MeshIndexFormat format =
        ResolveMeshIndexFormat(mesh->GetIndexFormat(), geometry->vertices.size(), geometry->indices);
    const SharedMeshKey key{assetGuid, 0,   runtimeVersion, geometry->vertices.size(), geometry->indices.size(),
                            format,    view};
    (void)QueueSharedMeshUpload(key, geometry->vertices, geometry->indices, geometry);
}

InxVkCoreModular::PerObjectBuffers *InxVkCoreModular::PrepareObjectGeometry(const DrawCall &draw)
{
    const auto &vertices = *draw.meshVertices;
    const auto &indices = *draw.meshIndices;
    const auto &assetGuid = draw.meshAssetGuid;
    const auto geometryView = draw.meshGeometryView;
    const auto objectId = draw.objectId;
    const bool immutableLibraryMesh = assetGuid.rfind(CachedMeshGuidPrefix, 0) == 0;
    const auto runtimeVersion =
        (IsBuiltinMeshGuid(assetGuid) || immutableLibraryMesh) ? uint64_t{1} : draw.meshRuntimeVersion;
    // Small engine-owned overlays need to draw in the same frame as their
    // input. Each geometry revision gets an immutable, host-visible pair;
    // the regular mesh cache keeps prior pairs alive through GPU completion.
    const auto domain = draw.identity.domain;
    const bool smallComponentGizmo =
        domain == RenderDomain::ComponentGizmo &&
        vertices.size() * sizeof(Vertex) + indices.size() * sizeof(uint32_t) <= rhi::InlineBufferUpdateBytes;
    const bool editorOverlay =
        domain == RenderDomain::EditorTool || domain == RenderDomain::EditorGizmo || smallComponentGizmo;
    const auto requestedIndexFormat = editorOverlay ? MeshIndexFormat::UInt32 : draw.meshIndexFormat;
    const bool cpuGeometryReleased = vertices.empty() || indices.empty();
    if (!assetGuid.empty() && runtimeVersion == 0)
        throw std::invalid_argument("Mesh GPU identity requires GUID and runtime version together");
    auto objectIt = m_perObjectBuffers.find(objectId);
    if (objectIt != m_perObjectBuffers.end()) {
        auto &binding = objectIt->second;
        // All views of this object use the same captured draw source. A stamp
        // can represent a deferred replacement that kept the old binding alive.
        if (binding.ensuredOnFrame == m_ensureFrameCounter)
            return binding.requestedGeometryReady ? &binding : nullptr;
        const bool generationMatches = (runtimeVersion == 0 || binding.sharedKey.runtimeVersion == runtimeVersion) &&
                                       binding.sharedKey.assetGuid == assetGuid &&
                                       binding.sharedKey.geometryView == geometryView;
        const bool sourceMatches =
            !draw.forceBufferUpdate && binding.lastVertexPtr == vertices.data() &&
            binding.lastIndexPtr == indices.data() && binding.vertexCount == vertices.size() &&
            binding.indexCount == indices.size() &&
            (requestedIndexFormat == MeshIndexFormat::Auto || binding.indexFormat == requestedIndexFormat);
        // Captured World publications can retain forceBufferUpdate from their
        // first publication, or hold a different CPU view of the same mesh.
        // A versioned geometry generation already identifies immutable bytes.
        if (generationMatches && (runtimeVersion != 0 || cpuGeometryReleased || sourceMatches)) {
            binding.ensuredOnFrame = m_ensureFrameCounter;
            if (!binding.requestedGeometryReady) {
                binding.requestedGeometryReady = true;
                ++m_objectBufferRevision;
            }
            if (runtimeVersion != 0 || cpuGeometryReleased) {
                if (const auto shared = m_sharedMeshBuffers.find(binding.sharedKey);
                    shared != m_sharedMeshBuffers.end())
                    shared->second.lastUsedFrame = m_ensureFrameCounter;
            }
            return &binding;
        }
    }

    SharedMeshKey sharedKey;
    if (!assetGuid.empty()) {
        const AssetMeshViewIdentity identity{assetGuid, runtimeVersion, geometryView};
        const auto known = m_assetMeshViewKeys.find(identity);
        if (known != m_assetMeshViewKeys.end()) {
            sharedKey = known->second;
            if (!cpuGeometryReleased &&
                (sharedKey.vertexCount != vertices.size() || sharedKey.indexCount != indices.size()))
                throw std::logic_error("Asset mesh geometry changed without publishing a new runtime generation");
            if (requestedIndexFormat != MeshIndexFormat::Auto && requestedIndexFormat != sharedKey.indexFormat)
                throw std::logic_error("Asset mesh index format changed without publishing a new runtime generation");
        } else {
            if (cpuGeometryReleased)
                throw std::runtime_error("Mesh GPU generation has no published geometry view identity");
            sharedKey = {assetGuid,      0,
                         runtimeVersion, vertices.size(),
                         indices.size(), ResolveMeshIndexFormat(requestedIndexFormat, vertices.size(), indices),
                         geometryView};
        }
    } else {
        // Mutable draw producers supply a revision. Unversioned runtime
        // geometry has fixed topology and storage for this draw identity.
        sharedKey = {{},
                     draw.meshUsesDetachedStorage ? 0 : objectId,
                     runtimeVersion,
                     vertices.size(),
                     indices.size(),
                     ResolveMeshIndexFormat(requestedIndexFormat, vertices.size(), indices),
                     geometryView};
    }

    auto sharedIt = m_sharedMeshBuffers.find(sharedKey);
    if (editorOverlay) {
        if (sharedIt == m_sharedMeshBuffers.end()) {
            SharedMeshBuffers buffers;
            buffers.vertexBuffer = m_resourceManager.CreateHostDrawBuffer(
                vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            buffers.indexBuffer = m_resourceManager.CreateHostDrawBuffer(
                indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            buffers.vertexCount = vertices.size();
            buffers.indexCount = indices.size();
            PublishSharedMeshBuffers(sharedKey, std::move(buffers));
            sharedIt = m_sharedMeshBuffers.find(sharedKey);
        }
    } else if (sharedKey.dynamicObjectId) {
        // Finish one captured revision per object. Continually changing
        // procedural geometry can publish intermediate complete revisions.
        auto active = m_runtimeMeshUploads.find(objectId);
        if (active != m_runtimeMeshUploads.end() && !(active->second.key == sharedKey)) {
            const auto pending = m_pendingSharedMeshBuffers.find(active->second.key);
            if (pending != m_pendingSharedMeshBuffers.end() && pending->second.vertexUpload->GetSubmittedBytes() == 0) {
                m_pendingSharedMeshBuffers.erase(pending);
                m_runtimeMeshUploads.erase(active);
                active = m_runtimeMeshUploads.end();
            }
        }
        if (active != m_runtimeMeshUploads.end()) {
            const auto pending = m_pendingSharedMeshBuffers.find(active->second.key);
            const auto completed = m_sharedMeshBuffers.find(active->second.key);
            if (pending != m_pendingSharedMeshBuffers.end() && completed == m_sharedMeshBuffers.end()) {
                active->second.requestedFrame = m_ensureFrameCounter;
                pending->second.requiredFrame = m_ensureFrameCounter;
            } else {
                // Completion may have been retired before the requested draw bound it.
                // An upload record with no remaining work must allow a new request.
                if (sharedIt == m_sharedMeshBuffers.end())
                    sharedIt = completed;
                m_runtimeMeshUploads.erase(active);
                active = m_runtimeMeshUploads.end();
            }
        }
        const bool requestedReady = sharedIt != m_sharedMeshBuffers.end() && sharedIt->first == sharedKey;
        if (!requestedReady && active == m_runtimeMeshUploads.end() &&
            QueueSharedMeshUpload(sharedKey, vertices, indices, draw.meshDataOwner))
            m_runtimeMeshUploads.emplace(objectId, RuntimeMeshUpload{sharedKey, m_ensureFrameCounter});
    } else if (!cpuGeometryReleased) {
        if (sharedIt == m_sharedMeshBuffers.end())
            (void)QueueSharedMeshUpload(sharedKey, vertices, indices, draw.meshDataOwner);
        if (sharedKey.IsRegistryAsset())
            QueueHierarchyCompanionView(assetGuid, runtimeVersion, geometryView);
    }
    if (auto pending = m_pendingSharedMeshBuffers.find(sharedKey); pending != m_pendingSharedMeshBuffers.end()) {
        const bool firstDemand = pending->second.requiredFrame != m_ensureFrameCounter;
        pending->second.requiredFrame = m_ensureFrameCounter;
        // One-off mesh revisions are staged, not vkCmdUpdateBuffer commands.
        // Let a bounded vertex/index pair larger than 64 KiB use this view's
        // remaining slice. The owner still meters transfer bytes and GPU work.
        constexpr uint64_t maxViewUploadBytes = 256 * 1024;
        if (firstDemand && sharedKey.IsRegistryAsset() && m_frameWorkOwner && m_frameWorkOwner->IsActive() &&
            !m_frameWorkOwner->IsLate() && !m_requiredMeshOnly && !m_frameWorkOwner->IsGpuForegroundBlocked() &&
            vertices.size() * sizeof(Vertex) + indices.size() * sharedKey.IndexBytes() <= maxViewUploadBytes &&
            !m_backend.GetFramePressure().recordingFrames) {
            if (m_deferViewMeshAdvance) {
                m_deferredViewMeshAdvanceNeeded = true;
            } else {
                const RequiredMeshScope scope(m_requiredMeshOnly);
                (void)m_frameWorkOwner->AdvanceDependency(m_meshWorkSource, [] { return FrameGpuAvailability::Ready; });
                // Publication can insert multiple pairs and rehash the residency table.
                sharedIt = m_sharedMeshBuffers.find(sharedKey);
            }
        }
    }
    if (sharedIt == m_sharedMeshBuffers.end()) {
        // Read/Write-disabled Player assets rebind the resident generation.
        if (cpuGeometryReleased)
            throw std::runtime_error("Mesh CPU geometry was released before its GPU generation became resident");
        // Render with the last complete pair while the requested revision is
        // private. A view with deferred geometry cannot reuse its bindings.
        if (objectIt != m_perObjectBuffers.end() && !m_deferredViewMeshAdvanceNeeded) {
            objectIt->second.ensuredOnFrame = m_ensureFrameCounter;
            if (objectIt->second.requestedGeometryReady) {
                objectIt->second.requestedGeometryReady = false;
                ++m_objectBufferRevision;
            }
        }
        return nullptr;
    }

    const bool requestedReady = sharedIt->first == sharedKey;
    PerObjectBuffers objectBuffers;
    objectBuffers.vertexBuffer = sharedIt->second.vertexBuffer;
    objectBuffers.indexBuffer = sharedIt->second.indexBuffer;
    objectBuffers.vertexCount = sharedIt->second.vertexCount;
    objectBuffers.indexCount = sharedIt->second.indexCount;
    objectBuffers.indexFormat = sharedIt->second.indexFormat;
    objectBuffers.sharedKey = sharedIt->first;
    objectBuffers.lastVertexPtr = requestedReady ? vertices.data() : nullptr;
    objectBuffers.lastIndexPtr = requestedReady ? indices.data() : nullptr;
    objectBuffers.ensuredOnFrame = m_ensureFrameCounter;
    objectBuffers.requestedGeometryReady = requestedReady;

    m_residentVertexObjects.erase(objectId);
    auto binding = m_perObjectBuffers.insert_or_assign(objectId, std::move(objectBuffers)).first;
    ++m_objectBufferRevision;
    sharedIt->second.lastUsedFrame = m_ensureFrameCounter;
    if (m_meshGpuResidentBytes > m_meshGpuBudgetBytes)
        (void)TrimMeshGpuBudget();
    return requestedReady ? &binding->second : nullptr;
}

bool InxVkCoreModular::PrepareObjectBuffers(const DrawCall &draw)
{
    if (draw.meshAssetGuid.empty() && (draw.meshVertices->empty() || draw.meshIndices->empty()))
        return true;
    auto *binding = PrepareObjectGeometry(draw);
    if (!binding)
        return false;
    const auto &buffer = draw.meshVertexBuffer;
    if (binding->residentVertexBuffer == buffer)
        return true;
    VkBuffer residentVertex = VK_NULL_HANDLE;
    if (buffer) {
        auto &device = m_backend.Device().GetRhiDevice();
        if (buffer->GetHost().device.GetDeviceId() != device.GetDeviceId())
            throw std::invalid_argument("Resident mesh vertex buffer belongs to another rendering device");
        const uint64_t requiredBytes = static_cast<uint64_t>(binding->vertexCount) * sizeof(Vertex);
        const auto &desc = buffer->GetDesc();
        if (desc.scalarType != rhi::ComputeScalarType::Float32 || desc.lanes != 1 ||
            buffer->GetByteSize() < requiredBytes || buffer->GetByteSize() % sizeof(Vertex) != 0)
            throw std::invalid_argument(
                "Resident mesh vertex buffer must use canonical Vertex storage with capacity >= vertex_count");
        // Indirect mesh batches capture vertex handles during view preparation,
        // before frame submission registers the allocation's producer ticket.
        residentVertex = device.Resolve(buffer->GetBuffer());
        if (residentVertex == VK_NULL_HANDLE)
            throw std::runtime_error("Resident mesh vertex buffer has no Vulkan allocation");
        m_residentVertexObjects.insert(draw.objectId);
    } else {
        m_residentVertexObjects.erase(draw.objectId);
    }
    binding->residentVertexBuffer = buffer;
    binding->residentVertexHandle = residentVertex;
    ++m_objectBufferRevision;
    InvalidateDrawBufferCaches();
    return true;
}

bool InxVkCoreModular::PrepareObjectBuffersBatch(const std::vector<DrawCall> &draws)
{
    if (m_deferViewMeshAdvance) {
        bool ready = true;
        bool hasLastEnsured = false;
        uint64_t lastEnsuredId = 0;
        for (const auto &draw : draws) {
            if ((hasLastEnsured && draw.objectId == lastEnsuredId) || !draw.meshVertices || !draw.meshIndices)
                continue;
            hasLastEnsured = true;
            lastEnsuredId = draw.objectId;
            ready &= PrepareObjectBuffers(draw);
        }
        return ready;
    }

    bool ready = true;
    std::vector<const DrawCall *> deferred;
    {
        const DeferredViewMeshAdvanceScope deferScope(m_deferViewMeshAdvance, m_deferredViewMeshAdvanceNeeded);
        bool hasLastEnsured = false;
        uint64_t lastEnsuredId = 0;
        for (const auto &draw : draws) {
            if ((hasLastEnsured && draw.objectId == lastEnsuredId) || !draw.meshVertices || !draw.meshIndices)
                continue;
            hasLastEnsured = true;
            lastEnsuredId = draw.objectId;
            m_deferredViewMeshAdvanceNeeded = false;
            const bool itemReady = PrepareObjectBuffers(draw);
            if (!itemReady && m_deferredViewMeshAdvanceNeeded)
                deferred.push_back(&draw);
            else
                ready &= itemReady;
        }
    }
    if (!deferred.empty()) {
        {
            const RequiredMeshScope scope(m_requiredMeshOnly);
            (void)m_frameWorkOwner->AdvanceDependency(m_meshWorkSource, [] { return FrameGpuAvailability::Ready; });
        }
        for (const DrawCall *draw : deferred)
            ready &= PrepareObjectBuffers(*draw);
    }
    return ready;
}

bool InxVkCoreModular::PrepareObjectBuffersPointersBatch(const std::vector<const DrawCall *> &draws)
{
    if (m_deferViewMeshAdvance) {
        bool ready = true;
        bool hasLastEnsured = false;
        uint64_t lastEnsuredId = 0;
        for (const DrawCall *draw : draws) {
            if (!draw || (hasLastEnsured && draw->objectId == lastEnsuredId) || !draw->meshVertices ||
                !draw->meshIndices)
                continue;
            hasLastEnsured = true;
            lastEnsuredId = draw->objectId;
            ready &= PrepareObjectBuffers(*draw);
        }
        return ready;
    }

    bool ready = true;
    std::vector<const DrawCall *> deferred;
    {
        const DeferredViewMeshAdvanceScope deferScope(m_deferViewMeshAdvance, m_deferredViewMeshAdvanceNeeded);
        bool hasLastEnsured = false;
        uint64_t lastEnsuredId = 0;
        for (const DrawCall *draw : draws) {
            if (!draw || (hasLastEnsured && draw->objectId == lastEnsuredId) || !draw->meshVertices ||
                !draw->meshIndices)
                continue;
            hasLastEnsured = true;
            lastEnsuredId = draw->objectId;
            m_deferredViewMeshAdvanceNeeded = false;
            const bool itemReady = PrepareObjectBuffers(*draw);
            if (!itemReady && m_deferredViewMeshAdvanceNeeded)
                deferred.push_back(draw);
            else
                ready &= itemReady;
        }
    }
    if (!deferred.empty()) {
        {
            const RequiredMeshScope scope(m_requiredMeshOnly);
            (void)m_frameWorkOwner->AdvanceDependency(m_meshWorkSource, [] { return FrameGpuAvailability::Ready; });
        }
        for (const DrawCall *draw : deferred)
            ready &= PrepareObjectBuffers(*draw);
    }
    return ready;
}

void InxVkCoreModular::CaptureResidentPoseValues(const std::vector<std::shared_ptr<const RenderPoseValue>> &poseValues,
                                                 const std::vector<DrawCall> &draws,
                                                 const std::vector<DrawCall> &shadowDraws)
{
    if (!m_residentVertexObjects.empty()) {
        CaptureResidentGeometryReads(draws, shadowDraws);
        return;
    }
    for (const auto &pose : poseValues) {
        if (pose)
            CapturePoseRead(pose);
    }
}

void InxVkCoreModular::CaptureResidentGeometryReads(const std::vector<DrawCall> &draws,
                                                    const std::vector<DrawCall> &shadowDraws)
{
    auto &device = m_backend.Device().GetRhiDevice();
    bool changed = false;
    const bool hasResidentVertices = !m_residentVertexObjects.empty();
    const RenderPoseValue *lastPose = nullptr;
    const auto capture = [&](const auto &list) {
        uint64_t previous = 0;
        for (const auto &draw : list) {
            if (const auto *pose = draw.devicePose.value.get()) {
                if (pose != lastPose) {
                    lastPose = pose;
                    CapturePoseRead(draw.devicePose.value);
                }
            }
            if (!hasResidentVertices || draw.objectId == previous)
                continue;
            previous = draw.objectId;
            if (m_residentVertexObjects.find(draw.objectId) == m_residentVertexObjects.end())
                continue;
            auto &buffers = m_perObjectBuffers.at(draw.objectId);
            const auto &buffer = buffers.residentVertexBuffer;
            const auto allocation = buffer->GetAllocation();
            const auto native = device.Resolve(allocation->GetBuffer());
            if (native == VK_NULL_HANDLE)
                throw std::runtime_error("Resident mesh vertex buffer has no Vulkan allocation");
            changed |= buffers.residentVertexHandle != native;
            buffers.residentVertexHandle = native;
            if (m_frameResidentVertexReads.insert(allocation.get()).second) {
                RegisterFrameBufferReadDependency(allocation->GetLastWriteSubmission(),
                                                  rhi::PipelineStage::VertexInput);
                m_frameSubmission.Retain(
                    std::make_shared<rhi::ComputeBufferState>(buffer->GetDesc(), allocation, true));
            }
        }
    };
    capture(draws);
    if (&shadowDraws != &draws)
        capture(shadowDraws);
    if (changed) {
        // The authored draw lists still refer to the same object bindings.
        // Only their resolved vertex handles and derived draw caches changed.
        m_drawListBufferRevision = 0;
        m_shadowListBufferRevision = 0;
        InvalidateDrawBufferCaches();
    }
}

void InxVkCoreModular::KeepObjectBuffers(const std::vector<DrawCall> &drawCalls, const SceneShadowMeshDemand *shadows)
{
    uint64_t previous = 0;
    const bool hasRuntimeUploads = !m_runtimeMeshUploads.empty();
    for (const auto &draw : drawCalls) {
        if (draw.objectId == previous || (shadows && !shadows->Includes(draw)))
            continue;
        previous = draw.objectId;
        const auto binding = m_perObjectBuffers.find(draw.objectId);
        if (binding != m_perObjectBuffers.end())
            binding->second.ensuredOnFrame = m_ensureFrameCounter;
        if (hasRuntimeUploads) {
            const auto upload = m_runtimeMeshUploads.find(draw.objectId);
            if (upload != m_runtimeMeshUploads.end()) {
                upload->second.requestedFrame = m_ensureFrameCounter;
                if (const auto pending = m_pendingSharedMeshBuffers.find(upload->second.key);
                    pending != m_pendingSharedMeshBuffers.end())
                    pending->second.requiredFrame = m_ensureFrameCounter;
            }
        }
    }
}

size_t InxVkCoreModular::CleanupUnusedBuffersByFrameStamp()
{
    bool anyRemoved = false;
    for (auto it = m_perObjectBuffers.begin(); it != m_perObjectBuffers.end();) {
        if (it->second.ensuredOnFrame != m_ensureFrameCounter) {
            m_residentVertexObjects.erase(it->first);
            auto shared = m_sharedMeshBuffers.find(it->second.sharedKey);
            if (shared != m_sharedMeshBuffers.end())
                shared->second.lastUsedFrame = m_ensureFrameCounter;
            it = m_perObjectBuffers.erase(it);
            anyRemoved = true;
        } else {
            ++it;
        }
    }

    if (anyRemoved)
        ++m_objectBufferRevision;

    RetireUnusedRuntimeMeshBuffers();
    if (anyRemoved)
        (void)TrimMeshGpuBudget();

    return m_perObjectBuffers.size();
}

void InxVkCoreModular::RetireUnusedRuntimeMeshBuffers()
{
    for (auto active = m_runtimeMeshUploads.begin(); active != m_runtimeMeshUploads.end();) {
        if (active->second.requestedFrame == m_ensureFrameCounter) {
            ++active;
            continue;
        }
        m_pendingSharedMeshBuffers.erase(active->second.key);
        active = m_runtimeMeshUploads.erase(active);
    }
    for (auto pending = m_pendingSharedMeshBuffers.begin(); pending != m_pendingSharedMeshBuffers.end();) {
        const auto &key = pending->first;
        if (key.assetGuid.empty() && !key.dynamicObjectId && pending->second.requestedFrame != m_ensureFrameCounter &&
            pending->second.source.use_count() == 1)
            pending = m_pendingSharedMeshBuffers.erase(pending);
        else
            ++pending;
    }
    if (m_dynamicObjectSharedMeshCount == 0)
        return;
    // Losing a camera binding does not destroy its mesh. Keep completed
    // geometry in the existing budgeted LRU cache while the owning object
    // still exists in a prepared RenderWorld, and retire dynamic object
    // meshes once the owning object leaves all prepared worlds.
    std::unordered_set<uint64_t> checkedLiveDynamicObjects;
    bool builtLiveDynamicObjects = false;
    const auto isDynamicObjectLive = [&](uint64_t dynamicId) {
        if (!builtLiveDynamicObjects) {
            builtLiveDynamicObjects = true;
            const auto &bridge = SceneRenderBridge::Instance();
            const auto collectFrame = [&](const std::shared_ptr<const RenderWorldFrame> &frame) {
                if (!frame)
                    return;
                for (const auto &proxy : frame->Proxies())
                    checkedLiveDynamicObjects.insert(proxy.structural.objectId);
            };
            collectFrame(bridge.AcquirePreparedEditorFrame());
            collectFrame(bridge.AcquirePreparedGameFrame());
            for (const auto &pub : bridge.AcquirePreparedRuntimePublications())
                if (pub)
                    collectFrame(pub->world);
        }
        return checkedLiveDynamicObjects.find(dynamicId) != checkedLiveDynamicObjects.end();
    };
    for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end();) {
        const auto &key = entry->first;
        if (key.dynamicObjectId == 0) {
            ++entry;
            continue;
        }
        const auto object = m_perObjectBuffers.find(key.dynamicObjectId);
        const auto requested = m_runtimeMeshUploads.find(key.dynamicObjectId);
        // The view can still own a completed upload before its first binding.
        if ((object != m_perObjectBuffers.end() && object->second.sharedKey == key) ||
            (requested != m_runtimeMeshUploads.end() && requested->second.key == key) ||
            isDynamicObjectLive(key.dynamicObjectId)) {
            ++entry;
            continue;
        }
        --m_dynamicObjectSharedMeshCount;
        SharedMeshBuffers retired = std::move(entry->second);
        entry = m_sharedMeshBuffers.erase(entry);
        RetireSharedMeshBuffers(std::move(retired), false);
    }
}

void InxVkCoreModular::InvalidateMeshCache(const std::string &meshGuid)
{
    if (meshGuid.empty())
        throw std::invalid_argument("Mesh GPU invalidation requires an asset identity");
    for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end();) {
        if (entry->first.assetGuid != meshGuid) {
            ++entry;
            continue;
        }
        if (entry->first.dynamicObjectId != 0)
            --m_dynamicObjectSharedMeshCount;
        SharedMeshBuffers retired = std::move(entry->second);
        entry = m_sharedMeshBuffers.erase(entry);
        RetireSharedMeshBuffers(std::move(retired), false);
    }
    for (auto entry = m_pendingSharedMeshBuffers.begin(); entry != m_pendingSharedMeshBuffers.end();) {
        if (entry->first.assetGuid == meshGuid)
            entry = m_pendingSharedMeshBuffers.erase(entry);
        else
            ++entry;
    }
    for (auto entry = m_assetMeshViewKeys.begin(); entry != m_assetMeshViewKeys.end();) {
        if (entry->first.assetGuid == meshGuid)
            entry = m_assetMeshViewKeys.erase(entry);
        else
            ++entry;
    }
    ++m_objectBufferRevision;
}

void InxVkCoreModular::PublishSharedMeshBuffers(const SharedMeshKey &key, SharedMeshBuffers buffers)
{
    if (!buffers.vertexBuffer || !buffers.indexBuffer || !buffers.vertexBuffer->IsValid() ||
        !buffers.indexBuffer->IsValid())
        throw std::invalid_argument("Cannot publish invalid shared mesh buffers");
    const uint64_t vertexBytes = buffers.vertexBuffer->GetSize();
    const uint64_t indexBytes = buffers.indexBuffer->GetSize();
    if (vertexBytes == 0 || indexBytes == 0 || indexBytes > std::numeric_limits<uint64_t>::max() - vertexBytes)
        throw std::overflow_error("Invalid shared mesh GPU byte size");
    buffers.residentBytes = vertexBytes + indexBytes;
    buffers.lastUsedFrame = m_ensureFrameCounter;

    auto existing = m_sharedMeshBuffers.find(key);
    if (existing != m_sharedMeshBuffers.end()) {
        if (existing->first.dynamicObjectId != 0)
            --m_dynamicObjectSharedMeshCount;
        SharedMeshBuffers retired = std::move(existing->second);
        m_sharedMeshBuffers.erase(existing);
        RetireSharedMeshBuffers(std::move(retired), false);
    }
    if (buffers.residentBytes > std::numeric_limits<uint64_t>::max() - m_meshGpuResidentBytes)
        throw std::overflow_error("Mesh GPU residency byte counter overflow");
    m_meshGpuResidentBytes += buffers.residentBytes;
    const auto [inserted, didInsert] = m_sharedMeshBuffers.emplace(key, std::move(buffers));
    (void)inserted;
    if (!didInsert)
        throw std::logic_error("Shared mesh cache rejected a unique key");
    if (key.dynamicObjectId != 0)
        ++m_dynamicObjectSharedMeshCount;
    if (key.IsRegistryAsset()) {
        auto &registry = AssetRegistry::Instance();
        registry.MarkMeshGpuViewResident(key.assetGuid, key.runtimeVersion, key.geometryView);
        // A packaged Player retains immutable GPU storage as the authoritative
        // render copy. Hierarchical assets release only after both merged and
        // node-local view identities have been published for this generation.
        if (IsPackagedPlayerRuntime())
            (void)registry.ReleaseMeshCpuGeometry(key.assetGuid, key.runtimeVersion);
    }
    // Keep the latest complete generation across camera visibility changes.
    // Replacements retire old ownership; existing draws retain their leases
    // until the GPU completes, just as they do for ordinary budget eviction.
    // Asset mesh versions start at 1, so version 1 cannot supersede an older
    // resident generation and does not need an O(N) residency table sweep.
    const bool maySupersedeAsset = !key.assetGuid.empty() && key.runtimeVersion > 1;
    const bool maySupersedeDynamic = key.assetGuid.empty() && key.dynamicObjectId != 0 && key.runtimeVersion > 0 &&
                                     m_dynamicObjectSharedMeshCount > 1;
    if (maySupersedeAsset || maySupersedeDynamic) {
        for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end();) {
            const bool sameSource = !key.assetGuid.empty() ? entry->first.assetGuid == key.assetGuid
                                                           : entry->first.assetGuid.empty() &&
                                                                 entry->first.dynamicObjectId == key.dynamicObjectId;
            if (sameSource && entry->first.runtimeVersion < key.runtimeVersion) {
                if (entry->first.dynamicObjectId != 0)
                    --m_dynamicObjectSharedMeshCount;
                SharedMeshBuffers retired = std::move(entry->second);
                entry = m_sharedMeshBuffers.erase(entry);
                RetireSharedMeshBuffers(std::move(retired), false);
            } else {
                ++entry;
            }
        }
    }
    if (maySupersedeAsset) {
        for (auto entry = m_assetMeshViewKeys.begin(); entry != m_assetMeshViewKeys.end();) {
            if (entry->first.assetGuid == key.assetGuid && entry->first.runtimeVersion < key.runtimeVersion)
                entry = m_assetMeshViewKeys.erase(entry);
            else
                ++entry;
        }
    }
}

void InxVkCoreModular::RetireSharedMeshBuffers(SharedMeshBuffers buffers, bool eviction)
{
    if (!buffers.vertexBuffer || !buffers.indexBuffer || buffers.residentBytes == 0)
        throw std::logic_error("Cannot retire invalid shared mesh residency");
    m_retiredMeshLeases.push_back({buffers.vertexBuffer, buffers.indexBuffer, buffers.residentBytes});
    auto retired = std::make_shared<SharedMeshBuffers>(std::move(buffers));
    m_deletionQueue.Retire([retired = std::move(retired)]() mutable {
        retired->vertexBuffer.reset();
        retired->indexBuffer.reset();
    });
    if (eviction)
        ++m_meshGpuEvictionCount;
}

void InxVkCoreModular::SweepRetiredMeshLeases() const
{
    size_t writeIndex = 0;
    for (size_t index = 0; index < m_retiredMeshLeases.size(); ++index) {
        const auto &lease = m_retiredMeshLeases[index];
        if (lease.vertexBuffer.expired() && lease.indexBuffer.expired()) {
            if (lease.residentBytes > m_meshGpuResidentBytes)
                throw std::logic_error("Mesh GPU residency byte counter underflow");
            m_meshGpuResidentBytes -= lease.residentBytes;
            continue;
        }
        if (writeIndex != index)
            m_retiredMeshLeases[writeIndex] = std::move(m_retiredMeshLeases[index]);
        ++writeIndex;
    }
    m_retiredMeshLeases.resize(writeIndex);
}

uint64_t InxVkCoreModular::GetMeshGpuResidentBytes() const
{
    SweepRetiredMeshLeases();
    return m_meshGpuResidentBytes;
}

size_t InxVkCoreModular::GetRetiredMeshGpuLeaseCount() const
{
    SweepRetiredMeshLeases();
    return m_retiredMeshLeases.size();
}

std::vector<GpuAssetResidencyRecord> InxVkCoreModular::GetAssetMeshGpuResidency() const
{
    std::vector<GpuAssetResidencyRecord> records;
    records.reserve(m_sharedMeshBuffers.size() + m_pendingSharedMeshBuffers.size());
    for (const auto &[key, buffers] : m_sharedMeshBuffers) {
        if (key.assetGuid.empty())
            continue;
        const bool pinned = (buffers.vertexBuffer && buffers.vertexBuffer.use_count() != 1) ||
                            (buffers.indexBuffer && buffers.indexBuffer.use_count() != 1);
        records.push_back({key.assetGuid, key.runtimeVersion, GpuAssetDomain::Mesh, buffers.residentBytes,
                           buffers.lastUsedFrame, false, pinned});
    }
    for (const auto &[key, uploads] : m_pendingSharedMeshBuffers) {
        if (key.assetGuid.empty())
            continue;
        const uint64_t bytes = uploads.vertexUpload->GetDestinationBytes() + uploads.indexUpload->GetDestinationBytes();
        records.push_back(
            {key.assetGuid, key.runtimeVersion, GpuAssetDomain::Mesh, bytes, m_ensureFrameCounter, true, true});
    }
    return records;
}

std::vector<GpuAssetResidencyRecord> InxVkCoreModular::GetAssetGpuResidency() const
{
    auto records = GetAssetMeshGpuResidency();
    auto textures = GetAssetTextureGpuResidency();
    records.insert(records.end(), textures.begin(), textures.end());
    return records;
}

size_t InxVkCoreModular::GetRuntimeMeshGpuEntryCount() const
{
    return static_cast<size_t>(std::count_if(m_sharedMeshBuffers.begin(), m_sharedMeshBuffers.end(),
                                             [](const auto &entry) { return entry.first.assetGuid.empty(); }));
}

uint64_t InxVkCoreModular::GetRuntimeMeshGpuResidentBytes() const
{
    uint64_t bytes = 0;
    for (const auto &[key, buffers] : m_sharedMeshBuffers) {
        if (key.assetGuid.empty())
            bytes += buffers.residentBytes;
    }
    return bytes;
}

uint64_t InxVkCoreModular::GetRetiredMeshGpuLeaseBytes() const
{
    SweepRetiredMeshLeases();
    uint64_t bytes = 0;
    for (const auto &lease : m_retiredMeshLeases)
        bytes += lease.residentBytes;
    return bytes;
}

GpuEvictionCandidate InxVkCoreModular::PeekOldestMeshGpuEvictable() const
{
    auto candidate = m_sharedMeshBuffers.end();
    for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end(); ++entry) {
        if (!entry->first.assetGuid.empty() &&
            AssetRegistry::Instance().IsMeshGpuResidencyRequired(entry->first.assetGuid, entry->first.runtimeVersion))
            continue;
        if (!entry->second.vertexBuffer || !entry->second.indexBuffer || entry->second.vertexBuffer.use_count() != 1 ||
            entry->second.indexBuffer.use_count() != 1 || entry->second.lastUsedFrame >= m_ensureFrameCounter)
            continue;
        if (candidate == m_sharedMeshBuffers.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_sharedMeshBuffers.end())
        return {};
    return {candidate->second.lastUsedFrame, candidate->second.residentBytes, true};
}

uint64_t InxVkCoreModular::EvictOldestMeshGpu()
{
    auto candidate = m_sharedMeshBuffers.end();
    for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end(); ++entry) {
        if (!entry->first.assetGuid.empty() &&
            AssetRegistry::Instance().IsMeshGpuResidencyRequired(entry->first.assetGuid, entry->first.runtimeVersion))
            continue;
        if (!entry->second.vertexBuffer || !entry->second.indexBuffer || entry->second.vertexBuffer.use_count() != 1 ||
            entry->second.indexBuffer.use_count() != 1 || entry->second.lastUsedFrame >= m_ensureFrameCounter)
            continue;
        if (candidate == m_sharedMeshBuffers.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
            candidate = entry;
    }
    if (candidate == m_sharedMeshBuffers.end())
        return 0;
    if (candidate->first.dynamicObjectId != 0)
        --m_dynamicObjectSharedMeshCount;
    SharedMeshBuffers retired = std::move(candidate->second);
    const uint64_t bytes = retired.residentBytes;
    m_sharedMeshBuffers.erase(candidate);
    RetireSharedMeshBuffers(std::move(retired), true);
    return bytes;
}

void InxVkCoreModular::SetMeshGpuBudgetBytes(uint64_t bytes)
{
    if (bytes == 0)
        throw std::invalid_argument("GPU mesh budget must be greater than zero");
    m_meshGpuBudgetBytes = bytes;
    (void)TrimMeshGpuBudget();
}

size_t InxVkCoreModular::TrimMeshGpuBudget()
{
    SweepRetiredMeshLeases();
    size_t evicted = 0;
    while (m_meshGpuResidentBytes > m_meshGpuBudgetBytes) {
        auto candidate = m_sharedMeshBuffers.end();
        for (auto entry = m_sharedMeshBuffers.begin(); entry != m_sharedMeshBuffers.end(); ++entry) {
            if (!entry->first.assetGuid.empty() && AssetRegistry::Instance().IsMeshGpuResidencyRequired(
                                                       entry->first.assetGuid, entry->first.runtimeVersion))
                continue;
            if (!entry->second.vertexBuffer || !entry->second.indexBuffer ||
                entry->second.vertexBuffer.use_count() != 1 || entry->second.indexBuffer.use_count() != 1 ||
                entry->second.lastUsedFrame >= m_ensureFrameCounter)
                continue;
            if (candidate == m_sharedMeshBuffers.end() || entry->second.lastUsedFrame < candidate->second.lastUsedFrame)
                candidate = entry;
        }
        if (candidate == m_sharedMeshBuffers.end())
            break;
        if (candidate->first.dynamicObjectId != 0)
            --m_dynamicObjectSharedMeshCount;
        SharedMeshBuffers retired = std::move(candidate->second);
        m_sharedMeshBuffers.erase(candidate);
        RetireSharedMeshBuffers(std::move(retired), true);
        ++evicted;
    }
    return evicted;
}

} // namespace infernux
