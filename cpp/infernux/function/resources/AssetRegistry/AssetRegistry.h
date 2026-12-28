#pragma once

#include <core/handles/InxHandles.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <core/types/InxFwdType.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRef.h>
#include <function/resources/AssetRegistry/IAssetLoader.h>
#include <function/resources/InxMesh/MeshArtifactReference.h>

#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <glm/vec3.hpp>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace infernux
{

// Forward declarations — avoid pulling in heavy headers
class InxMaterial;
class InxMesh;
class InxTexture;
class AssetRegistry;
class TextureReadTask;
struct TextureReadProfile;
struct ShaderAsset;
enum class MeshGeometryView : uint8_t;

struct AssetResidencyRecord
{
    std::string guid;
    ResourceType type = ResourceType::DefaultBinary;
    std::string runtimeTypeName;
    uint64_t runtimeVersion = 0;
    size_t cpuBytes = 0;
    uint64_t lastAccessSerial = 0;
    uint32_t explicitPinCount = 0;
    size_t externalReferenceCount = 0;
    bool evictable = false;
};

struct PublishedAssetVersion
{
    std::string guid;
    ResourceType type = ResourceType::DefaultBinary;
    uint64_t runtimeVersion = 0;
};

class AssetLoadSuperseded final : public std::logic_error
{
  public:
    using std::logic_error::logic_error;
};

class AssetLoadTicket final : public std::enable_shared_from_this<AssetLoadTicket>
{
  public:
    /// Explicit cold/synchronous boundary; frame-driven clients only observe.
    void Wait();
    [[nodiscard]] const std::string &GetGuid() const noexcept
    {
        return m_guid;
    }
    [[nodiscard]] ResourceType GetResourceType() const noexcept
    {
        return m_resourceType;
    }
    [[nodiscard]] bool IsComplete() const noexcept
    {
        return m_committed || m_rejected || (m_job.IsValid() && m_job.IsComplete() && (m_payload || m_failure));
    }
    [[nodiscard]] bool IsCommitted() const noexcept
    {
        return m_committed;
    }
    [[nodiscard]] bool WasProducedOnWorker() const noexcept
    {
        return IsComplete() && m_producerThread != std::thread::id{} && m_producerThread != m_ownerThread;
    }

  private:
    friend class AssetRegistry;
    AssetRegistry *m_registry = nullptr;
    std::weak_ptr<const AssetDependencyGraph> m_sourceGraph;
    std::string m_guid;
    std::string m_sourcePath;
    ResourceType m_resourceType = ResourceType::DefaultBinary;
    RuntimeAssetPayload m_payload;
    IAssetLoader *m_loader = nullptr;
    AssetDatabase *m_database = nullptr;
    uint64_t m_token = 0;
    bool m_repairNeeded = false;
    bool m_repairPending = false;
    bool m_artifactRepairAttempted = false;
    std::shared_ptr<FrameCpuStorageClaim> m_storageClaim;
    WorkerAssetLoadPlan m_workerPlan;
    JobHandle m_job;
    std::exception_ptr m_failure;
    std::thread::id m_ownerThread;
    std::thread::id m_producerThread;
    uint64_t m_executionNanoseconds = 0;
    uint64_t m_expectedMutationGeneration = 0;
    uint64_t m_expectedContentGeneration = 0;
    bool m_replaceMesh = false;
    bool m_committed = false;
    bool m_rejected = false;
};

struct PreparedMaterialLoad
{
    std::shared_ptr<InxMaterial> material;
    uint64_t contentGeneration = 0;
    uint64_t mutationGeneration = 0;
};

/**
 * @brief Own loaded assets and their type-specific loaders.
 *
 * The registry uses GUIDs for project assets and names for built-in assets.
 * Reload updates existing objects in place so their shared references stay valid.
 * Initialize takes ownership of the AssetDatabase.
 */
class AssetRegistry
{
  public:
    static AssetRegistry &Instance();

    // Non-copyable, non-moveable
    AssetRegistry(const AssetRegistry &) = delete;
    AssetRegistry &operator=(const AssetRegistry &) = delete;

    // ── Lifecycle ────────────────────────────────────────────────────────────

    /// Take ownership of the AssetDatabase and prepare the registry.
    void Initialize(std::unique_ptr<AssetDatabase> adb);

    /// Release all loaded assets and loaders.  Called during engine shutdown.
    void Shutdown();

    [[nodiscard]] bool IsInitialized() const
    {
        return m_initialized;
    }

    // ── AssetDatabase access ─────────────────────────────────────────────────

    [[nodiscard]] AssetDatabase *GetAssetDatabase() const
    {
        return m_assetDb.get();
    }

    // ── Loader registration ──────────────────────────────────────────────────

    void RegisterLoader(ResourceType type, std::unique_ptr<IAssetLoader> loader);

    [[nodiscard]] IAssetLoader *GetLoader(ResourceType type) const;

    /// @brief Populate AssetDatabase's meta-loader table from the registered loaders.
    /// Must be called after all RegisterLoader() calls and before AssetDatabase::Refresh().
    void PopulateAssetDatabaseLoaders();

    // ── Load / Get API (GUID-first) ──────────────────────────────────────────

    /// Return a cached instance if already loaded, or nullptr.
    template <typename T> std::shared_ptr<T> GetAsset(const std::string &guid) const;

    /// Load by GUID: cache hit → return, miss → GUID→path → Loader.
    template <typename T> std::shared_ptr<T> LoadAsset(const std::string &guid, ResourceType type);

    /// Load by path: path→GUID→LoadAsset.  Convenience for callers that only have a path.
    template <typename T> std::shared_ptr<T> LoadAssetByPath(const std::string &path, ResourceType type);

    // ── Strong generational handle resolution (O(1) hot-loop lookup) ─────────

    [[nodiscard]] AssetHandle32 ResolveAssetHandle(const std::string &guid);
    [[nodiscard]] std::string GetGuidByHandle(AssetHandle32 handle) const;
    template <typename T> [[nodiscard]] std::shared_ptr<T> GetAssetByHandle(AssetHandle32 handle) const;

    // ── Hot-reload / invalidation ────────────────────────────────────────────

    /// Refresh an already-loaded asset. Imported meshes use the shared load source.
    bool ReloadAsset(const std::string &guid);
    /// Durable import publication rejects pending old-source candidates and
    /// evicts immutable source snapshots. True means mesh publication owns the notification.
    bool NotifySourceImported(const std::string &guid, ResourceType type,
                              const std::shared_ptr<AssetLoadTicket> &repairTicket = {});
    [[nodiscard]] std::shared_ptr<AssetLoadTicket> GetPendingMeshReload(const std::string &guid) const;

    /// Publish an already compiled candidate without compiling it again.
    /// Keeps any resident ShaderAsset instance and advances its runtime version.
    void PublishShader(const std::string &guid, std::shared_ptr<ShaderAsset> candidate);

    /// Publish position edits to a loaded mesh without importing or recooking.
    /// Preserves its shared instance and topology; optional normals publish atomically.
    void UpdateMeshPositions(const std::string &guid, size_t first, const std::vector<glm::vec3> &positions,
                             const std::optional<std::vector<glm::vec3>> &normals = std::nullopt);

    /// Create a transient Mesh in the same versioned registry used by imported assets.
    /// Runtime Mesh identities exist for this engine lifetime and are not serialized as project assets.
    [[nodiscard]] std::shared_ptr<InxMesh> CreateRuntimeMesh(const std::string &name);
    [[nodiscard]] std::shared_ptr<InxMesh> CreateRuntimeMeshWithData(InxMesh populated);
    [[nodiscard]] std::vector<std::shared_ptr<InxMesh>> CreateRuntimeMeshesWithData(std::vector<InxMesh> populated);

    /// Copy a loaded Mesh into an independently versioned transient Mesh.
    [[nodiscard]] std::shared_ptr<InxMesh> CloneRuntimeMesh(const std::string &guid, const std::string &name);

    /// Destroy a transient Mesh and invalidate every live renderer reference.
    void DestroyRuntimeMesh(const std::string &guid);
    void DestroyRuntimeMeshes(const std::vector<std::string> &guids);

    /// Atomically replace a Mesh payload while preserving its registered identity.
    void PublishMesh(const std::string &guid, InxMesh replacement);

    /// Evict the instance from cache (next Load will re-read from disk).
    void InvalidateAsset(const std::string &guid);

    /// Fully remove the record (e.g. when the file is deleted).
    void RemoveAsset(const std::string &guid);

    [[nodiscard]] std::shared_ptr<AssetLoadTicket> BeginLoadAsset(const std::string &guid, ResourceType type,
                                                                  bool preferPublished = false);
    /// The original frame owner admits prepared loader jobs on the original pool.
    /// It must remain alive until DrainPendingLoads completes.
    [[nodiscard]] FrameWorkSource GetAssetLoadWorkSource(FrameWorkOwner &owner);
    /// Explicit cold admission for synchronous scene restoration. Normal frame
    /// consumers enqueue with BeginLoadAsset and let the owner grant execution.
    bool TrySubmitAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket);
    void WaitAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket);
    /// Pure owner-thread observation for private consumers that outlive initial
    /// publication. Eviction/relocation alone preserves content; invalidation,
    /// replacement and a different Registry world retire the captured inputs.
    [[nodiscard]] bool IsAssetLoadContentCurrent(const std::shared_ptr<AssetLoadTicket> &ticket) const;
    /// Owner-only access to a completed, unpublished Material candidate. Both
    /// content and mutation revisions must still match its load; never waits or publishes.
    [[nodiscard]] PreparedMaterialLoad GetPreparedMaterial(const std::shared_ptr<AssetLoadTicket> &ticket) const;
    /// Commit a completed worker load on the owner thread.  The optional
    /// stale-if-unloaded mode permits cache residency changes for previews,
    /// but never a content change, invalidation, deletion or relocation.
    bool TryCommitAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket, bool allowStaleIfUnloaded = false);
    /// Capture an imported file request without starting IO. The frame source
    /// admits its steps; the registry retains abandoned tasks until retirement.
    [[nodiscard]] std::shared_ptr<TextureReadTask> BeginTextureRead(const std::string &guid);
    void PollTextureReads();
    [[nodiscard]] bool HasTextureReads() const noexcept
    {
        return !m_textureReads.empty();
    }
    [[nodiscard]] bool HasPendingTextureReads() const;
    /// Live cursor storage plus allocations reserved by accepted IO steps.
    [[nodiscard]] size_t GetTextureReadRetainedBytes() const;
    void DrainPendingLoads() noexcept;

    /// Update path-bearing payload state after a GUID-stable catalog move.
    void UpdateLoadedAssetPath(const std::string &guid, const std::string &newPath);

    // ── Built-in material helpers (named, no GUID) ───────────────────────────

    /// Register the common materials. Their shader defaults are loaded on first use.
    void InitializeBuiltinMaterials();
    /// Extend the authoring host with grids, tools and component icon materials.
    void InitializeEditorMaterials();

    void RegisterBuiltinMaterial(const std::string &key, std::shared_ptr<InxMaterial> mat);
    /// Weakly track project-shader references on runtime-only material instances.
    void RegisterRuntimeMaterial(const std::shared_ptr<InxMaterial> &material);
    [[nodiscard]] std::shared_ptr<InxMaterial> GetBuiltinMaterial(const std::string &key) const;

    /// @brief Load a builtin material from a .mat file, replacing the existing
    /// entry for the given key.  Used at startup to override DefaultLit etc.
    bool LoadBuiltinMaterialFromFile(const std::string &key, const std::string &matFilePath);

    // ── Queries ──────────────────────────────────────────────────────────────

    [[nodiscard]] bool IsLoaded(const std::string &guid) const;
    /// A version may outlive eviction. Only match the currently resident entry.
    [[nodiscard]] bool IsVersionLoaded(const std::string &guid, uint64_t runtimeVersion) const;
    [[nodiscard]] ResourceType GetAssetType(const std::string &guid) const;
    [[nodiscard]] uint64_t GetAssetVersion(const std::string &guid) const;
    /// Content invalidation is independent of CPU residency and publication.
    [[nodiscard]] uint64_t GetAssetContentGeneration(const std::string &guid) const;
    /// Owner-thread capture for private reads of a published mesh's primary artifact.
    /// Absence means this runtime version has no matching imported geometry source.
    [[nodiscard]] std::optional<MeshArtifactReference> CaptureMeshArtifact(const std::string &guid,
                                                                           uint64_t runtimeVersion) const;
    /// Publish one immutable GPU geometry view for an exact asset generation.
    /// Hierarchical models require both merged and node-local views before CPU
    /// streams may be released.
    void MarkMeshGpuViewResident(const std::string &guid, uint64_t runtimeVersion, MeshGeometryView view);
    [[nodiscard]] uint8_t GetMeshGpuViewResidencyMask(const std::string &guid, uint64_t runtimeVersion) const;
    [[nodiscard]] bool IsMeshGpuResidencyRequired(const std::string &guid, uint64_t runtimeVersion) const;
    /// Player-only post-upload transition for non-readable Mesh assets. The
    /// runtime version is not changed because published GPU buffers retain
    /// that exact identity.
    size_t ReleaseMeshCpuGeometry(const std::string &guid, uint64_t runtimeVersion);
    [[nodiscard]] std::string GetAssetRuntimeTypeName(const std::string &guid) const;
    [[nodiscard]] std::vector<std::string> GetAllLoadedGuids() const;
    [[nodiscard]] AssetResidencyRecord GetAssetResidency(const std::string &guid) const;
    [[nodiscard]] std::vector<AssetResidencyRecord> GetAllAssetResidency() const;
    [[nodiscard]] std::vector<PublishedAssetVersion> GetAllPublishedAssetVersions() const;
    /// Storage tracked by this registry, including private completed loads and
    /// generations still held after their GUID leaves the cache.
    [[nodiscard]] size_t GetTotalCpuBytes() const noexcept;
    [[nodiscard]] size_t GetCpuBudgetBytes() const noexcept
    {
        return m_cpuBudgetBytes;
    }
    [[nodiscard]] uint64_t GetCpuEvictionCount() const noexcept
    {
        return m_cpuEvictionCount;
    }
    void SetCpuBudgetBytes(size_t bytes);
    [[nodiscard]] size_t TrimCpuBudget();
    void PinAsset(const std::string &guid);
    void UnpinAsset(const std::string &guid);

    /// Return live built-ins, loaded materials and runtime instances.
    [[nodiscard]] std::vector<std::shared_ptr<InxMaterial>> GetAllMaterials() const;

    // ── AssetRef resolution ──────────────────────────────────────────────────

    /// Resolve an AssetRef<T> in-place: if the GUID is set but the cached pointer
    /// is null, load the asset via the registered loader and cache it in the ref.
    /// @return true if the ref now holds a valid pointer.
    template <typename T> bool Resolve(AssetRef<T> &ref, ResourceType type);

  private:
    AssetRegistry() = default;
    friend class AssetDatabase;
    ~AssetRegistry() = default;

    /// Internal load helper — assumes GUID / path are valid.
    RuntimeAssetPayload LoadAssetInternal(const std::string &filePath, const std::string &guid, ResourceType type);
    [[nodiscard]] size_t TrackPayloadStorage(ResourceType type, const RuntimeAssetPayload &payload);
    [[nodiscard]] size_t TrackMeshStorage(std::weak_ptr<const void> owner, const InxMesh &mesh);
    void TrackCpuStorage(std::weak_ptr<const void> owner, size_t bytes);
    void CollectCpuStorage() const noexcept;
    void MaybeCollectCpuStorage();

    struct AssetEntry
    {
        RuntimeAssetPayload payload;
        ResourceType type = ResourceType::DefaultBinary;
        uint64_t version = 1;
        size_t cpuBytes = 0;
        mutable uint64_t lastAccessSerial = 0;
        uint32_t explicitPinCount = 0;
    };
    using AssetEntryMap = std::unordered_map<std::string, AssetEntry>;
    [[nodiscard]] static std::array<std::weak_ptr<const void>, 4> CpuStorageOwners(const AssetEntry &entry);
    [[nodiscard]] bool FitCpuStorage(uint64_t target, bool reclaim);
    [[nodiscard]] size_t TrimCpuStorageTo(uint64_t target);
    [[nodiscard]] static bool CanEvict(const AssetEntry &entry) noexcept;
    void InsertEntry(const std::string &guid, RuntimeAssetPayload payload, ResourceType type);
    void RemoveEntry(AssetEntryMap::iterator entry);
    void RefreshEntryBytes(AssetEntry &entry);
    [[nodiscard]] uint64_t NextRuntimeVersion(const std::string &guid);

    bool m_initialized = false;
    std::thread::id m_ownerThread;
    std::unique_ptr<AssetDatabase> m_assetDb;
    AssetEntryMap m_loadedAssets; // GUID → live instance
    std::unordered_map<std::string, uint64_t> m_assetMutationGenerations;
    std::unordered_map<std::string, uint64_t> m_assetContentGenerations;
    std::unordered_map<std::string, uint64_t> m_assetRuntimeVersions;
    struct MeshGpuViewResidency
    {
        uint64_t runtimeVersion = 0;
        uint8_t mask = 0;
    };
    std::unordered_map<std::string, MeshGpuViewResidency> m_meshGpuViewResidency;
    std::unordered_map<std::string, ResourceType> m_assetRuntimeTypes;
    std::vector<std::weak_ptr<AssetLoadTicket>> m_pendingLoads;
    std::unordered_map<std::string, std::shared_ptr<AssetLoadTicket>> m_meshReloads;
    // Keep accepted work alive through its receipt, even if every consumer drops
    // the ticket. The worker never accesses the frame owner.
    std::shared_ptr<AssetLoadTicket> m_activeLoad;
    struct CpuPreparation
    {
        std::shared_ptr<AssetLoadTicket> ticket;
        uint64_t frame = 0;
        uint64_t grant = 0;
    };
    std::vector<CpuPreparation> m_activeCpuLoads;
    std::unordered_map<ResourceType, uint64_t> m_cpuPreparationNanoseconds;
    FrameWorkOwner *m_frameWork = nullptr;
    std::shared_ptr<FrameCpuResidencySource> m_cpuResidency;
    uint64_t m_loadFrame = 0, m_loadGrant = 0;
    WorkerAssetLoadPlan::Read m_acceptedRead;
    std::array<double, static_cast<size_t>(WorkerAssetLoadPlan::ReadKind::Count)> m_readRates{};
    std::unordered_map<ResourceType, uint64_t> m_loadControlNanoseconds;
    std::shared_ptr<AssetLoadTicket> BeginAssetLoad(const std::string &guid, ResourceType type, bool replaceMesh,
                                                    bool preferPublished = false);
    bool SubmitAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket, bool synchronous, bool &progressed);
    bool AdvanceMeshArtifactRepair(const std::shared_ptr<AssetLoadTicket> &ticket, bool synchronous, bool &progressed);
    void FinishMeshArtifactRepair(AssetLoadTicket &ticket, const AssetMutationResult &result);
    bool CommitAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket, bool allowStaleIfUnloaded,
                         bool publishReplacement);
    static void RejectSupersededLoad(AssetLoadTicket &ticket);
    void ObserveAssetLoad();
    void FinishPreparedAssetLoad(const std::shared_ptr<AssetLoadTicket> &ticket);
    [[nodiscard]] bool HasCpuPreparationSlot() const;
    uint64_t m_nextLoadToken = 1;
    std::vector<std::shared_ptr<TextureReadTask>> m_textureReads;
    std::shared_ptr<TextureReadProfile> m_textureReadProfile;
    std::unordered_map<ResourceType, std::unique_ptr<IAssetLoader>> m_loaders; // type → loader
    struct BuiltinMaterial
    {
        std::shared_ptr<InxMaterial> (*create)();
        mutable std::shared_ptr<InxMaterial> instance;
    };
    std::shared_ptr<InxMaterial> BindBuiltinMaterial(std::shared_ptr<InxMaterial> material) const;
    std::unordered_map<std::string, BuiltinMaterial> m_builtinMaterials;
    mutable std::unordered_map<InxMaterial *, std::weak_ptr<InxMaterial>> m_runtimeMaterials;
    mutable size_t m_runtimeMaterialInsertions = 0;
    mutable uint64_t m_accessSerial = 0;
    mutable std::map<std::weak_ptr<const void>, size_t, std::owner_less<>> m_cpuStorage;
    mutable size_t m_cpuStorageBytes = 0;
    mutable size_t m_cpuStorageChanges = 0;
    size_t m_cpuBudgetBytes = 512ULL * 1024ULL * 1024ULL;
    uint64_t m_cpuEvictionCount = 0;
    uint64_t m_runtimeMeshSerial = 0;

    struct HandleSlot
    {
        std::string guid;
        AssetGuid128 guid128{};
        uint8_t generation = 1;
        bool alive = false;
    };
    std::vector<HandleSlot> m_handleSlots;
    std::vector<uint32_t> m_freeHandleIndices;
    std::unordered_map<std::string, AssetHandle32> m_guidToHandle;
    void ReleaseAssetHandleForGuid(const std::string &guid) noexcept;
};

// =============================================================================
// Template implementations (must be in header)
// =============================================================================

template <typename T> std::shared_ptr<T> AssetRegistry::GetAssetByHandle(AssetHandle32 handle) const
{
    if (!handle.IsValid())
        return nullptr;
    const uint32_t idx = handle.Index();
    if (idx >= m_handleSlots.size())
        return nullptr;
    const auto &slot = m_handleSlots[idx];
    if (!slot.alive || slot.generation != handle.Generation())
        return nullptr;
    return GetAsset<T>(slot.guid);
}

template <typename T> std::shared_ptr<T> AssetRegistry::GetAsset(const std::string &guid) const
{
    // A failed current source owns no payload, even if a previous generation
    // is still resident.
    if (m_assetDb && !m_assetDb->GetImportError(guid).empty())
        return nullptr;
    auto it = m_loadedAssets.find(guid);
    if (it != m_loadedAssets.end()) {
        it->second.lastAccessSerial = ++m_accessSerial;
        return it->second.payload.Get<T>();
    }
    return nullptr;
}

template <typename T> std::shared_ptr<T> AssetRegistry::LoadAsset(const std::string &guid, ResourceType type)
{
    // A failed current source must not resolve a resident previous generation.
    if (m_assetDb && !m_assetDb->GetImportError(guid).empty())
        return nullptr;
    // 1. Cache hit with strict resource and C++ type validation.
    const auto cached = m_loadedAssets.find(guid);
    if (cached != m_loadedAssets.end()) {
        if (cached->second.type != type)
            throw std::invalid_argument("AssetRegistry resource type mismatch for GUID: " + guid);
        cached->second.lastAccessSerial = ++m_accessSerial;
        return cached->second.payload.Get<T>();
    }

    // 2. GUID → path via AssetDatabase. A failed current source must not
    // resolve the retained payload or re-read the broken file.
    if (!m_assetDb)
        return nullptr;
    if (!m_assetDb->GetImportError(guid).empty())
        return nullptr;
    std::string path = m_assetDb->GetPathFromGuid(guid);
    if (path.empty())
        return nullptr;

    // 3. Delegate to loader
    auto payload = LoadAssetInternal(path, guid, type);
    return payload ? payload.Get<T>() : nullptr;
}

template <typename T> std::shared_ptr<T> AssetRegistry::LoadAssetByPath(const std::string &path, ResourceType type)
{
    if (!m_assetDb)
        return nullptr;
    const std::string pathGuid = m_assetDb->GetGuidFromPath(path);
    if (!pathGuid.empty() && !m_assetDb->GetImportError(pathGuid).empty())
        return nullptr;
    std::string guid = m_assetDb->GetGuidFromPath(path);
    if (guid.empty())
        return nullptr;

    const auto cached = m_loadedAssets.find(guid);
    if (cached != m_loadedAssets.end()) {
        if (cached->second.type != type)
            throw std::invalid_argument("AssetRegistry resource type mismatch for GUID: " + guid);
        cached->second.lastAccessSerial = ++m_accessSerial;
        return cached->second.payload.Get<T>();
    }

    auto payload = LoadAssetInternal(path, guid, type);
    return payload ? payload.Get<T>() : nullptr;
}

template <typename T> bool AssetRegistry::Resolve(AssetRef<T> &ref, ResourceType type)
{
    if (!ref.HasGuid())
        return false;
    const bool resident = IsLoaded(ref.GetGuid());
    const uint64_t loadedVersion = GetAssetVersion(ref.GetGuid());
    if (ref.Get() && resident && ref.GetCachedVersion() == loadedVersion)
        return true;
    if (!resident && type == ResourceType::Mesh && GetPendingMeshReload(ref.GetGuid())) {
        ref.Invalidate();
        return false;
    }
    auto asset = LoadAsset<T>(ref.GetGuid(), type);
    if (asset) {
        ref.SetCached(std::move(asset), GetAssetVersion(ref.GetGuid()));
        return true;
    }
    ref.Invalidate();
    return false;
}

} // namespace infernux
