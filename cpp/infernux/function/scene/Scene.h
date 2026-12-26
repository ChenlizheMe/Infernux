#pragma once

#include "Camera.h"
#include "GameObject.h"
#include "ObjectHandle.h"
#include "SceneAuthoringIdentity.h"
#include "SceneEnvironment.h"
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{

class SceneCommitToken;
class SceneManager;
class RuntimeWorld;
class InxMaterial;
struct PreparedObjectGraphPhysics;

enum class PhysicsBackend : uint8_t
{
    CPU,
    GPU
};

/**
 * @brief Scene container that holds all GameObjects.
 *
 * The Scene is the root container for all GameObjects in the game world.
 * It manages object lifecycle, updates, and provides lookup functionality.
 */
class Scene : public NativeLifetimeOwner
{
  public:
    Scene() = default;
    explicit Scene(const std::string &name, bool preview = false) : m_name(name), m_isPreview(preview)
    {
    }
    ~Scene();

    /// Owner teardown cannot reenter callbacks which are retiring a world.
    static void RequireNoWorldRetirement();

    // World owners keep a stable address for objects and retained commits.
    Scene(const Scene &) = delete;
    Scene &operator=(const Scene &) = delete;
    Scene(Scene &&) = delete;
    Scene &operator=(Scene &&) = delete;

    // ========================================================================
    // Properties
    // ========================================================================

    [[nodiscard]] const std::string &GetName() const
    {
        return m_name;
    }
    void SetName(const std::string &name)
    {
        m_name = name;
    }

    [[nodiscard]] PhysicsBackend GetPhysicsBackend() const noexcept
    {
        return m_physicsBackend;
    }
    [[nodiscard]] bool IsPhysicsBackendWritable() const noexcept;
    void SetPhysicsBackend(PhysicsBackend backend);

    /// Isolated authoring content, never a member of the gameplay world.
    [[nodiscard]] bool IsPreview() const noexcept
    {
        return m_isPreview;
    }

    /// Per-scene environment (skybox material + ambient) settings.
    [[nodiscard]] const SceneEnvironmentSettings &GetEnvironment() const
    {
        return m_environment;
    }
    [[nodiscard]] SceneEnvironmentSettings &GetEnvironment()
    {
        return m_environment;
    }
    void SetEnvironment(const SceneEnvironmentSettings &environment)
    {
        m_environment = environment;
    }

    /// Mark an explicit jump in the rendered world's time domain. Continuous
    /// Update/FixedUpdate playback must not touch this revision.
    void MarkTemporalDiscontinuity() noexcept
    {
        ++m_temporalDiscontinuityRevision;
    }
    [[nodiscard]] uint64_t GetTemporalDiscontinuityRevision() const noexcept
    {
        return m_temporalDiscontinuityRevision;
    }

    /// Resolve the active skybox material: the environment's material asset
    /// when set and loadable, otherwise the builtin procedural sky.
    [[nodiscard]] std::shared_ptr<InxMaterial> ResolveSkyboxMaterial() const;

    // ========================================================================
    // GameObject management
    // ========================================================================

    /// @brief Create a new empty GameObject in this scene
    GameObject *CreateGameObject(const std::string &name = "GameObject");

    /// @brief Pre-allocate capacity for root objects, id map, and pending-start queue
    void ReserveCapacity(size_t count);

    /// @brief Add an existing GameObject to this scene (takes ownership)
    void AddGameObject(std::unique_ptr<GameObject> gameObject);

    /// @brief Remove a GameObject from this scene
    void RemoveGameObject(GameObject *gameObject);

    /// @brief Destroy a GameObject (will be removed at end of frame)
    void DestroyGameObject(GameObject *gameObject);
    [[nodiscard]] bool IsPendingDestroy(const GameObject *object) const;

    struct ClonePlacement
    {
        std::optional<glm::vec3> worldPosition;
        std::optional<glm::quat> worldRotation;
        std::optional<glm::vec3> localScale;
        std::optional<glm::vec3> worldScale;
    };

    /// Deep copy the source hierarchy. Python components are queued for reconstruction.
    GameObject *InstantiateGameObject(GameObject *source, InstantiationIds &ids, GameObject *parent,
                                      bool instantiateInWorldSpace, ClonePlacement placement);
    std::vector<GameObject *> InstantiateGameObjects(GameObject &source, GameObject *parent,
                                                     bool instantiateInWorldSpace,
                                                     std::vector<ClonePlacement> placements,
                                                     std::vector<InstantiationIds> *publishedIds = nullptr);

    /// @brief Instantiate directly from a parsed document. Fresh IDs are assigned.
    GameObject *InstantiateFromDocument(const nlohmann::json &document, InstantiationIds &ids,
                                        GameObject *parent = nullptr);

    /// Internal ObjectGraph batch: prepare every root and reference before
    /// publishing any hierarchy, then attach every root before lifecycle calls.
    std::vector<GameObject *> InstantiateFromDocuments(const std::vector<nlohmann::json> &documents,
                                                       const std::vector<GameObject *> &parents,
                                                       std::vector<InstantiationIds> &ids);

    /// @brief Internal: Unregister object ID from lookup (called from GameObject dtor)
    void UnregisterGameObject(uint64_t id);

    /// @brief Internal: Register object ID into lookup
    void RegisterGameObject(GameObject *gameObject);

    /// @brief Detach an object from root list (returns ownership)
    std::unique_ptr<GameObject> DetachRootObject(GameObject *gameObject);

    /// @brief Attach an object to root list (takes ownership)
    void AttachRootObject(std::unique_ptr<GameObject> gameObject);

    /// Transfer a complete root hierarchy to another live Scene without
    /// replaying Awake/Start/OnEnable. Object/component addresses and IDs are
    /// preserved; lookup maps, pending Start work, camera ownership and Python
    /// native mirrors are moved as one transaction.
    bool TransferRootObjectTo(GameObject *gameObject, Scene &destination);

    /// @brief Reorder a root object to a new sibling index
    void SetRootObjectSiblingIndex(GameObject *gameObject, int newIndex);

    /// @brief Get all root GameObjects (objects without parents)
    [[nodiscard]] const std::vector<std::unique_ptr<GameObject>> &GetRootObjects() const
    {
        return m_rootObjects;
    }

    /// @brief Get all GameObjects in the scene (including children)
    [[nodiscard]] std::vector<GameObject *> GetAllObjects() const;

    /// @brief Return top-level root GameObjects whose subtrees contain at least one linked prefab root.
    [[nodiscard]] std::vector<GameObject *> GetRootsContainingPrefabInstances() const;

    /// @brief Return all GameObjects in the scene that host one or more Python components.
    [[nodiscard]] std::vector<GameObject *> GetPyComponentObjects() const;

    /// @brief Return sorted unique model asset GUIDs referenced by compound model instances in this scene.
    [[nodiscard]] std::vector<std::string> GetModelInstanceGuids() const;

    /// @brief Return model container root GameObjects matching a persisted model source GUID.
    [[nodiscard]] std::vector<GameObject *> GetModelInstanceRoots(const std::string &guid) const;

    /// @brief Return whether any active, enabled Light in this scene casts shadows.
    [[nodiscard]] bool HasActiveShadowCastingLights() const;

    // ========================================================================
    // Finding objects
    // ========================================================================

    /// @brief Find a GameObject by name (first match)
    [[nodiscard]] GameObject *Find(const std::string &name) const;

    /// @brief Find all GameObjects with a given name
    [[nodiscard]] std::vector<GameObject *> FindAll(const std::string &name) const;

    /// @brief Find a GameObject by ID
    [[nodiscard]] GameObject *FindByID(uint64_t id) const;

    /// @brief Resolve a GameObject handle only when world, ID, and lifetime match.
    [[nodiscard]] GameObject *ResolveGameObject(const ObjectHandle &handle) const;

    /// @brief Resolve a Component handle only when world, ID, and lifetime match.
    [[nodiscard]] Component *ResolveComponent(const ObjectHandle &handle) const;

    [[nodiscard]] RuntimeWorld *GetRuntimeWorld() const noexcept
    {
        return m_runtimeWorld;
    }

    [[nodiscard]] uint64_t GetWorldId() const
    {
        return m_worldId;
    }

    /// @brief Find all GameObjects with a specific component type
    template <typename T> [[nodiscard]] std::vector<GameObject *> FindObjectsWithComponent() const;

    /// @brief Find the first GameObject with a given tag
    [[nodiscard]] GameObject *FindWithTag(const std::string &tag) const;

    /// @brief Find all GameObjects with a given tag
    [[nodiscard]] std::vector<GameObject *> FindGameObjectsWithTag(const std::string &tag) const;

    /// @brief Find all GameObjects in a given layer
    [[nodiscard]] std::vector<GameObject *> FindGameObjectsInLayer(int layer) const;

    // ========================================================================
    // Camera
    // ========================================================================

    /// @brief Get the main camera for this scene
    [[nodiscard]] Camera *GetMainCamera() const
    {
        return m_mainCamera;
    }

    /// @brief Set the explicitly preferred game camera for this scene.
    ///
    /// A disabled preferred camera remains assigned and becomes effective
    /// again when re-enabled. While it is unavailable, FindGameCamera()
    /// selects a deterministic active fallback without overwriting this
    /// authored choice.
    void SetMainCamera(Camera *camera);

    /// @brief Find the effective game camera based on authored preference,
    /// active state, depth, and stable component identity.
    /// Skips the editor camera. If m_mainCamera is valid and active, returns it.
    /// Otherwise returns the lowest-depth active Camera without mutating the
    /// explicitly authored main-camera reference.
    /// @param editorCam Editor camera to exclude from search
    /// @return The best game camera, or nullptr if none found
    Camera *FindGameCamera(Camera *editorCam);

    /// @brief Collect all active game cameras in deterministic render order.
    /// Lower depth sorts first; component identity breaks equal-depth ties.
    [[nodiscard]] std::vector<Camera *> GetActiveGameCameras(Camera *editorCam) const;

    // ========================================================================
    // Update loop
    // ========================================================================

    /// @brief Called once at scene start
    void Start();

    /// @brief Called every frame
    void Update(float deltaTime);

    /// @brief Called at a fixed time step (physics / deterministic logic)
    void FixedUpdate(float fixedDeltaTime);

    /// @brief Called every frame after Update
    void LateUpdate(float deltaTime);

    /// @brief Called every frame while not playing; runs edit-mode component updates.
    void EditorUpdate(float deltaTime);

    /// @brief Process pending destroy operations
    void ProcessPendingDestroys();

    /// @brief Queue a component for deferred Start() (runtime add/enable path).
    /// Start will execute before the next simulation/update pass.
    void QueueComponentStart(class Component *component);

    /// @brief Flush queued Start() calls for components that became active.
    void ProcessPendingStarts();

    // ========================================================================
    // Scene state
    // ========================================================================

    [[nodiscard]] bool IsLoaded() const
    {
        return m_isLoaded;
    }
    [[nodiscard]] bool IsPlaying() const
    {
        return m_isPlaying;
    }

    [[nodiscard]] bool HasStarted() const
    {
        return m_hasStarted;
    }

    /// @brief True when Python per-frame lifecycle is owned by the shared
    /// RuntimeExecutionScheduler bridge rather than GameObject traversal.
    [[nodiscard]] bool UsesRuntimeLifecycleScheduler() const noexcept
    {
        return m_runtimeLifecycleSchedulerEnabled;
    }

    void SetRuntimeLifecycleSchedulerEnabled(bool enabled) noexcept
    {
        if (m_runtimeLifecycleSchedulerEnabled != enabled) {
            m_runtimeLifecycleSchedulerEnabled = enabled;
            m_lifecycleObjectCacheVersion = UINT64_MAX;
        }
    }

    void SetPlaying(bool playing)
    {
        const bool wasPlaying = m_isPlaying;
        m_isPlaying = playing;
        if (!wasPlaying && playing && m_hasStarted) {
            for (auto &root : m_rootObjects)
                QueueStartObject(root.get());
        }
    }

    /// @brief Monotonically increasing counter bumped whenever the scene
    ///        structure changes (object add/remove/reparent or component
    ///        add/remove).
    ///        Python caches can compare this to their last-seen value to decide
    ///        whether to re-query cached object/component lists.
    [[nodiscard]] uint64_t GetStructureVersion() const
    {
        return m_structureVersion;
    }

    [[nodiscard]] const std::vector<ObjectHandle> &GetContactCallbackObjects();
    [[nodiscard]] const std::vector<ObjectHandle> &GetFixedUpdateObjects();

    /// @brief Bump structure version (public so that external mutators can signal changes)
    void BumpStructureVersion()
    {
        ++m_structureVersion;
    }

    [[nodiscard]] uint64_t GetComponentLifetimeVersion() const noexcept
    {
        return m_componentLifetimeVersion;
    }

    void BumpComponentLifetimeVersion() noexcept
    {
        ++m_componentLifetimeVersion;
    }

    /// Object-name changes invalidate editor search without rebuilding runtime
    /// object/component or lifecycle lists. This revision is not serialized.
    [[nodiscard]] uint64_t GetObjectNameRevision() const
    {
        return m_objectNameRevision;
    }

    // ========================================================================
    // Serialization
    // ========================================================================

    /// @brief Serialize scene to JSON string
    /// @return JSON string representation of the scene
    [[nodiscard]] std::string Serialize() const;

    /// @brief Build the structured current-schema document without text conversion.
    [[nodiscard]] nlohmann::json SerializeDocument(bool includeAuthoringIdentity = true) const;

    [[nodiscard]] const SceneAuthoringIdentity &GetAuthoringIdentity() const noexcept
    {
        return m_authoringIdentity;
    }

    /// Authoring asset boundary: persistent GUIDs, without runtime ID tables.
    [[nodiscard]] nlohmann::json SerializeAuthoringDocument() const;
    [[nodiscard]] std::string SerializeAuthoring() const;

    /// @brief Commit an already parsed and cross-language-preflighted scene document.
    ///
    /// **Transactional Scene Rebuild Contract**:
    ///
    ///   1. The complete native graph is built in an isolated staging Scene with
    ///      temporary object/component IDs. Schema, factory, hierarchy, ID and
    ///      main-camera validation complete while the active graph remains live.
    ///   2. A validation failure destroys only staging allocations and leaves the
    ///      active scene, registries, pending queues and lifecycle state unchanged.
    ///   3. Commit clears renderer/physics registries, destroys the old graph,
    ///      adopts staging roots, restores document IDs and registers the new graph.
    ///   4. `AwakeObject()` is a native-only pass. Python component descriptors
    ///      remain pending for Python-side reconstruction after this call returns.
    ///   5. `m_structureVersion` is bumped only after a successful commit.
    ///
    /// @brief Rebuild the scene from an already parsed current-schema document.
    bool DeserializeDocument(const nlohmann::json &document,
                             std::unordered_map<uint64_t, uint64_t> *objectIdRemap = nullptr,
                             std::unordered_map<uint64_t, uint64_t> *componentIdRemap = nullptr,
                             bool newInstanceIds = false, const SceneAuthoringIdentity *predecodedIdentity = nullptr,
                             bool prevalidatedSchema = false);

    /// Commit a validated candidate while retaining the current native world.
    /// The returned token must be finalized after cross-language publish or
    /// rolled back to restore the exact previous GameObject/Component instances.
    [[nodiscard]] std::shared_ptr<SceneCommitToken>
    CommitDocumentRetainingCurrentWorld(const nlohmann::json &document, bool newInstanceIds = false,
                                        const SceneAuthoringIdentity *predecodedIdentity = nullptr,
                                        bool prevalidatedSchema = false);

    /// @brief Atomically save the scene to *path* through a same-directory temporary file.
    /// @return true on success; logs INXLOG_ERROR on failure.
    bool SaveToFile(const std::string &path) const;

    // ========================================================================
    // Pending Python Components (for deserialization)
    // ========================================================================

    /**
     * @brief Info about a Python component that needs to be recreated
     * after scene deserialization. The actual component creation is done
     * by Python code, as C++ cannot directly instantiate Python classes.
     */
    struct PendingPyComponent
    {
        uint64_t gameObjectId = 0; // Which GameObject this belongs to
        std::string typeName;      // Python class name
        std::string scriptGuid;    // GUID for the script asset
        std::string typeGuid;      // GUID for the concrete class within the script
        nlohmann::json fieldsDocument = nlohmann::json::object();
        bool enabled = true;
        int executionOrder = 0;
        size_t componentIndex = 0;
    };

    /// @brief Get pending Python components to be restored (and clear the list)
    [[nodiscard]] std::vector<PendingPyComponent> TakePendingPyComponents()
    {
        std::vector<PendingPyComponent> result;
        result.swap(m_pendingPyComponents);
        return result;
    }

    /// @brief Read pending Python component descriptors without consuming them.
    [[nodiscard]] const std::vector<PendingPyComponent> &GetPendingPyComponents() const
    {
        return m_pendingPyComponents;
    }

    /// @brief Check if there are pending Python components
    [[nodiscard]] bool HasPendingPyComponents() const
    {
        return !m_pendingPyComponents.empty();
    }

    /// @brief Push a pending Python component (used by native clone to avoid JSON round-trip).
    void AddPendingPyComponent(PendingPyComponent pc)
    {
        m_pendingPyComponents.push_back(std::move(pc));
    }

    /// @brief Re-run Awake+OnEnable on a GameObject and its descendants.
    /// Used after undo-driven deserialization to initialise newly-created
    /// C++ components (e.g. MeshRenderer registration).
    void AwakeObject(GameObject *obj);

  private:
    class InstantiationScope;
    friend class GameObject;
    friend class Component;
    friend class SceneCommitToken;
    friend class SceneManager;

    void RequireWritableWorld() const;
    void RetireRootObjects();
    std::unique_ptr<GameObject> CloneObjectGraph(GameObject &source, InstantiationIds &ids);
    std::vector<GameObject *> PublishObjectGraphs(std::vector<std::unique_ptr<GameObject>> &roots,
                                                  const std::vector<GameObject *> &parents,
                                                  InstantiationScope &publication,
                                                  const std::vector<ClonePlacement> &placements = {});
    [[nodiscard]] PreparedObjectGraphPhysics
    PrepareObjectGraphPhysics(const std::vector<GameObject *> &roots, const std::vector<GameObject *> &parents,
                              const std::vector<GameObject *> &replaced = {},
                              const std::vector<ClonePlacement> &placements = {});
    void AwakePreparedObject(GameObject *object, PreparedObjectGraphPhysics *prepared);
    GameObject *BindPreparedHierarchy(GameObject *object, PreparedObjectGraphPhysics *prepared);
    bool TryCommitGpuObjectReplacement(GameObject &original, std::unique_ptr<GameObject> &proposed,
                                       const std::vector<GameObject *> &oldObjects,
                                       const std::unordered_set<Component *> &oldComponents, uint64_t rootTransformId,
                                       PreparedObjectGraphPhysics &prepared,
                                       const std::function<void()> &assignComponentIds,
                                       const std::function<void(bool)> &commit);

    const std::vector<Camera *> &GetCameraCandidates() const;
    template <typename Visitor> void ForEachActiveGameCamera(Camera *editorCam, const Visitor &visit) const;

    void CollectAllObjects(GameObject *obj, std::vector<GameObject *> &result) const;
    void QueueStartObject(GameObject *obj);
    void StartObject(GameObject *obj);

    void RebuildRuntimeLifecycleObjectCaches();
    void CollectRuntimeLifecycleObjects(GameObject *obj);

    void EditorUpdateObject(GameObject *obj, float deltaTime);
    void DispatchInitialLifecycle(GameObject *object, bool start);
    class Component *FindComponentByID(uint64_t componentId) const;

    /// @brief Shared recursive GameObject builder from JSON string.
    /// @param preserveIds If true, restores original IDs (Deserialize); otherwise generates new ones (Instantiate).
    std::unique_ptr<GameObject> BuildGameObjectFromJson(const std::string &jsonStr, bool preserveIds);

    /// @brief Internal overload operating on an already-parsed JSON value.
    struct ComponentPrototype
    {
        const nlohmann::json *record = nullptr;
        Component *component = nullptr;
    };
    using ComponentPrototypeCache = std::unordered_map<size_t, std::vector<ComponentPrototype>>;
    std::unique_ptr<GameObject> BuildGameObjectFromJsonImpl(const nlohmann::json &objJson, bool preserveIds,
                                                            ComponentPrototypeCache *prototypeCache = nullptr);
    std::unique_ptr<GameObject> BuildInstantiatedDocument(const nlohmann::json &document, InstantiationIds &ids,
                                                          std::unordered_map<uint64_t, uint64_t> &componentIdRemap);
    void RemapInstantiatedReferences(GameObject &root, const std::unordered_map<uint64_t, uint64_t> &componentIdRemap);

    /// @brief Recursively register all objects in a subtree with Scene's lookup map.
    void RegisterObjectSubtree(GameObject *root);

    void RegisterAuthoringComponent(uint64_t componentId);
    void RekeyAuthoringComponent(uint64_t previousId, uint64_t componentId);
    void CopySubtreeAuthoringIdentity(const GameObject &object, const Scene &source);
    /// Shared ownership transfer for root moves and cross-Scene reparenting.
    bool TransferObjectTo(GameObject *gameObject, Scene &destination, GameObject *destinationParent);

    static uint64_t GenerateWorldId();

    std::string m_name = "Untitled Scene";
    PhysicsBackend m_physicsBackend = PhysicsBackend::CPU;
    bool m_hasCommittedDocument = false;
    bool m_isPreview = false;
    uint64_t m_worldId = GenerateWorldId();
    RuntimeWorld *m_runtimeWorld = nullptr;

    // Root-level game objects (objects without parents)
    std::vector<std::unique_ptr<GameObject>> m_rootObjects;

    // Quick lookup by ID
    std::unordered_map<uint64_t, GameObject *> m_objectsById;

    // Persistent author identities outlive deletion, so Undo and missing refs
    // keep the same identity. Runtime lookups continue to use compact integers.
    SceneAuthoringIdentity m_authoringIdentity;

    // Persist allocation progress even after the highest authored IDs are deleted.
    mutable uint64_t m_nextDocumentObjectId = 1;
    mutable uint64_t m_nextDocumentComponentId = 1;

    // GameObjects pending destruction (IDs)
    std::vector<uint64_t> m_pendingDestroy;
    std::unordered_set<uint64_t> m_pendingDestroySet;

    // Components pending first Start() (stored by stable component ID)
    std::vector<uint64_t> m_pendingStartComponentIds;
    std::unordered_set<uint64_t> m_pendingStartComponentIdSet; // O(1) dedup

    // Python components pending recreation after deserialize
    std::vector<PendingPyComponent> m_pendingPyComponents;

    // Camera membership follows the hierarchy. Camera state and depth are read live.
    Camera *m_mainCamera = nullptr;
    mutable std::vector<Camera *> m_cameraCandidates;
    mutable uint64_t m_cameraCandidatesVersion = UINT64_MAX;
    mutable std::unordered_map<std::string, GameObject *> m_firstObjectByName;
    mutable uint64_t m_firstObjectByNameStructureVersion = UINT64_MAX;
    mutable uint64_t m_firstObjectByNameRevision = UINT64_MAX;
    mutable const GameObject *m_firstObjectByNameRootAnchor = nullptr;
    mutable size_t m_firstObjectByNameRootCount = SIZE_MAX;

    // State flags
    bool m_isLoaded = false;
    bool m_isPlaying = false;
    bool m_hasStarted = false;
    bool m_retiringObjects = false;
    SceneCommitToken *m_retainedCommit = nullptr;
    bool m_runtimeLifecycleSchedulerEnabled = false;

    // Per-scene environment (skybox material + ambient) settings
    SceneEnvironmentSettings m_environment;

    // Structure version counter (bumped on add/remove/reparent)
    uint64_t m_structureVersion = 0;
    uint64_t m_componentLifetimeVersion = 0;
    uint64_t m_objectNameRevision = 0;

    // Runtime lifecycle dispatch is sparse in ordinary scenes: most objects
    // only contain Transform/render data. Rebuild these ordered receiver lists
    // only after a hierarchy/component mutation instead of walking the entire
    // hierarchy for every Update, FixedUpdate and LateUpdate phase.
    uint64_t m_lifecycleObjectCacheVersion = UINT64_MAX;
    std::vector<ObjectHandle> m_updateObjects;
    bool m_hasEditorUpdateReceivers = false;
    std::vector<ObjectHandle> m_fixedUpdateObjects;
    std::vector<ObjectHandle> m_contactCallbackObjects;
    std::vector<ObjectHandle> m_pyProxyObjects;
    std::pair<uint64_t, uint64_t> m_fixedDispatchStep{};
    std::vector<ObjectHandle> m_fixedDispatchObjects;
    size_t m_fixedDispatchCursor = 0;
    std::pair<uint64_t, uint64_t> m_updateDispatchFrame{};
    std::vector<ObjectHandle> m_updateDispatchObjects;
    size_t m_updateDispatchCursor = 0;
    std::pair<uint64_t, uint64_t> m_lateDispatchFrame{};
    std::vector<ObjectHandle> m_lateDispatchObjects;
    size_t m_lateDispatchCursor = 0;
    std::vector<ObjectHandle> m_lateUpdateObjects;

    // Explicit seeks/cuts only. The renderer consumes this monotonic revision
    // once before view extraction and invalidates temporal histories together.
    uint64_t m_temporalDiscontinuityRevision = 0;
};

class SceneCommitToken final
{
  public:
    ~SceneCommitToken();

    SceneCommitToken(const SceneCommitToken &) = delete;
    SceneCommitToken &operator=(const SceneCommitToken &) = delete;

    [[nodiscard]] bool IsActive() const noexcept;
    [[nodiscard]] const std::unordered_map<uint64_t, uint64_t> &GetObjectIdRemap() const noexcept;
    [[nodiscard]] const std::unordered_map<uint64_t, uint64_t> &GetComponentIdRemap() const noexcept;
    bool Rollback();
    [[nodiscard]] bool TryPreparePhysics();
    void Finalize();

  private:
    friend class Scene;
    struct Impl;

    explicit SceneCommitToken(Scene &scene, PhysicsBackend incomingBackend);
    void ReleaseRetainedWorld();
    std::unique_ptr<Impl> m_impl;
};

// ============================================================================
// Template implementations
// ============================================================================

template <typename T> std::vector<GameObject *> Scene::FindObjectsWithComponent() const
{
    std::vector<GameObject *> result;
    std::vector<GameObject *> allObjects = GetAllObjects();

    for (GameObject *obj : allObjects) {
        if (obj->GetComponent<T>() != nullptr) {
            result.push_back(obj);
        }
    }

    return result;
}

} // namespace infernux
