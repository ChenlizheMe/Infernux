#pragma once

#include "NativeLifetime.h"
#include "ObjectHandle.h"
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux
{

struct ComponentTypeConstraints
{
    bool allowMultiple = true;
    bool userAddable = true;
    bool removable = true;
    bool intrinsic = false;
    std::vector<std::string> requiredTypes;
    std::vector<std::string> incompatibleTypes;
    std::vector<std::string> exclusiveGroups;
    std::vector<std::string> satisfiedTypes;
    // Bare component identities stored in the native document, scalar or array.
    std::vector<std::string> documentComponentReferences;
};

// Forward declarations
class GameObject;
class Transform;
class Collider;
class Joint;
struct CollisionInfo;
struct ComponentRegistry;
struct WorldStoreBundle;
void InvalidateGameObjectLifecycleCaches(GameObject *gameObject);

/**
 * @brief Base class for all components that can be attached to GameObjects.
 *
 * Follows Unity-style component lifecycle:
 * - Awake(): Called when the component first becomes active in the hierarchy
 * - OnEnable(): Called when component becomes enabled
 * - Start(): Called before the first Update
 * - Update(): Called every frame
 * - LateUpdate(): Called after all Update calls
 * - OnDisable(): Called when component becomes disabled
 * - OnDestroy(): Called when component is destroyed
 * - OnValidate(): Called in editor when inspector values change
 * - Reset(): Called when component is first added or reset
 */
class Component : public NativeLifetimeOwner
{
  public:
    [[nodiscard]] static ComponentTypeConstraints GetTypeConstraints()
    {
        return {};
    }

    Component();
    virtual ~Component();

    // Non-copyable, movable
    Component(const Component &) = delete;
    Component &operator=(const Component &) = delete;
    Component(Component &&) noexcept;
    Component &operator=(Component &&) noexcept;

    // ========================================================================
    // Lifecycle methods (override in derived classes)
    // ========================================================================

    /// Validate cross-node authoring data on the complete, unpublished graph.
    virtual void ValidateHierarchy() const
    {
    }

    /// Native binding after a whole hierarchy is published, including inactive
    /// and preview objects. Never runs while a document is being staged.
    virtual void OnHierarchyPublished()
    {
    }

    /// @brief Called when the component first becomes active in the hierarchy
    virtual void Awake()
    {
    }

    /// @brief Called when the component becomes enabled
    virtual void OnEnable()
    {
    }

    /// @brief Called before the first Update, after all Awake calls
    virtual void Start()
    {
    }

    /// @brief Called every frame
    virtual void Update([[maybe_unused]] float deltaTime)
    {
    }

    /// @brief Called at a fixed time step (physics / deterministic logic)
    virtual void FixedUpdate([[maybe_unused]] float fixedDeltaTime)
    {
    }

    /// @brief Called every frame after all Update calls
    virtual void LateUpdate([[maybe_unused]] float deltaTime)
    {
    }

    /// @brief Called when the component becomes disabled
    virtual void OnDisable()
    {
    }

    /// @brief Internal notification that the owning GameObject just became inactive
    ///        in the hierarchy.
    virtual void OnGameObjectDeactivated()
    {
    }

    /// @brief Called when the component is being destroyed
    virtual void OnDestroy()
    {
    }

    /// @brief Called in editor when inspector values change (editor only)
    virtual void OnValidate()
    {
    }

    /// @brief Called when component is first added or reset in editor
    virtual void Reset()
    {
    }

    // ========================================================================
    // Physics callbacks (Unity-style collision/trigger events)
    // ========================================================================

    /// @brief Called when this collider/rigidbody begins touching another collider.
    virtual void OnCollisionEnter(const CollisionInfo &collision)
    {
        (void)collision;
    }

    /// @brief Called once per frame for every collider/rigidbody touching another collider.
    virtual void OnCollisionStay(const CollisionInfo &collision)
    {
        (void)collision;
    }

    /// @brief Called when this collider/rigidbody stops touching another collider.
    virtual void OnCollisionExit(const CollisionInfo &collision)
    {
        (void)collision;
    }

    /// @brief Called when another collider enters the trigger.
    virtual void OnTriggerEnter(Collider *other)
    {
        (void)other;
    }

    /// @brief Called once per frame for every collider inside the trigger.
    virtual void OnTriggerStay(Collider *other)
    {
        (void)other;
    }

    /// @brief Called when another collider exits the trigger.
    virtual void OnTriggerExit(Collider *other)
    {
        (void)other;
    }

    virtual void OnJointBreak(Joint &joint)
    {
        (void)joint;
    }

    [[nodiscard]] virtual bool WantsJointBreakCallbacks() const
    {
        return false;
    }

    // ========================================================================
    // Internal lifecycle wrappers
    // ========================================================================

    /// @brief Call Awake once
    void CallAwake();

    /// @brief Call Start once
    void CallStart();

    /// @brief Call OnEnable
    void CallOnEnable();

    /// @brief Call OnDisable
    void CallOnDisable();

    /// @brief Call OnDestroy once.
    void CallOnDestroy();

    /// @brief Call OnValidate (editor only)
    void CallOnValidate();
    void NotifyPresentationChanged() const;
    template <class T> void SetPresentationValue(T &field, T value)
    {
        if (field == value)
            return;
        field = std::move(value);
        NotifyPresentationChanged();
    }

    /// @brief Call Reset
    void CallReset();

    // ========================================================================
    // Accessors
    // ========================================================================

    /// @brief Get the GameObject this component is attached to
    [[nodiscard]] GameObject *GetGameObject() const
    {
        return m_gameObject;
    }

    /// @brief Get the Transform of the GameObject
    [[nodiscard]] Transform *GetTransform() const;

    /// @brief Get the stable component ID (generated at construction, preserved across serialization)
    [[nodiscard]] uint64_t GetComponentID() const
    {
        return m_componentId;
    }

    /// @brief Get the stable handle for this component's current native lifetime.
    [[nodiscard]] ObjectHandle GetHandle() const;

    [[nodiscard]] uint64_t GetLifetimeGeneration() const
    {
        return m_lifetimeGeneration;
    }

    /// @brief Set component ID (used during deserialization to restore ID)
    void SetComponentID(uint64_t id);

    /// Asset-local Prefab identity; zero denotes a component added to an instance.
    [[nodiscard]] uint64_t GetPrefabSourceID() const
    {
        return m_prefabSourceId;
    }
    void SetPrefabSourceID(uint64_t id)
    {
        SetPrefabSource(id, {});
    }

    // Empty means the same asset scope as the owning GameObject.
    [[nodiscard]] const std::string &GetPrefabSourceGuid() const
    {
        return m_prefabSourceGuid;
    }
    void SetPrefabSource(uint64_t id, std::string guid)
    {
        m_prefabSourceId = id;
        m_prefabSourceGuid = id ? std::move(guid) : std::string{};
    }

    /// Reserve an identity before preflighting a document transaction.
    static uint64_t ReserveDocumentID()
    {
        return GenerateComponentID();
    }

    /// @brief Get a string key suitable for AssetDependencyGraph registration.
    /// MeshRenderer uses this key when its asset dependencies change.
    [[nodiscard]] std::string GetInstanceGuid() const
    {
        return std::to_string(m_componentId);
    }

    // ========================================================================
    // Static instance registry (component ID → Component*)
    // ========================================================================

    /// @brief Look up a live Component by component ID. Returns nullptr if not found.
    static Component *FindByComponentId(uint64_t id);

    /// @brief Pre-allocate the component registry hash map for bulk creation.
    static void ReserveRegistry(size_t n);

    [[nodiscard]] static size_t GetInstanceCount()
    {
        return GetInstanceRegistry().size();
    }

    /// @brief Check if the component is enabled
    [[nodiscard]] bool IsEnabled() const
    {
        return m_enabled;
    }

    /// A cold component producer gates activation without changing author enabled.
    [[nodiscard]] bool IsPreparationReady() const
    {
        return m_preparationReady;
    }
    void SetPreparationReady(bool ready)
    {
        if (m_preparationReady == ready)
            return;
        m_preparationReady = ready;
        if (m_gameObject)
            InvalidateGameObjectLifecycleCaches(m_gameObject);
    }

    [[nodiscard]] bool HasAwake() const
    {
        return m_hasAwake;
    }

    [[nodiscard]] bool HasStarted() const
    {
        return m_hasStarted;
    }

    [[nodiscard]] bool IsDestroyed() const
    {
        return m_hasDestroyed;
    }

    [[nodiscard]] bool IsBeingDestroyed() const
    {
        return m_isBeingDestroyed;
    }

    /// @brief Enable or disable the component (triggers OnEnable/OnDisable)
    void SetEnabled(bool enabled);

    /// @brief Get per-component execution order (lower value runs earlier).
    [[nodiscard]] int GetExecutionOrder() const
    {
        return m_executionOrder;
    }

    /// @brief Set per-component execution order (Unity-style script order baseline).
    void SetExecutionOrder(int order)
    {
        if (m_executionOrder == order) {
            return;
        }
        m_executionOrder = order;
        if (m_gameObject) {
            InvalidateGameObjectLifecycleCaches(m_gameObject);
        }
    }

    /// @brief Get component type name for serialization/debugging
    [[nodiscard]] virtual const char *GetTypeName() const
    {
        return "Component";
    }

    /// Stable registry identity used by component attachment constraints.
    /// Native components use their registered type name; Python proxies use
    /// their script/type GUID pair so equally named scripts do not collide.
    [[nodiscard]] virtual std::string GetConstraintTypeId() const;

    /// Immutable attachment/removal metadata for this concrete component.
    /// This is queried only when the component set changes, never per frame.
    [[nodiscard]] virtual const ComponentTypeConstraints &GetComponentTypeConstraints() const;

    /// @brief Declare component types that this component depends on.
    ///
    /// When a component X is about to be removed, the engine checks every sibling
    /// component's GetRequiredComponentTypes(). If any entry matches X (via
    /// IsComponentType()) and no other sibling also satisfies that requirement,
    /// removal is blocked.
    ///
    /// Override in derived classes to declare dependencies — works identically
    /// to Unity's [RequireComponent] attribute.
    ///
    /// @return List of type-name strings (e.g. {"Collider"} for Rigidbody).
    [[nodiscard]] virtual std::vector<std::string> GetRequiredComponentTypes() const;

    /// @brief Check whether this component satisfies a given type name.
    ///
    /// Matches the stable registry identity, concrete display type, or one of
    /// the semantic aliases declared by the component registration.
    [[nodiscard]] virtual bool IsComponentType(const std::string &typeName) const;

    /// @brief Whether this component's lifecycle (Awake/OnEnable/OnDisable) should
    ///        fire in edit mode as well as play mode.
    ///        Pure C++ components return true so their registries stay in sync.
    ///        Python components also opt in so active-state transitions match
    ///        Unity semantics even outside play mode.
    [[nodiscard]] virtual bool WantsEditModeLifecycle() const
    {
        return true;
    }

    /// @brief Whether this component should receive Update() while in edit mode.
    /// Default false: runtime gameplay logic should not run outside play mode.
    [[nodiscard]] virtual bool WantsEditModeUpdate() const
    {
        return false;
    }

    /// @brief Whether the runtime scheduler owns this component's per-frame
    /// lifecycle dispatch. Native components remain on the Scene traversal;
    /// Python proxies opt into the shared scheduler bridge.
    [[nodiscard]] virtual bool UsesRuntimeLifecycleScheduler() const
    {
        return false;
    }

    /// Native components opt into only the runtime phases they actually use.
    /// Python proxies are owned by the shared runtime scheduler instead.
    [[nodiscard]] virtual bool WantsRuntimeUpdate() const
    {
        return false;
    }
    [[nodiscard]] virtual bool WantsRuntimeFixedUpdate() const
    {
        return false;
    }
    [[nodiscard]] virtual bool WantsRuntimeLateUpdate() const
    {
        return false;
    }

    /// @brief Whether this component wants physics callbacks dispatched.
    /// Default false to avoid per-contact dispatch overhead on components that
    /// do not implement collision/trigger behavior.
    [[nodiscard]] virtual bool WantsPhysicsCallbacks() const
    {
        return false;
    }
    [[nodiscard]] virtual bool WantsCollisionEnterCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }
    [[nodiscard]] virtual bool WantsCollisionStayCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }
    [[nodiscard]] virtual bool WantsCollisionExitCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }
    [[nodiscard]] virtual bool WantsTriggerEnterCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }
    [[nodiscard]] virtual bool WantsTriggerStayCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }
    [[nodiscard]] virtual bool WantsTriggerExitCallbacks() const
    {
        return WantsPhysicsCallbacks();
    }

    // ========================================================================
    // Serialization
    // ========================================================================

    /// Text boundary wrappers. Internal composition uses the structured API below.
    [[nodiscard]] std::string Serialize() const;
    bool Deserialize(const std::string &jsonStr);

    [[nodiscard]] virtual nlohmann::json SerializeDocument() const;
    virtual bool DeserializeDocument(const nlohmann::json &document);
    /// Apply editable values to an existing instance, retaining its internal ownership.
    virtual bool ApplyAuthoringDocument(const nlohmann::json &document);
    virtual nlohmann::json PrepareAuthoringDocument(const nlohmann::json &document) const;
    /// @brief Create a deep copy of this component (native clone, no JSON round-trip).
    /// The clone gets a fresh component ID and instance GUID.
    /// Base implementation copies enabled state and execution order.
    /// Override in derived classes to copy type-specific member variables.
    /// @return A new Component (derived type), or nullptr if cloning is not supported.
    [[nodiscard]] virtual std::unique_ptr<Component> Clone() const;

    /// Remap stable references after a native object graph receives fresh
    /// component IDs (for example Play clones or duplicate scene loads).
    virtual void RemapComponentReferences(const std::unordered_map<uint64_t, uint64_t> &componentIdRemap)
    {
        (void)componentIdRemap;
    }

    [[nodiscard]] const std::shared_ptr<ComponentRegistry> &GetRegistry() const noexcept
    {
        return m_registry;
    }
    void MigrateToRegistry(const std::shared_ptr<ComponentRegistry> &targetRegistry);

  protected:
    friend class GameObject;
    friend class Camera;
    friend class MeshRenderer;
    friend class PyComponentProxy;

    /// @brief Set the owning GameObject (called by GameObject::AddComponent)
    void SetGameObject(GameObject *gameObject)
    {
        m_gameObject = gameObject;
    }

    GameObject *m_gameObject = nullptr;
    bool m_enabled = true;
    bool m_wasEnabled = false; // Track previous enabled state for OnEnable/OnDisable
    bool m_preparationReady = true;
    bool m_hasAwake = false;
    bool m_hasStarted = false;
    bool m_hasDestroyed = false;
    bool m_isBeingDestroyed = false;
    int m_executionOrder = 0;
    uint64_t m_componentId = 0;
    uint64_t m_prefabSourceId = 0;
    std::string m_prefabSourceGuid;
    uint64_t m_lifetimeGeneration = 0;
    std::shared_ptr<ComponentRegistry> m_registry;

  private:
    void UnregisterIfOwner();
    static uint64_t GenerateComponentID();
    static void EnsureNextComponentID(uint64_t id);

    /// Active world registry: component ID → Component*.
    static std::unordered_map<uint64_t, Component *> &GetInstanceRegistry();

    friend class Scene; // Scene needs to call Start
    friend class SceneCommitToken;
    friend class GameObject;
    friend class PrefabComponentEdit;
};

} // namespace infernux
