#include "GameObject.h"
#include "Camera.h"
#include "Collider.h"
#include "ComponentFactory.h"
#include "ComponentRecord.h"
#include "MeshRenderer.h"
#include "PyComponentProxy.h"
#include "Ragdoll.h"
#include "RectTransformLayout.h"
#include "Rigidbody.h"
#include "Scene.h"
#include "SceneManager.h"
#include "SkeletonInstance.h"
#include "TransformECSStore.h"
#include "function/audio/AudioSource.h"
#include "physics/PhysicsECSStore.h"
#include "physics/PhysicsShapeAuthoring.h"
#include "physics/PhysicsWorld.h"
#include <algorithm>
#include <atomic>
#include <core/log/InxLog.h>
#include <functional>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace py = pybind11;

using json = nlohmann::json;

namespace infernux
{

void InvalidateGameObjectLifecycleCaches(GameObject *gameObject)
{
    if (!gameObject) {
        return;
    }

    gameObject->InvalidateComponentExecutionCache();
    gameObject->RefreshLifecycleDispatchFlags();
}

// Static ID generator
static std::atomic<uint64_t> s_nextID{1};
static std::atomic<uint64_t> s_nextGameObjectLifetimeGeneration{1};

uint64_t GameObject::GenerateID()
{
    return s_nextID.fetch_add(1, std::memory_order_relaxed);
}

void GameObject::EnsureNextID(uint64_t id)
{
    uint64_t next = id + 1;
    uint64_t current = s_nextID.load(std::memory_order_relaxed);
    while (current < next && !s_nextID.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        // retry with updated current
    }
}

GameObject::GameObject(const std::string &name)
    : m_name(name), m_id(GenerateID()),
      m_lifetimeGeneration(s_nextGameObjectLifetimeGeneration.fetch_add(1, std::memory_order_relaxed))
{
    // Transform is automatically part of GameObject
    m_transform.SetGameObject(this);
}

ObjectHandle GameObject::GetHandle() const
{
    return ObjectHandle{m_id, m_lifetimeGeneration, m_scene ? m_scene->GetWorldId() : 0};
}

void GameObject::SetName(const std::string &name)
{
    if (m_name == name)
        return;
    m_name = name;
    if (m_scene)
        ++m_scene->m_objectNameRevision;
}

void GameObject::SetLayer(int layer)
{
    if (layer < 0 || layer >= 32) {
        throw std::out_of_range("GameObject layer must be in range [0, 31]");
    }
    if (m_layer == layer) {
        return;
    }

    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    m_layer = layer;
    // Layers are captured in render proxies and draw lists. Rebuild the
    // affected object's registered renderers in their owning World even when
    // physics is inactive, so camera and light culling see the new mask.
    for (const auto &component : m_components)
        if (auto *renderer = dynamic_cast<MeshRenderer *>(component.get()))
            SceneManager::Instance().NotifyMeshRendererChanged(renderer);
    PhysicsECSStore::Instance().NotifyCollisionSceneChanged();

    auto &physics = PhysicsWorld::Instance();
    if (!physics.IsInitialized()) {
        return;
    }

    auto *collider = GetComponent<Collider>();
    const uint32_t bodyId = collider ? collider->GetBodyId() : Collider::GetSharedBodyId(this);
    if (bodyId != 0xFFFFFFFF)
        physics.RefreshBodyLayers(bodyId);
}

void GameObject::SetScene(Scene *scene)
{
    auto *previousWorld = m_scene ? m_scene->GetRuntimeWorld() : nullptr;
    auto *nextWorld = scene ? scene->GetRuntimeWorld() : nullptr;
    if (previousWorld && nextWorld && previousWorld != nextWorld)
        throw std::invalid_argument("Clone objects into another RuntimeWorld instead of transferring live ownership");
    if (previousWorld && !nextWorld) {
        // The pose queue and bone index belong to the old World. Retire their
        // entries while Scene lookup still identifies it, before detaching.
        for (const auto &component : m_components)
            if (auto *skeleton = dynamic_cast<SkeletonInstance *>(component.get()))
                skeleton->ReleasePoseBindings();
        SceneManager::Instance().ForgetSkeletonBone(&m_transform);
    }
    if (nextWorld) {
        // SetScene already visits each child below; migrate each object once.
        MigrateGameObjectStores(this, nextWorld->stores);
    } else if (scene && scene->IsPreview()) {
        if (auto *mgr = WorldStoreBundle::PublishedSceneManager())
            MigrateGameObjectStores(this, mgr->AuthoringWorld().stores);
    }
    if (m_scene != scene)
        m_transform.Store().NotifyOwnerWorldChanged(m_transform.GetECSHandle());
    m_scene = scene;
    InvalidateComponentExecutionCache(); // Dispatch handles include the owning world ID.
    m_transform.SetGameObject(this);
    for (const auto &child : m_children) {
        if (child) {
            child->SetScene(scene);
        }
    }
}

GameObject::~GameObject()
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    m_isDestroying = true;

    // Run lifecycle callbacks while all components are still alive.
    // This lets OnDisable/OnDestroy safely call GetComponents<>() on siblings.
    for (auto &comp : m_components) {
        comp->CallOnDestroy();
    }

    // Cleanup can resolve its owner and sibling components through scene
    // handles. Retire lookup only after those callbacks have finished, and
    // before component storage is released.
    if (m_scene) {
        m_scene->UnregisterGameObject(m_id);
    }

    // Move components out of the vector before destructors run.
    // During vector::clear(), C++ destructors fire while the vector is
    // partially destroyed — calling GetComponents<>() from a destructor
    // would dynamic_cast on dangling pointers (undefined behaviour).
    // Moving into a local vector ensures m_components is empty so any
    // accidental GetComponents<>() call from a destructor returns [].
    auto dying = std::move(m_components);
    // m_components is now empty — safe for any destructor that reads it.
    m_exactComponentCache.clear();
    m_executionOrderCache.clear();
    m_executionOrderCacheDirty = true;
    dying.clear(); // Destroy unique_ptrs; destructors see empty m_components.

    // Child callbacks can query their parent and siblings. Detach the list
    // before deleting children, while all of this parent's members still live.
    std::vector<std::unique_ptr<GameObject>> dyingChildren;
    dyingChildren.swap(m_children);
    dyingChildren.clear();
}

bool GameObject::IsActiveInHierarchy() const
{
    if (!m_active)
        return false;
    if (m_parent)
        return m_parent->IsActiveInHierarchy();
    return true;
}

void GameObject::HandleActiveStateChanged(bool wasActiveInHierarchy, bool isActiveInHierarchy)
{
    if (wasActiveInHierarchy == isActiveInHierarchy) {
        return;
    }

    // Awake/OnEnable/OnDisable propagate on effective-active transitions in
    // both play mode and edit mode. Per-frame edit-mode updates remain gated
    // separately via WantsEditModeUpdate().
    bool playing = m_scene && m_scene->IsPlaying();
    if (!m_scene) {
        return;
    }
    const WorldExecutionScope worldScope(m_scene->GetRuntimeWorld());
    Scene *scene = m_scene;
    const ObjectHandle owner = GetHandle();
    const auto components = GetComponentDispatchSnapshot();
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    const auto interrupted = [&] {
        if (SceneManager::Instance().GetSimulationState() == admittedState)
            return false;
        if (SceneManager::Instance().GetSimulationEpoch() == std::get<0>(admittedState) &&
            scene->ResolveGameObject(owner) == this)
            scene->QueueStartObject(this);
        return true;
    };

    if (isActiveInHierarchy) {
        for (ObjectHandle handle : *components) {
            if (interrupted())
                return;
            if (scene->ResolveGameObject(owner) != this)
                return;
            Component *comp = scene->ResolveComponent(handle);
            if (!comp)
                continue;
            if (!comp->HasAwake()) {
                comp->CallAwake();
            }
            if (interrupted())
                return;
            comp = scene->ResolveComponent(handle);
            if (!comp)
                continue;
            if (comp->IsEnabled()) {
                comp->CallOnEnable();
                if (interrupted())
                    return;
                comp = scene->ResolveComponent(handle);
                if (comp && playing && scene->HasStarted()) {
                    scene->QueueComponentStart(comp);
                }
            }
        }
    } else {
        for (ObjectHandle handle : *components) {
            if (interrupted())
                return;
            if (scene->ResolveGameObject(owner) != this)
                return;
            Component *comp = scene->ResolveComponent(handle);
            if (!comp)
                continue;
            comp->OnGameObjectDeactivated();
            if (interrupted())
                return;
            comp = scene->ResolveComponent(handle);
            if (!comp)
                continue;
            if (comp->IsEnabled() && comp->HasAwake()) {
                comp->CallOnDisable();
                if (interrupted())
                    return;
            }
        }
    }

    if (interrupted() || scene->ResolveGameObject(owner) != this || m_children.empty())
        return;
    std::vector<ObjectHandle> children;
    children.reserve(m_children.size());
    for (const auto &child : m_children)
        children.push_back(child->GetHandle());
    for (ObjectHandle handle : children) {
        GameObject *child = scene->ResolveGameObject(handle);
        if (!child)
            continue;
        bool childWasActive = wasActiveInHierarchy && child->m_active;
        bool childIsActive = isActiveInHierarchy && child->m_active;
        child->HandleActiveStateChanged(childWasActive, childIsActive);
        if (interrupted())
            return;
    }
}

const std::vector<Component *> &GameObject::GetComponentsInExecutionOrderCached() const
{
    if (!m_executionOrderCacheDirty) {
        return m_executionOrderCache;
    }

    m_executionOrderCache.clear();
    m_executionOrderCache.reserve(m_components.size());

    for (const auto &comp : m_components) {
        if (comp) {
            m_executionOrderCache.push_back(comp.get());
        }
    }

    std::stable_sort(m_executionOrderCache.begin(), m_executionOrderCache.end(),
                     [](const Component *a, const Component *b) {
                         if (a->GetExecutionOrder() != b->GetExecutionOrder()) {
                             return a->GetExecutionOrder() < b->GetExecutionOrder();
                         }
                         return a->GetComponentID() < b->GetComponentID();
                     });

    auto handles = std::make_shared<std::vector<ObjectHandle>>();
    handles->reserve(m_executionOrderCache.size());
    for (const auto *component : m_executionOrderCache)
        handles->push_back(component->GetHandle());
    m_componentDispatchSnapshot = std::move(handles);
    m_executionOrderCacheDirty = false;
    return m_executionOrderCache;
}

void GameObject::InvalidateComponentExecutionCache()
{
    m_exactComponentCache.clear();
    m_executionOrderCacheDirty = true;
}

std::shared_ptr<const std::vector<ObjectHandle>> GameObject::GetComponentDispatchSnapshot() const
{
    (void)GetComponentsInExecutionOrderCached();
    return m_componentDispatchSnapshot;
}

void GameObject::RefreshLifecycleDispatchFlags()
{
    const bool hadEditorUpdateReceivers = m_hasEditorUpdateReceivers;
    const bool hadPyProxy = m_hasPyProxy;
    m_hasPyProxy = false;
    m_hasUpdateReceivers = false;
    m_hasFixedUpdateReceivers = false;
    m_hasLateUpdateReceivers = false;
    m_hasEditorUpdateReceivers = false;

    for (const auto &component : m_components) {
        if (!component) {
            continue;
        }

        if (dynamic_cast<PyComponentProxy *>(component.get())) {
            m_hasPyProxy = true;
            m_hasUpdateReceivers = true;
            m_hasFixedUpdateReceivers = true;
            m_hasLateUpdateReceivers = true;
            // Script reload can change ExecuteInEditMode without replacing
            // the proxy. Keep prospective Python receivers; dispatch checks
            // the current opt-in before invoking any edit-mode callback.
            m_hasEditorUpdateReceivers = true;
            continue;
        }

        if (component->WantsEditModeUpdate())
            m_hasEditorUpdateReceivers = true;
        if (component->WantsRuntimeUpdate()) {
            m_hasUpdateReceivers = true;
        }
        if (component->WantsRuntimeFixedUpdate())
            m_hasFixedUpdateReceivers = true;
        if (component->WantsRuntimeLateUpdate())
            m_hasLateUpdateReceivers = true;
    }
    if (m_scene && (hadEditorUpdateReceivers != m_hasEditorUpdateReceivers || hadPyProxy != m_hasPyProxy))
        m_scene->m_lifecycleObjectCacheVersion = UINT64_MAX;
}

void GameObject::SetActive(bool active)
{
    if (m_active == active) {
        return;
    }

    bool wasActiveInHierarchy = IsActiveInHierarchy();
    m_active = active;

    // Receiver and camera lists include inactive objects and test the hierarchy
    // at use. Preserve only current lists, before callbacks can change membership.
    if (m_scene) {
        const auto previous = m_scene->GetStructureVersion();
        m_scene->BumpStructureVersion();
        if (m_scene->m_lifecycleObjectCacheVersion == previous)
            m_scene->m_lifecycleObjectCacheVersion = m_scene->GetStructureVersion();
        if (m_scene->m_cameraCandidatesVersion == previous)
            m_scene->m_cameraCandidatesVersion = m_scene->GetStructureVersion();
    }

    bool isActiveInHierarchy = IsActiveInHierarchy();
    HandleActiveStateChanged(wasActiveInHierarchy, isActiveInHierarchy);
}

GameObject *GameObject::GetChild(size_t index) const
{
    if (index < m_children.size()) {
        return m_children[index].get();
    }
    return nullptr;
}

void GameObject::RequireWritableStructure() const
{
    if (m_isDestroying)
        throw std::logic_error("Cannot modify GameObject structure during destruction or replacement");
    if (m_scene)
        m_scene->RequireWritableWorld();
}

void GameObject::PrepareRectLayoutParent()
{
    auto &store = m_transform.Store();
    if (store.GetRectLayout(m_transform.GetECSHandle()))
        return;
    if (m_parent)
        m_parent->PrepareRectLayoutParent();

    // Only an incoming bound UI branch needs this preparation. Ordinary scene
    // hierarchies and stable frame updates never enter Python layout discovery.
    for (const auto &component : m_components) {
        if (auto *proxy = dynamic_cast<PyComponentProxy *>(component.get())) {
            py::gil_scoped_acquire acquire;
            const auto instance = proxy->GetPyComponent();
            const auto prepare = py::getattr(instance, "_prepare_native_rect_layout", py::none());
            if (!prepare.is_none()) {
                prepare();
                return;
            }
        }
    }

    // A non-visual hierarchy node transmits its parent frame without changing
    // its authored scene pose, just like a lazily bound Python layout bridge.
    const auto position = m_transform.GetLocalPosition();
    RectTransformLayout layout(&m_transform);
    layout.SetUnitMode(static_cast<int>(ui::RectUnitMode::InheritUI));
    layout.SetAnchorMin({0.f, 0.f});
    layout.SetAnchorMax({1.f, 1.f});
    layout.SetSizeDelta({0.f, 0.f});
    layout.SetAuthoringLocalPosition(position);
}

void GameObject::SetParent(GameObject *newParent, bool worldPositionStays)
{
    SetParentInternal(newParent, worldPositionStays, true);
}

void GameObject::SetPrefabInstanceParent(GameObject *newParent)
{
    SetParentInternal(newParent, false, false);
}

void GameObject::RetireExternalPrefabLinks(bool keepRoot)
{
    RequireWritableStructure();

    // Preserve only source scopes carried inside the surviving subtree.
    std::vector<const GameObject *> retainedScopes;
    auto retire = [&](auto &&self, GameObject *object) -> void {
        const auto retains = [&retainedScopes](const std::string &guid) {
            return std::any_of(retainedScopes.begin(), retainedScopes.end(),
                               [&guid](const auto *scope) { return scope->m_prefabGuid == guid; });
        };
        const bool wasScope = object->m_prefabRoot || object->m_prefabSourceDocument;
        const bool isScope = wasScope && (keepRoot || object != this);
        const bool unscoped = !wasScope && object->m_prefabGuid.empty() && !object->m_prefabSourceId;
        const bool retainsImplicitSource = unscoped || isScope || retains(object->m_prefabGuid);
        if (isScope) {
            if (const auto &baseline = object->m_prefabSourceDocument;
                baseline && baseline->contains("outer_source_id")) {
                const auto owner = baseline->find("outer_source_guid");
                const bool keepsPlacement =
                    owner == baseline->end() ? !retainedScopes.empty() : retains(owner->get_ref<const std::string &>());
                if (!keepsPlacement) {
                    auto updated = *baseline;
                    updated.erase("outer_source_id");
                    updated.erase("outer_source_guid");
                    object->SetPrefabSourceDocument(updated);
                }
            }
            retainedScopes.push_back(object);
        } else if (!retainsImplicitSource) {
            object->m_prefabGuid.clear();
            object->m_prefabRoot = false;
            object->m_prefabSourceId = 0;
            object->m_prefabSourceDocument.reset();
        }
        for (auto &component : object->m_components) {
            const auto &sourceGuid = component->GetPrefabSourceGuid();
            if (component->GetPrefabSourceID() && !(sourceGuid.empty() ? retainsImplicitSource : retains(sourceGuid)))
                component->SetPrefabSourceID(0);
        }
        for (auto &child : object->m_children)
            self(self, child.get());
        if (isScope)
            retainedScopes.pop_back();
    };
    retire(retire, this);
}

void GameObject::SetParentInternal(GameObject *newParent, bool worldPositionStays, bool retirePrefabLinks)
{
    const WorldExecutionScope worldScope(
        m_scene ? m_scene->GetRuntimeWorld()
                : (newParent && newParent->m_scene ? newParent->m_scene->GetRuntimeWorld() : nullptr));
    RequireWritableStructure();
    if (newParent)
        newParent->RequireWritableStructure();
    if (newParent == m_parent)
        return;

    // Reparenting must not transfer ownership across the offline-authoring
    // boundary (including between two independently loaded Prefab contents).
    if (newParent && m_scene && newParent->m_scene && m_scene != newParent->m_scene &&
        (m_scene->IsPreview() || newParent->m_scene->IsPreview()))
        throw std::invalid_argument("Cannot reparent across an isolated preview Scene boundary");

    bool wasActiveInHierarchy = IsActiveInHierarchy();
    Scene *previousScene = m_scene;

    // Prevent circular reference
    if (newParent) {
        GameObject *ancestor = newParent;
        while (ancestor) {
            if (ancestor == this)
                return; // Cannot be child of own descendant
            ancestor = ancestor->m_parent;
        }
    }

    auto prefabScope = [](GameObject *object) -> GameObject * {
        while (object && !object->m_prefabRoot && !object->m_prefabSourceDocument)
            object = object->m_parent;
        return object;
    };
    const bool changesPrefabScope = retirePrefabLinks && prefabScope(m_parent) != prefabScope(newParent);

    // Cache world transform before reparenting
    glm::vec3 savedWorldPos;
    glm::quat savedWorldRot;
    glm::vec3 savedWorldScale;
    const auto *rectLayout = m_transform.Store().GetRectLayout(m_transform.GetECSHandle());
    const bool preserveRectSize = worldPositionStays && rectLayout;
    glm::vec2 savedRectSize{};
    float savedRectPositionScale = 1.f;
    if (preserveRectSize) {
        const auto rect = ui::CompileRectLayout(rectLayout->spec).rect;
        savedRectSize = {rect[2], rect[3]};
        savedRectPositionScale = rectLayout->positionScale;
    }
    if (worldPositionStays) {
        savedWorldPos = m_transform.GetWorldPosition();
        savedWorldRot = m_transform.GetWorldRotation();
        savedWorldScale = m_transform.GetWorldScale();
    }

    if (newParent && rectLayout && rectLayout->unitMode == ui::RectUnitMode::InheritUI)
        newParent->PrepareRectLayoutParent();

    Ragdoll::MarkPhysicsMembership(this);
    Ragdoll::MarkPhysicsMembership(m_parent);
    Ragdoll::MarkPhysicsMembership(newParent);
    const bool crossesScenes = newParent && previousScene && newParent->m_scene && newParent->m_scene != previousScene;
    std::unique_ptr<GameObject> selfPtr;
    if (crossesScenes) {
        if (!previousScene->TransferObjectTo(this, *newParent->m_scene, newParent))
            throw std::invalid_argument(
                "Cannot reparent hierarchy across Scenes: ownership or pending destruction conflict");
    } else {
        if (m_parent)
            selfPtr = m_parent->DetachChild(this);
        else if (m_scene)
            selfPtr = m_scene->DetachRootObject(this);
        if (!selfPtr)
            return;
    }

    if (changesPrefabScope)
        RetireExternalPrefabLinks();

    // 2. Attach to new owner
    if (!crossesScenes && newParent) {
        m_parent = newParent;
        // Ensure scene matches new parent
        newParent->AttachChild(std::move(selfPtr));
    } else if (!crossesScenes) {
        m_parent = nullptr;
        // Attached to root
        if (m_scene) {
            m_scene->AttachRootObject(std::move(selfPtr));
        }
    }

    // 3. Restore world transform after hierarchy change
    if (worldPositionStays) {
        if (preserveRectSize) {
            RectTransformLayout layout(&m_transform);
            const auto positionScale = layout.GetPositionScale();
            if (positionScale != savedRectPositionScale)
                savedRectSize *= savedRectPositionScale / positionScale;
            layout.SetSizeWithCurrentAnchors(0, savedRectSize.x);
            layout.SetSizeWithCurrentAnchors(1, savedRectSize.y);
        }
        m_transform.SetWorldPosition(savedWorldPos);
        m_transform.SetWorldRotation(savedWorldRot);
        m_transform.SetWorldScale(savedWorldScale);
    } else {
        // Parent changed without adjusting local values — world matrix is now stale
        m_transform.Store().RecordLocalPoseWrite(m_transform.GetECSHandle(), true, true);
        m_transform.InvalidateWorldMatrix(true);
    }

    // Child-to-child moves do not pass through Scene's root attach/detach
    // methods. Publish ancestry before callbacks can unload either Scene.
    if (!crossesScenes && m_scene)
        m_scene->BumpStructureVersion();
    bool isActiveInHierarchy = IsActiveInHierarchy();
    PhysicsECSStore::Instance().RefreshHierarchy(this);
    Ragdoll::MarkPhysicsMembership(this);
    Ragdoll::MarkPhysicsMembership(m_parent);
    HandleActiveStateChanged(wasActiveInHierarchy, isActiveInHierarchy);
}

std::vector<std::string> GameObject::GetAttachmentBlockers(const std::string &constraintTypeId,
                                                           const std::string &typeName,
                                                           const ComponentTypeConstraints &constraints,
                                                           const Component *replacing, bool enforceUserAddable,
                                                           bool enforceRequirements) const
{
    std::vector<std::string> blockers;
    if (typeName.empty() || constraintTypeId.empty()) {
        blockers.emplace_back("component has no stable registry identity");
        return blockers;
    }
    if (constraintTypeId.rfind("native:", 0) == 0 && !ComponentFactory::IsRegistered(typeName)) {
        blockers.emplace_back("native component type is not registered");
        return blockers;
    }
    if (constraints.intrinsic) {
        blockers.emplace_back("intrinsic components cannot be attached");
        return blockers;
    }
    if (enforceUserAddable && !constraints.userAddable)
        blockers.emplace_back("component is not user-addable");

    if (enforceRequirements) {
        for (const std::string &requiredType : constraints.requiredTypes) {
            bool found = requiredType == "Transform";
            for (const auto &entry : m_components) {
                if (entry && entry.get() != replacing && entry->IsComponentType(requiredType)) {
                    found = true;
                    break;
                }
            }
            if (!found)
                blockers.push_back("requires missing component '" + requiredType + "'");
        }
    }

    const auto candidateSatisfies = [&](const std::string &requestedType) {
        return constraintTypeId == requestedType || typeName == requestedType ||
               std::find(constraints.satisfiedTypes.begin(), constraints.satisfiedTypes.end(), requestedType) !=
                   constraints.satisfiedTypes.end();
    };
    const auto sharesExclusiveGroup = [](const ComponentTypeConstraints &left, const ComponentTypeConstraints &right) {
        return std::any_of(left.exclusiveGroups.begin(), left.exclusiveGroups.end(), [&](const std::string &group) {
            return std::find(right.exclusiveGroups.begin(), right.exclusiveGroups.end(), group) !=
                   right.exclusiveGroups.end();
        });
    };

    const bool hasExclusiveGroups = !constraints.exclusiveGroups.empty();
    const bool hasIncompatibleTypes = !constraints.incompatibleTypes.empty();
    for (const auto &entry : m_components) {
        const Component *existing = entry.get();
        if (!existing || existing == replacing)
            continue;
        const auto &existingConstraints = existing->GetComponentTypeConstraints();
        if (!constraints.allowMultiple && existing->GetConstraintTypeId() == constraintTypeId)
            blockers.emplace_back("only one instance is allowed per GameObject");

        if (hasExclusiveGroups && !existingConstraints.exclusiveGroups.empty() &&
            sharesExclusiveGroup(constraints, existingConstraints)) {
            blockers.push_back("exclusive component group already owned by '" + std::string(existing->GetTypeName()) +
                               "'");
            continue;
        }

        const bool candidateRejectsExisting =
            hasIncompatibleTypes &&
            std::any_of(
                constraints.incompatibleTypes.begin(), constraints.incompatibleTypes.end(),
                [&](const std::string &incompatibleType) { return existing->IsComponentType(incompatibleType); });
        const bool existingRejectsCandidate =
            !existingConstraints.incompatibleTypes.empty() &&
            std::any_of(existingConstraints.incompatibleTypes.begin(), existingConstraints.incompatibleTypes.end(),
                        candidateSatisfies);
        if (candidateRejectsExisting || existingRejectsCandidate)
            blockers.push_back("incompatible with existing component '" + std::string(existing->GetTypeName()) + "'");
    }

    if (blockers.size() > 1) {
        std::sort(blockers.begin(), blockers.end());
        blockers.erase(std::unique(blockers.begin(), blockers.end()), blockers.end());
    }
    return blockers;
}

std::vector<std::string> GameObject::GetComponentSetBlockers() const
{
    std::vector<const Component *> components;
    components.reserve(m_components.size() + 1);
    components.push_back(&m_transform);
    for (const auto &component : m_components) {
        if (component)
            components.push_back(component.get());
    }

    std::vector<std::string> blockers;
    const auto describe = [](const Component *component) {
        return std::string(component ? component->GetTypeName() : "<null>");
    };
    const auto sharesExclusiveGroup = [](const ComponentTypeConstraints &left, const ComponentTypeConstraints &right) {
        return std::any_of(left.exclusiveGroups.begin(), left.exclusiveGroups.end(), [&](const std::string &group) {
            return std::find(right.exclusiveGroups.begin(), right.exclusiveGroups.end(), group) !=
                   right.exclusiveGroups.end();
        });
    };

    for (size_t index = 0; index < components.size(); ++index) {
        const Component *component = components[index];
        const auto &constraints = component->GetComponentTypeConstraints();
        const std::string identity = component->GetConstraintTypeId();
        if (identity.empty()) {
            blockers.push_back(describe(component) + " has no stable registry identity");
            continue;
        }
        if (component != &m_transform && constraints.intrinsic)
            blockers.push_back(describe(component) + " is intrinsic and cannot occupy a component slot");
        if (!constraints.allowMultiple) {
            const size_t count = static_cast<size_t>(
                std::count_if(components.begin(), components.end(), [&](const Component *candidate) {
                    return candidate && candidate->GetConstraintTypeId() == identity;
                }));
            if (count > 1)
                blockers.push_back(describe(component) + " allows only one instance per GameObject");
        }
        for (const std::string &requiredType : constraints.requiredTypes) {
            const bool found = std::any_of(components.begin(), components.end(), [&](const Component *candidate) {
                return candidate && candidate != component && candidate->IsComponentType(requiredType);
            });
            if (!found)
                blockers.push_back(describe(component) + " requires missing component '" + requiredType + "'");
        }

        for (size_t otherIndex = index + 1; otherIndex < components.size(); ++otherIndex) {
            const Component *other = components[otherIndex];
            const auto &otherConstraints = other->GetComponentTypeConstraints();
            if (sharesExclusiveGroup(constraints, otherConstraints)) {
                blockers.push_back(describe(component) + " and " + describe(other) +
                                   " occupy the same exclusive component group");
                continue;
            }
            const bool componentRejectsOther =
                std::any_of(constraints.incompatibleTypes.begin(), constraints.incompatibleTypes.end(),
                            [&](const std::string &type) { return other->IsComponentType(type); });
            const bool otherRejectsComponent =
                std::any_of(otherConstraints.incompatibleTypes.begin(), otherConstraints.incompatibleTypes.end(),
                            [&](const std::string &type) { return component->IsComponentType(type); });
            if (componentRejectsOther || otherRejectsComponent)
                blockers.push_back(describe(component) + " is incompatible with " + describe(other));
        }
    }

    std::sort(blockers.begin(), blockers.end());
    blockers.erase(std::unique(blockers.begin(), blockers.end()), blockers.end());
    return blockers;
}

Component *GameObject::AttachComponent(std::unique_ptr<Component> component, bool enforceUserAddable)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    RequireWritableStructure();
    if (!component)
        return nullptr;
    if (m_scene) {
        if (auto *world = m_scene->GetRuntimeWorld()) {
            if (component->GetRegistry() != world->stores.components)
                component->MigrateToRegistry(world->stores.components);
            if (auto *rb = dynamic_cast<Rigidbody *>(component.get()))
                rb->MigrateToStore(*world->stores.physics);
            else if (auto *col = dynamic_cast<Collider *>(component.get()))
                col->MigrateToStore(*world->stores.physics);
        }
    }
    if (dynamic_cast<PyComponentProxy *>(component.get()) != nullptr &&
        (!m_scene || !m_scene->UsesRuntimeLifecycleScheduler())) {
        throw std::runtime_error("Python components require the RuntimeExecutionScheduler Scene bridge");
    }
    const auto blockers =
        GetAttachmentBlockers(component->GetConstraintTypeId(), component->GetTypeName(),
                              component->GetComponentTypeConstraints(), nullptr, enforceUserAddable, true);
    if (!blockers.empty()) {
        INXLOG_WARN("Cannot add component '", component->GetTypeName(), "' to GameObject '", m_name,
                    "': ", blockers.front());
        return nullptr;
    }

    Component *ptr = component.get();
    ptr->SetGameObject(this);
    // Publish ownership before binding a Python mirror. The mirror validates
    // its native handle through Scene::ResolveComponent, which must already be
    // able to find the proxy during _bind_native_component callbacks.
    m_components.push_back(std::move(component));
    if (auto *proxy = dynamic_cast<PyComponentProxy *>(ptr)) {
        try {
            proxy->RebindPythonMirror();
        } catch (const std::exception &error) {
            proxy->InvalidatePythonMirrorBinding();
            ptr->SetGameObject(nullptr);
            INXLOG_ERROR("Cannot bind Python component '", ptr->GetTypeName(), "' to GameObject '", m_name,
                         "': ", error.what());
            m_components.pop_back();
            m_exactComponentCache.clear();
            return nullptr;
        }
    }
    m_exactComponentCache.clear();
    const ObjectHandle identity = ptr->GetHandle();
    PostAddComponent(ptr);
    auto *current = Component::FindByComponentId(identity.id);
    return current == ptr && current->GetLifetimeGeneration() == identity.generation ? current : nullptr;
}

Component *GameObject::AddExistingComponent(std::unique_ptr<Component> component)
{
    return AttachComponent(std::move(component), true);
}

std::vector<uint64_t> GameObject::GetComponentOrder() const
{
    std::vector<uint64_t> result;
    result.reserve(m_components.size());
    for (const auto &component : m_components) {
        if (!component)
            throw std::logic_error("GameObject component storage contains a null entry");
        result.push_back(component->GetComponentID());
    }
    return result;
}

bool GameObject::SetComponentOrder(const std::vector<uint64_t> &componentIds)
{
    RequireWritableStructure();
    if (componentIds.size() != m_components.size())
        return false;

    std::unordered_map<uint64_t, size_t> currentIndices;
    currentIndices.reserve(m_components.size());
    bool changed = false;
    for (size_t index = 0; index < m_components.size(); ++index) {
        const auto &component = m_components[index];
        if (!component || !currentIndices.emplace(component->GetComponentID(), index).second)
            return false;
        changed = changed || componentIds[index] != component->GetComponentID();
    }

    std::unordered_set<uint64_t> requestedIds;
    requestedIds.reserve(componentIds.size());
    for (const uint64_t componentId : componentIds) {
        if (componentId == 0 || !requestedIds.insert(componentId).second ||
            currentIndices.find(componentId) == currentIndices.end()) {
            return false;
        }
    }
    if (!changed)
        return true;

    std::vector<std::unique_ptr<Component>> reordered;
    reordered.reserve(m_components.size());
    for (const uint64_t componentId : componentIds)
        reordered.push_back(std::move(m_components[currentIndices.at(componentId)]));
    m_components = std::move(reordered);
    m_exactComponentCache.clear();

    if (m_scene)
        m_scene->BumpStructureVersion();
    return true;
}

nlohmann::json GameObject::GetDefaultComponentDocument(Component *component) const
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    if (!component || dynamic_cast<PyComponentProxy *>(component) != nullptr)
        throw std::invalid_argument("default component document requires a native component");
    const bool isTransform = component == &m_transform;
    if (!isTransform && std::none_of(m_components.begin(), m_components.end(),
                                     [component](const auto &candidate) { return candidate.get() == component; })) {
        throw std::invalid_argument("component is not attached to this GameObject");
    }

    std::unique_ptr<Component> defaults =
        isTransform ? std::make_unique<Transform>() : ComponentFactory::Create(component->GetTypeName());
    if (!defaults)
        throw std::runtime_error("component factory cannot construct default document for " +
                                 std::string(component->GetTypeName()));
    nlohmann::json document = defaults->SerializeDocument();
    document["component_id"] = component->GetComponentID();
    document["execution_order"] = component->GetExecutionOrder();
    return document;
}

Component *GameObject::AddPreparedPythonComponent(std::unique_ptr<Component> component, size_t componentIndex)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    RequireWritableStructure();
    if (!component || dynamic_cast<PyComponentProxy *>(component.get()) == nullptr)
        throw std::invalid_argument("prepared component must be a PyComponentProxy");
    if (!m_scene || !m_scene->UsesRuntimeLifecycleScheduler())
        throw std::runtime_error("Python components require the RuntimeExecutionScheduler Scene bridge");
    if (auto *world = m_scene->GetRuntimeWorld()) {
        if (component->GetRegistry() != world->stores.components)
            component->MigrateToRegistry(world->stores.components);
    }

    const auto blockers = GetAttachmentBlockers(component->GetConstraintTypeId(), component->GetTypeName(),
                                                component->GetComponentTypeConstraints(), nullptr, false, false);
    if (!blockers.empty())
        throw std::invalid_argument("prepared Python component rejected: " + blockers.front());
    if (componentIndex > m_components.size())
        throw std::out_of_range("prepared Python component index exceeds component count");

    Component *ptr = component.get();
    ptr->SetGameObject(this);
    ptr->SetPreparationReady(false);
    auto *proxy = static_cast<PyComponentProxy *>(ptr);
    const bool authoredEnabled = proxy->GetPyComponent().attr("enabled").cast<bool>();
    try {
        proxy->RebindPythonMirror();
        // Rebind invokes the Python mirror hook; publish the authored Python
        // enabled bit explicitly after that hook so a default native value
        // cannot suppress Start/Update on the first Player frame.
        ptr->m_enabled = authoredEnabled;
        proxy->GetPyComponent().attr("enabled") = py::bool_(authoredEnabled);
    } catch (...) {
        proxy->InvalidatePythonMirrorBinding();
        ptr->SetGameObject(nullptr);
        throw;
    }
    m_components.insert(m_components.begin() + static_cast<std::ptrdiff_t>(componentIndex), std::move(component));
    m_preparedPythonComponents.insert(ptr);
    if (m_scene) {
        m_scene->RegisterAuthoringComponent(ptr->GetComponentID());
        m_scene->BumpStructureVersion();
    }
    InvalidateComponentExecutionCache();
    RefreshLifecycleDispatchFlags();
    return ptr;
}

void GameObject::DeferPythonComponentActivation(Component *component)
{
    if (!component || component->GetGameObject() != this || dynamic_cast<PyComponentProxy *>(component) == nullptr)
        throw std::invalid_argument("preparation requires this GameObject's Python component");
    m_preparedPythonComponents.insert(component);
    component->SetPreparationReady(false);
}

void GameObject::ActivatePreparedPythonComponent(Component *component, bool activate)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    if (!component || component->GetGameObject() != this || dynamic_cast<PyComponentProxy *>(component) == nullptr)
        throw std::invalid_argument("component is not a prepared Python proxy owned by this GameObject");
    if (m_preparedPythonComponents.find(component) == m_preparedPythonComponents.end())
        throw std::invalid_argument("Python proxy is not awaiting prepared publication");
    const auto blockers = GetComponentSetBlockers();
    if (!blockers.empty())
        throw std::invalid_argument("prepared component set rejected: " + blockers.front());
    m_preparedPythonComponents.erase(component);
    component->SetPreparationReady(true);
    if (!activate || !m_scene || !IsActiveInHierarchy())
        return;

    // Prepared records carry the authored enabled bit on the Python object.
    // Reassert it at the lifecycle hand-off so binding hooks cannot leave a
    // freshly loaded Player component disabled before Awake/Start.
    auto *proxy = static_cast<PyComponentProxy *>(component);
    const bool authoredEnabled = proxy->GetPyComponent().attr("enabled").cast<bool>();
    component->m_enabled = authoredEnabled;
    proxy->GetPyComponent().attr("enabled") = py::bool_(authoredEnabled);
    const ObjectHandle ownerHandle = GetHandle();
    const ObjectHandle componentHandle = component->GetHandle();
    Scene *scene = m_scene;
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    component->CallAwake();
    if (SceneManager::Instance().GetSimulationEpoch() != std::get<0>(admittedState))
        return;
    // Lifecycle callbacks may deliberately change enabled or owner activity.
    // Keep their result, just as normal attachment does; restoring the saved
    // bit here would resurrect a component that disabled itself in Awake.
    // Async Player scene publication can finish just before the scene's
    // playing flag is raised.  HasStarted is the lifecycle safe-point that
    // matters here; gate on it so the newly attached component cannot miss
    // Start permanently.
    component = Component::FindByComponentId(componentHandle.id);
    if (scene->ResolveGameObject(ownerHandle) && component &&
        component->GetLifetimeGeneration() == componentHandle.generation && scene->HasStarted() &&
        component->IsEnabled())
        scene->QueueComponentStart(component);
}

bool GameObject::RemovePreparedPythonComponent(Component *component)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    if (!component || dynamic_cast<PyComponentProxy *>(component) == nullptr)
        return false;
    if (m_preparedPythonComponents.erase(component) == 0)
        return false;
    for (auto it = m_components.begin(); it != m_components.end(); ++it) {
        if (it->get() != component)
            continue;
        auto removed = std::move(*it);
        m_components.erase(it);
        const ObjectHandle owner = GetHandle();
        Scene *scene = m_scene;
        if (m_scene)
            m_scene->BumpStructureVersion();
        InvalidateComponentExecutionCache();
        RefreshLifecycleDispatchFlags();
        removed->CallOnDestroy();
        if (scene && scene->ResolveGameObject(owner) != this)
            removed->SetGameObject(nullptr);
        return true;
    }
    return false;
}

Component *GameObject::AddComponentByTypeName(const std::string &typeName)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    std::unique_ptr<Component> component = ComponentFactory::Create(typeName);
    if (!component)
        return nullptr;
    return AttachComponent(std::move(component), true);
}

PrefabComponentEdit::PrefabComponentEdit(GameObject &owner)
    : m_owner(std::make_shared<OwnerLifetime>()), m_previousOrder(owner.GetComponentOrder())
{
    m_owner->object = &owner;
    owner.ObserveNativeLifetime(m_owner);
}

PrefabComponentEdit::~PrefabComponentEdit()
{
    try {
        Rollback();
    } catch (const std::exception &error) {
        INXLOG_ERROR("Prefab component rollback failed: ", error.what());
    }
}

void PrefabComponentEdit::Close()
{
    if (auto *owner = m_owner->object)
        owner->ForgetNativeLifetimeObserver(m_owner.get());
    m_owner->object = nullptr;
}

std::shared_ptr<PrefabComponentEdit> GameObject::StagePrefabComponentEdit(const json &additions,
                                                                          const std::vector<uint64_t> &removedIds)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    RequireWritableStructure();
    if (!m_scene || !additions.is_array())
        throw std::invalid_argument("Prefab component publication requires a live GameObject and component records");
    const std::unordered_set<uint64_t> removed(removedIds.begin(), removedIds.end());
    const auto before = GetComponentOrder();
    const std::unordered_set<uint64_t> existing(before.begin(), before.end());
    if (removed.size() != removedIds.size() ||
        std::any_of(removed.begin(), removed.end(), [&](uint64_t id) { return existing.count(id) == 0; }))
        throw std::invalid_argument("Prefab component removal must address unique existing slots");

    std::vector<std::pair<uint64_t, std::unique_ptr<Component>>> staged;
    staged.reserve(additions.size());
    std::unordered_set<uint64_t> newIds;
    for (const auto &value : additions) {
        const auto record = DecodeComponentRecord(value);
        if (record.kind != ComponentRecordKind::Native || !newIds.insert(record.componentId).second ||
            (Component::FindByComponentId(record.componentId) && removed.count(record.componentId) == 0))
            throw std::invalid_argument("Prefab native component slot has a conflicting identity");
        auto component = ComponentFactory::Create(record.nativeTypeName);
        auto document = BuildNativeComponentDocument(record);
        document.erase("component_id");
        if (!component || !component->DeserializeDocument(document))
            throw std::invalid_argument("Invalid Prefab native component '" + record.nativeTypeName + "'");
        staged.emplace_back(record.componentId, std::move(component));
    }

    auto edit = std::shared_ptr<PrefabComponentEdit>(new PrefabComponentEdit(*this));
    edit->m_removed.reserve(removed.size());
    edit->m_added.reserve(staged.size());
    m_components.reserve(m_components.size() + staged.size());
    auto &registry = Component::GetInstanceRegistry();
    for (auto &component : m_components) {
        const auto id = component->GetComponentID();
        if (removed.count(id))
            edit->m_removed.push_back({std::move(component), registry.extract(id)});
    }
    m_components.erase(std::remove(m_components.begin(), m_components.end(), nullptr), m_components.end());
    for (auto &[id, component] : staged) {
        component->SetComponentID(id);
        component->SetGameObject(this);
        edit->m_added.push_back(id);
        m_components.push_back(std::move(component));
    }
    InvalidateComponentExecutionCache();
    RefreshLifecycleDispatchFlags();
    if (!edit->m_removed.empty())
        m_scene->BumpComponentLifetimeVersion();
    m_scene->BumpStructureVersion();
    return edit;
}

void PrefabComponentEdit::Validate() const
{
    const auto *owner = m_owner->object;
    if (!owner)
        throw std::runtime_error("Prefab component owner retired during publication");
    const WorldExecutionScope worldScope(owner->GetScene() ? owner->GetScene()->GetRuntimeWorld() : nullptr);
    const auto blockers = owner->GetComponentSetBlockers();
    if (!blockers.empty())
        throw std::invalid_argument("Invalid Prefab component set: " + blockers.front());
    for (const auto id : m_added) {
        const auto *component = Component::FindByComponentId(id);
        if (!component || component->GetGameObject() != owner)
            throw std::runtime_error("Added Prefab component retired during publication");
        component->ValidateHierarchy();
    }
}

void PrefabComponentEdit::Finish()
{
    auto *ownerObj = m_owner->object;
    const WorldExecutionScope worldScope(ownerObj && ownerObj->GetScene() ? ownerObj->GetScene()->GetRuntimeWorld()
                                                                          : nullptr);
    auto &registry = Component::GetInstanceRegistry();
    for (auto &retired : m_removed) {
        if (m_owner->object) {
            // Cleanup can still use the retiring component's native binding.
            // A replacement with the same ID keeps its new registry entry.
            if (registry.count(retired.component->GetComponentID()) == 0)
                registry.insert(std::move(retired.registry));
            retired.component->CallOnDestroy();
        }
        retired.component->SetGameObject(nullptr);
        retired.component.reset();
    }
    m_removed.clear();
    for (const auto id : m_added) {
        auto *owner = m_owner->object;
        auto *component = Component::FindByComponentId(id);
        if (owner && component && component->GetGameObject() == owner)
            owner->PostAddComponent(component, false);
    }
    Close();
}

void PrefabComponentEdit::Rollback()
{
    auto *owner = m_owner->object;
    if (!owner) {
        for (auto &retired : m_removed)
            retired.component->SetGameObject(nullptr);
        m_removed.clear();
        return;
    }
    const WorldExecutionScope worldScope(owner->GetScene() ? owner->GetScene()->GetRuntimeWorld() : nullptr);
    auto &components = owner->m_components;
    const auto added = [&](const auto &component) {
        return std::find(m_added.begin(), m_added.end(), component->GetComponentID()) != m_added.end();
    };
    components.erase(std::remove_if(components.begin(), components.end(), added), components.end());
    auto &registry = Component::GetInstanceRegistry();
    for (auto &retired : m_removed) {
        registry.insert(std::move(retired.registry));
        components.push_back(std::move(retired.component));
    }
    m_removed.clear();
    owner->InvalidateComponentExecutionCache();
    owner->RefreshLifecycleDispatchFlags();
    const bool restored = owner->SetComponentOrder(m_previousOrder);
    if (owner->m_scene) {
        owner->m_scene->BumpComponentLifetimeVersion();
        owner->m_scene->BumpStructureVersion();
    }
    Close();
    if (!restored)
        throw std::runtime_error("Prefab component slots changed during rollback");
}

std::vector<std::string> GameObject::GetAddComponentBlockers(const std::string &typeName) const
{
    if (!ComponentFactory::IsRegistered(typeName))
        return {"component type is not registered"};
    return GetAttachmentBlockers("native:" + typeName, typeName, ComponentFactory::GetTypeConstraints(typeName),
                                 nullptr, true, true);
}

void GameObject::PostAddComponent(Component *component, bool reset)
{
    if (!component || !m_scene) {
        return;
    }

    const WorldExecutionScope worldScope(m_scene->GetRuntimeWorld());
    m_scene->RegisterAuthoringComponent(component->GetComponentID());
    m_scene->BumpStructureVersion();
    InvalidateComponentExecutionCache();
    RefreshLifecycleDispatchFlags();
    Scene *scene = m_scene;
    const ObjectHandle owner = GetHandle();
    const ObjectHandle identity = component->GetHandle();
    const auto admittedState = SceneManager::Instance().GetSimulationState();

    // Unity: Reset is editor-only and fires when a component is first added.
    if (reset && !m_scene->IsPlaying())
        component->CallReset();
    if (SceneManager::Instance().GetSimulationEpoch() != std::get<0>(admittedState))
        return;
    if (scene->ResolveGameObject(owner) != this || !(component = scene->ResolveComponent(identity)))
        return;

    component->OnHierarchyPublished();
    if (SceneManager::Instance().GetSimulationEpoch() != std::get<0>(admittedState))
        return;
    if (scene->ResolveGameObject(owner) != this || !(component = scene->ResolveComponent(identity)))
        return;

    if (auto *proxy = dynamic_cast<PyComponentProxy *>(component); proxy && !proxy->RequestPhysicsActivation())
        return;

    // Unity: components added to inactive objects do not Awake until the
    // object first becomes active in the hierarchy.
    if (!IsActiveInHierarchy()) {
        return;
    }

    component->CallAwake();
    if (SceneManager::Instance().GetSimulationEpoch() != std::get<0>(admittedState))
        return;
    if (scene->ResolveGameObject(owner) != this || !(component = scene->ResolveComponent(identity)))
        return;

    // Start is always play-mode only and is deferred until the component's
    // first simulation frame.
    if (m_scene->IsPlaying() && m_scene->HasStarted() && component->IsEnabled() && IsActiveInHierarchy()) {
        m_scene->QueueComponentStart(component);
    }
}

bool GameObject::RemoveComponent(Component *component)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    if (!component || m_isDestroying || component->IsBeingDestroyed()) {
        return false;
    }

    if (!component->GetComponentTypeConstraints().removable) {
        INXLOG_WARN("Cannot remove non-removable component '", component->GetTypeName(), "' from GameObject '", m_name,
                    "'");
        return false;
    }

    const auto blockers = GetRemovalBlockingComponentTypes(component);
    if (!blockers.empty()) {
        std::string blockerList;
        for (size_t i = 0; i < blockers.size(); ++i) {
            if (i > 0) {
                blockerList += ", ";
            }
            blockerList += blockers[i];
        }
        INXLOG_WARN("Cannot remove component '", component->GetTypeName(), "' from GameObject '", m_name,
                    "' because required by: ", blockerList);
        return false;
    }

    for (auto it = m_components.begin(); it != m_components.end(); ++it) {
        if (it->get() == component) {
            Scene *scene = m_scene;
            const ObjectHandle owner = GetHandle();
            if (m_scene)
                m_scene->m_nextDocumentComponentId =
                    std::max(m_scene->m_nextDocumentComponentId, component->GetComponentID() + 1);
            auto removed = std::move(*it);
            m_components.erase(it);
            if (m_scene) {
                m_scene->BumpComponentLifetimeVersion();
                m_scene->BumpStructureVersion();
            }
            InvalidateComponentExecutionCache();
            RefreshLifecycleDispatchFlags();
            removed->CallOnDestroy();
            if (scene && scene->ResolveGameObject(owner) != this)
                removed->SetGameObject(nullptr);
            return true;
        }
    }

    return false;
}

Component *GameObject::ReplacePythonComponent(Component *current, std::unique_ptr<Component> replacement)
{
    const WorldExecutionScope worldScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    RequireWritableStructure();
    if (!current || !replacement || dynamic_cast<PyComponentProxy *>(current) == nullptr ||
        dynamic_cast<PyComponentProxy *>(replacement.get()) == nullptr) {
        return nullptr;
    }
    if (m_scene) {
        if (auto *world = m_scene->GetRuntimeWorld()) {
            if (replacement->GetRegistry() != world->stores.components)
                replacement->MigrateToRegistry(world->stores.components);
        }
    }

    const auto blockers = GetAttachmentBlockers(replacement->GetConstraintTypeId(), replacement->GetTypeName(),
                                                replacement->GetComponentTypeConstraints(), current, false, true);
    if (!blockers.empty()) {
        INXLOG_ERROR("Cannot hot-reload Python component '", replacement->GetTypeName(), "' on GameObject '", m_name,
                     "': ", blockers.front());
        return nullptr;
    }

    for (auto &slot : m_components) {
        if (slot.get() != current) {
            continue;
        }

        // Preserve every externally observable native identity and lifecycle
        // bit. SetComponentID publishes the replacement in the registry before
        // the old proxy is destroyed, so handle resolution never has a gap.
        auto *replacementProxy = static_cast<PyComponentProxy *>(replacement.get());
        replacement->SetGameObject(this);
        replacement->m_enabled = current->m_enabled;
        replacement->m_wasEnabled = current->m_wasEnabled;
        replacement->m_preparationReady = current->m_preparationReady;
        replacement->m_hasAwake = current->m_hasAwake;
        replacement->m_hasStarted = current->m_hasStarted;
        replacement->m_hasDestroyed = false;
        replacement->m_isBeingDestroyed = false;
        replacement->m_executionOrder = current->m_executionOrder;
        replacement->m_lifetimeGeneration = current->m_lifetimeGeneration;
        try {
            replacementProxy->RebindPythonMirror();
        } catch (const std::exception &error) {
            replacementProxy->InvalidatePythonMirrorBinding();
            replacement->SetGameObject(nullptr);
            INXLOG_ERROR("Cannot bind replacement Python component '", replacement->GetTypeName(), "' on GameObject '",
                         m_name, "': ", error.what());
            return nullptr;
        }
        replacement->SetComponentID(current->GetComponentID());
        replacement->SetPrefabSource(current->GetPrefabSourceID(), current->GetPrefabSourceGuid());

        Component *published = replacement.get();
        const bool preparing = m_preparedPythonComponents.erase(current) != 0;
        slot = std::move(replacement);
        if (preparing)
            m_preparedPythonComponents.insert(published);
        static_cast<PyComponentProxy *>(published)->RefreshPythonMirrorIdentity();

        if (m_scene) {
            m_scene->BumpComponentLifetimeVersion();
            m_scene->BumpStructureVersion();
        }
        InvalidateComponentExecutionCache();
        RefreshLifecycleDispatchFlags();
        return published;
    }

    return nullptr;
}

bool GameObject::CanRemoveComponent(Component *component) const
{
    return component && component->GetComponentTypeConstraints().removable &&
           GetRemovalBlockingComponentTypes(component).empty();
}

std::vector<std::string> GameObject::GetRemovalBlockingComponentTypes(Component *component) const
{
    std::vector<std::string> blockers;
    if (!component)
        return blockers;

    // For every OTHER component on this GameObject, check if it declares a
    // requirement that only `component` satisfies.
    for (const auto &other : m_components) {
        if (other.get() == component)
            continue;

        const auto reqs = other->GetRequiredComponentTypes();
        for (const auto &req : reqs) {
            // Does the component being removed satisfy this requirement?
            if (!component->IsComponentType(req))
                continue;

            // It does — check whether any OTHER component also satisfies it.
            bool hasAlternative = false;
            for (const auto &c : m_components) {
                if (c.get() == component)
                    continue; // skip the one being removed
                if (c->IsComponentType(req)) {
                    hasAlternative = true;
                    break;
                }
            }
            if (!hasAlternative) {
                const std::string blockerType = other->GetTypeName();
                if (std::find(blockers.begin(), blockers.end(), blockerType) == blockers.end()) {
                    blockers.push_back(blockerType);
                }
                break;
            }
        }
    }
    return blockers;
}

void GameObject::AttachChild(std::unique_ptr<GameObject> child)
{
    RequireWritableStructure();
    if (!child)
        return;
    child->m_parent = this;
    // Propagate scene
    if (m_scene && child->m_scene != m_scene) {
        child->SetScene(m_scene);
    }
    if (&child->m_transform.Store() == &m_transform.Store()) {
        m_transform.Store().SetParentLink(child->m_transform.GetECSHandle(), m_transform.GetECSHandle());
    }
    m_children.push_back(std::move(child));
    RectTransformLayout::RefreshSubtree(m_children.back()->GetTransform());
}

void GameObject::SetChildSiblingIndex(GameObject *child, int newIndex)
{
    int currentIndex = -1;
    for (size_t i = 0; i < m_children.size(); ++i) {
        if (m_children[i].get() == child) {
            currentIndex = static_cast<int>(i);
            break;
        }
    }
    if (currentIndex < 0)
        return;
    newIndex = std::max(0, std::min(newIndex, static_cast<int>(m_children.size()) - 1));
    if (currentIndex == newIndex)
        return;
    auto ptr = std::move(m_children[currentIndex]);
    m_children.erase(m_children.begin() + currentIndex);
    m_children.insert(m_children.begin() + newIndex, std::move(ptr));

    if (m_scene)
        m_scene->BumpStructureVersion();
}

std::unique_ptr<GameObject> GameObject::DetachChild(GameObject *child)
{
    auto it = std::find_if(m_children.begin(), m_children.end(), [&](const auto &ptr) { return ptr.get() == child; });

    if (it != m_children.end()) {
        std::unique_ptr<GameObject> ret = std::move(*it);
        m_children.erase(it);
        if (ret) {
            ret->m_parent = nullptr;
            ret->m_transform.Store().SetParentLink(ret->m_transform.GetECSHandle(), {});
            RectTransformLayout::RefreshSubtree(ret->GetTransform());
        }
        return ret;
    }
    return nullptr;
}

GameObject *GameObject::FindChild(const std::string &name) const
{
    for (const auto &child : m_children) {
        if (child->GetName() == name) {
            return child.get();
        }
    }
    return nullptr;
}

GameObject *GameObject::FindDescendant(const std::string &name) const
{
    // First check direct children
    for (const auto &child : m_children) {
        if (child->GetName() == name) {
            return child.get();
        }
    }

    // Then search recursively
    for (const auto &child : m_children) {
        if (GameObject *found = child->FindDescendant(name)) {
            return found;
        }
    }

    return nullptr;
}

void GameObject::DispatchUpdates(float deltaTime, void (Component::*update)(float), bool editMode)
{
    const WorldExecutionScope ownerScope(m_scene ? m_scene->GetRuntimeWorld() : nullptr);
    auto &manager = SceneManager::Instance();
    const auto admittedState = manager.GetSimulationState();
    Scene *scene = m_scene;
    const ObjectHandle owner = GetHandle();
    const bool fixed = update == &Component::FixedUpdate;
    auto components = GetComponentDispatchSnapshot();
    RuntimeDispatchState *dispatch = nullptr;
    if (!editMode && (fixed || manager.IsPlaying())) {
        dispatch = fixed ? &m_fixedDispatch : update == &Component::LateUpdate ? &m_lateDispatch : &m_updateDispatch;
        const auto token = std::pair{manager.GetSimulationEpoch(),
                                     fixed ? manager.GetFixedStepIndex() : manager.GetFrameTime().frameCount};
        // Calls outside an admitted WorldFrame start a fresh traversal.
        if (manager.CurrentWorld().frame.phase == RuntimeWorld::FramePhase::Idle || !dispatch->snapshot ||
            token != dispatch->token) {
            dispatch->token = token;
            dispatch->snapshot = components;
            dispatch->cursor = 0;
        }
        components = dispatch->snapshot;
    }
    const auto resolve = [&](ObjectHandle handle) -> Component * {
        auto *component = scene ? scene->ResolveComponent(handle) : Component::FindByComponentId(handle.id);
        return component && component->GetLifetimeGeneration() == handle.generation &&
                       component->GetGameObject() == this
                   ? component
                   : nullptr;
    };
    for (size_t index = dispatch ? dispatch->cursor : 0; index < components->size(); ++index) {
        if (SceneManager::Instance().GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        if (scene && scene->ResolveGameObject(owner) != this)
            return;
        const ObjectHandle handle = (*components)[index];
        if (dispatch)
            dispatch->cursor = index + 1;
        Component *component = resolve(handle);
        if (!component || !component->IsEnabled())
            continue;
        if (scene && scene->UsesRuntimeLifecycleScheduler() && component->UsesRuntimeLifecycleScheduler())
            continue;
        if (editMode) {
            if (!component->WantsEditModeUpdate())
                continue;
            if (!component->HasAwake() && component->WantsEditModeLifecycle())
                component->CallAwake();
            if (SceneManager::Instance().GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
                return;
            component = resolve(handle);
            if (!component || !component->HasAwake())
                continue;
        }
        (component->*update)(deltaTime);
    }
}

void GameObject::Update(float deltaTime)
{
    if (m_active && m_hasUpdateReceivers)
        DispatchUpdates(deltaTime, &Component::Update);
}

void GameObject::FixedUpdate(float fixedDeltaTime)
{
    if (m_active && m_hasFixedUpdateReceivers)
        DispatchUpdates(fixedDeltaTime, &Component::FixedUpdate);
}

void GameObject::LateUpdate(float deltaTime)
{
    if (m_active && m_hasLateUpdateReceivers)
        DispatchUpdates(deltaTime, &Component::LateUpdate);
}

void GameObject::EditorUpdate(float deltaTime)
{
    if (m_active && m_hasEditorUpdateReceivers)
        DispatchUpdates(deltaTime, &Component::Update, true);
}

const nlohmann::json &GameObject::GetPrefabSourceDocument() const
{
    static const nlohmann::json empty;
    return m_prefabSourceDocument ? *m_prefabSourceDocument : empty;
}

void GameObject::SetPrefabSourceDocument(const nlohmann::json &document)
{
    if (document.is_null())
        m_prefabSourceDocument.reset();
    else if (document.is_object())
        m_prefabSourceDocument = std::make_shared<const nlohmann::json>(document);
    else
        throw std::invalid_argument("Prefab source document must be an object or null");
}

void GameObject::SetModelSource(std::string guid, std::vector<std::string> path)
{
    if (guid.empty() && !path.empty())
        throw std::invalid_argument("Model source path requires a source GUID");
    for (const auto &part : path)
        if (part.empty())
            throw std::invalid_argument("Model source path must contain non-empty names");
    m_modelSourceGuid = std::move(guid);
    m_modelSourcePath = std::move(path);
}

void GameObject::ValidateModelSourceDocument(const nlohmann::json &document)
{
    if (!document.is_object() || document.size() != 2 || !document.contains("guid") || !document["guid"].is_string() ||
        document["guid"].get_ref<const std::string &>().empty() || !document.contains("path") ||
        !document["path"].is_array())
        throw std::invalid_argument("GameObject.model_source requires a non-empty guid and a path array");
    for (const auto &part : document["path"])
        if (!part.is_string() || part.get_ref<const std::string &>().empty())
            throw std::invalid_argument("GameObject.model_source.path must contain non-empty names");
}

nlohmann::json GameObject::SerializeDocument() const
{
    json j;
    j["name"] = m_name;
    j["id"] = m_id;
    j["active"] = m_active;
    j["is_static"] = m_isStatic;
    j["tag"] = m_tag;
    j["layer"] = m_layer;
    if (!m_modelSourceGuid.empty())
        j["model_source"] = {{"guid", m_modelSourceGuid}, {"path", m_modelSourcePath}};

    // Prefab instance tracking (only serialize when set)
    if (m_prefabSourceDocument && m_prefabRoot && !m_prefabGuid.empty()) {
        j["prefab_source"] = *m_prefabSourceDocument;
    }
    if (!m_prefabGuid.empty()) {
        j["prefab_guid"] = m_prefabGuid;
    }
    if (m_prefabRoot) {
        j["prefab_root"] = true;
    }
    if (m_prefabSourceId != 0) {
        j["prefab_source_id"] = m_prefabSourceId;
    }

    j["transform"] = m_transform.SerializeDocument();

    // Preserve the actual component order across native and Python types.
    json componentsArray = json::array();
    componentsArray.get_ref<json::array_t &>().reserve(m_components.size());
    for (const auto &comp : m_components) {
        componentsArray.push_back(SerializeComponentRecord(*comp));
    }
    j["components"] = std::move(componentsArray);

    // Serialize children
    json childrenArray = json::array();
    childrenArray.get_ref<json::array_t &>().reserve(m_children.size());
    for (const auto &child : m_children) {
        if (!m_scene || !m_scene->IsPendingDestroy(child.get()))
            childrenArray.push_back(child->SerializeDocument());
    }
    j["children"] = std::move(childrenArray);

    return j;
}

std::string GameObject::Serialize() const
{
    return SerializeDocument().dump(2);
}

void GameObject::ValidateHierarchy() const
{
    for (const auto &component : m_components)
        component->ValidateHierarchy();
    for (const auto &child : m_children)
        child->ValidateHierarchy();
}

bool GameObject::DeserializeDocument(const nlohmann::json &j, InstantiationIds &ids, bool preserveDocumentIds)
{
    const WorldExecutionScope worldScope(
        m_scene ? (m_scene->GetRuntimeWorld()
                       ? m_scene->GetRuntimeWorld()
                       : (m_scene->IsPreview() ? &SceneManager::Instance().AuthoringWorld() : nullptr))
                : nullptr);
    RequireWritableStructure();
    try {
        Scene stagingScene("GameObject document staging");
        auto stagedRoot = stagingScene.BuildGameObjectFromJsonImpl(j, /*preserveIds=*/false);
        if (!stagedRoot)
            return false;
        stagedRoot->ValidateHierarchy();
        Scene *targetScene = m_scene;
        GameObject *targetParent = m_parent;

        std::vector<GameObject *> currentObjects{this};
        for (const auto &child : m_children) {
            currentObjects.push_back(child.get());
            child->CollectAllDescendants(currentObjects);
        }
        std::unordered_set<GameObject *> currentObjectSet(currentObjects.begin(), currentObjects.end());
        std::unordered_set<Component *> currentComponentSet;
        for (GameObject *object : currentObjects) {
            currentComponentSet.insert(&object->m_transform);
            for (const auto &component : object->m_components)
                currentComponentSet.insert(component.get());
        }

        struct ComponentIdAssignment
        {
            Component *component = nullptr;
            uint64_t id = 0;
        };
        std::vector<ComponentIdAssignment> componentAssignments;
        std::vector<uint64_t> pythonComponentIds;
        std::unordered_set<uint64_t> objectIds;
        std::unordered_set<uint64_t> componentIds;
        std::unordered_map<uint64_t, uint64_t> stagedToCommittedObjectId;
        std::unordered_map<uint64_t, uint64_t> nativeComponentIdRemap;
        std::unordered_map<uint64_t, InstantiatedObjectIds *> publishedByObject;
        uint64_t rootObjectId = m_id;
        uint64_t rootTransformId = m_transform.GetComponentID();

        const auto documentId = [](const json &document, const char *field, uint64_t fallback, const char *context) {
            if (!document.contains(field))
                return fallback;
            if (!document[field].is_number_unsigned() || document[field].get<uint64_t>() == 0)
                throw std::invalid_argument(std::string(context) + " must be a non-zero unsigned integer");
            return document[field].get<uint64_t>();
        };

        std::function<void(GameObject *, const json &, bool)> collectAssignments;
        collectAssignments = [&](GameObject *object, const json &document, bool isRoot) {
            const uint64_t committedObjectId =
                preserveDocumentIds ? documentId(document, "id", isRoot ? m_id : object->m_id, "GameObject id")
                                    : (isRoot ? m_id : object->m_id);
            if (!objectIds.insert(committedObjectId).second)
                throw std::invalid_argument("ObjectGraph contains a duplicate GameObject id");
            stagedToCommittedObjectId.emplace(object->m_id, committedObjectId);
            object->m_id = committedObjectId;
            if (isRoot)
                rootObjectId = committedObjectId;
            auto &publishedIds = ids[document.at("id").get<uint64_t>()];
            publishedIds.object = committedObjectId;
            publishedByObject[committedObjectId] = &publishedIds;

            const json &transformDocument = document.at("transform");
            const uint64_t committedTransformId =
                preserveDocumentIds
                    ? documentId(transformDocument, "component_id",
                                 isRoot ? m_transform.GetComponentID() : object->m_transform.GetComponentID(),
                                 "Transform component_id")
                    : (isRoot ? m_transform.GetComponentID() : object->m_transform.GetComponentID());
            if (!componentIds.insert(committedTransformId).second)
                throw std::invalid_argument("ObjectGraph contains a duplicate component_id");
            if (!preserveDocumentIds && transformDocument.contains("component_id"))
                nativeComponentIdRemap.emplace(transformDocument["component_id"].get<uint64_t>(), committedTransformId);
            publishedIds.transform = committedTransformId;
            if (isRoot)
                rootTransformId = committedTransformId;
            else
                componentAssignments.push_back({&object->m_transform, committedTransformId});

            size_t nativeComponentIndex = 0;
            for (const auto &componentDocument : document.at("components")) {
                const DecodedComponentRecord record = DecodeComponentRecord(componentDocument);
                if (record.kind == ComponentRecordKind::Python) {
                    if (preserveDocumentIds) {
                        if (!componentIds.insert(record.componentId).second)
                            throw std::invalid_argument("ObjectGraph contains a duplicate component_id");
                        pythonComponentIds.push_back(record.componentId);
                    }
                    publishedIds.components.push_back(0); // Filled from the pending Python identity below.
                    continue;
                }
                if (nativeComponentIndex >= object->m_components.size())
                    throw std::logic_error("staged ObjectGraph native component count changed");
                Component *stagedComponent = object->m_components[nativeComponentIndex++].get();
                const uint64_t componentId =
                    preserveDocumentIds ? record.componentId : stagedComponent->GetComponentID();
                if (!componentIds.insert(componentId).second)
                    throw std::invalid_argument("ObjectGraph contains a duplicate component_id");
                if (!preserveDocumentIds)
                    nativeComponentIdRemap.emplace(record.componentId, componentId);
                componentAssignments.push_back({stagedComponent, componentId});
                publishedIds.components.push_back(componentId);
            }
            if (nativeComponentIndex != object->m_components.size())
                throw std::logic_error("staged ObjectGraph native component count changed");

            const auto &childDocuments = document.at("children");
            if (childDocuments.size() != object->m_children.size())
                throw std::logic_error("staged ObjectGraph child count changed");
            for (size_t index = 0; index < object->m_children.size(); ++index)
                collectAssignments(object->m_children[index].get(), childDocuments[index], false);
        };
        collectAssignments(stagedRoot.get(), j, true);

        if (targetScene) {
            for (const uint64_t objectId : objectIds) {
                GameObject *occupant = targetScene->FindByID(objectId);
                if (occupant && currentObjectSet.find(occupant) == currentObjectSet.end())
                    throw std::invalid_argument(
                        "ObjectGraph GameObject id collides with an object outside the subtree");
            }
        }
        for (const auto &[component, componentId] : componentAssignments) {
            Component *occupant = Component::FindByComponentId(componentId);
            if (occupant && occupant != component && currentComponentSet.find(occupant) == currentComponentSet.end())
                throw std::invalid_argument("ObjectGraph component_id collides with a component outside the subtree");
        }
        if (Component *occupant = Component::FindByComponentId(rootTransformId);
            occupant && occupant != &m_transform && currentComponentSet.find(occupant) == currentComponentSet.end()) {
            throw std::invalid_argument("ObjectGraph Transform component_id collides outside the subtree");
        }
        for (const uint64_t componentId : pythonComponentIds) {
            Component *occupant = Component::FindByComponentId(componentId);
            if (occupant && currentComponentSet.find(occupant) == currentComponentSet.end())
                throw std::invalid_argument(
                    "ObjectGraph Python component_id collides with a component outside the subtree");
        }

        for (auto &pending : stagingScene.m_pendingPyComponents) {
            const auto id = stagedToCommittedObjectId.find(pending.gameObjectId);
            if (id == stagedToCommittedObjectId.end())
                throw std::logic_error("pending Python component targets an unknown staged GameObject");
            pending.gameObjectId = id->second;
            const auto sourceId = pending.fieldsDocument.at("__component_id__").get<uint64_t>();
            const auto componentId = preserveDocumentIds ? sourceId : Component::ReserveDocumentID();
            pending.fieldsDocument["__component_id__"] = componentId;
            publishedByObject.at(pending.gameObjectId)->components.at(pending.componentIndex) = componentId;
            nativeComponentIdRemap.emplace(sourceId, componentId);
        }

        if (!preserveDocumentIds) {
            for (const auto &[component, componentId] : componentAssignments) {
                (void)componentId;
                component->RemapComponentReferences(nativeComponentIdRemap);
            }
        }

        Component::ReserveRegistry(Component::GetInstanceCount() + componentAssignments.size());
        PreparedObjectGraphPhysics preparedPhysics;
        if (targetScene) {
            targetScene->m_objectsById.reserve(targetScene->m_objectsById.size() + objectIds.size());
            targetScene->m_pendingPyComponents.reserve(targetScene->m_pendingPyComponents.size() +
                                                       stagingScene.m_pendingPyComponents.size());
            preparedPhysics =
                targetScene->PrepareObjectGraphPhysics({stagedRoot.get()}, {targetParent}, currentObjects);
            if (auto rootAllocation = preparedPhysics.allocations.extract(stagedRoot.get())) {
                rootAllocation.key() = this;
                preparedPhysics.allocations.insert(std::move(rootAllocation));
            }
        }

        const auto assignComponentIds = [&] {
            for (const auto &[component, componentId] : componentAssignments)
                component->SetComponentID(componentId);
        };
        const auto commit = [&](bool physicsBound) {
            // Every document field, component decoder and recursive ID has been staged.
            if (targetScene) {
                if (!physicsBound)
                    for (GameObject *object : currentObjects)
                        targetScene->UnregisterGameObject(object->m_id);

                for (GameObject *object : currentObjects) {
                    targetScene->m_pendingDestroySet.erase(object->m_id);
                    for (const auto &component : object->m_components) {
                        targetScene->m_pendingStartComponentIdSet.erase(component->GetComponentID());
                    }
                    targetScene->m_pendingStartComponentIdSet.erase(object->m_transform.GetComponentID());
                }
                targetScene->m_pendingDestroy.erase(
                    std::remove_if(targetScene->m_pendingDestroy.begin(), targetScene->m_pendingDestroy.end(),
                                   [&](uint64_t id) {
                                       return std::any_of(currentObjects.begin(), currentObjects.end(),
                                                          [&](GameObject *object) { return object->m_id == id; });
                                   }),
                    targetScene->m_pendingDestroy.end());
                targetScene->m_pendingStartComponentIds.erase(
                    std::remove_if(targetScene->m_pendingStartComponentIds.begin(),
                                   targetScene->m_pendingStartComponentIds.end(),
                                   [&](uint64_t id) {
                                       return currentComponentSet.find(Component::FindByComponentId(id)) !=
                                              currentComponentSet.end();
                                   }),
                    targetScene->m_pendingStartComponentIds.end());
                if (targetScene->m_mainCamera &&
                    currentObjectSet.find(targetScene->m_mainCamera->GetGameObject()) != currentObjectSet.end()) {
                    targetScene->m_mainCamera = nullptr;
                }
            }

            m_isDestroying = true;
            for (auto &component : m_components)
                component->CallOnDestroy();
            auto oldComponents = std::move(m_components);
            m_exactComponentCache.clear();
            m_executionOrderCache.clear();
            m_executionOrderCacheDirty = true;
            std::vector<std::unique_ptr<GameObject>> oldChildren;
            oldChildren.swap(m_children);
            for (auto &oldChild : oldChildren) {
                if (oldChild)
                    oldChild->m_transform.Store().SetParentLink(oldChild->m_transform.GetECSHandle(), {});
            }
            if (targetScene)
                targetScene->BumpStructureVersion();
            oldChildren.clear();
            oldComponents.clear();
            if (targetScene && physicsBound)
                targetScene->UnregisterGameObject(m_id);
            m_isDestroying = false;

            m_name = std::move(stagedRoot->m_name);
            m_id = rootObjectId;
            for (const uint64_t objectId : objectIds)
                EnsureNextID(objectId);
            m_active = stagedRoot->m_active;
            m_isStatic = stagedRoot->m_isStatic;
            m_tag = std::move(stagedRoot->m_tag);
            m_layer = stagedRoot->m_layer;
            m_prefabGuid = std::move(stagedRoot->m_prefabGuid);
            m_prefabRoot = stagedRoot->m_prefabRoot;
            m_prefabSourceId = stagedRoot->m_prefabSourceId;
            m_prefabSourceDocument = std::move(stagedRoot->m_prefabSourceDocument);
            m_modelSourceGuid = std::move(stagedRoot->m_modelSourceGuid);
            m_modelSourcePath = std::move(stagedRoot->m_modelSourcePath);
            m_parent = targetParent;
            m_scene = targetScene;

            stagedRoot->m_transform.CloneDataTo(m_transform);
            m_transform.m_enabled = stagedRoot->m_transform.m_enabled;
            m_transform.m_executionOrder = stagedRoot->m_transform.m_executionOrder;
            m_transform.SetComponentID(rootTransformId);
            m_transform.SetGameObject(this);
            if (targetParent && &targetParent->m_transform.Store() == &m_transform.Store()) {
                m_transform.Store().SetParentLink(m_transform.GetECSHandle(), targetParent->m_transform.GetECSHandle());
            } else {
                m_transform.Store().SetParentLink(m_transform.GetECSHandle(), {});
            }

            m_components = std::move(stagedRoot->m_components);
            for (auto &component : m_components)
                component->SetGameObject(this);
            PhysicsECSStore::Instance().AdoptActorOwner(stagedRoot.get(), this);
            m_children = std::move(stagedRoot->m_children);
            for (auto &child : m_children) {
                child->m_parent = this;
                child->SetScene(targetScene);
                if (&child->m_transform.Store() == &m_transform.Store()) {
                    m_transform.Store().SetParentLink(child->m_transform.GetECSHandle(), m_transform.GetECSHandle());
                }
            }
            assignComponentIds();

            InvalidateComponentExecutionCache();
            RefreshLifecycleDispatchFlags();
            if (targetScene) {
                targetScene->RegisterObjectSubtree(this);
                for (auto &pending : stagingScene.m_pendingPyComponents)
                    targetScene->m_pendingPyComponents.push_back(std::move(pending));
                ++targetScene->m_structureVersion;
                if (!physicsBound) {
                    targetScene->AwakePreparedObject(this, &preparedPhysics);
                    if (targetScene->IsPlaying() && targetScene->HasStarted())
                        targetScene->QueueStartObject(this);
                }
            }
        };
        if (targetScene &&
            targetScene->TryCommitGpuObjectReplacement(*this, stagedRoot, currentObjects, currentComponentSet,
                                                       rootTransformId, preparedPhysics, assignComponentIds, commit))
            return true;
        commit(false);
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("GameObject::Deserialize staging failed for '", m_name, "' (id=", m_id, "): ", e.what());
        return false;
    }
}

void GameObject::CollectAllDescendants(std::vector<GameObject *> &out) const
{
    for (const auto &child : m_children) {
        out.push_back(child.get());
        child->CollectAllDescendants(out);
    }
}

bool GameObject::HasPythonComponentsInSubtree() const noexcept
{
    if (m_hasPyProxy)
        return true;
    for (const auto &child : m_children) {
        if (child && child->HasPythonComponentsInSubtree())
            return true;
    }
    return false;
}

bool GameObject::HasPrefabLinksInSubtree() const noexcept
{
    if (m_prefabRoot || m_prefabSourceDocument || !m_prefabGuid.empty() || m_prefabSourceId != 0)
        return true;
    for (const auto &comp : m_components) {
        if (comp && comp->GetPrefabSourceID() != 0)
            return true;
    }
    for (const auto &child : m_children) {
        if (child && child->HasPrefabLinksInSubtree())
            return true;
    }
    return false;
}

bool GameObject::NeedsCloneReferenceRemapInSubtree() const noexcept
{
    if (m_hasPyProxy)
        return true;
    for (const auto &comp : m_components) {
        if (!comp)
            continue;
        if (!dynamic_cast<const Collider *>(comp.get()) && !dynamic_cast<const Rigidbody *>(comp.get()) &&
            !dynamic_cast<const MeshRenderer *>(comp.get())) {
            return true;
        }
    }
    for (const auto &child : m_children) {
        if (child && child->NeedsCloneReferenceRemapInSubtree())
            return true;
    }
    return false;
}

std::unique_ptr<GameObject> GameObject::Clone(Scene *scene, InstantiationIds &ids) const
{
    Scene *ownerScene = scene ? scene : m_scene;
    const WorldExecutionScope worldScope(
        ownerScene ? (ownerScene->GetRuntimeWorld()
                          ? ownerScene->GetRuntimeWorld()
                          : (ownerScene->IsPreview() ? &SceneManager::Instance().AuthoringWorld() : nullptr))
                   : nullptr);
    const bool needsRemap = NeedsCloneReferenceRemapInSubtree();
    std::unordered_map<uint64_t, uint64_t> componentIdRemap;
    std::vector<Component *> clonedComponents;
    auto clone = CloneGraph(scene, &ids, needsRemap ? &componentIdRemap : nullptr,
                            needsRemap ? &clonedComponents : nullptr, nullptr);
    if (needsRemap) {
        for (Component *component : clonedComponents)
            component->RemapComponentReferences(componentIdRemap);
    }
    return clone;
}

std::unique_ptr<GameObject> GameObject::CloneGraph(Scene *scene, InstantiationIds *ids,
                                                   std::unordered_map<uint64_t, uint64_t> *componentIdRemap,
                                                   std::vector<Component *> *clonedComponents,
                                                   const std::string *overrideName) const
{
    auto obj = std::make_unique<GameObject>(overrideName ? *overrideName : m_name); // fresh ID
    obj->m_scene = scene;
    obj->m_active = m_active;
    obj->m_isStatic = m_isStatic;
    obj->m_tag = m_tag;
    obj->m_layer = m_layer;
    obj->m_prefabGuid = m_prefabGuid;
    obj->m_prefabRoot = m_prefabRoot;
    obj->m_prefabSourceId = m_prefabSourceId;
    obj->m_prefabSourceDocument = m_prefabSourceDocument;
    obj->m_modelSourceGuid = m_modelSourceGuid;
    obj->m_modelSourcePath = m_modelSourcePath;

    // Clone transform data (ECS store copy, no JSON)
    m_transform.CloneDataTo(obj->m_transform);
    if (componentIdRemap)
        componentIdRemap->emplace(m_transform.GetComponentID(), obj->m_transform.GetComponentID());
    if (clonedComponents)
        clonedComponents->push_back(&obj->m_transform);
    InstantiationIds::mapped_type *publishedIds = nullptr;
    if (ids) {
        publishedIds = &(*ids)[m_id];
        publishedIds->object = obj->GetID();
        publishedIds->transform = obj->m_transform.GetComponentID();
        if (!m_components.empty())
            publishedIds->components.reserve(m_components.size());
    }

    // Clone components
    if (!m_components.empty())
        obj->m_components.reserve(m_components.size());
    for (size_t componentIndex = 0; componentIndex < m_components.size(); ++componentIndex) {
        const auto &comp = m_components[componentIndex];
        const PyComponentProxy *proxy = m_hasPyProxy ? dynamic_cast<const PyComponentProxy *>(comp.get()) : nullptr;
        if (proxy) {
            // Python components → push to Scene pending list (C++ can't clone py::object)
            if (scene) {
                Scene::PendingPyComponent pending;
                pending.gameObjectId = obj->GetID();
                pending.typeName = proxy->GetPyTypeName();
                pending.scriptGuid = proxy->GetScriptGuid();
                pending.typeGuid = proxy->GetTypeGuid();
                pending.enabled = proxy->IsEnabled();
                pending.executionOrder = proxy->GetExecutionOrder();
                pending.componentIndex = componentIndex;
                pending.fieldsDocument = proxy->SerializePyFieldsDocument();
                pending.fieldsDocument["__component_id__"] = Component::ReserveDocumentID();
                const auto id = pending.fieldsDocument["__component_id__"].get<uint64_t>();
                if (publishedIds)
                    publishedIds->components.push_back(id);
                if (componentIdRemap)
                    componentIdRemap->emplace(comp->GetComponentID(), id);
                scene->AddPendingPyComponent(std::move(pending));
            }
        } else {
            auto clonedComp = comp->Clone();
            if (!clonedComp)
                throw std::logic_error(std::string("Component does not implement Clone: ") + comp->GetTypeName());
            clonedComp->SetPrefabSource(comp->GetPrefabSourceID(), comp->GetPrefabSourceGuid());
            clonedComp->SetGameObject(obj.get());
            if (componentIdRemap)
                componentIdRemap->emplace(comp->GetComponentID(), clonedComp->GetComponentID());
            if (clonedComponents)
                clonedComponents->push_back(clonedComp.get());
            if (publishedIds)
                publishedIds->components.push_back(clonedComp->GetComponentID());
            obj->m_components.push_back(std::move(clonedComp));
        }
    }

    // Recursively clone children
    if (!m_children.empty()) {
        obj->m_children.reserve(m_children.size());
        for (const auto &child : m_children) {
            if (m_scene && m_scene->IsPendingDestroy(child.get()))
                continue;
            auto clonedChild = child->CloneGraph(scene, ids, componentIdRemap, clonedComponents, nullptr);
            if (clonedChild) {
                obj->AttachChild(std::move(clonedChild));
            }
        }
    }

    // Native clones bypass AddComponent. Publish the completed receiver set
    // before Scene registration/Awake, including joints awaiting their body.
    obj->RefreshLifecycleDispatchFlags();
    return obj;
}

} // namespace infernux
