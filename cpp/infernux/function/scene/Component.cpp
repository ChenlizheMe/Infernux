#include "Component.h"
#include "ComponentDocumentValidation.h"
#include "ComponentFactory.h"
#include "GameObject.h"
#include "RuntimeWorld.h"
#include "Scene.h"
#include "SceneManager.h"
#include "Transform.h"
#include "WorldStoreBundle.h"
#include <algorithm>
#include <atomic>
#include <core/log/InxLog.h>
#include <function/resources/AssetDependencyGraph.h>
#include <limits>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace infernux
{

// Static component ID generator
static std::atomic<uint64_t> s_nextComponentID{1};
static std::atomic<uint64_t> s_nextComponentLifetimeGeneration{1};

uint64_t Component::GenerateComponentID()
{
    return s_nextComponentID.fetch_add(1, std::memory_order_relaxed);
}

void Component::EnsureNextComponentID(uint64_t id)
{
    uint64_t next = id + 1;
    uint64_t current = s_nextComponentID.load(std::memory_order_relaxed);
    while (current < next && !s_nextComponentID.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        // retry with updated current
    }
}

Component::Component()
    : m_wasEnabled(false), m_componentId(GenerateComponentID()),
      m_lifetimeGeneration(s_nextComponentLifetimeGeneration.fetch_add(1, std::memory_order_relaxed)),
      m_registry(WorldStoreBundle::Active().components)
{
    m_registry->entries[m_componentId] = this;
}

Component::~Component()
{
    UnregisterIfOwner();
}

void Component::UnregisterIfOwner()
{
    if (!m_registry)
        return;
    auto &registry = m_registry->entries;
    const auto entry = registry.find(m_componentId);
    if (entry != registry.end() && entry->second == this)
        registry.erase(entry);
}

void Component::MigrateToRegistry(const std::shared_ptr<ComponentRegistry> &targetRegistry)
{
    if (!targetRegistry || m_registry == targetRegistry)
        return;
    UnregisterIfOwner();
    m_registry = targetRegistry;
    if (m_componentId != 0)
        m_registry->entries[m_componentId] = this;
}

Component::Component(Component &&other) noexcept
    : m_gameObject(other.m_gameObject), m_enabled(other.m_enabled), m_wasEnabled(other.m_wasEnabled),
      m_preparationReady(other.m_preparationReady), m_hasAwake(other.m_hasAwake), m_hasStarted(other.m_hasStarted),
      m_hasDestroyed(other.m_hasDestroyed), m_isBeingDestroyed(other.m_isBeingDestroyed),
      m_executionOrder(other.m_executionOrder), m_componentId(other.m_componentId),
      m_prefabSourceId(std::exchange(other.m_prefabSourceId, 0)),
      m_prefabSourceGuid(std::move(other.m_prefabSourceGuid)), m_lifetimeGeneration(other.m_lifetimeGeneration),
      m_registry(other.m_registry ? other.m_registry : WorldStoreBundle::Active().components)
{
    // Update registry to point to this new address
    if (m_componentId != 0)
        m_registry->entries[m_componentId] = this;
    other.m_componentId = 0;
    other.m_lifetimeGeneration = 0;
    other.m_registry.reset();
}

Component &Component::operator=(Component &&other) noexcept
{
    if (this != &other) {
        UnregisterIfOwner();
        m_gameObject = other.m_gameObject;
        m_enabled = other.m_enabled;
        m_wasEnabled = other.m_wasEnabled;
        m_preparationReady = other.m_preparationReady;
        m_hasAwake = other.m_hasAwake;
        m_hasStarted = other.m_hasStarted;
        m_hasDestroyed = other.m_hasDestroyed;
        m_isBeingDestroyed = other.m_isBeingDestroyed;
        m_executionOrder = other.m_executionOrder;
        m_componentId = other.m_componentId;
        m_prefabSourceId = std::exchange(other.m_prefabSourceId, 0);
        m_prefabSourceGuid = std::move(other.m_prefabSourceGuid);
        m_lifetimeGeneration = other.m_lifetimeGeneration;
        m_registry = other.m_registry ? other.m_registry : WorldStoreBundle::Active().components;
        if (m_componentId != 0)
            m_registry->entries[m_componentId] = this;
        other.m_componentId = 0;
        other.m_lifetimeGeneration = 0;
        other.m_registry.reset();
    }
    return *this;
}

ObjectHandle Component::GetHandle() const
{
    const Scene *scene = m_gameObject ? m_gameObject->GetScene() : nullptr;
    return ObjectHandle{m_componentId, m_lifetimeGeneration, scene ? scene->GetWorldId() : 0};
}

std::string Component::GetConstraintTypeId() const
{
    return std::string("native:") + GetTypeName();
}

const ComponentTypeConstraints &Component::GetComponentTypeConstraints() const
{
    const std::string typeName = GetTypeName();
    if (ComponentFactory::IsRegistered(typeName))
        return ComponentFactory::GetTypeConstraints(typeName);
    static const ComponentTypeConstraints defaults{};
    return defaults;
}

std::vector<std::string> Component::GetRequiredComponentTypes() const
{
    return GetComponentTypeConstraints().requiredTypes;
}

bool Component::IsComponentType(const std::string &typeName) const
{
    if (typeName.empty())
        return false;
    // Match plain names first. Script proxies supply their own canonical type ID.
    if (typeName == GetTypeName() || typeName == GetConstraintTypeId())
        return true;
    const auto &aliases = GetComponentTypeConstraints().satisfiedTypes;
    return std::find(aliases.begin(), aliases.end(), typeName) != aliases.end();
}

void Component::CallAwake()
{
    if (!m_preparationReady)
        return;
    if (const Scene *scene = m_gameObject ? m_gameObject->GetScene() : nullptr;
        scene && (scene->IsPreview() || (!scene->IsPlaying() && !WantsEditModeLifecycle())))
        return;
    if (m_hasDestroyed) {
        return;
    }
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    const auto identity = GetHandle();
    if (!m_hasAwake) {
        m_hasAwake = true;
        Awake();
    }
    const auto *current = FindByComponentId(identity.id);
    if (current != this || current->GetLifetimeGeneration() != identity.generation)
        return;
    if (SceneManager::Instance().GetSimulationState() != admittedState)
        return;
    // After awake, if enabled AND active in hierarchy, call OnEnable.
    if (m_enabled && m_gameObject && m_gameObject->IsActiveInHierarchy()) {
        CallOnEnable();
    }
}

void Component::CallStart()
{
    if (m_hasStarted || m_hasDestroyed || !m_preparationReady) {
        return;
    }
    m_hasStarted = true;
    Start();
}

void Component::CallOnEnable()
{
    if (m_gameObject && m_gameObject->GetScene() && m_gameObject->GetScene()->IsPreview())
        return;
    if (!m_hasAwake || m_wasEnabled || m_hasDestroyed || !m_preparationReady) {
        return;
    }
    m_wasEnabled = true;
    OnEnable();
}

void Component::CallOnDisable()
{
    if (!m_wasEnabled || m_hasDestroyed) {
        return;
    }
    m_wasEnabled = false;
    OnDisable();
}

void Component::CallOnDestroy()
{
    if (m_hasDestroyed || m_isBeingDestroyed) {
        return;
    }

    m_isBeingDestroyed = true;
    if (m_gameObject) {
        if (Scene *scene = m_gameObject->GetScene())
            scene->BumpComponentLifetimeVersion();
    }

    if (m_wasEnabled) {
        CallOnDisable();
    }

    m_enabled = false;
    m_hasDestroyed = true;
    OnDestroy();
}

void Component::NotifyPresentationChanged() const
{
    if (!m_gameObject)
        return;
    SceneManager::Instance().NotifyAuthorPresentationChanged(m_gameObject);
}

void Component::CallOnValidate()
{
    OnValidate();
    NotifyPresentationChanged();
}

void Component::CallReset()
{
    Reset();
}

void Component::SetEnabled(bool enabled)
{
    if (m_hasDestroyed) {
        return;
    }

    if (m_enabled == enabled) {
        return;
    }

    m_enabled = enabled;
    NotifyPresentationChanged();

    // Enabled components enter or leave scene queries (camera discovery in
    // particular), so cached query results must observe this state change.
    if (m_gameObject) {
        if (Scene *scene = m_gameObject->GetScene())
            scene->BumpStructureVersion();
    }

    // Unity semantics:
    // - OnEnable fires only when component is enabled and active in hierarchy.
    // - OnDisable fires when transitioning out of that effective-active state.
    // - Start fires once, first time component becomes effectively active in play mode.
    if (!m_hasAwake || !m_gameObject) {
        return;
    }

    Scene *scene = m_gameObject->GetScene();
    if (!scene) {
        return;
    }

    const bool effectiveActive = m_enabled && m_gameObject->IsActiveInHierarchy();
    if (effectiveActive) {
        const auto identity = GetHandle();
        const auto epoch = SceneManager::Instance().GetSimulationEpoch();
        CallOnEnable();
        if (SceneManager::Instance().GetSimulationEpoch() != epoch)
            return;
        const auto *current = FindByComponentId(identity.id);
        if (current != this || current->GetLifetimeGeneration() != identity.generation)
            return;
        if (scene->IsPlaying() && scene->HasStarted()) {
            scene->QueueComponentStart(this);
        }
    } else {
        CallOnDisable();
    }
}

void Component::SetComponentID(uint64_t id)
{
    if (id == 0 || id == std::numeric_limits<uint64_t>::max())
        throw std::invalid_argument("Component ID must be non-zero and leave space for the next ID");
    if (m_gameObject && m_gameObject->GetScene())
        m_gameObject->GetScene()->RekeyAuthoringComponent(m_componentId, id);
    AssetDependencyGraph::Instance().RekeyRuntimeDependencies(GetInstanceGuid(), std::to_string(id));
    UnregisterIfOwner();
    m_componentId = id;
    EnsureNextComponentID(id);
    if (!m_registry)
        m_registry = WorldStoreBundle::Active().components;
    m_registry->entries[m_componentId] = this;
    InvalidateGameObjectLifecycleCaches(m_gameObject);
}

void Component::ReserveRegistry(size_t n)
{
    GetInstanceRegistry().reserve(n);
}

Component *Component::FindByComponentId(uint64_t id)
{
    if (id == 0)
        return nullptr;
    auto &active = GetInstanceRegistry();
    if (const auto it = active.find(id); it != active.end())
        return it->second;

    // Owner-thread cross-world lookup preserves global document ID collision detection.
    if (SceneManager *manager = WorldStoreBundle::PublishedSceneManager(); manager && manager->IsOwnerThreadOrUnset()) {
        if (Component *found = manager->FindComponentAcrossWorlds(id))
            return found;
    }
    auto &fallback = WorldStoreBundle::Fallback().components->entries;
    if (&fallback != &active) {
        if (const auto it = fallback.find(id); it != fallback.end())
            return it->second;
    }
    return nullptr;
}

std::unordered_map<uint64_t, Component *> &Component::GetInstanceRegistry()
{
    return WorldStoreBundle::Active().components->entries;
}

Transform *Component::GetTransform() const
{
    if (m_gameObject) {
        return m_gameObject->GetTransform();
    }
    return nullptr;
}

nlohmann::json Component::SerializeDocument() const
{
    json j;
    j["type"] = GetTypeName();
    j["enabled"] = m_enabled;
    j["execution_order"] = m_executionOrder;
    j["component_id"] = m_componentId;
    if (m_prefabSourceId)
        j["prefab_source_id"] = m_prefabSourceId;
    if (m_prefabSourceId && !m_prefabSourceGuid.empty())
        j["prefab_source_guid"] = m_prefabSourceGuid;
    return j;
}

std::string Component::Serialize() const
{
    return SerializeDocument().dump(2);
}

bool Component::Deserialize(const std::string &jsonStr)
{
    try {
        return DeserializeDocument(json::parse(jsonStr));
    } catch (const std::exception &e) {
        INXLOG_ERROR("Component::Deserialize failed to parse JSON for '", GetTypeName(), "': ", e.what());
        return false;
    }
}

bool Component::DeserializeDocument(const nlohmann::json &j)
{
    try {
        using namespace component_document_validation;
        ValidateComponentDocument(j, GetTypeName(), {});
        const uint64_t prefabSourceId = j.value("prefab_source_id", uint64_t{0});
        const bool enabled = RequireBoolean(j, "enabled", GetTypeName());
        const int executionOrder = RequireInteger(j, "execution_order", GetTypeName());
        if (j.contains("component_id"))
            SetComponentID(j["component_id"].get<uint64_t>());
        SetPrefabSource(prefabSourceId, j.value("prefab_source_guid", std::string{}));
        m_enabled = enabled;
        m_executionOrder = executionOrder;
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("Component::Deserialize failed for '", GetTypeName(), "' (id=", m_componentId, "): ", e.what());
        return false;
    }
}

nlohmann::json Component::PrepareAuthoringDocument(const nlohmann::json &document) const
{
    auto candidate = document;
    candidate["component_id"] = m_componentId;
    if (m_prefabSourceId)
        candidate["prefab_source_id"] = m_prefabSourceId;
    else
        candidate.erase("prefab_source_id");
    if (m_prefabSourceId && !m_prefabSourceGuid.empty())
        candidate["prefab_source_guid"] = m_prefabSourceGuid;
    else
        candidate.erase("prefab_source_guid");
    return candidate;
}

bool Component::ApplyAuthoringDocument(const nlohmann::json &document)
{
    return DeserializeDocument(PrepareAuthoringDocument(document));
}

std::unique_ptr<Component> Component::Clone() const
{
    // Concrete components override this to copy type-specific state.
    auto clone = ComponentFactory::Create(GetTypeName());
    if (!clone)
        return nullptr;
    // Copy base-class fields (clone already has fresh componentId + instanceGuid)
    clone->m_enabled = m_enabled;
    clone->m_executionOrder = m_executionOrder;
    return clone;
}

} // namespace infernux
