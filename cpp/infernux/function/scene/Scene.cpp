#include "Scene.h"
#include "Collider.h"
#include "ComponentFactory.h"
#include "ComponentRecord.h"
#include "Light.h"
#include "MeshRenderer.h"
#include "PyComponentProxy.h"
#include "Ragdoll.h"
#include "Rigidbody.h"
#include "RuntimeWorld.h"
#include "SceneAssetSavePreparation.h"
#include "SceneManager.h"
#include "SceneRenderExtractor.h"
#include "SkeletonInstance.h"
#include "TransformECSStore.h"
#include "core/config/EngineConfig.h"
#include "core/threading/JobSystem.h"
#include "core/types/Guid.h"
#include "function/resources/AssetDependencyGraph.h"
#include "function/resources/AssetRegistry/AssetRegistry.h"
#include "function/resources/InxMaterial/InxMaterial.h"
#include "function/resources/InxMesh/SceneMeshArtifacts.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsShapeAuthoring.h"
#include "physics/PhysicsWorld.h"
#include "platform/filesystem/DocumentStore.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <core/log/InxLog.h>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <unordered_set>

using json = nlohmann::json;

namespace infernux
{

static std::atomic<uint64_t> s_nextSceneWorldId{1};

namespace
{
thread_local unsigned s_worldRetirementDepth = 0;

struct WorldRetirementScope
{
    WorldRetirementScope()
    {
        ++s_worldRetirementDepth;
    }
    ~WorldRetirementScope()
    {
        --s_worldRetirementDepth;
    }
};
} // namespace

void Scene::RequireNoWorldRetirement()
{
    if (s_worldRetirementDepth != 0)
        throw std::logic_error("Cannot tear down a scene or runtime from a world retirement callback");
}

class Scene::InstantiationScope
{
  public:
    explicit InstantiationScope(Scene &scene, size_t roots = 1)
        : m_scene(scene), m_pendingStart(scene.m_pendingPyComponents.size()),
          m_structureVersion(scene.m_structureVersion), m_nextObjectId(scene.m_nextDocumentObjectId),
          m_nextComponentId(scene.m_nextDocumentComponentId)
    {
        if (roots > 1)
            m_otherRoots.reserve(roots - 1);
    }
    ~InstantiationScope()
    {
        if (m_committed)
            return;
        if (m_gpuDomain)
            PhysicsWorld::Instance().DiscardInxPhyGpuTopologyCandidate(*m_gpuDomain);
        for (auto it = m_otherRoots.rbegin(); it != m_otherRoots.rend(); ++it)
            RemoveRoot(*it);
        RemoveRoot(m_firstRoot);
        m_scene.m_pendingPyComponents.resize(m_pendingStart);
        if (m_gpuDomain) {
            for (auto &saved : m_parentAuthors) {
                auto &registration = m_gpuDomain->bodyActors.at(saved.body);
                registration.nativeAuthor = std::move(saved.author);
                registration.stagedShapeRevision = saved.shapeRevision;
            }
            m_scene.m_structureVersion = m_structureVersion;
            m_scene.m_cameraCandidatesVersion = UINT64_MAX;
            m_scene.m_nextDocumentObjectId = m_nextObjectId;
            m_scene.m_nextDocumentComponentId = m_nextComponentId;
            m_gpuDomain->retainingSceneTopology = false;
            if (m_previousTopology) {
                m_gpuDomain->nativeTopology = std::move(m_previousTopology);
                m_gpuDomain->proposedSetup = std::move(m_previousSetup);
                m_gpuDomain->publishTopologyAfterFixed = true;
            }
        }
    }
    bool TryBeginGpuAdmission(const PreparedObjectGraphPhysics &prepared, const std::vector<GameObject *> &parents)
    {
        if (!prepared.preparesGpuActors)
            return false;
        auto &world = *m_scene.m_runtimeWorld;
        auto &domain = *world.physics;
        const auto &simulation = world.simulation;
        const bool publishingFixed = simulation.fixedPhase == RuntimeWorld::FixedPhase::Publication;
        const bool canPrepare =
            simulation.fixedPhase == RuntimeWorld::FixedPhase::Idle ||
            simulation.fixedPhase == RuntimeWorld::FixedPhase::PostStep || publishingFixed ||
            (simulation.fixedExecuting && simulation.fixedPhase == RuntimeWorld::FixedPhase::SceneScripts);
        // A sealed step and an enclosing scene replacement own their layouts.
        if (!canPrepare || domain.stepPending || domain.retainingSceneTopology)
            return false;

        auto &physics = PhysicsWorld::Instance();
        physics.FlushAuthoring(domain);
        std::unordered_set<uint32_t> capturedParents;
        for (auto *parent : parents) {
            const auto *body = PhysicsECSStore::FindAttachedRigidbody(parent);
            const auto bodyId = body ? body->GetBodyId() : UINT32_MAX;
            if (bodyId == UINT32_MAX || !capturedParents.insert(bodyId).second)
                continue;
            const auto &registration = domain.bodyActors.at(bodyId);
            m_parentAuthors.push_back({bodyId, registration.stagedShapeRevision, registration.nativeAuthor});
        }
        if (domain.publishTopologyAfterFixed) {
            m_previousTopology = std::exchange(domain.nativeTopology, std::nullopt);
            m_previousSetup = std::move(domain.proposedSetup);
        }
        physics.DiscardInxPhyGpuTopologyCandidate(domain);
        domain.retainingSceneTopology = true;
        m_gpuDomain = &domain;
        m_publishAfterFixed = publishingFixed;
        return true;
    }
    void PrepareGpuTopology()
    {
        if (!PhysicsWorld::Instance().PrepareRetainedSceneTopology(*m_gpuDomain, true))
            throw std::runtime_error("ObjectGraph GPU topology did not complete initialization");
    }
    void AcceptGpuTopology()
    {
        auto &domain = *m_gpuDomain;
        if (m_previousTopology)
            m_previousTopology->Withdraw(domain);
        if (m_publishAfterFixed)
            domain.publishTopologyAfterFixed = true;
        else
            PhysicsWorld::Instance().AcceptInxPhyGpuTopologyCandidate(domain);
        domain.retainingSceneTopology = false;
        m_gpuDomain = nullptr;
    }
    void AdmitGpuTopology()
    {
        PrepareGpuTopology();
        AcceptGpuTopology();
    }
    void Track(GameObject &root)
    {
        if (m_firstRoot.IsValid())
            m_otherRoots.push_back(root.GetHandle());
        else
            m_firstRoot = root.GetHandle();
    }
    void Commit()
    {
        m_committed = true;
    }

  private:
    void RemoveRoot(ObjectHandle handle)
    {
        auto *root = m_scene.ResolveGameObject(handle);
        if (!root)
            return;
        if (m_gpuDomain) {
            const auto removeIdentity = [&](auto &&self, const GameObject &object) -> void {
                m_scene.m_authoringIdentity.objects.erase(object.GetID());
                m_scene.m_authoringIdentity.components.erase(object.GetTransform()->GetComponentID());
                for (const auto &component : object.GetAllComponents())
                    m_scene.m_authoringIdentity.components.erase(component->GetComponentID());
                for (const auto &child : object.GetChildren())
                    self(self, *child);
            };
            removeIdentity(removeIdentity, *root);
        }
        m_scene.RemoveGameObject(root);
    }

    struct ParentAuthor
    {
        uint32_t body;
        uint64_t shapeRevision;
        std::shared_ptr<PhysicsActorAuthoring> author;
    };

    Scene &m_scene;
    size_t m_pendingStart;
    uint64_t m_structureVersion, m_nextObjectId, m_nextComponentId;
    ObjectHandle m_firstRoot;
    std::vector<ObjectHandle> m_otherRoots;
    PhysicsDomain *m_gpuDomain = nullptr;
    std::vector<ParentAuthor> m_parentAuthors;
    std::optional<PhysicsDomain::InxPhyGpuTopology> m_previousTopology;
    std::unique_ptr<physics::inxphygpu::InxPhyGpuSceneSetup> m_previousSetup;
    bool m_publishAfterFixed = false;
    bool m_committed = false;
};

uint64_t Scene::GenerateWorldId()
{
    return s_nextSceneWorldId.fetch_add(1, std::memory_order_relaxed);
}

bool Scene::IsPhysicsBackendWritable() const noexcept
{
    return !m_runtimeWorld ||
           (m_runtimeWorld == &SceneManager::Instance().AuthoringWorld() && !m_runtimeWorld->simulation.isPlaying);
}

void Scene::SetPhysicsBackend(PhysicsBackend backend)
{
    if (backend != PhysicsBackend::CPU && backend != PhysicsBackend::GPU)
        throw std::invalid_argument("Unknown scene physics backend");
    if (backend == m_physicsBackend)
        return;
    RequireWritableWorld();
    if (!IsPhysicsBackendWritable())
        throw std::logic_error("Cannot change the physics backend of a loaded runtime Scene");
    m_physicsBackend = backend;
}

namespace
{
constexpr size_t kDenseSceneObjectThreshold = 512;
constexpr size_t kParallelSceneRootThreshold = 256;

std::string DumpSceneDocument(const nlohmann::json &document, size_t objectCount)
{
    if (objectCount < kDenseSceneObjectThreshold)
        return document.dump(2);

    // Compact large in-memory snapshots. Authored files always keep one
    // property per line so ordinary version-control tools can merge edits.
    std::string output;
    output.reserve(objectCount * 1024 + 1024);
    output += "{\n";

    size_t fieldIndex = 0;
    for (const auto &[key, value] : document.items()) {
        output += "  ";
        output += nlohmann::json(key).dump();
        output += ": ";

        if (key == "objects" && value.is_array()) {
            output += "[\n";
            for (size_t objectIndex = 0; objectIndex < value.size(); ++objectIndex) {
                output += "    ";
                output += value[objectIndex].dump();
                if (objectIndex + 1 < value.size())
                    output += ',';
                output += '\n';
            }
            output += "  ]";
        } else {
            output += value.dump();
        }

        if (++fieldIndex < document.size())
            output += ',';
        output += '\n';
    }
    output += '}';
    return output;
}

/// Validate the header before SceneCommitToken moves the live world.
/// Full graph validation still happens inside DeserializeDocument.
bool ValidateSceneDocumentHeader(const nlohmann::json &document)
{
    if (!document.is_object()) {
        INXLOG_ERROR("Scene::Deserialize: expected an object document");
        return false;
    }
    if (!document.contains("name") || !document["name"].is_string() || !document.contains("isPlaying") ||
        !document["isPlaying"].is_boolean() || !document.contains("objects") || !document["objects"].is_array()) {
        INXLOG_ERROR("Scene::Deserialize: scene document is missing required fields");
        return false;
    }
    static const std::unordered_set<std::string> allowedSceneFields = {
        "name",
        "isPlaying",
        "objects",
        "mainCameraComponentId",
        "environment",
        "nextObjectId",
        "nextComponentId",
        "authoring_identity",
        "physics_backend",
    };
    for (const auto &[key, value] : document.items()) {
        (void)value;
        if (allowedSceneFields.find(key) == allowedSceneFields.end()) {
            INXLOG_ERROR("Scene::Deserialize: scene document contains unknown field: ", key);
            return false;
        }
    }
    for (const char *key : {"nextObjectId", "nextComponentId"}) {
        if (document.contains(key) && (!document[key].is_number_unsigned() || document[key].get<uint64_t>() == 0)) {
            INXLOG_ERROR("Scene::Deserialize: invalid allocation watermark: ", key);
            return false;
        }
    }
    if (document.contains("physics_backend") &&
        (!document["physics_backend"].is_string() ||
         (document["physics_backend"] != "cpu" && document["physics_backend"] != "gpu"))) {
        INXLOG_ERROR("Scene::Deserialize: physics_backend must be 'cpu' or 'gpu'");
        return false;
    }
    return true;
}

PhysicsBackend DocumentPhysicsBackend(const nlohmann::json &document)
{
    return document.value("physics_backend", std::string("cpu")) == "gpu" ? PhysicsBackend::GPU : PhysicsBackend::CPU;
}

bool HasCompatibleSceneBackend(const Scene &scene, PhysicsBackend backend, bool retainingWorld,
                               bool initialDocument = false)
{
    auto *world = scene.GetRuntimeWorld();
    if (!world)
        return true;
    if (world->scenes.persistent.get() == &scene)
        return true;
    if (world->scenes.active != &scene) {
        if (world->GetPhysicsBackend() != backend) {
            INXLOG_ERROR("Cannot add a Scene with a different physics backend to the same runtime world");
            return false;
        }
    } else if (!retainingWorld && (!initialDocument || world->scenes.loaded.size() != 1) &&
               world->GetPhysicsBackend() != backend) {
        INXLOG_ERROR("Changing a runtime world's physics backend requires a retained Scene replacement");
        return false;
    }
    return true;
}
} // namespace

struct SceneCommitToken::Impl
{
    using ComponentRegistryNode = std::unordered_map<uint64_t, Component *>::node_type;

    Scene *scene = nullptr;
    bool active = true;
    bool restoring = false;
    bool retainingGpuTopology = false;
    std::string name;
    PhysicsBackend physicsBackend = PhysicsBackend::CPU;
    PhysicsBackend admittedPhysicsBackend = PhysicsBackend::CPU;
    bool hasCommittedDocument = false;
    std::vector<std::unique_ptr<GameObject>> rootObjects;
    std::unordered_map<uint64_t, GameObject *> objectsById;
    SceneAuthoringIdentity authoringIdentity;
    std::vector<uint64_t> pendingDestroy;
    std::unordered_set<uint64_t> pendingDestroySet;
    std::vector<uint64_t> pendingStartComponentIds;
    std::unordered_set<uint64_t> pendingStartComponentIdSet;
    std::vector<Scene::PendingPyComponent> pendingPyComponents;
    std::vector<ComponentRegistryNode> componentRegistryNodes;
    std::vector<PhysicsECSStore::ActorHandle> residentActors;
    std::vector<PhysicsECSStore::ActorHandle> replacedAdditiveActors;
    Camera *mainCamera = nullptr;
    bool isLoaded = false;
    bool isPlaying = false;
    bool hasStarted = false;
    uint64_t structureVersion = 0;
    uint64_t nextDocumentObjectId = 1;
    uint64_t nextDocumentComponentId = 1;
    SceneEnvironmentSettings environment;
    std::unordered_map<uint64_t, uint64_t> objectIdRemap;
    std::unordered_map<uint64_t, uint64_t> componentIdRemap;
};

namespace
{
void RestoreSceneComponentRegistries(Scene &scene)
{
    auto &manager = SceneManager::Instance();
    manager.ClearComponentRegistries(&scene);
    for (GameObject *object : scene.GetAllObjects()) {
        if (!object || !object->IsActiveInHierarchy())
            continue;
        for (MeshRenderer *renderer : object->GetComponents<MeshRenderer>()) {
            if (renderer && renderer->IsEnabled())
                manager.RegisterMeshRenderer(renderer);
        }
        for (Light *light : object->GetComponents<Light>()) {
            if (light && light->IsEnabled())
                manager.RegisterLight(light);
        }
    }
}
} // namespace

SceneCommitToken::SceneCommitToken(Scene &scene, PhysicsBackend incomingBackend) : m_impl(std::make_unique<Impl>())
{
    auto *world = scene.GetRuntimeWorld();
    const WorldExecutionScope worldScope(world);
    if (scene.m_retainedCommit)
        throw std::logic_error("The Scene already has an unsettled retained-world commit");
    const bool retainGpu =
        world && world->simulation.isPlaying && world->physics->UsesGpu() && incomingBackend == PhysicsBackend::GPU;
    if (retainGpu && (world->physics->retainingSceneTopology || world->physics->stepPending ||
                      world->simulation.fixedExecuting || world->frame.phase != RuntimeWorld::FramePhase::Idle))
        throw std::logic_error("A retained GPU scene replacement requires an idle world boundary");
    // Commit pending body creation and broadphase membership before retaining
    // the old graph. SuspendSceneResidency must remove actual resident bodies,
    // not queued additions; no deferred creation may resurrect the old graph.
    SceneManager::Instance().FlushPendingBroadphase();

    Impl &state = *m_impl;
    state.scene = &scene;
    state.retainingGpuTopology = retainGpu;
    state.name = scene.m_name;
    state.physicsBackend = scene.m_physicsBackend;
    state.admittedPhysicsBackend =
        scene.m_runtimeWorld ? scene.m_runtimeWorld->GetPhysicsBackend() : scene.m_physicsBackend;
    state.hasCommittedDocument = scene.m_hasCommittedDocument;
    state.mainCamera = scene.m_mainCamera;
    state.isLoaded = scene.m_isLoaded;
    state.isPlaying = scene.m_isPlaying;
    state.hasStarted = scene.m_hasStarted;
    state.structureVersion = scene.m_structureVersion;
    state.nextDocumentObjectId = scene.m_nextDocumentObjectId;
    state.nextDocumentComponentId = scene.m_nextDocumentComponentId;
    state.environment = scene.m_environment;

    const std::vector<GameObject *> objects = scene.GetAllObjects();
    std::vector<Component *> components;
    components.reserve(objects.size() * 3);
    for (GameObject *object : objects) {
        components.push_back(object->GetTransform());
        for (const auto &ownedComponent : object->GetAllComponents()) {
            Component *component = ownedComponent.get();
            if (!component)
                continue;
            components.push_back(component);
        }
    }
    state.componentRegistryNodes.reserve(components.size());
    auto &registry = Component::GetInstanceRegistry();
    for (Component *component : components) {
        auto node = registry.extract(component->GetComponentID());
        if (node.empty() || node.mapped() != component)
            throw std::logic_error("retained Scene component is missing from the instance registry");
        state.componentRegistryNodes.push_back(std::move(node));
    }

    auto &physicsStore = PhysicsECSStore::Instance();
    physicsStore.ForEachAliveActor([&](PhysicsActorData &actor) {
        if (actor.owner->GetScene() == &scene && (!retainGpu || !actor.sceneSuspended))
            state.residentActors.push_back(physicsStore.FindActor(actor.owner));
        else if (scene.m_runtimeWorld && incomingBackend != state.admittedPhysicsBackend &&
                 scene.m_runtimeWorld->scenes.active == &scene && actor.runtimeWorld == scene.m_runtimeWorld &&
                 scene.m_runtimeWorld->scenes.loadedSet.count(actor.owner->GetScene()) != 0 && !actor.sceneSuspended)
            state.replacedAdditiveActors.push_back(physicsStore.FindActor(actor.owner));
    });
    for (const auto actor : state.residentActors) {
        if (retainGpu) {
            // Omit these actors from the proposal while keeping their accepted
            // bodies, joint routes and unconsumed commands for rollback.
            physicsStore.GetActor(actor).sceneSuspended = true;
        } else {
            physicsStore.SuspendActor(actor);
        }
    }
    for (const auto actor : state.replacedAdditiveActors)
        physicsStore.SuspendActor(actor);

    state.rootObjects = std::move(scene.m_rootObjects);
    state.objectsById = std::move(scene.m_objectsById);
    state.authoringIdentity = std::move(scene.m_authoringIdentity);
    state.pendingDestroy = std::move(scene.m_pendingDestroy);
    state.pendingDestroySet = std::move(scene.m_pendingDestroySet);
    state.pendingStartComponentIds = std::move(scene.m_pendingStartComponentIds);
    state.pendingStartComponentIdSet = std::move(scene.m_pendingStartComponentIdSet);
    state.pendingPyComponents = std::move(scene.m_pendingPyComponents);

    scene.m_mainCamera = nullptr;
    scene.m_cameraCandidatesVersion = UINT64_MAX;
    scene.m_hasStarted = false;
    scene.m_retainedCommit = this;
    if (retainGpu) {
        PhysicsWorld::Instance().DiscardInxPhyGpuTopologyCandidate(*world->physics);
        world->physics->retainingSceneTopology = true;
    }
}

SceneCommitToken::~SceneCommitToken()
{
    if (IsActive() && !Rollback())
        ReleaseRetainedWorld();
}

bool SceneCommitToken::IsActive() const noexcept
{
    return m_impl && m_impl->active && !m_impl->restoring;
}

const std::unordered_map<uint64_t, uint64_t> &SceneCommitToken::GetObjectIdRemap() const noexcept
{
    static const std::unordered_map<uint64_t, uint64_t> empty;
    return m_impl ? m_impl->objectIdRemap : empty;
}

const std::unordered_map<uint64_t, uint64_t> &SceneCommitToken::GetComponentIdRemap() const noexcept
{
    static const std::unordered_map<uint64_t, uint64_t> empty;
    return m_impl ? m_impl->componentIdRemap : empty;
}

bool SceneCommitToken::Rollback()
{
    if (!IsActive())
        return false;

    Impl &state = *m_impl;
    Scene &scene = *state.scene;
    const WorldExecutionScope worldScope(scene.GetRuntimeWorld());
    const WorldRetirementScope retirement;
    state.restoring = true;
    try {
        if (state.retainingGpuTopology)
            PhysicsWorld::Instance().DiscardInxPhyGpuTopologyCandidate(*scene.GetRuntimeWorld()->physics);
        SceneManager::Instance().ClearComponentRegistries(&scene);
        scene.RetireRootObjects();

        auto &registry = Component::GetInstanceRegistry();
        registry.reserve(registry.size() + state.componentRegistryNodes.size());
        for (auto &node : state.componentRegistryNodes) {
            const auto result = registry.insert(std::move(node));
            if (!result.inserted)
                throw std::logic_error("retained Scene component ID collided during rollback");
        }

        scene.m_name = std::move(state.name);
        scene.m_physicsBackend = state.physicsBackend;
        scene.m_hasCommittedDocument = state.hasCommittedDocument;
        scene.m_rootObjects = std::move(state.rootObjects);
        scene.m_objectsById = std::move(state.objectsById);
        scene.m_authoringIdentity = std::move(state.authoringIdentity);
        scene.m_pendingDestroy = std::move(state.pendingDestroy);
        scene.m_pendingDestroySet = std::move(state.pendingDestroySet);
        scene.m_pendingStartComponentIds = std::move(state.pendingStartComponentIds);
        scene.m_pendingStartComponentIdSet = std::move(state.pendingStartComponentIdSet);
        scene.m_pendingPyComponents = std::move(state.pendingPyComponents);
        scene.m_mainCamera = state.mainCamera;
        scene.m_isLoaded = state.isLoaded;
        scene.m_isPlaying = state.isPlaying;
        scene.m_hasStarted = state.hasStarted;
        scene.m_structureVersion = state.structureVersion;
        scene.m_cameraCandidatesVersion = UINT64_MAX;
        scene.m_nextDocumentObjectId = state.nextDocumentObjectId;
        scene.m_nextDocumentComponentId = state.nextDocumentComponentId;
        scene.m_environment = state.environment;
        for (auto &root : scene.m_rootObjects)
            root->SetScene(&scene);
        if (scene.m_runtimeWorld && scene.m_runtimeWorld->scenes.active == &scene)
            PhysicsWorld::Instance().ConfigureSceneBackend(*scene.m_runtimeWorld, state.admittedPhysicsBackend);
        RestoreSceneComponentRegistries(scene);
        auto &physicsStore = PhysicsECSStore::Instance();
        const auto restoreActor = [&](const auto actor) {
            if (!physicsStore.IsValid(actor))
                return;
            if (state.retainingGpuTopology) {
                physicsStore.GetActor(actor).sceneSuspended = false;
                return;
            }
            physicsStore.RestoreActor(actor);
            if (physicsStore.GetActor(actor).bodyId == UINT32_MAX)
                physicsStore.RefreshActor(actor);
        };
        for (const auto actor : state.residentActors)
            restoreActor(actor);
        for (const auto actor : state.replacedAdditiveActors)
            restoreActor(actor);
        SceneManager::Instance().FlushPendingBroadphase();
        if (state.retainingGpuTopology)
            scene.GetRuntimeWorld()->physics->retainingSceneTopology = false;
        scene.m_retainedCommit = nullptr;
        state.scene = nullptr;
        state.active = false;
        state.restoring = false;
        return true;
    } catch (const std::exception &error) {
        state.restoring = false;
        INXLOG_ERROR("Scene retained-world rollback failed: ", error.what());
        return false;
    }
}

bool SceneCommitToken::TryPreparePhysics()
{
    if (!IsActive())
        throw std::logic_error("Scene replacement lost its retained world");
    if (!m_impl->retainingGpuTopology)
        return true;
    auto *world = m_impl->scene->GetRuntimeWorld();
    const WorldExecutionScope scope(world);
    return PhysicsWorld::Instance().PrepareRetainedSceneTopology(*world->physics, false);
}

void SceneCommitToken::Finalize()
{
    if (!IsActive())
        return;
    // Scripts have restored component bindings; a material failure can still
    // cancel publication and leave the previous scene visible.
    SceneRenderExtractor::PrepareSceneMaterials(*m_impl->scene);
    if (m_impl->retainingGpuTopology) {
        auto *world = m_impl->scene->GetRuntimeWorld();
        const WorldExecutionScope scope(world);
        auto &physics = PhysicsWorld::Instance();
        if (!physics.PrepareRetainedSceneTopology(*world->physics, true))
            throw std::runtime_error("Scene replacement GPU topology did not complete initialization");
        physics.AcceptInxPhyGpuTopologyCandidate(*world->physics);
    }
    ReleaseRetainedWorld();
}

void SceneCommitToken::ReleaseRetainedWorld()
{
    const WorldExecutionScope worldScope(m_impl->scene->GetRuntimeWorld());
    const WorldRetirementScope retirement;
    Impl &state = *m_impl;
    // End ownership before callbacks. A surviving token is inert, including
    // when its original Scene is being unloaded or a callback reenters it.
    if (state.retainingGpuTopology)
        state.scene->GetRuntimeWorld()->physics->retainingSceneTopology = false;
    state.scene->m_retainedCommit = nullptr;
    state.scene = nullptr;
    state.active = false;
    for (auto &root : state.rootObjects)
        root->SetScene(nullptr);
    state.rootObjects.clear();
    state.objectsById.clear();
    state.componentRegistryNodes.clear();
}

std::shared_ptr<SceneCommitToken>
Scene::CommitDocumentRetainingCurrentWorld(const nlohmann::json &document, bool newInstanceIds,
                                           const SceneAuthoringIdentity *predecodedIdentity, bool prevalidatedSchema)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    // Reject bad headers before SceneCommitToken extracts the live world.
    // Otherwise a schema mismatch empties the scene, and a failed Rollback
    // Finalize() destroys the retained graph — save/load then crash.
    if (!ValidateSceneDocumentHeader(document))
        return nullptr;
    const auto backend = DocumentPhysicsBackend(document);
    if (!HasCompatibleSceneBackend(*this, backend, true))
        return nullptr;

    auto token = std::shared_ptr<SceneCommitToken>(new SceneCommitToken(*this, backend));
    if (DeserializeDocument(document, &token->m_impl->objectIdRemap, &token->m_impl->componentIdRemap, newInstanceIds,
                            predecodedIdentity, prevalidatedSchema))
        return token;
    if (!token->Rollback())
        INXLOG_ERROR("Scene candidate commit failed and retained world could not be restored");
    return nullptr;
}

Scene::~Scene()
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    const WorldRetirementScope retirement;
    m_retiringObjects = true;
    if (m_retainedCommit)
        m_retainedCommit->ReleaseRetainedWorld();
    RetireRootObjects();
}

void Scene::RequireWritableWorld() const
{
    if (m_retiringObjects)
        throw std::logic_error("Cannot add or replace objects while the Scene world is retiring");
}

void Scene::RetireRootObjects()
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    const WorldRetirementScope retirement;
    // Publish an empty traversal before callbacks run. vector::clear keeps
    // already deleted roots visible to OnDisable/OnDestroy scene queries.
    // ID lookup remains valid until each object's own cleanup has finished.
    m_retiringObjects = true;
    std::vector<std::unique_ptr<GameObject>> retiring;
    retiring.swap(m_rootObjects);
    m_mainCamera = nullptr;
    ++m_componentLifetimeVersion;
    ++m_structureVersion;
    m_lifecycleObjectCacheVersion = UINT64_MAX;
    m_updateObjects.clear();
    m_hasEditorUpdateReceivers = false;
    m_fixedUpdateObjects.clear();
    m_contactCallbackObjects.clear();
    m_lateUpdateObjects.clear();
    m_updateDispatchObjects.clear();
    m_lateDispatchObjects.clear();
    retiring.clear();
    m_objectsById.clear();
    m_pendingDestroy.clear();
    m_pendingDestroySet.clear();
    m_pendingStartComponentIds.clear();
    m_pendingStartComponentIdSet.clear();
    m_pendingPyComponents.clear();
    m_retiringObjects = false;
}

GameObject *Scene::CreateGameObject(const std::string &name)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    RequireWritableWorld();
    auto gameObject = std::make_unique<GameObject>(name);
    gameObject->m_scene = this;

    GameObject *ptr = gameObject.get();
    RegisterGameObject(ptr);
    m_rootObjects.push_back(std::move(gameObject));
    ++m_structureVersion;

    return ptr;
}

void Scene::ReserveCapacity(size_t count)
{
    m_rootObjects.reserve(m_rootObjects.size() + count);
    m_objectsById.reserve(m_objectsById.size() + count);
    m_authoringIdentity.objects.reserve(m_authoringIdentity.objects.size() + count);
    m_authoringIdentity.components.reserve(m_authoringIdentity.components.size() + count * 4u);
    // Each GO gets ~2-3 components that queue for Start()
    m_pendingStartComponentIds.reserve(m_pendingStartComponentIds.size() + count * 3);
}

void Scene::AddGameObject(std::unique_ptr<GameObject> gameObject)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    RequireWritableWorld();
    if (!gameObject)
        return;

    PhysicsECSStore::Instance().ValidateHierarchyWorld(gameObject.get(), m_runtimeWorld);
    gameObject->SetScene(this);
    RegisterObjectSubtree(gameObject.get());

    // If it has no parent, add to root objects
    if (gameObject->GetParent() == nullptr) {
        m_rootObjects.push_back(std::move(gameObject));
        ++m_structureVersion;
    }
}

void Scene::RemoveGameObject(GameObject *gameObject)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    RequireWritableWorld();
    if (!gameObject || gameObject->IsDestroying())
        return;

    // 1. Locate and Detach ownership
    std::unique_ptr<GameObject> ownedPtr;

    if (gameObject->GetParent()) {
        ownedPtr = gameObject->GetParent()->DetachChild(gameObject);
    } else {
        ownedPtr = DetachRootObject(gameObject);
    }
    ++m_structureVersion;

    // 2. ownedPtr goes out of scope -> deleted.
}

void Scene::DestroyGameObject(GameObject *gameObject)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    if (!gameObject || gameObject->IsDestroying())
        return;

    // Queue for removal at frame-end, not immediate
    const uint64_t id = gameObject->GetID();
    if (m_pendingDestroySet.insert(id).second) {
        m_pendingDestroy.push_back(id);

        // Unity-like behavior: once Destroy() is requested, object is treated as
        // inactive for this frame's remaining callbacks.  This triggers OnDisable
        // immediately for active components; OnDestroy still runs at frame-end.
        if (gameObject->IsActiveInHierarchy()) {
            gameObject->SetActive(false);
        }
    }
    ++m_structureVersion;
}

std::unique_ptr<GameObject> Scene::DetachRootObject(GameObject *gameObject)
{
    auto it = std::find_if(m_rootObjects.begin(), m_rootObjects.end(),
                           [gameObject](const std::unique_ptr<GameObject> &obj) { return obj.get() == gameObject; });

    if (it != m_rootObjects.end()) {
        std::unique_ptr<GameObject> ret = std::move(*it);
        m_rootObjects.erase(it);
        ++m_structureVersion;
        return ret;
    }
    return nullptr;
}

void Scene::AttachRootObject(std::unique_ptr<GameObject> gameObject)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    RequireWritableWorld();
    if (!gameObject)
        return;
    PhysicsECSStore::Instance().ValidateHierarchyWorld(gameObject.get(), m_runtimeWorld);
    gameObject->SetScene(this); // Ensure scene is set
    RegisterObjectSubtree(gameObject.get());
    m_rootObjects.push_back(std::move(gameObject));
    ++m_structureVersion;
}

bool Scene::TransferRootObjectTo(GameObject *gameObject, Scene &destination)
{
    return gameObject && !gameObject->GetParent() && TransferObjectTo(gameObject, destination, nullptr);
}

bool Scene::TransferObjectTo(GameObject *gameObject, Scene &destination, GameObject *destinationParent)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    destination.RequireWritableWorld();
    if (!gameObject || gameObject->GetScene() != this || &destination == this || IsPreview() || destination.IsPreview())
        return false;
    if (m_runtimeWorld && destination.m_runtimeWorld && m_runtimeWorld != destination.m_runtimeWorld)
        return false;
    PhysicsECSStore::Instance().ValidateHierarchyWorld(gameObject, destination.m_runtimeWorld);
    if (destinationParent &&
        (destinationParent->GetScene() != &destination || destination.IsPendingDestroy(destinationParent)))
        return false;
    for (GameObject *ancestor = gameObject; ancestor; ancestor = ancestor->GetParent())
        if (ancestor->IsDestroying())
            return false;
    for (GameObject *ancestor = destinationParent; ancestor; ancestor = ancestor->GetParent())
        if (ancestor->IsDestroying())
            return false;

    auto &sourceSiblings = gameObject->GetParent() ? gameObject->GetParent()->m_children : m_rootObjects;
    const auto sourceIt = std::find_if(sourceSiblings.begin(), sourceSiblings.end(),
                                       [gameObject](const auto &owned) { return owned.get() == gameObject; });
    if (sourceIt == sourceSiblings.end() || IsPendingDestroy(gameObject))
        return false;

    std::vector<GameObject *> objects;
    std::vector<Component *> components;
    std::vector<PyComponentProxy *> pythonComponents;
    std::unordered_set<uint64_t> componentIds;
    const auto collect = [&](const auto &self, GameObject *object) -> void {
        if (!object)
            return;
        objects.push_back(object);
        if (Transform *transform = object->GetTransform()) {
            componentIds.insert(transform->GetComponentID());
            components.push_back(transform);
        }
        for (const auto &owned : object->GetAllComponents()) {
            if (!owned)
                continue;
            componentIds.insert(owned->GetComponentID());
            components.push_back(owned.get());
            if (auto *proxy = dynamic_cast<PyComponentProxy *>(owned.get()))
                pythonComponents.push_back(proxy);
        }
        for (const auto &child : object->GetChildren())
            self(self, child.get());
    };
    collect(collect, gameObject);

    for (GameObject *object : objects) {
        if (object->IsDestroying() || IsPendingDestroy(object))
            return false;
        const auto collision = destination.m_objectsById.find(object->GetID());
        if (collision != destination.m_objectsById.end() && collision->second != object)
            return false;
    }

    // All ownership/identity rejection happens before retiring source state.
    auto &destinationSiblings = destinationParent ? destinationParent->m_children : destination.m_rootObjects;
    destinationSiblings.reserve(destinationSiblings.size() + 1);
    destination.m_objectsById.reserve(destination.m_objectsById.size() + objects.size());
    destination.m_pendingStartComponentIds.reserve(destination.m_pendingStartComponentIds.size() +
                                                   m_pendingStartComponentIds.size());
    destination.m_pendingStartComponentIdSet.reserve(destination.m_pendingStartComponentIdSet.size() +
                                                     m_pendingStartComponentIds.size());
    destination.CopySubtreeAuthoringIdentity(*gameObject, *this);

    std::vector<uint64_t> migratedStarts;
    migratedStarts.reserve(m_pendingStartComponentIds.size());
    const auto retainedStarts =
        std::remove_if(m_pendingStartComponentIds.begin(), m_pendingStartComponentIds.end(), [&](uint64_t id) {
            if (componentIds.find(id) == componentIds.end())
                return false;
            m_pendingStartComponentIdSet.erase(id);
            migratedStarts.push_back(id);
            return true;
        });
    m_pendingStartComponentIds.erase(retainedStarts, m_pendingStartComponentIds.end());

    Camera *migratedMainCamera = nullptr;
    if (m_mainCamera) {
        GameObject *owner = m_mainCamera->GetGameObject();
        if (owner && std::find(objects.begin(), objects.end(), owner) != objects.end()) {
            migratedMainCamera = m_mainCamera;
            m_mainCamera = nullptr;
        }
    }

    Ragdoll::MarkPhysicsMembership(gameObject);
    Ragdoll::MarkPhysicsMembership(gameObject->GetParent());
    Ragdoll::MarkPhysicsMembership(destinationParent);
    std::unique_ptr<GameObject> owned = std::move(*sourceIt);
    sourceSiblings.erase(sourceIt);
    if (Transform *tf = owned->GetTransform())
        tf->Store().SetParentLink(tf->GetECSHandle(), {});
    for (GameObject *object : objects)
        UnregisterGameObject(object->GetID());

    owned->m_parent = destinationParent;
    owned->SetScene(&destination);
    if (destinationParent) {
        Transform *childTf = owned->GetTransform();
        Transform *parentTf = destinationParent->GetTransform();
        if (childTf && parentTf && &childTf->Store() == &parentTf->Store())
            childTf->Store().SetParentLink(childTf->GetECSHandle(), parentTf->GetECSHandle());
    }
    destination.RegisterObjectSubtree(owned.get());
    destinationSiblings.push_back(std::move(owned));
    if (!destination.m_mainCamera && migratedMainCamera)
        destination.m_mainCamera = migratedMainCamera;
    for (uint64_t id : migratedStarts) {
        if (destination.m_pendingStartComponentIdSet.insert(id).second)
            destination.m_pendingStartComponentIds.push_back(id);
    }

    ++m_structureVersion;
    ++destination.m_structureVersion;

    PhysicsECSStore::Instance().RefreshHierarchy(gameObject);
    Ragdoll::MarkPhysicsMembership(gameObject);
    Ragdoll::MarkPhysicsMembership(gameObject->GetParent());

    // Component and GameObject handles include the owning Scene world ID.
    // Rebind the existing Python object to the same native proxy so the move
    // does not turn an otherwise-live script component into a stale wrapper.
    PyComponentProxy::RebindBuiltinComponentMirrors(components);
    for (PyComponentProxy *proxy : pythonComponents)
        proxy->RebindPythonMirror();
    return true;
}

void Scene::SetRootObjectSiblingIndex(GameObject *gameObject, int newIndex)
{
    int currentIndex = -1;
    for (size_t i = 0; i < m_rootObjects.size(); ++i) {
        if (m_rootObjects[i].get() == gameObject) {
            currentIndex = static_cast<int>(i);
            break;
        }
    }
    if (currentIndex < 0)
        return;
    newIndex = std::max(0, std::min(newIndex, static_cast<int>(m_rootObjects.size()) - 1));
    if (currentIndex == newIndex)
        return;
    auto ptr = std::move(m_rootObjects[currentIndex]);
    m_rootObjects.erase(m_rootObjects.begin() + currentIndex);
    m_rootObjects.insert(m_rootObjects.begin() + newIndex, std::move(ptr));
    ++m_structureVersion;
}

void Scene::UnregisterGameObject(uint64_t id)
{
    const auto entry = m_objectsById.find(id);
    if (entry != m_objectsById.end()) {
        m_nextDocumentObjectId = std::max(m_nextDocumentObjectId, id + 1);
        GameObject *object = entry->second;
        m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, object->GetTransform()->GetComponentID() + 1);
        for (const auto &component : object->GetAllComponents())
            m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, component->GetComponentID() + 1);
        ++m_componentLifetimeVersion;
    }
    m_objectsById.erase(id);
}

void Scene::RegisterGameObject(GameObject *gameObject)
{
    RequireWritableWorld();
    if (!gameObject)
        return;
    m_objectsById[gameObject->GetID()] = gameObject;
    if (m_authoringIdentity.objects.find(gameObject->GetID()) == m_authoringIdentity.objects.end())
        m_authoringIdentity.objects.emplace(gameObject->GetID(), GenerateGuid());
    m_nextDocumentObjectId = std::max(m_nextDocumentObjectId, gameObject->GetID() + 1);
    RegisterAuthoringComponent(gameObject->GetTransform()->GetComponentID());
    for (const auto &component : gameObject->GetAllComponents())
        RegisterAuthoringComponent(component->GetComponentID());
}

void Scene::RegisterAuthoringComponent(uint64_t componentId)
{
    if (m_authoringIdentity.components.find(componentId) == m_authoringIdentity.components.end())
        m_authoringIdentity.components.emplace(componentId, GenerateGuid());
    m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, componentId + 1);
}

void Scene::RekeyAuthoringComponent(uint64_t previousId, uint64_t componentId)
{
    if (previousId == componentId)
        return;
    const auto previous = m_authoringIdentity.components.find(previousId);
    // A prepared component receives its ID before it is attached/published.
    if (previous == m_authoringIdentity.components.end())
        return;
    if (Component::FindByComponentId(componentId))
        throw std::invalid_argument("Component ID is already assigned to a live component");
    // Deleted identities remain reserved for Undo and missing references.
    // Explicitly restoring such an ID restores its existing author GUID.
    m_authoringIdentity.components.try_emplace(componentId, previous->second);
    m_authoringIdentity.components.erase(previousId);
    if (m_pendingStartComponentIdSet.erase(previousId)) {
        m_pendingStartComponentIdSet.insert(componentId);
        for (auto &pendingId : m_pendingStartComponentIds)
            if (pendingId == previousId)
                pendingId = componentId;
    }
    m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, componentId + 1);
    ++m_structureVersion;
}

void Scene::CopySubtreeAuthoringIdentity(const GameObject &object, const Scene &source)
{
    SceneAuthoringIdentity incoming;
    const auto collect = [&](const auto &self, const GameObject &member) -> void {
        incoming.objects.emplace(member.GetID(), source.m_authoringIdentity.objects.at(member.GetID()));
        const auto addComponent = [&](uint64_t id) {
            incoming.components.emplace(id, source.m_authoringIdentity.components.at(id));
        };
        addComponent(member.GetTransform()->GetComponentID());
        for (const auto &component : member.GetAllComponents())
            addComponent(component->GetComponentID());
        for (const auto &child : member.GetChildren())
            self(self, *child);
    };
    collect(collect, object);
    const auto validate = [](const auto &destination, const auto &values) {
        std::unordered_map<std::string, uint64_t> incomingGuids;
        incomingGuids.reserve(values.size());
        for (const auto &[id, guid] : values) {
            if (!incomingGuids.emplace(guid, id).second)
                throw std::logic_error("Scene move source aliases author identities");
            const auto existing = destination.find(id);
            if (existing != destination.end() && existing->second != guid)
                throw std::invalid_argument("Scene move would replace a reserved runtime identity");
        }
        for (const auto &[id, guid] : destination) {
            const auto incoming = incomingGuids.find(guid);
            if (incoming != incomingGuids.end() && incoming->second != id)
                throw std::invalid_argument("Scene move would duplicate an author identity in the destination");
        }
    };
    // Preflight the entire subtree before changing either hierarchy or table.
    validate(m_authoringIdentity.objects, incoming.objects);
    validate(m_authoringIdentity.components, incoming.components);
    m_authoringIdentity.objects.insert(incoming.objects.begin(), incoming.objects.end());
    m_authoringIdentity.components.insert(incoming.components.begin(), incoming.components.end());
}

std::vector<GameObject *> Scene::GetAllObjects() const
{
    std::vector<GameObject *> result;
    result.reserve(m_objectsById.size());

    for (const auto &root : m_rootObjects) {
        CollectAllObjects(root.get(), result);
    }

    return result;
}

std::vector<GameObject *> Scene::GetRootsContainingPrefabInstances() const
{
    std::vector<GameObject *> result;
    const auto hasPrefab = [](const auto &self, const GameObject *object) -> bool {
        if (!object)
            return false;
        if (object->IsPrefabRoot() && !object->GetPrefabGuid().empty())
            return true;
        for (const auto &child : object->GetChildren()) {
            if (self(self, child.get()))
                return true;
        }
        return false;
    };
    for (const auto &root : m_rootObjects) {
        if (root && !IsPendingDestroy(root.get()) && hasPrefab(hasPrefab, root.get()))
            result.push_back(root.get());
    }
    return result;
}

std::vector<GameObject *> Scene::GetPyComponentObjects() const
{
    auto *mutableSelf = const_cast<Scene *>(this);
    mutableSelf->RebuildRuntimeLifecycleObjectCaches();
    std::vector<GameObject *> result;
    result.reserve(m_pyProxyObjects.size());
    for (const ObjectHandle &handle : m_pyProxyObjects) {
        if (GameObject *object = ResolveGameObject(handle); object && object->m_hasPyProxy && !IsPendingDestroy(object))
            result.push_back(object);
    }
    return result;
}

std::vector<std::string> Scene::GetModelInstanceGuids() const
{
    std::unordered_set<std::string> guids;
    const auto collect = [&](const auto &self, const GameObject *object) -> void {
        if (!object || IsPendingDestroy(object))
            return;
        if (!object->GetModelSourceGuid().empty() && object->GetModelSourcePath().empty())
            guids.insert(object->GetModelSourceGuid());
        for (const auto &component : object->GetAllComponents()) {
            const auto *renderer = dynamic_cast<const MeshRenderer *>(component.get());
            if (renderer && !renderer->GetModelNodePath().empty() && !renderer->GetMeshAssetGuid().empty())
                guids.insert(renderer->GetMeshAssetGuid());
        }
        for (const auto &child : object->GetChildren())
            self(self, child.get());
    };
    for (const auto &root : m_rootObjects)
        collect(collect, root.get());
    std::vector<std::string> sorted(guids.begin(), guids.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

std::vector<GameObject *> Scene::GetModelInstanceRoots(const std::string &guid) const
{
    std::vector<GameObject *> result;
    if (guid.empty())
        return result;
    const auto collect = [&](const auto &self, GameObject *object) -> void {
        if (!object || IsPendingDestroy(object))
            return;
        if (object->GetModelSourceGuid() == guid && object->GetModelSourcePath().empty())
            result.push_back(object);
        for (const auto &child : object->GetChildren())
            self(self, child.get());
    };
    for (const auto &root : m_rootObjects)
        collect(collect, root.get());
    return result;
}

void Scene::CollectAllObjects(GameObject *obj, std::vector<GameObject *> &result) const
{
    if (!obj)
        return;

    result.push_back(obj);

    for (const auto &child : obj->GetChildren()) {
        CollectAllObjects(child.get(), result);
    }
}

GameObject *Scene::Find(const std::string &name) const
{
    const GameObject *rootAnchor = m_rootObjects.empty() ? nullptr : m_rootObjects.front().get();
    if (m_firstObjectByNameStructureVersion != m_structureVersion ||
        m_firstObjectByNameRevision != m_objectNameRevision || m_firstObjectByNameRootAnchor != rootAnchor ||
        m_firstObjectByNameRootCount != m_rootObjects.size()) {
        m_firstObjectByName.clear();
        m_firstObjectByName.reserve(m_objectsById.size());
        const auto populate = [&](const auto &self, GameObject *obj) -> void {
            if (!obj)
                return;
            m_firstObjectByName.try_emplace(obj->GetName(), obj);
            for (const auto &child : obj->GetChildren())
                self(self, child.get());
        };
        for (const auto &root : m_rootObjects)
            populate(populate, root.get());
        m_firstObjectByNameStructureVersion = m_structureVersion;
        m_firstObjectByNameRevision = m_objectNameRevision;
        m_firstObjectByNameRootAnchor = rootAnchor;
        m_firstObjectByNameRootCount = m_rootObjects.size();
    }
    const auto it = m_firstObjectByName.find(name);
    return it != m_firstObjectByName.end() ? it->second : nullptr;
}

std::vector<GameObject *> Scene::FindAll(const std::string &name) const
{
    std::vector<GameObject *> result;
    std::vector<GameObject *> allObjects = GetAllObjects();

    for (GameObject *obj : allObjects) {
        if (obj->GetName() == name) {
            result.push_back(obj);
        }
    }

    return result;
}

GameObject *Scene::FindByID(uint64_t id) const
{
    auto it = m_objectsById.find(id);
    if (it != m_objectsById.end()) {
        return it->second;
    }
    return nullptr;
}

GameObject *Scene::ResolveGameObject(const ObjectHandle &handle) const
{
    if (!handle.IsValid() || handle.worldId != m_worldId)
        return nullptr;

    GameObject *object = FindByID(handle.id);
    if (!object || object->GetLifetimeGeneration() != handle.generation)
        return nullptr;
    return object;
}

Component *Scene::ResolveComponent(const ObjectHandle &handle) const
{
    if (!handle.IsValid() || handle.worldId != m_worldId)
        return nullptr;

    Component *component = FindComponentByID(handle.id);
    if (!component || component->GetLifetimeGeneration() != handle.generation)
        return nullptr;
    GameObject *owner = component->GetGameObject();
    if (!owner || owner->GetScene() != this)
        return nullptr;
    return component;
}

GameObject *Scene::FindWithTag(const std::string &tag) const
{
    for (const auto &[id, obj] : m_objectsById) {
        if (obj && obj->GetTag() == tag) {
            return obj;
        }
    }
    return nullptr;
}

std::vector<GameObject *> Scene::FindGameObjectsWithTag(const std::string &tag) const
{
    std::vector<GameObject *> result;
    for (const auto &[id, obj] : m_objectsById) {
        if (obj && obj->GetTag() == tag) {
            result.push_back(obj);
        }
    }
    return result;
}

std::vector<GameObject *> Scene::FindGameObjectsInLayer(int layer) const
{
    std::vector<GameObject *> result;
    for (const auto &[id, obj] : m_objectsById) {
        if (obj && obj->GetLayer() == layer) {
            result.push_back(obj);
        }
    }
    return result;
}

void Scene::Start()
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    const auto interrupted = [&] {
        if (SceneManager::Instance().GetSimulationState() == admittedState)
            return false;
        if (SceneManager::Instance().GetSimulationEpoch() == std::get<0>(admittedState) &&
            std::get<3>(SceneManager::Instance().GetSimulationState()) == std::get<3>(admittedState))
            for (const auto &root : m_rootObjects)
                QueueStartObject(root.get());
        return true;
    };
    m_isLoaded = true;
    m_hasStarted = true;

    PyComponentProxy::PythonLifecyclePhaseScope pythonPhase;

    std::vector<ObjectHandle> roots;
    roots.reserve(m_rootObjects.size());
    for (const auto &root : m_rootObjects)
        roots.push_back(root->GetHandle());
    for (ObjectHandle root : roots) {
        if (interrupted())
            return;
        AwakeObject(ResolveGameObject(root));
    }
    // Components added by Awake already receive Awake on attachment; include
    // newly published roots in Start without skipping survivors after removal.
    if (interrupted())
        return;
    roots.clear();
    for (const auto &root : m_rootObjects)
        roots.push_back(root->GetHandle());
    for (ObjectHandle root : roots) {
        if (interrupted())
            return;
        StartObject(ResolveGameObject(root));
    }
    interrupted();
}

void Scene::AwakeObject(GameObject *obj)
{
    AwakePreparedObject(obj, nullptr);
}

void Scene::AwakePreparedObject(GameObject *obj, PreparedObjectGraphPhysics *prepared)
{
    if (auto *root = BindPreparedHierarchy(obj, prepared))
        DispatchInitialLifecycle(root, false);
}

GameObject *Scene::BindPreparedHierarchy(GameObject *obj, PreparedObjectGraphPhysics *prepared)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    // World creation publishes lifecycle only after every Scene and reference exists.
    if (m_runtimeWorld && SceneManager::Instance().IsPreparingRuntimeWorld(*m_runtimeWorld))
        return nullptr;
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    const auto claimAllocation = [&](GameObject *object) {
        if (auto allocation = prepared->allocations.extract(object)) {
            auto &store = *m_runtimeWorld->stores.physics;
            auto &actor = store.GetActor(store.FindActor(object));
            if (actor.bodyId == UINT32_MAX && !actor.reservedCpuCreation)
                actor.reservedCpuCreation = std::move(allocation.mapped());
        }
    };
    const auto root = obj ? obj->GetHandle() : ObjectHandle{};
    if (obj && !obj->m_hasPyProxy && obj->GetChildCount() == 0 && (!prepared || prepared->allocations.empty()) &&
        !IsPendingDestroy(obj)) {
        const auto &ordered = obj->GetComponentsInExecutionOrderCached();
        for (Component *component : ordered) {
            if (SceneManager::Instance().GetSimulationState() != admittedState)
                return nullptr;
            if (component && !component->IsDestroyed() && !component->IsBeingDestroyed())
                component->OnHierarchyPublished();
        }
        if (SceneManager::Instance().GetSimulationState() != admittedState)
            return nullptr;
        obj = ResolveGameObject(root);
        return (!obj || IsPendingDestroy(obj)) ? nullptr : obj;
    }
    const auto publish = [&](const auto &self, GameObject *object) -> void {
        if (SceneManager::Instance().GetSimulationState() != admittedState)
            return;
        if (!object || IsPendingDestroy(object))
            return;
        const auto owner = object->GetHandle();
        const auto components = object->GetComponentDispatchSnapshot();
        for (auto handle : *components) {
            if (SceneManager::Instance().GetSimulationState() != admittedState)
                return;
            if (auto *component = ResolveComponent(handle))
                component->OnHierarchyPublished();
        }
        if (SceneManager::Instance().GetSimulationState() != admittedState)
            return;
        object = ResolveGameObject(owner);
        if (!object)
            return;
        if (prepared && !prepared->allocations.empty())
            claimAllocation(object);
        std::vector<ObjectHandle> children;
        for (const auto &child : object->GetChildren())
            children.push_back(child->GetHandle());
        for (auto handle : children) {
            if (SceneManager::Instance().GetSimulationState() != admittedState)
                return;
            self(self, ResolveGameObject(handle));
        }
    };
    publish(publish, obj);
    if (SceneManager::Instance().GetSimulationState() != admittedState)
        return nullptr;
    obj = ResolveGameObject(root);
    if (!obj || IsPendingDestroy(obj))
        return nullptr;
    if (prepared && !prepared->allocations.empty()) {
        if (auto *body = PhysicsECSStore::FindAttachedRigidbody(obj->GetParent()))
            claimAllocation(body->GetGameObject());
    }
    return obj;
}

void Scene::StartObject(GameObject *obj)
{
    DispatchInitialLifecycle(obj, true);
}

void Scene::DispatchInitialLifecycle(GameObject *obj, bool start)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (!obj || !obj->IsActiveInHierarchy())
        return;
    const ObjectHandle owner = obj->GetHandle();
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    const auto components = obj->GetComponentDispatchSnapshot();
    for (ObjectHandle handle : *components) {
        if (SceneManager::Instance().GetSimulationState() != admittedState)
            return;
        if (!ResolveGameObject(owner))
            return;
        Component *component = ResolveComponent(handle);
        if (!component)
            continue;
        if (start) {
            if (component->IsEnabled())
                component->CallStart();
        } else {
            component->CallAwake();
        }
    }
    if (SceneManager::Instance().GetSimulationState() != admittedState)
        return;
    obj = ResolveGameObject(owner);
    if (!obj)
        return;
    std::vector<ObjectHandle> children;
    for (const auto &child : obj->GetChildren())
        children.push_back(child->GetHandle());
    for (ObjectHandle handle : children)
        if (SceneManager::Instance().GetSimulationState() == admittedState)
            DispatchInitialLifecycle(ResolveGameObject(handle), start);
}

void Scene::Update(float deltaTime)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (!m_isPlaying)
        return;
    auto &manager = SceneManager::Instance();
    const auto admittedState = manager.GetSimulationState();
    TransformECSStore::Instance().SyncSceneWorldMatrices(this);
    PyComponentProxy::PythonLifecyclePhaseScope pythonPhase;
    ProcessPendingStarts();
    if (manager.GetSimulationState() != admittedState)
        return;
    RebuildRuntimeLifecycleObjectCaches();
    const auto frame = std::pair{manager.GetSimulationEpoch(), manager.GetFrameTime().frameCount};
    if (manager.CurrentWorld().frame.phase == RuntimeWorld::FramePhase::Idle || frame != m_updateDispatchFrame) {
        m_updateDispatchFrame = frame;
        m_updateDispatchObjects = m_updateObjects;
        m_updateDispatchCursor = 0;
    }
    while (m_updateDispatchCursor < m_updateDispatchObjects.size()) {
        if (!m_isPlaying || manager.GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        GameObject *object = ResolveGameObject(m_updateDispatchObjects[m_updateDispatchCursor]);
        if (object && object->IsActiveInHierarchy() && !IsPendingDestroy(object))
            object->Update(deltaTime);
        if (manager.GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        ++m_updateDispatchCursor;
    }
}

void Scene::FixedUpdate(float fixedDeltaTime)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (!m_isPlaying)
        return;
    const auto admittedState = SceneManager::Instance().GetSimulationState();

    TransformECSStore::Instance().SyncSceneWorldMatrices(this);

    PyComponentProxy::PythonLifecyclePhaseScope pythonPhase;

    RebuildRuntimeLifecycleObjectCaches();
    auto &manager = SceneManager::Instance();
    const auto step = std::pair{manager.GetSimulationEpoch(), manager.GetFixedStepIndex()};
    if (manager.CurrentWorld().frame.phase == RuntimeWorld::FramePhase::Idle || step != m_fixedDispatchStep) {
        m_fixedDispatchStep = step;
        m_fixedDispatchObjects = m_fixedUpdateObjects;
        m_fixedDispatchCursor = 0;
    }
    while (m_fixedDispatchCursor < m_fixedDispatchObjects.size()) {
        if (!m_isPlaying || SceneManager::Instance().GetSimulationState() != admittedState ||
            !manager.CanContinueRuntimeFrame())
            return;
        GameObject *object = ResolveGameObject(m_fixedDispatchObjects[m_fixedDispatchCursor]);
        if (object && object->IsActiveInHierarchy() && !IsPendingDestroy(object))
            object->FixedUpdate(fixedDeltaTime);
        if (SceneManager::Instance().GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        ++m_fixedDispatchCursor;
    }
}

void Scene::EditorUpdateObject(GameObject *obj, float dt)
{
    // Retain the original live traversal when callbacks change the hierarchy
    // or receiver set. A stale summary must never hide a newly added receiver.
    if (obj && m_lifecycleObjectCacheVersion == m_structureVersion && !obj->m_hasEditorUpdateSubtreeReceivers)
        return;
    if (!obj || !obj->IsActiveInHierarchy() || IsPendingDestroy(obj))
        return;
    const ObjectHandle owner = obj->GetHandle();
    obj->EditorUpdate(dt);
    obj = ResolveGameObject(owner);
    if (!obj)
        return;
    std::vector<ObjectHandle> children;
    for (const auto &child : obj->GetChildren())
        children.push_back(child->GetHandle());
    for (ObjectHandle handle : children)
        EditorUpdateObject(ResolveGameObject(handle), dt);
}

void Scene::CollectRuntimeLifecycleObjects(GameObject *obj)
{
    if (!obj)
        return;

    const auto &components = obj->GetAllComponents();
    bool wantsUpdate = obj->m_hasUpdateReceivers;
    bool wantsFixed = obj->m_hasFixedUpdateReceivers;
    bool wantsLate = obj->m_hasLateUpdateReceivers;
    if (m_runtimeLifecycleSchedulerEnabled && obj->m_hasPyProxy) {
        wantsUpdate = false;
        wantsFixed = false;
        wantsLate = false;
        for (const auto &component : components) {
            if (!component || component->UsesRuntimeLifecycleScheduler())
                continue;
            wantsUpdate = wantsUpdate || component->WantsRuntimeUpdate();
            wantsFixed = wantsFixed || component->WantsRuntimeFixedUpdate();
            wantsLate = wantsLate || component->WantsRuntimeLateUpdate();
        }
    }
    if (obj->m_hasPyProxy)
        m_pyProxyObjects.push_back(obj->GetHandle());
    if (wantsUpdate)
        m_updateObjects.push_back(obj->GetHandle());
    obj->m_hasEditorUpdateSubtreeReceivers = obj->m_hasEditorUpdateReceivers;
    if (wantsFixed)
        m_fixedUpdateObjects.push_back(obj->GetHandle());
    if (wantsLate)
        m_lateUpdateObjects.push_back(obj->GetHandle());
    if (std::any_of(components.begin(), components.end(), [](const auto &component) {
            return component && PhysicsContactPublication::ReceiverMask(*component);
        }))
        m_contactCallbackObjects.push_back(obj->GetHandle());

    const auto &children = obj->GetChildren();
    for (const auto &child : children) {
        CollectRuntimeLifecycleObjects(child.get());
        if (child && child->m_hasEditorUpdateSubtreeReceivers)
            obj->m_hasEditorUpdateSubtreeReceivers = true;
    }
}

void Scene::RebuildRuntimeLifecycleObjectCaches()
{
    if (m_lifecycleObjectCacheVersion == m_structureVersion)
        return;

    m_updateObjects.clear();
    m_hasEditorUpdateReceivers = false;
    m_fixedUpdateObjects.clear();
    m_lateUpdateObjects.clear();
    m_contactCallbackObjects.clear();
    m_pyProxyObjects.clear();
    for (const auto &root : m_rootObjects) {
        CollectRuntimeLifecycleObjects(root.get());
        if (root && root->m_hasEditorUpdateSubtreeReceivers)
            m_hasEditorUpdateReceivers = true;
    }
    m_lifecycleObjectCacheVersion = m_structureVersion;
}

const std::vector<ObjectHandle> &Scene::GetContactCallbackObjects()
{
    RebuildRuntimeLifecycleObjectCaches();
    return m_contactCallbackObjects;
}

const std::vector<ObjectHandle> &Scene::GetFixedUpdateObjects()
{
    RebuildRuntimeLifecycleObjectCaches();
    return m_fixedUpdateObjects;
}

void Scene::LateUpdate(float deltaTime)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (!m_isPlaying)
        return;
    auto &manager = SceneManager::Instance();
    const auto admittedState = manager.GetSimulationState();
    TransformECSStore::Instance().SyncSceneWorldMatrices(this);
    PyComponentProxy::PythonLifecyclePhaseScope pythonPhase;
    RebuildRuntimeLifecycleObjectCaches();
    const auto frame = std::pair{manager.GetSimulationEpoch(), manager.GetFrameTime().frameCount};
    if (manager.CurrentWorld().frame.phase == RuntimeWorld::FramePhase::Idle || frame != m_lateDispatchFrame) {
        m_lateDispatchFrame = frame;
        m_lateDispatchObjects = m_lateUpdateObjects;
        m_lateDispatchCursor = 0;
    }
    while (m_lateDispatchCursor < m_lateDispatchObjects.size()) {
        if (!m_isPlaying || manager.GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        GameObject *object = ResolveGameObject(m_lateDispatchObjects[m_lateDispatchCursor]);
        if (object && object->IsActiveInHierarchy() && !IsPendingDestroy(object))
            object->LateUpdate(deltaTime);
        if (manager.GetSimulationState() != admittedState || !manager.CanContinueRuntimeFrame())
            return;
        ++m_lateDispatchCursor;
    }
}

void Scene::EditorUpdate(float deltaTime)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (m_isPlaying)
        return;

    TransformECSStore::Instance().SyncSceneWorldMatrices(this);

    PyComponentProxy::PythonLifecyclePhaseScope pythonPhase;

    RebuildRuntimeLifecycleObjectCaches();
    if (!m_hasEditorUpdateReceivers)
        return;

    const size_t rootCount = m_rootObjects.size();
    for (size_t i = 0; i < rootCount && i < m_rootObjects.size(); ++i) {
        EditorUpdateObject(m_rootObjects[i].get(), deltaTime);
    }
}

// ============================================================================
// Shared document → GameObject builder (scene restore and subtree instantiation).
// ============================================================================

// Internal overload operating directly on a parsed json value.
std::unique_ptr<GameObject> Scene::BuildGameObjectFromJsonImpl(const json &objJson, bool preserveIds,
                                                               ComponentPrototypeCache *prototypeCache)
{
    const WorldExecutionScope worldScope(
        m_runtimeWorld ? m_runtimeWorld : (m_isPreview ? &SceneManager::Instance().AuthoringWorld() : nullptr));
    const size_t pendingPyStart = m_pendingPyComponents.size();
    const auto fail = [&]() -> std::unique_ptr<GameObject> {
        m_pendingPyComponents.resize(pendingPyStart);
        return nullptr;
    };

    if (!objJson.is_object()) {
        INXLOG_ERROR("Scene object must be an object document");
        return fail();
    }

    static const std::unordered_set<std::string> allowedObjectFields = {
        "name",      "id",          "active",      "is_static",        "tag",
        "layer",     "prefab_guid", "prefab_root", "prefab_source_id", "prefab_source",
        "transform", "components",  "children",    "model_source",
    };
    for (const auto &[key, value] : objJson.items()) {
        (void)value;
        if (allowedObjectFields.find(key) == allowedObjectFields.end()) {
            INXLOG_ERROR("Scene object contains unknown field '", key, "'");
            return fail();
        }
    }
    if (!objJson.contains("name") || !objJson["name"].is_string() || !objJson.contains("active") ||
        !objJson["active"].is_boolean() || !objJson.contains("is_static") || !objJson["is_static"].is_boolean() ||
        !objJson.contains("tag") || !objJson["tag"].is_string() || !objJson.contains("layer") ||
        !objJson["layer"].is_number_integer() || !objJson.contains("components") || !objJson["components"].is_array()) {
        INXLOG_ERROR("Scene object is missing required typed fields");
        return fail();
    }
    if (preserveIds &&
        (!objJson.contains("id") || !objJson["id"].is_number_unsigned() || objJson["id"].get<uint64_t>() == 0)) {
        INXLOG_ERROR("Scene object must contain a non-zero unsigned id");
        return fail();
    }
    if (objJson.contains("id") && (!objJson["id"].is_number_unsigned() || objJson["id"].get<uint64_t>() == 0)) {
        INXLOG_ERROR("Scene object id must be a non-zero unsigned integer");
        return fail();
    }
    const int layer = objJson["layer"].get<int>();
    if (layer < 0 || layer >= 32) {
        INXLOG_ERROR("Scene object layer must be in [0, 31]");
        return fail();
    }
    if (objJson.contains("prefab_guid") && !objJson["prefab_guid"].is_string()) {
        INXLOG_ERROR("Scene object prefab_guid must be a string");
        return fail();
    }
    if (objJson.contains("prefab_root") && !objJson["prefab_root"].is_boolean()) {
        INXLOG_ERROR("Scene object prefab_root must be a boolean");
        return fail();
    }
    if (objJson.contains("prefab_source_id") &&
        (!objJson["prefab_source_id"].is_number_integer() || objJson["prefab_source_id"] <= 0)) {
        INXLOG_ERROR("Scene object prefab_source_id must be a positive integer");
        return fail();
    }

    std::string name = objJson["name"].get<std::string>();
    auto obj = std::make_unique<GameObject>(name);
    obj->m_scene = this;

    // Restore original ID only when deserializing (not cloning)
    if (preserveIds && objJson.contains("id")) {
        obj->m_id = objJson["id"].get<uint64_t>();
        GameObject::EnsureNextID(obj->m_id);
    }

    obj->m_active = objJson["active"].get<bool>();
    obj->m_isStatic = objJson["is_static"].get<bool>();
    obj->m_tag = objJson["tag"].get<std::string>();
    obj->m_layer = layer;
    if (objJson.contains("model_source")) {
        GameObject::ValidateModelSourceDocument(objJson["model_source"]);
        obj->SetModelSource(objJson["model_source"]["guid"].get<std::string>(),
                            objJson["model_source"]["path"].get<std::vector<std::string>>());
    }
    if (objJson.contains("prefab_guid"))
        obj->m_prefabGuid = objJson["prefab_guid"].get<std::string>();
    obj->m_prefabRoot = objJson.value("prefab_root", false);
    obj->m_prefabSourceId = objJson.value("prefab_source_id", uint64_t{0});
    if (objJson.contains("prefab_source")) {
        if (!objJson["prefab_source"].is_object() || !obj->m_prefabRoot || obj->m_prefabGuid.empty()) {
            INXLOG_ERROR("Scene prefab_source requires a linked prefab root and an object document");
            return fail();
        }
        obj->SetPrefabSourceDocument(objJson["prefab_source"]);
    }

    // Transform
    if (!objJson.contains("transform") || !objJson["transform"].is_object()) {
        INXLOG_ERROR("Scene object '", name, "' is missing a valid transform document");
        return fail();
    }
    json tJson = objJson["transform"];
    if (!preserveIds)
        tJson.erase("component_id");
    if (!obj->m_transform.DeserializeDocument(tJson)) {
        INXLOG_ERROR("Failed to deserialize transform on scene object '", name, "'");
        return fail();
    }

    const uint64_t objId = obj->m_id ? obj->m_id : obj->GetID();
    for (size_t componentIndex = 0; componentIndex < objJson["components"].size(); ++componentIndex) {
        const auto &componentRecordDocument = objJson["components"][componentIndex];
        DecodedComponentRecord record;
        try {
            record = DecodeComponentRecord(componentRecordDocument);
        } catch (const std::exception &error) {
            INXLOG_ERROR("Invalid component record on scene object '", name, "': ", error.what());
            return fail();
        }

        if (record.kind == ComponentRecordKind::Python) {
            PendingPyComponent pending;
            pending.gameObjectId = objId;
            pending.typeName = record.pythonTypeName;
            pending.scriptGuid = record.scriptGuid;
            pending.typeGuid = record.typeGuid;
            pending.enabled = record.enabled;
            pending.executionOrder = record.executionOrder;
            pending.componentIndex = componentIndex;
            pending.fieldsDocument = BuildPythonFieldsDocument(record);
            m_pendingPyComponents.push_back(std::move(pending));
            continue;
        }

        const std::string &typeName = record.nativeTypeName;
        if (typeName == "Transform") {
            INXLOG_ERROR("Scene object '", name, "' contains Transform in its components array");
            return fail();
        }
        const auto constraintBlockers = obj->GetAttachmentBlockers(
            "native:" + typeName, typeName, ComponentFactory::GetTypeConstraints(typeName), nullptr, false, false);
        if (!constraintBlockers.empty()) {
            INXLOG_ERROR("Scene object '", name, "' rejects component '", typeName, "': ", constraintBlockers.front());
            return fail();
        }
        bool supportsPrototype = typeName == "BoxCollider";
        if (typeName == "MeshRenderer") {
            supportsPrototype = true;
            const auto materialsIt = record.data.find("materials");
            if (materialsIt == record.data.end() || !materialsIt->is_array())
                supportsPrototype = false;
            else {
                for (const json &slot : *materialsIt) {
                    if (!slot.is_null() && !slot.is_string()) {
                        supportsPrototype = false;
                        break;
                    }
                }
            }
        }
        Component *prototype = nullptr;
        size_t prototypeHash = 0;
        if (prototypeCache && supportsPrototype) {
            prototypeHash = std::hash<std::string>{}(record.typeId);
            const auto mixHash = [&](size_t value) {
                prototypeHash ^= value + 0x9e3779b97f4a7c15ULL + (prototypeHash << 6u) + (prototypeHash >> 2u);
            };
            mixHash(std::hash<bool>{}(record.enabled));
            mixHash(std::hash<int>{}(record.executionOrder));
            mixHash(std::hash<json>{}(record.data));
            const auto cacheIt = prototypeCache->find(prototypeHash);
            if (cacheIt != prototypeCache->end()) {
                for (const ComponentPrototype &candidate : cacheIt->second) {
                    const json &candidateRecord = *candidate.record;
                    if (candidateRecord.at("type_id") == componentRecordDocument.at("type_id") &&
                        candidateRecord.at("enabled") == componentRecordDocument.at("enabled") &&
                        candidateRecord.at("execution_order") == componentRecordDocument.at("execution_order") &&
                        candidateRecord.at("data") == componentRecordDocument.at("data")) {
                        prototype = candidate.component;
                        break;
                    }
                }
            }
        }

        std::unique_ptr<Component> comp;
        if (prototype)
            comp = prototype->Clone();
        else {
            comp = ComponentFactory::Create(typeName);
            if (!comp) {
                INXLOG_ERROR("Scene object '", name, "' references unknown component type '", typeName, "'");
                return fail();
            }
            json componentDocument = BuildNativeComponentDocument(record);
            if (!preserveIds)
                componentDocument.erase("component_id");
            comp->SetGameObject(obj.get());
            if (!comp->DeserializeDocument(componentDocument)) {
                INXLOG_ERROR("Failed to deserialize component '", typeName, "' on scene object '", name, "'");
                return fail();
            }
        }
        comp->SetGameObject(obj.get());
        if (prototypeCache && supportsPrototype && !prototype)
            (*prototypeCache)[prototypeHash].push_back({&componentRecordDocument, comp.get()});
        comp->SetPrefabSource(record.prefabSourceId, record.prefabSourceGuid);
        obj->m_components.push_back(std::move(comp));
    }

    // Staging attaches the validated native components directly. Publish the
    // same dispatch facts as ordinary AddComponent, including deferred joint
    // FixedUpdate binding once asynchronous collider bodies become resident.
    obj->InvalidateComponentExecutionCache();
    obj->RefreshLifecycleDispatchFlags();
    const auto componentSetBlockers = obj->GetComponentSetBlockers();
    if (!componentSetBlockers.empty()) {
        INXLOG_ERROR("Scene object '", name, "' has an invalid component set: ", componentSetBlockers.front());
        return fail();
    }

    // Recurse children
    if (!objJson.contains("children") || !objJson["children"].is_array()) {
        INXLOG_ERROR("Scene object '", name, "' is missing its children array");
        return fail();
    }
    {
        for (const auto &childJson : objJson["children"]) {
            auto child = BuildGameObjectFromJsonImpl(childJson, preserveIds, prototypeCache);
            if (!child)
                return fail();
            obj->AttachChild(std::move(child));
        }
    }

    return obj;
}

std::unique_ptr<GameObject> Scene::BuildGameObjectFromJson(const std::string &jsonStr, bool preserveIds)
{
    json objJson = json::parse(jsonStr);
    return BuildGameObjectFromJsonImpl(objJson, preserveIds);
}

void Scene::RegisterObjectSubtree(GameObject *root)
{
    const WorldExecutionScope worldScope(m_runtimeWorld ? m_runtimeWorld
                                                        : (WorldExecutionScope::Current()
                                                               ? WorldExecutionScope::Current()
                                                               : &SceneManager::Instance().AuthoringWorld()));
    const auto registerSubtree = [&](const auto &self, GameObject *object) -> void {
        if (!object)
            return;
        RegisterGameObject(object);
        for (const auto &child : object->GetChildren())
            self(self, child.get());
    };
    registerSubtree(registerSubtree, root);
    // Publish ownership once the entire hierarchy has lookup identities.
    PhysicsECSStore::Instance().PublishHierarchyOwnership(root);
}

void Scene::ProcessPendingDestroys()
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    std::vector<uint64_t> currentPending;
    currentPending.swap(m_pendingDestroy); // To ensure we don't loop forever if destroy triggers destroy

    for (uint64_t id : currentPending) {
        m_pendingDestroySet.erase(id);
        GameObject *obj = FindByID(id);
        if (obj) {
            RemoveGameObject(obj);
        }
    }
}

bool Scene::IsPendingDestroy(const GameObject *obj) const
{
    if (!obj)
        return false;

    const GameObject *current = obj;
    while (current) {
        if (current->IsDestroying() || m_pendingDestroySet.find(current->GetID()) != m_pendingDestroySet.end()) {
            return true;
        }
        current = current->GetParent();
    }
    return false;
}

void Scene::QueueComponentStart(Component *component)
{
    if (!component)
        return;

    const uint64_t id = component->GetComponentID();
    if (id == 0)
        return;

    if (m_pendingStartComponentIdSet.insert(id).second) {
        m_pendingStartComponentIds.push_back(id);
    }
}

void Scene::ProcessPendingStarts()
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    if (m_pendingStartComponentIds.empty())
        return;
    const auto admittedState = SceneManager::Instance().GetSimulationState();

    std::vector<uint64_t> pending;
    pending.swap(m_pendingStartComponentIds);
    m_pendingStartComponentIdSet.clear();

    // Build a component-pointer cache so the sort and dispatch each do O(1) lookups.
    std::vector<Component *> comps;
    comps.reserve(pending.size());
    for (uint64_t id : pending) {
        comps.push_back(Component::FindByComponentId(id));
    }

    // Stable-sort by execution order, then by component ID.
    std::vector<size_t> indices(pending.size());
    std::iota(indices.begin(), indices.end(), size_t(0));
    std::stable_sort(indices.begin(), indices.end(), [&](size_t i, size_t j) {
        Component *a = comps[i];
        Component *b = comps[j];
        if (!a || !b)
            return pending[i] < pending[j];
        if (a->GetExecutionOrder() != b->GetExecutionOrder())
            return a->GetExecutionOrder() < b->GetExecutionOrder();
        return a->GetComponentID() < b->GetComponentID();
    });

    const auto interrupted = [&](size_t cursor) {
        if (SceneManager::Instance().GetSimulationState() == admittedState &&
            SceneManager::Instance().CanContinueRuntimeFrame())
            return false;
        if (SceneManager::Instance().GetSimulationEpoch() == std::get<0>(admittedState) &&
            std::get<3>(SceneManager::Instance().GetSimulationState()) == std::get<3>(admittedState))
            for (; cursor < indices.size(); ++cursor)
                QueueComponentStart(Component::FindByComponentId(pending[indices[cursor]]));
        return true;
    };
    for (size_t cursor = 0; cursor < indices.size(); ++cursor) {
        if (interrupted(cursor))
            return;
        const size_t idx = indices[cursor];
        Component *component = Component::FindByComponentId(pending[idx]);
        if (!component)
            continue;

        GameObject *go = component->GetGameObject();
        if (!go)
            continue;

        if (!m_isPlaying || !m_hasStarted)
            continue;

        if (!go->IsActiveInHierarchy()) {
            component->OnGameObjectDeactivated();
            if (interrupted(cursor))
                return;
            component = Component::FindByComponentId(pending[idx]);
            if (component)
                component->CallOnDisable();
            continue;
        }
        // Awake and its synchronous OnEnable form one activation operation.
        // Check the shared allowance before starting the next lifecycle operation.
        component->CallAwake();
        if (interrupted(cursor))
            return;
        component = Component::FindByComponentId(pending[idx]);
        if (component && component->IsEnabled() && component->GetGameObject() &&
            component->GetGameObject()->IsActiveInHierarchy())
            component->CallStart();
    }
}

void Scene::QueueStartObject(GameObject *obj)
{
    if (!obj)
        return;

    const auto &components = obj->GetComponentsInExecutionOrderCached();
    for (Component *component : components) {
        if (component) {
            QueueComponentStart(component);
        }
    }

    const auto &children = obj->GetChildren();
    for (size_t i = 0; i < children.size(); ++i) {
        QueueStartObject(children[i].get());
    }
}

Component *Scene::FindComponentByID(uint64_t componentId) const
{
    if (componentId == 0)
        return nullptr;

    if (m_runtimeWorld) {
        const auto &entries = m_runtimeWorld->stores.components->entries;
        const auto found = entries.find(componentId);
        if (found != entries.end())
            return found->second;
    }
    return Component::FindByComponentId(componentId);
}

// ============================================================================
// Instantiate (deep clone) — Unity: Object.Instantiate()
// ============================================================================

std::unique_ptr<GameObject> Scene::CloneObjectGraph(GameObject &source, InstantiationIds &ids)
{
    // Native deep clone — no JSON serialization round-trip.
    auto clone = source.Clone(this, ids);
    if (!clone)
        return nullptr;

    clone->RetireExternalPrefabLinks();

    // Copying a source bone makes an author-owned object; a whole character
    // retains the source identities inside its SkeletonInstance boundary.
    if (!source.GetModelSourcePath().empty()) {
        const auto detach = [&](const auto &self, GameObject &object) -> void {
            if (object.GetComponent<SkeletonInstance>())
                return;
            if (&object != clone.get() && !object.GetModelSourceGuid().empty() && object.GetModelSourcePath().empty())
                return;
            object.SetModelSource({}, {});
            for (const auto &child : object.GetChildren())
                self(self, *child);
        };
        detach(detach, *clone);
    }
    clone->ValidateHierarchy();

    // Unity: cloned root object gets " (Clone)" suffix
    clone->SetName(source.GetName() + " (Clone)");
    return clone;
}

namespace
{
void PreserveCloneWorldPose(const GameObject &source, std::vector<Scene::ClonePlacement> &placements)
{
    const auto &transform = *source.GetTransform();
    const auto position = transform.GetWorldPosition();
    const auto rotation = transform.GetWorldRotation();
    const auto scale = transform.GetWorldScale();
    for (auto &placement : placements) {
        if (!placement.worldPosition)
            placement.worldPosition = position;
        if (!placement.worldRotation)
            placement.worldRotation = rotation;
        if (!placement.localScale)
            placement.worldScale = scale;
    }
}
} // namespace

GameObject *Scene::InstantiateGameObject(GameObject *source, InstantiationIds &ids, GameObject *parent,
                                         bool instantiateInWorldSpace, ClonePlacement placement)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    if (parent && parent->GetScene() != this)
        throw std::invalid_argument("Instantiate parent must belong to the destination Scene");
    if (!source)
        return nullptr;

    InstantiationScope publication(*this);
    auto clone = CloneObjectGraph(*source, ids);
    if (!clone)
        return nullptr;
    std::vector<std::unique_ptr<GameObject>> roots;
    roots.push_back(std::move(clone));
    std::vector<ClonePlacement> placements{std::move(placement)};
    if (instantiateInWorldSpace)
        PreserveCloneWorldPose(*source, placements);
    return PublishObjectGraphs(roots, {parent}, publication, placements).front();
}

std::vector<GameObject *> Scene::InstantiateGameObjects(GameObject &source, GameObject *parent,
                                                        bool instantiateInWorldSpace,
                                                        std::vector<ClonePlacement> placements,
                                                        std::vector<InstantiationIds> *publishedIds)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    if (parent && parent->GetScene() != this)
        throw std::invalid_argument("Instantiate parent must belong to the destination Scene");
    if (placements.empty())
        return {};

    InstantiationScope publication(*this, placements.size());
    std::vector<std::unique_ptr<GameObject>> roots;
    roots.reserve(placements.size());
    if (publishedIds)
        publishedIds->resize(placements.size());
    const std::string clonedName = source.GetName() + " (Clone)";
    const bool hasPrefabLinks = source.HasPrefabLinksInSubtree();
    const bool hasModelSource = !source.GetModelSourcePath().empty();
    const bool needsRemap = source.NeedsCloneReferenceRemapInSubtree();
    std::unordered_map<uint64_t, uint64_t> componentIdRemap;
    std::vector<Component *> clonedComponents;
    for (size_t i = 0; i < placements.size(); ++i) {
        if (needsRemap) {
            componentIdRemap.clear();
            clonedComponents.clear();
        }
        auto clone = source.CloneGraph(this, publishedIds ? &(*publishedIds)[i] : nullptr,
                                       needsRemap ? &componentIdRemap : nullptr,
                                       needsRemap ? &clonedComponents : nullptr, &clonedName);
        if (!clone)
            throw std::runtime_error("Native ObjectGraph batch preparation failed");
        if (needsRemap) {
            for (Component *component : clonedComponents)
                component->RemapComponentReferences(componentIdRemap);
        }
        if (hasPrefabLinks)
            clone->RetireExternalPrefabLinks();
        if (hasModelSource) {
            const auto detach = [&](const auto &self, GameObject &object) -> void {
                if (object.GetComponent<SkeletonInstance>())
                    return;
                if (&object != clone.get() && !object.GetModelSourceGuid().empty() &&
                    object.GetModelSourcePath().empty())
                    return;
                object.SetModelSource({}, {});
                for (const auto &child : object.GetChildren())
                    self(self, *child);
            };
            detach(detach, *clone);
        }
        clone->ValidateHierarchy();
        roots.push_back(std::move(clone));
    }
    ++m_objectNameRevision;

    if (instantiateInWorldSpace)
        PreserveCloneWorldPose(source, placements);
    return PublishObjectGraphs(roots, std::vector<GameObject *>(roots.size(), parent), publication, placements);
}

// ============================================================================
// Instantiate from JSON (prefab) — clone from raw JSON string (prefab file)
// ============================================================================

std::unique_ptr<GameObject> Scene::BuildInstantiatedDocument(const nlohmann::json &document, InstantiationIds &ids,
                                                             std::unordered_map<uint64_t, uint64_t> &componentIdRemap)
{
    const size_t firstPending = m_pendingPyComponents.size();
    auto clone = BuildGameObjectFromJsonImpl(document, /*preserveIds=*/false);
    if (!clone)
        return nullptr;

    clone->ValidateHierarchy();
    const auto addComponentId = [&](uint64_t source, uint64_t target) {
        if (!componentIdRemap.emplace(source, target).second)
            throw std::invalid_argument("ObjectGraph instantiate contains duplicate source component IDs");
    };
    for (size_t index = firstPending; index < m_pendingPyComponents.size(); ++index) {
        auto &fields = m_pendingPyComponents[index].fieldsDocument;
        const auto oldId = fields.at("__component_id__").get<uint64_t>();
        const auto newId = Component::ReserveDocumentID();
        fields["__component_id__"] = newId;
        addComponentId(oldId, newId);
    }

    const auto collectRemap = [&](const auto &self, GameObject *object, const json &objectDocument) -> void {
        const auto [entry, inserted] = ids.try_emplace(objectDocument.at("id").get<uint64_t>());
        if (!inserted)
            throw std::invalid_argument("ObjectGraph instantiate contains duplicate source object IDs");
        auto &publishedIds = entry->second;
        publishedIds.object = object->GetID();
        publishedIds.transform = object->GetTransform()->GetComponentID();
        const auto &transformDocument = objectDocument.at("transform");
        if (transformDocument.contains("component_id")) {
            addComponentId(transformDocument.at("component_id").get<uint64_t>(),
                           object->GetTransform()->GetComponentID());
        }
        size_t nativeIndex = 0;
        for (const auto &componentDocument : objectDocument.at("components")) {
            const DecodedComponentRecord record = DecodeComponentRecord(componentDocument);
            if (record.kind == ComponentRecordKind::Python) {
                publishedIds.components.push_back(componentIdRemap.at(record.componentId));
                continue;
            }
            if (nativeIndex >= object->m_components.size())
                throw std::logic_error("instantiated native component count changed during reference remap");
            const auto id = object->m_components[nativeIndex++]->GetComponentID();
            addComponentId(record.componentId, id);
            publishedIds.components.push_back(id);
        }
        const auto &childDocuments = objectDocument.at("children");
        if (childDocuments.size() != object->m_children.size())
            throw std::logic_error("instantiated child count changed during reference remap");
        for (size_t index = 0; index < object->m_children.size(); ++index)
            self(self, object->m_children[index].get(), childDocuments[index]);
    };
    collectRemap(collectRemap, clone.get(), document);
    return clone;
}

void Scene::RemapInstantiatedReferences(GameObject &root,
                                        const std::unordered_map<uint64_t, uint64_t> &componentIdRemap)
{
    const auto applyRemap = [&](const auto &self, GameObject *object) -> void {
        object->m_transform.RemapComponentReferences(componentIdRemap);
        for (auto &component : object->m_components)
            component->RemapComponentReferences(componentIdRemap);
        for (auto &child : object->m_children)
            self(self, child.get());
    };
    applyRemap(applyRemap, &root);
}

PreparedObjectGraphPhysics Scene::PrepareObjectGraphPhysics(const std::vector<GameObject *> &roots,
                                                            const std::vector<GameObject *> &parents,
                                                            const std::vector<GameObject *> &replaced,
                                                            const std::vector<ClonePlacement> &placements)
{
    const bool playing = m_runtimeWorld && m_runtimeWorld->simulation.isPlaying;
    if (!playing && placements.empty())
        return {};
    if (playing && ((!replaced.empty() && IsPendingDestroy(replaced.front())) ||
                    std::any_of(parents.begin(), parents.end(),
                                [&](const GameObject *parent) { return IsPendingDestroy(parent); })))
        throw std::invalid_argument("ObjectGraph contains a retiring physics parent or root");

    // Evaluate detached roots in their prospective hierarchy without inserting
    // anything into the live hierarchy or publishing a new owner to physics.
    struct ProspectiveParents
    {
        const std::vector<GameObject *> &children;

        ProspectiveParents(const std::vector<GameObject *> &roots, const std::vector<GameObject *> &parents)
            : children(roots)
        {
            for (size_t i = 0; i < children.size(); ++i) {
                if (parents[i]) {
                    children[i]->m_parent = parents[i];
                    children[i]->m_transform.InvalidateWorldMatrix();
                }
            }
        }

        ~ProspectiveParents()
        {
            for (auto *child : children) {
                if (child->m_parent) {
                    child->m_parent = nullptr;
                    child->m_transform.InvalidateWorldMatrix();
                }
            }
        }
    } prospectiveParents(roots, parents);
    for (size_t i = 0; i < placements.size(); ++i) {
        const auto &placement = placements[i];
        auto &transform = *roots[i]->GetTransform();
        if (placement.worldPosition)
            transform.SetWorldPosition(*placement.worldPosition);
        if (placement.worldRotation)
            transform.SetWorldRotation(*placement.worldRotation);
        if (placement.worldScale)
            transform.SetWorldScale(*placement.worldScale);
        if (placement.localScale)
            transform.SetLocalScale(*placement.localScale);
    }
    if (!playing)
        return {};
    return PrepareDetachedPhysicsActors(*m_runtimeWorld, roots, replaced);
}

bool Scene::TryCommitGpuObjectReplacement(GameObject &original, std::unique_ptr<GameObject> &proposed,
                                          const std::vector<GameObject *> &oldObjects,
                                          const std::unordered_set<Component *> &oldComponents,
                                          uint64_t rootTransformId, PreparedObjectGraphPhysics &prepared,
                                          const std::function<void()> &assignComponentIds,
                                          const std::function<void(bool)> &commit)
{
    InstantiationScope admission(*this);
    if (!admission.TryBeginGpuAdmission(prepared, {original.m_parent})) {
        if (prepared.preparesGpuActors)
            throw std::logic_error("GPU object replacement requires a completed or pre-solver fixed boundary");
        return false;
    }

    auto &store = *m_runtimeWorld->stores.physics;
    auto &registry = Component::GetInstanceRegistry();
    using RegistryNode = std::decay_t<decltype(registry)>::node_type;
    std::vector<RegistryNode> oldRegistry;
    oldRegistry.reserve(oldComponents.size());
    std::vector<PhysicsActorHandle> oldActors;
    oldActors.reserve(oldObjects.size());
    std::vector<GameObject *> newObjects{proposed.get()};
    proposed->CollectAllDescendants(newObjects);
    for (const auto *component : oldComponents)
        oldRegistry.push_back(registry.extract(component->GetComponentID()));

    for (const auto *object : oldObjects) {
        m_objectsById.erase(object->GetID());
        const auto handle = store.FindActor(object);
        if (store.IsValid(handle) && !store.GetActor(handle).sceneSuspended) {
            oldActors.push_back(handle);
            store.GetActor(handle).sceneSuspended = true;
        }
    }
    const bool oldActive = std::exchange(original.m_active, false);
    const PhysicsTargetReference::RetainedOwnerScope retainedOwner(proposed->m_transform, original.m_transform,
                                                                   rootTransformId);
    struct ParentGeometry
    {
        PhysicsActorHandle actor;
        uint32_t body;
        uint64_t revision;
        std::shared_ptr<PhysicsActorAuthoring> author;
    };
    std::optional<ParentGeometry> parentGeometry;
    std::vector<uint64_t> newObjectIdentities, newComponentIdentities;
    bool registered = false;
    const auto restoreOriginal = [&] {
        if (registered) {
            for (const auto *object : newObjects)
                m_objectsById.erase(object->GetID());
        }
        for (const auto *object : newObjects) {
            registry.erase(object->GetTransform()->GetComponentID());
            for (const auto &component : object->GetAllComponents())
                registry.erase(component->GetComponentID());
        }
        for (auto &node : oldRegistry)
            registry.insert(std::move(node));
        for (auto *object : oldObjects)
            m_objectsById.emplace(object->GetID(), object);
        original.m_active = oldActive;
        for (const auto handle : oldActors)
            store.GetActor(handle).sceneSuspended = false;
    };

    try {
        assignComponentIds();
        proposed->m_transform.SetComponentID(rootTransformId);
        proposed->SetScene(this);
        proposed->m_parent = original.m_parent;
        if (auto *parent = proposed->m_parent)
            proposed->m_transform.Store().SetParentLink(proposed->m_transform.GetECSHandle(),
                                                        parent->m_transform.GetECSHandle());
        for (const auto *object : newObjects) {
            if (!m_authoringIdentity.objects.count(object->GetID()))
                newObjectIdentities.push_back(object->GetID());
            const auto rememberMissing = [&](const Component &component) {
                if (!m_authoringIdentity.components.count(component.GetComponentID()))
                    newComponentIdentities.push_back(component.GetComponentID());
            };
            rememberMissing(*object->GetTransform());
            for (const auto &component : object->GetAllComponents())
                rememberMissing(*component);
        }
        registered = true;
        RegisterObjectSubtree(proposed.get());
        BindPreparedHierarchy(proposed.get(), &prepared);
        const auto *parentBody = PhysicsECSStore::FindAttachedRigidbody(original.m_parent);
        const auto parentActor = parentBody ? store.FindActor(parentBody->GetGameObject()) : PhysicsActorHandle{};
        store.RefreshActor(parentActor);
        admission.PrepareGpuTopology();
        if (store.IsValid(parentActor)) {
            const auto bodyId = store.GetActor(parentActor).bodyId;
            if (const auto *registration = PhysicsWorld::Instance().FindBodyRegistration(bodyId);
                registration && registration->nativeAuthor) {
                parentGeometry.emplace(
                    ParentGeometry{parentActor, bodyId, registration->stagedShapeRevision, registration->nativeAuthor});
            }
        }
    } catch (...) {
        restoreOriginal();
        proposed->SetScene(nullptr);
        proposed.reset();
        for (const auto id : newObjectIdentities)
            m_authoringIdentity.objects.erase(id);
        for (const auto id : newComponentIdentities)
            m_authoringIdentity.components.erase(id);
        throw;
    }

    // Retire the original components with the original owner view in place.
    restoreOriginal();
    {
        const WorldRetirementScope retirement;
        TransformECSStore::PhysicsPoseReadScope authored(*m_runtimeWorld->stores.transforms);
        commit(true);
    }
    proposed->m_scene = nullptr; // The staging root no longer owns the published lookup ID.
    admission.AcceptGpuTopology();
    if (parentGeometry) {
        // Retiring the old collider may have queued a newer author revision.
        // Publish the prepared geometry while leaving any newer edits queued.
        const auto &geometry = *parentGeometry;
        geometry.author->publication.AcceptGeometry(geometry.actor, geometry.body, geometry.revision);
    }
    admission.Commit();
    DispatchInitialLifecycle(&original, false);
    if (IsPlaying() && HasStarted())
        QueueStartObject(&original);
    return true;
}

GameObject *Scene::InstantiateFromDocument(const nlohmann::json &document, InstantiationIds &ids, GameObject *parent)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    if (parent && parent->GetScene() != this)
        throw std::invalid_argument("Instantiate parent must belong to the destination Scene");
    InstantiationScope publication(*this);
    std::unordered_map<uint64_t, uint64_t> componentIdRemap;
    auto clone = BuildInstantiatedDocument(document, ids, componentIdRemap);
    if (!clone)
        return nullptr;
    RemapInstantiatedReferences(*clone, componentIdRemap);
    std::vector<std::unique_ptr<GameObject>> roots;
    roots.push_back(std::move(clone));
    return PublishObjectGraphs(roots, {parent}, publication).front();
}

std::vector<GameObject *> Scene::InstantiateFromDocuments(const std::vector<nlohmann::json> &documents,
                                                          const std::vector<GameObject *> &parents,
                                                          std::vector<InstantiationIds> &ids)
{
    const WorldExecutionScope worldScope(m_runtimeWorld);
    RequireWritableWorld();
    if (parents.size() != documents.size())
        throw std::invalid_argument("ObjectGraph instantiate requires one parent per document");
    for (auto *parent : parents)
        if (parent && parent->GetScene() != this)
            throw std::invalid_argument("Instantiate parent must belong to the destination Scene");

    InstantiationScope publication(*this, documents.size());
    std::vector<std::unique_ptr<GameObject>> roots;
    std::unordered_set<uint64_t> sourceObjects;
    std::unordered_map<uint64_t, uint64_t> componentIdRemap;
    roots.reserve(documents.size());
    ids.clear();
    ids.resize(documents.size());
    for (size_t index = 0; index < documents.size(); ++index) {
        auto root = BuildInstantiatedDocument(documents[index], ids[index], componentIdRemap);
        if (!root)
            throw std::invalid_argument("Native ObjectGraph batch preparation failed");
        for (const auto &[source, target] : ids[index]) {
            (void)target;
            if (!sourceObjects.insert(source).second)
                throw std::invalid_argument("ObjectGraph batch contains duplicate source object IDs");
        }
        roots.push_back(std::move(root));
    }
    // All cross-document native references see the complete mapping, including
    // targets in a later entry. No lifecycle callback has observed a partial batch.
    for (auto &root : roots) {
        RemapInstantiatedReferences(*root, componentIdRemap);
        root->ValidateHierarchy();
    }
    return PublishObjectGraphs(roots, parents, publication);
}

std::vector<GameObject *> Scene::PublishObjectGraphs(std::vector<std::unique_ptr<GameObject>> &roots,
                                                     const std::vector<GameObject *> &parents,
                                                     InstantiationScope &publication,
                                                     const std::vector<ClonePlacement> &placements)
{
    std::vector<GameObject *> result;
    std::vector<ObjectHandle> handles;
    result.reserve(roots.size());
    handles.reserve(roots.size());
    for (auto &root : roots) {
        result.push_back(root.get());
        handles.push_back(root->GetHandle());
    }

    auto preparedPhysics = PrepareObjectGraphPhysics(result, parents, {}, placements);
    const bool admitGpu = publication.TryBeginGpuAdmission(preparedPhysics, parents);
    m_rootObjects.reserve(m_rootObjects.size() + roots.size());
    for (auto &root : roots) {
        publication.Track(*root);
        RegisterObjectSubtree(root.get());
    }
    for (size_t index = 0; index < roots.size(); ++index) {
        if (parents[index])
            parents[index]->AttachChild(std::move(roots[index]));
        else
            m_rootObjects.push_back(std::move(roots[index]));
    }
    if (!roots.empty())
        ++m_structureVersion;
    if (admitGpu) {
        for (auto *root : result)
            BindPreparedHierarchy(root, &preparedPhysics);
        publication.AdmitGpuTopology();
    }
    for (const auto handle : handles) {
        auto *root = ResolveGameObject(handle);
        if (!root)
            throw std::runtime_error("ObjectGraph batch root retired during publication");
        if (admitGpu)
            DispatchInitialLifecycle(root, false);
        else
            AwakePreparedObject(root, &preparedPhysics);
        root = ResolveGameObject(handle);
        if (!root)
            throw std::runtime_error("ObjectGraph batch root retired during Awake");
        if (m_isPlaying && m_hasStarted)
            QueueStartObject(root);
    }
    for (size_t index = 0; index < handles.size(); ++index) {
        result[index] = ResolveGameObject(handles[index]);
        if (!result[index])
            throw std::runtime_error("ObjectGraph batch root retired during Awake");
    }
    publication.Commit();
    return result;
}

nlohmann::json Scene::SerializeDocument(bool includeAuthoringIdentity) const
{
    json j;
    j["name"] = m_name;
    j["physics_backend"] = m_physicsBackend == PhysicsBackend::GPU ? "gpu" : "cpu";
    j["isPlaying"] = m_isPlaying;
    j["environment"] = m_environment.ToJson();

    // Serialize main camera reference via component_id (survives deserialization)
    if (m_mainCamera && !IsPendingDestroy(m_mainCamera->GetGameObject())) {
        j["mainCameraComponentId"] = m_mainCamera->GetComponentID();
    }

    // Root documents are independent. Keep Python-backed roots on the caller
    // thread, while large native-only scenes use the engine worker pool.
    std::vector<json> rootDocuments(m_rootObjects.size());
    std::vector<size_t> nativeRootIndices;
    nativeRootIndices.reserve(m_rootObjects.size());
    const auto containsPythonComponent = [&](const auto &self, const GameObject *object) -> bool {
        if (object->m_hasPyProxy)
            return true;
        for (const auto &child : object->m_children) {
            if (self(self, child.get()))
                return true;
        }
        return false;
    };
    for (size_t index = 0; index < m_rootObjects.size(); ++index) {
        const GameObject *root = m_rootObjects[index].get();
        if (IsPendingDestroy(root))
            continue;
        if (containsPythonComponent(containsPythonComponent, root))
            rootDocuments[index] = root->SerializeDocument();
        else
            nativeRootIndices.push_back(index);
    }

    if (nativeRootIndices.size() >= kParallelSceneRootThreshold && JobSystem::IsAvailable()) {
        const uint32_t workerCount = std::max(1u, JobSystem::Get().GetWorkerCount());
        const uint32_t jobCount =
            static_cast<uint32_t>(std::min(nativeRootIndices.size(), static_cast<size_t>(workerCount * 4u)));
        const bool snapshot = SceneMeshArtifacts::IsSnapshot();
        JobSystem::Get().ParallelFor(jobCount, [&, snapshot](uint32_t jobIndex) {
            // Serialization policy is thread-local, not an ambient worker
            // property. Restore the worker's previous policy after this job.
            const SceneMeshArtifacts::SnapshotScope geometry(snapshot);
            const size_t begin = nativeRootIndices.size() * jobIndex / jobCount;
            const size_t end = nativeRootIndices.size() * (jobIndex + 1u) / jobCount;
            for (size_t position = begin; position < end; ++position) {
                const size_t rootIndex = nativeRootIndices[position];
                rootDocuments[rootIndex] = m_rootObjects[rootIndex]->SerializeDocument();
            }
        });
    } else {
        for (const size_t rootIndex : nativeRootIndices)
            rootDocuments[rootIndex] = m_rootObjects[rootIndex]->SerializeDocument();
    }
    json objectsArray = json::array();
    auto &objects = objectsArray.get_ref<json::array_t &>();
    objects.reserve(rootDocuments.size());
    for (json &document : rootDocuments)
        if (!document.is_null())
            objects.push_back(std::move(document));
    j["objects"] = std::move(objectsArray);

    for (const auto &[id, object] : m_objectsById) {
        m_nextDocumentObjectId = std::max(m_nextDocumentObjectId, id + 1);
        m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, object->GetTransform()->GetComponentID() + 1);
        for (const auto &component : object->GetAllComponents())
            m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, component->GetComponentID() + 1);
    }
    j["nextObjectId"] = m_nextDocumentObjectId;
    j["nextComponentId"] = m_nextDocumentComponentId;
    if (includeAuthoringIdentity)
        j["authoring_identity"] = SerializeSceneAuthoringIdentity(m_authoringIdentity);

    return j;
}

std::string Scene::Serialize() const
{
    return DumpSceneDocument(SerializeDocument(), m_objectsById.size());
}

nlohmann::json Scene::SerializeAuthoringDocument() const
{
    return EncodeSceneAuthoringDocument(SerializeDocument(/*includeAuthoringIdentity=*/false), m_authoringIdentity);
}

std::string Scene::SerializeAuthoring() const
{
    return SerializeAuthoringDocument().dump(2) + '\n';
}

std::shared_ptr<InxMaterial> Scene::ResolveSkyboxMaterial() const
{
    if (!m_environment.skyboxMaterialGuid.empty()) {
        auto &registry = AssetRegistry::Instance();
        auto material = registry.GetAsset<InxMaterial>(m_environment.skyboxMaterialGuid);
        if (!material)
            material = registry.LoadAsset<InxMaterial>(m_environment.skyboxMaterialGuid, ResourceType::Material);
        if (material && !material->IsDeleted())
            return material;
    }
    return AssetRegistry::Instance().GetBuiltinMaterial("SkyboxProcedural");
}

bool Scene::DeserializeDocument(const nlohmann::json &j, std::unordered_map<uint64_t, uint64_t> *objectIdRemap,
                                std::unordered_map<uint64_t, uint64_t> *componentIdRemap, bool newInstanceIds,
                                const SceneAuthoringIdentity *predecodedIdentity, bool prevalidatedSchema)
{
    (void)prevalidatedSchema;
    const WorldExecutionScope worldScope(m_runtimeWorld ? m_runtimeWorld
                                                        : (WorldExecutionScope::Current()
                                                               ? WorldExecutionScope::Current()
                                                               : &SceneManager::Instance().AuthoringWorld()));
    RequireWritableWorld();
    try {
        using ProfileClock = std::chrono::steady_clock;
        const auto profileStart = ProfileClock::now();
        const auto elapsedMs = [](ProfileClock::time_point begin, ProfileClock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        if (!ValidateSceneDocumentHeader(j))
            return false;
        const auto backend = DocumentPhysicsBackend(j);
        if (!HasCompatibleSceneBackend(*this, backend, m_retainedCommit != nullptr,
                                       !m_hasCommittedDocument && !m_hasStarted && m_rootObjects.empty()))
            return false;

        const bool hasAuthoringIdentity = predecodedIdentity != nullptr || j.contains("authoring_identity");
        SceneAuthoringIdentity documentIdentity =
            predecodedIdentity != nullptr
                ? *predecodedIdentity
                : (j.contains("authoring_identity") ? DeserializeSceneAuthoringIdentity(j.at("authoring_identity"))
                                                    : SceneAuthoringIdentity{});
        // Reserve tombstones too. A subsequently allocated component must not
        // accidentally satisfy a reference to a deleted authoring target.
        for (const auto &[id, guid] : documentIdentity.objects) {
            (void)guid;
            GameObject::EnsureNextID(id);
        }
        for (const auto &[id, guid] : documentIdentity.components) {
            (void)guid;
            Component::EnsureNextComponentID(id);
        }

        // Build the complete graph with temporary IDs in an isolated Scene.
        // Transform/physics stores can hold both graphs, while temporary component
        // IDs avoid publishing over live registry entries before validation succeeds.
        Scene staging(j["name"].get<std::string>());
        staging.m_physicsBackend = backend;
        staging.m_isPlaying = j["isPlaying"].get<bool>();
        if (j.contains("environment"))
            staging.m_environment = SceneEnvironmentSettings::FromJson(j["environment"]);
        staging.m_rootObjects.reserve(j["objects"].size());
        ComponentPrototypeCache prototypeCache;
        prototypeCache.reserve(16);
        for (const auto &objJson : j["objects"]) {
            auto obj = staging.BuildGameObjectFromJsonImpl(objJson, /*preserveIds=*/false, &prototypeCache);
            if (!obj)
                throw std::invalid_argument("scene object graph validation failed");
            obj->ValidateHierarchy();
            staging.m_rootObjects.push_back(std::move(obj));
        }
        const auto profileStaged = ProfileClock::now();

        std::unordered_set<uint64_t> objectIds;
        std::unordered_set<uint64_t> componentIds;
        std::unordered_map<uint64_t, Component *> componentsByDocumentId;
        std::unordered_map<uint64_t, uint64_t> stagedToDocumentObjectId;
        std::vector<std::pair<Component *, uint64_t>> componentIdAssignments;
        std::vector<uint64_t> pythonComponentIds;

        struct ObjectIdAssignment
        {
            GameObject *object = nullptr;
            uint64_t stagedId = 0;
            uint64_t documentId = 0;
        };
        struct RootIdCollection
        {
            std::vector<ObjectIdAssignment> objects;
            std::vector<std::pair<Component *, uint64_t>> components;
            std::vector<uint64_t> pythonComponents;
        };

        const auto collectRootIds = [&](size_t rootIndex, RootIdCollection &collection) {
            const auto collectIds = [&](const auto &self, GameObject *obj, const json &objJson) -> void {
                if (!objJson.contains("id") || !objJson["id"].is_number_unsigned())
                    throw std::invalid_argument("scene GameObject is missing an unsigned id");
                const uint64_t objectId = objJson["id"].get<uint64_t>();
                if (objectId == 0)
                    throw std::invalid_argument("scene contains a zero GameObject id");
                collection.objects.push_back({obj, obj->m_id, objectId});

                const auto collectComponentId = [&](Component *component, const json &componentJson) {
                    if (!componentJson.contains("component_id") || !componentJson["component_id"].is_number_unsigned())
                        throw std::invalid_argument("scene component is missing an unsigned component_id");
                    const uint64_t componentId = componentJson["component_id"].get<uint64_t>();
                    if (componentId == 0)
                        throw std::invalid_argument("scene contains a zero component_id");
                    collection.components.emplace_back(component, componentId);
                };

                collectComponentId(&obj->m_transform, objJson.at("transform"));
                size_t nativeComponentIndex = 0;
                for (const auto &componentDocument : objJson.at("components")) {
                    // Staging validated these records. Index their headers without copying component data.
                    const auto &typeId = componentDocument.at("type_id").get_ref<const std::string &>();
                    if (typeId.compare(0, 7, "python:") == 0) {
                        collection.pythonComponents.push_back(componentDocument.at("component_id").get<uint64_t>());
                        continue;
                    }
                    if (nativeComponentIndex >= obj->m_components.size())
                        throw std::invalid_argument("scene native component count changed during staging");
                    collectComponentId(obj->m_components[nativeComponentIndex++].get(), componentDocument);
                }
                if (nativeComponentIndex != obj->m_components.size())
                    throw std::invalid_argument("scene native component count changed during staging");

                const auto &childDocuments = objJson.at("children");
                if (childDocuments.size() != obj->m_children.size())
                    throw std::invalid_argument("scene child count changed during staging");
                for (size_t i = 0; i < obj->m_children.size(); ++i)
                    self(self, obj->m_children[i].get(), childDocuments[i]);
            };
            collectIds(collectIds, staging.m_rootObjects[rootIndex].get(), j["objects"][rootIndex]);
        };

        const size_t rootCount = staging.m_rootObjects.size();
        const uint32_t indexJobCount =
            rootCount >= kParallelSceneRootThreshold && JobSystem::IsAvailable()
                ? static_cast<uint32_t>(
                      std::min(rootCount, static_cast<size_t>(std::max(1u, JobSystem::Get().GetWorkerCount()) * 4u)))
                : 1u;
        std::vector<RootIdCollection> rootCollections(indexJobCount);
        const auto collectRange = [&](uint32_t jobIndex) {
            RootIdCollection &collection = rootCollections[jobIndex];
            const size_t begin = rootCount * jobIndex / indexJobCount;
            const size_t end = rootCount * (jobIndex + 1u) / indexJobCount;
            collection.objects.reserve(end - begin);
            collection.components.reserve((end - begin) * 3u);
            for (size_t rootIndex = begin; rootIndex < end; ++rootIndex)
                collectRootIds(rootIndex, collection);
        };
        if (indexJobCount > 1u)
            JobSystem::Get().ParallelFor(indexJobCount, collectRange);
        else
            collectRange(0u);

        size_t totalObjectCount = 0;
        size_t totalNativeComponentCount = 0;
        size_t totalPythonComponentCount = 0;
        for (const RootIdCollection &collection : rootCollections) {
            totalObjectCount += collection.objects.size();
            totalNativeComponentCount += collection.components.size();
            totalPythonComponentCount += collection.pythonComponents.size();
        }
        objectIds.reserve(totalObjectCount);
        componentIds.reserve(totalNativeComponentCount + totalPythonComponentCount);
        stagedToDocumentObjectId.reserve(totalObjectCount);
        componentIdAssignments.reserve(totalNativeComponentCount);
        componentsByDocumentId.reserve(totalNativeComponentCount);
        pythonComponentIds.reserve(totalPythonComponentCount);
        staging.m_objectsById.reserve(totalObjectCount);
        for (const RootIdCollection &collection : rootCollections) {
            for (const ObjectIdAssignment &assignment : collection.objects) {
                if (!objectIds.insert(assignment.documentId).second)
                    throw std::invalid_argument("scene contains a duplicate GameObject id");
                if (hasAuthoringIdentity) {
                    if (!documentIdentity.objects.count(assignment.documentId))
                        throw std::invalid_argument("Scene snapshot is missing author identity for GameObject " +
                                                    std::to_string(assignment.documentId));
                } else
                    documentIdentity.objects.emplace(assignment.documentId, GenerateGuid());
            }
        }

        std::unordered_set<uint64_t> occupiedObjectIds;
        std::unordered_set<uint64_t> occupiedComponentIds;
        const auto collectOccupiedObjectIds = [&](const Scene *scene) {
            if (!scene || scene == this)
                return;
            for (const auto &[id, guid] : scene->m_authoringIdentity.objects) {
                (void)guid;
                occupiedObjectIds.insert(id);
            }
            for (const auto &[id, guid] : scene->m_authoringIdentity.components) {
                (void)guid;
                occupiedComponentIds.insert(id);
            }
        };
        const SceneManager &sceneManager = SceneManager::Instance();
        for (const auto &loadedScene : sceneManager.GetAllScenes())
            collectOccupiedObjectIds(loadedScene.get());
        collectOccupiedObjectIds(sceneManager.GetRuntimePersistentScene());

        // Instantiation creates new runtime identities even when its source
        // belongs to a different World. Document restoration preserves IDs.
        if (newInstanceIds) {
            for (const auto &collection : rootCollections) {
                for (const auto &assignment : collection.objects)
                    occupiedObjectIds.insert(assignment.documentId);
                for (const auto &[component, id] : collection.components)
                    occupiedComponentIds.insert(id);
                occupiedComponentIds.insert(collection.pythonComponents.begin(), collection.pythonComponents.end());
            }
        }

        std::unordered_set<uint64_t> publishedObjectIds = occupiedObjectIds;
        std::unordered_map<uint64_t, uint64_t> committedObjectIdRemap;
        committedObjectIdRemap.reserve(totalObjectCount);
        for (RootIdCollection &collection : rootCollections) {
            for (const ObjectIdAssignment &assignment : collection.objects) {
                uint64_t publishedId = assignment.documentId;
                if (occupiedObjectIds.find(publishedId) != occupiedObjectIds.end()) {
                    do {
                        publishedId = GameObject::GenerateID();
                    } while (documentIdentity.objects.find(publishedId) != documentIdentity.objects.end() ||
                             publishedObjectIds.find(publishedId) != publishedObjectIds.end());
                    committedObjectIdRemap.emplace(assignment.documentId, publishedId);
                }
                if (!publishedObjectIds.insert(publishedId).second)
                    throw std::logic_error("scene GameObject publication produced a duplicate id");
                stagedToDocumentObjectId.emplace(assignment.stagedId, publishedId);
                assignment.object->m_id = publishedId;
                staging.m_objectsById.emplace(publishedId, assignment.object);
            }
            for (const auto &[component, componentId] : collection.components) {
                if (!componentIds.insert(componentId).second)
                    throw std::invalid_argument("scene contains a duplicate component_id");
                componentIdAssignments.emplace_back(component, componentId);
                componentsByDocumentId.emplace(componentId, component);
            }
            for (const uint64_t componentId : collection.pythonComponents) {
                if (!componentIds.insert(componentId).second)
                    throw std::invalid_argument("scene contains a duplicate component_id");
                pythonComponentIds.push_back(componentId);
            }
        }
        for (const uint64_t id : componentIds) {
            if (hasAuthoringIdentity) {
                if (!documentIdentity.components.count(id))
                    throw std::invalid_argument("Scene snapshot is missing author identity for component " +
                                                std::to_string(id));
            } else
                documentIdentity.components.emplace(id, GenerateGuid());
        }
        for (const auto &[id, guid] : documentIdentity.objects) {
            (void)guid;
            if (objectIds.count(id) || !publishedObjectIds.count(id))
                continue;
            uint64_t freshId;
            do {
                freshId = GameObject::GenerateID();
            } while (documentIdentity.objects.count(freshId) || publishedObjectIds.count(freshId));
            committedObjectIdRemap.emplace(id, freshId);
            publishedObjectIds.insert(freshId);
        }
        for (const auto &[key, identities] :
             {std::pair<const char *, const std::unordered_map<uint64_t, std::string> &>{"nextObjectId",
                                                                                         documentIdentity.objects},
              {"nextComponentId", documentIdentity.components}}) {
            uint64_t largest = 0;
            for (const auto &[id, guid] : identities) {
                (void)guid;
                largest = std::max(largest, id);
            }
            if (j.contains(key) && j[key].get<uint64_t>() <= largest)
                throw std::invalid_argument(std::string(key) + " must exceed all document identities");
        }
        const auto profileIndexed = ProfileClock::now();

        bool requiresFreshComponentIds = false;
        for (const auto &[component, componentId] : componentIdAssignments) {
            if (occupiedComponentIds.count(componentId)) {
                requiresFreshComponentIds = true;
                break;
            }
            Component *occupant = Component::FindByComponentId(componentId);
            if (!occupant || occupant == component)
                continue;
            GameObject *owner = occupant->GetGameObject();
            Scene *ownerScene = owner ? owner->GetScene() : nullptr;
            if (ownerScene != this && ownerScene != &staging) {
                requiresFreshComponentIds = true;
                break;
            }
        }
        for (const uint64_t componentId : pythonComponentIds) {
            if (occupiedComponentIds.count(componentId))
                requiresFreshComponentIds = true;
            Component *occupant = Component::FindByComponentId(componentId);
            if (!occupant)
                continue;
            GameObject *owner = occupant->GetGameObject();
            Scene *ownerScene = owner ? owner->GetScene() : nullptr;
            if (ownerScene != this && ownerScene != &staging)
                requiresFreshComponentIds = true;
        }

        for (auto &pending : staging.m_pendingPyComponents) {
            const auto it = stagedToDocumentObjectId.find(pending.gameObjectId);
            if (it == stagedToDocumentObjectId.end())
                throw std::invalid_argument("pending Python component references an unknown staged object");
            pending.gameObjectId = it->second;
        }

        Component *stagedMainCamera = nullptr;
        if (j.contains("mainCameraComponentId")) {
            if (!j["mainCameraComponentId"].is_number_unsigned())
                throw std::invalid_argument("mainCameraComponentId must be unsigned");
            const uint64_t mainCameraComponentId = j["mainCameraComponentId"].get<uint64_t>();
            const auto cameraIt = componentsByDocumentId.find(mainCameraComponentId);
            if (cameraIt == componentsByDocumentId.end() ||
                std::string_view(cameraIt->second->GetTypeName()) != "Camera")
                throw std::invalid_argument("mainCameraComponentId does not reference a Camera");
            stagedMainCamera = cameraIt->second;
        }

        // Loading a copy while its source Scene is still alive cannot preserve
        // globally unique component IDs. Keep every staging ID in that case so
        // the copied graph is internally consistent and no live registry entry
        // is overwritten.
        std::unordered_map<uint64_t, uint64_t> committedComponentIdRemap;
        if (requiresFreshComponentIds) {
            std::unordered_map<uint64_t, uint64_t> nativeComponentIdRemap;
            nativeComponentIdRemap.reserve(componentIdAssignments.size());
            for (auto &[component, componentId] : componentIdAssignments) {
                nativeComponentIdRemap.emplace(componentId, component->GetComponentID());
                componentId = component->GetComponentID();
            }
            committedComponentIdRemap = std::move(nativeComponentIdRemap);

            // Python components do not have native proxies during staging, so
            // they cannot inherit the fresh IDs allocated to staged native
            // components. Keeping their document IDs here can collide with a
            // freshly allocated Transform/native component (for example a
            // template RenderStack id colliding with a staged Light id), and
            // the next save then produces a scene that strict validation can
            // no longer reopen. Reserve fresh IDs from the same process-wide
            // allocator and publish them through the pending field document
            // consumed by Python restore.
            std::unordered_map<uint64_t, uint64_t> pythonComponentIdRemap;
            pythonComponentIdRemap.reserve(pythonComponentIds.size());
            for (uint64_t &componentId : pythonComponentIds) {
                const uint64_t freshId = Component::GenerateComponentID();
                pythonComponentIdRemap.emplace(componentId, freshId);
                committedComponentIdRemap.emplace(componentId, freshId);
                componentId = freshId;
            }
            for (auto &pending : staging.m_pendingPyComponents) {
                auto field = pending.fieldsDocument.find("__component_id__");
                if (field == pending.fieldsDocument.end() || !field->is_number_unsigned())
                    throw std::invalid_argument("pending Python component is missing an unsigned __component_id__");
                const uint64_t documentId = field->get<uint64_t>();
                const auto remapped = pythonComponentIdRemap.find(documentId);
                if (remapped == pythonComponentIdRemap.end())
                    throw std::logic_error("pending Python component id was not indexed for fresh allocation");
                *field = remapped->second;
            }
        }

        std::unordered_set<uint64_t> publishedComponentIds = occupiedComponentIds;
        for (const auto &[component, id] : componentIdAssignments) {
            (void)component;
            publishedComponentIds.insert(id);
        }
        publishedComponentIds.insert(pythonComponentIds.begin(), pythonComponentIds.end());
        for (const auto &[id, guid] : documentIdentity.components) {
            (void)guid;
            if (componentIds.count(id))
                continue;
            Component *occupant = Component::FindByComponentId(id);
            const auto *owner = occupant ? occupant->GetGameObject() : nullptr;
            const bool otherWorld = occupant && (!owner || owner->GetScene() != this);
            if (!publishedComponentIds.count(id) && !otherWorld)
                continue;
            uint64_t freshId;
            do {
                freshId = Component::GenerateComponentID();
            } while (documentIdentity.components.count(freshId) || publishedComponentIds.count(freshId));
            committedComponentIdRemap.emplace(id, freshId);
            publishedComponentIds.insert(freshId);
        }
        for (const auto &[component, id] : componentIdAssignments) {
            (void)id;
            component->RemapComponentReferences(committedComponentIdRemap);
        }
        auto publishedIdentity =
            RemapSceneAuthoringIdentity(documentIdentity, committedObjectIdRemap, committedComponentIdRemap);

        auto &componentRegistry = Component::GetInstanceRegistry();
        componentRegistry.reserve(componentRegistry.size() + componentIdAssignments.size());
        using ComponentRegistry = std::remove_reference_t<decltype(componentRegistry)>;
        std::vector<ComponentRegistry::node_type> stagedRegistryNodes;
        stagedRegistryNodes.reserve(componentIdAssignments.size());
        for (const auto &[component, componentId] : componentIdAssignments) {
            (void)componentId;
            auto node = componentRegistry.extract(component->m_componentId);
            if (node.empty())
                throw std::logic_error("staging component was not present in the instance registry");
            stagedRegistryNodes.push_back(std::move(node));
        }
        const auto profileValidated = ProfileClock::now();

        // Commit starts here. All schema/factory/component validation has completed.
        m_mainCamera = nullptr;
        SceneManager::Instance().ClearComponentRegistries(this);
        RetireRootObjects();
        m_hasStarted = false;

        m_name = std::move(staging.m_name);
        m_physicsBackend = staging.m_physicsBackend;
        m_hasCommittedDocument = true;
        if (m_runtimeWorld && m_runtimeWorld->scenes.active == this)
            PhysicsWorld::Instance().ConfigureSceneBackend(*m_runtimeWorld, m_physicsBackend);
        m_isPlaying = staging.m_isPlaying;
        m_environment = staging.m_environment;
        m_pendingPyComponents = std::move(staging.m_pendingPyComponents);
        for (size_t i = 0; i < componentIdAssignments.size(); ++i) {
            auto &[component, componentId] = componentIdAssignments[i];
            AssetDependencyGraph::Instance().RekeyRuntimeDependencies(component->GetInstanceGuid(),
                                                                      std::to_string(componentId));
            component->m_componentId = componentId;
            Component::EnsureNextComponentID(componentId);
            auto &node = stagedRegistryNodes[i];
            node.key() = componentId;
            node.mapped() = component;
            componentRegistry.insert(std::move(node));
        }
        m_objectsById = std::move(staging.m_objectsById);
        m_authoringIdentity = std::move(publishedIdentity);
        for (auto &root : staging.m_rootObjects) {
            root->SetScene(this);
            m_rootObjects.push_back(std::move(root));
        }
        ++m_structureVersion;
        for (const auto &root : m_rootObjects)
            PhysicsECSStore::Instance().PublishHierarchyOwnership(root.get());

        // Documents preserve GameObject IDs. Advance the process-wide allocator
        // before Awake can create more objects, otherwise a fresh object after
        // loading can overwrite an existing ID in m_objectsById.
        for (const auto &[documentId, publishedId] : committedObjectIdRemap) {
            (void)documentId;
            GameObject::EnsureNextID(publishedId);
        }
        for (const auto &[id, guid] : m_authoringIdentity.objects) {
            (void)guid;
            GameObject::EnsureNextID(id);
            m_nextDocumentObjectId = std::max(m_nextDocumentObjectId, id + 1);
        }
        for (const auto &[id, guid] : m_authoringIdentity.components) {
            (void)guid;
            Component::EnsureNextComponentID(id);
            m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, id + 1);
        }
        m_nextDocumentObjectId = std::max(m_nextDocumentObjectId, j.value("nextObjectId", uint64_t{1}));
        m_nextDocumentComponentId = std::max(m_nextDocumentComponentId, j.value("nextComponentId", uint64_t{1}));
        GameObject::EnsureNextID(m_nextDocumentObjectId - 1);
        Component::EnsureNextComponentID(m_nextDocumentComponentId - 1);
        if (objectIdRemap)
            *objectIdRemap = std::move(committedObjectIdRemap);
        if (componentIdRemap)
            *componentIdRemap = std::move(committedComponentIdRemap);
        const auto profileCommitted = ProfileClock::now();

        // Run native Awake callbacks before Python component restoration.
        // Python restores the proxies in m_pendingPyComponents after this call.
        // The native pass rebuilds the MeshRenderer, Rigidbody, and Collider registries.
        std::vector<ObjectHandle> publishedRoots;
        for (const auto &root : m_rootObjects)
            publishedRoots.push_back(root->GetHandle());
        for (auto root : publishedRoots)
            AwakeObject(ResolveGameObject(root));
        const auto profileAwake = ProfileClock::now();

        // Restore main camera reference from component ID
        if (stagedMainCamera)
            m_mainCamera = static_cast<Camera *>(stagedMainCamera);

        MarkTemporalDiscontinuity();

        const auto profileEnd = ProfileClock::now();
        if (elapsedMs(profileStart, profileEnd) >= 20.0) {
            INXLOG_INFO("[Perf] Scene deserialize: total=", elapsedMs(profileStart, profileEnd),
                        "ms stage=", elapsedMs(profileStart, profileStaged),
                        "ms index=", elapsedMs(profileStaged, profileIndexed),
                        "ms validate=", elapsedMs(profileIndexed, profileValidated),
                        "ms commit=", elapsedMs(profileValidated, profileCommitted),
                        "ms awake=", elapsedMs(profileCommitted, profileAwake),
                        "ms finish=", elapsedMs(profileAwake, profileEnd), "ms roots=", m_rootObjects.size(),
                        " objects=", m_objectsById.size());
        }

        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("Scene::Deserialize failed for scene '", m_name, "': ", e.what());
        return false;
    }
}

bool Scene::SaveToFile(const std::string &path) const
{
    try {
        PrepareSceneAssetReferencesForSave(*this);
        const std::string jsonStr = SerializeAuthoring();
        DocumentStore::Instance().WriteAndWait(path, jsonStr);
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("Scene::SaveToFile failed for '", path, "': ", e.what());
        return false;
    }
}

void Scene::SetMainCamera(Camera *camera)
{
    if (camera) {
        GameObject *owner = camera->GetGameObject();
        if (!owner || owner->GetScene() != this)
            throw std::invalid_argument("Scene.main_camera must reference a Camera owned by this Scene");
    }
    if (m_mainCamera == camera)
        return;

    m_mainCamera = camera;
    ++m_structureVersion;
}

namespace
{
bool CameraRendersBefore(const Camera *lhs, const Camera *rhs)
{
    if (lhs->GetDepth() != rhs->GetDepth())
        return lhs->GetDepth() < rhs->GetDepth();
    return lhs->GetComponentID() < rhs->GetComponentID();
}
} // namespace

const std::vector<Camera *> &Scene::GetCameraCandidates() const
{
    if (m_cameraCandidatesVersion != m_structureVersion) {
        m_cameraCandidates.clear();
        for (GameObject *object : GetAllObjects()) {
            if (Camera *camera = object->GetComponent<Camera>())
                m_cameraCandidates.push_back(camera);
        }
        m_cameraCandidatesVersion = m_structureVersion;
    }
    return m_cameraCandidates;
}

template <typename Visitor> void Scene::ForEachActiveGameCamera(Camera *editorCam, const Visitor &visit) const
{
    const auto visitScene = [&](const Scene &scene) {
        for (Camera *camera : scene.GetCameraCandidates()) {
            if (camera != editorCam && camera->IsEnabled() && camera->GetGameObject()->IsActiveInHierarchy())
                visit(camera);
        }
    };
    const SceneManager &manager = SceneManager::Instance();
    if (this == manager.GetActiveScene()) {
        for (const auto &loadedScene : manager.GetAllScenes()) {
            if (loadedScene)
                visitScene(*loadedScene);
        }
        Scene *persistentScene = manager.GetRuntimePersistentScene();
        if (persistentScene)
            visitScene(*persistentScene);
    } else {
        visitScene(*this);
    }
}

Camera *Scene::FindGameCamera(Camera *editorCam)
{
    // The authored preference is persistent. Disabling it temporarily falls
    // back to another active camera without destroying the user's selection.
    if (m_mainCamera && m_mainCamera != editorCam) {
        GameObject *go = m_mainCamera->GetGameObject();
        if (go && go->GetScene() == this && go->IsActiveInHierarchy() && m_mainCamera->IsEnabled()) {
            return m_mainCamera;
        }
    }

    Camera *primary = nullptr;
    ForEachActiveGameCamera(editorCam, [&](Camera *camera) {
        if (!primary || CameraRendersBefore(camera, primary))
            primary = camera;
    });
    return primary;
}

std::vector<Camera *> Scene::GetActiveGameCameras(Camera *editorCam) const
{
    std::vector<Camera *> cameras;
    ForEachActiveGameCamera(editorCam, [&](Camera *camera) { cameras.push_back(camera); });
    std::sort(cameras.begin(), cameras.end(), CameraRendersBefore);
    return cameras;
}

bool Scene::HasActiveShadowCastingLights() const
{
    if (m_runtimeWorld && SceneManager::Instance().IsRuntimeScene(this)) {
        for (const Light *light : m_runtimeWorld->render.activeLights) {
            if (light && light->IsEnabled() && light->GetShadows() != LightShadows::None) {
                const GameObject *go = light->GetGameObject();
                if (go && go->GetScene() == this && go->IsActiveInHierarchy())
                    return true;
            }
        }
        return false;
    }
    const auto visit = [&](const auto &self, const GameObject *obj) -> bool {
        if (!obj || !obj->IsActive())
            return false;
        for (Light *light : obj->GetComponents<Light>()) {
            if (light && light->IsEnabled() && light->GetShadows() != LightShadows::None)
                return true;
        }
        for (const auto &child : obj->GetChildren()) {
            if (self(self, child.get()))
                return true;
        }
        return false;
    };
    for (const auto &root : m_rootObjects) {
        if (visit(visit, root.get()))
            return true;
    }
    return false;
}

} // namespace infernux
