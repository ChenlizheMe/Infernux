#include "WorldSnapshot.h"

#include <Jolt/Physics/StateRecorderImpl.h>
#include "ArticulationBody.h"
#include "GameObject.h"
#include "Rigidbody.h"
#include "RuntimeWorld.h"
#include "Scene.h"
#include "SceneManager.h"
#include "Transform.h"
#include "physics/JoltCpuControl.h"
#include "physics/JoltCpuScene.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsECSStore.h"
#include "physics/PhysicsWorld.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace infernux
{

namespace
{
constexpr uint8_t kSnapshotMagic[8] = {'I', 'N', 'X', 'W', 'S', 'N', 'P', '1'};
constexpr uint32_t kSnapshotVersion = 7u;

class ByteWriter
{
  public:
    std::vector<uint8_t> buf;

    void WriteRaw(const void *src, size_t len)
    {
        if (len == 0)
            return;
        const size_t pos = buf.size();
        buf.resize(pos + len);
        std::memcpy(buf.data() + pos, src, len);
    }

    template <typename T> void WritePod(const T &value)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        WriteRaw(&value, sizeof(T));
    }
    template <typename T> void WriteVector(const std::vector<T> &values)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        WritePod(static_cast<uint64_t>(values.size()));
        WriteRaw(values.data(), values.size() * sizeof(T));
    }
};

class ByteReader
{
  public:
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t cursor = 0;

    void ReadRaw(void *dst, size_t len)
    {
        if (len > size - cursor)
            throw std::runtime_error("WorldSnapshot::FromBytes: truncated snapshot stream");
        if (len > 0)
            std::memcpy(dst, data + cursor, len);
        cursor += len;
    }

    template <typename T> T ReadPod()
    {
        static_assert(std::is_trivially_copyable_v<T>);
        T out{};
        ReadRaw(&out, sizeof(T));
        return out;
    }
    size_t ReadCount(size_t minimumBytes)
    {
        const auto count = ReadPod<uint64_t>();
        if (count > (size - cursor) / minimumBytes)
            throw std::runtime_error("WorldSnapshot::FromBytes: invalid snapshot array size");
        return static_cast<size_t>(count);
    }
    template <typename T> std::vector<T> ReadVector()
    {
        static_assert(std::is_trivially_copyable_v<T>);
        std::vector<T> values(ReadCount(sizeof(T)));
        ReadRaw(values.data(), values.size() * sizeof(T));
        return values;
    }
};

void CollectSceneObjects(Scene *scene, uint32_t sceneSlot, const TransformECSStore &tfStore,
                         const PhysicsECSStore &phyStore, const PhysicsDomain &domain,
                         std::vector<WorldSnapshot::TransformEntry> &outTransforms,
                         std::vector<WorldSnapshot::RigidbodyEntry> &outRigidbodies)
{
    if (!scene)
        return;
    for (GameObject *go : scene->GetAllObjects()) {
        if (!go)
            continue;
        const uint64_t objectId = go->GetID();
        // GPU poses are authoritative. Materialize before copying the local
        // Transform cache so the later Rigidbody read cannot change a Transform
        // that has already been captured (and become an authored teleport).
        if (domain.UsesGpu() && go->GetComponent<Rigidbody>() && go->GetTransform())
            (void)go->GetTransform()->GetWorldPosition();
        if (Transform *tf = go->GetTransform()) {
            const auto h = tf->GetECSHandle();
            if (tfStore.IsValid(h)) {
                const auto snap = tfStore.GetSnapshot(h);
                WorldSnapshot::TransformEntry entry;
                entry.sceneSlot = sceneSlot;
                entry.objectId = objectId;
                entry.activeSelf = go->IsActive() ? 1 : 0;
                entry.componentCount = static_cast<uint32_t>(go->GetAllComponents().size());
                entry.parentId = go->GetParent() ? go->GetParent()->GetID() : 0;
                entry.localPosition = snap.localPosition;
                entry.localEulerAngles = snap.localEulerAngles;
                entry.localRotation = snap.localRotation;
                entry.cachedWorldEulerAngles = snap.cachedWorldEulerAngles;
                entry.localScale = snap.localScale;
                entry.cachedWorldMatrix = snap.cachedWorldMatrix;
                entry.hasCachedWorldEulerAngles = snap.hasCachedWorldEulerAngles ? 1 : 0;
                entry.worldEulerExact = snap.worldEulerExact ? 1 : 0;
                entry.dirty = snap.dirty ? 1 : 0;
                entry.worldMatrixDirty = snap.worldMatrixDirty ? 1 : 0;
                outTransforms.push_back(entry);
            }
        }
        if (auto *rb = go->GetComponent<Rigidbody>()) {
            const auto rbHandle = rb->GetECSHandle();
            if (phyStore.IsValid(rbHandle)) {
                const auto &rbData = phyStore.GetRigidbody(rbHandle);
                WorldSnapshot::RigidbodyEntry rbEntry;
                rbEntry.sceneSlot = sceneSlot;
                rbEntry.objectId = objectId;
                rbEntry.position =
                    go->GetTransform() ? go->GetTransform()->GetWorldPosition() : rbData.currentPhysicsPosition;
                rbEntry.rotation =
                    go->GetTransform() ? go->GetTransform()->GetWorldRotation() : rbData.currentPhysicsRotation;
                rbEntry.linearVelocity = rbData.linearVelocity;
                rbEntry.angularVelocity = rbData.angularVelocity;
                rbEntry.hasPhysicsPose = rbData.hasPhysicsPose ? 1 : 0;
                rbEntry.wasSleeping = rbData.wasSleeping ? 1 : 0;

                if (phyStore.IsValid(rbData.actorHandle)) {
                    const uint32_t bodyId = phyStore.GetActor(rbData.actorHandle).bodyId;
                    if (domain.cpuScene && bodyId != UINT32_MAX && domain.cpuScene->HasBody(bodyId)) {
                        bool sleeping = false;
                        const auto motion =
                            domain.cpuScene->ReadMotionState(bodyId, PhysicsStateFields::All, &sleeping);
                        rbEntry.position = motion.position;
                        rbEntry.rotation = motion.rotation;
                        rbEntry.linearVelocity = motion.linearVelocity;
                        rbEntry.angularVelocity = motion.angularVelocity;
                        rbEntry.wasSleeping = sleeping ? 1 : 0;
                    }
                }
                outRigidbodies.push_back(rbEntry);
            }
        }
    }
}

Scene *ResolveSceneSlot(const RuntimeWorld &world, uint32_t sceneSlot) noexcept
{
    if (sceneSlot == UINT32_MAX)
        return world.scenes.persistent.get();
    if (sceneSlot < world.scenes.loaded.size())
        return world.scenes.loaded[sceneSlot].get();
    return nullptr;
}

void RequireSnapshotBoundary(const RuntimeWorld &world)
{
    if (!world.physics->UsesGpu() && !world.physics->cpuScene)
        throw std::logic_error("World snapshots require a live physics scene");
    if (world.physics->UsesGpu() && (!world.physics->nativeRuntime || !world.physics->nativeFixedPublication))
        throw std::logic_error("World snapshots require an initialized GPU physics publication");
    if (world.frame.phase != RuntimeWorld::FramePhase::Idle ||
        world.simulation.fixedPhase != RuntimeWorld::FixedPhase::Idle || world.physics->stepPending)
        throw std::logic_error("World snapshots require a completed simulation frame");
    const auto &store = *world.stores.physics;
    if ((world.physics->cpuControl && world.physics->cpuControl->HasPending()) ||
        !world.physics->gpuBodyCommands.empty() || !world.physics->gpuJointEdits.empty() ||
        world.physics->nativeTopologyQueued || world.physics->nativeTopology || world.physics->nativeEdit ||
        world.physics->nativeFixedAdmission || world.physics->nativeNeedsLayout ||
        world.physics->nativeBodyLayoutDirty || world.physics->gpuJointLayoutDirty ||
        !world.physics->pendingStaticMoves.empty() || !world.physics->recreateActors.empty() ||
        store.HasDirtyColliders(world) || store.HasPendingBodyCreations(world) ||
        store.HasPendingBroadphaseAdds(world) || store.HasPendingBroadphaseRemoves(world) ||
        store.HasPendingJointDependencies(world))
        throw std::logic_error("World snapshots require published physics authoring changes");
}

std::vector<std::shared_ptr<PhysicsParticipant>> CheckpointParticipants(const PhysicsDomain &domain)
{
    std::vector<std::shared_ptr<PhysicsParticipant>> result;
    for (const auto &entry : domain.participants) {
        auto participant = entry.lock();
        if (!participant || participant->IsRetired())
            continue;
        if (!participant->IsReady())
            throw std::logic_error("World snapshots require prepared physics participants");
        result.push_back(std::move(participant));
    }
    return result;
}

std::vector<std::array<uint64_t, 3>> SnapshotComponents(const RuntimeWorld &world)
{
    std::vector<std::array<uint64_t, 3>> result;
    const auto append = [&](const Scene *scene) {
        if (!scene)
            return;
        for (const auto *object : scene->GetAllObjects()) {
            if (!object)
                continue;
            for (const auto &component : object->GetAllComponents())
                if (component)
                    result.push_back(
                        {object->GetID(), component->GetComponentID(), component->GetLifetimeGeneration()});
        }
    };
    for (const auto &scene : world.scenes.loaded)
        append(scene.get());
    append(world.scenes.persistent.get());
    std::sort(result.begin(), result.end());
    return result;
}

std::vector<std::array<uint64_t, 3>> SnapshotActors(const PhysicsDomain &domain)
{
    std::vector<std::array<uint64_t, 3>> ids;
    ids.reserve(domain.bodyActors.size());
    const auto &store = *domain.owner.stores.physics;
    for (const auto &[id, registration] : domain.bodyActors) {
        const auto &actor = store.GetActor(registration.actor);
        ids.push_back({id, actor.shapeRevision, actor.bodyInBroadphase});
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

// Snapshot identity covers published numerical author parameters as well as
// joint IDs. Restoration cannot silently combine older device settings with
// newer author-side component settings. These bytes live only in this process.
std::vector<uint8_t> SnapshotPhysicsAuthors(const PhysicsDomain &domain)
{
    ByteWriter writer;
    const auto writeReactionSettings = [&](const PhysicsJointReactionSettings &settings) {
        writer.WritePod(settings.breakForce);
        writer.WritePod(settings.breakTorque);
        writer.WritePod(uint8_t(settings.reportReaction));
    };
    const auto &store = *domain.owner.stores.physics;
    for (const auto &identity : SnapshotActors(domain)) {
        const auto &registration = domain.bodyActors.at(static_cast<uint32_t>(identity[0]));
        const auto &actor = store.GetActor(registration.actor);
        writer.WritePod(identity[0]);
        writer.WritePod(static_cast<uint8_t>(actor.rigidbody != nullptr));
        if (actor.rigidbody) {
            const auto &body = store.GetRigidbody(actor.rigidbody->GetECSHandle());
            writer.WritePod(body.mass);
            writer.WritePod(body.drag);
            writer.WritePod(body.angularDrag);
            writer.WritePod(static_cast<uint8_t>(body.useGravity));
            writer.WritePod(static_cast<uint8_t>(body.isKinematic));
            writer.WritePod(body.constraints);
            writer.WritePod(body.collisionDetectionMode);
            writer.WritePod(body.interpolation);
            writer.WritePod(body.maxAngularVelocity);
            writer.WritePod(body.maxLinearVelocity);
            const auto &mass = actor.rigidbody->GetAuthoredMassProperties();
            writer.WritePod(static_cast<uint8_t>(mass.has_value()));
            if (mass) {
                writer.WritePod(mass->center);
                writer.WritePod(mass->moments);
                writer.WritePod(mass->rotation);
            }
            if (const auto *articulation = dynamic_cast<const ArticulationBody *>(actor.rigidbody)) {
                writer.WritePod(articulation->GetTargetPosition());
                writer.WritePod(articulation->GetStiffness());
                writer.WritePod(articulation->GetDamping());
            }
        }
    }
    for (const auto &[id, joint] : domain.gpuJointAuthors) {
        writer.WritePod(id);
        writer.WritePod(joint.ownerBody);
        writer.WritePod(joint.connectedBody);
        writer.WritePod(joint.ownerLocalAnchor);
        writer.WritePod(static_cast<uint8_t>(joint.enableCollision));
        writer.WritePod(static_cast<uint8_t>(joint.settings.index()));
        std::visit([&](const auto &settings) { writer.WritePod(settings); }, joint.settings);
        writer.WritePod(static_cast<uint8_t>(joint.poseTarget.has_value()));
        if (joint.poseTarget)
            writer.WritePod(*joint.poseTarget);
        writeReactionSettings(joint.reactionSettings);
    }
    if (domain.cpuScene)
        for (const auto &constraint : domain.cpuScene->System().GetConstraints()) {
            const auto id = constraint->GetUserData();
            const auto &joint = *domain.cpuControl->FindJoint(id);
            writer.WritePod(id);
            writer.WritePod(joint.binding.ownerBody);
            writer.WritePod(joint.binding.connectedBody);
            writer.WritePod(joint.binding.ownerLocalAnchor);
            writer.WritePod(joint.binding.connectedLocalAnchor);
            writer.WritePod(uint8_t(joint.enableCollision));
            writer.WritePod(uint8_t(joint.settings.index()));
            std::visit([&](const auto &settings) { writer.WritePod(settings); }, joint.settings);
            writeReactionSettings(joint.reactionSettings);
        }
    for (const auto &[pair, policy] : domain.colliderPairs)
        if (policy.user)
            writer.WritePod(pair);
    return std::move(writer.buf);
}

std::vector<uint64_t> SnapshotJoints(const JoltCpuScene &scene)
{
    const auto constraints = scene.System().GetConstraints();
    std::vector<uint64_t> ids;
    ids.reserve(constraints.size());
    for (const auto &constraint : constraints)
        ids.push_back(constraint->GetUserData());
    return ids;
}
} // namespace

WorldSnapshot WorldSnapshot::Capture(RuntimeWorld &world)
{
    RequireSnapshotBoundary(world);
    const WorldExecutionScope worldScope(&world);
    world.physics->ConsumeRestoredJointReactions();
    WorldSnapshot snap;
    snap.sourceWorldId = world.id;
    snap.sourceEpoch = world.simulation.simulationEpoch;
    snap.transformStructure = world.stores.transforms->GetStructuralVersion();

    const auto &sim = world.simulation;
    snap.clocks.fixedTimeStep = sim.fixedTimeStep;
    snap.clocks.fixedTimeAccumulator = sim.fixedTimeAccumulator;
    snap.clocks.maxFixedDeltaTime = sim.maxFixedDeltaTime;
    snap.clocks.timeScale = sim.timeScale;
    snap.clocks.time = sim.frameTime.time;
    snap.clocks.unscaledTime = sim.frameTime.unscaledTime;
    snap.clocks.deltaTime = sim.frameTime.deltaTime;
    snap.clocks.unscaledDeltaTime = sim.frameTime.unscaledDeltaTime;
    snap.clocks.smoothDeltaTime = sim.frameTime.smoothDeltaTime;
    snap.clocks.fixedTime = sim.fixedTime;
    snap.clocks.fixedUnscaledTime = sim.fixedUnscaledTime;

    const auto &tfStore = *world.stores.transforms;
    const auto &phyStore = *world.stores.physics;
    const auto &domain = *world.physics;
    const auto participants = CheckpointParticipants(domain);
    snap.actors = SnapshotActors(domain);
    snap.components = SnapshotComponents(world);
    snap.gravity = domain.gravity;
    snap.physicsAuthors = SnapshotPhysicsAuthors(domain);
    snap.jointReactions.reserve(domain.jointReactions.size());
    for (const auto &[id, reaction] : domain.jointReactions)
        snap.jointReactions.push_back(reaction);
    snap.usesGpuPhysics = domain.UsesGpu() ? 1 : 0;
    snap.bodyIdentityRevision = domain.bodyIdentityRevision;
    snap.surfaceRevision = domain.surfaceRevision;
    snap.randomState = Random::CaptureStorage(*world.random);

    for (uint32_t i = 0; i < static_cast<uint32_t>(world.scenes.loaded.size()); ++i) {
        CollectSceneObjects(world.scenes.loaded[i].get(), i, tfStore, phyStore, domain, snap.transforms,
                            snap.rigidbodies);
    }
    if (world.scenes.persistent) {
        CollectSceneObjects(world.scenes.persistent.get(), UINT32_MAX, tfStore, phyStore, domain, snap.transforms,
                            snap.rigidbodies);
    }

    if (domain.UsesGpu()) {
        snap.gpuState = world.physics->nativeRuntime->CaptureWorldSnapshot(world.id);
        const auto worldRow = domain.nativeRuntime->EnrolledRow(world.id);
        const auto &bodyBytes = snap.gpuState.state.at(snap.gpuState.state.size() - 2);
        for (auto &entry : snap.rigidbodies) {
            const auto *scene = ResolveSceneSlot(world, entry.sceneSlot);
            auto *object = scene ? scene->FindByID(entry.objectId) : nullptr;
            auto *body = object ? object->GetComponent<Rigidbody>() : nullptr;
            if (!body)
                continue;
            const auto &data = phyStore.GetRigidbody(body->GetECSHandle());
            if (!phyStore.IsValid(data.actorHandle))
                continue;
            const auto row = domain.nativeRuntime->BodyRow(worldRow, phyStore.GetActor(data.actorHandle).bodyId);
            if (!row)
                continue;
            physics::inxphygpu::InxPhyGpuBodyState state;
            std::memcpy(&state, bodyBytes.data() + *row * sizeof(state), sizeof(state));
            entry.position = {state.pose.position[0], state.pose.position[1], state.pose.position[2]};
            entry.rotation = {state.pose.rotation[0], state.pose.rotation[1], state.pose.rotation[2],
                              state.pose.rotation[3]};
            entry.linearVelocity = {state.linearVelocity[0], state.linearVelocity[1], state.linearVelocity[2]};
            entry.angularVelocity = {state.angularVelocity[0], state.angularVelocity[1], state.angularVelocity[2]};
            entry.wasSleeping = state.centerOfMass[3] != 0.0f;
            entry.hasPhysicsPose = 1;
        }
        for (const auto &[id, joint] : domain.gpuJointAuthors)
            snap.joints.push_back(id);
    } else {
        const std::shared_lock lock(domain.cpuScene->QueryMutex());
        snap.joints = SnapshotJoints(*domain.cpuScene);
        JPH::StateRecorderImpl recorder;
        domain.cpuScene->System().SaveState(recorder);
        const std::string raw = recorder.GetData();
        snap.joltStateBytes.assign(reinterpret_cast<const uint8_t *>(raw.data()),
                                   reinterpret_cast<const uint8_t *>(raw.data()) + raw.size());
    }

    snap.participantStates.reserve(participants.size());
    for (const auto &participant : participants)
        snap.participantStates.push_back(participant->CaptureCheckpoint());
    snap.cdsArena = ComponentDataStore::Instance().CaptureArenaSnapshot(world.stores.cdsArenaId);
    return snap;
}

void WorldSnapshot::ValidateRestore(const RuntimeWorld &world, const WorldSnapshot &snapshot)
{
    RequireSnapshotBoundary(world);
    if (world.id != snapshot.sourceWorldId || world.simulation.simulationEpoch != snapshot.sourceEpoch ||
        snapshot.usesGpuPhysics != static_cast<uint8_t>(world.physics->UsesGpu()) ||
        (!snapshot.usesGpuPhysics && snapshot.joltStateBytes.empty()))
        throw std::invalid_argument("World snapshot restore requires the same live world and physics backend");
    if (world.stores.transforms->GetStructuralVersion() != snapshot.transformStructure ||
        SnapshotActors(*world.physics) != snapshot.actors || SnapshotComponents(world) != snapshot.components ||
        world.physics->bodyIdentityRevision != snapshot.bodyIdentityRevision ||
        world.physics->surfaceRevision != snapshot.surfaceRevision)
        throw std::invalid_argument("World snapshot scene topology has changed");
    if (SnapshotPhysicsAuthors(*world.physics) != snapshot.physicsAuthors)
        throw std::invalid_argument("World snapshot published physical parameters have changed");
    uint64_t previousJoint = 0;
    for (const auto &reaction : snapshot.jointReactions) {
        if (reaction.jointId <= previousJoint || !world.physics->FindJointOwner(reaction.jointId))
            throw std::invalid_argument("World snapshot contains an invalid joint reaction identity");
        previousJoint = reaction.jointId;
    }
    const auto participants = CheckpointParticipants(*world.physics);
    if (participants.size() != snapshot.participantStates.size())
        throw std::invalid_argument("World snapshot participant topology has changed");
    for (size_t i = 0; i < participants.size(); ++i)
        participants[i]->ValidateCheckpoint(snapshot.participantStates[i]);
    for (const auto &entry : snapshot.transforms) {
        const auto *scene = ResolveSceneSlot(world, entry.sceneSlot);
        const auto *object = scene ? scene->FindByID(entry.objectId) : nullptr;
        const auto *parent = object ? object->GetParent() : nullptr;
        if (!object || (parent ? parent->GetID() : 0) != entry.parentId ||
            object->GetAllComponents().size() != entry.componentCount)
            throw std::invalid_argument("World snapshot Transform hierarchy has changed");
    }
    if (world.physics->UsesGpu()) {
        std::vector<uint64_t> joints;
        for (const auto &[id, joint] : world.physics->gpuJointAuthors)
            joints.push_back(id);
        if (joints != snapshot.joints)
            throw std::invalid_argument("World snapshot constraint topology has changed");
        world.physics->nativeRuntime->ValidateWorldSnapshot(world.id, snapshot.gpuState);
    } else {
        const std::shared_lock lock(world.physics->cpuScene->QueryMutex());
        if (SnapshotJoints(*world.physics->cpuScene) != snapshot.joints)
            throw std::invalid_argument("World snapshot constraint topology has changed");
    }
    ComponentDataStore::Instance().ValidateArenaSnapshot(world.stores.cdsArenaId, snapshot.cdsArena);
}

void WorldSnapshot::Restore(RuntimeWorld &world, const WorldSnapshot &snapshot)
{
    ValidateRestore(world, snapshot);
    RestoreValidated(world, snapshot, nullptr, true);
}

void WorldSnapshot::RestoreValidated(
    RuntimeWorld &world, const WorldSnapshot &snapshot,
    const std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> &preRestoredGpuPublication,
    bool publishRenderer)
{
    const WorldExecutionScope worldScope(&world);
    auto &domain = *world.physics;
    domain.gravity = snapshot.gravity;
    if (domain.UsesGpu()) {
        std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> pubPtr = preRestoredGpuPublication;
        if (!pubPtr) {
            auto publication = domain.nativeRuntime->RestoreWorldSnapshot(world.id, snapshot.gpuState);
            pubPtr = std::make_shared<const physics::inxphygpu::InxPhyGpuFixedPublication>(std::move(publication));
        }
        domain.nativeFixedPublication = std::move(pubPtr);
        domain.requestedMotion.clear();
        domain.cachedJointMotion.clear();
        domain.presentationPoseReads.reset();
        domain.queryGeneration.fetch_add(1, std::memory_order_release);
        domain.rendering.ready.reset();
        domain.rendering.pendingAsync.reset();
        domain.rendering.acceptedKeys.reset();
    } else {
        const std::unique_lock lock(domain.cpuScene->QueryMutex());
        JPH::StateRecorderImpl recorder;
        recorder.WriteBytes(snapshot.joltStateBytes.data(), snapshot.joltStateBytes.size());
        recorder.Rewind();
        domain.cpuScene->System().SetGravity(JPH::Vec3(snapshot.gravity.x, snapshot.gravity.y, snapshot.gravity.z));
        if (!domain.cpuScene->System().RestoreState(recorder))
            throw std::runtime_error("Jolt rejected the world snapshot");
        std::vector<uint64_t> broken;
        for (const auto &reaction : snapshot.jointReactions)
            if (reaction.breakSubstep != UINT32_MAX)
                broken.push_back(reaction.jointId);
        domain.cpuScene->Constraints().RestoreBrokenJoints(broken);
        domain.requestedMotion.clear();
        domain.queryGeneration.fetch_add(1, std::memory_order_release);
    }
    const auto participants = CheckpointParticipants(domain);
    for (size_t i = 0; i < participants.size(); ++i)
        participants[i]->RestoreCheckpoint(snapshot.participantStates[i]);
    domain.RestoreJointReactions(snapshot.jointReactions);
    Random::RestoreStorage(*world.random, snapshot.randomState);
    auto &sim = world.simulation;
    sim.fixedTimeStep = snapshot.clocks.fixedTimeStep;
    sim.fixedTimeAccumulator = snapshot.clocks.fixedTimeAccumulator;
    sim.maxFixedDeltaTime = snapshot.clocks.maxFixedDeltaTime;
    sim.timeScale = snapshot.clocks.timeScale;
    sim.frameTime.time = snapshot.clocks.time;
    sim.frameTime.unscaledTime = snapshot.clocks.unscaledTime;
    sim.frameTime.deltaTime = snapshot.clocks.deltaTime;
    sim.frameTime.unscaledDeltaTime = snapshot.clocks.unscaledDeltaTime;
    sim.frameTime.smoothDeltaTime = snapshot.clocks.smoothDeltaTime;
    sim.fixedTime = snapshot.clocks.fixedTime;
    sim.fixedUnscaledTime = snapshot.clocks.fixedUnscaledTime;

    auto &tfStore = *world.stores.transforms;
    for (const auto &entry : snapshot.transforms) {
        Scene *scene = ResolveSceneSlot(world, entry.sceneSlot);
        if (!scene)
            continue;
        GameObject *go = scene->FindByID(entry.objectId);
        if (!go || !go->GetTransform())
            continue;
        if (go->IsActive() != (entry.activeSelf != 0))
            go->SetActive(entry.activeSelf != 0);
        Transform *tf = go->GetTransform();
        const auto h = tf->GetECSHandle();
        if (!tfStore.IsValid(h))
            continue;
        TransformECSData data;
        data.localPosition = entry.localPosition;
        data.localEulerAngles = entry.localEulerAngles;
        data.localRotation = entry.localRotation;
        data.cachedWorldEulerAngles = entry.cachedWorldEulerAngles;
        data.hasCachedWorldEulerAngles = entry.hasCachedWorldEulerAngles != 0;
        data.worldEulerExact = entry.worldEulerExact != 0;
        data.localScale = entry.localScale;
        data.dirty = true;
        data.cachedWorldMatrix = entry.cachedWorldMatrix;
        data.worldMatrixDirty = true;
        data.owner = tf;
        tfStore.SetSnapshot(h, data);
    }
    for (const auto &scene : world.scenes.loaded) {
        if (scene) {
            tfStore.SyncSceneWorldMatrices(scene.get());
            scene->MarkTemporalDiscontinuity();
        }
    }
    if (world.scenes.persistent) {
        tfStore.SyncSceneWorldMatrices(world.scenes.persistent.get());
        world.scenes.persistent->MarkTemporalDiscontinuity();
    }
    tfStore.BumpGlobalTransformSerial();

    auto &phyStore = *world.stores.physics;
    for (const auto &rbEntry : snapshot.rigidbodies) {
        Scene *scene = ResolveSceneSlot(world, rbEntry.sceneSlot);
        if (!scene)
            continue;
        GameObject *go = scene->FindByID(rbEntry.objectId);
        if (!go)
            continue;
        auto *rb = go->GetComponent<Rigidbody>();
        if (!rb)
            continue;
        const auto rbHandle = rb->GetECSHandle();
        if (!phyStore.IsValid(rbHandle))
            continue;
        auto &rbData = phyStore.GetRigidbody(rbHandle);
        rbData.linearVelocity = rbEntry.linearVelocity;
        rbData.angularVelocity = rbEntry.angularVelocity;
        rbData.lastSyncedPosition = rbEntry.position;
        rbData.lastSyncedRotation = rbEntry.rotation;
        rbData.hasSyncedOnce = true;
        if (const auto *transform = go->GetTransform())
            rbData.lastAuthoredPoseRevision = tfStore.GetAuthoredPoseRevision(transform->GetECSHandle());
        rbData.physicsTargetSources = {};
        if (phyStore.IsValid(rbData.actorHandle)) {
            auto &actor = phyStore.GetActor(rbData.actorHandle);
            actor.lastSyncedPos = rbEntry.position;
            actor.lastSyncedRot = rbEntry.rotation;
            actor.ancestorPoseChannels = 0;
        }
        rbData.previousPhysicsPosition = rbEntry.position;
        rbData.previousPhysicsRotation = rbEntry.rotation;
        rbData.currentPhysicsPosition = rbEntry.position;
        rbData.currentPhysicsRotation = rbEntry.rotation;
        rbData.hasPhysicsPose = rbEntry.hasPhysicsPose != 0;
        rbData.wasSleeping = rbEntry.wasSleeping != 0;
    }

    ComponentDataStore::Instance().RestoreArenaSnapshot(world.stores.cdsArenaId, snapshot.cdsArena);
    domain.cpuPoses.clear();
    domain.cpuInterpolated.clear();
    domain.cpuPublication = {world.id, sim.simulationEpoch, sim.publishedFixedStepIndex};
    domain.cpuContacts.Close();
    domain.contacts.PublishEmpty(domain.cpuPublication);
    if (domain.UsesGpu())
        domain.RequestInxPhyGpuAuthorPresentation();
    if (publishRenderer)
        SceneManager::Instance().PublishPhysicsTransformsToRenderer();
}

std::vector<uint8_t> WorldSnapshot::ToBytes() const
{
    ByteWriter w;
    w.WriteRaw(kSnapshotMagic, sizeof(kSnapshotMagic));
    w.WritePod(kSnapshotVersion);
    w.WritePod(sourceWorldId);
    w.WritePod(sourceEpoch);
    w.WritePod(transformStructure);
    w.WritePod(usesGpuPhysics);
    w.WritePod(bodyIdentityRevision);
    w.WritePod(surfaceRevision);
    w.WritePod(gpuState.topologyGeneration);
    w.WritePod(gpuState.solverLayout);
    w.WritePod(gpuState.clockSeconds);
    w.WritePod(gpuState.fixedInput);
    w.WritePod(static_cast<uint64_t>(gpuState.state.size()));
    for (const auto &bytes : gpuState.state)
        w.WriteVector(bytes);
    w.WriteVector(gpuState.pendingWrenchBodies);
    w.WriteVector(gpuState.poseTargets);
    w.WritePod(static_cast<uint64_t>(participantStates.size()));
    for (const auto &participant : participantStates) {
        w.WritePod(participant.generation);
        w.WritePod(participant.stages);
        w.WritePod(participant.count);
        w.WritePod(static_cast<uint64_t>(participant.pendingControls.size()));
        for (const auto &[name, bytes] : participant.pendingControls) {
            w.WriteVector(std::vector<char>(name.begin(), name.end()));
            w.WriteVector(*bytes);
        }
        w.WriteVector(participant.externalWriters);
        w.WritePod(static_cast<uint64_t>(participant.state.size()));
        for (const auto &bytes : participant.state)
            w.WriteVector(bytes);
    }
    w.WritePod(randomState.state);
    w.WritePod(static_cast<uint8_t>(randomState.scramble.has_value()));
    if (randomState.scramble) {
        w.WritePod(static_cast<uint8_t>(randomState.scramble->initialized));
        w.WritePod(randomState.scramble->last);
        for (const auto &text : randomState.scramble->text)
            w.WriteVector(std::vector<char16_t>(text.begin(), text.end()));
    }
    w.WriteVector(pythonStateBytes);
    w.WriteVector(actors);
    w.WriteVector(components);
    w.WriteVector(joints);
    w.WritePod(static_cast<uint64_t>(jointReactions.size()));
    for (const auto &reaction : jointReactions) {
        w.WritePod(reaction.jointId);
        w.WritePod(reaction.force);
        w.WritePod(reaction.torque);
        w.WritePod(reaction.forceSubstep);
        w.WritePod(reaction.torqueSubstep);
        w.WritePod(reaction.breakSubstep);
    }
    w.WriteVector(physicsAuthors);
    w.WritePod(clocks);
    w.WritePod(gravity);

    w.WriteVector(transforms);
    w.WriteVector(rigidbodies);
    w.WriteVector(joltStateBytes);

    w.WritePod(cdsArena.nextSlotGeneration);
    const uint64_t clsCount = cdsArena.classes.size();
    w.WritePod(clsCount);
    for (const auto &cls : cdsArena.classes) {
        w.WritePod(cls.classId);
        w.WritePod(static_cast<uint64_t>(cls.slotCount));
        w.WritePod(static_cast<uint64_t>(cls.aliveCount));
        w.WriteVector(cls.alive);
        w.WriteVector(cls.generations);

        const uint64_t fldCount = cls.fields.size();
        w.WritePod(fldCount);
        for (const auto &fld : cls.fields) {
            w.WritePod(static_cast<uint8_t>(fld.type));
            w.WritePod(static_cast<uint64_t>(fld.elementSize));
            w.WriteVector(fld.bytes);
        }
    }
    return w.buf;
}

WorldSnapshot WorldSnapshot::FromBytes(const uint8_t *data, size_t size)
{
    ByteReader r{data, size, 0};
    uint8_t magic[8]{};
    r.ReadRaw(magic, sizeof(magic));
    if (std::memcmp(magic, kSnapshotMagic, sizeof(kSnapshotMagic)) != 0)
        throw std::invalid_argument("WorldSnapshot::FromBytes: invalid snapshot header");
    const uint32_t version = r.ReadPod<uint32_t>();
    if (version != kSnapshotVersion)
        throw std::invalid_argument("WorldSnapshot::FromBytes: unsupported snapshot version");

    WorldSnapshot snap;
    snap.sourceWorldId = r.ReadPod<uint64_t>();
    snap.sourceEpoch = r.ReadPod<uint64_t>();
    snap.transformStructure = r.ReadPod<uint64_t>();
    snap.usesGpuPhysics = r.ReadPod<uint8_t>();
    snap.bodyIdentityRevision = r.ReadPod<uint64_t>();
    snap.surfaceRevision = r.ReadPod<uint64_t>();
    snap.gpuState.topologyGeneration = r.ReadPod<uint64_t>();
    snap.gpuState.solverLayout = r.ReadPod<decltype(snap.gpuState.solverLayout)>();
    {
        static std::atomic<uint64_t> s_deserializedSnapshotId{1ull << 48};
        snap.gpuState.snapshotId = s_deserializedSnapshotId.fetch_add(1, std::memory_order_relaxed);
    }
    snap.gpuState.clockSeconds = r.ReadPod<float>();
    snap.gpuState.fixedInput = r.ReadPod<PhysicsFixedInputs>();
    snap.gpuState.state.resize(r.ReadCount(sizeof(uint64_t)));
    for (auto &bytes : snap.gpuState.state)
        bytes = r.ReadVector<uint8_t>();
    snap.gpuState.pendingWrenchBodies = r.ReadVector<uint32_t>();
    snap.gpuState.poseTargets =
        r.ReadVector<physics::inxphygpu::InxPhyGpuSceneRuntime::WorldStateSnapshot::PoseTarget>();
    snap.participantStates.resize(r.ReadCount(4 * sizeof(uint64_t) + 2 * sizeof(uint32_t)));
    for (auto &participant : snap.participantStates) {
        participant.generation = r.ReadPod<uint64_t>();
        participant.stages = r.ReadPod<uint32_t>();
        participant.count = r.ReadPod<uint32_t>();
        const auto pendingCount = r.ReadCount(2 * sizeof(uint64_t));
        for (size_t i = 0; i < pendingCount; ++i) {
            const auto name = r.ReadVector<char>();
            auto bytes = std::make_shared<const std::vector<uint8_t>>(r.ReadVector<uint8_t>());
            if (!participant.pendingControls.emplace(std::string(name.begin(), name.end()), std::move(bytes)).second)
                throw std::invalid_argument("WorldSnapshot::FromBytes: duplicate participant control");
        }
        participant.externalWriters = r.ReadVector<std::array<uint64_t, 3>>();
        participant.state.resize(r.ReadCount(sizeof(uint64_t)));
        for (auto &bytes : participant.state)
            bytes = r.ReadVector<uint8_t>();
    }
    snap.randomState.state = r.ReadPod<RandomState>();
    if (r.ReadPod<uint8_t>()) {
        snap.randomState.scramble.emplace();
        snap.randomState.scramble->initialized = r.ReadPod<uint8_t>() != 0;
        snap.randomState.scramble->last = r.ReadPod<int>();
        for (auto &text : snap.randomState.scramble->text) {
            const auto chars = r.ReadVector<char16_t>();
            text.assign(chars.begin(), chars.end());
        }
    }
    snap.pythonStateBytes = r.ReadVector<uint8_t>();
    snap.actors = r.ReadVector<std::array<uint64_t, 3>>();
    snap.components = r.ReadVector<std::array<uint64_t, 3>>();
    snap.joints = r.ReadVector<uint64_t>();
    snap.jointReactions.resize(r.ReadCount(sizeof(uint64_t) + 2 * sizeof(glm::vec3) + 3 * sizeof(uint32_t)));
    for (auto &reaction : snap.jointReactions) {
        reaction.jointId = r.ReadPod<uint64_t>();
        reaction.force = r.ReadPod<glm::vec3>();
        reaction.torque = r.ReadPod<glm::vec3>();
        reaction.forceSubstep = r.ReadPod<uint32_t>();
        reaction.torqueSubstep = r.ReadPod<uint32_t>();
        reaction.breakSubstep = r.ReadPod<uint32_t>();
    }
    snap.physicsAuthors = r.ReadVector<uint8_t>();
    snap.clocks = r.ReadPod<ClockState>();
    snap.gravity = r.ReadPod<glm::vec3>();

    snap.transforms = r.ReadVector<TransformEntry>();
    snap.rigidbodies = r.ReadVector<RigidbodyEntry>();
    snap.joltStateBytes = r.ReadVector<uint8_t>();

    snap.cdsArena.nextSlotGeneration = r.ReadPod<uint64_t>();
    snap.cdsArena.classes.resize(r.ReadCount(sizeof(uint32_t) + 5 * sizeof(uint64_t)));
    for (auto &cls : snap.cdsArena.classes) {
        cls.classId = r.ReadPod<uint32_t>();
        cls.slotCount = static_cast<size_t>(r.ReadPod<uint64_t>());
        cls.aliveCount = static_cast<size_t>(r.ReadPod<uint64_t>());
        cls.alive = r.ReadVector<uint8_t>();
        cls.generations = r.ReadVector<uint32_t>();
        cls.fields.resize(r.ReadCount(sizeof(uint8_t) + 2 * sizeof(uint64_t)));
        for (auto &fld : cls.fields) {
            fld.type = static_cast<ComponentDataStore::DataType>(r.ReadPod<uint8_t>());
            fld.elementSize = static_cast<size_t>(r.ReadPod<uint64_t>());
            fld.bytes = r.ReadVector<uint8_t>();
        }
    }
    if (r.cursor != r.size)
        throw std::invalid_argument("WorldSnapshot::FromBytes: trailing snapshot data");
    return snap;
}

} // namespace infernux
