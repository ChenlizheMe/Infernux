#include "PhysicsGpuRenderBindings.h"
#include "PhysicsECSStore.h"
#include "PhysicsGpuRenderPoses.h"

#include "../GameObject.h"
#include "../MeshRenderer.h"
#include "../RuntimeWorld.h"
#include "../Scene.h"
#include "../SceneManager.h"
#include "../Transform.h"
#include "../TransformECSStore.h"
#include "core/math/QuaternionEuler.h"
#include "core/math/TransformMatrix.h"
#include <function/renderer/RenderPoseBuffer.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernux
{
namespace
{
glm::vec3 AllowedMotionAxes(uint32_t mask)
{
    return {mask & 1u ? 0.0f : 1.0f, mask & 2u ? 0.0f : 1.0f, mask & 4u ? 0.0f : 1.0f};
}
} // namespace

PhysicsGpuMotionRead PhysicsGpuMotionRead::Prepare(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source,
                                                   std::vector<PhysicsGpuMotionBinding> selected,
                                                   PhysicsStateFields fields, bool includeActivity,
                                                   const PhysicsGpuRenderPoses *packer)
{
    std::vector<rhi::ComputeBufferUpdate> updates;
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    std::vector<rhi::ComputeBufferRead> reads;
    auto result = Append(source, std::move(selected), fields, includeActivity, packer, updates, dispatches, reads);
    if (!reads.empty())
        result.packet = rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads));
    return result;
}

PhysicsGpuMotionRead PhysicsGpuMotionRead::Append(
    const PhysicsGpuPoseSource &source, std::vector<PhysicsGpuMotionBinding> selected, PhysicsStateFields fields,
    bool includeActivity, const PhysicsGpuRenderPoses *packer, std::vector<rhi::ComputeBufferUpdate> &updates,
    std::vector<rhi::ComputeDispatchDesc> &dispatches, std::vector<rhi::ComputeBufferRead> &reads,
    const std::shared_ptr<rhi::ComputeBuffer> &fixedStatus)
{
    PhysicsGpuMotionRead read;
    using Lanes = PhysicsGpuPoseSource;
    read.m_fields = fields;
    read.m_selected = std::move(selected);
    const auto has = [fields](PhysicsStateFields field) { return HasPhysicsStateField(fields, field); };
    const bool position = has(PhysicsStateFields::Position);
    const bool rotation = has(PhysicsStateFields::Rotation) || has(PhysicsStateFields::InverseInertia);
    const uint32_t mask = (position ? 1u : 0u) | (rotation ? 2u : 0u) |
                          (has(PhysicsStateFields::CenterOfMass) || includeActivity ? 1u << Lanes::CenterOfMass : 0u) |
                          (has(PhysicsStateFields::LinearVelocity) ? 1u << Lanes::LinearVelocity : 0u) |
                          (has(PhysicsStateFields::AngularVelocity) ? 1u << Lanes::AngularVelocity : 0u);
    read.m_laneOffsets.fill(UINT8_MAX);
    uint32_t firstLane = Lanes::RowWords;
    uint32_t lastLane = 0;
    for (uint32_t lane = 0; lane < Lanes::RowWords; ++lane) {
        if (mask & (1u << lane)) {
            read.m_laneOffsets[lane] = read.m_rowWords++;
            firstLane = std::min(firstLane, lane);
            lastLane = lane;
        }
    }

    read.m_rows.resize(read.m_selected.size());
    std::vector<std::pair<uint32_t, size_t>> rows;
    rows.reserve(read.m_selected.size());
    for (size_t index = 0; index < read.m_selected.size(); ++index) {
        const auto &body = read.m_selected[index];
        if (body.pose.row >= source.bodyCount)
            throw std::out_of_range("GPU physics motion row belongs to another world");
        rows.emplace_back(body.pose.row, index);
    }
    std::sort(rows.begin(), rows.end());
    std::vector<uint32_t> uniqueRows;
    uniqueRows.reserve(rows.size());
    uint32_t previous = UINT32_MAX;
    for (const auto &[row, index] : rows) {
        if (row != previous) {
            uniqueRows.push_back(row);
            previous = row;
        }
        read.m_rows[index] = static_cast<uint32_t>(uniqueRows.size() - 1);
    }
    read.m_uniqueRows = uniqueRows.size();
    if (mask == 0 || uniqueRows.empty())
        return read;

    // Compare the source span with the useful words before creating transfer
    // descriptors. A sparse selection can be gathered in one device pass.
    const auto span = uint64_t{uniqueRows.back() - uniqueRows.front()} * Lanes::RowWords + lastLane + 1 - firstLane;
    const auto words = read.m_uniqueRows * read.m_rowWords;
    constexpr auto laneBytes = sizeof(Word);
    if (span == words) {
        const auto offset = (source.firstRow + uniqueRows.front()) * Lanes::RowBytes + firstLane * laneBytes;
        reads.push_back({source.states, offset, words * laneBytes});
        read.m_transferWords.push_back(words);
        return read;
    }
    if (packer) {
        packer->AppendMotionReadback(source, uniqueRows, mask, read.m_rowWords, updates, dispatches, reads,
                                     fixedStatus);
        read.m_packsFixedStatus = bool(fixedStatus);
        read.m_transferWords.push_back(words);
        return read;
    }
    for (const auto row : uniqueRows) {
        const auto base = (source.firstRow + row) * Lanes::RowBytes;
        for (uint32_t lane = firstLane; lane <= lastLane; ++lane) {
            if ((mask & (1u << lane)) == 0)
                continue;
            const auto offset = base + lane * laneBytes;
            if (read.m_transferWords.empty() || reads.back().offset + reads.back().byteSize != offset) {
                reads.push_back({source.states, offset, laneBytes});
                read.m_transferWords.push_back(1);
            } else {
                reads.back().byteSize += laneBytes;
                ++read.m_transferWords.back();
            }
        }
    }
    return read;
}

std::vector<PhysicsBodyMotionState> PhysicsGpuMotionRead::Read(std::vector<bool> *sleeping) const
{
    std::vector<Word> raw;
    ReadWords(packet.get(), raw);
    return Decode(raw, sleeping);
}

void PhysicsGpuMotionRead::ReadWords(const rhi::PreparedComputeBatch *source, std::vector<Word> &raw) const
{
    raw.resize(m_uniqueRows * m_rowWords + m_packsFixedStatus);
    size_t wordsRead = 0;
    for (size_t receipt = 0; receipt < m_transferWords.size(); ++receipt) {
        const size_t words = m_transferWords[receipt];
        const auto readback = source->Readback(receipt);
        (void)readback->IsComplete();
        readback->ReadInto(raw[wordsRead].data(),
                           words * sizeof(Word) + (m_packsFixedStatus ? 2 * sizeof(uint32_t) : 0));
        wordsRead += words;
    }
}

std::vector<PhysicsBodyMotionState> PhysicsGpuMotionRead::Decode(const std::vector<Word> &raw,
                                                                 std::vector<bool> *sleeping) const
{
    using Lanes = PhysicsGpuPoseSource;
    const auto has = [this](PhysicsStateFields field) { return HasPhysicsStateField(m_fields, field); };
    if (sleeping) {
        if (m_laneOffsets[Lanes::CenterOfMass] == UINT8_MAX)
            throw std::logic_error("GPU motion read does not carry body activity");
        sleeping->resize(m_selected.size());
    }
    const auto vector = [](const auto &v) {
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
            throw std::runtime_error("Accepted GPU physics motion contains a nonfinite vector");
        return glm::vec3(v[0], v[1], v[2]);
    };
    std::vector<PhysicsBodyMotionState> result;
    result.reserve(m_selected.size());
    for (size_t i = 0; i < m_selected.size(); ++i) {
        const auto &binding = m_selected[i];
        const auto word = [&](uint32_t lane) -> const Word & {
            return raw[size_t{m_rows[i]} * m_rowWords + m_laneOffsets[lane]];
        };
        auto &state = result.emplace_back(PhysicsBodyMotionState{binding.pose.id, binding.shapeRevision});
        if (has(PhysicsStateFields::Rotation) || has(PhysicsStateFields::InverseInertia)) {
            const auto &q = word(Lanes::Rotation);
            const glm::quat rotation(q[0], q[1], q[2], q[3]);
            const float squaredLength = glm::dot(rotation, rotation);
            if (!std::isfinite(squaredLength) || squaredLength <= 0.0f)
                throw std::runtime_error("Accepted GPU physics motion contains an invalid rotation");
            state.rotation = rotation / std::sqrt(squaredLength);
        }
        if (has(PhysicsStateFields::Position))
            state.position = vector(word(Lanes::Position));
        if (has(PhysicsStateFields::CenterOfMass))
            state.centerOfMass = vector(word(Lanes::CenterOfMass));
        if (sleeping)
            (*sleeping)[i] = word(Lanes::CenterOfMass)[3] != 0.0f;
        if (has(PhysicsStateFields::LinearVelocity))
            state.linearVelocity = vector(word(Lanes::LinearVelocity));
        if (has(PhysicsStateFields::AngularVelocity))
            state.angularVelocity = vector(word(Lanes::AngularVelocity));
        if (has(PhysicsStateFields::InverseMass))
            state.inverseMass = binding.inverseMass * AllowedMotionAxes(binding.frozenTranslation);
        if (has(PhysicsStateFields::InverseInertia) && binding.inverseMass != 0.0f) {
            const auto axes = glm::mat3_cast(glm::normalize(state.rotation * binding.inertiaFrame));
            const auto inverse = binding.inverseInertia;
            const auto allowed = AllowedMotionAxes(binding.frozenRotation);
            for (glm::length_t column = 0; column < 3; ++column) {
                const auto direction = glm::vec3(axes[0][column], axes[1][column], axes[2][column]);
                state.inertia[column] = axes * (direction / inverse);
                state.inverseInertia[column] = allowed * (axes * (direction * inverse)) * allowed[column];
            }
        }
    }
    return result;
}

namespace
{
constexpr uint32_t NoNode = UINT32_MAX;

physics::gpu_render::Float4 Float4(const glm::vec4 &v)
{
    return {v.x, v.y, v.z, v.w};
}

glm::quat Multiply(const glm::quat &left, const glm::quat &right)
{
    const auto q = rotation::MultiplyTransform({left.x, left.y, left.z, left.w}, {right.x, right.y, right.z, right.w});
    return {q[3], q[0], q[1], q[2]};
}

} // namespace

struct PhysicsGpuRenderBindings::Snapshot
{
    struct TransformValue
    {
        Transform *identity = nullptr;
        PhysicsTargetReference reference;
        TransformECSStore::Handle handle;
        PhysicsActorHandle actor;
        uint32_t bodyId = UINT32_MAX;
        uint32_t parent = NoNode;
        uint64_t world = 0;
        std::array<uint64_t, 2> authored{};
        glm::vec3 position{};
        glm::quat rotation{1, 0, 0, 0};
        glm::vec3 scale{1};

        [[nodiscard]] glm::mat4 LocalMatrix() const
        {
            return glm::translate(glm::mat4(1), position) * glm::mat4_cast(rotation) * glm::scale(glm::mat4(1), scale);
        }

        [[nodiscard]] glm::mat4 LocalInverse() const
        {
            const auto value = transform_math::InverseTRS({position.x, position.y, position.z},
                                                          {rotation.x, rotation.y, rotation.z, rotation.w},
                                                          {scale.x, scale.y, scale.z});
            return glm::make_mat4(value.data());
        }
    };
    struct RendererValue
    {
        MeshRenderer *identity = nullptr;
        PhysicsTargetReference reference;
        size_t activeIndex = 0;
        uint32_t transform = NoNode;
        glm::vec3 pivot{};
        glm::vec3 boundsMin{};
        glm::vec3 boundsMax{};
    };
    std::vector<TransformValue> transforms;
    std::vector<RendererValue> renderers;
    std::unordered_map<uint32_t, uint64_t> continuity;
    uint64_t bodyIdentityRevision = 0;
    uint64_t meshRendererVersion = 0;
    uint64_t renderContentRevision = 0;
    uint64_t lifetime = 0;
};

namespace
{
using Snapshot = PhysicsGpuRenderBindings::Snapshot;

// The current store or active list supplies a live component. An address can
// be recycled, so its registry, ID and lifetime must still match. Slots are
// lookup hints only: a renderer swap or a store migration can move a live
// component without changing its captured identity.
bool MatchesComponent(const PhysicsTargetReference &reference, const Component *captured, const Component *live)
{
    if (live && live == captured)
        return reference.MatchesLiveComponent(*live);
    return reference.GetComponent() == captured;
}

bool SameSnapshot(const Snapshot &a, const Snapshot &b)
{
    if (a.bodyIdentityRevision != b.bodyIdentityRevision || a.transforms.size() != b.transforms.size() ||
        a.renderers.size() != b.renderers.size() || a.continuity != b.continuity)
        return false;
    for (size_t i = 0; i < a.transforms.size(); ++i) {
        const auto &x = a.transforms[i];
        const auto &y = b.transforms[i];
        if (x.identity != y.identity || !x.reference.SameComponentIdentity(y.reference) || x.actor != y.actor ||
            x.bodyId != y.bodyId || x.parent != y.parent || x.world != y.world || x.scale != y.scale ||
            x.authored != y.authored)
            return false;
        // An independent actor gets its pose from accepted device state, not
        // from the last lazily materialized CPU local position/rotation.
        if (!x.actor.IsValid() && (x.position != y.position || x.rotation != y.rotation))
            return false;
    }
    for (size_t i = 0; i < a.renderers.size(); ++i) {
        const auto &x = a.renderers[i];
        const auto &y = b.renderers[i];
        if (x.identity != y.identity || !x.reference.SameComponentIdentity(y.reference) || x.transform != y.transform ||
            x.pivot != y.pivot || x.boundsMin != y.boundsMin || x.boundsMax != y.boundsMax)
            return false;
    }
    return true;
}

struct HierarchyComparison
{
    struct Match
    {
        uint32_t previous = NoNode;
        bool equal = false;
    };
    PhysicsGpuRenderBindings::SnapshotPtr previous;
    std::vector<Match> values;
    std::vector<std::pair<uint32_t, uint32_t>> path;

    bool Matches(const PhysicsGpuRenderBindings::SnapshotPtr &oldSnapshot, const Snapshot &current, uint32_t oldIndex,
                 uint32_t currentIndex)
    {
        // Each new node has one parent. Keep the last exact pair for each
        // node, including the previous index so a reparent cannot share a hit.
        if (previous != oldSnapshot) {
            previous = oldSnapshot;
            values.assign(current.transforms.size(), Match{});
        }
        path.clear();
        bool same;
        for (;;) {
            if (oldIndex == NoNode || currentIndex == NoNode) {
                same = oldIndex == currentIndex;
                break;
            }
            const auto &cached = values[currentIndex];
            if (cached.previous == oldIndex) {
                same = cached.equal;
                break;
            }
            path.emplace_back(currentIndex, oldIndex);
            const auto &old = previous->transforms[oldIndex];
            const auto &next = current.transforms[currentIndex];
            // Continuity compares native identities, lifetime references and
            // scene/parent membership only, independently of authored poses.
            if (old.identity != next.identity || !old.reference.SameComponentIdentity(next.reference) ||
                old.world != next.world) {
                same = false;
                break;
            }
            oldIndex = old.parent;
            currentIndex = next.parent;
        }
        for (const auto &[index, prior] : path)
            values[index] = {prior, same};
        return same;
    }
};

enum class NodeState : uint8_t
{
    Changed,
    Inactive,
    Active
};

NodeState CurrentNode(const Snapshot &snapshot, const Snapshot::TransformValue &value, TransformECSStore &store,
                      bool checkFrameCache, NodeState parentState)
{
    if (parentState == NodeState::Changed)
        return NodeState::Changed;
    const auto *owner = store.IsValid(value.handle) ? store.GetOwner(value.handle) : nullptr;
    if (!MatchesComponent(value.reference, value.identity, owner))
        return NodeState::Changed;
    auto *object = value.identity->GetGameObject();
    const auto handle = value.identity->GetECSHandle();
    if (!object || !object->GetScene() || object->GetScene()->GetWorldId() != value.world ||
        store.GetAuthoredPoseRevision(handle) != value.authored || store.GetLocalScale(handle) != value.scale)
        return NodeState::Changed;
    if (!value.actor.IsValid() &&
        ((checkFrameCache && store.HasFrameCachePoseWrite(handle)) ||
         store.GetLocalPosition(handle) != value.position || store.GetLocalRotation(handle) != value.rotation))
        return NodeState::Changed;
    const auto *parent = value.identity->GetParent();
    if (parent != (value.parent == NoNode ? nullptr : snapshot.transforms[value.parent].identity))
        return NodeState::Changed;
    return parentState == NodeState::Active && object->IsActive() ? NodeState::Active : NodeState::Inactive;
}

uint64_t Continuity(const Snapshot &snapshot, uint32_t bodyId)
{
    const auto found = snapshot.continuity.find(bodyId);
    return found == snapshot.continuity.end() ? 0 : found->second;
}
} // namespace

struct PhysicsGpuRenderBindings::Impl
{
    struct Entry
    {
        std::shared_ptr<RenderPoseBuffer> source;
        PhysicsActorHandle actor;
        uint32_t bodyId = UINT32_MAX;
        uint64_t bodyContinuity = 0;
        uint64_t continuity = 0;
        SnapshotPtr snapshot;
        size_t rendererIndex = 0;
        uint32_t element = NoNode;
        uint64_t coverage = 0;
        Entry *next = nullptr;

        const Snapshot::RendererValue &Renderer() const
        {
            return snapshot->renderers[rendererIndex];
        }
    };
    std::unordered_map<MeshRenderer *, Entry> entries;
    std::vector<NodeState> currentHierarchy;
    struct BodyBucket
    {
        Entry *first = nullptr;
        Entry *last = nullptr;
    };
    std::vector<BodyBucket> retirement;
    bool retiredSincePublication = false;

    void InvalidateRetirement() noexcept
    {
        retirement.clear();
        retiredSincePublication = false;
    }

    // A single body removal only needs a scan. Index the remaining bindings
    // when retirements repeat between publications. Publish reserves the
    // buckets before adding entries, so this noexcept path never allocates.
    void RetireEntries(uint32_t bodyId) noexcept
    {
        if (entries.empty())
            return;
        if (!retiredSincePublication) {
            retiredSincePublication = true;
            for (auto it = entries.begin(); it != entries.end();) {
                if (it->second.bodyId == bodyId) {
                    ClearOwned(it->first, it->second);
                    it = entries.erase(it);
                } else
                    ++it;
            }
            return;
        }
        if (retirement.empty()) {
            retirement.resize(entries.size());
            for (auto &[renderer, entry] : entries) {
                auto &bucket = retirement[entry.bodyId % retirement.size()];
                if (bucket.last)
                    bucket.last->next = &entry;
                else
                    bucket.first = &entry;
                entry.next = nullptr;
                bucket.last = &entry;
            }
        }
        auto &bucket = retirement[bodyId % retirement.size()];
        Entry *previous = nullptr;
        auto **link = &bucket.first;
        while (*link) {
            auto &entry = **link;
            if (entry.bodyId != bodyId) {
                previous = &entry;
                link = &entry.next;
                continue;
            }
            *link = entry.next;
            if (bucket.last == &entry)
                bucket.last = previous;
            auto *renderer = entry.Renderer().identity;
            ClearOwned(renderer, entry);
            entries.erase(renderer);
        }
    }
    std::unordered_map<uint32_t, uint64_t> continuity;
    std::shared_ptr<RenderPoseBuffer> source;
    std::weak_ptr<const physics::inxphygpu::InxPhyGpuSceneLayout> preparedLayout;
    std::shared_ptr<const Prepared> prepared;
    SnapshotPtr published;
    std::weak_ptr<const Prepared> publishedBindings;
    // SetPoseBuffer itself changes the registry version. A complete publication
    // can certify the resulting bindings until an author changes the registry.
    std::optional<uint64_t> boundRendererVersion;
    bool BindingsCurrent(const RuntimeWorld &world) const noexcept
    {
        return !world.render.rendererRegistryTransactionDirty &&
               boundRendererVersion == world.render.meshRendererVersion;
    }
    uint64_t numericalGeneration = 0;
    uint64_t nextContinuity = 0;
    uint64_t nextCoverage = 0;
    uint64_t lifetime = 1;

    struct CaptureTransformSlot
    {
        uint32_t ancestryStamp = 0;
        Transform *parent = nullptr;
        PhysicsActorHandle actor;
        uint32_t bodyId = UINT32_MAX;
        uint32_t snapshotIndex = NoNode;
        bool isActive = false;
        bool hasActor = false;
    };
    std::vector<CaptureTransformSlot> captureSlots;
    std::vector<Transform *> ancestryPath;
    size_t previousTransformCount = 0;
    uint32_t captureStamp = 0;

    // Reuse the slot storage, but scope actor and activation state to one live walk.
    void BeginHierarchy()
    {
        if (++captureStamp == 0) {
            std::fill(captureSlots.begin(), captureSlots.end(), CaptureTransformSlot{});
            ++captureStamp;
        }
    }

    CaptureTransformSlot &Slot(const Transform *transform)
    {
        const auto index = transform->GetECSHandle().index;
        if (index >= captureSlots.size())
            captureSlots.resize(static_cast<size_t>(index) + 64u);
        return captureSlots[index];
    }

    static void ClearOwned(MeshRenderer *identity, const Entry &entry)
    {
        if (entry.Renderer().reference.GetComponent() == identity && identity->GetPoseBuffer() == entry.source)
            identity->ClearPoseBuffer();
    }
};

PhysicsGpuRenderBindings::PhysicsGpuRenderBindings() : m_impl(std::make_unique<Impl>())
{
}

PhysicsGpuRenderBindings::~PhysicsGpuRenderBindings()
{
    Clear();
}

PhysicsGpuRenderBindings::SnapshotPtr
PhysicsGpuRenderBindings::Capture(RuntimeWorld &world, uint64_t bodyIdentityRevision, bool reuseAccepted) const
{
    if (reuseAccepted && m_impl->published && m_impl->published->bodyIdentityRevision == bodyIdentityRevision)
        return m_impl->published;

    const WorldExecutionScope ownerScope(&world);
    auto &manager = SceneManager::Instance();
    const auto &renderers = manager.GetActiveMeshRenderers();
    if (renderers.empty() && m_impl->entries.empty())
        return {};
    const uint64_t currentRendererVersion = manager.GetMeshRendererVersion();
    const uint64_t currentContentRevision = manager.GetRenderMeshMaterialRevision();
    m_impl->BeginHierarchy();
    auto &transforms = TransformECSStore::Instance();
    auto &physics = PhysicsECSStore::Instance();
    const size_t requiredSlots = transforms.Capacity() + 64u;
    if (m_impl->captureSlots.size() < requiredSlots)
        m_impl->captureSlots.resize(requiredSlots);
    const uint32_t stamp = m_impl->captureStamp;
    auto &path = m_impl->ancestryPath;

    const auto captureAncestry = [&](Transform *transform) -> Impl::CaptureTransformSlot & {
        path.clear();
        auto *ancestor = transform;
        while (ancestor && m_impl->Slot(ancestor).ancestryStamp != stamp) {
            path.push_back(ancestor);
            ancestor = ancestor->GetParent();
        }
        bool active = !ancestor || m_impl->Slot(ancestor).isActive;
        bool hasActor = ancestor && m_impl->Slot(ancestor).hasActor;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            auto *current = *it;
            auto *object = current->GetGameObject();
            active = active && object && object->IsActive();
            const auto actor = active ? physics.FindActor(object) : PhysicsActorHandle{};
            const bool ownActor = physics.IsValid(actor);
            hasActor = hasActor || ownActor;
            auto &slot = m_impl->Slot(current);
            slot.ancestryStamp = stamp;
            slot.parent = ancestor;
            slot.actor = actor;
            slot.bodyId = ownActor ? physics.GetActor(actor).bodyId : UINT32_MAX;
            slot.snapshotIndex = NoNode;
            slot.isActive = active;
            slot.hasActor = hasActor;
            ancestor = current;
        }
        return m_impl->Slot(transform);
    };
    // Fast linear verification before allocating hash maps: camera/UI transform edits and
    // active frame caches bump global transform serials without touching physics-driven hierarchies.
    if (m_impl->published && m_impl->published->bodyIdentityRevision == bodyIdentityRevision &&
        m_impl->published->lifetime == m_impl->lifetime && m_impl->published->continuity == m_impl->continuity) {
        const auto &pub = *m_impl->published;
        // Capture only needs to know whether any author changed. Activation
        // is checked separately against the current renderer list below.
        const bool checkFrameCache = transforms.IsFrameCacheActive() && transforms.HasUncommittedPoseWrites();
        bool hierarchyIntact = std::all_of(pub.transforms.begin(), pub.transforms.end(), [&](const auto &node) {
            return CurrentNode(pub, node, transforms, checkFrameCache, NodeState::Active) != NodeState::Changed;
        });
        if (hierarchyIntact && !world.render.rendererRegistryTransactionDirty &&
            (pub.meshRendererVersion == currentRendererVersion || m_impl->BindingsCurrent(world)) &&
            pub.renderContentRevision == currentContentRevision && m_impl->entries.size() == pub.renderers.size()) {
            return m_impl->published;
        }
        if (hierarchyIntact) {
            size_t matchedRenderers = 0;
            for (auto *renderer : renderers) {
                if (!renderer || !renderer->IsEnabled())
                    continue;
                auto *object = renderer->GetGameObject();
                if (!object || !object->GetScene() || object->GetScene()->GetRuntimeWorld() != &world ||
                    renderer->RequiresCpuPoseForGeometry())
                    continue;
                const auto &pose = renderer->GetPoseBuffer();
                const auto &slot = captureAncestry(object->GetTransform());
                if ((pose && pose != m_impl->source) || !slot.isActive || !slot.hasActor)
                    continue;
                if (matchedRenderers >= pub.renderers.size()) {
                    hierarchyIntact = false;
                    break;
                }
                const auto &r = pub.renderers[matchedRenderers];
                const auto pivot = renderer->GetSubmeshIndex() >= 0 ? renderer->GetMeshPivotOffset() : glm::vec3(0);
                if (r.identity != renderer || pub.transforms[r.transform].identity != object->GetTransform() ||
                    !MatchesComponent(r.reference, r.identity, renderer) || r.pivot != pivot ||
                    r.boundsMin != renderer->GetLocalBoundsMin() || r.boundsMax != renderer->GetLocalBoundsMax()) {
                    hierarchyIntact = false;
                    break;
                }
                ++matchedRenderers;
            }
            if (hierarchyIntact && matchedRenderers == pub.renderers.size())
                return m_impl->published;
        }
    }
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->continuity = m_impl->continuity;
    snapshot->bodyIdentityRevision = bodyIdentityRevision;
    snapshot->meshRendererVersion = currentRendererVersion;
    snapshot->renderContentRevision = currentContentRevision;
    snapshot->lifetime = m_impl->lifetime;
    snapshot->renderers.reserve(renderers.size());
    // A renderer count is not a bound on the number of ancestors. Allow for
    // small bursts of new children without moving all retained references.
    snapshot->transforms.reserve(std::max(m_impl->previousTransformCount, m_impl->entries.size()) + 64u);
    const auto captureTransform = [&](Transform *transform) -> uint32_t {
        path.clear();
        uint32_t parentIndex = NoNode;
        for (auto *ancestor = transform; ancestor;) {
            const auto &entry = m_impl->Slot(ancestor);
            if (entry.snapshotIndex != NoNode) {
                parentIndex = entry.snapshotIndex;
                break;
            }
            path.push_back(ancestor);
            ancestor = entry.parent;
        }
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            auto *current = *it;
            auto &capturedAncestry = m_impl->Slot(current);
            auto &value = snapshot->transforms.emplace_back();
            value.identity = current;
            value.reference = PhysicsTargetReference(current);
            value.parent = parentIndex;
            value.world = current->GetGameObject()->GetScene()->GetWorldId();
            value.actor = capturedAncestry.actor;
            value.bodyId = capturedAncestry.bodyId;
            const auto handle = current->GetECSHandle();
            value.handle = handle;
            value.position = transforms.GetLocalPosition(handle);
            value.rotation = transforms.GetLocalRotation(handle);
            value.scale = transforms.GetLocalScale(handle);
            if (transforms.IsFrameCacheActiveFor(handle)) {
                // Preserve Transform's per-ancestor inverse/quaternion order.
                // This exceptional getter path can still cost depth; folding
                // its ancestors would change the existing storage contract.
                TransformECSStore::PhysicsPoseReadScope cachedAuthor(transforms);
                if (transforms.HasFrameCacheWorldPositionOverride(handle))
                    value.position = current->GetLocalPosition();
                if (transforms.HasFrameCacheWorldRotationOverride(handle))
                    value.rotation = current->GetLocalRotation();
            }
            value.authored = transforms.GetAuthoredPoseRevision(handle);
            parentIndex = static_cast<uint32_t>(snapshot->transforms.size() - 1u);
            capturedAncestry.snapshotIndex = parentIndex;
        }
        return parentIndex;
    };
    for (size_t activeIndex = 0; activeIndex < renderers.size(); ++activeIndex) {
        auto *renderer = renderers[activeIndex];
        if (!renderer || !renderer->IsEnabled())
            continue;
        auto *object = renderer->GetGameObject();
        if (!object || !object->GetScene() || object->GetScene()->GetRuntimeWorld() != &world ||
            renderer->RequiresCpuPoseForGeometry())
            continue;
        const auto &slot = captureAncestry(object->GetTransform());
        if (!slot.isActive || !slot.hasActor)
            continue;
        // The active renderer list already supplies a live component. Compare
        // its registry, id and generation directly with the old owner. Publish
        // still resolves the retained reference after the asynchronous export.
        PhysicsTargetReference reference(renderer);
        const auto &source = renderer->GetPoseBuffer();
        if (source) {
            const auto existing = m_impl->entries.find(renderer);
            if (existing == m_impl->entries.end() || source != existing->second.source ||
                !existing->second.Renderer().reference.SameComponentIdentity(reference))
                continue; // Explicit user/NN pose bindings have priority.
        }
        const auto transform = captureTransform(object->GetTransform());
        snapshot->renderers.push_back({renderer, std::move(reference), activeIndex, transform,
                                       renderer->GetSubmeshIndex() >= 0 ? renderer->GetMeshPivotOffset() : glm::vec3(0),
                                       renderer->GetLocalBoundsMin(), renderer->GetLocalBoundsMax()});
    }
    m_impl->previousTransformCount = snapshot->transforms.size();
    if (m_impl->published && SameSnapshot(*snapshot, *m_impl->published))
        return m_impl->published;
    return snapshot;
}

bool PhysicsGpuRenderBindings::NeedsExport(const Snapshot &snapshot, uint64_t numericalGeneration) const
{
    if (snapshot.renderers.empty() && m_impl->entries.empty())
        return false;
    if (!m_impl->published || m_impl->numericalGeneration != numericalGeneration ||
        (&snapshot != m_impl->published.get() && !SameSnapshot(snapshot, *m_impl->published)))
        return true;
    if (m_impl->BindingsCurrent(SceneManager::Instance().CurrentWorld()))
        return false;
    for (const auto &renderer : snapshot.renderers) {
        const auto entry = m_impl->entries.find(renderer.identity);
        if (renderer.reference.GetComponent() == renderer.identity && entry != m_impl->entries.end() &&
            (renderer.identity->GetPoseBuffer() != entry->second.source ||
             renderer.identity->GetDevicePose().element != entry->second.element))
            return true;
    }
    return false;
}

PhysicsGpuRenderBindings::Prepared PhysicsGpuRenderBindings::Prepare(SnapshotPtr snapshot,
                                                                     const ResolveBody &resolve) const
{
    Prepared prepared;
    prepared.snapshot = std::move(snapshot);
    const auto &captured = *prepared.snapshot;
    struct NodeSetup
    {
        std::optional<PhysicsGpuBodyPoseBinding> body;
        uint32_t index = NoNode;
        bool feedsActor = false;
    };
    std::vector<NodeSetup> nodes;
    nodes.reserve(captured.transforms.size());
    uint32_t nodeCount = 0;
    for (const auto &transform : captured.transforms) {
        auto &node = nodes.emplace_back();
        if (transform.bodyId != UINT32_MAX)
            node.body = resolve(transform.actor, transform.bodyId);
        if (node.body)
            node.index = nodeCount++;
    }
    // A visual child needs only its forward matrix. Only paths leading
    // into a physical node also contribute inverse matrices and rotations.
    for (size_t end = nodes.size(); end > 0; --end) {
        const auto parent = captured.transforms[end - 1].parent;
        const auto &node = nodes[end - 1];
        if (parent != NoNode && (node.body || node.feedsActor))
            nodes[parent].feedsActor = true;
    }
    prepared.poses.nodes.resize(nodeCount);
    struct OrdinaryChain
    {
        uint32_t root = NoNode;
        glm::mat4 affine{1};
        glm::mat4 inverse{1};
        glm::quat rotation{1, 0, 0, 0};
    };
    const OrdinaryChain noParent;
    std::vector<OrdinaryChain> chains(captured.transforms.size());
    // Capture is parent-first. Each ordinary path is composed once and ends
    // at the nearest accepted physical root; independent child actors restart
    // the path instead of inheriting the parent's numerical pose a second time.
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto &transform = captured.transforms[i];
        const auto &parent = transform.parent == NoNode ? noParent : chains[transform.parent];
        auto &chain = chains[i];
        if (nodes[i].body) {
            auto &node = prepared.poses.nodes[nodes[i].index];
            node.bodyParent = {nodes[i].body->row, parent.root == NoNode ? NoNode : nodes[parent.root].index, 0, 0};
            node.localScale = Float4(glm::vec4(transform.scale, 0));
            node.parentRotation = {parent.rotation.x, parent.rotation.y, parent.rotation.z, parent.rotation.w};
            node.parentLocalToAncestor0 = Float4(parent.affine[0]);
            node.parentLocalToAncestor1 = Float4(parent.affine[1]);
            node.parentLocalToAncestor2 = Float4(parent.affine[2]);
            node.parentLocalToAncestor3 = Float4(parent.affine[3]);
            node.parentAncestorToLocal0 = Float4(parent.inverse[0]);
            node.parentAncestorToLocal1 = Float4(parent.inverse[1]);
            node.parentAncestorToLocal2 = Float4(parent.inverse[2]);
            node.parentAncestorToLocal3 = Float4(parent.inverse[3]);
            chain.root = static_cast<uint32_t>(i);
        } else {
            chain.root = parent.root;
            chain.affine = parent.affine * transform.LocalMatrix();
            if (nodes[i].feedsActor) {
                chain.inverse = transform.LocalInverse() * parent.inverse;
                chain.rotation = Multiply(parent.rotation, transform.rotation);
            }
        }
    }
    // Match the allocation to the device buffer bucket. Ordinary children can
    // greatly outnumber actor nodes and some roots may be unresolved.
    const size_t activeBindings =
        std::count_if(captured.renderers.begin(), captured.renderers.end(),
                      [&](const auto &renderer) { return chains[renderer.transform].root != NoNode; });
    constexpr size_t kBindingBucket = 256u;
    constexpr size_t maxSafeBindings = UINT32_MAX / 16u;
    const size_t paddedBindings = activeBindings <= maxSafeBindings - kBindingBucket
                                      ? (activeBindings + (kBindingBucket - 1u)) & ~(kBindingBucket - 1u)
                                      : activeBindings;
    prepared.targets.reserve(activeBindings);
    prepared.poses.bindings.reserve(paddedBindings);
    for (size_t i = 0; i < captured.renderers.size(); ++i) {
        const auto &renderer = captured.renderers[i];
        const auto &chain = chains[renderer.transform];
        const auto root = chain.root;
        if (root == NoNode)
            continue;
        physics::gpu_render::PoseBinding binding{};
        binding.nodeIndex = {nodes[root].index, 0, 0, 0};
        binding.objectLocal0 = Float4(chain.affine[0]);
        binding.objectLocal1 = Float4(chain.affine[1]);
        binding.objectLocal2 = Float4(chain.affine[2]);
        binding.objectLocal3 = Float4(chain.affine[3]);
        binding.drawPivot = Float4(glm::vec4(renderer.pivot, 0));
        binding.boundsCenter = Float4(glm::vec4((renderer.boundsMin + renderer.boundsMax) * 0.5f, 0));
        binding.boundsExtent = Float4(glm::vec4((renderer.boundsMax - renderer.boundsMin) * 0.5f, 0));
        prepared.poses.bindings.push_back(binding);
        prepared.targets.push_back(
            {i, captured.transforms[root].actor, nodes[root].body->id, Continuity(captured, nodes[root].body->id)});
    }
    if (paddedBindings > activeBindings) {
        // Bucket pose binding capacity in multiples of 256 so incremental runtime
        // debris spawns keep the shared RenderPoseBuffer and ring storage invariant,
        // rebinding only newly added renderers instead of all existing renderers.
        physics::gpu_render::PoseBinding padBinding{};
        padBinding.nodeIndex = {0u, 0u, 0u, 0u};
        padBinding.objectLocal0 = {1.0f, 0.0f, 0.0f, 0.0f};
        padBinding.objectLocal1 = {0.0f, 1.0f, 0.0f, 0.0f};
        padBinding.objectLocal2 = {0.0f, 0.0f, 1.0f, 0.0f};
        padBinding.objectLocal3 = {0.0f, 0.0f, 0.0f, 1.0f};
        prepared.poses.bindings.resize(paddedBindings, padBinding);
    }
    return prepared;
}

PhysicsGpuRenderBindings::Export
PhysicsGpuRenderBindings::PrepareExport(SnapshotPtr snapshot,
                                        const std::shared_ptr<const physics::inxphygpu::InxPhyGpuSceneLayout> &layout,
                                        const ResolveBody &resolve) const
{
    // A layout freezes the body rows of every enrolled world. Rebuild only
    // when those rows or the captured render hierarchy change.
    auto &cached = m_impl->prepared;
    if (!cached || cached->snapshot != snapshot || m_impl->preparedLayout.lock() != layout) {
        cached = std::make_shared<Prepared>(Prepare(std::move(snapshot), resolve));
        m_impl->preparedLayout = layout;
    }
    Export result;
    result.bindings = cached;
    return result;
}

PhysicsGpuRenderPoseBatch PhysicsGpuRenderBindings::PrepareDeviceExports(const PhysicsGpuPoseSource &source,
                                                                         const std::vector<Export *> &exports,
                                                                         const PhysicsGpuRenderPoses &program)
{
    std::vector<std::shared_ptr<const PhysicsGpuRenderPoseInputs>> inputs;
    inputs.reserve(exports.size());
    size_t outputCount = 0;
    for (auto *output : exports) {
        const auto &poses = output->bindings->poses;
        if (poses.bindings.empty())
            continue;
        if (poses.bindings.size() > UINT32_MAX / 4 - outputCount)
            throw std::length_error("GPU physics render batch exceeds its device index range");
        output->firstOutput = static_cast<uint32_t>(outputCount);
        outputCount += poses.bindings.size();
        inputs.emplace_back(output->bindings, &poses);
    }
    return program.Prepare(source, inputs);
}

void PhysicsGpuRenderBindings::SealDeviceExports(const std::vector<Export *> &exports,
                                                 const PhysicsGpuRenderPoseOutput &completed,
                                                 std::optional<rhi::SubmissionTicket> producer)
{
    auto models = completed.models->Freeze();
    auto bounds = completed.bounds->Freeze();
    for (auto *output : exports) {
        output->models = models;
        output->bounds = bounds;
        output->firstOutput += completed.firstOutput;
        output->producer = producer;
        output->sliceLease = completed.sliceLease;
    }
}

bool PhysicsGpuRenderBindings::Publish(const Export &work, uint64_t numericalGeneration, bool authorUnchanged,
                                       bool *reboundTargets)
{
    if (reboundTargets)
        *reboundTargets = false;
    const auto &prepared = *work.bindings;
    const auto &models = work.models;
    const auto &bounds = work.bounds;
    const auto &snapshot = *prepared.snapshot;
    if (snapshot.lifetime != m_impl->lifetime)
        return false; // A completed old job cannot reacquire bindings after Stop.
    auto &source = m_impl->source;
    const bool bindingsCurrent = m_impl->BindingsCurrent(SceneManager::Instance().CurrentWorld());
    if (authorUnchanged && bindingsCurrent && source && m_impl->published == prepared.snapshot &&
        m_impl->publishedBindings.lock() == work.bindings && snapshot.continuity == m_impl->continuity) {
        source->PublishWithProducer(models, bounds, work.firstOutput, work.firstOutput, work.producer, work.sliceLease);
        m_impl->numericalGeneration = numericalGeneration;
        return true;
    }
    m_impl->publishedBindings.reset();
    m_impl->boundRendererVersion.reset();
    auto &physics = PhysicsECSStore::Instance();
    auto &currentHierarchy = m_impl->currentHierarchy;
    currentHierarchy.resize(snapshot.transforms.size());
    auto &transforms = TransformECSStore::Instance();
    const bool checkFrameCache = transforms.IsFrameCacheActive() && transforms.HasUncommittedPoseWrites();
    // Capture stores parents first. A changed ancestor invalidates every
    // descendant in this one pass instead of being checked for each mesh.
    for (size_t index = 0; index < snapshot.transforms.size(); ++index) {
        const auto &node = snapshot.transforms[index];
        const auto parentState = node.parent == NoNode ? NodeState::Active : currentHierarchy[node.parent];
        currentHierarchy[index] = CurrentNode(snapshot, node, transforms, checkFrameCache, parentState);
    }
    HierarchyComparison comparison;
    struct PendingBinding
    {
        uint32_t output;
        Impl::Entry *entry;
    };
    std::vector<PendingBinding> pendingBindings;
    const auto targetCount = static_cast<uint32_t>(prepared.targets.size());
    pendingBindings.reserve(targetCount);
    const auto sourceCapacity = static_cast<uint32_t>(prepared.poses.bindings.size());
    const bool reuseSource = source && source->GetCount() == sourceCapacity;
    const auto coverage = ++m_impl->nextCoverage;
    size_t retainedCount = 0;
    bool hasOutputs = false;
    bool allPublished = true;
    const auto &renderers = SceneManager::Instance().GetActiveMeshRenderers();
    // Inspect the complete automatic set before changing any endpoint. Scene
    // extraction then sees either the previous or this completed generation,
    // even when an author edited one child while its export was pending.
    for (uint32_t output = 0; output < prepared.targets.size(); ++output) {
        const auto &target = prepared.targets[output];
        const auto &captured = snapshot.renderers[target.renderer];
        auto *renderer = captured.identity;
        const auto *live = captured.activeIndex < renderers.size() ? renderers[captured.activeIndex] : nullptr;
        if (!MatchesComponent(captured.reference, renderer, live) || !renderer->IsEnabled() ||
            renderer->RequiresCpuPoseForGeometry() || !physics.IsValid(target.actor) ||
            physics.GetActor(target.actor).bodyId != target.bodyId) {
            continue;
        }
        // Activation was evaluated parent-first at publication. A reparented
        // or transferred renderer still needs a walk of its new live hierarchy.
        const auto state = currentHierarchy[captured.transform];
        auto *object = renderer->GetGameObject();
        if (!object)
            continue;
        const bool inPlace =
            state != NodeState::Changed && object->GetTransform() == snapshot.transforms[captured.transform].identity;
        if (inPlace ? state != NodeState::Active : !object->IsActiveInHierarchy())
            continue;
        auto found = m_impl->entries.find(renderer);
        if (found != m_impl->entries.end() &&
            !found->second.Renderer().reference.SameComponentIdentity(captured.reference))
            found = m_impl->entries.end();
        const auto &current = renderer->GetPoseBuffer();
        if (current && (found == m_impl->entries.end() || current != found->second.source))
            continue;
        auto *entry = found != m_impl->entries.end() ? &found->second : nullptr;
        if (entry) {
            entry->coverage = coverage;
            ++retainedCount;
        }
        const auto pivot = renderer->GetSubmeshIndex() >= 0 ? renderer->GetMeshPivotOffset() : glm::vec3(0);
        const auto currentContinuity = m_impl->continuity.find(target.bodyId);
        if (pivot != captured.pivot || renderer->GetLocalBoundsMin() != captured.boundsMin ||
            renderer->GetLocalBoundsMax() != captured.boundsMax || state == NodeState::Changed ||
            target.continuity != (currentContinuity != m_impl->continuity.end() ? currentContinuity->second : 0)) {
            allPublished = false;
            continue;
        }
        hasOutputs = true;
        // A sealed allocation changes every step, but the row bindings often
        // stay fixed. Only revisit bindings that need new metadata or a rebind.
        if (!reuseSource || !entry || entry->source != source || entry->snapshot != prepared.snapshot ||
            entry->element != output || entry->actor != target.actor || entry->bodyId != target.bodyId ||
            entry->bodyContinuity != target.continuity || current != entry->source ||
            (!bindingsCurrent && renderer->GetDevicePose().element != output))
            pendingBindings.push_back({output, entry});
    }
    bool reboundAny = false;
    if (retainedCount != m_impl->entries.size() || !pendingBindings.empty()) {
        m_impl->InvalidateRetirement();
        m_impl->retirement.reserve(targetCount);
    }
    // Removed components and explicit replacement sources no longer belong
    // to the automatic publication. Clearing them cannot release a user source.
    if (retainedCount != m_impl->entries.size()) {
        for (auto it = m_impl->entries.begin(); it != m_impl->entries.end();) {
            if (it->second.coverage != coverage) {
                Impl::ClearOwned(it->first, it->second);
                it = m_impl->entries.erase(it);
                reboundAny = true;
            } else
                ++it;
        }
    }
    if (!allPublished) {
        m_impl->published.reset();
        if (reboundTargets)
            *reboundTargets = reboundAny;
        return false;
    }
    // A world's meshes select rows from one accepted pose allocation. Publish
    // that range once while retaining the row and continuity of each endpoint.
    if (!hasOutputs) {
        if (source)
            reboundAny = true;
        source.reset();
    } else {
        if (!reuseSource) {
            source = std::make_shared<RenderPoseBuffer>(models, bounds, sourceCapacity, work.firstOutput,
                                                        work.firstOutput, work.producer, work.sliceLease);
            reboundAny = true;
        } else {
            source->PublishWithProducer(models, bounds, work.firstOutput, work.firstOutput, work.producer,
                                        work.sliceLease);
        }
    }
    for (const auto &[output, existing] : pendingBindings) {
        const auto &target = prepared.targets[output];
        const auto &captured = snapshot.renderers[target.renderer];
        auto *renderer = captured.identity;
        const auto &current = renderer->GetPoseBuffer();
        auto &entry = existing ? *existing : m_impl->entries.try_emplace(renderer).first->second;
        bool rebind = entry.source != source || entry.element != output || entry.actor != target.actor ||
                      entry.bodyId != target.bodyId || entry.bodyContinuity != target.continuity ||
                      current != entry.source || (!bindingsCurrent && renderer->GetDevicePose().element != output);
        if (!rebind && entry.snapshot != prepared.snapshot) {
            rebind = !comparison.Matches(entry.snapshot, snapshot, entry.Renderer().transform, captured.transform);
        }
        if (entry.source != source)
            entry.source = source;
        entry.actor = target.actor;
        entry.bodyId = target.bodyId;
        entry.bodyContinuity = target.continuity;
        // The immutable snapshot already owns the generation-checked component reference.
        if (entry.snapshot != prepared.snapshot)
            entry.snapshot = prepared.snapshot;
        entry.rendererIndex = target.renderer;
        entry.element = output;
        if (rebind) {
            entry.continuity = ++m_impl->nextContinuity;
            renderer->SetPoseBuffer(source, output, entry.continuity);
            reboundAny = true;
        }
    }
    if (reboundTargets)
        *reboundTargets = reboundAny;
    m_impl->published = prepared.snapshot;
    if (source && m_impl->entries.size() == targetCount) {
        m_impl->publishedBindings = work.bindings;
        if (authorUnchanged && targetCount == snapshot.renderers.size())
            m_impl->boundRendererVersion = SceneManager::Instance().GetMeshRendererVersion();
    }
    m_impl->numericalGeneration = numericalGeneration;
    return true;
}

void PhysicsGpuRenderBindings::MarkDiscontinuity(uint32_t bodyId)
{
    if (bodyId != UINT32_MAX)
        ++m_impl->continuity[bodyId];
}

void PhysicsGpuRenderBindings::RetireBody(uint32_t bodyId) noexcept
{
    m_impl->RetireEntries(bodyId);
    m_impl->continuity.erase(bodyId);
    m_impl->prepared.reset();
    m_impl->preparedLayout.reset();
    m_impl->published.reset();
    m_impl->publishedBindings.reset();
    m_impl->boundRendererVersion.reset();
    if (m_impl->entries.empty())
        m_impl->source.reset();
}

void PhysicsGpuRenderBindings::Clear() noexcept
{
    ++m_impl->lifetime;
    for (const auto &[renderer, entry] : m_impl->entries)
        Impl::ClearOwned(renderer, entry);
    m_impl->InvalidateRetirement();
    m_impl->entries.clear();
    m_impl->previousTransformCount = 0;
    m_impl->continuity.clear();
    m_impl->source.reset();
    m_impl->prepared.reset();
    m_impl->preparedLayout.reset();
    m_impl->published.reset();
    m_impl->publishedBindings.reset();
    m_impl->boundRendererVersion.reset();
    m_impl->numericalGeneration = 0;
}

} // namespace infernux
