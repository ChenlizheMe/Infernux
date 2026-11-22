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
    std::vector<rhi::ComputeDispatchDesc> &dispatches, std::vector<rhi::ComputeBufferRead> &reads)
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
    for (uint32_t lane = 0; lane < Lanes::RowWords; ++lane)
        if (mask & (1u << lane))
            read.m_laneOffsets[lane] = read.m_rowWords++;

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
    constexpr auto laneBytes = 4 * sizeof(float);
    std::vector<rhi::ComputeBufferRead> ranges;
    std::vector<uint32_t> uniqueRows;
    if (packer && mask != 0)
        uniqueRows.reserve(rows.size());
    uint32_t previous = UINT32_MAX;
    for (const auto &[row, index] : rows) {
        if (row != previous) {
            if (packer) {
                if (mask != 0)
                    uniqueRows.push_back(row);
            } else {
                const auto base = (source.firstRow + row) * Lanes::RowBytes;
                for (uint32_t lane = 0; lane < Lanes::RowWords; ++lane) {
                    if ((mask & (1u << lane)) == 0)
                        continue;
                    const auto offset = base + lane * laneBytes;
                    if (ranges.empty() || ranges.back().offset + ranges.back().byteSize != offset) {
                        ranges.push_back({source.states, offset, laneBytes});
                        read.m_transferWords.push_back(1);
                    } else {
                        ranges.back().byteSize += laneBytes;
                        ++read.m_transferWords.back();
                    }
                }
            }
            ++read.m_uniqueRows;
            previous = row;
        }
        read.m_rows[index] = static_cast<uint32_t>(read.m_uniqueRows - 1);
    }
    if (!uniqueRows.empty()) {
        packer->AppendMotionReadback(source, uniqueRows, mask, read.m_rowWords, updates, dispatches, reads);
        read.m_transferWords.push_back(read.m_uniqueRows * read.m_rowWords);
    } else if (!ranges.empty()) {
        reads.insert(reads.end(), std::make_move_iterator(ranges.begin()), std::make_move_iterator(ranges.end()));
    }
    return read;
}

std::vector<PhysicsBodyMotionState> PhysicsGpuMotionRead::Read(std::vector<bool> *sleeping) const
{
    return ReadFrom(packet.get(), sleeping);
}

std::vector<PhysicsBodyMotionState>
PhysicsGpuMotionRead::ReadFrom(const rhi::PreparedComputeBatch *source, std::vector<bool> *sleeping) const
{
    using Word = std::array<float, 4>;
    std::vector<Word> raw(m_uniqueRows * m_rowWords);
    size_t wordsRead = 0;
    for (size_t receipt = 0; receipt < m_transferWords.size(); ++receipt) {
        const size_t words = m_transferWords[receipt];
        const auto readback = source->Readback(receipt);
        (void)readback->IsComplete();
        readback->ReadInto(raw[wordsRead].data(), words * sizeof(Word));
        wordsRead += words;
    }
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

// Active state follows the live GameObject graph, which can differ from a
// pending snapshot after reparenting. Share ancestors without recursive calls.
struct ActiveHierarchy
{
    std::unordered_map<const GameObject *, bool> values;
    std::vector<const GameObject *> path;

    bool IsActive(const GameObject *object)
    {
        if (!object)
            return false;
        path.clear();
        const auto *ancestor = object;
        while (ancestor && values.find(ancestor) == values.end()) {
            path.push_back(ancestor);
            ancestor = ancestor->GetParent();
        }
        bool active = !ancestor || values.at(ancestor);
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            active = active && (*it)->IsActive();
            values.emplace(*it, active);
        }
        return values.at(object);
    }
};
} // namespace

struct PhysicsGpuRenderBindings::Snapshot
{
    struct TransformValue
    {
        Transform *identity = nullptr;
        PhysicsTargetReference reference;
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
        uint32_t transform = NoNode;
        glm::vec3 pivot{};
        glm::vec3 boundsMin{};
        glm::vec3 boundsMax{};
    };
    std::vector<TransformValue> transforms;
    std::vector<RendererValue> renderers;
    std::unordered_map<uint32_t, uint64_t> continuity;
    uint64_t lifetime = 0;
};

namespace
{
using Snapshot = PhysicsGpuRenderBindings::Snapshot;

bool SameSnapshot(const Snapshot &a, const Snapshot &b)
{
    if (a.transforms.size() != b.transforms.size() || a.renderers.size() != b.renderers.size() ||
        a.continuity != b.continuity)
        return false;
    for (size_t i = 0; i < a.transforms.size(); ++i) {
        const auto &x = a.transforms[i];
        const auto &y = b.transforms[i];
        if (x.identity != y.identity || x.reference.GetComponent() != y.reference.GetComponent() ||
            x.actor != y.actor || x.bodyId != y.bodyId || x.parent != y.parent || x.world != y.world ||
            x.scale != y.scale || x.authored != y.authored)
            return false;
        // An independent actor gets its pose from accepted device state, not
        // from the last lazily materialized CPU local position/rotation.
        if (!x.actor.IsValid() && (x.position != y.position || x.rotation != y.rotation))
            return false;
    }
    for (size_t i = 0; i < a.renderers.size(); ++i) {
        const auto &x = a.renderers[i];
        const auto &y = b.renderers[i];
        if (x.identity != y.identity || x.reference.GetComponent() != y.reference.GetComponent() ||
            x.transform != y.transform || x.pivot != y.pivot || x.boundsMin != y.boundsMin ||
            x.boundsMax != y.boundsMax)
            return false;
    }
    return true;
}

struct HierarchyComparison
{
    PhysicsGpuRenderBindings::SnapshotPtr previous;
    std::unordered_map<uint64_t, bool> values;
    std::vector<uint64_t> path;

    bool Matches(const Snapshot &current, uint32_t oldIndex, uint32_t currentIndex)
    {
        path.clear();
        bool same;
        for (;;) {
            if (oldIndex == NoNode || currentIndex == NoNode) {
                same = oldIndex == currentIndex;
                break;
            }
            const uint64_t pair = (uint64_t(oldIndex) << 32) | currentIndex;
            if (const auto found = values.find(pair); found != values.end()) {
                same = found->second;
                break;
            }
            path.push_back(pair);
            const auto &old = previous->transforms[oldIndex];
            const auto &next = current.transforms[currentIndex];
            // Continuity compares native identities, lifetime references and
            // scene/parent membership only, independently of authored poses.
            if (old.identity != next.identity || old.reference.GetComponent() != next.reference.GetComponent() ||
                old.world != next.world) {
                same = false;
                break;
            }
            oldIndex = old.parent;
            currentIndex = next.parent;
        }
        for (const auto pair : path)
            values.emplace(pair, same);
        return same;
    }
};

std::vector<uint8_t> CurrentHierarchy(const Snapshot &snapshot)
{
    std::vector<uint8_t> current(snapshot.transforms.size(), 0);
    auto &store = TransformECSStore::Instance();
    // Capture stores parents first. A changed ancestor invalidates every
    // descendant in this one pass instead of being checked for each mesh.
    for (size_t index = 0; index < snapshot.transforms.size(); ++index) {
        const auto &value = snapshot.transforms[index];
        if ((value.parent != NoNode && !current[value.parent]) || value.reference.GetComponent() != value.identity)
            continue;
        auto *object = value.identity->GetGameObject();
        if (!object || !object->GetScene() || object->GetScene()->GetWorldId() != value.world ||
            store.GetAuthoredPoseRevision(value.identity->GetECSHandle()) != value.authored ||
            store.GetLocalScale(value.identity->GetECSHandle()) != value.scale)
            continue;
        const auto *parent = value.identity->GetParent();
        if (parent != (value.parent == NoNode ? nullptr : snapshot.transforms[value.parent].identity))
            continue;
        current[index] = 1;
    }
    return current;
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
        PhysicsTargetReference reference;
        std::shared_ptr<RenderPoseBuffer> source;
        PhysicsActorHandle actor;
        uint32_t bodyId = UINT32_MAX;
        uint64_t bodyContinuity = 0;
        uint64_t continuity = 0;
        SnapshotPtr snapshot;
        uint32_t transform = NoNode;
    };
    std::unordered_map<MeshRenderer *, Entry> entries;
    std::unordered_map<uint32_t, uint64_t> continuity;
    SnapshotPtr published;
    uint64_t numericalGeneration = 0;
    uint64_t nextContinuity = 0;
    uint64_t lifetime = 1;

    static void ClearOwned(MeshRenderer *identity, const Entry &entry)
    {
        if (entry.reference.GetComponent() == identity && identity->GetPoseBuffer() == entry.source)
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

PhysicsGpuRenderBindings::SnapshotPtr PhysicsGpuRenderBindings::Capture(RuntimeWorld &world) const
{
    const WorldExecutionScope ownerScope(&world);
    const auto &renderers = SceneManager::Instance().GetActiveMeshRenderers();
    if (renderers.empty() && m_impl->entries.empty())
        return {};
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->continuity = m_impl->continuity;
    snapshot->lifetime = m_impl->lifetime;
    auto &transforms = TransformECSStore::Instance();
    auto &physics = PhysicsECSStore::Instance();
    struct Ancestry
    {
        Transform *parent = nullptr;
        PhysicsActorHandle actor;
        uint32_t bodyId = UINT32_MAX;
        bool hasActor = false;
    };
    std::unordered_map<const Transform *, Ancestry> ancestry;
    std::unordered_map<const Transform *, uint32_t> indices;
    ActiveHierarchy active;
    std::vector<Transform *> ancestryPath, capturePath;
    ancestry.reserve(renderers.size());
    indices.reserve(renderers.size());
    snapshot->renderers.reserve(renderers.size());
    const auto captureAncestry = [&](Transform *transform) -> const Ancestry & {
        ancestryPath.clear();
        auto *ancestor = transform;
        while (ancestor && ancestry.find(ancestor) == ancestry.end()) {
            ancestryPath.push_back(ancestor);
            ancestor = ancestor->GetParent();
        }
        for (auto it = ancestryPath.rbegin(); it != ancestryPath.rend(); ++it) {
            auto *current = *it;
            Ancestry value;
            value.parent = current->GetParent();
            value.actor = physics.FindActor(current->GetGameObject());
            const bool ownActor = physics.IsValid(value.actor);
            if (ownActor)
                value.bodyId = physics.GetActor(value.actor).bodyId;
            value.hasActor = ownActor || (value.parent && ancestry.at(value.parent).hasActor);
            ancestry.emplace(current, value);
        }
        return ancestry.at(transform);
    };
    const auto captureTransform = [&](Transform *transform) -> uint32_t {
        if (const auto found = indices.find(transform); found != indices.end())
            return found->second;
        capturePath.clear();
        auto *ancestor = transform;
        while (ancestor && indices.find(ancestor) == indices.end()) {
            capturePath.push_back(ancestor);
            ancestor = ancestry.at(ancestor).parent;
        }
        uint32_t parentIndex = ancestor ? indices.at(ancestor) : NoNode;
        for (auto it = capturePath.rbegin(); it != capturePath.rend(); ++it) {
            auto *current = *it;
            const auto &capturedAncestry = ancestry.at(current);
            Snapshot::TransformValue value;
            value.identity = current;
            value.reference = PhysicsTargetReference(current);
            value.parent = parentIndex;
            value.world = current->GetGameObject()->GetScene()->GetWorldId();
            value.actor = capturedAncestry.actor;
            value.bodyId = capturedAncestry.bodyId;
            const auto handle = current->GetECSHandle();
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
            parentIndex = static_cast<uint32_t>(snapshot->transforms.size());
            snapshot->transforms.push_back(std::move(value));
            indices.emplace(current, parentIndex);
        }
        return parentIndex;
    };
    for (auto *renderer : renderers) {
        if (!renderer || !renderer->IsEnabled())
            continue;
        auto *object = renderer->GetGameObject();
        if (!object || !object->GetScene() || object->GetScene()->GetRuntimeWorld() != &world ||
            !active.IsActive(object))
            continue;
        const auto existing = m_impl->entries.find(renderer);
        const auto &source = renderer->GetPoseBuffer();
        if (source && (existing == m_impl->entries.end() || existing->second.reference.GetComponent() != renderer ||
                       source != existing->second.source))
            continue; // Explicit user/NN pose bindings have priority.
        const auto &path = captureAncestry(object->GetTransform());
        if (!path.hasActor || renderer->RequiresCpuPoseForGeometry())
            continue;
        const auto transform = captureTransform(object->GetTransform());
        snapshot->renderers.push_back({renderer, PhysicsTargetReference(renderer), transform,
                                       renderer->GetSubmeshIndex() >= 0 ? renderer->GetMeshPivotOffset() : glm::vec3(0),
                                       renderer->GetLocalBoundsMin(), renderer->GetLocalBoundsMax()});
    }
    return snapshot;
}

bool PhysicsGpuRenderBindings::NeedsExport(const Snapshot &snapshot, uint64_t numericalGeneration) const
{
    if (snapshot.renderers.empty() && m_impl->entries.empty())
        return false;
    if (!m_impl->published || m_impl->numericalGeneration != numericalGeneration ||
        !SameSnapshot(snapshot, *m_impl->published))
        return true;
    for (const auto &renderer : snapshot.renderers) {
        const auto entry = m_impl->entries.find(renderer.identity);
        if (renderer.reference.GetComponent() == renderer.identity && entry != m_impl->entries.end() &&
            renderer.identity->GetPoseBuffer() != entry->second.source)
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
    std::vector<std::optional<PhysicsGpuBodyPoseBinding>> actors;
    actors.reserve(captured.transforms.size());
    for (const auto &transform : captured.transforms)
        actors.push_back(transform.bodyId == UINT32_MAX ? std::nullopt : resolve(transform.actor, transform.bodyId));
    std::vector<uint32_t> nodeIndices(captured.transforms.size(), NoNode);
    for (size_t i = 0; i < actors.size(); ++i)
        if (actors[i]) {
            nodeIndices[i] = static_cast<uint32_t>(prepared.nodes.size());
            prepared.nodes.emplace_back();
        }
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
    for (size_t i = 0; i < actors.size(); ++i) {
        const auto &transform = captured.transforms[i];
        const auto &parent = transform.parent == NoNode ? noParent : chains[transform.parent];
        auto &chain = chains[i];
        if (actors[i]) {
            auto &node = prepared.nodes[nodeIndices[i]];
            node.bodyParent = {actors[i]->row, parent.root == NoNode ? NoNode : nodeIndices[parent.root], 0, 0};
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
            chain.inverse = transform.LocalInverse() * parent.inverse;
            chain.rotation = Multiply(parent.rotation, transform.rotation);
        }
    }
    for (size_t i = 0; i < captured.renderers.size(); ++i) {
        const auto &renderer = captured.renderers[i];
        const auto &chain = chains[renderer.transform];
        const auto root = chain.root;
        if (root == NoNode)
            continue;
        physics::gpu_render::PoseBinding binding{};
        binding.nodeIndex = {nodeIndices[root], 0, 0, 0};
        binding.objectLocal0 = Float4(chain.affine[0]);
        binding.objectLocal1 = Float4(chain.affine[1]);
        binding.objectLocal2 = Float4(chain.affine[2]);
        binding.objectLocal3 = Float4(chain.affine[3]);
        binding.drawPivot = Float4(glm::vec4(renderer.pivot, 0));
        binding.boundsCenter = Float4(glm::vec4((renderer.boundsMin + renderer.boundsMax) * 0.5f, 0));
        binding.boundsExtent = Float4(glm::vec4((renderer.boundsMax - renderer.boundsMin) * 0.5f, 0));
        prepared.bindings.push_back(binding);
        prepared.targets.push_back(
            {i, captured.transforms[root].actor, actors[root]->id, Continuity(captured, actors[root]->id)});
    }
    return prepared;
}

PhysicsGpuRenderBindings::Export PhysicsGpuRenderBindings::PrepareExport(SnapshotPtr snapshot,
                                                                         const ResolveBody &resolve) const
{
    Export result;
    result.bindings = Prepare(std::move(snapshot), resolve);
    return result;
}

PhysicsGpuRenderPoseBatch
PhysicsGpuRenderBindings::PrepareDeviceExports(const PhysicsGpuPoseSource &source, const std::vector<Export *> &exports,
                                             const PhysicsGpuRenderPoses &program)
{
    using namespace physics::gpu_render;
    size_t nodeCount = 0, outputCount = 0;
    for (const auto *output : exports) {
        if (output->bindings.bindings.empty())
            continue;
        nodeCount += output->bindings.nodes.size();
        outputCount += output->bindings.bindings.size();
    }
    if (nodeCount > UINT32_MAX / 8 || outputCount > UINT32_MAX / 4)
        throw std::length_error("GPU physics render batch exceeds its device index range");
    std::vector<PoseNode> nodes;
    std::vector<PoseBinding> bindings;
    nodes.reserve(nodeCount);
    bindings.reserve(outputCount);
    for (auto *output : exports) {
        auto &prepared = output->bindings;
        if (prepared.bindings.empty())
            continue;
        const auto firstNode = static_cast<uint32_t>(nodes.size());
        output->firstOutput = static_cast<uint32_t>(bindings.size());
        for (auto &node : prepared.nodes) {
            if (node.bodyParent.y != PoseNoParent)
                node.bodyParent.y += firstNode;
            nodes.push_back(node);
        }
        for (auto &binding : prepared.bindings) {
            binding.nodeIndex.x += firstNode;
            bindings.push_back(binding);
        }
        prepared.nodes.clear();
        prepared.bindings.clear();
    }
    return program.Prepare(source, nodes, bindings);
}

void PhysicsGpuRenderBindings::SealDeviceExports(const std::vector<Export *> &exports,
                                                const PhysicsGpuRenderPoseOutput &completed)
{
    auto models = completed.models->Freeze();
    auto bounds = completed.bounds->Freeze();
    for (auto *output : exports) {
        output->models = models;
        output->bounds = bounds;
    }
}

bool PhysicsGpuRenderBindings::Publish(const Export &work, uint64_t numericalGeneration)
{
    const auto &prepared = work.bindings;
    const auto &models = work.models;
    const auto &bounds = work.bounds;
    const auto &snapshot = *prepared.snapshot;
    if (snapshot.lifetime != m_impl->lifetime)
        return false; // A completed old job cannot reacquire bindings after Stop.
    auto &physics = PhysicsECSStore::Instance();
    const auto currentHierarchy = CurrentHierarchy(snapshot);
    ActiveHierarchy active;
    std::unordered_map<const Snapshot *, HierarchyComparison> hierarchyComparisons;
    std::unordered_set<MeshRenderer *> retained;
    std::vector<size_t> outputs;
    outputs.reserve(prepared.targets.size());
    bool allPublished = true;
    // Inspect the complete automatic set before changing any endpoint. Scene
    // extraction then sees either the previous or this completed generation,
    // even when an author edited one child while its export was pending.
    for (size_t output = 0; output < prepared.targets.size(); ++output) {
        const auto &target = prepared.targets[output];
        const auto &captured = snapshot.renderers[target.renderer];
        auto *renderer = captured.identity;
        if (captured.reference.GetComponent() != renderer || !renderer->IsEnabled() ||
            !active.IsActive(renderer->GetGameObject()) || renderer->RequiresCpuPoseForGeometry() ||
            !physics.IsValid(target.actor) || physics.GetActor(target.actor).bodyId != target.bodyId) {
            continue;
        }
        auto found = m_impl->entries.find(renderer);
        if (found != m_impl->entries.end() && found->second.reference.GetComponent() != renderer)
            found = m_impl->entries.end();
        const auto &current = renderer->GetPoseBuffer();
        if (current && (found == m_impl->entries.end() || current != found->second.source))
            continue;
        retained.insert(renderer);
        const auto pivot = renderer->GetSubmeshIndex() >= 0 ? renderer->GetMeshPivotOffset() : glm::vec3(0);
        const auto currentContinuity = m_impl->continuity.find(target.bodyId);
        if (pivot != captured.pivot || renderer->GetLocalBoundsMin() != captured.boundsMin ||
            renderer->GetLocalBoundsMax() != captured.boundsMax || !currentHierarchy[captured.transform] ||
            Continuity(snapshot, target.bodyId) !=
                (currentContinuity != m_impl->continuity.end() ? currentContinuity->second : 0)) {
            allPublished = false;
            continue;
        }
        outputs.push_back(output);
    }
    // Removed components and explicit replacement sources no longer belong
    // to the automatic publication. Clearing them cannot release a user source.
    for (auto it = m_impl->entries.begin(); it != m_impl->entries.end();) {
        if (retained.find(it->first) == retained.end()) {
            Impl::ClearOwned(it->first, it->second);
            it = m_impl->entries.erase(it);
        } else
            ++it;
    }
    if (!allPublished) {
        m_impl->published.reset();
        return false;
    }
    for (const auto output : outputs) {
        const auto &target = prepared.targets[output];
        const auto &captured = snapshot.renderers[target.renderer];
        auto *renderer = captured.identity;
        auto found = m_impl->entries.find(renderer);
        if (found != m_impl->entries.end() && found->second.reference.GetComponent() != renderer) {
            m_impl->entries.erase(found);
            found = m_impl->entries.end();
        }
        const auto &current = renderer->GetPoseBuffer();
        if (found == m_impl->entries.end())
            found = m_impl->entries.emplace(renderer, Impl::Entry{}).first;
        auto &entry = found->second;
        bool rebind = !entry.source || entry.actor != target.actor || entry.bodyId != target.bodyId ||
                      entry.bodyContinuity != target.continuity || current != entry.source || !entry.snapshot;
        if (!rebind) {
            auto &comparison = hierarchyComparisons[entry.snapshot.get()];
            if (!comparison.previous)
                comparison.previous = entry.snapshot;
            rebind = !comparison.Matches(snapshot, entry.transform, captured.transform);
        }
        const auto deviceRow = work.firstOutput + static_cast<uint32_t>(output);
        if (!entry.source)
            entry.source = std::make_shared<RenderPoseBuffer>(models, bounds, 1, deviceRow, deviceRow);
        else
            entry.source->Publish(models, bounds, deviceRow, deviceRow);
        entry.reference = captured.reference;
        entry.actor = target.actor;
        entry.bodyId = target.bodyId;
        entry.bodyContinuity = target.continuity;
        entry.snapshot = prepared.snapshot;
        entry.transform = captured.transform;
        if (rebind) {
            entry.continuity = ++m_impl->nextContinuity;
            renderer->SetPoseBuffer(entry.source, 0, entry.continuity);
        }
    }
    m_impl->published = prepared.snapshot;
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
    for (auto it = m_impl->entries.begin(); it != m_impl->entries.end();) {
        if (it->second.bodyId == bodyId) {
            Impl::ClearOwned(it->first, it->second);
            it = m_impl->entries.erase(it);
        } else
            ++it;
    }
    m_impl->continuity.erase(bodyId);
    m_impl->published.reset();
}

void PhysicsGpuRenderBindings::Clear() noexcept
{
    ++m_impl->lifetime;
    for (const auto &[renderer, entry] : m_impl->entries)
        Impl::ClearOwned(renderer, entry);
    m_impl->entries.clear();
    m_impl->continuity.clear();
    m_impl->published.reset();
    m_impl->numericalGeneration = 0;
}

} // namespace infernux
