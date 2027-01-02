#include "TransformECSStore.h"
#include "GameObject.h"
#include "Scene.h"
#include "Transform.h"
#include "WorldStoreBundle.h"
#include "infernux/core/math/QuaternionEuler.h"
#include "infernux/core/math/RectLayoutTypes.h"
#include <algorithm>
#include <cmath>
#include <core/threading/JobSystem.h>
#include <cstring>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace infernux
{

namespace
{
constexpr uint8_t kAuthoredPosePending = 0x40;
constexpr uint8_t kAuthoredPoseConsumed = 0x80;

glm::quat EulerYXZToQuat(const glm::vec3 &eulerDeg)
{
    glm::vec3 r = glm::radians(eulerDeg);
    float cx = std::cos(r.x * 0.5f), sx = std::sin(r.x * 0.5f);
    float cy = std::cos(r.y * 0.5f), sy = std::sin(r.y * 0.5f);
    float cz = std::cos(r.z * 0.5f), sz = std::sin(r.z * 0.5f);

    glm::quat q;
    q.w = cy * cx * cz + sy * sx * sz;
    q.x = cy * sx * cz + sy * cx * sz;
    q.y = sy * cx * cz - cy * sx * sz;
    q.z = cy * cx * sz - sy * sx * cz;
    const auto normalized = rotation::NormalizeTransform(q.x, q.y, q.z, q.w);
    return glm::quat(normalized[3], normalized[0], normalized[1], normalized[2]);
}

glm::vec3 QuatToEulerYXZ(const glm::quat &rotation)
{
    const auto euler = infernux::rotation::ToEulerYXZ(rotation.x, rotation.y, rotation.z, rotation.w);
    return glm::vec3(euler[0], euler[1], euler[2]);
}

glm::quat RotationFromAffine(const glm::mat4 &world)
{
    // World matrices include authoring scale. quat_cast() on a scaled 3x3
    // does not recover the hierarchical rotation, so a 0.16 grenade with a
    // non-zero parent/local euler would drift between edit preview (TRS
    // matrix) and Play (frame-cache / physics writeback).
    glm::vec3 axisX(world[0]);
    glm::vec3 axisY(world[1]);
    glm::vec3 axisZ(world[2]);
    const float lengthX = glm::length(axisX);
    const float lengthY = glm::length(axisY);
    const float lengthZ = glm::length(axisZ);
    if (lengthX > 1.0e-8f)
        axisX /= lengthX;
    if (lengthY > 1.0e-8f)
        axisY /= lengthY;
    if (lengthZ > 1.0e-8f)
        axisZ /= lengthZ;
    return glm::normalize(glm::quat_cast(glm::mat3(axisX, axisY, axisZ)));
}

template <typename Apply>
void ApplyWorldBatchInHierarchyOrder(Transform *const *transforms, size_t count, const Apply &apply)
{
    // Independent roots retain the allocation-free linear path. Nested rows
    // use the flat SoA ancestor depth maintained in TransformECSStore.
    // The input row breaks depth ties, so duplicate targets keep last-row wins
    // without reordering or modifying the caller's value array.
    std::vector<std::pair<size_t, size_t>> nested;
    for (size_t row = 0; row < count; ++row) {
        const Transform *tf = transforms[row];
        const size_t depth = tf->Store().GetHierarchyDepth(tf->GetECSHandle());
        if (depth != 0)
            nested.emplace_back(depth, row);
    }
    std::sort(nested.begin(), nested.end());
    for (size_t row = 0; row < count; ++row) {
        const Transform *tf = transforms[row];
        if (tf->Store().GetHierarchyDepth(tf->GetECSHandle()) == 0)
            apply(row);
    }
    for (const auto &[depth, row] : nested)
        apply(row);
}
} // namespace

TransformECSStore::TransformECSStore() = default;
TransformECSStore::~TransformECSStore() = default;

void TransformECSStore::UnlinkFromParentSlot(uint32_t childSlot) noexcept
{
    if (childSlot >= m_parentIndex.size())
        return;
    const uint32_t parentSlot = m_parentIndex[childSlot];
    if (parentSlot == UINT32_MAX)
        return;
    const uint32_t prevSib = m_prevSiblingIndex[childSlot];
    const uint32_t nextSib = m_nextSiblingIndex[childSlot];
    // The head's back link holds the tail. Forward traversal remains
    // null-terminated, including for a single child pointing back to itself.
    auto &head = m_firstChildIndex[parentSlot];
    if (head == childSlot)
        head = nextSib;
    else
        m_nextSiblingIndex[prevSib] = nextSib;
    if (nextSib != UINT32_MAX)
        m_prevSiblingIndex[nextSib] = prevSib;
    else if (head != UINT32_MAX)
        m_prevSiblingIndex[head] = prevSib;
    m_parentIndex[childSlot] = UINT32_MAX;
    m_prevSiblingIndex[childSlot] = UINT32_MAX;
    m_nextSiblingIndex[childSlot] = UINT32_MAX;
}

void TransformECSStore::RefreshSubtreeDepths(uint32_t rootSlot) noexcept
{
    if (rootSlot >= m_hierarchyDepth.size())
        return;
    const uint32_t rootParent = m_parentIndex[rootSlot];
    const uint16_t baseDepth =
        (rootParent != UINT32_MAX && rootParent < m_hierarchyDepth.size())
            ? static_cast<uint16_t>(std::min<uint32_t>(UINT16_MAX, uint32_t{m_hierarchyDepth[rootParent]} + 1u))
            : uint16_t{0};
    m_hierarchyDepth[rootSlot] = baseDepth;

    uint32_t cur = m_firstChildIndex[rootSlot];
    while (cur != UINT32_MAX) {
        const uint32_t p = m_parentIndex[cur];
        m_hierarchyDepth[cur] =
            (p != UINT32_MAX && p < m_hierarchyDepth.size())
                ? static_cast<uint16_t>(std::min<uint32_t>(UINT16_MAX, uint32_t{m_hierarchyDepth[p]} + 1u))
                : uint16_t{0};
        uint32_t next = m_firstChildIndex[cur];
        if (next == UINT32_MAX) {
            uint32_t climb = cur;
            while (climb != rootSlot && climb != UINT32_MAX) {
                const uint32_t sib = m_nextSiblingIndex[climb];
                if (sib != UINT32_MAX) {
                    next = sib;
                    break;
                }
                climb = m_parentIndex[climb];
            }
        }
        cur = next;
    }
}

void TransformECSStore::SetParentLink(Handle child, Handle newParent)
{
    if (!IsValid(child))
        return;
    const uint32_t childSlot = child.index;
    const uint32_t newParentSlot = IsValid(newParent) ? newParent.index : UINT32_MAX;
    if (newParentSlot == childSlot)
        return;
    if (m_parentIndex[childSlot] == newParentSlot)
        return;

    // Guard against accidental cycles in flat links
    for (uint32_t anc = newParentSlot; anc != UINT32_MAX;) {
        if (anc == childSlot)
            return;
        anc = anc < m_parentIndex.size() ? m_parentIndex[anc] : UINT32_MAX;
    }

    UnlinkFromParentSlot(childSlot);
    if (newParentSlot != UINT32_MAX) {
        m_parentIndex[childSlot] = newParentSlot;
        auto &head = m_firstChildIndex[newParentSlot];
        if (head == UINT32_MAX) {
            head = childSlot;
        } else {
            const uint32_t tail = m_prevSiblingIndex[head];
            m_nextSiblingIndex[tail] = childSlot;
            m_prevSiblingIndex[childSlot] = tail;
        }
        m_prevSiblingIndex[head] = childSlot;
    }
    RefreshSubtreeDepths(childSlot);
    ++m_structuralVersion;
}

void TransformECSStore::UpdateRectLocalPosition(Handle h, ui::RectTransformState &layout, glm::vec2 value)
{
    if (layout.drive && layout.drive->position)
        MarkRectLayoutInputChanged(h);
    const auto position = layout.SetLocalPosition({value.x, value.y});
    m_localPositions[h.index].x = position[0];
    m_localPositions[h.index].y = position[1];
}

uint64_t TransformECSStore::RectLayoutInputRevision(Handle h) const noexcept
{
    const auto &layout = m_rectLayouts[h.index];
    return layout ? layout->inputRevision : 0;
}

void TransformECSStore::MarkRectLayoutInputChanged(Handle h) noexcept
{
    const auto revision = ++m_rectLayoutInputRevision;
    if (auto &layout = m_rectLayouts[h.index])
        layout->inputRevision = revision;
}

void TransformECSStore::DisableRectLayout(Handle h)
{
    if (!m_rectLayouts[h.index])
        return;
    m_rectLayouts[h.index].reset();
    MarkRectLayoutInputChanged(h);
}

TransformECSStore &TransformECSStore::Instance()
{
    return *WorldStoreBundle::Active().transforms;
}

ui::RectTransformState &TransformECSStore::EnableRectLayout(Handle h)
{
    auto &layout = m_rectLayouts[h.index];
    if (!layout) {
        layout = std::make_unique<RectLayoutEntry>();
        MarkRectLayoutInputChanged(h);
    }
    return *layout;
}

std::weak_ptr<const RectTransformOwner> TransformECSStore::BindRectLayoutOwner(Handle h)
{
    auto &layout = *m_rectLayouts[h.index];
    if (!layout.owner)
        layout.owner = std::make_shared<const RectTransformOwner>(RectTransformOwner{m_owners[h.index]});
    return layout.owner;
}

void TransformECSStore::MoveRectLayoutTo(Handle h, TransformECSStore &target, Handle targetHandle)
{
    auto &layout = m_rectLayouts[h.index];
    if (!layout)
        return;
    layout->spec = layout->AuthoringSpec();
    layout->drive.reset();
    target.m_rectLayouts[targetHandle.index] = std::move(layout);
    MarkRectLayoutInputChanged(h);
    target.MarkRectLayoutInputChanged(targetHandle);
}

void TransformECSStore::ApplyRectLayout(Handle h, bool authored)
{
    const auto point = m_rectLayouts[h.index]->LocalPosition();
    if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(m_localPositions[h.index].z))
        return;
    const bool unchanged = (m_localPositions[h.index].x == point[0] && m_localPositions[h.index].y == point[1]);
    if (!authored && unchanged && (!IsFrameCacheActiveFor(h) || !HasFrameCacheWorldPositionOverride(h)))
        return;
    m_localPositions[h.index].x = point[0];
    m_localPositions[h.index].y = point[1];
    if (authored)
        RecordLocalPoseWrite(h, true, false);
    else if (IsFrameCacheActiveFor(h)) {
        MarkFrameCacheDirty(h.index, 0x04);
        m_fcDirty[h.index] &= static_cast<uint8_t>(~0x01);
    }
    m_dirty[h.index] = 1;
    if (authored)
        InvalidateSubtree(m_owners[h.index], false);
    else
        InvalidateSubtreeFrom(m_owners[h.index], false, nullptr, nullptr, false);
}

void TransformECSStore::ResolveRectLocalPosition(Handle h, const glm::vec3 &position)
{
    const auto previous = m_localPositions[h.index];
    SetLocalPosition(h, position);
    if (m_localPositions[h.index] != previous) {
        // Materializing a pending physics pose is cache work, not an authored
        // edit. Keep its world override and the authored revision unchanged,
        // but retain publication work even if EndFrame reads the same local.
        m_dirty[h.index] = 1;
        MarkFrameCacheDirty(h.index, 0x04);
        MarkWorldMatrixDirty(h.index);
    }
}

TransformECSStore::Handle TransformECSStore::Allocate(Transform *owner)
{
    uint32_t index;

    if (m_freeListHead != UINT32_MAX) {
        index = m_freeListHead;
        m_freeListHead = m_nextFree[index];
        m_alive[index] = 1;
    } else {
        index = static_cast<uint32_t>(m_generations.size());
        m_localPositions.emplace_back(0.0f, 0.0f, 0.0f);
        m_rectLayouts.emplace_back();
        m_localEulerAngles.emplace_back(0.0f, 0.0f, 0.0f);
        m_localEulerFromRotation.push_back(0);
        m_localRotations.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
        m_cachedWorldEulerAngles.emplace_back(0.0f, 0.0f, 0.0f);
        m_hasCachedWorldEulerAngles.push_back(0);
        m_worldEulerExact.push_back(0);
        m_localScales.emplace_back(1.0f, 1.0f, 1.0f);
        m_dirty.push_back(1);
        m_cachedWorldMatrices.emplace_back(1.0f);
        m_worldMatrixSerials.push_back(1);
        m_worldMatrixDirty.push_back(0);
        m_worldMatrixDirtyListed.push_back(0);
        m_owners.push_back(nullptr);
        m_authoredPoseRevisions.push_back({0, 0});
        m_parentIndex.push_back(UINT32_MAX);
        m_firstChildIndex.push_back(UINT32_MAX);
        m_nextSiblingIndex.push_back(UINT32_MAX);
        m_prevSiblingIndex.push_back(UINT32_MAX);
        m_hierarchyDepth.push_back(0);
        m_generations.push_back(1);
        m_alive.push_back(1);
        m_nextFree.push_back(UINT32_MAX);

        // Keep frame cache arrays in sync with capacity.
        m_fcWorldPositions.emplace_back(0.0f, 0.0f, 0.0f);
        m_fcWorldRotations.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
        m_fcDerivedLocalPositions.emplace_back(0.0f);
        m_fcDerivedLocalRotations.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
        m_fcDerivedLocalValid.push_back(0);
        m_fcRotationValid.push_back(0);
        m_fcDirty.push_back(0);
        m_fcStamp.push_back(0);
    }

    // Reset fields to defaults for recycled slots.
    m_localPositions[index] = glm::vec3(0.0f);
    m_rectLayouts[index].reset();
    m_localEulerAngles[index] = glm::vec3(0.0f);
    m_localEulerFromRotation[index] = 0;
    m_localRotations[index] = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    m_cachedWorldEulerAngles[index] = glm::vec3(0.0f);
    m_hasCachedWorldEulerAngles[index] = 0;
    m_worldEulerExact[index] = 0;
    m_localScales[index] = glm::vec3(1.0f);
    m_dirty[index] = 1;
    m_cachedWorldMatrices[index] = glm::mat4(1.0f);
    if (++m_worldMatrixSerials[index] == 0)
        m_worldMatrixSerials[index] = 1;
    MarkWorldMatrixDirty(index);
    m_fcRotationValid[index] = 0;
    m_fcDerivedLocalValid[index] = 0;
    m_fcDirty[index] = 0;
    m_fcStamp[index] = 0;
    m_owners[index] = owner;
    m_authoredPoseRevisions[index] = {0, 0};
    m_parentIndex[index] = UINT32_MAX;
    m_firstChildIndex[index] = UINT32_MAX;
    m_nextSiblingIndex[index] = UINT32_MAX;
    m_prevSiblingIndex[index] = UINT32_MAX;
    m_hierarchyDepth[index] = 0;

    ++m_aliveCount;
    ++m_structuralVersion;
    return Handle{index, m_generations[index]};
}

void TransformECSStore::Release(Handle handle)
{
    if (!IsValid(handle)) {
        return;
    }
    uint32_t idx = handle.index;
    UnlinkFromParentSlot(idx);
    uint32_t child = m_firstChildIndex[idx];
    m_firstChildIndex[idx] = UINT32_MAX;
    while (child != UINT32_MAX) {
        const uint32_t nextSib = m_nextSiblingIndex[child];
        m_parentIndex[child] = UINT32_MAX;
        m_prevSiblingIndex[child] = UINT32_MAX;
        m_nextSiblingIndex[child] = UINT32_MAX;
        RefreshSubtreeDepths(child);
        child = nextSib;
    }
    m_hierarchyDepth[idx] = 0;
    m_rectLayouts[idx].reset();
    m_owners[idx] = nullptr;
    m_alive[idx] = 0;
    m_fcRotationValid[idx] = 0;
    m_fcDerivedLocalValid[idx] = 0;
    ++m_generations[idx];
    m_nextFree[idx] = m_freeListHead;
    m_freeListHead = idx;
    --m_aliveCount;
    ++m_structuralVersion;
}

bool TransformECSStore::IsValid(Handle handle) const
{
    if (!handle.IsValid() || handle.index >= m_generations.size()) {
        return false;
    }
    return m_alive[handle.index] && m_generations[handle.index] == handle.generation;
}

void TransformECSStore::RebindOwner(Handle handle, Transform *owner)
{
    if (!IsValid(handle)) {
        return;
    }
    if (m_owners[handle.index] != owner) {
        if (auto &layout = m_rectLayouts[handle.index])
            layout->owner.reset();
        m_owners[handle.index] = owner;
        InvalidateWorldMatrixCache(handle.index);
        InvalidateFrameCacheDescendants(owner, true);
        ++m_structuralVersion;
    }
}

void TransformECSStore::NotifyOwnerWorldChanged(Handle handle)
{
    if (IsValid(handle)) {
        InvalidateWorldMatrixCache(handle.index);
        ++m_structuralVersion;
    }
}

void TransformECSStore::Reserve(size_t capacity)
{
    m_localPositions.reserve(capacity);
    m_rectLayouts.reserve(capacity);
    m_localEulerAngles.reserve(capacity);
    m_localEulerFromRotation.reserve(capacity);
    m_localRotations.reserve(capacity);
    m_cachedWorldEulerAngles.reserve(capacity);
    m_hasCachedWorldEulerAngles.reserve(capacity);
    m_worldEulerExact.reserve(capacity);
    m_localScales.reserve(capacity);
    m_dirty.reserve(capacity);
    m_cachedWorldMatrices.reserve(capacity);
    m_worldMatrixSerials.reserve(capacity);
    m_worldMatrixDirty.reserve(capacity);
    m_worldMatrixDirtyListed.reserve(capacity);
    m_worldMatrixDirtyIndices.reserve(capacity);
    m_owners.reserve(capacity);
    m_authoredPoseRevisions.reserve(capacity);
    m_generations.reserve(capacity);
    m_alive.reserve(capacity);
    m_nextFree.reserve(capacity);
    m_fcWorldPositions.reserve(capacity);
    m_fcWorldRotations.reserve(capacity);
    m_fcDerivedLocalPositions.reserve(capacity);
    m_fcDerivedLocalRotations.reserve(capacity);
    m_fcDerivedLocalValid.reserve(capacity);
    m_fcRotationValid.reserve(capacity);
    m_fcDirty.reserve(capacity);
    m_fcStamp.reserve(capacity);
}

glm::vec3 TransformECSStore::GetLocalEulerAngles(Handle h) const
{
    return m_localEulerFromRotation[h.index] ? QuatToEulerYXZ(m_localRotations[h.index]) : m_localEulerAngles[h.index];
}

TransformECSData TransformECSStore::GetSnapshot(Handle h) const
{
    uint32_t i = h.index;
    TransformECSData d;
    d.localPosition = m_localPositions[i];
    d.localEulerAngles = GetLocalEulerAngles(h);
    d.localRotation = m_localRotations[i];
    d.cachedWorldEulerAngles = m_cachedWorldEulerAngles[i];
    d.hasCachedWorldEulerAngles = m_hasCachedWorldEulerAngles[i] != 0;
    d.worldEulerExact = m_worldEulerExact[i] != 0;
    d.localScale = m_localScales[i];
    d.dirty = m_dirty[i] != 0;
    d.cachedWorldMatrix = m_cachedWorldMatrices[i];
    d.worldMatrixDirty = m_worldMatrixDirty[i] != 0;
    d.owner = m_owners[i];
    return d;
}

void TransformECSStore::SetSnapshot(Handle h, const TransformECSData &d)
{
    uint32_t i = h.index;
    SetLocalPosition(h, d.localPosition);
    SetLocalEulerAngles(h, d.localEulerAngles);
    m_localRotations[i] = d.localRotation;
    m_cachedWorldEulerAngles[i] = d.cachedWorldEulerAngles;
    m_hasCachedWorldEulerAngles[i] = d.hasCachedWorldEulerAngles ? 1 : 0;
    m_worldEulerExact[i] = d.worldEulerExact ? 1 : 0;
    m_localScales[i] = d.localScale;
    m_dirty[i] = d.dirty ? 1 : 0;
    m_cachedWorldMatrices[i] = d.cachedWorldMatrix;
    if (++m_worldMatrixSerials[i] == 0)
        m_worldMatrixSerials[i] = 1;
    m_worldMatrixDirty[i] = 0;
    m_fcRotationValid[i] = 0;
    m_fcDerivedLocalValid[i] = 0;
    if (d.worldMatrixDirty)
        MarkWorldMatrixDirty(i);
    m_owners[i] = d.owner;
}

void TransformECSStore::InvalidateSubtree(Transform *root, bool clearWorldEulerExact,
                                          const Transform *skipObserverFor) const
{
    InvalidateSubtreeFrom(root, clearWorldEulerExact, skipObserverFor, skipObserverFor ? nullptr : root,
                          clearWorldEulerExact);
}

void TransformECSStore::InvalidateSubtreeFrom(Transform *root, bool clearWorldEulerExact,
                                              const Transform *skipObserverFor, const Transform *authoredSource,
                                              bool rotationAuthored) const
{
    if (!root) {
        return;
    }

    auto handle = root->GetECSHandle();
    if (!IsValid(handle)) {
        return;
    }

    // Cache invalidation is logically const — it only marks cached data stale.
    auto &self = const_cast<TransformECSStore &>(*this);
    const uint32_t rootSlot = handle.index;
    const bool hasObserver = static_cast<bool>(m_invalidationObserver);

    uint32_t cur = rootSlot;
    while (cur != UINT32_MAX) {
        if (cur < m_alive.size() && m_alive[cur]) {
            self.MarkWorldMatrixDirty(cur);
            if (clearWorldEulerExact &&
                !(m_frameCacheActive && HasFrameCacheWorldRotationOverride({cur, m_generations[cur]}))) {
                self.m_worldEulerExact[cur] = 0;
                self.m_fcRotationValid[cur] = 0;
            }
            if (hasObserver) {
                if (Transform *curOwner = m_owners[cur]; curOwner && curOwner != skipObserverFor) {
                    m_invalidationObserver(curOwner, skipObserverFor, authoredSource, rotationAuthored);
                }
            }
        }
        uint32_t next = (cur < m_firstChildIndex.size()) ? m_firstChildIndex[cur] : UINT32_MAX;
        if (next == UINT32_MAX) {
            uint32_t climb = cur;
            while (climb != rootSlot && climb != UINT32_MAX) {
                const uint32_t sib = m_nextSiblingIndex[climb];
                if (sib != UINT32_MAX) {
                    next = sib;
                    break;
                }
                climb = m_parentIndex[climb];
            }
        }
        cur = next;
    }
}

void TransformECSStore::SyncSceneWorldMatrices(Scene *scene)
{
    PhysicsPoseReadScope maintenance(*this);
    if (!scene) {
        return;
    }

    // Skip redundant syncs during frame cache phase — all world-space
    // reads/writes go through the cache arrays, so recomputing
    // m_cachedWorldMatrices from live SoA is wasted work.
    if (m_frameCacheActive) {
        return;
    }

    // Fast skip when no transform was dirtied since the last sync.
    if (!m_anyWorldMatrixDirty) {
        return;
    }

    static thread_local std::vector<std::pair<uint32_t, uint32_t>> sceneDirtyRanked;
    sceneDirtyRanked.clear();

    size_t retained = 0;
    uint32_t maxDepth = 0;
    for (uint32_t index : m_worldMatrixDirtyIndices) {
        if (index >= m_alive.size() || !m_alive[index] || !m_worldMatrixDirty[index]) {
            if (index < m_worldMatrixDirtyListed.size())
                m_worldMatrixDirtyListed[index] = 0;
            continue;
        }

        Transform *owner = m_owners[index];
        GameObject *gameObject = owner ? owner->GetGameObject() : nullptr;
        if (!gameObject || gameObject->GetScene() != scene) {
            m_worldMatrixDirtyIndices[retained++] = index;
            continue;
        }

        const uint32_t depth = m_hierarchyDepth[index];
        if (depth > maxDepth)
            maxDepth = depth;
        sceneDirtyRanked.emplace_back(depth, index);
        m_worldMatrixDirtyListed[index] = 0;
    }
    m_worldMatrixDirtyIndices.resize(retained);
    m_anyWorldMatrixDirty = !m_worldMatrixDirtyIndices.empty();

    if (sceneDirtyRanked.size() > 1 && maxDepth > 0) {
        if (maxDepth < 64u) {
            std::array<uint32_t, 65> counts{};
            for (const auto &[depth, _] : sceneDirtyRanked)
                ++counts[depth + 1u];
            for (uint32_t d = 1; d <= maxDepth + 1u; ++d)
                counts[d] += counts[d - 1u];
            static thread_local std::vector<uint32_t> orderedIndices;
            orderedIndices.resize(sceneDirtyRanked.size());
            for (const auto &[depth, idx] : sceneDirtyRanked)
                orderedIndices[counts[depth]++] = idx;
            for (uint32_t idx : orderedIndices) {
                if (idx < m_alive.size() && m_alive[idx] && m_worldMatrixDirty[idx] && m_owners[idx])
                    (void)m_owners[idx]->GetWorldMatrix();
            }
            return;
        }
        std::sort(sceneDirtyRanked.begin(), sceneDirtyRanked.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    }

    for (const auto &[_, idx] : sceneDirtyRanked) {
        if (idx < m_alive.size() && m_alive[idx] && m_worldMatrixDirty[idx] && m_owners[idx])
            (void)m_owners[idx]->GetWorldMatrix();
    }
}

bool TransformECSStore::IsFrameCacheActiveFor(Handle h) const
{
    return m_frameCacheActive && IsValid(h);
}

void TransformECSStore::SyncAllWorldMatrices()
{
    PhysicsPoseReadScope maintenance(*this);
    if (m_frameCacheActive || !m_anyWorldMatrixDirty) {
        return;
    }

    for (uint32_t index : m_worldMatrixDirtyIndices) {
        if (index >= m_alive.size() || !m_alive[index] || !m_worldMatrixDirty[index]) {
            if (index < m_worldMatrixDirtyListed.size())
                m_worldMatrixDirtyListed[index] = 0;
            continue;
        }

        Transform *owner = m_owners[index];
        if (owner)
            (void)owner->GetWorldMatrix();
        m_worldMatrixDirtyListed[index] = 0;
    }
    m_worldMatrixDirtyIndices.clear();
    m_anyWorldMatrixDirty = false;
}

// ── batch gather/scatter ─────────────────────────────────────────────

void TransformECSStore::GatherLocalPositions(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        const auto v = transforms[i]->GetLocalPosition();
        out[i * 3 + 0] = v.x;
        out[i * 3 + 1] = v.y;
        out[i * 3 + 2] = v.z;
    }
}

void TransformECSStore::ScatterLocalPositions(Transform *const *transforms, const float *in, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        auto h = transforms[i]->GetECSHandle();
        uint32_t idx = h.index;
        SetLocalPosition(h, glm::vec3(in[i * 3], in[i * 3 + 1], in[i * 3 + 2]));
        RecordLocalPoseWrite(h, true, false);
        m_dirty[idx] = 1;
        MarkWorldMatrixDirty(idx);
    }
    m_anyWorldMatrixDirty = true;
    for (size_t i = 0; i < count; ++i) {
        InvalidateSubtree(transforms[i], false);
    }
    if (count > 0)
        ++m_globalTransformSerial;
}

void TransformECSStore::ApplySkeletonLocalPoses(Transform *const *bones, const glm::vec3 *positions,
                                                const glm::quat *rotations, const glm::vec3 *scales, size_t count)
{
    static thread_local std::vector<std::pair<Transform *, bool>> changedBones;
    changedBones.clear();
    if (changedBones.capacity() < count)
        changedBones.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        Transform *bone = bones[i];
        if (!bone)
            continue;
        const Handle h = bone->GetECSHandle();
        const uint32_t slot = h.index;
        const glm::vec3 &pos = positions[i];
        const glm::quat &rot = rotations[i];
        const glm::vec3 &scl = scales[i];

        const bool posFinite = std::isfinite(pos.x) && std::isfinite(pos.y) && std::isfinite(pos.z);
        const bool posChanged = posFinite && ((m_frameCacheActive && HasFrameCacheWorldPositionOverride(h)) ||
                                              m_localPositions[slot] != pos);
        const auto normArr = rotation::NormalizeTransform(rot.x, rot.y, rot.z, rot.w);
        const glm::quat normRot(normArr[3], normArr[0], normArr[1], normArr[2]);
        const bool rotChanged =
            (m_frameCacheActive && HasFrameCacheWorldRotationOverride(h)) || m_localRotations[slot] != normRot;
        const bool scaleChanged = m_localScales[slot] != scl;

        if (!posChanged && !rotChanged && !scaleChanged)
            continue;

        if (posChanged)
            SetLocalPosition(h, pos);
        if (rotChanged) {
            m_localRotations[slot] = normRot;
            m_localEulerFromRotation[slot] = 1;
            m_hasCachedWorldEulerAngles[slot] = 0;
        }
        if (scaleChanged) {
            m_localScales[slot] = scl;
            if (m_frameCacheActive)
                MarkFrameCacheDirty(slot, 0x48);
        }
        if (posChanged || rotChanged)
            RecordLocalPoseWrite(h, posChanged, rotChanged);
        m_dirty[slot] = 1;
        MarkWorldMatrixDirty(slot);
        changedBones.emplace_back(bone, rotChanged);
    }

    if (changedBones.empty())
        return;

    m_anyWorldMatrixDirty = true;
    ++m_globalTransformSerial;
    if (changedBones.size() == 1) {
        const auto &[bone, rotChanged] = changedBones.front();
        InvalidateSubtreeFrom(bone, rotChanged, nullptr, bone, rotChanged);
        return;
    }

    static thread_local std::vector<uint8_t> localChangeMask;
    static thread_local std::vector<uint8_t> propagatedMask;
    static thread_local std::vector<uint32_t> changedSlots;
    if (localChangeMask.size() < m_alive.size())
        localChangeMask.resize(m_alive.size(), 0);
    if (propagatedMask.size() < m_alive.size())
        propagatedMask.resize(m_alive.size(), 0);
    changedSlots.clear();
    changedSlots.reserve(changedBones.size());

    for (const auto &[bone, rotChanged] : changedBones) {
        const uint32_t slot = bone->GetECSHandle().index;
        if (localChangeMask[slot] == 0)
            changedSlots.push_back(slot);
        localChangeMask[slot] |= rotChanged ? uint8_t{3} : uint8_t{1};
    }

    const bool hasObserver = static_cast<bool>(m_invalidationObserver);
    for (uint32_t rootSlot : changedSlots) {
        bool hasChangedAncestor = false;
        for (uint32_t p = m_parentIndex[rootSlot]; p != UINT32_MAX; p = m_parentIndex[p]) {
            if (p < localChangeMask.size() && localChangeMask[p] != 0) {
                hasChangedAncestor = true;
                break;
            }
        }
        if (hasChangedAncestor)
            continue;

        Transform *rootOwner = m_owners[rootSlot];
        uint32_t cur = rootSlot;
        while (cur != UINT32_MAX) {
            const uint8_t ancMask = (cur == rootSlot) ? uint8_t{0} : propagatedMask[m_parentIndex[cur]];
            const uint8_t selfMask = cur < localChangeMask.size() ? localChangeMask[cur] : uint8_t{0};
            const uint8_t combinedMask = static_cast<uint8_t>(ancMask | selfMask);
            propagatedMask[cur] = combinedMask;

            if (cur < m_alive.size() && m_alive[cur]) {
                MarkWorldMatrixDirty(cur);
                if ((combinedMask & 2u) != 0u &&
                    !(m_frameCacheActive && HasFrameCacheWorldRotationOverride({cur, m_generations[cur]}))) {
                    m_worldEulerExact[cur] = 0;
                    m_fcRotationValid[cur] = 0;
                }
                if (hasObserver) {
                    if (Transform *curOwner = m_owners[cur]) {
                        if (ancMask != 0u && rootOwner)
                            m_invalidationObserver(curOwner, nullptr, rootOwner, (ancMask & 2u) != 0u);
                        else
                            m_invalidationObserver(curOwner, nullptr, curOwner, (selfMask & 2u) != 0u);
                    }
                }
            }

            uint32_t next = (cur < m_firstChildIndex.size()) ? m_firstChildIndex[cur] : UINT32_MAX;
            if (next == UINT32_MAX) {
                uint32_t climb = cur;
                while (climb != rootSlot && climb != UINT32_MAX) {
                    const uint32_t sib = m_nextSiblingIndex[climb];
                    if (sib != UINT32_MAX) {
                        next = sib;
                        break;
                    }
                    climb = m_parentIndex[climb];
                }
            }
            cur = next;
        }
    }

    for (uint32_t slot : changedSlots)
        localChangeMask[slot] = 0;
}

void TransformECSStore::GatherLocalScales(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        uint32_t idx = transforms[i]->GetECSHandle().index;
        const auto &v = m_localScales[idx];
        out[i * 3 + 0] = v.x;
        out[i * 3 + 1] = v.y;
        out[i * 3 + 2] = v.z;
    }
}

void TransformECSStore::ScatterLocalScales(Transform *const *transforms, const float *in, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        auto h = transforms[i]->GetECSHandle();
        uint32_t idx = h.index;
        m_localScales[idx] = glm::vec3(in[i * 3], in[i * 3 + 1], in[i * 3 + 2]);
        if (m_frameCacheActive)
            MarkFrameCacheDirty(idx, 0x48);
        m_dirty[idx] = 1;
        MarkWorldMatrixDirty(idx);
    }
    m_anyWorldMatrixDirty = true;
    for (size_t i = 0; i < count; ++i) {
        InvalidateSubtree(transforms[i], false);
    }
    if (count > 0)
        ++m_globalTransformSerial;
}

void TransformECSStore::GatherLocalRotations(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        const auto q = transforms[i]->GetLocalRotation();
        out[i * 4 + 0] = q.x;
        out[i * 4 + 1] = q.y;
        out[i * 4 + 2] = q.z;
        out[i * 4 + 3] = q.w;
    }
}

void TransformECSStore::ScatterLocalRotations(Transform *const *transforms, const float *in, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        auto h = transforms[i]->GetECSHandle();
        uint32_t idx = h.index;
        glm::quat q(in[i * 4 + 3], in[i * 4], in[i * 4 + 1], in[i * 4 + 2]); // glm: (w,x,y,z)
        m_localRotations[idx] = q;
        m_localEulerFromRotation[idx] = 1;
        RecordLocalPoseWrite(h, false, true);
        m_hasCachedWorldEulerAngles[idx] = 0;
        m_fcRotationValid[idx] = 0;
        m_dirty[idx] = 1;
        MarkWorldMatrixDirty(idx);
    }
    m_anyWorldMatrixDirty = true;
    for (size_t i = 0; i < count; ++i) {
        InvalidateSubtree(transforms[i], true);
    }
    if (count > 0)
        ++m_globalTransformSerial;
}

void TransformECSStore::GatherLocalEulerAngles(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        const auto v = transforms[i]->GetLocalEulerAngles();
        out[i * 3 + 0] = v.x;
        out[i * 3 + 1] = v.y;
        out[i * 3 + 2] = v.z;
    }
}

void TransformECSStore::ScatterLocalEulerAngles(Transform *const *transforms, const float *in, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        auto h = transforms[i]->GetECSHandle();
        uint32_t idx = h.index;
        glm::vec3 euler(in[i * 3], in[i * 3 + 1], in[i * 3 + 2]);
        m_localEulerAngles[idx] = euler;
        m_localEulerFromRotation[idx] = 0;
        m_localRotations[idx] = EulerYXZToQuat(euler);
        RecordLocalPoseWrite(h, false, true);
        m_hasCachedWorldEulerAngles[idx] = 0;
        m_fcRotationValid[idx] = 0;
        m_dirty[idx] = 1;
        MarkWorldMatrixDirty(idx);
    }
    m_anyWorldMatrixDirty = true;
    for (size_t i = 0; i < count; ++i) {
        InvalidateSubtree(transforms[i], true);
    }
    // A batch is one externally visible mutation even when every row was
    // already dirty. Consumers use this serial as a commit notification, not
    // as a count of clean-to-dirty transitions.
    if (count > 0)
        ++m_globalTransformSerial;
}

void TransformECSStore::GatherWorldPositions(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        glm::vec3 wp = transforms[i]->GetWorldPosition();
        out[i * 3 + 0] = wp.x;
        out[i * 3 + 1] = wp.y;
        out[i * 3 + 2] = wp.z;
    }
}

void TransformECSStore::ScatterWorldPositions(Transform *const *transforms, const float *in, size_t count)
{
    bool requiresMatrixSync = false;
    const auto write = [&](size_t i) {
        Transform *t = transforms[i];
        Transform *parent = t->GetParent();
        glm::vec3 wp(in[i * 3], in[i * 3 + 1], in[i * 3 + 2]);
        uint32_t idx = t->GetECSHandle().index;

        if (m_rectLayouts[idx]) {
            t->SetWorldPosition(wp);
            requiresMatrixSync = true;
            return;
        }

        if (m_frameCacheActive) {
            SetCachedAuthoredWorldPosition(idx, wp);
            return;
        }

        GameObject *gameObject = t->GetGameObject();
        ++m_authoredPoseRevisions[idx][0];
        const bool hasChildren = gameObject && gameObject->GetChildCount() > 0;
        if (!parent && !hasChildren) {
            m_localPositions[idx] = wp;
            m_cachedWorldMatrices[idx][3] = glm::vec4(wp, 1.0f);
            if (++m_worldMatrixSerials[idx] == 0)
                m_worldMatrixSerials[idx] = 1;
            m_worldMatrixDirty[idx] = 0;
            if (m_invalidationObserver)
                m_invalidationObserver(t, nullptr, t, false);
        } else {
            if (!parent) {
                m_localPositions[idx] = wp;
            } else {
                m_localPositions[idx] = parent->InverseTransformPoint(wp);
            }
            MarkWorldMatrixDirty(idx);
            requiresMatrixSync = true;
            InvalidateSubtree(t, false);
        }
        m_dirty[idx] = 1;
    };
    // A batch establishes its parents before converting child world targets
    // to local poses. Ordinary setters retain their call-time parent semantics.
    ApplyWorldBatchInHierarchyOrder(transforms, count, write);
    if (requiresMatrixSync)
        m_anyWorldMatrixDirty = true;
    if (count > 0 && !m_frameCacheActive)
        ++m_globalTransformSerial;
}

void TransformECSStore::GatherWorldEulerAngles(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        glm::vec3 we = transforms[i]->GetWorldEulerAngles();
        out[i * 3 + 0] = we.x;
        out[i * 3 + 1] = we.y;
        out[i * 3 + 2] = we.z;
    }
}

void TransformECSStore::ScatterWorldEulerAngles(Transform *const *transforms, const float *in, size_t count)
{
    const auto write = [&](size_t i) {
        transforms[i]->SetWorldEulerAngles(glm::vec3(in[i * 3], in[i * 3 + 1], in[i * 3 + 2]));
    };
    ApplyWorldBatchInHierarchyOrder(transforms, count, write);
}

void TransformECSStore::GatherWorldRotations(Transform *const *transforms, float *out, size_t count) const
{
    for (size_t i = 0; i < count; ++i) {
        glm::quat wr = transforms[i]->GetWorldRotation();
        out[i * 4 + 0] = wr.x;
        out[i * 4 + 1] = wr.y;
        out[i * 4 + 2] = wr.z;
        out[i * 4 + 3] = wr.w;
    }
}

void TransformECSStore::ScatterWorldRotations(Transform *const *transforms, const float *in, size_t count)
{
    const auto write = [&](size_t i) {
        transforms[i]->SetWorldRotation(glm::quat(in[i * 4 + 3], in[i * 4], in[i * 4 + 1], in[i * 4 + 2]));
    };
    ApplyWorldBatchInHierarchyOrder(transforms, count, write);
}

// ── Frame Cache ──────────────────────────────────────────────────────

void TransformECSStore::BeginFrameCache()
{
    // Snapshot one coherent World. Scene activation is not a Transform
    // execution boundary, so every alive slot uses the same cache semantics.
    SyncAllWorldMatrices();

    const size_t cap = m_generations.size();

    // Resize cache arrays to match current capacity.
    if (m_fcWorldPositions.size() < cap) {
        m_fcWorldPositions.resize(cap);
        m_fcWorldRotations.resize(cap);
        m_fcDerivedLocalPositions.resize(cap);
        m_fcDerivedLocalRotations.resize(cap);
        m_fcDerivedLocalValid.resize(cap, 0);
        m_fcRotationValid.resize(cap, 0);
        m_fcDirty.resize(cap, 0);
        m_fcStamp.resize(cap, 0);
    }

    ++m_frameCacheSerial;
    if (m_frameCacheSerial == 0) {
        std::fill(m_fcStamp.begin(), m_fcStamp.end(), 0);
        m_frameCacheSerial = 1;
    }
    m_fcDirtyIndices.clear();
    m_fcPublishedPhysicsPose = false;
    m_fcHasPendingAuthoredPoseWrites = false;

    m_frameCacheActive = true;
}

bool TransformECSStore::EndFrameCache()
{
    if (!m_frameCacheActive) {
        return false;
    }
    if (m_fcDirtyIndices.empty()) {
        m_frameCacheActive = false;
        m_fcHasPendingAuthoredPoseWrites = false;
        return false;
    }
    PhysicsPoseReadScope maintenance(*this);

    m_frameCacheActive = false;
    m_fcHasPendingAuthoredPoseWrites = false;
    bool requiresFullSync = false;

    // Ancestor publication invalidates descendant Euler caches. Preserve
    // explicit world Euler writes before that invalidation, then restore only
    // their final representations after every parent/local pose is committed.
    m_fcExactEulerCommits.clear();
    for (const uint32_t i : m_fcDirtyIndices) {
        if (i < m_alive.size() && m_alive[i] && (m_fcDirty[i] & 0x02) != 0 && m_worldEulerExact[i])
            m_fcExactEulerCommits.emplace_back(Handle{i, m_generations[i]}, m_cachedWorldEulerAngles[i]);
    }

    const auto commitSlot = [&](uint32_t i, Transform *parent) {
        const uint8_t d = m_fcDirty[i];
        m_fcDirty[i] = 0;
        m_fcDerivedLocalValid[i] = 0;
        if (d == 0 || i >= m_alive.size() || !m_alive[i]) {
            return;
        }

        Transform *owner = m_owners[i];
        if (!owner) {
            return;
        }

        GameObject *go = owner->GetGameObject();
        const bool hasChildren = (go && go->GetChildCount() > 0);

        // Fixed may already have synchronized this subtree. Publishing the same
        // source again would rebuild every compound collider on the next tick.
        const bool notifyOwner = (d & (kAuthoredPosePending | kAuthoredPoseConsumed)) != 0;
        const auto *authoredSource = (d & kAuthoredPosePending) ? owner : nullptr;
        bool changed = (d & 0x3C) != 0;

        const bool leafNonRect = !parent && !hasChildren && !m_rectLayouts[i];
        bool physicsPoseChanged = false;

        // Physics world position dirty -> resolve against the committed parent.
        if (d & 0x01) {
            const glm::vec3 local =
                parent ? parent->InverseTransformPoint(m_fcWorldPositions[i]) : m_fcWorldPositions[i];
            if (m_localPositions[i] != local) {
                if (leafNonRect)
                    m_localPositions[i] = local;
                else
                    SetLocalPosition({i, m_generations[i]}, local);
                m_dirty[i] = 1;
                if (!leafNonRect)
                    MarkWorldMatrixDirty(i);
                changed = true;
                physicsPoseChanged = true;
            }
        }

        // World rotation dirty -> compute local rotation from inverse parent.
        if (d & 0x02) {
            const glm::quat local = parent ? owner->WorldRotationToLocal(m_fcWorldRotations[i]) : m_fcWorldRotations[i];
            if (m_localRotations[i] != local) {
                m_localRotations[i] = local;
                m_localEulerFromRotation[i] = 1;
                m_hasCachedWorldEulerAngles[i] = 0;
                m_fcRotationValid[i] = 1;
                m_dirty[i] = 1;
                if (!leafNonRect)
                    MarkWorldMatrixDirty(i);
                changed = true;
                physicsPoseChanged = true;
            }
        }
        if (physicsPoseChanged)
            m_fcPublishedPhysicsPose = true;

        // Compare after parent publication: an unchanged world target may
        // still need a new local pose when its parent moved this frame.
        if (!changed) {
            if (notifyOwner && m_invalidationObserver)
                m_invalidationObserver(owner, nullptr, authoredSource, (d & 0x30) != 0);
            return;
        }

        // Local property dirty bits (2-5) already wrote to live SoA in SetCachedLocal*.
        // Just ensure subtree invalidation.
        if (d & 0x3C) { // bits 2-5
            m_dirty[i] = 1;
            if (!leafNonRect)
                MarkWorldMatrixDirty(i);
        }

        const bool positionOnlyDirty = ((d & ~static_cast<uint8_t>(0x45)) == 0);
        if (leafNonRect) {
            // This path commits the matrix directly, so it also publishes the revision.
            ++m_globalTransformSerial;
            if (positionOnlyDirty && !m_worldMatrixDirty[i]) {
                m_cachedWorldMatrices[i][3] = glm::vec4(m_localPositions[i], 1.0f);
            } else {
                const glm::mat3 r = glm::mat3_cast(m_localRotations[i]);
                const glm::vec3 &s = m_localScales[i];
                m_cachedWorldMatrices[i] = glm::mat4(glm::vec4(r[0] * s.x, 0.0f), glm::vec4(r[1] * s.y, 0.0f),
                                                     glm::vec4(r[2] * s.z, 0.0f), glm::vec4(m_localPositions[i], 1.0f));
                m_worldMatrixDirty[i] = 0;
            }
            if (++m_worldMatrixSerials[i] == 0)
                m_worldMatrixSerials[i] = 1;
            if (notifyOwner && m_invalidationObserver)
                m_invalidationObserver(owner, nullptr, authoredSource, (d & 0x30) != 0);
            return;
        }
        if (positionOnlyDirty && !parent && !hasChildren) {
            m_cachedWorldMatrices[i][3] = glm::vec4(m_localPositions[i], 1.0f);
            if (++m_worldMatrixSerials[i] == 0)
                m_worldMatrixSerials[i] = 1;
            m_worldMatrixDirty[i] = 0;
            if (notifyOwner && m_invalidationObserver)
                m_invalidationObserver(owner, nullptr, authoredSource, (d & 0x30) != 0);
            return;
        }

        requiresFullSync = true;

        // Invalidate subtrees for any dirty slot.
        if (hasChildren) {
            const bool physicsCommit = !notifyOwner && (d & 0x03) != 0;
            InvalidateSubtreeFrom(owner, (d & 0x02) != 0, physicsCommit ? owner : nullptr, authoredSource,
                                  (d & 0x30) != 0);
        } else if (notifyOwner && m_invalidationObserver) {
            m_invalidationObserver(owner, nullptr, authoredSource, (d & 0x30) != 0);
        }
    };

    // A physics world-space target must be converted against the committed parent,
    // including dirty ancestors above unchanged intermediary transforms.
    // Body allocation / write order is not hierarchy order. Keep independent
    // roots on the existing linear fast path; sort only nested dirty entries.
    m_fcChildCommits.clear();
    bool canParallelizeRoots =
        m_fcDirtyIndices.size() >= 1024 && JobSystem::IsAvailable() && !JobSystem::Get().IsInline();
    if (canParallelizeRoots) {
        for (const uint32_t i : m_fcDirtyIndices) {
            if (i >= m_alive.size() || !m_alive[i] || !m_owners[i])
                continue;
            if ((m_fcDirty[i] & ~static_cast<uint8_t>(0x03)) != 0 || m_parentIndex[i] != UINT32_MAX ||
                m_rectLayouts[i] != nullptr || m_firstChildIndex[i] != UINT32_MAX) {
                canParallelizeRoots = false;
                break;
            }
        }
    }
    if (canParallelizeRoots) {
        std::atomic<uint64_t> serialBump{0};
        const uint32_t dirtyCount = static_cast<uint32_t>(m_fcDirtyIndices.size());
        JobSystem::Get().ParallelForChunks(
            dirtyCount, 512u,
            [&](uint32_t begin, uint32_t end) {
                uint64_t localBump = 0;
                for (uint32_t idx = begin; idx < end; ++idx) {
                    const uint32_t i = m_fcDirtyIndices[idx];
                    if (i >= m_alive.size() || !m_alive[i] || !m_owners[i])
                        continue;
                    const uint8_t d = m_fcDirty[i];
                    m_fcDirty[i] = 0;
                    m_fcDerivedLocalValid[i] = 0;
                    if (d == 0)
                        continue;
                    bool changed = false;
                    if ((d & 0x01) != 0 && m_localPositions[i] != m_fcWorldPositions[i]) {
                        m_localPositions[i] = m_fcWorldPositions[i];
                        m_dirty[i] = 1;
                        changed = true;
                    }
                    if ((d & 0x02) != 0 && m_localRotations[i] != m_fcWorldRotations[i]) {
                        m_localRotations[i] = m_fcWorldRotations[i];
                        m_localEulerFromRotation[i] = 1;
                        m_hasCachedWorldEulerAngles[i] = 0;
                        m_fcRotationValid[i] = 1;
                        m_dirty[i] = 1;
                        changed = true;
                    }
                    if (!changed)
                        continue;
                    ++localBump;
                    const bool positionOnly = ((d & ~static_cast<uint8_t>(0x01)) == 0);
                    if (positionOnly && !m_worldMatrixDirty[i]) {
                        m_cachedWorldMatrices[i][3] = glm::vec4(m_localPositions[i], 1.0f);
                    } else {
                        const glm::mat3 r = glm::mat3_cast(m_localRotations[i]);
                        const glm::vec3 &s = m_localScales[i];
                        m_cachedWorldMatrices[i] =
                            glm::mat4(glm::vec4(r[0] * s.x, 0.0f), glm::vec4(r[1] * s.y, 0.0f),
                                      glm::vec4(r[2] * s.z, 0.0f), glm::vec4(m_localPositions[i], 1.0f));
                        m_worldMatrixDirty[i] = 0;
                    }
                    if (++m_worldMatrixSerials[i] == 0)
                        m_worldMatrixSerials[i] = 1;
                }
                if (localBump != 0)
                    serialBump.fetch_add(localBump, std::memory_order_relaxed);
            },
            JobDomain::Physics, JobPriority::High);
        const uint64_t totalBump = serialBump.load(std::memory_order_relaxed);
        if (totalBump != 0) {
            m_globalTransformSerial += totalBump;
            m_fcPublishedPhysicsPose = true;
        }
    } else {
        for (const uint32_t i : m_fcDirtyIndices) {
            if (i >= m_alive.size() || !m_alive[i] || !m_owners[i])
                continue;
            const uint32_t parentSlot = m_parentIndex[i];
            if (parentSlot == UINT32_MAX) {
                commitSlot(i, nullptr);
            } else {
                m_fcChildCommits.emplace_back(uint32_t{m_hierarchyDepth[i]}, i);
            }
        }
        std::sort(m_fcChildCommits.begin(), m_fcChildCommits.end());
        for (const auto &[depth, i] : m_fcChildCommits) {
            (void)depth;
            const uint32_t pSlot = m_parentIndex[i];
            Transform *parentTf = (pSlot != UINT32_MAX && pSlot < m_owners.size()) ? m_owners[pSlot] : nullptr;
            commitSlot(i, parentTf);
        }
    }

    for (const auto &[handle, euler] : m_fcExactEulerCommits) {
        if (IsValid(handle)) {
            m_cachedWorldEulerAngles[handle.index] = euler;
            m_hasCachedWorldEulerAngles[handle.index] = 1;
            m_worldEulerExact[handle.index] = 1;
            const Transform *owner = m_owners[handle.index];
            if (owner && !owner->GetParent())
                SetLocalEulerAngles(handle, euler);
        }
    }
    m_fcExactEulerCommits.clear();

    m_fcDirtyIndices.clear();

    // Pre-sync world matrices now so CollectRenderables hits clean
    // caches (avoids 14,400 lazy recomputes with poor cache locality).
    if (requiresFullSync) {
        m_anyWorldMatrixDirty = true; // dirty from the loop above
        SyncAllWorldMatrices();
    }
    const bool publishedPhysicsPose = m_fcPublishedPhysicsPose;
    m_fcPublishedPhysicsPose = false;
    return publishedPhysicsPose;
}

void TransformECSStore::EnsureFrameCacheSlot(uint32_t slotIndex, bool replacingWorldPose)
{
    if (slotIndex >= m_fcStamp.size() || m_fcStamp[slotIndex] == m_frameCacheSerial)
        return;

    m_fcDerivedLocalValid[slotIndex] = 0;
    if (!replacingWorldPose) {
        const glm::mat4 &world = m_cachedWorldMatrices[slotIndex];
        m_fcWorldPositions[slotIndex] = glm::vec3(world[3]);
        if (!m_fcRotationValid[slotIndex]) {
            m_fcWorldRotations[slotIndex] = RotationFromAffine(world);
            m_fcRotationValid[slotIndex] = 1;
        }
    }
    m_fcStamp[slotIndex] = m_frameCacheSerial;
}

glm::vec3 TransformECSStore::GetFrameDerivedLocalPosition(uint32_t slotIndex)
{
    EnsureFrameCacheSlot(slotIndex);
    if ((m_fcDerivedLocalValid[slotIndex] & 0x01) != 0)
        return m_fcDerivedLocalPositions[slotIndex];

    const glm::vec3 world = m_fcWorldPositions[slotIndex];
    const Transform *parent = m_owners[slotIndex]->GetParentTransformSafe();
    glm::vec3 local = parent ? parent->InverseTransformPoint(world) : world;
    if (m_rectLayouts[slotIndex]) {
        ResolveRectLocalPosition({slotIndex, m_generations[slotIndex]}, local);
        local = m_localPositions[slotIndex];
    }
    // Parent resolution and Rect layout may invalidate this slot. Publish the
    // derived value only after that existing work has finished.
    m_fcDerivedLocalPositions[slotIndex] = local;
    m_fcDerivedLocalValid[slotIndex] |= 0x01;
    return local;
}

glm::quat TransformECSStore::GetFrameDerivedLocalRotation(uint32_t slotIndex)
{
    EnsureFrameCacheSlot(slotIndex);
    if ((m_fcDerivedLocalValid[slotIndex] & 0x02) != 0)
        return m_fcDerivedLocalRotations[slotIndex];

    // Retain root-down conjugation and per-level stored multiplication. A
    // collapsed parent quaternion or inverse matrix would change semantics.
    const glm::quat world = m_fcWorldRotations[slotIndex];
    const glm::quat local = m_owners[slotIndex]->WorldRotationToLocal(world);
    m_fcDerivedLocalRotations[slotIndex] = local;
    m_fcDerivedLocalValid[slotIndex] |= 0x02;
    return local;
}

void TransformECSStore::MarkFrameCacheDirty(uint32_t slotIndex, uint8_t bits)
{
    if (m_fcDirty[slotIndex] == 0)
        m_fcDirtyIndices.push_back(slotIndex);
    m_fcDirty[slotIndex] |= bits;
    if ((bits & kAuthoredPosePending) != 0)
        m_fcHasPendingAuthoredPoseWrites = true;
}

void TransformECSStore::InvalidateWorldMatrixCache(uint32_t slotIndex)
{
    if (slotIndex >= m_worldMatrixDirty.size())
        return;
    // A pinned world channel still needs a new local value after any parent
    // pose/scale/reparent change. Clear even if its matrix was already dirty.
    m_fcDerivedLocalValid[slotIndex] = 0;
    if (m_worldMatrixDirty[slotIndex] == 0)
        m_worldMatrixDirty[slotIndex] = kWorldMatrixStagedDirty;
    if (!m_worldMatrixDirtyListed[slotIndex]) {
        m_worldMatrixDirtyListed[slotIndex] = 1;
        m_worldMatrixDirtyIndices.push_back(slotIndex);
    }
    m_anyWorldMatrixDirty = true;
}

void TransformECSStore::MarkWorldMatrixDirty(uint32_t slotIndex)
{
    if (slotIndex >= m_worldMatrixDirty.size())
        return;
    if (m_frameCacheActive) {
        InvalidateWorldMatrixCache(slotIndex);
        return;
    }
    const bool newlyPublished = m_worldMatrixDirty[slotIndex] != kWorldMatrixPublishedDirty;
    InvalidateWorldMatrixCache(slotIndex);
    m_worldMatrixDirty[slotIndex] = kWorldMatrixPublishedDirty;
    // Staged invalidation affects live matrix reads without publishing a
    // committed change. The first real write must publish even when a staged
    // ancestor already invalidated this slot and no intervening read occurred.
    if (newlyPublished)
        ++m_globalTransformSerial;
}

void TransformECSStore::ConsumeAuthoredPoseWrites(void (*visitor)(Transform *, bool))
{
    if (!m_frameCacheActive || !m_fcHasPendingAuthoredPoseWrites)
        return;
    m_fcHasPendingAuthoredPoseWrites = false;
    // The sparse list is frame-local and allocation resets the flags. Local
    // setters need not populate the lazy world-pose cache (m_fcStamp).
    for (const uint32_t index : m_fcDirtyIndices) {
        if (m_alive[index] && m_owners[index] && (m_fcDirty[index] & kAuthoredPosePending) != 0) {
            visitor(m_owners[index], (m_fcDirty[index] & 0x30) != 0);
            // Another write in this frame sets the pending bit again.
            m_fcDirty[index] = static_cast<uint8_t>((m_fcDirty[index] & ~kAuthoredPosePending) | kAuthoredPoseConsumed);
        }
    }
}

void TransformECSStore::RecordLocalPoseWrite(Handle h, bool position, bool rotation)
{
    m_authoredPoseRevisions[h.index][0] += position;
    m_authoredPoseRevisions[h.index][1] += rotation;
    if (!IsFrameCacheActiveFor(h))
        return;
    // Keep the slot on the sparse commit list, including when both world bits
    // are removed. The local SoA values are already authoritative.
    MarkFrameCacheDirty(h.index, static_cast<uint8_t>(0x40 | (position ? 0x04 : 0) | (rotation ? 0x10 : 0)));
    m_fcDirty[h.index] &= static_cast<uint8_t>(~((position ? 0x01 : 0) | (rotation ? 0x02 : 0)));
}

void TransformECSStore::SetCachedAuthoredWorldPosition(uint32_t slotIndex, const glm::vec3 &v)
{
    if (m_rectLayouts[slotIndex]) {
        m_owners[slotIndex]->SetWorldPosition(v);
        return;
    }
    // Authoring resolves against the parent at the call, just like the ordinary
    // uncached setter. Only physics publication retains a world-space override.
    auto *parent = m_owners[slotIndex]->GetParentTransformSafe();
    const glm::vec3 local = parent ? parent->InverseTransformPoint(v) : v;
    const bool changed = m_localPositions[slotIndex] != local;
    const bool hadWorldOverride = (m_fcDirty[slotIndex] & 0x01) != 0;
    ++m_authoredPoseRevisions[slotIndex][0];
    EnsureFrameCacheSlot(slotIndex);
    SetLocalPosition({slotIndex, m_generations[slotIndex]}, local);
    MarkFrameCacheDirty(slotIndex, static_cast<uint8_t>(0x40 | (changed || hadWorldOverride ? 0x04 : 0)));
    m_fcDirty[slotIndex] &= static_cast<uint8_t>(~0x01);
    if (changed || hadWorldOverride) {
        m_dirty[slotIndex] = 1;
        MarkWorldMatrixDirty(slotIndex);
    }
    InvalidateFrameCacheDescendants(m_owners[slotIndex], false);
}

void TransformECSStore::SetCachedWorldPoseFromPhysics(uint32_t slotIndex, const glm::vec3 &position,
                                                      const glm::quat &rotation, bool applyRotation)
{
    EnsureFrameCacheSlot(slotIndex, applyRotation);
    m_fcPublishedPhysicsPose = true;
    m_fcWorldPositions[slotIndex] = position;
    MarkFrameCacheDirty(slotIndex, 0x01);
    if (applyRotation) {
        m_fcWorldRotations[slotIndex] = rotation;
        m_fcRotationValid[slotIndex] = 1;
        m_worldEulerExact[slotIndex] = 0;
        MarkFrameCacheDirty(slotIndex, 0x02);
    }
    // Once GetWorldMatrix can reuse override matrices, every replacement
    // must invalidate the source slot as well as dependent descendants.
    InvalidateWorldMatrixCache(slotIndex);
    InvalidateFrameCacheDescendantsBySlot(slotIndex, applyRotation);
}

void TransformECSStore::InvalidateFrameCacheDescendantsBySlot(uint32_t rootSlot, bool rotation)
{
    if (rootSlot >= m_firstChildIndex.size())
        return;
    uint32_t cur = m_firstChildIndex[rootSlot];
    while (cur != UINT32_MAX) {
        if (cur < m_alive.size() && m_alive[cur]) {
            InvalidateWorldMatrixCache(cur);
            if (rotation && !HasFrameCacheWorldRotationOverride({cur, m_generations[cur]})) {
                m_worldEulerExact[cur] = 0;
                m_fcRotationValid[cur] = 0;
            }
        }
        uint32_t next = m_firstChildIndex[cur];
        if (next == UINT32_MAX) {
            uint32_t climb = cur;
            while (climb != rootSlot && climb != UINT32_MAX) {
                const uint32_t sib = m_nextSiblingIndex[climb];
                if (sib != UINT32_MAX) {
                    next = sib;
                    break;
                }
                climb = m_parentIndex[climb];
            }
        }
        cur = next;
    }
}

void TransformECSStore::InvalidateFrameCacheDescendants(Transform *root, bool rotation)
{
    if (!root)
        return;
    const Handle h = root->GetECSHandle();
    if (!IsValid(h))
        return;
    InvalidateFrameCacheDescendantsBySlot(h.index, rotation);
}

void TransformECSStore::SetCachedLocalPosition(uint32_t slotIndex, const glm::vec3 &v)
{
    ++m_authoredPoseRevisions[slotIndex][0];
    SetLocalPosition({slotIndex, m_generations[slotIndex]}, v);
    MarkFrameCacheDirty(slotIndex, 0x44);
    m_fcDirty[slotIndex] &= static_cast<uint8_t>(~0x01);
    MarkWorldMatrixDirty(slotIndex);
    InvalidateFrameCacheDescendantsBySlot(slotIndex, false);
}

void TransformECSStore::SetCachedLocalScale(uint32_t slotIndex, const glm::vec3 &v)
{
    m_localScales[slotIndex] = v;
    MarkFrameCacheDirty(slotIndex, 0x48);
    MarkWorldMatrixDirty(slotIndex);
    InvalidateFrameCacheDescendantsBySlot(slotIndex, false);
}

void TransformECSStore::SetCachedLocalRotation(uint32_t slotIndex, const glm::quat &q)
{
    ++m_authoredPoseRevisions[slotIndex][1];
    m_localRotations[slotIndex] = q;
    m_localEulerFromRotation[slotIndex] = 1;
    m_hasCachedWorldEulerAngles[slotIndex] = 0;
    m_fcRotationValid[slotIndex] = 0;
    MarkFrameCacheDirty(slotIndex, 0x50);
    m_fcDirty[slotIndex] &= static_cast<uint8_t>(~0x02);
    MarkWorldMatrixDirty(slotIndex);
    InvalidateFrameCacheDescendants(m_owners[slotIndex], true);
}

void TransformECSStore::SetCachedLocalEulerAngles(uint32_t slotIndex, const glm::vec3 &v)
{
    ++m_authoredPoseRevisions[slotIndex][1];
    m_localEulerAngles[slotIndex] = v;
    m_localEulerFromRotation[slotIndex] = 0;
    m_localRotations[slotIndex] = EulerYXZToQuat(v);
    m_hasCachedWorldEulerAngles[slotIndex] = 0;
    m_fcRotationValid[slotIndex] = 0;
    MarkFrameCacheDirty(slotIndex, 0x60);
    m_fcDirty[slotIndex] &= static_cast<uint8_t>(~0x02);
    MarkWorldMatrixDirty(slotIndex);
    InvalidateFrameCacheDescendants(m_owners[slotIndex], true);
}

} // namespace infernux
