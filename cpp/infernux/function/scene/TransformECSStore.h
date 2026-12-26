#pragma once

#include "core/math/RectLayoutTypes.h"

#include <array>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <utility>
#include <vector>

namespace infernux
{

class Scene;
class Transform;
class GameObject;
class RectTransformLayout;

struct RectTransformOwner
{
    Transform *transform;
};

/// Transient value bundle — used for bulk copy (CloneDataTo) and
/// backwards-compatible read helpers, but **not** stored in the pool.
struct TransformECSData
{
    glm::vec3 localPosition{0.0f, 0.0f, 0.0f};
    glm::vec3 localEulerAngles{0.0f, 0.0f, 0.0f};
    glm::quat localRotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 cachedWorldEulerAngles{0.0f, 0.0f, 0.0f};
    bool hasCachedWorldEulerAngles = false;
    bool worldEulerExact = false;
    glm::vec3 localScale{1.0f, 1.0f, 1.0f};
    bool dirty = true;
    glm::mat4 cachedWorldMatrix{1.0f};
    bool worldMatrixDirty = true;
    Transform *owner = nullptr;
};

/// Transform components stored in parallel arrays.
///
/// Batch reads can scan a single field array. Get() and Set() check the
/// handle generation before indexing the slot.
class TransformECSStore
{
  public:
    using InvalidationObserver = std::function<void(Transform *, const Transform *, const Transform *, bool)>;
    // Keep the same Handle type for binary compatibility.
    struct Handle
    {
        uint32_t index = UINT32_MAX;
        uint32_t generation = 0;

        [[nodiscard]] bool IsValid() const
        {
            return index != UINT32_MAX;
        }

        bool operator==(const Handle &rhs) const
        {
            return index == rhs.index && generation == rhs.generation;
        }

        bool operator!=(const Handle &rhs) const
        {
            return !(*this == rhs);
        }
    };

    static TransformECSStore &Instance();

    /// Internal author/cache maintenance must not turn a matrix rebuild into
    /// a demand readback of every GPU-owned body. Public reads run outside it.
    class PhysicsPoseReadScope
    {
      public:
        explicit PhysicsPoseReadScope(TransformECSStore &store) : m_store(store)
        {
            ++m_store.m_physicsPoseReadDepth;
        }
        ~PhysicsPoseReadScope()
        {
            --m_store.m_physicsPoseReadDepth;
        }
        PhysicsPoseReadScope(const PhysicsPoseReadScope &) = delete;
        PhysicsPoseReadScope &operator=(const PhysicsPoseReadScope &) = delete;

      private:
        TransformECSStore &m_store;
    };

    [[nodiscard]] bool IsPhysicsPoseReadSuppressed() const noexcept
    {
        return m_physicsPoseReadDepth != 0;
    }

    Handle Allocate(Transform *owner);
    void Release(Handle handle);
    [[nodiscard]] bool IsValid(Handle handle) const;

    void RebindOwner(Handle handle, Transform *owner);

    /// Scene ownership participates in Transform batch identity even when the
    /// storage slot and native address remain unchanged during a Scene move.
    void NotifyOwnerWorldChanged(Handle handle);

    /// Pre-allocate capacity for all SoA arrays to avoid incremental growth.
    void Reserve(size_t capacity);

    void InvalidateSubtree(Transform *root, bool clearWorldEulerExact = false,
                           const Transform *skipObserverFor = nullptr) const;

    void SetInvalidationObserver(InvalidationObserver observer)
    {
        m_invalidationObserver = std::move(observer);
    }

    void SyncSceneWorldMatrices(Scene *scene);

    // ── per-field SoA accessors (inlined for hot-path performance) ───

    // — local position —
    [[nodiscard]] const glm::vec3 &GetLocalPosition(Handle h) const
    {
        return m_localPositions[h.index];
    }
    void SetLocalPosition(Handle h, const glm::vec3 &v)
    {
        m_localPositions[h.index] = v;
        if (auto *layout = m_rectLayouts[h.index].get())
            UpdateRectLocalPosition(h, *layout, {v.x, v.y});
    }

    [[nodiscard]] ui::RectTransformState *GetRectLayout(Handle h) const
    {
        return m_rectLayouts[h.index].get();
    }
    ui::RectTransformState &EnableRectLayout(Handle h);
    void DisableRectLayout(Handle h);
    void ApplyRectLayout(Handle h, bool authored = true);
    void ResolveRectLocalPosition(Handle h, const glm::vec3 &position);
    uint64_t NextRectLayoutRevision() noexcept
    {
        return ++m_rectLayoutRevision;
    }
    uint64_t RectLayoutInputRevision() const noexcept
    {
        return m_rectLayoutInputRevision;
    }
    uint64_t RectLayoutInputRevision(Handle handle) const noexcept;
    void MarkRectLayoutInputChanged(Handle handle) noexcept;
    void SetRectLayoutZ(Handle h, float value)
    {
        m_localPositions[h.index].z = value;
    }

    // — local euler angles —
    [[nodiscard]] glm::vec3 GetLocalEulerAngles(Handle h) const;
    void SetLocalEulerAngles(Handle h, const glm::vec3 &v)
    {
        m_localEulerAngles[h.index] = v;
        m_localEulerFromRotation[h.index] = 0;
    }

    // — local rotation (quaternion) —
    [[nodiscard]] const glm::quat &GetLocalRotation(Handle h) const
    {
        return m_localRotations[h.index];
    }
    void SetLocalRotation(Handle h, const glm::quat &q)
    {
        m_localRotations[h.index] = q;
    }
    void SetLocalRotationFromPhysics(Handle h, const glm::quat &q)
    {
        m_localRotations[h.index] = q;
        m_localEulerFromRotation[h.index] = 1;
        m_hasCachedWorldEulerAngles[h.index] = 0;
    }

    // — cached world euler angles —
    [[nodiscard]] const glm::vec3 &GetCachedWorldEulerAngles(Handle h) const
    {
        return m_cachedWorldEulerAngles[h.index];
    }
    void SetCachedWorldEulerAngles(Handle h, const glm::vec3 &v)
    {
        m_cachedWorldEulerAngles[h.index] = v;
    }

    // — has cached world euler angles —
    [[nodiscard]] bool GetHasCachedWorldEulerAngles(Handle h) const
    {
        return m_hasCachedWorldEulerAngles[h.index];
    }
    void SetHasCachedWorldEulerAngles(Handle h, bool v)
    {
        m_hasCachedWorldEulerAngles[h.index] = v;
    }

    // — world euler exact —
    [[nodiscard]] bool GetWorldEulerExact(Handle h) const
    {
        return m_worldEulerExact[h.index];
    }
    void SetWorldEulerExact(Handle h, bool v)
    {
        m_worldEulerExact[h.index] = v;
    }

    // — local scale —
    [[nodiscard]] const glm::vec3 &GetLocalScale(Handle h) const
    {
        return m_localScales[h.index];
    }
    void SetLocalScale(Handle h, const glm::vec3 &v)
    {
        m_localScales[h.index] = v;
    }

    // — dirty —
    [[nodiscard]] bool GetDirty(Handle h) const
    {
        return m_dirty[h.index];
    }
    void SetDirty(Handle h, bool v)
    {
        m_dirty[h.index] = v;
    }

    // — cached world matrix —
    [[nodiscard]] const glm::mat4 &GetCachedWorldMatrix(Handle h) const
    {
        return m_cachedWorldMatrices[h.index];
    }
    void SetCachedWorldMatrix(Handle h, const glm::mat4 &m)
    {
        m_cachedWorldMatrices[h.index] = m;
        if (++m_worldMatrixSerials[h.index] == 0)
            m_worldMatrixSerials[h.index] = 1;
    }
    [[nodiscard]] uint32_t GetWorldMatrixSerial(Handle h) const noexcept
    {
        return m_worldMatrixSerials[h.index];
    }

    // — world matrix dirty —
    [[nodiscard]] bool GetWorldMatrixDirty(Handle h) const
    {
        return m_worldMatrixDirty[h.index];
    }
    void SetWorldMatrixDirty(Handle h, bool v)
    {
        if (v) {
            MarkWorldMatrixDirty(h.index);
        } else {
            m_worldMatrixDirty[h.index] = 0;
        }
    }

    /// True if any transform has been dirtied since the last SyncSceneWorldMatrices.
    [[nodiscard]] bool IsAnyWorldMatrixDirty() const
    {
        return m_anyWorldMatrixDirty;
    }

    /// Monotonically increasing counter bumped when a world matrix becomes dirty.
    /// Physics and Inspector compare against a cached serial to skip work when
    /// nothing moved, including batch scatter and frame-cache writes.
    [[nodiscard]] uint64_t GetGlobalTransformSerial() const
    {
        return m_globalTransformSerial;
    }
    void BumpGlobalTransformSerial()
    {
        ++m_globalTransformSerial;
    }

    // — owner pointer —
    [[nodiscard]] Transform *GetOwner(Handle h) const
    {
        return m_owners[h.index];
    }
    void SetOwner(Handle h, Transform *t)
    {
        m_owners[h.index] = t;
    }

    // ── bulk snapshot (for CloneDataTo / serialization convenience) ───

    [[nodiscard]] TransformECSData GetSnapshot(Handle h) const;
    void SetSnapshot(Handle h, const TransformECSData &data);

    // ── SoA raw pointers (for future batch / numpy API) ──────────────

    [[nodiscard]] const float *LocalPositionData() const
    {
        return &m_localPositions[0].x;
    }
    [[nodiscard]] float *LocalPositionData()
    {
        return &m_localPositions[0].x;
    }

    [[nodiscard]] const float *LocalScaleData() const
    {
        return &m_localScales[0].x;
    }
    [[nodiscard]] float *LocalScaleData()
    {
        return &m_localScales[0].x;
    }

    [[nodiscard]] const float *LocalRotationData() const
    {
        return &m_localRotations[0].x;
    }
    [[nodiscard]] float *LocalRotationData()
    {
        return &m_localRotations[0].x;
    }

    [[nodiscard]] size_t Capacity() const
    {
        return m_generations.size();
    }
    [[nodiscard]] size_t AliveCount() const
    {
        return m_aliveCount;
    }
    /// Slot, native owner, and Scene-world identity revision.
    [[nodiscard]] uint64_t GetStructuralVersion() const
    {
        return m_structuralVersion;
    }
    [[nodiscard]] bool IsAlive(uint32_t index) const
    {
        return index < m_alive.size() && m_alive[index];
    }

    // ── batch gather/scatter (for batch_read / batch_write Python API) ──

    /// Gather local positions for a list of Transform pointers into a flat float array.
    /// @param transforms  Array of N Transform* pointers (must all be non-null & alive).
    /// @param out         Pre-allocated float buffer of size N*3.
    /// @param count       Number of transforms.
    void GatherLocalPositions(Transform *const *transforms, float *out, size_t count) const;
    void ScatterLocalPositions(Transform *const *transforms, const float *in, size_t count);
    void ApplySkeletonLocalPoses(Transform *const *bones, const glm::vec3 *positions, const glm::quat *rotations,
                                 const glm::vec3 *scales, size_t count);

    void GatherLocalScales(Transform *const *transforms, float *out, size_t count) const;
    void ScatterLocalScales(Transform *const *transforms, const float *in, size_t count);

    void GatherLocalRotations(Transform *const *transforms, float *out, size_t count) const;
    void ScatterLocalRotations(Transform *const *transforms, const float *in, size_t count);

    void GatherLocalEulerAngles(Transform *const *transforms, float *out, size_t count) const;
    void ScatterLocalEulerAngles(Transform *const *transforms, const float *in, size_t count);

    /// Gather world positions — computes via GetWorldPosition() on each Transform.
    void GatherWorldPositions(Transform *const *transforms, float *out, size_t count) const;
    /// World scatters establish the final world value of every target,
    /// independent of hierarchy order. The last row wins for repeated targets.
    void ScatterWorldPositions(Transform *const *transforms, const float *in, size_t count);

    void GatherWorldEulerAngles(Transform *const *transforms, float *out, size_t count) const;
    void ScatterWorldEulerAngles(Transform *const *transforms, const float *in, size_t count);

    void GatherWorldRotations(Transform *const *transforms, float *out, size_t count) const;
    void ScatterWorldRotations(Transform *const *transforms, const float *in, size_t count);

    // ── Frame Cache (per-frame snapshot for O(1) property access) ────
    //
    // BeginFrameCache(): called once per frame before gameplay ticks.
    //   Snapshots all alive transforms' world position/rotation from
    //   the already-synced world matrices.  During the cache phase,
    //   Transform::GetWorldPosition() can read from cache[slot] (O(1))
    //   instead of walking the parent chain (O(depth)).
    //
    // EndFrameCache(): called after LateUpdate.
    //   Flushes dirty cache entries back to live SoA and invalidates
    //   affected subtrees.
    //
    // The cache also covers local properties for write-tracking consistency.

    /// Begin the one World-wide transform cache used by every loaded Scene.
    /// Scene activation selects authoring/render policy; it is not a
    /// simulation or Transform execution boundary.
    void BeginFrameCache();
    /// Commit cached writes. Returns true when at least one physics-authored
    /// pose was published; callers use this to invalidate render-only caches
    /// once per frame without feeding those poses back into physics.
    [[nodiscard]] bool EndFrameCache();

    [[nodiscard]] bool IsFrameCacheActive() const
    {
        return m_frameCacheActive;
    }
    [[nodiscard]] bool IsFrameCacheActiveFor(Handle h) const;

    // Cached world-space read (O(1) array index).  Caller must check
    // IsFrameCacheActiveFor() before calling.
    [[nodiscard]] glm::vec3 GetCachedWorldPosition(uint32_t slotIndex)
    {
        EnsureFrameCacheSlot(slotIndex);
        return m_fcWorldPositions[slotIndex];
    }
    [[nodiscard]] glm::quat GetCachedWorldRotation(uint32_t slotIndex)
    {
        EnsureFrameCacheSlot(slotIndex);
        return m_fcWorldRotations[slotIndex];
    }

    /// Physics published world position/rotation this frame. Children
    /// must keep using parent*local so T/R/S stay a single hierarchy.
    [[nodiscard]] bool HasFrameCacheWorldPoseOverride(Handle h) const
    {
        return IsValid(h) && h.index < m_fcDirty.size() && (m_fcDirty[h.index] & 0x03) != 0;
    }

    [[nodiscard]] bool HasFrameCacheWorldPositionOverride(Handle h) const
    {
        return IsValid(h) && h.index < m_fcDirty.size() && (m_fcDirty[h.index] & 0x01) != 0;
    }

    [[nodiscard]] bool HasFrameCacheWorldRotationOverride(Handle h) const
    {
        return IsValid(h) && h.index < m_fcDirty.size() && (m_fcDirty[h.index] & 0x02) != 0;
    }

    [[nodiscard]] bool HasFrameCachePoseWrite(Handle h) const
    {
        return IsValid(h) && h.index < m_fcDirty.size() && (m_fcDirty[h.index] & 0x3F) != 0;
    }

    /// A later local write supersedes only the corresponding cached world channel.
    void RecordLocalPoseWrite(Handle h, bool position, bool rotation);

    // Consume each authored pose once for physics, retaining its render notification.
    void ConsumeAuthoredPoseWrites(void (*visitor)(Transform *, bool));
    [[nodiscard]] bool HasPendingAuthoredPoseWrites() const noexcept
    {
        return m_frameCacheActive && m_fcHasPendingAuthoredPoseWrites;
    }
    [[nodiscard]] bool HasUncommittedPoseWrites() const noexcept
    {
        return m_frameCacheActive && !m_fcDirtyIndices.empty();
    }

    // An explicit pose assignment is observable by physics even when its
    // numeric value is unchanged. Solver/presentation writes do not advance it.
    [[nodiscard]] std::array<uint64_t, 2> GetAuthoredPoseRevision(Handle h) const
    {
        return m_authoredPoseRevisions[h.index];
    }

    // Authored world position resolves to local immediately; publication is deferred.
    void SetCachedAuthoredWorldPosition(uint32_t slotIndex, const glm::vec3 &v);
    // Physics world channels resolve against the final parent at EndFrameCache.
    void SetCachedWorldPoseFromPhysics(uint32_t slotIndex, const glm::vec3 &position, const glm::quat &rotation,
                                       bool applyRotation);

    // Memoize only the local channels derived from staged world overrides.
    // Live local SoA remains authored/committed data until EndFrameCache.
    // Caller must have checked the active frame and corresponding world bit.
    [[nodiscard]] glm::vec3 GetFrameDerivedLocalPosition(uint32_t slotIndex);
    [[nodiscard]] glm::quat GetFrameDerivedLocalRotation(uint32_t slotIndex);

    // Cached local-space write — marks slot dirty.
    void SetCachedLocalPosition(uint32_t slotIndex, const glm::vec3 &v);
    void SetCachedLocalScale(uint32_t slotIndex, const glm::vec3 &v);
    void SetCachedLocalRotation(uint32_t slotIndex, const glm::quat &q);
    void SetCachedLocalEulerAngles(uint32_t slotIndex, const glm::vec3 &v);

    // Flat SoA parent-child hierarchy index maintenance (O(1) link/unlink, cache-local subtree walk).
    void SetParentLink(Handle child, Handle newParent);
    [[nodiscard]] uint16_t GetHierarchyDepth(Handle h) const noexcept
    {
        return IsValid(h) ? m_hierarchyDepth[h.index] : uint16_t{0};
    }

    TransformECSStore();
    ~TransformECSStore();
    TransformECSStore(const TransformECSStore &) = delete;
    TransformECSStore &operator=(const TransformECSStore &) = delete;

  private:
    friend class Transform;
    friend class RectTransformLayout;

    struct RectLayoutEntry : ui::RectTransformState
    {
        std::shared_ptr<const RectTransformOwner> owner;
        uint64_t inputRevision = 0;
    };

    std::weak_ptr<const RectTransformOwner> BindRectLayoutOwner(Handle h);
    void MoveRectLayoutTo(Handle h, TransformECSStore &target, Handle targetHandle);
    void UpdateRectLocalPosition(Handle h, ui::RectTransformState &layout, glm::vec2 position);
    void UnlinkFromParentSlot(uint32_t childSlot) noexcept;
    void RefreshSubtreeDepths(uint32_t rootSlot) noexcept;

    void SyncAllWorldMatrices();
    void EnsureFrameCacheSlot(uint32_t slotIndex, bool replacingWorldPose = false);
    void MarkFrameCacheDirty(uint32_t slotIndex, uint8_t bits);
    void InvalidateWorldMatrixCache(uint32_t slotIndex);
    void MarkWorldMatrixDirty(uint32_t slotIndex);
    void InvalidateFrameCacheDescendants(Transform *root, bool rotation);
    void InvalidateFrameCacheDescendantsBySlot(uint32_t rootSlot, bool rotation);
    void InvalidateSubtreeFrom(Transform *root, bool clearWorldEulerExact, const Transform *physicsSource,
                               const Transform *authoredSource, bool rotationAuthored) const;

    // ── SoA arrays (all the same length == Capacity()) ───────────────
    std::vector<glm::vec3> m_localPositions;
    std::vector<std::unique_ptr<RectLayoutEntry>> m_rectLayouts;
    uint64_t m_rectLayoutRevision = 0;
    uint64_t m_rectLayoutInputRevision = 0;
    std::vector<glm::vec3> m_localEulerAngles;
    std::vector<uint8_t> m_localEulerFromRotation;
    std::vector<glm::quat> m_localRotations;
    std::vector<glm::vec3> m_cachedWorldEulerAngles;
    std::vector<uint8_t> m_hasCachedWorldEulerAngles; // avoid std::vector<bool>
    std::vector<uint8_t> m_worldEulerExact;
    std::vector<glm::vec3> m_localScales;
    std::vector<uint8_t> m_dirty;
    std::vector<glm::mat4> m_cachedWorldMatrices;
    std::vector<uint32_t> m_worldMatrixSerials;
    // Dirty derived matrices may reflect staged world overrides that have not
    // published any committed Transform change. Keep that state distinct so a
    // later real write still advances the committed serial, even without a read.
    static constexpr uint8_t kWorldMatrixPublishedDirty = 1;
    static constexpr uint8_t kWorldMatrixStagedDirty = 2;
    std::vector<uint8_t> m_worldMatrixDirty; // 0 = clean; otherwise one of the states above.
    std::vector<uint8_t> m_worldMatrixDirtyListed;
    std::vector<uint32_t> m_worldMatrixDirtyIndices;
    std::vector<Transform *> m_owners;
    std::vector<std::array<uint64_t, 2>> m_authoredPoseRevisions;
    std::vector<uint32_t> m_parentIndex;
    std::vector<uint32_t> m_firstChildIndex;
    std::vector<uint32_t> m_nextSiblingIndex;
    std::vector<uint32_t> m_prevSiblingIndex;
    std::vector<uint16_t> m_hierarchyDepth;

    // ── Global dirty flag for fast SyncSceneWorldMatrices skip ───────
    bool m_anyWorldMatrixDirty = false;
    // ── Global transform change serial (for physics dirty skip) ──────
    uint64_t m_globalTransformSerial = 0;
    uint32_t m_physicsPoseReadDepth = 0;

    // ── slot metadata (free-list + generation) ───────────────────────
    std::vector<uint32_t> m_generations;
    std::vector<uint8_t> m_alive;
    std::vector<uint32_t> m_nextFree;
    uint32_t m_freeListHead = UINT32_MAX;
    size_t m_aliveCount = 0;
    uint64_t m_structuralVersion = 0;

    // ── Frame Cache arrays (same length as Capacity()) ───────────────
    std::vector<glm::vec3> m_fcWorldPositions;
    std::vector<glm::quat> m_fcWorldRotations;
    std::vector<glm::vec3> m_fcDerivedLocalPositions;
    std::vector<glm::quat> m_fcDerivedLocalRotations;
    // bit 0 = derived local position valid; bit 1 = derived local rotation valid.
    std::vector<uint8_t> m_fcDerivedLocalValid;
    std::vector<uint8_t> m_fcRotationValid;
    // Dirty flags: bit 0 = world position dirty, bit 1 = world rotation dirty,
    // bit 2 = local position dirty, bit 3 = local scale dirty,
    // bit 4 = local rotation dirty, bit 5 = local euler dirty,
    // bit 6 = authored write pending physics notification,
    // bit 7 = physics consumed a write, frame observers still need publication.
    std::vector<uint8_t> m_fcDirty;
    std::vector<uint64_t> m_fcStamp;
    std::vector<uint32_t> m_fcDirtyIndices;
    // Retained sparse work list: only dirty non-root transforms need ordering.
    std::vector<std::pair<uint32_t, uint32_t>> m_fcChildCommits;
    // Preserve explicit world Euler representations across ancestor commits.
    std::vector<std::pair<Handle, glm::vec3>> m_fcExactEulerCommits;
    uint64_t m_frameCacheSerial = 0;
    bool m_frameCacheActive = false;
    bool m_fcPublishedPhysicsPose = false;
    bool m_fcHasPendingAuthoredPoseWrites = false;
    InvalidationObserver m_invalidationObserver;
};

} // namespace infernux
