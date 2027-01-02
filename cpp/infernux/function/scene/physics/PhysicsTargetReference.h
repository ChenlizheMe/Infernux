#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infernux
{
class Collider;
class Component;
class GameObject;
class Transform;
struct ComponentRegistry;

/// The actual component of a retained physics value, independent of body
/// rebuilds and Scene membership. Capture before publishing a query
/// epoch or delivering a callback; workers only copy this immutable identity.
class PhysicsTargetReference
{
  public:
    PhysicsTargetReference() = default;
    explicit PhysicsTargetReference(const Component *component);

    class RetainedOwnerScope
    {
      public:
        RetainedOwnerScope(const Transform &provisional, const Transform &retained, uint64_t retainedId) noexcept;
        ~RetainedOwnerScope();
        RetainedOwnerScope(const RetainedOwnerScope &) = delete;
        RetainedOwnerScope &operator=(const RetainedOwnerScope &) = delete;

      private:
        friend class PhysicsTargetReference;
        static thread_local const RetainedOwnerScope *s_current;
        const RetainedOwnerScope *m_previous;
        const Transform &m_provisional;
        const Transform &m_retained;
        uint64_t m_retainedId;
    };

    [[nodiscard]] Component *GetComponent() const;
    // Compare two captured identities without resolving either component. Only
    // GetComponent() can establish that a retained pointer is still live.
    [[nodiscard]] bool SameComponentIdentity(const PhysicsTargetReference &other) const noexcept
    {
        return m_componentGeneration == other.m_componentGeneration && m_componentId == other.m_componentId &&
               !m_registry.owner_before(other.m_registry) && !other.m_registry.owner_before(m_registry);
    }
    // The caller already obtained a live component from the current registry or ECS store.
    [[nodiscard]] bool MatchesLiveComponent(const Component &live) const noexcept;
    [[nodiscard]] Collider *GetCollider() const;
    [[nodiscard]] GameObject *GetGameObject() const;

  private:
    // Retain a weak reference to the owning RuntimeWorld's ComponentRegistry so
    // resolution succeeds regardless of which world scope is currently active.
    std::weak_ptr<const ComponentRegistry> m_registry;
    std::weak_ptr<const ComponentRegistry> m_ownerRegistry;
    uint64_t m_componentId = 0;
    uint64_t m_componentGeneration = 0;
    // A GameObject owns its intrinsic Transform for its entire lifetime. Its
    // registry identity lets the owner remain resolvable after collider removal.
    uint64_t m_ownerTransformId = 0;
    uint64_t m_ownerTransformGeneration = 0;
};

enum class PhysicsTargetChannels : uint8_t
{
    Position = 1,
    Rotation = 2
};

/// Immutable author identity for one ordered command. This contains no live
/// numerical physics state; both component references retain their generations.
struct PhysicsTargetAuthor
{
    PhysicsTargetReference rigidbody;
    PhysicsTargetReference ownerTransform;
    uint32_t bodyId = UINT32_MAX;
    uint64_t positionRevision = 0;
    uint64_t rotationRevision = 0;
    uint8_t channels = 0;
};

/// A control prefix appends records, then retains this same owner through its
/// candidate and any channel guards. Existing records are never modified.
struct PhysicsTargetBatch
{
    std::vector<PhysicsTargetAuthor> records;
};

struct PhysicsTargetSource
{
    std::shared_ptr<const PhysicsTargetBatch> batch;
    uint32_t index = UINT32_MAX;

    [[nodiscard]] const PhysicsTargetAuthor *Get() const noexcept
    {
        return batch && index < batch->records.size() ? &batch->records[index] : nullptr;
    }
    explicit operator bool() const noexcept
    {
        return Get() != nullptr;
    }
    friend bool operator==(const PhysicsTargetSource &left, const PhysicsTargetSource &right) noexcept
    {
        return left.batch == right.batch && left.index == right.index;
    }
    friend bool operator!=(const PhysicsTargetSource &left, const PhysicsTargetSource &right) noexcept
    {
        return !(left == right);
    }
};
} // namespace infernux
