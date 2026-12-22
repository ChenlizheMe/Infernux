#pragma once
#include "PhysicsContactTypes.h"
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>

namespace infernux
{
class Component;
struct PhysicsActorData;
class RuntimeWorld;
/// Publishes events, impulses and callbacks from a completed Fixed step.
class PhysicsContactPublication final
{
  public:
    using Surface = std::pair<uint64_t, uint64_t>; // Collider ID + lifetime generation.
    struct EndpointKey
    {
        uint64_t collider = 0;
        uint64_t generation = 0;
        uint32_t body = UINT32_MAX;
        uint32_t subshape = 0;

        [[nodiscard]] bool operator==(const EndpointKey &other) const noexcept
        {
            return body == other.body && collider == other.collider && generation == other.generation &&
                   subshape == other.subshape;
        }
        [[nodiscard]] bool operator!=(const EndpointKey &other) const noexcept
        {
            return !(*this == other);
        }
        [[nodiscard]] bool operator<(const EndpointKey &other) const noexcept
        {
            if (body != other.body)
                return body < other.body;
            if (collider != other.collider)
                return collider < other.collider;
            if (generation != other.generation)
                return generation < other.generation;
            return subshape < other.subshape;
        }
    };
    struct PairKey
    {
        EndpointKey first{};
        EndpointKey second{};
        bool trigger = false;

        [[nodiscard]] bool operator==(const PairKey &other) const noexcept
        {
            return trigger == other.trigger && first == other.first && second == other.second;
        }
        [[nodiscard]] bool operator!=(const PairKey &other) const noexcept
        {
            return !(*this == other);
        }
        [[nodiscard]] bool operator<(const PairKey &other) const noexcept
        {
            if (first != other.first)
                return first < other.first;
            if (second != other.second)
                return second < other.second;
            return !trigger && other.trigger;
        }
    };
    struct CallbackPairKey
    {
        Surface first{};
        Surface second{};
        bool trigger = false;

        [[nodiscard]] bool operator==(const CallbackPairKey &other) const noexcept
        {
            return trigger == other.trigger && first == other.first && second == other.second;
        }
        [[nodiscard]] bool operator!=(const CallbackPairKey &other) const noexcept
        {
            return !(*this == other);
        }
        [[nodiscard]] bool operator<(const CallbackPairKey &other) const noexcept
        {
            if (first != other.first)
                return first < other.first;
            if (second != other.second)
                return second < other.second;
            return !trigger && other.trigger;
        }
    };
    struct Receiver
    {
        PhysicsTargetReference target;
        uint8_t mask = 0;
    };
    [[nodiscard]] static uint8_t ReceiverMask(const Component &component);
    struct Policy
    {
        struct SurfaceEntry
        {
            Surface surface{};
            uint32_t firstReceiver = 0;
            uint32_t receiverCount = 0;
            uint8_t combinedMask = 0;
        };

        bool events = false, triggers = true, impulses = false;
        mutable std::vector<SurfaceEntry> surfaces{};
        mutable std::vector<Receiver> receiverPool{};
        uint8_t totalReceiverMask = 0;
        mutable bool surfacesSorted = true;

        [[nodiscard]] bool HasReceivers() const noexcept
        {
            return !surfaces.empty();
        }
        void ReserveSurfaces(size_t count)
        {
            surfaces.reserve(count);
            receiverPool.reserve(count);
        }
        void EnsureSorted() const;
        [[nodiscard]] const SurfaceEntry *FindSurface(Surface surface) const noexcept;
        [[nodiscard]] bool Requested() const noexcept
        {
            return events || impulses || !surfaces.empty();
        }
        [[nodiscard]] bool RequiresEveryFixedTick() const noexcept
        {
            constexpr uint8_t stayMask = CollisionStayInterest | TriggerStayInterest;
            return events || impulses || (totalReceiverMask & stayMask) != 0;
        }
        void CaptureActor(const RuntimeWorld &, const PhysicsActorData &);
        [[nodiscard]] bool WantsTriggers() const noexcept;
        [[nodiscard]] uint8_t Interest(Surface) const noexcept;
        [[nodiscard]] bool Observes(Surface a, Surface b, bool trigger) const noexcept;
    };
    struct Endpoint
    {
        uint32_t body = UINT32_MAX, subshape = 0;
        uint64_t collider = 0, generation = 0;
        PhysicsTargetReference target, bodyTarget;
        EndpointKey Key() const noexcept
        {
            return EndpointKey{collider, generation, body, subshape};
        }
        Surface SurfaceKey() const noexcept
        {
            return {collider, generation};
        }
    };
    struct Point
    {
        // Normal points from A to B, relative velocity is B minus A, and
        // impulse is the one applied to B.
        glm::vec3 position{0.0f}, normal{0.0f}, relativeVelocity{0.0f}, impulse{0.0f};
        uint32_t feature = 0;
        bool hasSolvedImpulse = true;
        // dot(pointOnB - pointOnA, normal), in metres at capture time.
        // Some native callbacks provide no witnesses; their value stays NaN.
        float separation = std::numeric_limits<float>::quiet_NaN();
    };
    struct Manifold
    {
        Endpoint a, b;
        bool trigger = false;
        size_t pointOffset = 0;
        uint32_t pointCount = 0;
    };
    struct Frame
    {
        std::vector<Manifold> manifolds;
        // Each manifold's range stores its points in solver order.
        std::vector<Point> points;
        bool policyVerified = false;
    };
    using ReadFrame = std::function<Frame(uint32_t substep)>;
    using StationaryPairPredicate = bool (*)(const void *context, uint32_t bodyA, uint32_t bodyB);
    struct Pair
    {
        Endpoint a, b;
        bool trigger = false;
        // The first solver point supplies stream events and callbacks.
        glm::vec3 position, normal, relativeVelocity;
        uint32_t feature;
        float separation = std::numeric_limits<float>::quiet_NaN();
        CallbackPairKey CallbackKey() const noexcept
        {
            const auto sa = a.SurfaceKey(), sb = b.SurfaceKey();
            return CallbackPairKey{std::min(sa, sb), std::max(sa, sb), trigger};
        }
    };
    struct Delivery
    {
        PhysicsTargetReference receiver, surface, other, otherBody;
        glm::vec3 position, normal, relativeVelocity;
        ContactEventType type;
    };
    struct Batch
    {
        ContactStreamIdentity identity;
        std::vector<ContactEvent> events;
        std::vector<ContactImpulse> impulses;
        std::vector<Delivery> deliveries;
    };
    std::shared_ptr<const Batch> batch;
    bool dispatching = false;
    /// Reads each completed substep synchronously in order. The result is
    /// visible only after every frame is accepted.
    void Publish(ContactStreamIdentity, const Policy &, uint32_t substeps, const ReadFrame &,
                 StationaryPairPredicate stationaryPairFn = nullptr, const void *stationaryContext = nullptr);
    void PublishEmpty(ContactStreamIdentity);
    void PublishUnchanged(ContactStreamIdentity, const Policy &);
    [[nodiscard]] size_t Dispatch(RuntimeWorld &);
    void Close() noexcept;
    [[nodiscard]] const std::vector<ContactEvent> &Events() const;
    [[nodiscard]] const std::vector<ContactImpulse> &Impulses() const;

  private:
    struct PairEntry
    {
        PairKey key;
        Pair pair;
    };
    struct OrderEntry
    {
        EndpointKey first;
        uint32_t secondBody = 0;
        uint32_t index = 0;
    };
    std::vector<PairEntry> pairs;
    std::vector<PairEntry> m_prevScratch;
    std::vector<PairEntry> m_currScratch;
    std::vector<const PairEntry *> m_observedBefore;
    std::vector<std::pair<CallbackPairKey, const Pair *>> m_cbBeforeScratch;
    std::vector<std::pair<CallbackPairKey, size_t>> m_cbAfterIndices;
    std::vector<std::pair<CallbackPairKey, size_t>> m_cachedCbIndices;
    std::vector<CallbackPairKey> m_stayedScratch;
    std::vector<PairKey> m_rawStayedScratch;
    std::vector<OrderEntry> m_orderScratch;
    bool m_hasCachedCbIndices = false;
    size_t receiverCursor = 0;
};
} // namespace infernux
