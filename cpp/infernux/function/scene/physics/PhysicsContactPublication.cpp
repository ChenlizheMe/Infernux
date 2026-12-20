#include "PhysicsContactPublication.h"
#include "PhysicsECSStore.h"
#include <function/scene/Collider.h>
#include <function/scene/Component.h>
#include <function/scene/GameObject.h>
#include <function/scene/RuntimeWorld.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <stdexcept>

namespace infernux
{
namespace
{
using State = PhysicsContactPublication;
constexpr uint8_t CollisionInterest = CollisionEnterInterest | CollisionStayInterest | CollisionExitInterest;
constexpr uint8_t TriggerInterest = TriggerEnterInterest | TriggerStayInterest | TriggerExitInterest;

void CaptureReceivers(const GameObject &object, std::vector<State::Receiver> &receivers)
{
    for (const auto &component : object.GetAllComponents()) {
        if (!component || component->IsDestroyed() || component->IsBeingDestroyed())
            continue;
        if (const auto mask = State::ReceiverMask(*component))
            receivers.push_back({PhysicsTargetReference(component.get()), mask});
    }
}

State::PairKey CanonicalKey(const State::Manifold &manifold)
{
    const auto a = manifold.a.Key(), b = manifold.b.Key();
    return {std::min(a, b), std::max(a, b), manifold.trigger};
}

template <class T> void Identity(T &e, const State::Pair &pair, ContactStreamIdentity identity, uint32_t substep)
{
    e.worldId = identity.worldId;
    e.simulationEpoch = identity.simulationEpoch;
    e.fixedStepIndex = identity.fixedStepIndex;
    e.substep = substep;
    e.bodyIdA = pair.a.body;
    e.bodyIdB = pair.b.body;
    e.colliderIdA = pair.a.collider;
    e.colliderIdB = pair.b.collider;
    e.colliderGenerationA = pair.a.generation;
    e.colliderGenerationB = pair.b.generation;
    e.subShapeIdA = pair.a.subshape;
    e.subShapeIdB = pair.b.subshape;
}
void Receivers(State::Batch &batch, const State::Policy &policy, const State::Pair &pair, ContactEventType type)
{
    const uint8_t bit = ContactEventInterestBit(type);
    for (bool sideB : {false, true}) {
        const auto &endpoint = sideB ? pair.b : pair.a;
        const auto &other = sideB ? pair.a : pair.b;
        const auto *found = policy.FindSurface(endpoint.SurfaceKey());
        if (!found || (found->combinedMask & bit) == 0)
            continue;
        for (uint32_t i = 0; i < found->receiverCount; ++i) {
            const auto &receiver = policy.receiverPool[found->firstReceiver + i];
            if (receiver.mask & bit)
                batch.deliveries.push_back({receiver.target, endpoint.target, other.target, other.bodyTarget,
                                            pair.position, (sideB ? 1.0f : -1.0f) * pair.normal,
                                            (sideB ? -1.0f : 1.0f) * pair.relativeVelocity, type});
        }
    }
}
ContactEventType Type(bool trigger, uint32_t phase)
{
    return static_cast<ContactEventType>((trigger ? 3 : 0) + phase);
}
} // namespace
uint8_t State::ReceiverMask(const Component &c)
{
    return uint8_t((c.WantsCollisionEnterCallbacks() ? CollisionEnterInterest : 0) |
                   (c.WantsCollisionStayCallbacks() ? CollisionStayInterest : 0) |
                   (c.WantsCollisionExitCallbacks() ? CollisionExitInterest : 0) |
                   (c.WantsTriggerEnterCallbacks() ? TriggerEnterInterest : 0) |
                   (c.WantsTriggerStayCallbacks() ? TriggerStayInterest : 0) |
                   (c.WantsTriggerExitCallbacks() ? TriggerExitInterest : 0));
}

void State::Policy::EnsureSorted() const
{
    if (surfacesSorted)
        return;
    std::stable_sort(surfaces.begin(), surfaces.end(),
                     [](const SurfaceEntry &a, const SurfaceEntry &b) { return a.surface < b.surface; });
    if (surfaces.size() > 1) {
        size_t write = 0;
        for (size_t read = 0; read < surfaces.size(); ++read) {
            if (write > 0 && surfaces[write - 1].surface == surfaces[read].surface)
                surfaces[write - 1] = surfaces[read];
            else
                surfaces[write++] = surfaces[read];
        }
        surfaces.resize(write);
    }
    surfacesSorted = true;
}

const State::Policy::SurfaceEntry *State::Policy::FindSurface(Surface surface) const noexcept
{
    if (surfaces.empty())
        return nullptr;
    if (!surfacesSorted)
        EnsureSorted();
    const auto it = std::lower_bound(surfaces.begin(), surfaces.end(), surface,
                                     [](const SurfaceEntry &entry, const Surface &key) { return entry.surface < key; });
    return (it != surfaces.end() && it->surface == surface) ? &(*it) : nullptr;
}

void State::Policy::CaptureActor(const RuntimeWorld &world, const PhysicsActorData &actor)
{
    if (actor.runtimeWorld != &world || !actor.owner || actor.sceneSuspended || !actor.owner->IsActiveInHierarchy())
        return;
    const size_t poolStart = receiverPool.size();
    CaptureReceivers(*actor.owner, receiverPool);
    const size_t ownerCount = receiverPool.size() - poolStart;
    uint8_t ownerMask = 0;
    for (size_t i = 0; i < ownerCount; ++i)
        ownerMask |= receiverPool[poolStart + i].mask;

    bool sharedOwnerSpanUsed = false;
    for (auto *collider : actor.colliders) {
        auto *object = collider ? collider->GetGameObject() : nullptr;
        if (!object || !object->IsActiveInHierarchy())
            continue;
        uint32_t spanStart = 0;
        uint32_t spanCount = 0;
        uint8_t spanMask = ownerMask;
        if (object == actor.owner) {
            if (ownerCount == 0)
                continue;
            spanStart = static_cast<uint32_t>(poolStart);
            spanCount = static_cast<uint32_t>(ownerCount);
            sharedOwnerSpanUsed = true;
        } else {
            const size_t subStart = receiverPool.size();
            if (ownerCount != 0)
                receiverPool.insert(receiverPool.end(), receiverPool.begin() + static_cast<ptrdiff_t>(poolStart),
                                    receiverPool.begin() + static_cast<ptrdiff_t>(poolStart + ownerCount));
            CaptureReceivers(*object, receiverPool);
            const size_t subCount = receiverPool.size() - subStart;
            if (subCount == 0)
                continue;
            for (size_t i = ownerCount; i < subCount; ++i)
                spanMask |= receiverPool[subStart + i].mask;
            spanStart = static_cast<uint32_t>(subStart);
            spanCount = static_cast<uint32_t>(subCount);
        }
        const Surface surface{collider->GetComponentID(), collider->GetLifetimeGeneration()};
        if (!surfaces.empty() && !(surfaces.back().surface < surface))
            surfacesSorted = false;
        surfaces.push_back({surface, spanStart, spanCount, spanMask});
        totalReceiverMask |= spanMask;
    }
    if (!sharedOwnerSpanUsed && ownerCount != 0 && receiverPool.size() == poolStart + ownerCount)
        receiverPool.resize(poolStart);
}
uint8_t State::Policy::Interest(Surface surface) const noexcept
{
    const auto *found = FindSurface(surface);
    return found ? found->combinedMask : 0;
}
bool State::Policy::WantsTriggers() const noexcept
{
    return (events && triggers) || (totalReceiverMask & TriggerInterest) != 0;
}
bool State::Policy::Observes(Surface a, Surface b, bool trigger) const noexcept
{
    if (trigger ? events && triggers : events || impulses)
        return true;
    const auto mask = trigger ? TriggerInterest : CollisionInterest;
    if ((totalReceiverMask & mask) == 0)
        return false;
    return ((Interest(a) | Interest(b)) & mask) != 0;
}
void State::PublishEmpty(ContactStreamIdentity identity)
{
    auto empty = std::make_shared<Batch>();
    empty->identity = identity;
    pairs.clear();
    m_cachedCbIndices.clear();
    m_hasCachedCbIndices = false;
    batch = std::move(empty);
    receiverCursor = 0;
}
void State::PublishUnchanged(ContactStreamIdentity identity, const Policy &policy)
{
    const bool sameEpoch = batch && batch->identity.worldId == identity.worldId &&
                           batch->identity.simulationEpoch == identity.simulationEpoch;
    if (sameEpoch && batch->identity.fixedStepIndex >= identity.fixedStepIndex)
        throw std::logic_error("Repeated/reordered contact publication");
    if (!sameEpoch) {
        pairs.clear();
        m_cachedCbIndices.clear();
        m_hasCachedCbIndices = false;
    } else if (!pairs.empty()) {
        const size_t beforeSize = pairs.size();
        pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                                   [&](const PairEntry &entry) {
                                       return !policy.Observes(entry.pair.a.SurfaceKey(), entry.pair.b.SurfaceKey(),
                                                               entry.pair.trigger);
                                   }),
                    pairs.end());
        if (pairs.size() != beforeSize) {
            m_cachedCbIndices.clear();
            m_hasCachedCbIndices = false;
        }
    }
    auto unchanged = std::make_shared<Batch>();
    unchanged->identity = identity;
    batch = std::move(unchanged);
    receiverCursor = 0;
}
void State::Publish(ContactStreamIdentity identity, const Policy &policy, uint32_t substeps, const ReadFrame &readFrame,
                    StationaryPairPredicate stationaryPairFn, const void *stationaryContext)
{
    const bool sameEpoch = batch && batch->identity.worldId == identity.worldId &&
                           batch->identity.simulationEpoch == identity.simulationEpoch;
    if (sameEpoch && batch->identity.fixedStepIndex >= identity.fixedStepIndex)
        throw std::logic_error("Repeated/reordered contact publication");
    auto output = std::make_shared<Batch>();
    output->identity = identity;

    using CallbackKey = CallbackPairKey;
    const bool emitEvents = policy.events;
    policy.EnsureSorted();
    const uint8_t activeReceiverMask = policy.totalReceiverMask;
    const bool emitCallbacks = activeReceiverMask != 0;
    const bool multiSubstep = substeps > 1;
    // A raw stream also includes pairs with no component subscribers. Keep
    // all of them for stream lifecycle, but sort only subscribed callbacks.
    // Receiver interest can change between steps, so a filtered index must
    // never be reused as a complete list of previous contacts.
    const bool filterCallbacks = emitEvents || policy.impulses;
    const bool useCachedCbBefore = sameEpoch && !multiSubstep && m_hasCachedCbIndices && !filterCallbacks;
    const auto wantsCallback = [&](const Pair &pair) {
        if (!filterCallbacks)
            return true;
        const auto mask = pair.trigger ? TriggerInterest : CollisionInterest;
        return (policy.Interest(pair.a.SurfaceKey()) & mask) || (policy.Interest(pair.b.SurfaceKey()) & mask);
    };
    constexpr uint8_t stayCallbackMask = CollisionStayInterest | TriggerStayInterest;
    const bool useStationaryRetention = stationaryPairFn != nullptr && sameEpoch && !multiSubstep && !emitEvents &&
                                        !policy.impulses && (activeReceiverMask & stayCallbackMask) == 0;

    // Keep the last accepted pairs intact until every substep has published.
    m_observedBefore.clear();
    if (sameEpoch && (emitEvents || !useCachedCbBefore)) {
        m_observedBefore.reserve(pairs.size());
        for (const auto &entry : pairs) {
            if (policy.Observes(entry.pair.a.SurfaceKey(), entry.pair.b.SurfaceKey(), entry.pair.trigger))
                m_observedBefore.push_back(&entry);
        }
    }

    m_stayedScratch.clear();
    m_rawStayedScratch.clear();

    auto stream = [&](const Pair &pair, uint32_t phase, uint32_t substep) {
        if (!emitEvents || (pair.trigger && !policy.triggers))
            return;
        ContactEvent e{};
        Identity(e, pair, identity, substep);
        e.type = Type(pair.trigger, phase);
        e.contactPoint = pair.position;
        e.contactNormal = pair.normal;
        e.relativeVelocity = pair.relativeVelocity;
        e.feature = pair.feature;
        if (phase != 2)
            e.contactSeparation = pair.separation;
        output->events.push_back(e);
    };

    auto tryRecordOrderedUnique = [](auto &vec, size_t sortedPrefix, size_t &cursor, const auto &key) -> bool {
        while (cursor < sortedPrefix && vec[cursor] < key)
            ++cursor;
        if (cursor < sortedPrefix && vec[cursor] == key)
            return false;
        vec.push_back(key);
        return true;
    };

    auto callbacks = [&](const std::vector<PairEntry> &after, bool actualFrame, bool fromCachedBefore) {
        m_cbAfterIndices.clear();
        if (!emitCallbacks)
            return;
        m_cbBeforeScratch.clear();
        if (fromCachedBefore) {
            m_cbBeforeScratch.reserve(m_cachedCbIndices.size());
            for (const auto &[cbKey, pairIdx] : m_cachedCbIndices) {
                if (policy.Observes(cbKey.first, cbKey.second, cbKey.trigger))
                    m_cbBeforeScratch.emplace_back(cbKey, &pairs[pairIdx].pair);
            }
        } else {
            m_cbBeforeScratch.reserve(m_observedBefore.size());
            for (const auto *entry : m_observedBefore) {
                if (wantsCallback(entry->pair))
                    m_cbBeforeScratch.emplace_back(entry->pair.CallbackKey(), &entry->pair);
            }
            const auto cbBeforeLess = [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; };
            const auto cbBeforeEq = [](const auto &lhs, const auto &rhs) { return lhs.first == rhs.first; };
            if (!std::is_sorted(m_cbBeforeScratch.begin(), m_cbBeforeScratch.end(), cbBeforeLess))
                std::stable_sort(m_cbBeforeScratch.begin(), m_cbBeforeScratch.end(), cbBeforeLess);
            m_cbBeforeScratch.erase(std::unique(m_cbBeforeScratch.begin(), m_cbBeforeScratch.end(), cbBeforeEq),
                                    m_cbBeforeScratch.end());
        }
        if (m_cbBeforeScratch.empty() && after.empty())
            return;

        m_cbAfterIndices.reserve(after.size());
        for (size_t idx = 0; idx < after.size(); ++idx) {
            if (wantsCallback(after[idx].pair))
                m_cbAfterIndices.emplace_back(after[idx].pair.CallbackKey(), idx);
        }

        const auto cbAfterLess = [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; };
        const auto cbAfterEq = [](const auto &lhs, const auto &rhs) { return lhs.first == rhs.first; };
        if (!std::is_sorted(m_cbAfterIndices.begin(), m_cbAfterIndices.end(), cbAfterLess)) {
            std::sort(m_cbAfterIndices.begin(), m_cbAfterIndices.end(), [](const auto &lhs, const auto &rhs) {
                if (lhs.first != rhs.first)
                    return lhs.first < rhs.first;
                return lhs.second < rhs.second;
            });
        }
        m_cbAfterIndices.erase(std::unique(m_cbAfterIndices.begin(), m_cbAfterIndices.end(), cbAfterEq),
                               m_cbAfterIndices.end());

        // Emit exits first, then enters/stays in ascending CallbackKey order to match std::map order.
        if ((activeReceiverMask & (CollisionExitInterest | TriggerExitInterest)) != 0) {
            size_t i = 0, j = 0;
            while (i < m_cbBeforeScratch.size()) {
                const auto &keyA = m_cbBeforeScratch[i].first;
                while (j < m_cbAfterIndices.size() && m_cbAfterIndices[j].first < keyA)
                    ++j;
                if (j >= m_cbAfterIndices.size() || m_cbAfterIndices[j].first != keyA) {
                    const auto exitType = Type(m_cbBeforeScratch[i].second->trigger, 2);
                    if ((activeReceiverMask & ContactEventInterestBit(exitType)) != 0)
                        Receivers(*output, policy, *m_cbBeforeScratch[i].second, exitType);
                }
                ++i;
            }
        }

        const size_t stayedPrefix = m_stayedScratch.size();
        size_t stayedCursor = 0;
        size_t i = 0;
        size_t j = 0;
        while (j < m_cbAfterIndices.size()) {
            const auto &[keyB, afterIdx] = m_cbAfterIndices[j];
            const Pair *pairB = &after[afterIdx].pair;
            while (i < m_cbBeforeScratch.size() && m_cbBeforeScratch[i].first < keyB)
                ++i;
            if (i >= m_cbBeforeScratch.size() || m_cbBeforeScratch[i].first != keyB) {
                const auto enterType = Type(pairB->trigger, 0);
                if ((activeReceiverMask & ContactEventInterestBit(enterType)) != 0)
                    Receivers(*output, policy, *pairB, enterType);
                if (multiSubstep)
                    tryRecordOrderedUnique(m_stayedScratch, stayedPrefix, stayedCursor, keyB);
            } else if (actualFrame &&
                       (!multiSubstep || tryRecordOrderedUnique(m_stayedScratch, stayedPrefix, stayedCursor, keyB))) {
                const auto stayType = Type(pairB->trigger, 1);
                if ((activeReceiverMask & ContactEventInterestBit(stayType)) != 0)
                    Receivers(*output, policy, *pairB, stayType);
            }
            ++j;
        }
        if (stayedPrefix > 0 && m_stayedScratch.size() > stayedPrefix)
            std::inplace_merge(m_stayedScratch.begin(), m_stayedScratch.begin() + static_cast<ptrdiff_t>(stayedPrefix),
                               m_stayedScratch.end());
    };

    for (uint32_t substep = 0; substep < substeps; ++substep) {
        auto frame = readFrame(substep);
        // Read impulse samples in the same canonical pair order as stream events.
        const auto manifoldLess = [](const Manifold &a, const Manifold &b) {
            return CanonicalKey(a) < CanonicalKey(b);
        };
        m_orderScratch.clear();
        if (!std::is_sorted(frame.manifolds.begin(), frame.manifolds.end(), manifoldLess)) {
            m_orderScratch.reserve(frame.manifolds.size());
            for (uint32_t i = 0; i < static_cast<uint32_t>(frame.manifolds.size()); ++i) {
                const auto key = CanonicalKey(frame.manifolds[i]);
                m_orderScratch.push_back({key.first, key.second.body, i});
            }
            // Many bodies can share the floor. Compare the complete canonical
            // first endpoint and second body without chasing either manifold.
            std::sort(m_orderScratch.begin(), m_orderScratch.end(),
                      [&frame](const OrderEntry &lhs, const OrderEntry &rhs) {
                          if (lhs.first != rhs.first)
                              return lhs.first < rhs.first;
                          if (lhs.secondBody != rhs.secondBody)
                              return lhs.secondBody < rhs.secondBody;
                          const auto ka = CanonicalKey(frame.manifolds[lhs.index]);
                          const auto kb = CanonicalKey(frame.manifolds[rhs.index]);
                          if (ka != kb)
                              return ka < kb;
                          return lhs.index < rhs.index;
                      });
        }
        m_currScratch.clear();
        m_currScratch.reserve(frame.manifolds.size());
        uint32_t nextPointIndex = 0;
        for (size_t i = 0; i < frame.manifolds.size(); ++i) {
            auto &manifold = frame.manifolds[m_orderScratch.empty() ? i : m_orderScratch[i].index];
            const auto offset = manifold.pointOffset;
            if (manifold.a.body == manifold.b.body || !manifold.pointCount || offset > frame.points.size() ||
                manifold.pointCount > frame.points.size() - offset)
                throw std::runtime_error("Invalid contact pair");
            const auto key = CanonicalKey(manifold);
            if (!frame.policyVerified &&
                !policy.Observes(manifold.a.SurfaceKey(), manifold.b.SurfaceKey(), manifold.trigger))
                throw std::runtime_error("Unrequested contact pair");
            // One substep can revisit a pair. Its lifecycle uses the first manifold;
            // each later solved point keeps its own direction, impulse and order.
            const bool firstManifold = m_currScratch.empty() || m_currScratch.back().key != key;
            if (firstManifold)
                nextPointIndex = 0;

            const bool reverse = manifold.a.Key() != key.first;
            const auto orient = [reverse](const glm::vec3 &value) { return reverse ? -value : value; };
            const auto &first = frame.points[offset];
            Pair pair{std::move(reverse ? manifold.b : manifold.a),
                      std::move(reverse ? manifold.a : manifold.b),
                      manifold.trigger,
                      first.position,
                      orient(first.normal),
                      orient(first.relativeVelocity),
                      first.feature,
                      first.separation};
            if (policy.impulses && !manifold.trigger)
                for (uint32_t i = 0; i < manifold.pointCount; ++i) {
                    const auto &point = frame.points[offset + i];
                    if (!point.hasSolvedImpulse)
                        continue;
                    ContactImpulse impulse;
                    Identity(impulse, pair, identity, substep);
                    impulse.feature = point.feature;
                    impulse.pointIndex = nextPointIndex + i;
                    impulse.contactPoint = point.position;
                    impulse.contactNormal = orient(point.normal);
                    impulse.impulse = orient(point.impulse);
                    output->impulses.push_back(impulse);
                }
            nextPointIndex += manifold.pointCount;
            if (firstManifold)
                m_currScratch.push_back({key, std::move(pair)});
        }

        if (useStationaryRetention) {
            bool topologyUnchanged = m_hasCachedCbIndices;
            if (topologyUnchanged) {
                size_t oldIdx = 0, newIdx = 0;
                while (oldIdx < pairs.size() || newIdx < m_currScratch.size()) {
                    if (oldIdx < pairs.size() && newIdx < m_currScratch.size() &&
                        pairs[oldIdx].key == m_currScratch[newIdx].key) {
                        ++oldIdx;
                        ++newIdx;
                    } else if (newIdx < m_currScratch.size() &&
                               (oldIdx == pairs.size() || m_currScratch[newIdx].key < pairs[oldIdx].key)) {
                        topologyUnchanged = false;
                        break;
                    } else {
                        const auto &prior = pairs[oldIdx].pair;
                        if (!policy.Observes(prior.a.SurfaceKey(), prior.b.SurfaceKey(), prior.trigger) ||
                            !stationaryPairFn(stationaryContext, prior.a.body, prior.b.body)) {
                            topologyUnchanged = false;
                            break;
                        }
                        ++oldIdx;
                    }
                }
            }
            if (topologyUnchanged) {
                size_t pIdx = 0;
                for (auto &fresh : m_currScratch) {
                    while (pIdx < pairs.size() && pairs[pIdx].key < fresh.key)
                        ++pIdx;
                    if (pIdx < pairs.size() && pairs[pIdx].key == fresh.key)
                        pairs[pIdx].pair = std::move(fresh.pair);
                }
                batch = std::move(output);
                receiverCursor = 0;
                return;
            }
            m_prevScratch.clear();
            m_prevScratch.reserve(pairs.size() + m_currScratch.size());
            size_t pIdx = 0, cIdx = 0;
            while (pIdx < pairs.size() || cIdx < m_currScratch.size()) {
                if (pIdx < pairs.size() && cIdx < m_currScratch.size() && pairs[pIdx].key == m_currScratch[cIdx].key) {
                    m_prevScratch.push_back(std::move(m_currScratch[cIdx]));
                    ++pIdx;
                    ++cIdx;
                } else if (cIdx < m_currScratch.size() &&
                           (pIdx == pairs.size() || m_currScratch[cIdx].key < pairs[pIdx].key)) {
                    m_prevScratch.push_back(std::move(m_currScratch[cIdx]));
                    ++cIdx;
                } else {
                    const auto &prior = pairs[pIdx].pair;
                    if (policy.Observes(prior.a.SurfaceKey(), prior.b.SurfaceKey(), prior.trigger) &&
                        stationaryPairFn(stationaryContext, prior.a.body, prior.b.body)) {
                        m_prevScratch.push_back(pairs[pIdx]);
                    }
                    ++pIdx;
                }
            }
            m_currScratch.swap(m_prevScratch);
        }

        if (emitEvents) {
            size_t i = 0, j = 0;
            while (i < m_observedBefore.size()) {
                const auto &prior = *m_observedBefore[i];
                const auto &keyA = prior.key;
                while (j < m_currScratch.size() && m_currScratch[j].key < keyA)
                    ++j;
                if (j >= m_currScratch.size() || m_currScratch[j].key != keyA)
                    stream(prior.pair, 2, substep);
                ++i;
            }
            const size_t rawStayedPrefix = m_rawStayedScratch.size();
            size_t rawStayedCursor = 0;
            i = 0;
            j = 0;
            while (j < m_currScratch.size()) {
                const auto &[keyB, pairB] = m_currScratch[j];
                while (i < m_observedBefore.size() && m_observedBefore[i]->key < keyB)
                    ++i;
                if (i >= m_observedBefore.size() || m_observedBefore[i]->key != keyB) {
                    stream(pairB, 0, substep);
                    if (multiSubstep)
                        tryRecordOrderedUnique(m_rawStayedScratch, rawStayedPrefix, rawStayedCursor, keyB);
                } else if (!multiSubstep ||
                           tryRecordOrderedUnique(m_rawStayedScratch, rawStayedPrefix, rawStayedCursor, keyB)) {
                    stream(pairB, 1, substep);
                }
                ++j;
            }
            if (rawStayedPrefix > 0 && m_rawStayedScratch.size() > rawStayedPrefix)
                std::inplace_merge(m_rawStayedScratch.begin(),
                                   m_rawStayedScratch.begin() + static_cast<ptrdiff_t>(rawStayedPrefix),
                                   m_rawStayedScratch.end());
        }

        callbacks(m_currScratch, true, substep == 0 && useCachedCbBefore);
        m_observedBefore.clear();
        if (substep + 1 < substeps) {
            m_prevScratch.swap(m_currScratch);
            m_observedBefore.reserve(m_prevScratch.size());
            for (const auto &entry : m_prevScratch)
                m_observedBefore.push_back(&entry);
        }
    }
    pairs.swap(m_currScratch);
    if (!multiSubstep && emitCallbacks && !filterCallbacks) {
        m_cachedCbIndices.swap(m_cbAfterIndices);
        m_hasCachedCbIndices = true;
    } else {
        m_cachedCbIndices.clear();
        m_hasCachedCbIndices = false;
    }
    batch = std::move(output);
    receiverCursor = 0;
}
size_t State::Dispatch(RuntimeWorld &world)
{
    if (dispatching)
        throw std::logic_error("Contact callbacks cannot reenter delivery");
    const auto retained = batch;
    if (!retained)
        return 0;
    const WorldExecutionScope ownerScope(&world);
    const auto epoch = retained->identity.simulationEpoch;
    const auto admittedState = SceneManager::Instance().GetSimulationState();
    if (world.id != retained->identity.worldId || world.simulation.simulationEpoch != epoch) {
        Close();
        return 0;
    }
    struct Guard
    {
        bool &v;
        explicit Guard(bool &x) : v(x)
        {
            v = true;
        }
        ~Guard()
        {
            v = false;
        }
    } guard(dispatching);
    const auto live = [&world](const Component *component) {
        const auto *object = component ? component->GetGameObject() : nullptr;
        return object && !component->IsDestroyed() && !component->IsBeingDestroyed() && object->IsActiveInHierarchy() &&
               object->GetScene() && object->GetScene()->GetRuntimeWorld() == &world &&
               !object->GetScene()->IsPendingDestroy(object);
    };
    size_t delivered = 0;
    while (batch == retained && receiverCursor < retained->deliveries.size() &&
           world.simulation.simulationEpoch == epoch && world.simulation.isPlaying &&
           SceneManager::Instance().GetSimulationState() == admittedState) {
        const auto &d =
            retained->deliveries[receiverCursor++]; // Consume before user code, including throwing callbacks.
        auto *component = d.receiver.GetComponent();
        if (!live(component))
            continue;
        // A preceding callback may retire either member of a compound pair.
        // An inactive collider can still report Exit, but never pass a dead
        // handle (or its replacement) to a script expecting a live collider.
        auto *other = d.other.GetCollider();
        auto *surface = d.surface.GetComponent();
        const bool exiting = d.type == ContactEventType::CollisionExit || d.type == ContactEventType::TriggerExit;
        if (!surface || !other || (!exiting && (!live(other) || !live(surface))))
            continue;
        CollisionInfo info;
        info.target = d.other;
        info.bodyTarget = d.otherBody;
        info.collider = other;
        info.gameObject = d.other.GetGameObject();
        info.contactPoint = d.position;
        info.contactNormal = d.normal;
        info.relativeVelocity = d.relativeVelocity;
        ++delivered;
        switch (d.type) {
        case ContactEventType::CollisionEnter:
            component->OnCollisionEnter(info);
            break;
        case ContactEventType::CollisionStay:
            component->OnCollisionStay(info);
            break;
        case ContactEventType::CollisionExit:
            component->OnCollisionExit(info);
            break;
        case ContactEventType::TriggerEnter:
            component->OnTriggerEnter(info.collider);
            break;
        case ContactEventType::TriggerStay:
            component->OnTriggerStay(info.collider);
            break;
        case ContactEventType::TriggerExit:
            component->OnTriggerExit(info.collider);
            break;
        }
    }
    return delivered;
}
void State::Close() noexcept
{
    batch.reset();
    pairs.clear();
    m_cachedCbIndices.clear();
    m_hasCachedCbIndices = false;
    receiverCursor = 0;
}
const std::vector<ContactEvent> &State::Events() const
{
    static const std::vector<ContactEvent> empty;
    return batch ? batch->events : empty;
}
const std::vector<ContactImpulse> &State::Impulses() const
{
    static const std::vector<ContactImpulse> empty;
    return batch ? batch->impulses : empty;
}
} // namespace infernux
