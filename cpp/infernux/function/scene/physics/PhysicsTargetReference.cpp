#include "PhysicsTargetReference.h"

#include <function/scene/Collider.h>
#include <function/scene/GameObject.h>
#include <function/scene/Transform.h>
#include <function/scene/WorldStoreBundle.h>

namespace infernux
{
namespace
{
Component *ResolveFromRegistry(const std::weak_ptr<const ComponentRegistry> &weakReg, uint64_t id, uint64_t generation)
{
    if (id == 0 || generation == 0)
        return nullptr;
    if (const auto reg = weakReg.lock()) {
        const auto it = reg->entries.find(id);
        if (it != reg->entries.end() && it->second && it->second->GetLifetimeGeneration() == generation)
            return it->second;
    }
    return nullptr;
}
} // namespace

thread_local const PhysicsTargetReference::RetainedOwnerScope *PhysicsTargetReference::RetainedOwnerScope::s_current =
    nullptr;

PhysicsTargetReference::RetainedOwnerScope::RetainedOwnerScope(const Transform &provisional, const Transform &retained,
                                                               uint64_t retainedId) noexcept
    : m_previous(s_current), m_provisional(provisional), m_retained(retained), m_retainedId(retainedId)
{
    s_current = this;
}

PhysicsTargetReference::RetainedOwnerScope::~RetainedOwnerScope()
{
    s_current = m_previous;
}

PhysicsTargetReference::PhysicsTargetReference(const Component *component)
{
    if (!component)
        return;
    const auto *target = component->GetGameObject() ? component->GetGameObject()->GetTransform() : nullptr;
    const auto *scope = RetainedOwnerScope::s_current;
    const bool retainedOwner = scope && target == &scope->m_provisional;
    const bool ownerIsComponent = retainedOwner && component == target;
    if (retainedOwner)
        target = &scope->m_retained;
    if (ownerIsComponent)
        component = target;
    const auto &registry = component->GetRegistry();
    m_registry = registry;
    m_componentId = ownerIsComponent ? scope->m_retainedId : component->GetComponentID();
    m_componentGeneration = component->GetLifetimeGeneration();
    if (target && target->GetRegistry()) {
        const auto &ownerRegistry = target->GetRegistry();
        if (ownerRegistry != registry)
            m_ownerRegistry = ownerRegistry;
        m_ownerTransformId = retainedOwner ? scope->m_retainedId : target->GetComponentID();
        m_ownerTransformGeneration = target->GetLifetimeGeneration();
    }
}

bool PhysicsTargetReference::MatchesLiveComponent(const Component &live) const noexcept
{
    if (RetainedOwnerScope::s_current)
        return SameComponentIdentity(PhysicsTargetReference(&live));
    const auto &registry = live.GetRegistry();
    return m_componentGeneration == live.GetLifetimeGeneration() && m_componentId == live.GetComponentID() &&
           !m_registry.owner_before(registry) && !registry.owner_before(m_registry);
}

Component *PhysicsTargetReference::GetComponent() const
{
    return ResolveFromRegistry(m_registry, m_componentId, m_componentGeneration);
}

Collider *PhysicsTargetReference::GetCollider() const
{
    return dynamic_cast<Collider *>(GetComponent());
}

GameObject *PhysicsTargetReference::GetGameObject() const
{
    // An expired distinct registry still carries its weak owner identity.
    const std::weak_ptr<const ComponentRegistry> empty;
    const bool distinctOwner = m_ownerRegistry.owner_before(empty) || empty.owner_before(m_ownerRegistry);
    const auto &registry = distinctOwner ? m_ownerRegistry : m_registry;
    Component *transform = ResolveFromRegistry(registry, m_ownerTransformId, m_ownerTransformGeneration);
    return transform ? transform->GetGameObject() : nullptr;
}
} // namespace infernux
