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

thread_local const PhysicsTargetReference::RetainedOwnerScope *
    PhysicsTargetReference::RetainedOwnerScope::s_current = nullptr;

PhysicsTargetReference::RetainedOwnerScope::RetainedOwnerScope(
    const Transform &provisional, const Transform &retained, uint64_t retainedId) noexcept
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
    m_registry = component->GetRegistry();
    m_componentId = ownerIsComponent ? scope->m_retainedId : component->GetComponentID();
    m_componentGeneration = component->GetLifetimeGeneration();
    if (target) {
        m_ownerRegistry = target->GetRegistry();
        m_ownerTransformId = retainedOwner ? scope->m_retainedId : target->GetComponentID();
        m_ownerTransformGeneration = target->GetLifetimeGeneration();
    }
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
    Component *transform = ResolveFromRegistry(m_ownerRegistry, m_ownerTransformId, m_ownerTransformGeneration);
    return transform ? transform->GetGameObject() : nullptr;
}
} // namespace infernux
