#pragma once

#include "GameObject.h"
#include "Scene.h"
#include "WorldUIProjection.h"
#include <array>
#include <core/math/RectLayoutTypes.h>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infernux
{

/// Inspect a Canvas branch only after a native structural edit. Unrelated
/// scene edits never force Python to rediscover the Canvas's controls.
class UIHierarchyDependencies
{
  public:
    explicit UIHierarchyDependencies(GameObject *root) : m_root(root->GetTransform()->GetECSHandle())
    {
    }

    uint64_t Poll()
    {
        auto &store = TransformECSStore::Instance();
        if (!store.IsValid(m_root))
            throw std::runtime_error("UI hierarchy outlived its Canvas owner");
        auto *root = store.GetOwner(m_root)->GetGameObject();
        auto *scene = root->GetScene();
        const auto version = scene ? scene->GetStructureVersion() : 0;
        if (scene && scene == m_scene && version == m_sceneVersion)
            return m_revision;
        m_current.clear();
        for (auto *parent = root->GetParent(); parent; parent = parent->GetParent())
            Append(parent);
        Visit(root);
        if (m_current != m_snapshot) {
            m_policyChanges.clear();
            bool topologyChanged = m_current.size() != m_snapshot.size();
            for (size_t index = 0; !topologyChanged && index < m_current.size(); ++index) {
                const auto &current = m_current[index];
                const auto &previous = m_snapshot[index];
                topologyChanged = current.identity != previous.identity || current.handle != previous.handle ||
                                  current.parent != previous.parent;
                if (current.enabled != previous.enabled)
                    m_policyChanges.push_back(current.object);
            }
            if (topologyChanged) {
                ++m_topologyRevision;
                m_policyChanges.clear();
            }
            m_snapshot.swap(m_current);
            ++m_revision;
        }
        m_scene = scene;
        m_sceneVersion = version;
        return m_revision;
    }

    uint64_t GetTopologyRevision() const noexcept
    {
        return m_topologyRevision;
    }

    uint64_t RectInputRevision()
    {
        Poll();
        auto &store = TransformECSStore::Instance();
        const auto sourceRevision = store.RectLayoutInputRevision();
        if (m_rectInputStore != &store || m_rectInputTopologyRevision != m_topologyRevision) {
            m_rectInputs.clear();
            for (const auto &entry : m_snapshot) {
                if (entry.identity == entry.object) {
                    const auto handle = entry.object->GetTransform()->GetECSHandle();
                    m_rectInputs.push_back({handle, store.RectLayoutInputRevision(handle)});
                }
            }
            m_rectInputStore = &store;
            m_rectInputTopologyRevision = m_topologyRevision;
            ++m_rectInputRevision;
        } else if (m_rectInputSourceRevision != sourceRevision) {
            bool changed = false;
            for (auto &entry : m_rectInputs) {
                const auto revision = store.RectLayoutInputRevision(entry.handle);
                changed |= entry.revision != revision;
                entry.revision = revision;
            }
            if (changed)
                ++m_rectInputRevision;
        }
        m_rectInputSourceRevision = sourceRevision;
        return m_rectInputRevision;
    }

    const std::vector<GameObject *> &GetPolicyChanges() const noexcept
    {
        return m_policyChanges;
    }

  private:
    struct Entry
    {
        const void *identity;
        ObjectHandle handle;
        const GameObject *parent;
        GameObject *object;
        bool enabled;

        bool operator==(const Entry &other) const
        {
            return identity == other.identity && handle == other.handle && parent == other.parent &&
                   enabled == other.enabled;
        }
    };

    struct RectInput
    {
        TransformECSStore::Handle handle;
        uint64_t revision;
    };

    void Append(GameObject *object)
    {
        m_current.push_back({object, object->GetHandle(), object->GetParent(), object, object->IsActive()});
        for (const auto &component : object->GetAllComponents())
            m_current.push_back({component.get(), component->GetHandle(), object, object, component->IsEnabled()});
    }

    void Visit(GameObject *object)
    {
        Append(object);
        for (const auto &child : object->GetChildren())
            Visit(child.get());
    }

    TransformECSStore::Handle m_root;
    Scene *m_scene = nullptr;
    uint64_t m_sceneVersion = 0;
    uint64_t m_revision = 0;
    uint64_t m_topologyRevision = 0;
    std::vector<Entry> m_current, m_snapshot;
    std::vector<GameObject *> m_policyChanges;
    const TransformECSStore *m_rectInputStore = nullptr;
    uint64_t m_rectInputTopologyRevision = 0;
    uint64_t m_rectInputSourceRevision = 0;
    uint64_t m_rectInputRevision = 0;
    std::vector<RectInput> m_rectInputs;
};

/// Geometry dependencies of a recorded UI command list. Retain ECS lifetime
/// handles, never Python wrappers or raw pointers to destroyed scene objects.
/// Python rebuilds membership on its existing scene/UI revision boundary.
class UITransformDependencies
{
  public:
    UITransformDependencies(const std::vector<GameObject *> &screen, const std::vector<GameObject *> &world)
    {
        m_entries.reserve(screen.size() + world.size());
        m_changedEntries.reserve(screen.size() + world.size());
        for (auto *object : screen)
            Add(object, false);
        for (auto *object : world)
            Add(object, true);
    }

    uint64_t Poll()
    {
        auto &store = TransformECSStore::Instance();
        const auto serial = store.GetGlobalTransformSerial();
        const bool checkPose = !m_initialized || serial != m_transformSerial;
        bool changed = !m_initialized;
        m_changedEntries.clear();
        for (uint32_t index = 0; index < m_entries.size(); ++index) {
            auto &entry = m_entries[index];
            bool entryChanged = !m_initialized;
            // Even an unchanged transform serial must not make an expired
            // generational handle safe to dereference.
            if (!store.IsValid(entry.handle))
                throw std::runtime_error("UI dependency membership outlived its Transform; rebuild the snapshot");
            auto *transform = store.GetOwner(entry.handle);
            const auto *layout = store.GetRectLayout(entry.handle);
            const auto layoutRevision = layout ? layout->revision : 0;
            if (layoutRevision != entry.layoutRevision) {
                // A viewport can restore a layout previously seen by this
                // consumer. Its new write revision does not change that rect.
                const auto spec = layout ? std::optional{layout->spec} : std::nullopt;
                entryChanged |= !(spec == entry.layout);
                entry.layout = spec;
                entry.layoutRevision = layoutRevision;
            }
            if (entry.world) {
                const int layer = transform->GetGameObject()->GetLayer();
                entryChanged |= layer != entry.layer;
                entry.layer = layer;
            }
            // Local UI poses do not resolve world matrices. Several local
            // edits can therefore share the same already-dirty serial; read
            // their three SoA values directly instead of treating that serial
            // as an all-mutations counter.
            // A fixed/update callback can query before deferred frame-cache
            // writes are committed to the SoA serial. Read that live pose too.
            if (!entry.world || checkPose || store.GetWorldMatrixDirty(entry.handle) || store.IsFrameCacheActive()) {
                glm::vec3 position;
                glm::quat rotation;
                glm::vec2 scale(1.0f);
                if (entry.world) {
                    position = transform->GetPosition();
                    rotation = transform->GetRotation();
                } else {
                    // Screen geometry uses only its own local XY scale, XY position and Z rotation.
                    const auto local = transform->GetLocalPosition();
                    position = {local.x, local.y, transform->GetLocalEulerAngles().z};
                    scale = glm::vec2(transform->GetLocalScale());
                    rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                }
                entryChanged |= position != entry.position || rotation != entry.rotation || scale != entry.scale;
                entry.position = position;
                entry.rotation = rotation;
                entry.scale = scale;
            }
            if (entryChanged) {
                changed = true;
                m_changedEntries.push_back(index);
            }
        }
        m_transformSerial = serial;
        m_initialized = true;
        if (changed)
            ++m_revision;
        return m_revision;
    }

    /// Changed indices from the last Poll, in screen-then-world input order.
    /// This is a publication delta, not a history retained across polls.
    const std::vector<uint32_t> &GetChangedEntries() const noexcept
    {
        return m_changedEntries;
    }

    // Shared by runtime input and editor picking. Return unbounded local
    // coordinates: a captured drag must continue beyond the element's quad.
    // UI layout owns pixel sizes; this batch only owns native scene geometry.
    std::vector<std::array<double, 3>> ProjectWorldRay(const glm::vec3 &origin, const glm::vec3 &direction,
                                                       uint32_t layerMask)
    {
        Poll();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double infinity = std::numeric_limits<double>::infinity();
        std::vector<std::array<double, 3>> result;
        result.reserve(m_entries.size());
        for (const auto &entry : m_entries) {
            if (!entry.world)
                continue;
            std::array<double, 3> hit{nan, nan, infinity};
            if ((layerMask & (uint32_t(1) << entry.layer)) != 0) {
                const auto inverse = glm::conjugate(glm::dquat(entry.rotation));
                const auto offset = inverse * (glm::dvec3(origin) - glm::dvec3(entry.position));
                const auto ray = inverse * glm::dvec3(direction);
                if (std::abs(ray.z) > 1e-7) {
                    const double distance = -offset.z / ray.z;
                    if (distance > 0.0)
                        hit = {offset.x + ray.x * distance, offset.y + ray.y * distance, distance};
                }
            }
            result.push_back(hit);
        }
        return result;
    }

    std::vector<std::array<double, 3>> ProjectWorldRayWithPolicies(const glm::vec3 &origin, const glm::vec3 &direction,
                                                                   uint32_t layerMask,
                                                                   const std::vector<uint8_t> &policies,
                                                                   const glm::mat4 &view, const glm::mat4 &projection,
                                                                   float viewportHeight)
    {
        Poll();
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        const auto infinity = std::numeric_limits<double>::infinity();
        const glm::mat4 viewProjection = projection * view;
        std::vector<std::array<double, 3>> result;
        result.reserve(policies.size());
        size_t worldIndex = 0;
        for (const auto &entry : m_entries) {
            if (!entry.world)
                continue;
            if (worldIndex >= policies.size())
                throw std::invalid_argument("World UI policy count does not match world dependencies");
            const uint8_t policy = policies[worldIndex++];
            std::array<double, 3> hit{nan, nan, infinity};
            if ((layerMask & (uint32_t(1) << entry.layer)) != 0) {
                glm::mat4 pose = glm::mat4_cast(entry.rotation);
                pose[3] = glm::vec4(entry.position, 1.0f);
                const glm::mat3 basis = WorldUIBasis(pose, view, (policy & WorldUIBillboard) != 0);
                const glm::dvec3 right(basis[0]), up(basis[1]);
                const glm::dvec3 normal = glm::cross(right, up);
                const double areaSquared = glm::dot(normal, normal);
                const glm::dvec3 delta = glm::dvec3(entry.position) - glm::dvec3(origin);
                const double denominator = glm::dot(normal, glm::dvec3(direction));
                if (areaSquared > 0.0 && std::abs(denominator) > 1e-7 * std::sqrt(areaSquared)) {
                    const double distance = glm::dot(normal, delta) / denominator;
                    if (distance > 0.0) {
                        double scale = 1.0;
                        if (policy & WorldUIConstantScreenSize)
                            scale =
                                double(WorldUIPixelScale(viewProjection, projection, entry.position, viewportHeight)) *
                                100.0;
                        if (scale > 1e-7) {
                            const glm::dvec3 offset =
                                glm::dvec3(origin) + glm::dvec3(direction) * distance - glm::dvec3(entry.position);
                            // Rendering retains scale/shear from an affine camera.
                            // Recover coordinates in that actual basis, rather
                            // than treating its axes as unit orthogonal vectors.
                            const double divisor = areaSquared * scale;
                            hit = {glm::dot(glm::cross(offset, up), normal) / divisor,
                                   glm::dot(glm::cross(right, offset), normal) / divisor, distance};
                        }
                    }
                }
            }
            result.push_back(hit);
        }
        if (worldIndex != policies.size())
            throw std::invalid_argument("World UI policy count does not match world dependencies");
        return result;
    }

  private:
    struct Entry
    {
        TransformECSStore::Handle handle;
        bool world;
        int layer = -1;
        uint64_t layoutRevision = 0;
        std::optional<ui::RectLayoutSpec> layout;
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec2 scale{1.0f};
    };

    void Add(GameObject *object, bool world)
    {
        if (!object)
            throw std::invalid_argument("UI geometry dependencies require an attached GameObject");
        m_entries.push_back({object->GetTransform()->GetECSHandle(), world});
    }

    std::vector<Entry> m_entries;
    std::vector<uint32_t> m_changedEntries;
    uint64_t m_transformSerial = 0;
    uint64_t m_revision = 0;
    bool m_initialized = false;
};

} // namespace infernux
