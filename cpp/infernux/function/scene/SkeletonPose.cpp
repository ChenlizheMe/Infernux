#include "GameObject.h"
#include "Rigidbody.h"
#include "Scene.h"
#include "SkeletonInstance.h"
#include "SkeletonPhysicsPoseRead.h"
#include "Transform.h"
#include "physics/PhysicsWorld.h"
#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{
TransformECSStore &SkeletonPhysicsPoseRead::Prepare(const std::vector<Transform *> &transforms, Space space)
{
    auto &store = TransformECSStore::Instance();
    if (!store.IsPhysicsPoseReadSuppressed())
        PhysicsWorld::Instance().PrepareCpuPoseReads(transforms, space == Space::World);
    return store;
}

bool SkeletonInstance::HasSubtreeRigidbody() const
{
    const auto *root = GetGameObject();
    const auto *scene = root ? root->GetScene() : nullptr;
    if (!scene)
        return false;
    if (const auto *world = scene->GetRuntimeWorld();
        world && PhysicsECSStore::Instance().GetAliveRigidbodyCount(*world) == 0)
        return false;
    const uint64_t structureVer = scene->GetStructureVersion();
    const uint64_t componentVer = scene->GetComponentLifetimeVersion();
    if (m_physicsCheckWorldId == scene->GetWorldId() && m_physicsCheckStructureVersion == structureVer &&
        m_physicsCheckComponentVersion == componentVer) {
        return m_cachedHasSubtreeRigidbody;
    }
    bool subtreeHasBody = false;
    const auto visit = [&](auto &&self, const GameObject *object) -> void {
        if (subtreeHasBody || !object)
            return;
        if (object->GetAllComponents().size() > 1 && object->GetComponent<Rigidbody>() != nullptr) {
            subtreeHasBody = true;
            return;
        }
        for (const auto &child : object->GetChildren()) {
            if (child)
                self(self, child.get());
        }
    };
    visit(visit, root);
    bool ancestorHasBody = false;
    for (const auto *parent = root ? root->GetParent() : nullptr; parent; parent = parent->GetParent()) {
        if (parent->GetAllComponents().size() > 1 && parent->GetComponent<Rigidbody>() != nullptr) {
            ancestorHasBody = true;
            break;
        }
    }
    m_physicsCheckWorldId = scene->GetWorldId();
    m_physicsCheckStructureVersion = structureVer;
    m_physicsCheckComponentVersion = componentVer;
    m_cachedHasSubtreeRigidbody = subtreeHasBody;
    m_cachedHasAncestorRigidbody = ancestorHasBody;
    return subtreeHasBody;
}

bool SkeletonInstance::HasPhysicsPoseDependency() const
{
    if (HasSubtreeRigidbody())
        return true;
    return m_cachedHasAncestorRigidbody;
}

std::vector<Transform *> SkeletonInstance::GetPhysicsControlledTransforms() const
{
    auto *root = GetGameObject();
    std::vector<Transform *> transforms;
    auto *scene = root ? root->GetScene() : nullptr;
    if (!m_model || !scene || !scene->IsPlaying() || !root->IsActiveInHierarchy())
        return transforms;
    if (!HasSubtreeRigidbody())
        return transforms;
    const auto visit = [&](auto &&self, GameObject *object) -> void {
        if (object->GetAllComponents().size() > 1) {
            if (auto *body = object->GetComponent<Rigidbody>();
                body && body->IsEnabled() && !body->IsKinematic() && body->GetParticipatingBodyId() != 0xFFFFFFFF)
                transforms.push_back(object->GetTransform());
        }
        for (const auto &child : object->GetChildren()) {
            if (child && child->IsActive())
                self(self, child.get());
        }
    };
    visit(visit, root);
    return transforms;
}

bool SkeletonInstance::PhysicsControlsPose() const
{
    return !GetPhysicsControlledTransforms().empty();
}

void SkeletonInstance::CaptureAnimationPose()
{
    EnsureBindings();
    SkeletonPhysicsPoseRead reading(m_registeredBones, SkeletonPhysicsPoseRead::Space::Local);
    m_animationPose.clear();
    m_animationPose.reserve(m_nodes.size());
    for (size_t index = 0; index < m_nodes.size(); ++index) {
        const auto *bone = ResolveBoundBone(index);
        m_animationPose.push_back({bone->GetLocalPosition(), bone->GetLocalRotation(), bone->GetLocalScale()});
    }
}

void SkeletonInstance::ApplySampledPose(const EvaluatedSkinPose &pose)
{
    ApplySampledLocalPoses(pose.localPoses);
}

void SkeletonInstance::ApplySampledLocalPoses(const std::vector<SkinnedNodePose> &localPoses)
{
    EnsureBindings();
    if (localPoses.size() != m_nodes.size())
        throw std::invalid_argument("Sampled pose must contain this skeleton's complete node layout");
    m_animationPose = localPoses;
    const float scale = m_model->scaleFactor;
    if (scale != 1.0f) {
        for (auto &local : m_animationPose)
            local.translation *= scale;
    }
    ApplyAnimationPose();
}

void SkeletonInstance::ApplyAnimationPose()
{
    EnsureBindings();
    if (!HasAnimationPose())
        throw std::logic_error("Skeleton has no animation target; sample or capture a pose first");

    const auto controlledTransforms = GetPhysicsControlledTransforms();
    SkeletonPhysicsPoseRead reading(controlledTransforms, SkeletonPhysicsPoseRead::Space::World);
    if (controlledTransforms.empty()) {
        const size_t boneCount = m_nodes.size();
        if (boneCount == 0)
            return;
        static thread_local std::vector<Transform *> bonesScratch;
        static thread_local std::vector<glm::vec3> posScratch;
        static thread_local std::vector<glm::quat> rotScratch;
        static thread_local std::vector<glm::vec3> scaleScratch;
        bonesScratch.resize(boneCount);
        posScratch.resize(boneCount);
        rotScratch.resize(boneCount);
        scaleScratch.resize(boneCount);
        TransformECSStore *sharedStore = nullptr;
        bool singleStore = true;
        for (size_t index = 0; index < boneCount; ++index) {
            Transform *bone = ResolveBoundBone(index);
            bonesScratch[index] = bone;
            const auto &local = m_animationPose[index];
            posScratch[index] = local.translation;
            rotScratch[index] = local.rotation;
            scaleScratch[index] = local.scale;
            if (bone) {
                if (!sharedStore)
                    sharedStore = &bone->Store();
                else if (&bone->Store() != sharedStore)
                    singleStore = false;
            }
        }
        if (singleStore && sharedStore) {
            sharedStore->ApplySkeletonLocalPoses(bonesScratch.data(), posScratch.data(), rotScratch.data(),
                                                 scaleScratch.data(), boneCount);
            return;
        }
        for (size_t index = 0; index < boneCount; ++index) {
            auto *bone = bonesScratch[index];
            const auto &local = m_animationPose[index];
            bone->SetLocalPosition(local.translation);
            bone->SetLocalRotation(local.rotation);
            bone->SetLocalScale(local.scale);
        }
        return;
    }

    struct PhysicalPose
    {
        Transform *transform;
        glm::vec3 position;
        glm::quat rotation;
    };
    std::vector<PhysicalPose> physical;
    physical.reserve(controlledTransforms.size());
    std::unordered_set<Transform *> controlled, physicalScale;
    controlled.reserve(controlledTransforms.size());
    // Capture the already presented world pose, including sleeping bodies and
    // frames without a solver step. This also retains explicit earlier script
    // edits. Animation must not turn these values into a teleport or a wake-up.
    for (auto *transform : controlledTransforms) {
        physical.push_back({transform, transform->GetPosition(), transform->GetWorldRotation()});
        controlled.insert(transform);
        for (auto *object = transform->GetGameObject(); object; object = object->GetParent()) {
            physicalScale.insert(object->GetTransform());
            if (object == GetGameObject())
                break;
        }
    }
    for (size_t index = 0; index < m_nodes.size(); ++index) {
        auto *bone = ResolveBoundBone(index);
        const auto &local = m_animationPose[index];
        if (!controlled.count(bone)) {
            bone->SetLocalPosition(local.translation);
            bone->SetLocalRotation(local.rotation);
        }
        // Physical dimensions remain authored. An animated helper scale must
        // not silently resize descendant collision shapes or their inertia.
        if (!physicalScale.count(bone))
            bone->SetLocalScale(local.scale);
    }
    // Hierarchy traversal above is parent-first. Restore full world rotations
    // even for FreezeRotation bodies; locking the solver is not animation ownership.
    for (const auto &pose : physical)
        pose.transform->ApplyWorldPoseFromPhysics(pose.position, pose.rotation, true);
}

std::vector<glm::mat4> SkeletonInstance::GetAnimationWorldMatrices() const
{
    EnsureBindings();
    if (!HasAnimationPose())
        throw std::logic_error("Skeleton has no animation target; sample or capture a pose first");
    std::vector<glm::mat4> matrices;
    matrices.reserve(m_nodes.size());
    const auto root = GetGameObject()->GetTransform()->GetWorldMatrix();
    for (size_t index = 0; index < m_nodes.size(); ++index) {
        const auto &pose = m_animationPose[index];
        glm::mat4 local = glm::mat4_cast(pose.rotation);
        local[0] *= pose.scale.x;
        local[1] *= pose.scale.y;
        local[2] *= pose.scale.z;
        local[3] = glm::vec4(pose.translation, 1.0f);
        const int parent = m_model->skeleton.nodes[index].parent;
        matrices.push_back((parent < 0 ? root : matrices[parent]) * local);
    }
    return matrices;
}

std::vector<glm::quat> SkeletonInstance::GetAnimationWorldRotations() const
{
    EnsureBindings();
    if (!HasAnimationPose())
        throw std::logic_error("Skeleton has no animation target; sample or capture a pose first");
    std::vector<glm::quat> rotations;
    rotations.reserve(m_nodes.size());
    const auto root = GetGameObject()->GetTransform()->GetWorldRotation();
    for (size_t index = 0; index < m_nodes.size(); ++index) {
        const int parent = m_model->skeleton.nodes[index].parent;
        rotations.push_back(glm::normalize((parent < 0 ? root : rotations[parent]) * m_animationPose[index].rotation));
    }
    return rotations;
}

void SkeletonInstance::AlignAnimationRoot(Transform *physicalRoot, const glm::vec3 &physicalPosition,
                                          const glm::quat &physicalRotation)
{
    EnsureBindings();
    for (size_t index = 0; index < m_nodes.size(); ++index)
        (void)ResolveBoundBone(index);
    const auto found = std::find(m_registeredBones.begin(), m_registeredBones.end(), physicalRoot);
    if (found == m_registeredBones.end() || !HasAnimationPose())
        return;
    // An independent dynamic owner keeps its own pose authority. Otherwise
    // relocating the origin is an ordinary authored move, including any root collider.
    if (auto *body = GetGameObject()->GetComponent<Rigidbody>();
        body && body->IsEnabled() && !body->IsKinematic() && body->GetParticipatingBodyId() != 0xFFFFFFFF)
        return;
    const auto controlledTransforms = GetPhysicsControlledTransforms();
    auto dependencies = controlledTransforms;
    dependencies.push_back(physicalRoot);
    dependencies.push_back(GetGameObject()->GetTransform());
    SkeletonPhysicsPoseRead reading(dependencies, SkeletonPhysicsPoseRead::Space::World);
    // Use the actually applied target, including authored scales preserved for
    // independent physical attachments, rather than the unconstrained sample.
    const auto delta = glm::normalize(physicalRotation * glm::conjugate(physicalRoot->GetWorldRotation()));
    auto *owner = GetGameObject()->GetTransform();
    const auto rotation = glm::normalize(delta * owner->GetWorldRotation());
    // Moving the character origin must not move independent dynamic attachments
    // or nested characters. Preserve their presented poses before changing the owner.
    struct PhysicalPose
    {
        Transform *transform;
        glm::vec3 position;
        glm::quat rotation;
    };
    std::vector<PhysicalPose> physical;
    for (auto *transform : controlledTransforms)
        physical.push_back({transform, transform->GetPosition(), transform->GetWorldRotation()});
    owner->SetRotation(rotation);
    // Evaluate the real hierarchy after rotation: under a nonuniformly scaled
    // ancestor its point offsets do not transform as a free rigid body.
    owner->SetPosition(owner->GetPosition() + physicalPosition - physicalRoot->GetPosition());
    for (const auto &pose : physical)
        pose.transform->ApplyWorldPoseFromPhysics(pose.position, pose.rotation, true);
}
} // namespace infernux
