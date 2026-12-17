#include "InxSkinnedMesh.h"

#include <core/config/MathConstants.h>
#include <core/log/InxLog.h>

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/norm.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>

namespace infernux
{

namespace
{
static constexpr size_t kMaxGpuPaletteCacheEntries = 64;

static int64_t QuantizeSeconds(float seconds)
{
    return static_cast<int64_t>(std::llround(static_cast<double>(seconds) * 1000000.0));
}

static int32_t QuantizeUnitFloat(float value)
{
    return static_cast<int32_t>(std::llround(static_cast<double>(glm::clamp(value, 0.0f, 1.0f)) * 1000000.0));
}

static void HashCombine(size_t &seed, size_t value)
{
    seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
}

static glm::mat4 MakeTRS(const glm::vec3 &t, const glm::quat &r, const glm::vec3 &s)
{
    glm::mat4 m = glm::toMat4(r);
    m[0] *= s.x;
    m[1] *= s.y;
    m[2] *= s.z;
    m[3] = glm::vec4(t, 1.0f);
    return m;
}

template <typename T> static size_t FindKeySpan(const std::vector<std::pair<double, T>> &keys, double t)
{
    if (keys.size() < 2)
        return 0;

    const auto upper =
        std::upper_bound(keys.begin(), keys.end(), t, [](double time, const auto &key) { return time < key.first; });
    if (upper == keys.begin())
        return 0;
    if (upper == keys.end())
        return keys.size() - 2;
    return static_cast<size_t>(std::distance(keys.begin(), upper) - 1);
}

static glm::vec3 SampleVec3(const std::vector<std::pair<double, glm::vec3>> &keys, double t, const glm::vec3 &fallback)
{
    if (keys.empty())
        return fallback;
    if (keys.size() == 1)
        return keys[0].second;
    const size_t i = FindKeySpan(keys, t);
    const auto &a = keys[i];
    const auto &b = keys[i + 1];
    const double span = std::max(b.first - a.first, 1e-8);
    const float f = static_cast<float>((t - a.first) / span);
    return glm::mix(a.second, b.second, glm::clamp(f, 0.0f, 1.0f));
}

static glm::quat SampleQuat(const std::vector<std::pair<double, glm::quat>> &keys, double t, const glm::quat &fallback)
{
    if (keys.empty())
        return fallback;
    if (keys.size() == 1)
        return keys[0].second;
    const size_t i = FindKeySpan(keys, t);
    const auto &a = keys[i];
    const auto &b = keys[i + 1];
    const double span = std::max(b.first - a.first, 1e-8);
    const float f = static_cast<float>((t - a.first) / span);
    return glm::normalize(glm::slerp(a.second, b.second, glm::clamp(f, 0.0f, 1.0f)));
}

struct RootMotionPose
{
    glm::dvec3 translation{0.0};
    glm::dquat rotation{1.0, 0.0, 0.0, 0.0};
};

static RootMotionPose ComposeRootMotion(const RootMotionPose &a, const RootMotionPose &b)
{
    return {a.translation + a.rotation * b.translation, glm::normalize(a.rotation * b.rotation)};
}

static RootMotionPose RelativeRootMotion(const RootMotionPose &from, const RootMotionPose &to)
{
    const glm::dquat inverse = glm::conjugate(from.rotation);
    return {inverse * (to.translation - from.translation), glm::normalize(inverse * to.rotation)};
}

static RootMotionPose RootMotionPower(RootMotionPose cycle, uint64_t count)
{
    RootMotionPose result;
    // A long frame can cross many loops. Compose the exact cycle transform in
    // O(log(count)), including its rotated translation, rather than stepping
    // through loops or multiplying translation and rotation independently.
    while (count != 0) {
        if (count & 1u)
            result = ComposeRootMotion(result, cycle);
        count >>= 1u;
        if (count != 0)
            cycle = ComposeRootMotion(cycle, cycle);
    }
    return result;
}

static void DecomposeTRS(const glm::mat4 &m, glm::vec3 &t, glm::quat &r, glm::vec3 &s)
{
    t = glm::vec3(m[3]);
    s = glm::vec3(glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])));
    glm::mat3 rot(1.0f);
    if (s.x > kEpsilon)
        rot[0] = glm::vec3(m[0]) / s.x;
    if (s.y > kEpsilon)
        rot[1] = glm::vec3(m[1]) / s.y;
    if (s.z > kEpsilon)
        rot[2] = glm::vec3(m[2]) / s.z;
    // A quaternion can only encode a proper rotation. Keep reflections in a
    // deterministic scale axis, matching the importer's strict TRS convention.
    if (glm::determinant(rot) < 0.0f) {
        rot[0] = -rot[0];
        s.x = -s.x;
    }
    r = glm::normalize(glm::quat_cast(rot));
}

static SkinnedNodePose BindNodePose(const SkinnedRuntimeNode &node)
{
    SkinnedNodePose pose;
    DecomposeTRS(node.bindLocal, pose.translation, pose.rotation, pose.scale);
    return pose;
}

static void ApplyNodeTrack(SkinnedNodePose &pose, const SkinnedRuntimeAnimation &animation, size_t nodeIndex,
                           double timeTicks)
{
    if (nodeIndex >= animation.trackByNodeIndex.size())
        return;
    const int trackIndex = animation.trackByNodeIndex[nodeIndex];
    if (trackIndex < 0 || static_cast<size_t>(trackIndex) >= animation.tracks.size())
        return;
    const auto &track = animation.tracks[static_cast<size_t>(trackIndex)];
    pose.translation = SampleVec3(track.positions, timeTicks, pose.translation);
    pose.rotation = SampleQuat(track.rotations, timeTicks, pose.rotation);
    pose.scale = SampleVec3(track.scales, timeTicks, pose.scale);
}

static double ToAnimationTicks(const SkinnedRuntimeAnimation *anim, float seconds, bool loop)
{
    if (!anim)
        return 0.0;
    double tTicks = static_cast<double>(seconds) * anim->ticksPerSecond;
    if (anim->durationTicks > 0.0) {
        if (loop) {
            tTicks = std::fmod(tTicks, anim->durationTicks);
            if (tTicks < 0.0)
                tTicks += anim->durationTicks;
        } else {
            // Clamp so a finished non-looping clip holds its end pose instead
            // of wrapping back to frame 0 (fmod(duration, duration) == 0).
            tTicks = std::clamp(tTicks, 0.0, anim->durationTicks);
        }
    }
    return tTicks;
}

static SkinnedNodePose BlendNodePose(const SkinnedNodePose &a, const SkinnedNodePose &b, float weight)
{
    const float w = glm::clamp(weight, 0.0f, 1.0f);
    SkinnedNodePose pose;
    pose.translation = glm::mix(a.translation, b.translation, w);
    pose.rotation = glm::normalize(glm::slerp(a.rotation, b.rotation, w));
    pose.scale = glm::mix(a.scale, b.scale, w);
    return pose;
}

static constexpr std::array<std::string_view, 15> kRequiredHumanoidSlots = {
    "hips",
    "spine",
    "head",
    "left_upper_arm",
    "left_lower_arm",
    "left_hand",
    "right_upper_arm",
    "right_lower_arm",
    "right_hand",
    "left_upper_leg",
    "left_lower_leg",
    "left_foot",
    "right_upper_leg",
    "right_lower_leg",
    "right_foot",
};

static bool BuildHumanoidSlotTable(const InxSkinnedMesh &model, std::unordered_map<std::string, int> &slots,
                                   std::string *reason)
{
    const auto reject = [reason](std::string message) {
        if (reason)
            *reason = std::move(message);
        return false;
    };
    if (!model.skeleton.IsValid())
        return reject("humanoid skeleton hierarchy is invalid");
    if (!model.humanoid.IsValid())
        return reject("humanoid mapping or reference bind pose is invalid");
    slots.clear();
    slots.reserve(model.humanoid.bones.size());
    std::vector<bool> used(model.skeleton.nodes.size(), false);
    for (const auto &[slot, nodeIndex] : model.humanoid.bones) {
        if (slot.empty() || nodeIndex < 0 || static_cast<size_t>(nodeIndex) >= model.skeleton.nodes.size() ||
            used[static_cast<size_t>(nodeIndex)] || !slots.emplace(slot, nodeIndex).second)
            return reject("humanoid slot map contains duplicate or invalid node identity");
        used[static_cast<size_t>(nodeIndex)] = true;
    }
    for (const std::string_view required : kRequiredHumanoidSlots)
        if (slots.find(std::string(required)) == slots.end())
            return reject("humanoid slot map is missing required slot '" + std::string(required) + "'");
    return true;
}

} // namespace

float SkinnedRuntimeAnimation::DurationSeconds() const
{
    if (durationTicks <= 0.0 || ticksPerSecond <= 0.0)
        return 0.0f;
    return static_cast<float>(durationTicks / ticksPerSecond);
}

const std::vector<SkinnedNodePose> &Skeleton::GetBindLocalPoses() const
{
    const bool valid = m_bindPoseNodesData == nodes.data() && m_bindPoseNodesCount == nodes.size() &&
                       m_bindLocalPoses.size() == nodes.size() &&
                       (nodes.empty() ||
                        (m_firstBindLocal == nodes.front().bindLocal && m_lastBindLocal == nodes.back().bindLocal));
    if (!valid) {
        m_bindLocalPoses.resize(nodes.size());
        for (size_t index = 0; index < nodes.size(); ++index)
            m_bindLocalPoses[index] = BindNodePose(nodes[index]);
        m_bindPoseNodesData = nodes.data();
        m_bindPoseNodesCount = nodes.size();
        if (!nodes.empty()) {
            m_firstBindLocal = nodes.front().bindLocal;
            m_lastBindLocal = nodes.back().bindLocal;
        }
    }
    return m_bindLocalPoses;
}

RootMotionDelta InxSkinnedMesh::SampleRootMotionDelta(const std::string &takeName, float fromSeconds, float toSeconds,
                                                      bool loop) const
{
    if (!std::isfinite(fromSeconds) || !std::isfinite(toSeconds))
        throw std::invalid_argument("root motion sample times must be finite");
    RootMotionDelta delta;
    const auto *animation = FindAnimation(takeName);
    if (!animation || animation->rootMotionNodeIndex < 0 || animation->durationTicks <= 0.0 ||
        animation->ticksPerSecond <= 0.0)
        return delta;

    const double duration = animation->durationTicks;
    const auto poseAt = [&](double ticks) {
        return RootMotionPose{glm::dvec3(SampleVec3(animation->rootMotionPositions, ticks, glm::vec3(0.0f))),
                              glm::normalize(glm::dquat(SampleQuat(animation->rootMotionRotations, ticks,
                                                                   glm::quat(1.0f, 0.0f, 0.0f, 0.0f))))};
    };
    struct Sample
    {
        RootMotionPose pose;
        int64_t cycle = 0;
    };
    const auto sample = [&](float seconds) {
        double ticks = static_cast<double>(seconds) * animation->ticksPerSecond;
        int64_t cycle = 0;
        if (loop) {
            const double cycles = std::floor(ticks / duration);
            // Guard the conversion before it can overflow. The positive
            // bound is exclusive because int64 max rounds up as a double.
            constexpr double cycleLimit = 9223372036854775808.0;
            if (!(cycles >= -cycleLimit && cycles < cycleLimit))
                throw std::out_of_range("root motion loop count exceeds the supported time range");
            cycle = static_cast<int64_t>(cycles);
            ticks = std::fmod(ticks, duration);
            if (ticks < 0.0)
                ticks += duration;
        } else {
            ticks = std::clamp(ticks, 0.0, duration);
        }
        return Sample{poseAt(ticks), cycle};
    };
    const Sample from = sample(fromSeconds);
    const Sample to = sample(toSeconds);
    RootMotionPose relative;
    if (from.cycle == to.cycle) {
        relative = RelativeRootMotion(from.pose, to.pose);
    } else {
        const RootMotionPose start = poseAt(0.0);
        RootMotionPose cycle = RelativeRootMotion(start, poseAt(duration));
        const bool forward = to.cycle > from.cycle;
        if (!forward)
            cycle = RelativeRootMotion(cycle, RootMotionPose{});
        // Unsigned subtraction is the exact magnitude even when the signed
        // endpoints straddle zero and their difference exceeds INT64_MAX.
        const uint64_t count =
            forward ? uint64_t(to.cycle) - uint64_t(from.cycle) : uint64_t(from.cycle) - uint64_t(to.cycle);
        const RootMotionPose end = ComposeRootMotion(RootMotionPower(cycle, count), RelativeRootMotion(start, to.pose));
        relative = RelativeRootMotion(RelativeRootMotion(start, from.pose), end);
    }
    relative.translation *= static_cast<double>(scaleFactor);
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(relative.translation[axis]) ||
            std::abs(relative.translation[axis]) > std::numeric_limits<float>::max())
            throw std::out_of_range("root motion displacement exceeds the supported float range");
    }
    delta.translation = glm::vec3(relative.translation);
    delta.rotation = glm::quat(relative.rotation);
    return delta;
}

bool Skeleton::IsValid() const noexcept
{
    if (nodes.empty() || nodeByName.size() != nodes.size())
        return false;
    for (size_t index = 0; index < nodes.size(); ++index) {
        const auto &node = nodes[index];
        const auto found = nodeByName.find(node.name);
        if (node.name.empty() || found == nodeByName.end() || found->second != static_cast<int>(index) ||
            node.parent < -1 || node.parent >= static_cast<int>(index))
            return false;
    }
    return true;
}

std::vector<std::vector<std::string>> Skeleton::GetNodePaths() const
{
    std::vector<std::vector<std::string>> paths;
    std::set<std::vector<std::string>> unique;
    for (const auto &node : nodes) {
        auto path = node.parent < 0 ? std::vector<std::string>{} : paths.at(node.parent);
        path.push_back(node.name);
        if (!unique.insert(path).second)
            throw std::invalid_argument("Skeleton node path is ambiguous: " + node.name);
        paths.push_back(std::move(path));
    }
    return paths;
}

SkeletonRetargetMap Skeleton::BuildRetargetMap(const Skeleton &source, const SkinnedRuntimeAnimation &animation) const
{
    SkeletonRetargetMap mapping;
    mapping.targetToSourceNode.assign(nodes.size(), -1);
    if (!IsValid() || !source.IsValid() || animation.tracks.empty())
        return mapping;

    // Automatic compatibility is intentionally strict: authored joint names
    // establish identity. FBX importers may insert pivot/helper nodes in an
    // animation-only file, so hierarchy comparison skips unmatched containers,
    // but it never guesses a joint from geometry. Cross-rig animation needs an
    // explicit Avatar/Rig-style mapping rather than silently swapping symmetric
    // limbs or fingers.
    std::vector<bool> targetRelevant(nodes.size(), false);
    for (const auto &bone : bones) {
        if (bone.nodeIndex >= 0 && static_cast<size_t>(bone.nodeIndex) < targetRelevant.size())
            targetRelevant[static_cast<size_t>(bone.nodeIndex)] = true;
    }
    if (std::none_of(targetRelevant.begin(), targetRelevant.end(), [](bool value) { return value; })) {
        // Skeleton-only callers have no deformation stream to define the
        // target graph. Preserve the complete hierarchy in that case.
        std::fill(targetRelevant.begin(), targetRelevant.end(), true);
    }
    std::vector<bool> sourceUsed(source.nodes.size(), false);
    for (size_t targetIndex = 0; targetIndex < nodes.size(); ++targetIndex) {
        if (!targetRelevant[targetIndex])
            continue;
        const auto sourceNode = source.nodeByName.find(nodes[targetIndex].name);
        if (sourceNode == source.nodeByName.end() || sourceNode->second < 0 ||
            static_cast<size_t>(sourceNode->second) >= source.nodes.size() ||
            sourceUsed[static_cast<size_t>(sourceNode->second)])
            continue;
        mapping.targetToSourceNode[targetIndex] = sourceNode->second;
        sourceUsed[static_cast<size_t>(sourceNode->second)] = true;
    }

    std::vector<int> sourceToTarget(source.nodes.size(), -1);
    std::vector<bool> animatedSourceAncestors(source.nodes.size(), false);
    for (size_t targetIndex = 0; targetIndex < mapping.targetToSourceNode.size(); ++targetIndex) {
        const int sourceIndex = mapping.targetToSourceNode[targetIndex];
        if (sourceIndex < 0 || static_cast<size_t>(sourceIndex) >= source.nodes.size())
            continue;
        ++mapping.mappedNodes;
        ++mapping.exactNameMatches;
        sourceToTarget[static_cast<size_t>(sourceIndex)] = static_cast<int>(targetIndex);
        if (sourceIndex >= 0 && static_cast<size_t>(sourceIndex) < animation.trackByNodeIndex.size() &&
            animation.trackByNodeIndex[static_cast<size_t>(sourceIndex)] >= 0)
            ++mapping.mappedAnimatedNodes;
        for (int ancestor = sourceIndex; ancestor >= 0; ancestor = source.nodes[static_cast<size_t>(ancestor)].parent)
            animatedSourceAncestors[static_cast<size_t>(ancestor)] = true;
    }
    for (const auto &track : animation.tracks) {
        if (track.nodeIndex >= 0 && static_cast<size_t>(track.nodeIndex) < animatedSourceAncestors.size() &&
            animatedSourceAncestors[static_cast<size_t>(track.nodeIndex)])
            ++mapping.mappedAnimationTracks;
    }

    // Compare the mapped deformation hierarchy while deliberately skipping
    // importer-created helper nodes. This is the topology users authored.
    for (size_t targetIndex = 0; targetIndex < mapping.targetToSourceNode.size(); ++targetIndex) {
        const int sourceIndex = mapping.targetToSourceNode[targetIndex];
        if (sourceIndex < 0)
            continue;
        int targetAncestor = nodes[targetIndex].parent;
        while (targetAncestor >= 0 && mapping.targetToSourceNode[static_cast<size_t>(targetAncestor)] < 0)
            targetAncestor = nodes[static_cast<size_t>(targetAncestor)].parent;
        int sourceAncestor = source.nodes[static_cast<size_t>(sourceIndex)].parent;
        while (sourceAncestor >= 0 && sourceToTarget[static_cast<size_t>(sourceAncestor)] < 0)
            sourceAncestor = source.nodes[static_cast<size_t>(sourceAncestor)].parent;
        const int mappedSourceAncestor = sourceAncestor >= 0 ? sourceToTarget[static_cast<size_t>(sourceAncestor)] : -1;
        if (targetAncestor != mappedSourceAncestor)
            ++mapping.topologyDifferences;
    }
    for (const auto &bone : bones) {
        if (bone.nodeIndex < 0 || static_cast<size_t>(bone.nodeIndex) >= mapping.targetToSourceNode.size() ||
            mapping.targetToSourceNode[static_cast<size_t>(bone.nodeIndex)] < 0)
            ++mapping.missingTargetDeformJoints;
    }
    const size_t relevantTargetCount =
        static_cast<size_t>(std::count(targetRelevant.begin(), targetRelevant.end(), true));
    mapping.identicalTopology = mapping.mappedNodes == relevantTargetCount && mapping.topologyDifferences == 0;
    return mapping;
}

bool Skeleton::IsAnimationCompatible(const Skeleton &source, const SkinnedRuntimeAnimation &animation,
                                     std::string *reason) const
{
    const auto reject = [reason](std::string message) {
        if (reason)
            *reason = std::move(message);
        return false;
    };
    if (!IsValid())
        return reject("target skeleton hierarchy is invalid");
    if (!source.IsValid())
        return reject("animation source skeleton hierarchy is invalid");

    if (animation.tracks.empty())
        return reject("animation has no transform tracks");
    const SkeletonRetargetMap mapping = BuildRetargetMap(source, animation);
    if (mapping.mappedAnimationTracks == 0)
        return reject("animation has no tracks affecting an exactly named target joint");
    if (!mapping.identicalTopology) {
        return reject("automatic retarget requires exact joint identities and the same mapped hierarchy; mapped " +
                      std::to_string(mapping.exactNameMatches) + " joints, missing " +
                      std::to_string(mapping.missingTargetDeformJoints) + "/" + std::to_string(bones.size()) +
                      " target deform joints, and found " + std::to_string(mapping.topologyDifferences) +
                      " mapped hierarchy differences");
    }
    if (reason) {
        if (mapping.missingTargetDeformJoints > 0 || mapping.topologyDifferences > 0 ||
            mapping.mappedAnimationTracks < animation.tracks.size()) {
            *reason = "identity retarget maps " + std::to_string(mapping.exactNameMatches) + " joints and uses " +
                      std::to_string(mapping.mappedAnimationTracks) + "/" + std::to_string(animation.tracks.size()) +
                      " animation tracks; missing " + std::to_string(mapping.missingTargetDeformJoints) + "/" +
                      std::to_string(bones.size()) + " target deform joints; " +
                      std::to_string(mapping.topologyDifferences) + " mapped hierarchy differences";
        } else {
            reason->clear();
        }
    }
    return true;
}

size_t Skeleton::GetRuntimeMemoryBytes() const noexcept
{
    size_t bytes = sizeof(*this) + nodes.capacity() * sizeof(SkinnedRuntimeNode);
    for (const auto &node : nodes)
        bytes += node.name.capacity();
    bytes += nodeByName.bucket_count() * sizeof(void *);
    for (const auto &[name, index] : nodeByName) {
        (void)index;
        bytes += sizeof(std::pair<const std::string, int>) + name.capacity();
    }
    bytes += bones.capacity() * sizeof(SkinnedRuntimeBone);
    for (const auto &bone : bones)
        bytes += bone.name.capacity();
    bytes += boneByName.bucket_count() * sizeof(void *);
    for (const auto &[name, index] : boneByName) {
        (void)index;
        bytes += sizeof(std::pair<const std::string, uint32_t>) + name.capacity();
    }
    return bytes;
}

size_t InxSkinnedMesh::GetRuntimeMemoryBytes() const noexcept
{
    size_t bytes = sizeof(*this) + sourcePath.capacity() + guid.capacity();
    bytes += baseVertices.capacity() * sizeof(Vertex);
    bytes += influences.capacity() * sizeof(SkinInfluence);
    bytes += indices.capacity() * sizeof(uint32_t);
    bytes += subMeshes.capacity() * sizeof(SubMesh);
    for (const auto &subMesh : subMeshes)
        bytes += subMesh.name.capacity();
    bytes += morphTargets.capacity() * sizeof(MeshMorphTarget);
    for (const auto &target : morphTargets)
        bytes += target.name.capacity() + target.positionDeltas.capacity() * sizeof(glm::vec3) +
                 target.normalDeltas.capacity() * sizeof(glm::vec3) +
                 target.tangentDeltas.capacity() * sizeof(glm::vec3);
    bytes += skeleton.GetRuntimeMemoryBytes() - sizeof(Skeleton);
    bytes += skeletonDefinitionGuid.capacity() + skeletonDefinitionId.capacity();
    bytes += exposedSkeletonNodeIndices.capacity() * sizeof(int);
    bytes += humanoid.bones.capacity() * sizeof(decltype(humanoid.bones)::value_type);
    for (const auto &bone : humanoid.bones)
        bytes += bone.first.capacity();
    bytes += humanoid.issues.capacity() * sizeof(HumanoidValidationIssue);
    for (const auto &issue : humanoid.issues)
        bytes += issue.code.capacity() + issue.bone.capacity() + issue.detail.capacity();
    bytes += animations.capacity() * sizeof(SkinnedRuntimeAnimation);
    for (const auto &animation : animations) {
        bytes += animation.name.capacity() + animation.id.capacity();
        bytes += animation.tracks.capacity() * sizeof(SkinnedRuntimeTrack);
        for (const auto &track : animation.tracks) {
            bytes += track.positions.capacity() * sizeof(decltype(track.positions)::value_type);
            bytes += track.rotations.capacity() * sizeof(decltype(track.rotations)::value_type);
            bytes += track.scales.capacity() * sizeof(decltype(track.scales)::value_type);
        }
        bytes += animation.trackByNodeIndex.capacity() * sizeof(int);
        bytes += animation.rootMotionReferencePose.capacity();
        bytes += animation.rootMotionPositions.capacity() * sizeof(decltype(animation.rootMotionPositions)::value_type);
        bytes += animation.rootMotionRotations.capacity() * sizeof(decltype(animation.rootMotionRotations)::value_type);
        bytes += animation.curves.capacity() * sizeof(SkinnedRuntimeFloatCurve);
        for (const auto &curve : animation.curves)
            bytes += curve.name.capacity() + curve.keys.capacity() * sizeof(decltype(curve.keys)::value_type);
        bytes += animation.events.capacity() * sizeof(SkinnedRuntimeEvent);
        for (const auto &event : animation.events)
            bytes += event.function.capacity() + event.stringArgument.capacity();
        bytes += animation.boneMask.capacity() * sizeof(std::string);
        for (const auto &name : animation.boneMask)
            bytes += name.capacity();
    }
    bytes += m_gpuPaletteCache.bucket_count() * sizeof(void *);
    for (const auto &[key, pose] : m_gpuPaletteCache) {
        bytes += sizeof(decltype(m_gpuPaletteCache)::value_type) + key.takeName.capacity() +
                 key.blendTakeName.capacity() + key.animationSourceIdentity.capacity() +
                 key.blendAnimationSourceIdentity.capacity();
        if (pose)
            bytes += sizeof(*pose) + (pose->palette.capacity() + pose->nodeGlobals.capacity()) * sizeof(glm::mat4) +
                     pose->localPoses.capacity() * sizeof(SkinnedNodePose);
    }
    bytes += m_gpuPaletteCacheOrder.size() * sizeof(PaletteCacheKey);
    for (const auto &key : m_gpuPaletteCacheOrder)
        bytes += key.takeName.capacity() + key.blendTakeName.capacity() + key.animationSourceIdentity.capacity() +
                 key.blendAnimationSourceIdentity.capacity();
    bytes += m_boundsSlices.capacity() * sizeof(BoundsSlice);
    for (const auto &slice : m_boundsSlices)
        bytes += slice.bones.capacity() * sizeof(BoundsBone) + slice.exceptionalVertices.capacity() * sizeof(size_t);
    return bytes;
}

SkeletonRetargetMap InxSkinnedMesh::BuildRetargetMap(const InxSkinnedMesh &source,
                                                     const SkinnedRuntimeAnimation &animation) const
{
    // Sampling a take owned by the render model itself must preserve every
    // imported helper/non-humanoid channel. Generic cross-model animation also
    // remains the explicitly strict same-node-identity contract.
    if (&source == this || (!humanoid.enabled && !source.humanoid.enabled))
        return skeleton.BuildRetargetMap(source.skeleton, animation);

    SkeletonRetargetMap mapping;
    mapping.targetToSourceNode.assign(skeleton.nodes.size(), -1);
    mapping.humanoidSlots = true;

    std::unordered_map<std::string, int> targetSlots;
    std::unordered_map<std::string, int> sourceSlots;
    if (!BuildHumanoidSlotTable(*this, targetSlots, nullptr) || !BuildHumanoidSlotTable(source, sourceSlots, nullptr))
        return mapping;

    std::vector<int> sourceToTarget(source.skeleton.nodes.size(), -1);
    std::vector<bool> animatedSourceAncestors(source.skeleton.nodes.size(), false);
    for (const auto &[slot, targetIndex] : targetSlots) {
        const auto found = sourceSlots.find(slot);
        if (found == sourceSlots.end())
            continue;
        const int sourceIndex = found->second;
        mapping.targetToSourceNode[static_cast<size_t>(targetIndex)] = sourceIndex;
        sourceToTarget[static_cast<size_t>(sourceIndex)] = targetIndex;
        ++mapping.mappedNodes;
        if (static_cast<size_t>(sourceIndex) < animation.trackByNodeIndex.size() &&
            animation.trackByNodeIndex[static_cast<size_t>(sourceIndex)] >= 0)
            ++mapping.mappedAnimatedNodes;
        for (int ancestor = sourceIndex; ancestor >= 0;
             ancestor = source.skeleton.nodes[static_cast<size_t>(ancestor)].parent)
            animatedSourceAncestors[static_cast<size_t>(ancestor)] = true;
    }
    for (const auto &track : animation.tracks)
        if (track.nodeIndex >= 0 && static_cast<size_t>(track.nodeIndex) < animatedSourceAncestors.size() &&
            animatedSourceAncestors[static_cast<size_t>(track.nodeIndex)])
            ++mapping.mappedAnimationTracks;

    // Compare only the published humanoid graph. DCC helper nodes and optional
    // slots absent from one side are skipped; slot identity itself is never
    // inferred from a node name or transform.
    for (size_t targetIndex = 0; targetIndex < mapping.targetToSourceNode.size(); ++targetIndex) {
        const int sourceIndex = mapping.targetToSourceNode[targetIndex];
        if (sourceIndex < 0)
            continue;
        int targetAncestor = skeleton.nodes[targetIndex].parent;
        while (targetAncestor >= 0 && mapping.targetToSourceNode[static_cast<size_t>(targetAncestor)] < 0)
            targetAncestor = skeleton.nodes[static_cast<size_t>(targetAncestor)].parent;
        int sourceAncestor = source.skeleton.nodes[static_cast<size_t>(sourceIndex)].parent;
        while (sourceAncestor >= 0 && sourceToTarget[static_cast<size_t>(sourceAncestor)] < 0)
            sourceAncestor = source.skeleton.nodes[static_cast<size_t>(sourceAncestor)].parent;
        const int mappedSourceAncestor = sourceAncestor >= 0 ? sourceToTarget[static_cast<size_t>(sourceAncestor)] : -1;
        if (targetAncestor != mappedSourceAncestor)
            ++mapping.topologyDifferences;
    }
    mapping.identicalTopology =
        mapping.mappedNodes >= kRequiredHumanoidSlots.size() && mapping.topologyDifferences == 0;
    return mapping;
}

bool InxSkinnedMesh::IsAnimationCompatible(const InxSkinnedMesh &source, const SkinnedRuntimeAnimation &animation,
                                           std::string *reason) const
{
    const auto reject = [reason](std::string message) {
        if (reason)
            *reason = std::move(message);
        return false;
    };
    if (&source == this || (!humanoid.enabled && !source.humanoid.enabled))
        return skeleton.IsAnimationCompatible(source.skeleton, animation, reason);
    if (humanoid.enabled != source.humanoid.enabled)
        return reject("cross-skeleton humanoid retarget requires published humanoid mappings on both assets");

    std::unordered_map<std::string, int> slots;
    if (!BuildHumanoidSlotTable(*this, slots, reason))
        return false;
    if (!BuildHumanoidSlotTable(source, slots, reason))
        return false;
    if (animation.tracks.empty())
        return reject("animation has no transform tracks");
    const SkeletonRetargetMap mapping = BuildRetargetMap(source, animation);
    if (mapping.mappedAnimationTracks == 0)
        return reject("animation has no tracks affecting a published humanoid slot");
    if (!mapping.identicalTopology)
        return reject("published humanoid slot hierarchy is incompatible; mapped " +
                      std::to_string(mapping.mappedNodes) + " slots and found " +
                      std::to_string(mapping.topologyDifferences) + " hierarchy differences");
    if (reason)
        reason->clear();
    return true;
}

bool InxSkinnedMesh::HasValidMorphTargets() const noexcept
{
    const auto finite = [](const glm::vec3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    if (baseVertices.empty())
        return morphTargets.empty();
    for (size_t index = 0; index < morphTargets.size(); ++index) {
        const auto &target = morphTargets[index];
        if (target.name.empty() || !std::isfinite(target.defaultWeight) ||
            target.positionDeltas.size() != baseVertices.size() ||
            (!target.normalDeltas.empty() && target.normalDeltas.size() != baseVertices.size()) ||
            (!target.tangentDeltas.empty() && target.tangentDeltas.size() != baseVertices.size()))
            return false;
        for (size_t prior = 0; prior < index; ++prior)
            if (morphTargets[prior].name == target.name)
                return false;
        if (!std::all_of(target.positionDeltas.begin(), target.positionDeltas.end(), finite) ||
            !std::all_of(target.normalDeltas.begin(), target.normalDeltas.end(), finite) ||
            !std::all_of(target.tangentDeltas.begin(), target.tangentDeltas.end(), finite))
            return false;
    }
    return true;
}

const SkinnedRuntimeAnimation *InxSkinnedMesh::FindAnimation(const std::string &takeName) const
{
    if (animations.empty())
        return nullptr;

    // Empty take = explicit bind pose request (no animation sampled).
    if (takeName.empty())
        return nullptr;

    for (const auto &anim : animations)
        if (anim.id == takeName)
            return &anim;
    for (const auto &anim : animations)
        if (anim.name == takeName)
            return &anim;

    // Log an unknown clip name and keep the bind pose.
    INXLOG_WARN("InxSkinnedMesh: animation take '", takeName, "' not found in '", sourcePath,
                "' — rendering bind pose. Available takes: ", animations.size());
    return nullptr;
}

float InxSkinnedMesh::GetAnimationDurationSeconds(const std::string &takeName) const
{
    const SkinnedRuntimeAnimation *anim = FindAnimation(takeName);
    return anim ? anim->DurationSeconds() : 0.0f;
}

size_t InxSkinnedMesh::PaletteCacheKeyHash::operator()(const PaletteCacheKey &key) const
{
    size_t seed = std::hash<std::string>{}(key.takeName);
    HashCombine(seed, std::hash<int64_t>{}(key.timeMicros));
    HashCombine(seed, std::hash<bool>{}(key.loop));
    HashCombine(seed, std::hash<std::string>{}(key.blendTakeName));
    HashCombine(seed, std::hash<uintptr_t>{}(key.animationSourcePtr));
    HashCombine(seed, std::hash<std::string>{}(key.animationSourceIdentity));
    HashCombine(seed, std::hash<uintptr_t>{}(key.blendAnimationSourcePtr));
    HashCombine(seed, std::hash<std::string>{}(key.blendAnimationSourceIdentity));
    HashCombine(seed, std::hash<int64_t>{}(key.blendTimeMicros));
    HashCombine(seed, std::hash<int32_t>{}(key.blendWeightMicros));
    HashCombine(seed, std::hash<bool>{}(key.blendLoop));
    return seed;
}

InxSkinnedMesh::PaletteCacheKey InxSkinnedMesh::MakePaletteCacheKey(const SkinnedSampleRequest &request,
                                                                    const InxSkinnedMesh *animationSource,
                                                                    const InxSkinnedMesh *blendAnimationSource)
{
    PaletteCacheKey key;
    key.takeName = request.takeName;
    key.timeMicros = QuantizeSeconds(request.timeSeconds);
    key.loop = request.loop;
    key.blendTakeName = request.blendTakeName;
    if (animationSource) {
        key.animationSourcePtr = reinterpret_cast<uintptr_t>(animationSource);
        key.animationSourceIdentity = !animationSource->guid.empty() ? animationSource->guid : animationSource->sourcePath;
    }
    if (blendAnimationSource) {
        key.blendAnimationSourcePtr = reinterpret_cast<uintptr_t>(blendAnimationSource);
        key.blendAnimationSourceIdentity =
            !blendAnimationSource->guid.empty() ? blendAnimationSource->guid : blendAnimationSource->sourcePath;
    }
    key.blendTimeMicros = QuantizeSeconds(request.blendTimeSeconds);
    key.blendWeightMicros = QuantizeUnitFloat(request.blendWeight);
    key.blendLoop = request.blendLoop;
    return key;
}

void InxSkinnedMesh::NormalizeInfluences()
{
    InvalidatePoseCache();
    for (size_t vi = 0; vi < influences.size(); ++vi) {
        auto &inf = influences[vi];
        double total = 0.0;
        for (float w : inf.weight)
            total += w;
        if (total > 0.0) {
            for (float &w : inf.weight)
                w = static_cast<float>(w / total);
        }

        if (vi < baseVertices.size()) {
            baseVertices[vi].boneIndices =
                glm::uvec4(inf.boneIndex[0], inf.boneIndex[1], inf.boneIndex[2], inf.boneIndex[3]);
            baseVertices[vi].boneWeights = glm::vec4(inf.weight[0], inf.weight[1], inf.weight[2], inf.weight[3]);
        }
    }
}

SkinnedNodePose InxSkinnedMesh::SampleRetargetedNodePose(const SkinnedRuntimeAnimation *anim,
                                                         const Skeleton &sourceSkeleton, size_t targetNodeIndex,
                                                         int sourceNodeIndex, double tTicks) const
{
    const SkinnedNodePose targetBind = BindNodePose(skeleton.nodes[targetNodeIndex]);
    if (!anim || sourceNodeIndex < 0 || static_cast<size_t>(sourceNodeIndex) >= sourceSkeleton.nodes.size() ||
        static_cast<size_t>(sourceNodeIndex) >= anim->trackByNodeIndex.size())
        return targetBind;
    const int trackIndex = anim->trackByNodeIndex[static_cast<size_t>(sourceNodeIndex)];
    if (trackIndex < 0 || static_cast<size_t>(trackIndex) >= anim->tracks.size())
        return targetBind;

    const SkinnedRuntimeNode &sourceNode = sourceSkeleton.nodes[static_cast<size_t>(sourceNodeIndex)];
    const SkinnedNodePose sourceBind = BindNodePose(sourceNode);
    const SkinnedRuntimeTrack &track = anim->tracks[static_cast<size_t>(trackIndex)];
    SkinnedNodePose sourcePose = sourceBind;
    sourcePose.translation = SampleVec3(track.positions, tTicks, sourcePose.translation);
    sourcePose.rotation = SampleQuat(track.rotations, tTicks, sourcePose.rotation);
    sourcePose.scale = SampleVec3(track.scales, tTicks, sourcePose.scale);

    float translationScale = 1.0f;
    const float sourceBoneLength = glm::length(sourceBind.translation);
    const float targetBoneLength = glm::length(targetBind.translation);
    if (sourceBoneLength > kEpsilon && targetBoneLength > kEpsilon)
        translationScale = targetBoneLength / sourceBoneLength;

    SkinnedNodePose targetPose;
    targetPose.translation =
        targetBind.translation + (sourcePose.translation - sourceBind.translation) * translationScale;
    const glm::quat localRotationDelta = glm::normalize(glm::inverse(sourceBind.rotation) * sourcePose.rotation);
    targetPose.rotation = glm::normalize(targetBind.rotation * localRotationDelta);
    for (glm::length_t component = 0; component < targetPose.scale.length(); ++component) {
        const float sourceBindScale = sourceBind.scale[component];
        const float scaleDelta =
            std::abs(sourceBindScale) > kEpsilon ? sourcePose.scale[component] / sourceBindScale : 1.0f;
        targetPose.scale[component] = targetBind.scale[component] * scaleDelta;
    }
    return targetPose;
}

std::vector<SkinnedNodePose> InxSkinnedMesh::BuildRetargetedLocalPoses(const Skeleton &sourceSkeleton,
                                                                       const SkinnedRuntimeAnimation *animation,
                                                                       const SkeletonRetargetMap &mapping,
                                                                       double timeTicks) const
{
    std::vector<SkinnedNodePose> targetPoses;
    BuildRetargetedLocalPosesInto(sourceSkeleton, animation, mapping, timeTicks, targetPoses);
    return targetPoses;
}

void InxSkinnedMesh::BuildRetargetedLocalPosesInto(const Skeleton &sourceSkeleton,
                                                   const SkinnedRuntimeAnimation *animation,
                                                   const SkeletonRetargetMap &mapping, double timeTicks,
                                                   std::vector<SkinnedNodePose> &targetPoses) const
{
    const auto &targetBindLocals = skeleton.GetBindLocalPoses();
    targetPoses = targetBindLocals;
    const bool sameSkeleton = &sourceSkeleton == &skeleton;
    if (sameSkeleton && animation) {
        for (size_t index = 0; index < skeleton.nodes.size(); ++index)
            ApplyNodeTrack(targetPoses[index], *animation, index, timeTicks);
    }
    // An asset's own tracks already use its local joint coordinates. Retargeting
    // them through global TRS loses shear introduced by scaled ancestors.
    if (!animation || sameSkeleton || sourceSkeleton.nodes.empty())
        return;

    const auto &sourceBindLocals = sourceSkeleton.GetBindLocalPoses();
    std::vector<SkinnedNodePose> sourcePoses = sourceBindLocals;
    std::vector<glm::mat4> sourceGlobals(sourceSkeleton.nodes.size(), glm::mat4(1.0f));
    for (size_t index = 0; index < sourceSkeleton.nodes.size(); ++index) {
        ApplyNodeTrack(sourcePoses[index], *animation, index, timeTicks);
        const glm::mat4 local =
            MakeTRS(sourcePoses[index].translation, sourcePoses[index].rotation, sourcePoses[index].scale);
        const int parent = sourceSkeleton.nodes[index].parent;
        sourceGlobals[index] = parent >= 0 ? sourceGlobals[static_cast<size_t>(parent)] * local : local;
    }

    auto skeletonExtent = [](const Skeleton &value) {
        glm::vec3 minimum(std::numeric_limits<float>::max());
        glm::vec3 maximum(std::numeric_limits<float>::lowest());
        for (const auto &node : value.nodes) {
            const glm::vec3 position(node.bindGlobal[3]);
            minimum = glm::min(minimum, position);
            maximum = glm::max(maximum, position);
        }
        const float extent = glm::length(maximum - minimum);
        return std::isfinite(extent) && extent > kEpsilon ? extent : 1.0f;
    };
    const float translationScale = skeletonExtent(skeleton) / skeletonExtent(sourceSkeleton);

    std::vector<glm::mat4> targetGlobals(skeleton.nodes.size(), glm::mat4(1.0f));
    for (size_t targetIndex = 0; targetIndex < skeleton.nodes.size(); ++targetIndex) {
        const auto &targetNode = skeleton.nodes[targetIndex];
        const int sourceIndex =
            targetIndex < mapping.targetToSourceNode.size() ? mapping.targetToSourceNode[targetIndex] : -1;
        if (sourceIndex >= 0 && static_cast<size_t>(sourceIndex) < sourceSkeleton.nodes.size()) {
            glm::vec3 sourceBindTranslation, sourceCurrentTranslation;
            glm::quat sourceBindRotation, sourceCurrentRotation;
            glm::vec3 sourceBindScale, sourceCurrentScale;
            DecomposeTRS(sourceSkeleton.nodes[static_cast<size_t>(sourceIndex)].bindGlobal, sourceBindTranslation,
                         sourceBindRotation, sourceBindScale);
            DecomposeTRS(sourceGlobals[static_cast<size_t>(sourceIndex)], sourceCurrentTranslation,
                         sourceCurrentRotation, sourceCurrentScale);

            // A joint's local axes are exporter-specific. Transfer its model-
            // space bind-to-animation delta, then solve the target local
            // rotation from the already-retargeted parent. This keeps the
            // result stable when the two rigs use different joint bases.
            glm::vec3 targetBindTranslation;
            glm::quat targetBindRotation;
            glm::vec3 targetBindScale;
            DecomposeTRS(targetNode.bindGlobal, targetBindTranslation, targetBindRotation, targetBindScale);
            const glm::quat globalDelta = glm::normalize(sourceCurrentRotation * glm::inverse(sourceBindRotation));
            const glm::quat desiredGlobalRotation = glm::normalize(globalDelta * targetBindRotation);
            if (targetNode.parent >= 0) {
                glm::vec3 parentTranslation, parentScale;
                glm::quat parentRotation;
                DecomposeTRS(targetGlobals[static_cast<size_t>(targetNode.parent)], parentTranslation, parentRotation,
                             parentScale);
                targetPoses[targetIndex].rotation =
                    glm::normalize(glm::inverse(parentRotation) * desiredGlobalRotation);
            } else {
                targetPoses[targetIndex].rotation = desiredGlobalRotation;
            }

            bool hasMappedAncestor = false;
            for (int ancestor = targetNode.parent; ancestor >= 0;
                 ancestor = skeleton.nodes[static_cast<size_t>(ancestor)].parent) {
                if (static_cast<size_t>(ancestor) < mapping.targetToSourceNode.size() &&
                    mapping.targetToSourceNode[static_cast<size_t>(ancestor)] >= 0) {
                    hasMappedAncestor = true;
                    break;
                }
            }
            if (!hasMappedAncestor) {
                const glm::vec3 desiredGlobalTranslation =
                    targetBindTranslation + (sourceCurrentTranslation - sourceBindTranslation) * translationScale;
                if (targetNode.parent >= 0) {
                    const glm::vec4 local = glm::inverse(targetGlobals[static_cast<size_t>(targetNode.parent)]) *
                                            glm::vec4(desiredGlobalTranslation, 1.0f);
                    targetPoses[targetIndex].translation = glm::vec3(local);
                } else {
                    targetPoses[targetIndex].translation = desiredGlobalTranslation;
                }
            }

            const SkinnedNodePose &sourceBindLocal = sourceBindLocals[static_cast<size_t>(sourceIndex)];
            // Global rotations above use the X-reflection convention. Compare
            // scale deltas in that same representation, not the authored signs.
            const glm::vec3 authoredScale = sourcePoses[static_cast<size_t>(sourceIndex)].scale;
            glm::vec3 canonicalScale = glm::abs(authoredScale);
            if ((authoredScale.x < 0.0f) ^ (authoredScale.y < 0.0f) ^ (authoredScale.z < 0.0f))
                canonicalScale.x = -canonicalScale.x;
            for (glm::length_t component = 0; component < targetPoses[targetIndex].scale.length(); ++component) {
                const float denominator = sourceBindLocal.scale[component];
                const float scaleDelta =
                    std::abs(denominator) > kEpsilon ? canonicalScale[component] / denominator : 1.0f;
                targetPoses[targetIndex].scale[component] *= scaleDelta;
            }
        }

        const glm::mat4 local = MakeTRS(targetPoses[targetIndex].translation, targetPoses[targetIndex].rotation,
                                        targetPoses[targetIndex].scale);
        targetGlobals[targetIndex] =
            targetNode.parent >= 0 ? targetGlobals[static_cast<size_t>(targetNode.parent)] * local : local;
    }
}

std::vector<glm::mat4> InxSkinnedMesh::EvaluateNodeGlobals(const SkinnedSampleRequest &request,
                                                           const InxSkinnedMesh *animationSource,
                                                           const InxSkinnedMesh *blendAnimationSource,
                                                           std::vector<SkinnedNodePose> *localPoses) const
{
    const InxSkinnedMesh *activeSource = animationSource ? animationSource : this;
    const InxSkinnedMesh *blendSource = blendAnimationSource ? blendAnimationSource : activeSource;
    const SkinnedRuntimeAnimation *anim = activeSource->FindAnimation(request.takeName);
    const SkinnedRuntimeAnimation *blendAnim = (request.blendWeight > 0.0f && !request.blendTakeName.empty())
                                                   ? blendSource->FindAnimation(request.blendTakeName)
                                                   : nullptr;
    std::string compatibilityReason;
    if (anim && activeSource != this && !IsAnimationCompatible(*activeSource, *anim, &compatibilityReason))
        throw std::invalid_argument("animation source skeleton is incompatible with render model: " +
                                    compatibilityReason);
    if (blendAnim && blendSource != this && !IsAnimationCompatible(*blendSource, *blendAnim, &compatibilityReason))
        throw std::invalid_argument("blend animation source skeleton is incompatible with render model: " +
                                    compatibilityReason);
    const double tTicks = ToAnimationTicks(anim, request.timeSeconds, request.loop);
    const double blendTicks = ToAnimationTicks(blendAnim, request.blendTimeSeconds, request.blendLoop);
    // Same-take cross-fades at different times are valid (e.g. restarting a
    // clip with a fade) — only a missing blend animation disables blending.
    const float w = blendAnim ? glm::clamp(request.blendWeight, 0.0f, 1.0f) : 0.0f;
    const SkeletonRetargetMap activeMapping =
        anim && activeSource != this ? BuildRetargetMap(*activeSource, *anim) : SkeletonRetargetMap{};
    std::vector<SkinnedNodePose> activePoses =
        BuildRetargetedLocalPoses(activeSource->skeleton, anim, activeMapping, tTicks);

    std::vector<glm::mat4> globals(skeleton.nodes.size(), glm::mat4(1.0f));
    if (w > 0.0f) {
        const SkeletonRetargetMap blendMapping =
            blendSource != this ? BuildRetargetMap(*blendSource, *blendAnim) : SkeletonRetargetMap{};
        const std::vector<SkinnedNodePose> blendPoses =
            BuildRetargetedLocalPoses(blendSource->skeleton, blendAnim, blendMapping, blendTicks);
        if (localPoses) {
            localPoses->clear();
            localPoses->reserve(skeleton.nodes.size());
        }
        for (size_t ni = 0; ni < skeleton.nodes.size(); ++ni) {
            const SkinnedRuntimeNode &node = skeleton.nodes[ni];
            const SkinnedNodePose pose = BlendNodePose(activePoses[ni], blendPoses[ni], w);
            if (localPoses)
                localPoses->push_back(pose);
            const glm::mat4 local = MakeTRS(pose.translation, pose.rotation, pose.scale);
            globals[ni] = (node.parent >= 0) ? globals[static_cast<size_t>(node.parent)] * local : local;
        }
    } else {
        for (size_t ni = 0; ni < skeleton.nodes.size(); ++ni) {
            const SkinnedRuntimeNode &node = skeleton.nodes[ni];
            const SkinnedNodePose &pose = activePoses[ni];
            const glm::mat4 local = MakeTRS(pose.translation, pose.rotation, pose.scale);
            globals[ni] = (node.parent >= 0) ? globals[static_cast<size_t>(node.parent)] * local : local;
        }
        if (localPoses)
            *localPoses = std::move(activePoses);
    }

    return globals;
}

std::vector<glm::mat4>
InxSkinnedMesh::EvaluatePoseStackGlobals(const std::vector<PoseStackLayer> &layers,
                                         const std::vector<std::shared_ptr<const InxSkinnedMesh>> &animationSources,
                                         std::vector<SkinnedNodePose> *localPoses) const
{
    const size_t N = skeleton.nodes.size();
    if (localPoses) {
        localPoses->clear();
        localPoses->reserve(N);
    }

    struct PoseStackScratch
    {
        std::vector<SkinnedNodePose> layerPoses;
        std::vector<glm::vec3> posSum;
        std::vector<glm::vec3> scaleSum;
        std::vector<glm::quat> rotAccum;
        std::vector<float> wSum;
    };
    thread_local PoseStackScratch s_scratch;

    const auto &bind = skeleton.GetBindLocalPoses();

    s_scratch.posSum.assign(N, glm::vec3(0.0f));
    s_scratch.scaleSum.assign(N, glm::vec3(0.0f));
    s_scratch.rotAccum.assign(N, glm::quat(0.0f, 0.0f, 0.0f, 0.0f));
    s_scratch.wSum.assign(N, 0.0f);
    auto &posSum = s_scratch.posSum;
    auto &scaleSum = s_scratch.scaleSum;
    auto &rotAccum = s_scratch.rotAccum;
    auto &wSum = s_scratch.wSum;

    bool anyAdditive = false;
    bool anyMasks = false;
    bool anyGroups = false;
    for (const auto &layer : layers) {
        anyAdditive |= layer.additive;
        anyMasks |= !layer.boneMask.empty();
        anyGroups |= (!layer.blendGroup.empty() && !layer.additive);
    }

    // Additive accumulation (delta from bind, applied on top).
    std::vector<glm::vec3> addPos;
    std::vector<glm::vec3> addScale;
    std::vector<glm::quat> addRot;
    std::vector<uint8_t> hasAdd;
    if (anyAdditive) {
        addPos.assign(N, glm::vec3(0.0f));
        addScale.assign(N, glm::vec3(0.0f));
        addRot.assign(N, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        hasAdd.assign(N, 0u);
    }

    std::vector<std::vector<uint8_t>> masks;
    if (anyMasks) {
        masks.resize(layers.size());
        for (size_t index = 0; index < layers.size(); ++index) {
            const auto &names = layers[index].boneMask;
            if (names.empty())
                continue;
            auto &mask = masks[index];
            mask.assign(N, 0);
            for (const auto &name : names) {
                const auto node = skeleton.nodeByName.find(name);
                if (node != skeleton.nodeByName.end())
                    mask[static_cast<size_t>(node->second)] = 1;
            }
        }
    }

    std::unordered_map<std::string, std::vector<float>> groupCoverage;
    if (anyGroups) {
        for (size_t index = 0; index < layers.size(); ++index) {
            const auto &layer = layers[index];
            if (layer.blendGroup.empty() || layer.additive)
                continue;
            auto &coverage = groupCoverage.try_emplace(layer.blendGroup, N, 0.0f).first->second;
            const float weight = glm::clamp(layer.weight, 0.0f, 1.0f);
            if (!anyMasks || masks[index].empty()) {
                for (float &value : coverage)
                    value += weight;
            } else {
                for (size_t ni = 0; ni < N; ++ni)
                    if (masks[index][ni])
                        coverage[ni] += weight;
            }
        }
    }

    static const std::vector<uint8_t> kEmptyMask;
    for (size_t layerIndex = 0; layerIndex < layers.size(); ++layerIndex) {
        const PoseStackLayer &layer = layers[layerIndex];
        const float weight = glm::clamp(layer.weight, 0.0f, 1.0f) * glm::clamp(layer.groupWeight, 0.0f, 1.0f);
        if (weight <= kEpsilon)
            continue;
        const auto group = anyGroups ? groupCoverage.find(layer.blendGroup) : groupCoverage.end();
        const InxSkinnedMesh *source = layerIndex < animationSources.size() && animationSources[layerIndex]
                                           ? animationSources[layerIndex].get()
                                           : this;
        const SkinnedRuntimeAnimation *anim = source->FindAnimation(layer.takeName);
        if (anim && source != this) {
            std::string compatibilityReason;
            if (!IsAnimationCompatible(*source, *anim, &compatibilityReason))
                throw std::invalid_argument("pose-stack animation source skeleton is incompatible with render model: " +
                                            compatibilityReason);
        }
        const double tTicks = ToAnimationTicks(anim, layer.timeSeconds, layer.loop);
        const SkeletonRetargetMap retarget =
            anim && source != this ? BuildRetargetMap(*source, *anim) : SkeletonRetargetMap{};
        BuildRetargetedLocalPosesInto(source->skeleton, anim, retarget, tTicks, s_scratch.layerPoses);
        const auto &retargetedPoses = s_scratch.layerPoses;

        // Exact local-channel mask (empty = all nodes). Hierarchy propagation
        // still makes children inherit an animated parent's global transform.
        const auto &mask = anyMasks ? masks[layerIndex] : kEmptyMask;

        for (size_t ni = 0; ni < N; ++ni) {
            if (!mask.empty() && !mask[ni])
                continue;
            const float w = group == groupCoverage.end() ? weight : weight / std::max(group->second[ni], 1.0f);
            const SkinnedNodePose &pose = retargetedPoses[ni];
            if (layer.additive) {
                addPos[ni] += (pose.translation - bind[ni].translation) * w;
                addScale[ni] += (pose.scale - bind[ni].scale) * w;
                glm::quat delta = glm::normalize(pose.rotation * glm::inverse(bind[ni].rotation));
                glm::quat scaled = glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), delta, w);
                addRot[ni] = glm::normalize(scaled * addRot[ni]);
                hasAdd[ni] = 1u;
            } else {
                posSum[ni] += pose.translation * w;
                scaleSum[ni] += pose.scale * w;
                glm::quat q = pose.rotation;
                if (wSum[ni] > 0.0f && glm::dot(rotAccum[ni], q) < 0.0f)
                    q = -q; // hemisphere-align for a stable nlerp accumulation
                rotAccum[ni] += q * w;
                wSum[ni] += w;
            }
        }
    }

    std::vector<glm::mat4> globals(N, glm::mat4(1.0f));
    for (size_t ni = 0; ni < N; ++ni) {
        SkinnedNodePose finalPose = bind[ni];
        if (wSum[ni] > kEpsilon) {
            const float coverage = glm::clamp(wSum[ni], 0.0f, 1.0f);
            SkinnedNodePose avg;
            avg.translation = posSum[ni] / wSum[ni];
            avg.scale = scaleSum[ni] / wSum[ni];
            avg.rotation = glm::normalize(rotAccum[ni]);
            // Blend bind → weighted-average by coverage (uncovered weight holds bind).
            finalPose.translation = glm::mix(bind[ni].translation, avg.translation, coverage);
            finalPose.scale = glm::mix(bind[ni].scale, avg.scale, coverage);
            finalPose.rotation = glm::normalize(glm::slerp(bind[ni].rotation, avg.rotation, coverage));
        }
        if (anyAdditive && hasAdd[ni]) {
            finalPose.translation += addPos[ni];
            finalPose.scale += addScale[ni];
            finalPose.rotation = glm::normalize(addRot[ni] * finalPose.rotation);
        }

        if (localPoses)
            localPoses->push_back(finalPose);
        glm::mat4 local = MakeTRS(finalPose.translation, finalPose.rotation, finalPose.scale);
        globals[ni] =
            (skeleton.nodes[ni].parent >= 0) ? globals[static_cast<size_t>(skeleton.nodes[ni].parent)] * local : local;
    }

    return globals;
}

std::vector<glm::mat4> InxSkinnedMesh::BuildPalette(const std::vector<glm::mat4> &globals, float importScale) const
{
    const glm::mat4 scale = glm::scale(glm::mat4(1.0f), glm::vec3(importScale));
    std::vector<glm::mat4> boneMatrices(skeleton.bones.size(), scale);
    for (size_t bi = 0; bi < skeleton.bones.size(); ++bi) {
        const SkinnedRuntimeBone &bone = skeleton.bones[bi];
        if (bone.nodeIndex >= 0 && static_cast<size_t>(bone.nodeIndex) < globals.size())
            boneMatrices[bi] = scale * (globals[static_cast<size_t>(bone.nodeIndex)] * bone.inverseBind);
    }
    return boneMatrices;
}

EvaluatedSkinPose InxSkinnedMesh::MakeEvaluatedPose(std::vector<glm::mat4> globals,
                                                    std::vector<SkinnedNodePose> localPoses) const
{
    auto palette = BuildPalette(globals, scaleFactor);
    return {std::move(palette), std::move(globals), std::move(localPoses)};
}

std::vector<glm::mat4> InxSkinnedMesh::BuildBoneMatrices(const SkinnedSampleRequest &request,
                                                         const InxSkinnedMesh *animationSource,
                                                         const InxSkinnedMesh *blendAnimationSource) const
{
    return BuildPalette(EvaluateNodeGlobals(request, animationSource, blendAnimationSource), 1.0f);
}

std::vector<glm::mat4> InxSkinnedMesh::BuildBoneMatricesFromPoseStack(
    const std::vector<PoseStackLayer> &layers,
    const std::vector<std::shared_ptr<const InxSkinnedMesh>> &animationSources) const
{
    return BuildPalette(EvaluatePoseStackGlobals(layers, animationSources), 1.0f);
}

std::vector<glm::mat4> InxSkinnedMesh::BuildGpuBonePalette(const SkinnedSampleRequest &request,
                                                           const InxSkinnedMesh *animationSource,
                                                           const InxSkinnedMesh *blendAnimationSource) const
{
    return MakeEvaluatedPose(EvaluateNodeGlobals(request, animationSource, blendAnimationSource)).palette;
}

std::vector<glm::mat4> InxSkinnedMesh::BuildGpuBonePaletteFromPoseStack(
    const std::vector<PoseStackLayer> &layers,
    const std::vector<std::shared_ptr<const InxSkinnedMesh>> &animationSources) const
{
    return EvaluatePoseStack(layers, animationSources).palette;
}

EvaluatedSkinPose
InxSkinnedMesh::EvaluatePoseStack(const std::vector<PoseStackLayer> &layers,
                                  const std::vector<std::shared_ptr<const InxSkinnedMesh>> &animationSources) const
{
    std::vector<SkinnedNodePose> locals;
    auto globals = EvaluatePoseStackGlobals(layers, animationSources, &locals);
    return MakeEvaluatedPose(std::move(globals), std::move(locals));
}

void InxSkinnedMesh::EvaluatePoseStackLocalPoses(
    const std::vector<PoseStackLayer> &layers,
    const std::vector<std::shared_ptr<const InxSkinnedMesh>> &animationSources,
    std::vector<SkinnedNodePose> &outLocalPoses) const
{
    const size_t N = skeleton.nodes.size();
    outLocalPoses.clear();
    outLocalPoses.reserve(N);

    struct LocalPoseStackScratch
    {
        std::vector<SkinnedNodePose> layerPoses;
        std::vector<glm::vec3> posSum;
        std::vector<glm::vec3> scaleSum;
        std::vector<glm::quat> rotAccum;
        std::vector<float> wSum;
    };
    thread_local LocalPoseStackScratch s_scratch;

    const auto &bind = skeleton.GetBindLocalPoses();

    s_scratch.posSum.assign(N, glm::vec3(0.0f));
    s_scratch.scaleSum.assign(N, glm::vec3(0.0f));
    s_scratch.rotAccum.assign(N, glm::quat(0.0f, 0.0f, 0.0f, 0.0f));
    s_scratch.wSum.assign(N, 0.0f);
    auto &posSum = s_scratch.posSum;
    auto &scaleSum = s_scratch.scaleSum;
    auto &rotAccum = s_scratch.rotAccum;
    auto &wSum = s_scratch.wSum;

    bool anyAdditive = false;
    bool anyMasks = false;
    bool anyGroups = false;
    for (const auto &layer : layers) {
        anyAdditive |= layer.additive;
        anyMasks |= !layer.boneMask.empty();
        anyGroups |= (!layer.blendGroup.empty() && !layer.additive);
    }

    std::vector<glm::vec3> addPos;
    std::vector<glm::vec3> addScale;
    std::vector<glm::quat> addRot;
    std::vector<uint8_t> hasAdd;
    if (anyAdditive) {
        addPos.assign(N, glm::vec3(0.0f));
        addScale.assign(N, glm::vec3(0.0f));
        addRot.assign(N, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        hasAdd.assign(N, 0u);
    }

    std::vector<std::vector<uint8_t>> masks;
    if (anyMasks) {
        masks.resize(layers.size());
        for (size_t index = 0; index < layers.size(); ++index) {
            const auto &names = layers[index].boneMask;
            if (names.empty())
                continue;
            auto &mask = masks[index];
            mask.assign(N, 0);
            for (const auto &name : names) {
                const auto node = skeleton.nodeByName.find(name);
                if (node != skeleton.nodeByName.end())
                    mask[static_cast<size_t>(node->second)] = 1;
            }
        }
    }

    std::unordered_map<std::string, std::vector<float>> groupCoverage;
    if (anyGroups) {
        for (size_t index = 0; index < layers.size(); ++index) {
            const auto &layer = layers[index];
            if (layer.blendGroup.empty() || layer.additive)
                continue;
            auto &coverage = groupCoverage.try_emplace(layer.blendGroup, N, 0.0f).first->second;
            const float weight = glm::clamp(layer.weight, 0.0f, 1.0f);
            if (!anyMasks || masks[index].empty()) {
                for (float &value : coverage)
                    value += weight;
            } else {
                for (size_t ni = 0; ni < N; ++ni)
                    if (masks[index][ni])
                        coverage[ni] += weight;
            }
        }
    }

    static const std::vector<uint8_t> kEmptyMask;
    for (size_t layerIndex = 0; layerIndex < layers.size(); ++layerIndex) {
        const PoseStackLayer &layer = layers[layerIndex];
        const float weight = glm::clamp(layer.weight, 0.0f, 1.0f) * glm::clamp(layer.groupWeight, 0.0f, 1.0f);
        if (weight <= kEpsilon)
            continue;
        const auto group = anyGroups ? groupCoverage.find(layer.blendGroup) : groupCoverage.end();
        const InxSkinnedMesh *source = layerIndex < animationSources.size() && animationSources[layerIndex]
                                           ? animationSources[layerIndex].get()
                                           : this;
        const SkinnedRuntimeAnimation *anim = source->FindAnimation(layer.takeName);
        if (anim && source != this) {
            std::string compatibilityReason;
            if (!IsAnimationCompatible(*source, *anim, &compatibilityReason))
                throw std::invalid_argument("pose-stack animation source skeleton is incompatible with render model: " +
                                            compatibilityReason);
        }
        const double tTicks = ToAnimationTicks(anim, layer.timeSeconds, layer.loop);
        const SkeletonRetargetMap retarget =
            anim && source != this ? BuildRetargetMap(*source, *anim) : SkeletonRetargetMap{};
        BuildRetargetedLocalPosesInto(source->skeleton, anim, retarget, tTicks, s_scratch.layerPoses);
        const auto &retargetedPoses = s_scratch.layerPoses;

        const auto &mask = anyMasks ? masks[layerIndex] : kEmptyMask;
        for (size_t ni = 0; ni < N; ++ni) {
            if (!mask.empty() && !mask[ni])
                continue;
            const float w = group == groupCoverage.end() ? weight : weight / std::max(group->second[ni], 1.0f);
            const SkinnedNodePose &pose = retargetedPoses[ni];
            if (layer.additive) {
                addPos[ni] += (pose.translation - bind[ni].translation) * w;
                addScale[ni] += (pose.scale - bind[ni].scale) * w;
                glm::quat delta = glm::normalize(pose.rotation * glm::inverse(bind[ni].rotation));
                glm::quat scaled = glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), delta, w);
                addRot[ni] = glm::normalize(scaled * addRot[ni]);
                hasAdd[ni] = 1u;
            } else {
                posSum[ni] += pose.translation * w;
                scaleSum[ni] += pose.scale * w;
                glm::quat q = pose.rotation;
                if (wSum[ni] > 0.0f && glm::dot(rotAccum[ni], q) < 0.0f)
                    q = -q;
                rotAccum[ni] += q * w;
                wSum[ni] += w;
            }
        }
    }

    for (size_t ni = 0; ni < N; ++ni) {
        SkinnedNodePose finalPose = bind[ni];
        if (wSum[ni] > kEpsilon) {
            const float coverage = glm::clamp(wSum[ni], 0.0f, 1.0f);
            SkinnedNodePose avg;
            avg.translation = posSum[ni] / wSum[ni];
            avg.scale = scaleSum[ni] / wSum[ni];
            avg.rotation = glm::normalize(rotAccum[ni]);
            finalPose.translation = glm::mix(bind[ni].translation, avg.translation, coverage);
            finalPose.scale = glm::mix(bind[ni].scale, avg.scale, coverage);
            finalPose.rotation = glm::normalize(glm::slerp(bind[ni].rotation, avg.rotation, coverage));
        }
        if (anyAdditive && hasAdd[ni]) {
            finalPose.translation += addPos[ni];
            finalPose.scale += addScale[ni];
            finalPose.rotation = glm::normalize(addRot[ni] * finalPose.rotation);
        }
        outLocalPoses.push_back(finalPose);
    }
}

void InxSkinnedMesh::InvalidatePoseCache() const
{
    m_gpuPaletteCache.clear();
    m_gpuPaletteCacheOrder.clear();
    m_boundsSlices.clear();
    skeleton.InvalidateBindPoses();
}

std::shared_ptr<const EvaluatedSkinPose>
InxSkinnedMesh::GetOrBuildEvaluatedPose(const SkinnedSampleRequest &request, const InxSkinnedMesh *animationSource,
                                        const InxSkinnedMesh *blendAnimationSource) const
{
    PaletteCacheKey key = MakePaletteCacheKey(request, animationSource, blendAnimationSource);
    auto it = m_gpuPaletteCache.find(key);
    if (it != m_gpuPaletteCache.end())
        return it->second;

    std::vector<SkinnedNodePose> locals;
    auto globals = EvaluateNodeGlobals(request, animationSource, blendAnimationSource, &locals);
    auto pose = std::make_shared<const EvaluatedSkinPose>(MakeEvaluatedPose(std::move(globals), std::move(locals)));
    m_gpuPaletteCache.emplace(key, pose);
    m_gpuPaletteCacheOrder.push_back(key);

    while (m_gpuPaletteCacheOrder.size() > kMaxGpuPaletteCacheEntries) {
        m_gpuPaletteCache.erase(m_gpuPaletteCacheOrder.front());
        m_gpuPaletteCacheOrder.pop_front();
    }

    return pose;
}

std::shared_ptr<const std::vector<glm::mat4>>
InxSkinnedMesh::GetOrBuildGpuBonePalette(const SkinnedSampleRequest &request, const InxSkinnedMesh *animationSource,
                                         const InxSkinnedMesh *blendAnimationSource) const
{
    const auto pose = GetOrBuildEvaluatedPose(request, animationSource, blendAnimationSource);
    return {pose, &pose->palette};
}

std::vector<glm::mat4> InxSkinnedMesh::GetSkeletonNodeWorldMatrices(const EvaluatedSkinPose &pose,
                                                                    const std::vector<std::string> &nodeNames,
                                                                    const glm::mat4 &drawWorld) const
{
    const glm::mat4 scaledWorld = drawWorld * glm::scale(glm::mat4(1.0f), glm::vec3(scaleFactor));
    const glm::mat4 inverseScale = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / scaleFactor));
    std::vector<glm::mat4> result;
    result.reserve(nodeNames.size());
    for (const auto &name : nodeNames) {
        const auto node = skeleton.nodeByName.find(name);
        if (node == skeleton.nodeByName.end())
            throw std::invalid_argument("Skeleton node does not exist: " + name);
        result.push_back(scaledWorld * pose.nodeGlobals.at(static_cast<size_t>(node->second)) * inverseScale);
    }
    return result;
}

std::vector<Vertex> InxSkinnedMesh::SampleVertices(const SkinnedSampleRequest &request) const
{
    std::vector<Vertex> outVertices = baseVertices;
    if (outVertices.empty())
        return outVertices;

    if (skeleton.bones.empty()) {
        for (auto &v : outVertices)
            v.pos *= scaleFactor;
        return outVertices;
    }

    const std::vector<glm::mat4> boneMatrices = BuildBoneMatrices(request, nullptr, nullptr);

    for (size_t vi = 0; vi < outVertices.size() && vi < influences.size(); ++vi) {
        const Vertex &base = baseVertices[vi];
        const SkinInfluence &inf = influences[vi];

        glm::vec4 p(0.0f);
        glm::vec3 n(0.0f);
        glm::vec3 tangent(0.0f);
        float total = 0.0f;

        for (uint32_t i = 0; i < kMaxSkinInfluences; ++i) {
            const float w = inf.weight[i];
            const uint32_t bi = inf.boneIndex[i];
            if (w <= 0.0f || bi >= boneMatrices.size())
                continue;
            const glm::mat4 &m = boneMatrices[bi];
            p += w * (m * glm::vec4(base.pos, 1.0f));
            n += w * (glm::mat3(m) * base.normal);
            tangent += w * (glm::mat3(m) * glm::vec3(base.tangent));
            total += w;
        }

        if (total > kEpsilon) {
            outVertices[vi].pos = glm::vec3(p) * scaleFactor;
            if (glm::length2(n) > kEpsilon)
                outVertices[vi].normal = glm::normalize(n);
            if (glm::length2(tangent) > kEpsilon)
                outVertices[vi].tangent = glm::vec4(glm::normalize(tangent), base.tangent.w);
        } else {
            outVertices[vi].pos = base.pos * scaleFactor;
        }
    }
    return outVertices;
}

bool InxSkinnedMesh::ComputeSkinnedBounds(const std::vector<glm::mat4> &palette, glm::vec3 &outMin, glm::vec3 &outMax,
                                          int32_t nodeGroup, int32_t submeshIndex) const
{
    if (baseVertices.empty())
        return false;
    if (m_boundsVertices != baseVertices.data() || m_boundsVertexCount != baseVertices.size() ||
        m_boundsSubmeshes != subMeshes.data() || m_boundsSubmeshCount != subMeshes.size()) {
        m_boundsSlices.clear();
        m_boundsVertices = baseVertices.data();
        m_boundsVertexCount = baseVertices.size();
        m_boundsSubmeshes = subMeshes.data();
        m_boundsSubmeshCount = subMeshes.size();
    }
    auto found = std::find_if(m_boundsSlices.begin(), m_boundsSlices.end(), [&](const auto &slice) {
        return slice.nodeGroup == nodeGroup && slice.submeshIndex == submeshIndex && slice.paletteSize == palette.size();
    });
    if (found == m_boundsSlices.end()) {
        // Bound derived storage even for callers cycling arbitrary slice keys.
        if (m_boundsSlices.size() == 64)
            m_boundsSlices.erase(m_boundsSlices.begin());
        auto &slice = m_boundsSlices.emplace_back();
        slice.nodeGroup = nodeGroup;
        slice.submeshIndex = submeshIndex;
        slice.paletteSize = palette.size();
        std::vector<BoundsBone> envelopes(palette.size());
        for (size_t bone = 0; bone < envelopes.size(); ++bone) {
            envelopes[bone].index = static_cast<uint32_t>(bone);
            envelopes[bone].minimum = glm::dvec4(std::numeric_limits<double>::infinity());
            envelopes[bone].maximum = -envelopes[bone].minimum;
        }
        const auto includeVertex = [&](size_t index) {
            const auto &vertex = baseVertices[index];
            double total = 0.0;
            bool positive = !palette.empty() && vertex.boneIndices.w != 0x4C494E45u;
            for (size_t component = 0; component < kMaxSkinInfluences; ++component) {
                const float weight = vertex.boneWeights[component];
                positive &= std::isfinite(weight) && weight >= 0.0f;
                total += weight;
            }
            const glm::dvec4 position = glm::dvec4(vertex.pos, 1.0) * total;
            positive &= total > 0.0 && std::isfinite(position.x) && std::isfinite(position.y) &&
                        std::isfinite(position.z) && std::isfinite(position.w);
            if (!positive) {
                slice.exceptionalVertices.push_back(index);
                return;
            }
            // For s=sum(weights)>0, raw GPU skinning is a convex combination
            // (weights/s) of M_b * (s*position,s). The fourth interval preserves
            // non-unit sums; no near-one normalization assumption is needed.
            for (size_t component = 0; component < kMaxSkinInfluences; ++component) {
                if (vertex.boneWeights[component] == 0.0f)
                    continue;
                auto &bone = envelopes[(std::min)(size_t(vertex.boneIndices[component]), palette.size() - 1)];
                bone.minimum = glm::min(bone.minimum, position);
                bone.maximum = glm::max(bone.maximum, position);
            }
        };
        const bool selectedSubmesh = submeshIndex >= 0 && static_cast<size_t>(submeshIndex) < subMeshes.size();
        if (selectedSubmesh || (nodeGroup >= 0 && !subMeshes.empty())) {
            for (size_t index = 0; index < subMeshes.size(); ++index) {
                const auto &submesh = subMeshes[index];
                if (selectedSubmesh ? index != static_cast<size_t>(submeshIndex)
                                    : static_cast<int32_t>(submesh.nodeGroup) != nodeGroup)
                    continue;
                const size_t end = (std::min)(baseVertices.size(), size_t(submesh.vertexStart) + submesh.vertexCount);
                for (size_t index = submesh.vertexStart; index < end; ++index)
                    includeVertex(index);
            }
        } else {
            for (size_t index = 0; index < baseVertices.size(); ++index)
                includeVertex(index);
        }
        for (auto &bone : envelopes)
            if (bone.minimum.w <= bone.maximum.w)
                slice.bones.push_back(std::move(bone));
        found = std::prev(m_boundsSlices.end());
    }

    outMin = glm::vec3(std::numeric_limits<float>::max());
    outMax = glm::vec3(std::numeric_limits<float>::lowest());
    const auto includeInterval = [&](glm::dvec3 minimum, glm::dvec3 maximum, glm::dvec3 magnitude) {
        // Cover float matrix blending and dot-product rounding, including FMA
        // differences between CPU bounds and GPU skinning. Compute intervals
        // in double and round their final conversion outwards.
        const glm::dvec3 error = magnitude * (32.0 * std::numeric_limits<float>::epsilon()) +
                                glm::dvec3(64.0 * std::numeric_limits<float>::denorm_min());
        for (size_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(minimum[axis]) || !std::isfinite(maximum[axis])) {
                outMin[axis] = -std::numeric_limits<float>::infinity();
                outMax[axis] = std::numeric_limits<float>::infinity();
            } else {
                outMin[axis] = (std::min)(outMin[axis], std::nextafter(static_cast<float>(minimum[axis] - error[axis]),
                                                                   -std::numeric_limits<float>::infinity()));
                outMax[axis] = (std::max)(outMax[axis], std::nextafter(static_cast<float>(maximum[axis] + error[axis]),
                                                                   std::numeric_limits<float>::infinity()));
            }
        }
    };
    for (const auto &bone : found->bones) {
        glm::dvec3 minimum(0.0), maximum(0.0), magnitude(0.0);
        for (size_t component = 0; component < 4; ++component) {
            const glm::dvec3 column(palette[bone.index][component]);
            const auto a = column * bone.minimum[component], b = column * bone.maximum[component];
            minimum += glm::min(a, b);
            maximum += glm::max(a, b);
            magnitude += glm::max(glm::abs(a), glm::abs(b));
        }
        includeInterval(minimum, maximum, magnitude);
    }
    for (const auto index : found->exceptionalVertices) {
        const auto &vertex = baseVertices[index];
        glm::dvec3 position(vertex.pos), magnitude = glm::abs(position);
        if (!palette.empty() && vertex.boneIndices.w != 0x4C494E45u) {
            position = magnitude = glm::dvec3(0.0);
            for (size_t influence = 0; influence < kMaxSkinInfluences; ++influence) {
                const auto &matrix = palette[(std::min)(size_t(vertex.boneIndices[influence]), palette.size() - 1)];
                for (size_t component = 0; component < 4; ++component) {
                    const auto term = glm::dvec3(matrix[component]) * double(vertex.boneWeights[influence]) *
                                      (component == 3 ? 1.0 : double(vertex.pos[component]));
                    position += term;
                    magnitude += glm::abs(term);
                }
            }
        }
        includeInterval(position, position, magnitude);
    }
    return outMin.x <= outMax.x && outMin.y <= outMax.y && outMin.z <= outMax.z;
}

} // namespace infernux
