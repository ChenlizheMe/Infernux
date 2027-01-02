// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "PhysicsRayIndex.h"
#include "InxPhyGpuCollisionModel.h"

#include <algorithm>
#include <core/threading/JobSystem.h>
#include <cstring>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <mutex>
#include <utility>

namespace infernux::physics::inxphygpu
{
namespace
{
constexpr uint32_t RefitSubtreeSize = 128;

struct NodeInfo
{
    uint32_t height = 0;
    uint32_t primitives = 0;
};

uint32_t AppendIndices(std::vector<RayIndexWord> &records, const std::vector<uint32_t> &indices)
{
    const auto offset = static_cast<uint32_t>(records.size());
    records.resize(records.size() + (indices.size() + 3) / 4);
    for (size_t index = 0; index < indices.size(); ++index)
        records[offset + index / 4][index % 4] = indices[index];
    return offset;
}

std::vector<uint32_t> BuildEscapeLinks(const std::vector<spatial::BvhNode> &nodes)
{
    const auto count = static_cast<uint32_t>(nodes.size());
    std::vector<uint32_t> links(count, count);
    for (uint32_t index = 0; index < count; ++index) {
        const auto &node = nodes[index];
        if (!(node.second & spatial::kBvhLeafBit)) {
            links[node.first] = node.second;
            links[node.second] = links[index];
        }
    }
    return links;
}

PhysicsRayIndex PackPhysicsRayIndexTree(const spatial::Bvh &tree, const std::vector<uint32_t> &ordered,
                                        const std::vector<uint32_t> &planeIds)
{
    PhysicsRayIndex result;
    const auto count = static_cast<uint32_t>(tree.nodes.size());
    result.nodeCount = count;
    std::vector<NodeInfo> info(count);
    for (uint32_t end = count; end > 0; --end) {
        const auto &node = tree.nodes[end - 1];
        auto &entry = info[end - 1];
        if (node.second & spatial::kBvhLeafBit) {
            entry.primitives = node.second & ~spatial::kBvhLeafBit;
        } else {
            entry.height = 1 + std::max(info[node.first].height, info[node.second].height);
            entry.primitives = info[node.first].primitives + info[node.second].primitives;
        }
    }
    auto &records = result.records;
    records.reserve(2 + count + (ordered.size() + 3) / 4 + (planeIds.size() + 3) / 4 + count / 2 + 16);
    records.resize(2 + count);
    // Preorder keeps each subtree contiguous. The packed escape links also
    // mark our batch boundaries, so no second copy of those links is needed.
    if (count)
        records[2][2] = count;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &node = tree.nodes[i];
        auto &row = records[2 + i];
        row[0] = node.first;
        row[1] = node.second;
        if (!(node.second & spatial::kBvhLeafBit)) {
            records[2 + node.first][2] = node.second;
            records[2 + node.second][2] = row[2];
        }
    }

    const auto order = AppendIndices(records, ordered);
    const auto planes = AppendIndices(records, planeIds);
    records[0] = {2, order, planes, static_cast<uint32_t>(planeIds.size())};

    for (uint32_t i = 0; i < count;) {
        if (info[i].primitives <= RefitSubtreeSize) {
            ++result.refitSubtrees;
            i = records[2 + i][2];
        } else {
            ++i;
        }
    }
    result.refitRoot = result.refitSubtrees > 1;
    const auto batchStart = static_cast<uint32_t>(records.size());
    records[1] = {count, batchStart, result.refitSubtrees, static_cast<uint32_t>(result.refitRoot)};
    records.resize(records.size() + result.refitSubtrees + result.refitRoot);

    // Count the nodes at each height and pack them directly into the final
    // buffer. Retain ascending node order within a level and skip empty levels.
    struct Level
    {
        uint32_t offset = 0;
        uint32_t size = 0;
    };
    std::vector<Level> levels(count ? info.front().height + 1 : 0);
    uint32_t batch = batchStart;
    const auto emit = [&](uint32_t begin, uint32_t end, bool upper) {
        const auto visit = [&](auto &&fn) {
            for (auto i = begin; i < end;) {
                if (upper && info[i].primitives <= RefitSubtreeSize) {
                    i = records[2 + i][2];
                } else {
                    fn(i, levels[info[i].height]);
                    ++i;
                }
            }
        };
        const auto height = info[begin].height + 1;
        std::fill_n(levels.begin(), height, Level{});
        visit([](uint32_t, Level &level) { ++level.size; });
        uint32_t active = 0;
        for (uint32_t h = 0; h < height; ++h)
            active += levels[h].size != 0;
        const auto start = static_cast<uint32_t>(records.size());
        records[batch++] = {start, active, 0, 0};
        records.resize(records.size() + active);
        uint32_t slot = start;
        auto words = static_cast<uint32_t>(records.size());
        for (uint32_t h = 0; h < height; ++h) {
            auto &level = levels[h];
            if (!level.size)
                continue;
            records[slot++] = {words, level.size, 0, 0};
            level.offset = words;
            words += (level.size + 3) / 4;
            level.size = 0;
        }
        records.resize(words);
        visit([&](uint32_t i, Level &level) {
            const auto pos = level.size++;
            records[level.offset + pos / 4][pos % 4] = i;
        });
    };
    for (uint32_t i = 0; i < count;) {
        if (info[i].primitives > RefitSubtreeSize) {
            ++i;
            continue;
        }
        const auto end = records[2 + i][2];
        emit(i, end, false);
        i = end;
    }
    if (result.refitRoot)
        emit(0, count, true);
    return result;
}

struct CachedStaticRayBvh
{
    std::vector<spatial::Bounds> bounds;
    std::shared_ptr<const spatial::Bvh> tree;
};

std::shared_ptr<const spatial::Bvh> AcquireStaticRayBvh(const std::vector<spatial::Bounds> &staticBounds)
{
    static std::mutex s_staticBvhMutex;
    static std::array<CachedStaticRayBvh, 2> s_slots;
    static size_t s_nextSlot = 0;
    {
        std::lock_guard<std::mutex> lock(s_staticBvhMutex);
        for (const auto &slot : s_slots) {
            if (slot.tree && slot.bounds.size() == staticBounds.size() &&
                std::memcmp(slot.bounds.data(), staticBounds.data(), staticBounds.size() * sizeof(spatial::Bounds)) ==
                    0) {
                return slot.tree;
            }
        }
    }
    auto built = std::make_shared<spatial::Bvh>(spatial::BuildBvh(staticBounds));
    {
        std::lock_guard<std::mutex> lock(s_staticBvhMutex);
        s_slots[s_nextSlot] = {staticBounds, built};
        s_nextSlot = (s_nextSlot + 1) % s_slots.size();
    }
    return built;
}

spatial::Bvh BuildParallelDynamicBvh(const std::vector<spatial::Bounds> &bounds)
{
    const size_t n = bounds.size();
    if (n < 256u || !JobSystem::IsAvailable() || JobSystem::Get().IsInline() ||
        JobSystem::Get().GetWorkerCount() <= 1u) {
        return spatial::BuildBvh(bounds);
    }

    std::vector<glm::vec3> centers(n);
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        const auto &b = bounds[i];
        for (unsigned c = 0; c < 3; ++c) {
            if (!std::isfinite(b.minimum[c]) || !std::isfinite(b.maximum[c]) || b.minimum[c] > b.maximum[c])
                throw std::invalid_argument("BVH requires finite, ordered primitive bounds");
        }
        centers[i] = b.Center();
        order[i] = i;
    }

    struct TopNode
    {
        uint32_t first = 0;
        uint32_t end = 0;
        uint32_t left = UINT32_MAX;
        uint32_t right = UINT32_MAX;
        uint32_t sliceIndex = UINT32_MAX;
    };

    constexpr uint32_t kBucketCount = 12u;
    const uint32_t maxDepth = n >= 512u ? 3u : 2u;
    std::vector<TopNode> topNodes;
    topNodes.reserve(15);
    std::vector<std::pair<uint32_t, uint32_t>> slices;
    slices.reserve(8);
    std::vector<uint32_t> scratch(n);

    const auto splitTop = [&](auto &&self, uint32_t first, uint32_t end, uint32_t depth) -> uint32_t {
        const uint32_t nodeIdx = static_cast<uint32_t>(topNodes.size());
        topNodes.push_back({first, end});
        const uint32_t count = end - first;
        if (depth >= maxDepth || count <= 64u) {
            topNodes[nodeIdx].sliceIndex = static_cast<uint32_t>(slices.size());
            slices.emplace_back(first, end);
            return nodeIdx;
        }

        spatial::Bounds centerBounds;
        for (uint32_t i = first; i < end; ++i) {
            const auto c = centers[order[i]];
            centerBounds.minimum = glm::min(centerBounds.minimum, c);
            centerBounds.maximum = glm::max(centerBounds.maximum, c);
        }

        double bestCost = std::numeric_limits<double>::infinity();
        double bestMin = 0.0;
        double bestBucketsPerUnit = 0.0;
        uint32_t bestLeftCount = 0;
        uint32_t bestLastLeftBucket = 0;
        unsigned bestAxis = 0;

        for (unsigned axis = 0; axis < 3; ++axis) {
            const double extent = static_cast<double>(centerBounds.maximum[axis]) - centerBounds.minimum[axis];
            if (extent == 0.0)
                continue;
            const double minimum = centerBounds.minimum[axis];
            const double bucketsPerUnit = static_cast<double>(kBucketCount) / extent;
            std::array<spatial::Bounds, kBucketCount> bucketBounds{};
            std::array<uint32_t, kBucketCount> bucketCounts{};
            for (uint32_t i = first; i < end; ++i) {
                const uint32_t p = order[i];
                const auto bIdx =
                    std::min(static_cast<uint32_t>((centers[p][axis] - minimum) * bucketsPerUnit), kBucketCount - 1u);
                bucketBounds[bIdx].Include(bounds[p]);
                ++bucketCounts[bIdx];
            }

            std::array<double, kBucketCount - 1u> rightCost{};
            spatial::Bounds rightB;
            uint32_t rightC = 0;
            for (uint32_t bIdx = kBucketCount - 1u; bIdx > 0u; --bIdx) {
                rightB.Include(bucketBounds[bIdx]);
                rightC += bucketCounts[bIdx];
                rightCost[bIdx - 1u] = rightC ? rightC * rightB.Area() : 0.0;
            }

            spatial::Bounds leftB;
            uint32_t leftC = 0;
            for (uint32_t bIdx = 0; bIdx < kBucketCount - 1u; ++bIdx) {
                leftB.Include(bucketBounds[bIdx]);
                leftC += bucketCounts[bIdx];
                const uint32_t rem = count - leftC;
                if (leftC == 0u || rem == 0u)
                    continue;
                const double cost = leftC * leftB.Area() + rightCost[bIdx];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestMin = minimum;
                    bestBucketsPerUnit = bucketsPerUnit;
                    bestLeftCount = leftC;
                    bestLastLeftBucket = bIdx;
                    bestAxis = axis;
                }
            }
        }

        uint32_t middle = first + count / 2u;
        if (bestLeftCount != 0u) {
            uint32_t l = first;
            uint32_t r = first + bestLeftCount;
            for (uint32_t i = first; i < end; ++i) {
                const uint32_t p = order[i];
                const auto bIdx = std::min(static_cast<uint32_t>((centers[p][bestAxis] - bestMin) * bestBucketsPerUnit),
                                           kBucketCount - 1u);
                scratch[(bIdx <= bestLastLeftBucket) ? l++ : r++] = p;
            }
            std::memcpy(order.data() + first, scratch.data() + first, count * sizeof(uint32_t));
            middle = first + bestLeftCount;
        }

        const uint32_t leftChild = self(self, first, middle, depth + 1u);
        const uint32_t rightChild = self(self, middle, end, depth + 1u);
        topNodes[nodeIdx].left = leftChild;
        topNodes[nodeIdx].right = rightChild;
        return nodeIdx;
    };

    (void)splitTop(splitTop, 0u, static_cast<uint32_t>(n), 0u);
    if (slices.size() <= 1u)
        return spatial::BuildBvh(bounds);

    std::vector<spatial::Bvh> subTrees(slices.size());
    JobSystem::Get().ParallelFor(
        static_cast<uint32_t>(slices.size()),
        [&](uint32_t s) {
            const auto [first, end] = slices[s];
            std::vector<spatial::Bounds> subBounds;
            subBounds.reserve(end - first);
            for (uint32_t i = first; i < end; ++i)
                subBounds.push_back(bounds[order[i]]);
            subTrees[s] = spatial::BuildBvh(subBounds);
        },
        JobDomain::Default, JobPriority::High);

    size_t totalNodes = topNodes.size() - slices.size();
    for (const auto &sub : subTrees)
        totalNodes += sub.nodes.size();

    spatial::Bvh result;
    result.nodes.reserve(totalNodes);
    result.primitiveOrder.reserve(n);

    const auto emitTop = [&](auto &&self, uint32_t topIdx) -> uint32_t {
        const auto &top = topNodes[topIdx];
        if (top.sliceIndex != UINT32_MAX) {
            const auto &sub = subTrees[top.sliceIndex];
            const auto [sliceFirst, sliceEnd] = slices[top.sliceIndex];
            (void)sliceEnd;
            const uint32_t nodeBase = static_cast<uint32_t>(result.nodes.size());
            const uint32_t primBase = static_cast<uint32_t>(result.primitiveOrder.size());
            for (const uint32_t localIdx : sub.primitiveOrder)
                result.primitiveOrder.push_back(order[sliceFirst + localIdx]);
            for (const auto &node : sub.nodes)
                result.nodes.push_back(spatial::RelocateBvhNode(node, nodeBase, primBase));
            return nodeBase;
        }
        const uint32_t outIdx = static_cast<uint32_t>(result.nodes.size());
        result.nodes.push_back({});
        const uint32_t leftOut = self(self, top.left);
        const uint32_t rightOut = self(self, top.right);
        const auto &lNode = result.nodes[leftOut];
        const auto &rNode = result.nodes[rightOut];
        result.nodes[outIdx] = {
            {std::min(lNode.minimum[0], rNode.minimum[0]), std::min(lNode.minimum[1], rNode.minimum[1]),
             std::min(lNode.minimum[2], rNode.minimum[2])},
            leftOut,
            {std::max(lNode.maximum[0], rNode.maximum[0]), std::max(lNode.maximum[1], rNode.maximum[1]),
             std::max(lNode.maximum[2], rNode.maximum[2])},
            rightOut};
        return outIdx;
    };
    (void)emitTop(emitTop, 0u);
    return result;
}

std::vector<LazyRayBodyFrame> CaptureRayBodyFrames(const InxPhyGpuModel &model,
                                                   const InxPhyGpuWorldInitialState *reference)
{
    std::vector<LazyRayBodyFrame> bodies(model.bodies.size());
    for (uint32_t index = 1; index < model.bodies.size(); ++index) {
        const auto &body = model.bodies[index];
        auto pose = body.pose;
        if (reference) {
            if (body.hierarchy[3] != NoModelIndex) {
                pose = reference->kinematicPoses[body.hierarchy[3]];
            } else if (body.dofs[2] != 0) {
                pose = reference->staticPoses[body.dofs[2] - 1];
            } else if (body.hierarchy[2] != 0) {
                const auto &joint = model.joints[body.hierarchy[1]];
                if (joint.indices[0] == static_cast<uint32_t>(ModelJointType::Free)) {
                    const auto *state = reference->positions.data() + joint.indices[1];
                    pose = {{state[0], state[1], state[2], 0.0f}, {state[3], state[4], state[5], state[6]}};
                }
            }
        }
        const auto &p = pose.position;
        const auto &q = pose.rotation;
        const uint32_t parentIdx = body.hierarchy[0];
        const bool isStatic = parentIdx == 0 && body.dofs[1] == 0 && body.hierarchy[3] == NoModelIndex;
        if (parentIdx == 0) {
            bodies[index] = {{p[0], p[1], p[2]}, {q[0], q[1], q[2], q[3]}, isStatic};
        } else {
            const auto &parent = bodies[parentIdx];
            bodies[index] = {parent.position + parent.rotation * glm::vec3(p[0], p[1], p[2]),
                             parent.rotation * glm::quat(q[0], q[1], q[2], q[3]), false};
        }
    }
    return bodies;
}

PhysicsRayIndex BuildInxPhyGpuRayIndexFromFrames(const std::vector<LazyRayBodyFrame> &bodies,
                                                 const std::vector<ModelGeometry> &geometries,
                                                 const std::vector<InxPhyGpuLocalBound> &localBounds)
{
    std::vector<spatial::Bounds> staticBounds, dynamicBounds;
    std::vector<uint32_t> staticIds, dynamicIds, planes;
    staticBounds.reserve(geometries.size());
    staticIds.reserve(geometries.size());
    dynamicBounds.reserve(geometries.size() / 2);
    dynamicIds.reserve(geometries.size() / 2);
    for (uint32_t index = 0; index < geometries.size(); ++index) {
        const auto &geometry = geometries[index];
        if (geometry.indices[1] == Plane) {
            planes.push_back(index);
            continue;
        }
        const uint32_t bodyIdx = geometry.indices[0];
        const auto &bodyFrame = bodies[bodyIdx];
        const auto &gp = geometry.pose.position;
        const auto &gq = geometry.pose.rotation;
        const glm::vec3 framePos = bodyFrame.position + bodyFrame.rotation * glm::vec3(gp[0], gp[1], gp[2]);
        const glm::quat frameRot = bodyFrame.rotation * glm::quat(gq[0], gq[1], gq[2], gq[3]);
        const auto &shape = localBounds[index];
        const auto &p = shape.center;
        const auto &h = shape.halfExtent;
        const auto rotation = glm::mat3_cast(frameRot);
        const auto center = framePos + rotation * glm::vec3(p[0], p[1], p[2]);
        const auto extent = glm::abs(rotation[0]) * h[0] + glm::abs(rotation[1]) * h[1] + glm::abs(rotation[2]) * h[2];
        const spatial::Bounds worldBound{center - extent, center + extent};
        if (bodyFrame.isStatic) {
            staticBounds.push_back(worldBound);
            staticIds.push_back(index);
        } else {
            dynamicBounds.push_back(worldBound);
            dynamicIds.push_back(index);
        }
    }
    if (staticBounds.empty()) {
        const spatial::Bvh dynamicTree = BuildParallelDynamicBvh(dynamicBounds);
        std::vector<uint32_t> ordered;
        ordered.reserve(dynamicIds.size());
        for (const auto idx : dynamicTree.primitiveOrder)
            ordered.push_back(dynamicIds[idx]);
        return PackPhysicsRayIndexTree(dynamicTree, ordered, planes);
    }
    const auto staticTree = AcquireStaticRayBvh(staticBounds);
    if (dynamicBounds.empty()) {
        std::vector<uint32_t> ordered;
        ordered.reserve(staticIds.size());
        for (const auto idx : staticTree->primitiveOrder)
            ordered.push_back(staticIds[idx]);
        return PackPhysicsRayIndexTree(*staticTree, ordered, planes);
    }

    const spatial::Bvh dynamicTree = BuildParallelDynamicBvh(dynamicBounds);
    const auto staticNodes = static_cast<uint32_t>(staticTree->nodes.size());
    const auto dynamicNodes = static_cast<uint32_t>(dynamicTree.nodes.size());
    const auto staticPrims = static_cast<uint32_t>(staticTree->primitiveOrder.size());

    spatial::Bvh merged;
    merged.nodes.reserve(1u + staticNodes + dynamicNodes);
    const auto &sRoot = staticTree->nodes.front();
    const auto &dRoot = dynamicTree.nodes.front();
    const glm::vec3 rootMin = glm::min(glm::vec3(sRoot.minimum[0], sRoot.minimum[1], sRoot.minimum[2]),
                                       glm::vec3(dRoot.minimum[0], dRoot.minimum[1], dRoot.minimum[2]));
    const glm::vec3 rootMax = glm::max(glm::vec3(sRoot.maximum[0], sRoot.maximum[1], sRoot.maximum[2]),
                                       glm::vec3(dRoot.maximum[0], dRoot.maximum[1], dRoot.maximum[2]));
    merged.nodes.push_back(
        {{rootMin.x, rootMin.y, rootMin.z}, 1u, {rootMax.x, rootMax.y, rootMax.z}, 1u + staticNodes});
    for (auto node : staticTree->nodes) {
        if (!(node.second & spatial::kBvhLeafBit)) {
            node.first += 1u;
            node.second += 1u;
        }
        merged.nodes.push_back(node);
    }
    const uint32_t dynNodeOffset = 1u + staticNodes;
    for (auto node : dynamicTree.nodes) {
        if (node.second & spatial::kBvhLeafBit) {
            node.first += staticPrims;
        } else {
            node.first += dynNodeOffset;
            node.second += dynNodeOffset;
        }
        merged.nodes.push_back(node);
    }

    std::vector<uint32_t> ordered;
    ordered.reserve(staticIds.size() + dynamicIds.size());
    for (const auto idx : staticTree->primitiveOrder)
        ordered.push_back(staticIds[idx]);
    for (const auto idx : dynamicTree.primitiveOrder)
        ordered.push_back(dynamicIds[idx]);
    return PackPhysicsRayIndexTree(merged, ordered, planes);
}

} // namespace

PhysicsRayIndex BuildPhysicsRayIndex(const std::vector<spatial::Bounds> &finiteBounds,
                                     const std::vector<uint32_t> &geometryIds, const std::vector<uint32_t> &planeIds)
{
    const spatial::Bvh tree = spatial::BuildBvh(finiteBounds);
    std::vector<uint32_t> ordered;
    ordered.reserve(geometryIds.size());
    for (const auto index : tree.primitiveOrder)
        ordered.push_back(geometryIds[index]);
    return PackPhysicsRayIndexTree(tree, ordered, planeIds);
}

PhysicsRayIndex BuildInxPhyGpuRayIndex(const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                       const InxPhyGpuWorldInitialState *reference)
{
    const auto bodies = CaptureRayBodyFrames(model, reference);
    return BuildInxPhyGpuRayIndexFromFrames(bodies, model.geometries, collision.bounds);
}

LazyRayBvhSource CaptureLazyRayBvhSource(const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                         const InxPhyGpuWorldInitialState *reference)
{
    return {CaptureRayBodyFrames(model, reference), model.geometries, collision.bounds};
}

PhysicsRayIndex BuildRayIndexFromLazySource(const LazyRayBvhSource &source)
{
    return BuildInxPhyGpuRayIndexFromFrames(source.bodies, source.geometries, source.bounds);
}

uint32_t AppendPhysicsRayMesh(std::vector<RayIndexWord> &records, const std::vector<glm::vec3> &vertices,
                              const std::vector<std::array<uint32_t, 3>> &faces, uint32_t vertexBase)
{
    std::vector<spatial::Bounds> bounds;
    bounds.reserve(faces.size());
    for (const auto &face : faces) {
        const auto &a = vertices[face[0]];
        const auto &b = vertices[face[1]];
        const auto &c = vertices[face[2]];
        bounds.push_back({glm::min(a, glm::min(b, c)), glm::max(a, glm::max(b, c))});
    }
    const spatial::Bvh tree = spatial::BuildBvh(bounds);
    const auto escape = BuildEscapeLinks(tree.nodes);
    const auto descriptor = static_cast<uint32_t>(records.size());
    const auto nodeStart = descriptor + 1;
    const auto nodeCount = static_cast<uint32_t>(tree.nodes.size());
    const auto faceStart = nodeStart + 2 * nodeCount;
    records.push_back({nodeStart, faceStart, nodeCount, 0});
    for (uint32_t index = 0; index < nodeCount; ++index) {
        const auto &node = tree.nodes[index];
        const auto &lo = node.minimum;
        const auto &hi = node.maximum;
        records.push_back(
            {glm::floatBitsToUint(lo[0]), glm::floatBitsToUint(lo[1]), glm::floatBitsToUint(lo[2]), node.first});
        records.push_back({glm::floatBitsToUint(hi[0]), glm::floatBitsToUint(hi[1]), glm::floatBitsToUint(hi[2]),
                           (node.second & spatial::kBvhLeafBit) ? node.second : escape[index]});
    }
    for (const auto index : tree.primitiveOrder) {
        const auto &face = faces[index];
        records.push_back({vertexBase + face[0], vertexBase + face[1], vertexBase + face[2], index});
    }
    return descriptor;
}

std::shared_ptr<const InxPhyGpuTriangleMesh::CachedBvh> EnsurePhysicsRayMeshBvh(const InxPhyGpuTriangleMesh &mesh)
{
    static std::mutex s_cacheMutex;
    {
        std::lock_guard<std::mutex> lock(s_cacheMutex);
        if (mesh.cachedBvh)
            return mesh.cachedBvh;
    }

    auto built = std::make_shared<InxPhyGpuTriangleMesh::CachedBvh>();
    built->packedVertices.reserve(mesh.vertices.size());
    float radius = 0.0f;
    for (const auto &vertex : mesh.vertices) {
        built->packedVertices.push_back(
            {glm::floatBitsToUint(vertex.x), glm::floatBitsToUint(vertex.y), glm::floatBitsToUint(vertex.z), 0u});
        radius = std::max(radius, glm::length(vertex));
    }
    built->radius = radius;

    std::vector<spatial::Bounds> bounds;
    bounds.reserve(mesh.faces.size());
    for (const auto &face : mesh.faces) {
        const auto &a = mesh.vertices[face[0]];
        const auto &b = mesh.vertices[face[1]];
        const auto &c = mesh.vertices[face[2]];
        bounds.push_back({glm::min(a, glm::min(b, c)), glm::max(a, glm::max(b, c))});
    }
    const spatial::Bvh tree = spatial::BuildBvh(bounds);
    const auto escape = BuildEscapeLinks(tree.nodes);
    const auto nodeCount = static_cast<uint32_t>(tree.nodes.size());
    built->nodeRecords.reserve(2ull * nodeCount);
    for (uint32_t index = 0; index < nodeCount; ++index) {
        const auto &node = tree.nodes[index];
        const auto &lo = node.minimum;
        const auto &hi = node.maximum;
        built->nodeRecords.push_back(
            {glm::floatBitsToUint(lo[0]), glm::floatBitsToUint(lo[1]), glm::floatBitsToUint(lo[2]), node.first});
        built->nodeRecords.push_back({glm::floatBitsToUint(hi[0]), glm::floatBitsToUint(hi[1]),
                                      glm::floatBitsToUint(hi[2]),
                                      (node.second & spatial::kBvhLeafBit) ? node.second : escape[index]});
    }
    built->primitiveOrder = tree.primitiveOrder;

    const size_t scalarCount = mesh.features.size() * 3u;
    built->packedFeatures.resize((scalarCount + 3u) / 4u, {0u, 0u, 0u, 0u});
    for (size_t f = 0; f < mesh.features.size(); ++f) {
        for (size_t k = 0; k < 3u; ++k) {
            const size_t idx = 3u * f + k;
            built->packedFeatures[idx / 4u][idx % 4u] = mesh.features[f][k];
        }
    }

    std::lock_guard<std::mutex> lock(s_cacheMutex);
    if (!mesh.cachedBvh)
        mesh.cachedBvh = std::move(built);
    return mesh.cachedBvh;
}

uint32_t AppendPhysicsRayMesh(std::vector<RayIndexWord> &records, const InxPhyGpuTriangleMesh &mesh,
                              uint32_t vertexBase)
{
    const auto bvh = EnsurePhysicsRayMeshBvh(mesh);
    const auto descriptor = static_cast<uint32_t>(records.size());
    const auto nodeStart = descriptor + 1u;
    const auto nodeCount = static_cast<uint32_t>(bvh->nodeRecords.size() / 2u);
    const auto faceStart = nodeStart + 2u * nodeCount;
    records.reserve(records.size() + 1u + bvh->nodeRecords.size() + bvh->primitiveOrder.size() +
                    bvh->packedFeatures.size());
    records.push_back({nodeStart, faceStart, nodeCount, 0u});
    records.insert(records.end(), bvh->nodeRecords.begin(), bvh->nodeRecords.end());
    for (const auto index : bvh->primitiveOrder) {
        const auto &face = mesh.faces[index];
        records.push_back({vertexBase + face[0], vertexBase + face[1], vertexBase + face[2], index});
    }
    return descriptor;
}

} // namespace infernux::physics::inxphygpu
