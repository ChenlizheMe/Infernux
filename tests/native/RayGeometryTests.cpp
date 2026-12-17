#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/raytracing/RayEmissive.h>
#include <function/renderer/raytracing/RayGeometry.h>
#include <function/renderer/raytracing/RayShadowChanges.h>
#include <function/renderer/raytracing/RayWideBvh.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

using namespace infernux;
using namespace infernux::raytracing;
using namespace infernux::spatial;

namespace
{
Bounds Visit(const Bvh &tree, const std::vector<Bounds> &primitives, uint32_t nodeIndex, uint32_t depth)
{
    assert(depth <= kBvhMaximumDepth);
    const auto &node = tree.nodes.at(nodeIndex);
    Bounds result;
    if (node.second & kBvhLeafBit) {
        const auto count = node.second & ~kBvhLeafBit;
        assert(count > 0 && count <= kBvhLeafCapacity);
        for (uint32_t i = 0; i < count; ++i)
            result.Include(primitives.at(tree.primitiveOrder.at(node.first + i)));
    } else {
        result.Include(Visit(tree, primitives, node.first, depth + 1));
        result.Include(Visit(tree, primitives, node.second, depth + 1));
    }
    for (unsigned i = 0; i < 3; ++i) {
        assert(result.minimum[i] == node.minimum[i]);
        assert(result.maximum[i] == node.maximum[i]);
    }
    return result;
}

void CheckHierarchy(const std::vector<Bounds> &bounds)
{
    const auto result = BuildBvh(bounds);
    for (const uint32_t window : {1u, 17u}) {
        BvhBuild build(bounds);
        assert(!build.Advance(0));
        assert(!build.Advance(window));
        while (!build.Advance(window)) {
        }
        const auto resumed = build.Take();
        assert(result.primitiveOrder == resumed.primitiveOrder && result.nodes.size() == resumed.nodes.size());
        assert(std::memcmp(result.nodes.data(), resumed.nodes.data(), result.nodes.size() * sizeof(BvhNode)) == 0);
    }
    Visit(result, bounds, 0, 0);
    auto order = result.primitiveOrder;
    std::sort(order.begin(), order.end());
    for (size_t i = 0; i < order.size(); ++i)
        assert(order[i] == i);

    auto moved = bounds;
    moved.back().minimum.x -= 2.0f;
    moved.back().maximum.y += 3.0f;
    auto repeat = result;
    RefitBvh(repeat, moved);
    assert(result.primitiveOrder == repeat.primitiveOrder);
    for (size_t i = 0; i < result.nodes.size(); ++i) {
        assert(result.nodes[i].first == repeat.nodes[i].first);
        assert(result.nodes[i].second == repeat.nodes[i].second);
    }
    Visit(repeat, moved, 0, 0);

    BvhTopology topology;
    topology.primitiveOrder = result.primitiveOrder;
    for (const auto &node : result.nodes)
        topology.links.push_back({node.first, node.second});
    BvhRefit refit(topology, moved);
    assert(!refit.Advance(0));
    while (!refit.Advance(1)) {
    }
    assert(refit.Cost() >= 1.0);
    const auto incremental = refit.Take();
    assert(incremental.size() == repeat.nodes.size());
    assert(std::memcmp(incremental.data(), repeat.nodes.data(), incremental.size() * sizeof(BvhNode)) == 0);
}

uint8_t Byte(uint32_t word, uint32_t index)
{
    return static_cast<uint8_t>(word >> (8u * index));
}

float Float(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Every triangle of the mesh is reached exactly once, inside its decoded leaf box.
void CheckWide(const RayMeshPage &page, uint32_t wideRoot, size_t triangleCount)
{
    std::vector<uint32_t> pending{wideRoot};
    std::vector<bool> seen(page.triangles.size());
    size_t reached = 0;
    while (!pending.empty()) {
        const auto &node = page.wideNodes.at(pending.back());
        pending.pop_back();
        const auto &w = node.words;
        const float origin[3] = {Float(w[0][0]), Float(w[0][1]), Float(w[0][2])};
        float scale[3];
        for (uint32_t axis = 0; axis < 3; ++axis)
            scale[axis] = std::ldexp(1.0f, int(Byte(w[0][3], axis)) - 127);
        const uint32_t innerMask = w[0][3] >> 24;
        uint32_t inner = 0;
        for (uint32_t slot = 0; slot < 8; ++slot) {
            const auto half = slot / 4, lane = slot % 4;
            const auto meta = Byte(w[1][2 + half], lane);
            const float lo[3] = {origin[0] + Byte(w[2][half], lane) * scale[0],
                                 origin[1] + Byte(w[2][2 + half], lane) * scale[1],
                                 origin[2] + Byte(w[3][half], lane) * scale[2]};
            const float hi[3] = {origin[0] + Byte(w[3][2 + half], lane) * scale[0],
                                 origin[1] + Byte(w[4][half], lane) * scale[1],
                                 origin[2] + Byte(w[4][2 + half], lane) * scale[2]};
            if (meta == 0) {
                assert(!(innerMask & (1u << slot)));
                continue;
            }
            if (innerMask & (1u << slot)) {
                assert(meta == ((1u << 5) | (24u + slot)));
                pending.push_back(w[1][0] + inner++);
                continue;
            }
            const uint32_t unary = meta >> 5;
            assert(unary == 1u || unary == 3u || unary == 7u);
            const uint32_t count = (unary & 1u) + ((unary >> 1) & 1u) + ((unary >> 2) & 1u);
            for (uint32_t i = 0; i < count; ++i) {
                const auto &triangle = page.wideTriangles.at(w[1][1] + (meta & 31u) + i);
                const auto index = triangle.words[0][3];
                assert(!seen.at(index));
                seen[index] = true;
                const auto &source = page.triangles.at(index);
                assert(triangle.words[1][3] == source.primitive);
                const std::array<uint32_t, 3> vertices{source.a, source.b, source.c};
                for (size_t cornerIndex = 0; cornerIndex < vertices.size(); ++cornerIndex) {
                    const auto &corner = triangle.words[cornerIndex];
                    const auto &position = page.positions.at(vertices[cornerIndex]);
                    assert(Float(corner[0]) == position.x && Float(corner[1]) == position.y &&
                           Float(corner[2]) == position.z);
                    for (uint32_t axis = 0; axis < 3; ++axis) {
                        const float value = Float(corner[axis]);
                        assert(value >= lo[axis] && value <= hi[axis]);
                    }
                }
                ++reached;
            }
        }
    }
    assert(reached == triangleCount);
}

void CheckVisibilityHistory(const RayInstancePage &page)
{
    RenderLightingSource lights;
    std::vector<RayShadowInstance> instances{{1u, 1u, true, true, glm::mat4(1.0f), {}},
                                             {2u, 1u, true, true, glm::mat4(1.0f), {}}};
    const auto publish = [&](const RayShadowState *previous, bool deformed = false) {
        RayShadowChanges changes(previous, instances, page, lights, 3, deformed);
        uint32_t budget = 1;
        while (!changes.Advance(budget))
            budget = 1;
        return changes.Take();
    };
    const auto initial = publish(nullptr);
    const auto unchanged = publish(&initial);
    assert(unchanged.serial == initial.serial && unchanged.stamps == initial.stamps);
    instances[0].objectToWorld[3].x += 0.1f;
    const auto moved = publish(&initial);
    instances[0].objectToWorld[3].x += 0.1f;
    const auto skipped = publish(&moved);
    assert(skipped.stamps[0][1] == skipped.serial && skipped.stamps[0][2] == initial.stamps[0][2]);
    instances[1].objectToWorld[3].x += 0.1f;
    const auto switched = publish(&skipped);
    assert(switched.stamps[0][1] == skipped.serial && switched.stamps[0][2] == switched.serial);
    instances[1].objectToWorld[3].x += 0.1f;
    instances[0].objectToWorld[3].x += 0.1f;
    const auto both = publish(&switched);
    assert(both.stamps[0][1] == both.serial && both.stamps[0][2] == both.serial);
    instances[0].objectToWorld[0].x = 2.0f;
    const auto scale = publish(&both);
    assert(scale.stamps[0][1] == scale.serial && scale.stamps[0][2] == both.serial);
    instances[1].castsShadows = false;
    const auto policy = publish(&scale);
    assert(policy.serial == scale.serial + 1);
    const auto deformed = publish(&policy, true);
    assert(deformed.serial == policy.serial + 1 && deformed.stamps[0][2] == deformed.serial);
    ++lights.generation;
    const auto relit = publish(&deformed);
    assert(relit.serial == deformed.serial + 1 && relit.stamps[0][1] == relit.serial);
    auto last = relit;
    last.serial = UINT32_MAX;
    assert(publish(&last).serial == UINT32_MAX);
    instances[0].objectToWorld[3].z += 1.0f;
    const auto wrapped = publish(&last);
    assert(wrapped.serial == 1 && wrapped.stamps[0][1] == 1 && wrapped.stamps[0][2] == 1);
}

void CheckVisibilityReceivers(const RayMeshPlacement &placement)
{
    RenderLightingSource lighting;
    auto &light = lighting.lights.emplace_back();
    light.direction = {0, -1, 0};
    light.shadows = 1;
    light.cullingMask = 1;
    std::vector<RayMeshInstance> draws;
    std::vector<RayShadowInstance> visibility;
    for (uint32_t surface = 1; surface <= 12; ++surface) {
        glm::mat4 pose(1.0f);
        const bool caster = surface <= 8;
        const uint32_t layer = surface == 10 ? 2u : 1u;
        pose[3] = {surface == 11 ? 20.0f : 0.0f, caster ? float(surface + 1) : 0.0f, 0.0f, 1.0f};
        draws.push_back({placement, pose, surface, layer});
        visibility.push_back({surface, layer, caster, surface != 12, pose, {}});
    }
    const auto publish = [&](const RayShadowState *previous) {
        RayInstancePageBuild build(draws);
        while (!build.Advance(UINT32_MAX)) {
        }
        const auto page = build.Take();
        assert(page.nodes.size() > 1);
        RayShadowChanges changes(previous, visibility, page, lighting, 13, false);
        uint32_t budget = 1;
        while (!changes.Advance(budget))
            budget = 1;
        return changes.Take();
    };
    const auto original = publish(nullptr);
    for (size_t i = 0; i < 8; ++i) {
        draws[i].objectToWorld[3].x = 10.0f;
        visibility[i].objectToWorld = draws[i].objectToWorld;
    }
    const auto moved = publish(&original);
    const auto stamp = [&](uint32_t surface) { return moved.stamps[surface / 4][surface % 4]; };
    for (uint32_t surface = 1; surface <= 9; ++surface)
        assert(stamp(surface) == moved.serial);
    for (uint32_t surface = 10; surface <= 12; ++surface)
        assert(stamp(surface) == original.stamps[surface / 4][surface % 4]);
}
} // namespace

int main()
{
    const std::vector<Bounds> emptyBounds;
    BvhBuild emptyBuild(emptyBounds);
    assert(emptyBuild.Advance(0) && emptyBuild.Take().nodes.empty());
    assert(BuildBvh(emptyBounds).nodes.empty());
    // Equal centroids need a stable median. Exponential separation pressures the depth limit.
    CheckHierarchy(std::vector<Bounds>(80, Bounds{glm::vec3(-1.0f), glm::vec3(1.0f)}));
    std::vector<Bounds> unbalanced;
    for (int exponent = -90; exponent < 96; ++exponent) {
        const float x = std::ldexp(1.0f, exponent);
        unbalanced.push_back({glm::vec3(x, 0, 0), glm::vec3(x, 1, 1)});
    }
    CheckHierarchy(unbalanced);

    // Two submeshes in the canonical asset stream. Geometry is addressed by the stored index,
    // so a nonzero submesh vertex-range start is never added to an asset index.
    std::vector<Vertex> source(7);
    source[3].pos = {0.0f, 0.0f, 0.0f};
    source[4].pos = {1.0f, 0.0f, 0.0f};
    source[5].pos = {0.0f, 1.0f, 0.0f};
    source[6].pos = {1.0f, 1.0f, 0.0f};
    source[4].texCoord = {0.125f, -0.5f};
    source[4].texCoord1 = {3.0f, 0.25f};
    source[4].normal = {0.0f, 0.0f, 1.0f};
    source[4].tangent = {1.0f, 0.0f, 0.0f, -1.0f};
    source[4].color = {2.0f, 0.5f, 4.0f};
    const auto mesh = BuildRayMesh(source, {0, 1, 2, 3, 4, 5, 4, 6, 5}, 3, 6, 0);
    const auto basedMesh = BuildRayMesh(source, {0, 1, 2, 1, 3, 2}, 0, 6, 3);
    assert(mesh.positions.size() == 4 && mesh.triangles.size() == 2);
    assert(std::memcmp(mesh.triangles.data(), basedMesh.triangles.data(), 2 * sizeof(RayTriangle)) == 0);
    assert(std::memcmp(mesh.positions.data(), basedMesh.positions.data(), 4 * sizeof(RayPosition)) == 0);
    assert(std::memcmp(mesh.attributes.data(), basedMesh.attributes.data(), 4 * sizeof(RayVertexAttributes)) == 0);
    assert((mesh.attributes[1].uv == std::array{0.125f, -0.5f, 3.0f, 0.25f}));
    assert(mesh.attributes[1].tangent[3] == -1.0f && mesh.attributes[1].color[2] == 4.0f);

    glm::mat4 mirrored{1.0f};
    mirrored[0].x = -2.0f;
    mirrored[1].y = 4.0f;
    mirrored[3] = {4.0f, 8.0f, 12.0f, 1.0f};
    const std::vector<RayMesh> meshes{mesh, {}, basedMesh};
    RayMeshPageBuild pack(meshes);
    while (!pack.Advance(1u)) {
    }
    const auto meshPage = pack.Take();
    assert(meshPage.placements[0].root == 0u);
    assert(meshPage.placements[1].root == kInvalidRayIndex);
    assert(meshPage.placements[2].root == 1u);
    assert(meshPage.nodes.size() == 2u);
    assert(meshPage.positions.size() == 8u && meshPage.attributes.size() == 8u);
    assert(meshPage.triangles.size() == 4u && meshPage.triangles[2].a >= 4u);
    assert(meshPage.wideTriangles.size() == meshPage.triangles.size());
    CheckWide(meshPage, meshPage.placements[0].wideRoot, mesh.triangles.size());
    CheckWide(meshPage, meshPage.placements[2].wideRoot, basedMesh.triangles.size());
    {
        // A larger mesh exercises inner children and multi-slot leaves.
        std::vector<Vertex> grid;
        std::vector<uint32_t> gridIndices;
        for (uint32_t y = 0; y <= 24; ++y)
            for (uint32_t x = 0; x <= 24; ++x) {
                Vertex vertex{};
                vertex.pos = {float(x), std::sin(float(x * y)) * 0.25f, float(y) * 0.5f};
                grid.push_back(vertex);
            }
        for (uint32_t y = 0; y < 24; ++y)
            for (uint32_t x = 0; x < 24; ++x) {
                const uint32_t i = y * 25 + x;
                gridIndices.insert(gridIndices.end(), {i, i + 1, i + 25, i + 1, i + 26, i + 25});
            }
        RayMeshBuild refit(grid, gridIndices, 0, uint32_t(gridIndices.size()), 0, nullptr, {}, true);
        while (!refit.Advance(3u)) {
        }
        const std::vector<RayMesh> large{BuildRayMesh(grid, gridIndices, 0, uint32_t(gridIndices.size()), 0),
                                         refit.Take()};
        RayMeshPageBuild largePack(large);
        assert(!largePack.Advance(0u));
        while (!largePack.Advance(3u)) {
        }
        const auto largePage = largePack.Take();
        RayMeshPageBuild wholePack(large);
        assert(wholePack.Advance(UINT32_MAX));
        const auto wholePage = wholePack.Take();
        assert(largePage.wideNodes.size() == wholePage.wideNodes.size());
        for (size_t i = 0; i < largePage.wideNodes.size(); ++i)
            assert(largePage.wideNodes[i].words == wholePage.wideNodes[i].words);
        assert(largePage.wideTriangles.size() == wholePage.wideTriangles.size());
        for (size_t i = 0; i < largePage.wideTriangles.size(); ++i)
            assert(largePage.wideTriangles[i].words == wholePage.wideTriangles[i].words);
        assert(largePage.wideNodes.size() > 1u);
        assert(largePage.nodes.size() == 1u + large[1].nodes.size());
        assert(largePage.placements[1].root == 1u);
        assert(largePage.nodes[1].first == 1u + large[1].nodes.front().first);
        assert(largePage.nodes[1].second == 1u + large[1].nodes.front().second);
        assert(largePage.wideTriangles.size() == large[0].triangles.size());
        CheckWide(largePage, largePage.placements[0].wideRoot, large[0].triangles.size());

        const std::vector<RayMesh> dynamicOnly{large[1]};
        RayMeshPageBuild dynamicPack(dynamicOnly);
        while (!dynamicPack.Advance(3u)) {
        }
        const auto dynamicPage = dynamicPack.Take();
        assert(dynamicPage.nodes.size() == large[1].nodes.size());
        assert(dynamicPage.triangles.size() == large[1].triangles.size());
        assert(dynamicPage.wideNodes.empty() && dynamicPage.wideTriangles.empty());
        const RayPageUpload dynamicUpload(dynamicPage);
        const auto *dynamicHeaders = static_cast<const RayGeometryWord *>(dynamicUpload.Section(0).data);
        assert(dynamicHeaders[1][0] == dynamicHeaders[1][1]);
        assert(dynamicHeaders[1][1] * sizeof(RayGeometryWord) == dynamicUpload.bytes);
    }

    std::vector<RayMeshInstance> instances{{meshPage.placements[0], glm::mat4(1.0f), 1u, 2u},
                                           {meshPage.placements[0], mirrored, 2u, 4u}};
    RayInstancePageBuild top(instances);
    while (!top.Advance(1u)) {
    }
    const auto page = top.Take();
    CheckVisibilityHistory(page);
    CheckVisibilityReceivers(meshPage.placements[0]);
    assert(page.nodes.size() == 3u && page.instances.size() == 2u);
    assert((page.nodes[1].second & ~kBvhLeafBit) == 1u && (page.nodes[2].second & ~kBvhLeafBit) == 1u);
    assert(page.instances[0].root == page.instances[1].root);
    assert(page.instances[1].worldToObjectX[0] == -0.5f && page.instances[1].worldToObjectX[3] == 2.0f);
    assert(page.instances[1].worldToObjectY[1] == 0.25f && page.instances[1].worldToObjectY[3] == -2.0f);
    assert(page.instances[1].surfaceId == 2u && page.instances[1].layerMask == 4u);
    assert(page.instances[0].wideRootAndOrientation == meshPage.placements[0].wideRoot);
    assert(page.instances[1].wideRootAndOrientation == (meshPage.placements[0].wideRoot | kBvhLeafBit));
    assert((page.instances[1].objectToWorldX == std::array<float, 4>{-2.0f, 0.0f, 0.0f, 4.0f}));
    assert((page.instances[1].objectToWorldY == std::array<float, 4>{0.0f, 4.0f, 0.0f, 8.0f}));
    assert((page.instances[1].objectToWorldZ == std::array<float, 4>{0.0f, 0.0f, 1.0f, 12.0f}));

    {
        // Multi-sub-AABB placement bounds keep rotated sparse/L-shaped meshes tighter than 1-box AABB rotation.
        std::vector<Vertex> lVerts;
        std::vector<uint32_t> lIdx;
        for (int arm = 0; arm < 2; ++arm) {
            for (int seg = 0; seg < 12; ++seg) {
                const uint32_t base = uint32_t(lVerts.size());
                const float t0 = float(seg) / 12.0f;
                const float t1 = float(seg + 1) / 12.0f;
                Vertex a{}, b{}, d{};
                if (arm == 0) {
                    a.pos = {t0, 0.0f, 0.0f};
                    b.pos = {t1, 0.0f, 0.0f};
                    d.pos = {t1, 0.05f, 0.05f};
                } else {
                    a.pos = {0.0f, t0, 0.0f};
                    b.pos = {0.05f, t1, 0.0f};
                    d.pos = {0.0f, t1, 0.05f};
                }
                lVerts.insert(lVerts.end(), {a, b, d});
                lIdx.insert(lIdx.end(), {base, base + 1u, base + 2u});
            }
        }
        const auto lMesh = BuildRayMesh(lVerts, lIdx, 0, uint32_t(lIdx.size()), 0);
        const std::vector<RayMesh> lMeshes{lMesh};
        RayMeshPageBuild lPack(lMeshes);
        while (!lPack.Advance(UINT32_MAX)) {
        }
        const auto lMeshPage = lPack.Take();
        assert(lMeshPage.placements[0].subBoundsCount >= 2u);
        const float c = 0.70710678f;
        glm::mat4 rot45(1.0f);
        rot45[0] = {c, c, 0.0f, 0.0f};
        rot45[1] = {-c, c, 0.0f, 0.0f};
        const std::vector<RayMeshInstance> lInstances{{lMeshPage.placements[0], rot45, 9u, 1u}};
        RayInstancePageBuild lTop(lInstances);
        while (!lTop.Advance(UINT32_MAX)) {
        }
        const auto lPage = lTop.Take();
        assert(lPage.nodes.size() == 1u);
        for (const auto &v : lVerts) {
            const glm::vec3 wp = glm::vec3(rot45 * glm::vec4(v.pos, 1.0f));
            assert(lPage.nodes[0].minimum[0] <= wp.x + 1e-5f && lPage.nodes[0].maximum[0] >= wp.x - 1e-5f);
            assert(lPage.nodes[0].minimum[1] <= wp.y + 1e-5f && lPage.nodes[0].maximum[1] >= wp.y - 1e-5f);
        }
        assert(lPage.nodes[0].maximum[1] < 0.9f); // 1-box rotated AABB would bloat to sqrt(2) ~= 1.414
    }

    const RayPageUpload meshUpload(meshPage);
    const std::vector<RayGeometryWord> shadowStamps{{0u, 17u, 0u, 0u}};
    const RayPageUpload instanceUpload(page, RayGeometryStatus::Ready, 17u, shadowStamps);
    const auto header = [](const RayPageUpload &upload) {
        return *static_cast<const RayGeometryWord *>(upload.Section(0).data);
    };
    const auto *meshHeaders = static_cast<const RayGeometryWord *>(meshUpload.Section(0).data);
    assert(header(meshUpload)[0] == 2u);
    assert(header(meshUpload)[3] + 4 * meshPage.attributes.size() == meshHeaders[1][0]);
    assert(meshHeaders[1][1] + 3u * meshPage.wideTriangles.size() == meshUpload.bytes / sizeof(RayGeometryWord));
    assert((header(instanceUpload) == RayGeometryWord{0u, 3u, 9u, 1u}));
    const auto *instanceHeaders = static_cast<const RayGeometryWord *>(instanceUpload.Section(0).data);
    assert((instanceHeaders[1] == RayGeometryWord{9u + 2u * kRayInstanceWords, 17u, 0u, 0u}));
    assert((instanceHeaders[2] == RayGeometryWord{10u + 2u * kRayInstanceWords, 10u + 2u * kRayInstanceWords, 0u, 0u}));
    assert(instanceUpload.Section(3).data == shadowStamps.data());
    assert(instanceUpload.bytes == 64u + 3u * sizeof(BvhNode) + 2u * sizeof(RayInstance));

    auto emissive = page;
    const std::vector<RayEmissiveSource> sources{{2u, 0u, 2u, 4.0f}, {1u, 0u, 2u, 1.0f}};
    const std::vector<float> areas{1.0f, 3.0f};
    RayEmissiveBuild distribution(sources, areas, emissive, 3u);
    while (!distribution.Advance(1u)) {
    }
    assert((emissive.emissiveRanges[2] == RayGeometryWord{0u, 2u, 0u, 1u}));
    assert((emissive.emissiveRanges[1] == RayGeometryWord{2u, 2u, 0u, 0u}));
    assert(emissive.emissiveTriangles.size() == 4u);
    const std::array<float, 4> expected{0.2f, 0.8f, 0.85f, 1.0f};
    for (size_t i = 0; i != expected.size(); ++i) {
        float cdf;
        std::memcpy(&cdf, &emissive.emissiveTriangles[i][3], sizeof(cdf));
        assert(cdf == expected[i]);
    }
    const RayPageUpload emitterUpload(emissive, RayGeometryStatus::Ready);
    const auto *emitterHeaders = static_cast<const RayGeometryWord *>(emitterUpload.Section(0).data);
    assert(emitterHeaders[2][2] == 4u && emitterHeaders[2][3] == 3u);
    assert(emitterUpload.Section(4).data == emissive.emissiveRanges.data());
    assert(emitterUpload.Section(5).data == emissive.emissiveTriangles.data());

    instances[1].objectToWorld[3].z += 7.0f;
    RayInstancePageBuild moving(instances, page.topology);
    while (!moving.Advance(1u)) {
    }
    const auto movedPage = moving.Take();
    assert(movedPage.topology == page.topology);
    assert(movedPage.instances[1].root == page.instances[1].root);
    assert(movedPage.nodes[0].maximum[2] > page.nodes[0].maximum[2]);
    assert(movedPage.instances[1].worldToObjectZ[3] != page.instances[1].worldToObjectZ[3]);

    const auto clustered = [&](bool interleaved) {
        std::vector<RayMeshInstance> result;
        for (uint32_t index = 0; index < 32u; ++index) {
            const bool right = interleaved ? (index % 2u != 0u) : index >= 16u;
            glm::mat4 transform(1.0f);
            transform[3].x = float(index % 16u) * 0.7f + (right ? 128.0f : 0.0f);
            result.push_back({meshPage.placements[0], transform, index + 1u, 1u});
        }
        return result;
    };
    const auto sorted = clustered(false);
    RayInstancePageBuild stable(sorted);
    while (!stable.Advance(7)) {
    }
    const auto old = stable.Take();
    const auto reordered = clustered(true);
    RayInstancePageBuild degraded(reordered, old.topology);
    while (!degraded.Advance(7)) {
    }
    const auto rebuilt = degraded.Take();
    assert(rebuilt.topology != old.topology);
    assert(rebuilt.topology->buildCost <= old.topology->buildCost * 1.5);
    assert(rebuilt.instances.size() == old.instances.size());
    for (size_t i = 0; i < rebuilt.instances.size(); ++i) {
        const auto sourceIndex = rebuilt.topology->primitiveOrder[i];
        assert(rebuilt.instances[i].surfaceId == reordered[sourceIndex].surfaceId);
    }
    {
        // Batch shadow invalidation (>= 8 casters) matches union of single-caster queries.
        RenderLightingSource batchLights;
        auto &dir = batchLights.lights.emplace_back();
        dir.type = 0;
        dir.direction = {0.25f, -1.0f, 0.1f};
        dir.shadows = 1;
        dir.cullingMask = 1;
        auto &pt = batchLights.lights.emplace_back();
        pt.type = 1;
        pt.position = {4.0f, 8.0f, 2.0f};
        pt.range = 15.0f;
        pt.shadows = 1;
        pt.cullingMask = 1;
        auto &rect = batchLights.lights.emplace_back();
        rect.type = 3;
        rect.position = {12.0f, 6.0f, 0.0f};
        rect.right = {1.0f, 0.0f, 0.0f};
        rect.up = {0.0f, 0.0f, 1.0f};
        rect.areaSize = {2.0f, 3.0f};
        rect.range = 12.0f;
        rect.shadows = 1;
        rect.cullingMask = 1;

        std::vector<RayMeshInstance> draws;
        std::vector<RayShadowInstance> vis;
        for (uint32_t s = 1; s <= 48; ++s) {
            glm::mat4 pose(1.0f);
            const bool isCaster = s <= 24;
            pose[3] = {float(s % 12) * 1.5f, isCaster ? 3.0f + float(s % 3) : 0.0f, float(s / 12) * 1.5f, 1.0f};
            draws.push_back({meshPage.placements[0], pose, s, 1u});
            vis.push_back({s, 1u, isCaster, true, pose, {}});
        }
        const auto buildPage = [&](const std::vector<RayMeshInstance> &src) {
            RayInstancePageBuild b(src);
            while (!b.Advance(UINT32_MAX)) {
            }
            return b.Take();
        };
        const auto basePage = buildPage(draws);
        RayShadowChanges initChanges(nullptr, vis, basePage, batchLights, 49, false);
        uint32_t budget = UINT32_MAX;
        assert(initChanges.Advance(budget));
        const auto baseShadow = initChanges.Take();

        auto movedDraws = draws;
        auto movedVis = vis;
        for (size_t i = 0; i < 20; ++i) {
            movedDraws[i].objectToWorld[3].x += 1.25f;
            movedVis[i].objectToWorld = movedDraws[i].objectToWorld;
        }
        const auto nextPage = buildPage(movedDraws);
        RayShadowChanges batchChanges(&baseShadow, movedVis, nextPage, batchLights, 49, false);
        uint32_t stepBudget = 1;
        while (!batchChanges.Advance(stepBudget))
            stepBudget = 1;
        const auto batchShadow = batchChanges.Take();

        std::vector<bool> expectedStamped(49, false);
        for (size_t i = 0; i < 20; ++i) {
            auto singleDraws = draws;
            auto singleVis = vis;
            singleDraws[i] = movedDraws[i];
            singleVis[i] = movedVis[i];
            const auto singlePage = buildPage(singleDraws);
            RayShadowChanges singleChanges(&baseShadow, singleVis, singlePage, batchLights, 49, false);
            uint32_t full = UINT32_MAX;
            assert(singleChanges.Advance(full));
            const auto singleShadow = singleChanges.Take();
            for (uint32_t s = 1; s <= 48; ++s) {
                if (singleShadow.stamps[s / 4][s % 4] == singleShadow.serial)
                    expectedStamped[s] = true;
            }
        }
        for (uint32_t s = 1; s <= 48; ++s) {
            const bool got = batchShadow.stamps[s / 4][s % 4] == batchShadow.serial;
            assert(got == expectedStamped[s]);
        }
    }

    const std::vector<uint32_t> indices{0, 1, 2, 3, 4, 5, 4, 6, 5};
    RayMeshBuild meshBuild(source, indices, 3, 6, 0);
    while (!meshBuild.Advance(1u)) {
    }
    const auto resumedMesh = meshBuild.Take();
    assert(resumedMesh.positions.size() == mesh.positions.size());
    assert(std::memcmp(resumedMesh.triangles.data(), mesh.triangles.data(), 2 * sizeof(RayTriangle)) == 0);

    const RayInstancePage empty;
    const RayPageUpload unavailable(empty, RayGeometryStatus::Unavailable);
    const RayPageUpload emptyReady(empty, RayGeometryStatus::Ready);
    assert((header(unavailable) == RayGeometryWord{kInvalidRayIndex, 3u, 3u, 2u}));
    assert(header(emptyReady)[3] == 1u);
}
