#include "RayGeometry.h"
#include "RayWideBvh.h"

#include <core/threading/JobSystem.h>
#include <function/renderer/InxRenderStruct.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace infernux::raytracing
{
namespace
{
using spatial::Bounds;
using spatial::BvhBuild;
using spatial::BvhNode;
using spatial::kBvhLeafBit;
constexpr double RebuildCostRatio = 1.25;

bool IsFinite(const glm::vec3 &value) noexcept
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

uint32_t PageOffset(size_t size, size_t count)
{
    // The leaf tag occupies the upper bit of a node word.
    if (count > kBvhLeafBit - size)
        throw std::length_error("Ray geometry page exceeds its index range");
    return static_cast<uint32_t>(size);
}

Bounds TransformBounds(const Bounds &root, const glm::mat4 &matrix)
{
    // Accumulate interval endpoints in double precision, then round outwards for the GPU slab test.
    Bounds result;
    for (unsigned row = 0; row < 3; ++row) {
        double low = matrix[3][row], high = low;
        for (unsigned axis = 0; axis < 3; ++axis) {
            const double coefficient = matrix[axis][row];
            const double a = coefficient * root.minimum[axis];
            const double b = coefficient * root.maximum[axis];
            low += std::min(a, b);
            high += std::max(a, b);
        }
        result.minimum[row] = std::nextafter(static_cast<float>(low), -std::numeric_limits<float>::infinity());
        result.maximum[row] = std::nextafter(static_cast<float>(high), std::numeric_limits<float>::infinity());
    }
    return result;
}

float UintAsFloat(uint32_t bits) noexcept
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

RayMeshPlacement DecodeWideNodePlacement(const RayWideNode &node, uint32_t root, uint32_t wideIndex) noexcept
{
    const glm::vec3 origin(UintAsFloat(node.words[0][0]), UintAsFloat(node.words[0][1]), UintAsFloat(node.words[0][2]));
    const uint32_t packedExp = node.words[0][3];
    const glm::vec3 scale(UintAsFloat(((packedExp >> 0u) & 0xffu) << 23u),
                          UintAsFloat(((packedExp >> 8u) & 0xffu) << 23u),
                          UintAsFloat(((packedExp >> 16u) & 0xffu) << 23u));
    RayMeshPlacement result;
    result.root = root;
    result.wideRoot = wideIndex;
    uint32_t subCount = 0;
    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const uint32_t half = slot >> 2u;
        const uint32_t shift = 8u * (slot & 3u);
        const uint32_t meta = (node.words[1][2u + half] >> shift) & 0xffu;
        if (meta == 0u)
            continue;
        const uint32_t qloX = (node.words[2][0u + half] >> shift) & 0xffu;
        const uint32_t qloY = (node.words[2][2u + half] >> shift) & 0xffu;
        const uint32_t qloZ = (node.words[3][0u + half] >> shift) & 0xffu;
        const uint32_t qhiX = (node.words[3][2u + half] >> shift) & 0xffu;
        const uint32_t qhiY = (node.words[4][0u + half] >> shift) & 0xffu;
        const uint32_t qhiZ = (node.words[4][2u + half] >> shift) & 0xffu;
        const Bounds slotBounds{origin + glm::vec3(float(qloX), float(qloY), float(qloZ)) * scale,
                                origin + glm::vec3(float(qhiX), float(qhiY), float(qhiZ)) * scale};
        result.bounds.Include(slotBounds);
        result.subBounds[subCount++] = slotBounds;
    }
    result.subBoundsCount = subCount > 1u ? subCount : 0u;
    return result;
}

bool ExtractWideSubPlacements(const std::vector<RayWideNode> &wideNodes, uint32_t root, uint32_t wideRoot,
                              std::vector<RayMeshPlacement> &out)
{
    if (wideRoot >= wideNodes.size())
        return false;
    const RayWideNode &node = wideNodes[wideRoot];
    const uint32_t innerMask = (node.words[0][3] >> 24u) & 0xffu;
    const uint32_t childBase = node.words[1][0];
    uint32_t innerCount = 0;
    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const uint32_t half = slot >> 2u;
        const uint32_t shift = 8u * (slot & 3u);
        const uint32_t meta = (node.words[1][2u + half] >> shift) & 0xffu;
        if (meta == 0u)
            continue;
        if (((innerMask >> slot) & 1u) == 0u)
            return false;
        ++innerCount;
    }
    if (innerCount < 2u || uint64_t{childBase} + innerCount > wideNodes.size())
        return false;
    out.reserve(out.size() + innerCount);
    for (uint32_t rank = 0; rank < innerCount; ++rank)
        out.push_back(DecodeWideNodePlacement(wideNodes[childBase + rank], root, childBase + rank));
    return true;
}

RayInstance EncodeInstance(const RayMeshInstance &instance)
{
    const auto &m = instance.objectToWorld;
    if (m[0].w != 0.0f || m[1].w != 0.0f || m[2].w != 0.0f || m[3].w != 1.0f)
        throw std::invalid_argument("Ray geometry instance requires an affine transform");

    // Compute cofactors and determinant once in double precision instead of calling both inverse() and determinant().
    const glm::dvec3 col0(m[0]);
    const glm::dvec3 col1(m[1]);
    const glm::dvec3 col2(m[2]);
    const glm::dvec3 trans(m[3]);
    const glm::dvec3 c0 = glm::cross(col1, col2);
    const glm::dvec3 c1 = glm::cross(col2, col0);
    const glm::dvec3 c2 = glm::cross(col0, col1);
    const double det = glm::dot(col0, c0);
    const double invDet = 1.0 / det;
    if (!std::isfinite(invDet))
        throw std::invalid_argument("Ray geometry instance requires a finite inverse transform");

    const glm::dvec3 r0 = c0 * invDet;
    const glm::dvec3 r1 = c1 * invDet;
    const glm::dvec3 r2 = c2 * invDet;
    const auto packRow = [&](const glm::dvec3 &r) {
        const double t = -glm::dot(r, trans);
        std::array<float, 4> components{static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.z),
                                        static_cast<float>(t)};
        if (!std::isfinite(components[0]) || !std::isfinite(components[1]) || !std::isfinite(components[2]) ||
            !std::isfinite(components[3]))
            throw std::invalid_argument("Ray geometry instance requires a finite inverse transform");
        return components;
    };
    const uint32_t orientation = det < 0.0 ? kBvhLeafBit : 0u;
    return {packRow(r0),
            packRow(r1),
            packRow(r2),
            instance.mesh.root,
            instance.surfaceId,
            instance.layerMask,
            instance.mesh.wideRoot | orientation,
            {m[0][0], m[1][0], m[2][0], m[3][0]},
            {m[0][1], m[1][1], m[2][1], m[3][1]},
            {m[0][2], m[1][2], m[2][2], m[3][2]}};
}

template <typename Visit> void VisitWindow(size_t &cursor, size_t count, uint32_t &budget, Visit visit)
{
    const auto visits = std::min<size_t>(count - cursor, budget);
    budget -= static_cast<uint32_t>(visits);
    const auto end = cursor + visits;
    for (; cursor != end; ++cursor)
        visit(cursor);
}

Vertex SkinVertex(Vertex vertex, const std::vector<glm::mat4> &palette)
{
    // Match inx_skin_vertex in the standard raster stages using the same immutable palette.
    const auto bones = glm::min(vertex.boneIndices, glm::uvec4(static_cast<uint32_t>(palette.size() - 1)));
    const auto &weights = vertex.boneWeights;
    const auto matrix = weights.x * palette[bones.x] + weights.y * palette[bones.y] + weights.z * palette[bones.z] +
                        weights.w * palette[bones.w];
    const glm::mat3 linear(matrix);
    const auto a = glm::cross(linear[1], linear[2]);
    const auto b = glm::cross(linear[2], linear[0]);
    const auto c = glm::cross(linear[0], linear[1]);
    const auto sign = glm::sign(glm::dot(linear[0], a));
    vertex.pos = glm::vec3(matrix * glm::vec4(vertex.pos, 1.0f));
    vertex.normal = glm::normalize((a * vertex.normal.x + b * vertex.normal.y + c * vertex.normal.z) * sign);
    vertex.tangent = glm::vec4(glm::normalize(linear * glm::vec3(vertex.tangent)), vertex.tangent.w * sign);
    return vertex;
}
} // namespace

struct RayMeshBuild::State
{
    State(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices, uint32_t indexStart,
          uint32_t indexCount, int32_t vertexStart, const std::vector<glm::mat4> *skinPalette,
          std::shared_ptr<const spatial::BvhTopology> topology, bool captureSources)
        : vertices(vertices), indices(indices), indexStart(indexStart), vertexStart(vertexStart),
          triangleCount(indexCount / 3), skinPalette(skinPalette), previous(std::move(topology)),
          captureSources(captureSources)
    {
        if (indexCount % 3 != 0 || indexStart > indices.size() || indexCount > indices.size() - indexStart)
            throw std::invalid_argument("Ray mesh requires a complete indexed triangle slice");
        bounds.reserve(triangleCount);
        triangles.reserve(triangleCount);
        const auto vertexCapacity = std::min<size_t>(vertices.size(), indexCount);
        mesh.positions.reserve(vertexCapacity);
        mesh.attributes.reserve(vertexCapacity);
        mesh.gpuRefit = captureSources;
        positionPages.resize((vertices.size() + RemapPageSize - 1) / RemapPageSize);
    }

    void AppendVertex(const Vertex &vertex)
    {
        const auto &position = vertex.pos;
        if (!IsFinite(position))
            throw std::invalid_argument("Ray mesh requires finite vertex positions");
        mesh.positions.push_back({position.x, position.y, position.z});
        const auto &uv = vertex.texCoord;
        const auto &uv1 = vertex.texCoord1;
        const auto &normal = vertex.normal;
        const auto &tangent = vertex.tangent;
        const auto &color = vertex.color;
        mesh.attributes.push_back({{uv.x, uv.y, uv1.x, uv1.y},
                                   {normal.x, normal.y, normal.z, 0.0f},
                                   {tangent.x, tangent.y, tangent.z, tangent.w},
                                   {color.r, color.g, color.b, 1.0f}});
    }

    void Gather(uint32_t primitive)
    {
        const size_t first = static_cast<size_t>(indexStart) + primitive * 3;
        uint32_t corners[3];
        Bounds triangleBounds;
        for (unsigned corner = 0; corner < 3; ++corner) {
            const int64_t vertex = static_cast<int64_t>(indices[first + corner]) + vertexStart;
            if (vertex < 0 || static_cast<uint64_t>(vertex) >= vertices.size() || vertex > UINT32_MAX)
                throw std::invalid_argument("Ray mesh index falls outside its vertex stream");
            const auto source = static_cast<uint32_t>(vertex);
            auto &page = positionPages[source / RemapPageSize];
            if (!page) {
                page = std::make_unique<std::array<uint32_t, RemapPageSize>>();
                page->fill(kInvalidRayIndex);
            }
            auto &mapped = (*page)[source % RemapPageSize];
            if (mapped == kInvalidRayIndex) {
                mapped = static_cast<uint32_t>(mesh.positions.size());
                if (captureSources)
                    mesh.sourceVertices.push_back(source);
                if (skinPalette)
                    AppendVertex(SkinVertex(vertices[source], *skinPalette));
                else
                    AppendVertex(vertices[source]);
            }
            corners[corner] = mapped;
            const auto &packed = mesh.positions[mapped];
            const glm::vec3 position(packed.x, packed.y, packed.z);
            triangleBounds.Include({position, position});
        }
        bounds.push_back(triangleBounds);
        triangles.push_back({corners[0], corners[1], corners[2], primitive});
    }

    const std::vector<Vertex> &vertices;
    const std::vector<uint32_t> &indices;
    uint32_t indexStart;
    int32_t vertexStart;
    uint32_t triangleCount;
    const std::vector<glm::mat4> *skinPalette;
    std::shared_ptr<const spatial::BvhTopology> previous;
    std::shared_ptr<spatial::BvhTopology> captured;
    bool captureSources;
    std::vector<uint32_t> nodeDepths;
    double buildCost = 0.0;
    size_t cursor = 0;
    RayMesh mesh;
    std::vector<Bounds> bounds;
    std::vector<RayTriangle> triangles;
    static constexpr uint32_t RemapPageSize = 256;
    std::vector<std::unique_ptr<std::array<uint32_t, RemapPageSize>>> positionPages;
    std::optional<BvhBuild> builder;
    std::optional<spatial::BvhRefit> refit;
    std::vector<uint32_t> order;
    enum class Phase : uint8_t
    {
        Gather,
        Refit,
        Build,
        CaptureTopology,
        Reorder,
        Done,
    } phase = Phase::Gather;

    void StartBuild()
    {
        builder.emplace(bounds);
        phase = Phase::Build;
    }

    void StartReorder()
    {
        mesh.triangles.reserve(triangles.size());
        cursor = 0;
        phase = Phase::Reorder;
    }
};

RayMeshBuild::RayMeshBuild(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices,
                           uint32_t indexStart, uint32_t indexCount, int32_t vertexStart,
                           const std::vector<glm::mat4> *skinPalette,
                           std::shared_ptr<const spatial::BvhTopology> topology, bool captureSources)
    : m_state(std::make_unique<State>(vertices, indices, indexStart, indexCount, vertexStart, skinPalette,
                                      std::move(topology), captureSources))
{
}

RayMeshBuild::~RayMeshBuild() = default;

bool RayMeshBuild::Advance(uint32_t budget)
{
    auto &state = *m_state;
    using Phase = State::Phase;
    // Each stage owns the window. In particular the BVH builder accounts for
    // every SAH visit internally, including repeated visits to the same range.
    switch (state.phase) {
    case Phase::Gather:
        VisitWindow(state.cursor, state.triangleCount, budget,
                    [&](size_t index) { state.Gather(static_cast<uint32_t>(index)); });
        if (state.cursor == state.triangleCount) {
            if (state.previous) {
                state.refit.emplace(*state.previous, state.bounds);
                state.phase = Phase::Refit;
            } else {
                state.StartBuild();
            }
        }
        return false;
    case Phase::Refit:
        if (!state.refit->Advance(budget))
            return false;
        if (state.refit->Cost() <= state.previous->buildCost * RebuildCostRatio) {
            state.mesh.nodes = state.refit->Take();
            state.mesh.topology = std::move(state.previous);
            state.StartReorder();
        } else {
            state.StartBuild();
        }
        state.refit.reset();
        return false;
    case Phase::Build: {
        if (!state.builder->Advance(budget))
            return false;
        auto hierarchy = state.builder->Take();
        state.builder.reset();
        state.mesh.nodes = std::move(hierarchy.nodes);
        if (state.skinPalette || state.captureSources) {
            state.captured = std::make_shared<spatial::BvhTopology>();
            state.captured->primitiveOrder = std::move(hierarchy.primitiveOrder);
            state.captured->links.reserve(state.mesh.nodes.size());
            if (state.captureSources)
                state.nodeDepths.resize(state.mesh.nodes.size());
            state.cursor = 0;
            state.phase = Phase::CaptureTopology;
        } else {
            state.order = std::move(hierarchy.primitiveOrder);
            state.StartReorder();
        }
        return false;
    }
    case Phase::CaptureTopology:
        VisitWindow(state.cursor, state.mesh.nodes.size(), budget, [&](size_t index) {
            const auto &node = state.mesh.nodes[index];
            state.captured->links.push_back({node.first, node.second});
            state.buildCost += spatial::BvhNodeCost(node);
            if (state.captureSources)
                spatial::CollectBvhRefitNode(node, static_cast<uint32_t>(index), state.nodeDepths,
                                             state.mesh.refitLeaves, state.mesh.refitLevels);
        });
        if (state.cursor == state.mesh.nodes.size()) {
            state.captured->buildCost = spatial::NormalizeBvhCost(state.buildCost, state.mesh.nodes);
            state.mesh.topology = std::move(state.captured);
            state.StartReorder();
        }
        return false;
    case Phase::Reorder: {
        const auto &order = state.mesh.topology ? state.mesh.topology->primitiveOrder : state.order;
        VisitWindow(state.cursor, order.size(), budget,
                    [&](size_t index) { state.mesh.triangles.push_back(state.triangles[order[index]]); });
        if (state.cursor != order.size())
            return false;
        state.phase = Phase::Done;
        return true;
    }
    case Phase::Done:
        return true;
    }
    std::terminate();
}

RayMesh RayMeshBuild::Take()
{
    return std::move(m_state->mesh);
}

struct RayMeshPageBuild::State
{
    State(const std::vector<RayMesh> &meshes, std::vector<RayMeshPage> *wideParts)
        : meshes(meshes), wideParts(wideParts)
    {
        page.placements.reserve(meshes.size());
    }

    const std::vector<RayMesh> &meshes;
    std::vector<RayMeshPage> *wideParts;
    RayMeshPage page;
    size_t nextSize = 0;
    bool allocated = false;
    size_t nodeCount = 0, vertexCount = 0, triangleCount = 0;
    size_t wideNodeCapacity = 0, wideTriangleCount = 0;
    size_t meshIndex = 0;
    size_t cursor = 0;
    uint32_t root = 0;
    uint32_t positionBase = 0;
    uint32_t triangleBase = 0;
    std::optional<RayWideBvhBuild> wideBuild;
};

RayMeshPageBuild::RayMeshPageBuild(const std::vector<RayMesh> &meshes, std::vector<RayMeshPage> *wideParts)
    : m_state(std::make_unique<State>(meshes, wideParts))
{
}

RayMeshPageBuild::~RayMeshPageBuild() = default;

bool RayMeshPageBuild::Advance(uint32_t budget)
{
    auto &s = *m_state;
    if (!s.allocated) {
        VisitWindow(s.nextSize, s.meshes.size(), budget, [&](size_t index) {
            const auto &mesh = s.meshes[index];
            s.nodeCount += mesh.gpuRefit ? mesh.nodes.size() : size_t{!mesh.nodes.empty()};
            s.vertexCount += mesh.positions.size();
            s.triangleCount += mesh.triangles.size();
            if (!mesh.gpuRefit) {
                // A wide node starts at a binary interior node, or a standalone leaf root.
                s.wideNodeCapacity += (mesh.nodes.size() + 1u) / 2u;
                s.wideTriangleCount += mesh.triangles.size();
            }
        });
        if (s.nextSize != s.meshes.size())
            return false;
        s.page.nodes.reserve(s.nodeCount);
        s.page.positions.reserve(s.vertexCount);
        s.page.attributes.reserve(s.vertexCount);
        s.page.triangles.reserve(s.triangleCount);
        s.page.wideNodes.reserve(s.wideNodeCapacity);
        s.page.wideTriangles.reserve(s.wideTriangleCount);
        s.allocated = true;
    }
    for (; s.meshIndex < s.meshes.size() && budget; ++s.meshIndex) {
        const auto &mesh = s.meshes[s.meshIndex];
        if (mesh.nodes.empty()) {
            s.page.placements.emplace_back();
            s.page.level1SubPlacements.emplace_back();
            s.page.level2SubPlacements.emplace_back();
            --budget;
            continue;
        }
        const size_t nodes = mesh.gpuRefit ? mesh.nodes.size() : 1;
        if (!s.cursor) {
            s.root = PageOffset(s.page.nodes.size(), nodes);
            s.positionBase = PageOffset(s.page.positions.size(), mesh.positions.size());
            s.triangleBase = PageOffset(s.page.triangles.size(), mesh.triangles.size());
        }
        const size_t vertices = nodes + mesh.positions.size();
        const size_t end = vertices + mesh.triangles.size();
        if (s.cursor < nodes)
            VisitWindow(s.cursor, nodes, budget, [&](size_t i) {
                auto node = mesh.nodes[i];
                if (mesh.gpuRefit)
                    node = spatial::RelocateBvhNode(node, s.root, s.triangleBase);
                else
                    node.first = node.second = 0;
                s.page.nodes.push_back(node);
            });
        if (s.cursor < vertices)
            VisitWindow(s.cursor, vertices, budget, [&](size_t i) {
                const auto vertex = i - nodes;
                s.page.positions.push_back(mesh.positions[vertex]);
                s.page.attributes.push_back(mesh.attributes[vertex]);
            });
        if (s.cursor < end)
            VisitWindow(s.cursor, end, budget, [&](size_t i) {
                const auto &tri = mesh.triangles[i - vertices];
                s.page.triangles.push_back(
                    {tri.a + s.positionBase, tri.b + s.positionBase, tri.c + s.positionBase, tri.primitive});
            });
        if (s.cursor != end || !budget)
            return false;
        uint32_t wideRoot = 0;
        // GPU refit publishes a private binary BLAS before this mesh becomes traceable.
        if (!mesh.gpuRefit) {
            if (s.wideParts) {
                auto &part = (*s.wideParts)[s.meshIndex];
                wideRoot = PageOffset(s.page.wideNodes.size(), part.wideNodes.size());
                if (uint64_t{wideRoot} + part.wideNodes.size() > kMaxWideNodeIndex)
                    throw std::length_error("Wide ray geometry exceeds its instance index range");
                const auto wideTriangleBase = PageOffset(s.page.wideTriangles.size(), part.wideTriangles.size());
                // Worker output uses slice-local addresses. Relocate in the final page's stable draw order.
                for (auto node : part.wideNodes) {
                    node.words[1][0] += wideRoot;
                    node.words[1][1] += wideTriangleBase;
                    s.page.wideNodes.push_back(node);
                }
                for (auto triangle : part.wideTriangles) {
                    triangle.words[0][3] += s.triangleBase;
                    s.page.wideTriangles.push_back(triangle);
                }
                part = {};
                --budget;
            } else {
                if (!s.wideBuild)
                    s.wideBuild.emplace(mesh, s.triangleBase, s.page);
                if (!s.wideBuild->Advance(budget))
                    return false;
                wideRoot = s.wideBuild->Root();
                s.wideBuild.reset();
            }
        } else {
            --budget;
        }
        const auto &bounds = mesh.nodes.front();
        RayMeshPlacement placement{{{bounds.minimum[0], bounds.minimum[1], bounds.minimum[2]},
                                    {bounds.maximum[0], bounds.maximum[1], bounds.maximum[2]}},
                                   s.root,
                                   wideRoot};
        if (!mesh.gpuRefit && !mesh.nodes.empty()) {
            std::array<uint32_t, 8> frontier{0u};
            uint32_t count = 1u;
            for (uint32_t depth = 0; depth < 3; ++depth) {
                std::array<uint32_t, 8> next{};
                uint32_t nextCount = 0;
                bool splitAny = false;
                for (uint32_t idx = 0; idx < count; ++idx) {
                    const auto &n = mesh.nodes[frontier[idx]];
                    const bool isLeaf = (n.second & spatial::kBvhLeafBit) != 0u;
                    if (!isLeaf && nextCount + (count - idx) < 8u && n.first < mesh.nodes.size() &&
                        n.second < mesh.nodes.size()) {
                        next[nextCount++] = n.first;
                        next[nextCount++] = n.second;
                        splitAny = true;
                    } else {
                        next[nextCount++] = frontier[idx];
                    }
                }
                frontier = next;
                count = nextCount;
                if (!splitAny)
                    break;
            }
            if (count > 1u) {
                placement.subBoundsCount = count;
                for (uint32_t idx = 0; idx < count; ++idx) {
                    const auto &n = mesh.nodes[frontier[idx]];
                    placement.subBounds[idx] = {{n.minimum[0], n.minimum[1], n.minimum[2]},
                                                {n.maximum[0], n.maximum[1], n.maximum[2]}};
                }
            }
        }
        std::shared_ptr<const std::vector<RayMeshPlacement>> level1Sub;
        std::shared_ptr<const std::vector<RayMeshPlacement>> level2Sub;
        if (!mesh.gpuRefit && mesh.triangles.size() >= 1024u) {
            std::vector<RayMeshPlacement> l1;
            if (ExtractWideSubPlacements(s.page.wideNodes, s.root, wideRoot, l1)) {
                if (mesh.triangles.size() >= 16384u) {
                    std::vector<RayMeshPlacement> l2;
                    l2.reserve(l1.size() * 8u);
                    for (const auto &sub : l1) {
                        std::vector<RayMeshPlacement> children;
                        if (ExtractWideSubPlacements(s.page.wideNodes, s.root, sub.wideRoot, children))
                            l2.insert(l2.end(), children.begin(), children.end());
                        else
                            l2.push_back(sub);
                    }
                    if (l2.size() > l1.size())
                        level2Sub = std::make_shared<const std::vector<RayMeshPlacement>>(std::move(l2));
                }
                level1Sub = std::make_shared<const std::vector<RayMeshPlacement>>(std::move(l1));
            }
        }
        s.page.placements.push_back(placement);
        s.page.level1SubPlacements.push_back(std::move(level1Sub));
        s.page.level2SubPlacements.push_back(std::move(level2Sub));
        s.cursor = 0;
    }
    return s.meshIndex == s.meshes.size();
}

RayMeshPage RayMeshPageBuild::Take()
{
    return std::move(m_state->page);
}

struct RayInstancePageBuild::State
{
    State(const std::vector<RayMeshInstance> &instances, std::shared_ptr<const spatial::BvhTopology> topology)
        : instances(instances), previous(std::move(topology))
    {
        bounds.reserve(instances.size());
        packed.reserve(instances.size());
    }

    const std::vector<RayMeshInstance> &instances;
    std::vector<Bounds> bounds;
    std::vector<RayInstance> packed;
    std::shared_ptr<const spatial::BvhTopology> previous;
    std::optional<spatial::BvhRefit> refit;
    std::optional<BvhBuild> builder;
    std::shared_ptr<spatial::BvhTopology> captured;
    RayInstancePage page;
    double buildCost = 0.0;
    size_t cursor = 0;
    enum class Phase : uint8_t
    {
        Gather,
        Refit,
        Build,
        CaptureTopology,
        Reorder,
        Done
    } phase = Phase::Gather;

    void StartBuild()
    {
        builder.emplace(bounds, 1u);
        phase = Phase::Build;
    }

    void Reorder(std::shared_ptr<const spatial::BvhTopology> topology)
    {
        page.topology = std::move(topology);
        page.instances.reserve(packed.size());
        cursor = 0;
        phase = Phase::Reorder;
    }
};

RayInstancePageBuild::RayInstancePageBuild(const std::vector<RayMeshInstance> &instances,
                                           std::shared_ptr<const spatial::BvhTopology> topology)
    : m_state(std::make_unique<State>(instances, std::move(topology)))
{
}

RayInstancePageBuild::~RayInstancePageBuild() = default;

bool RayInstancePageBuild::Advance(uint32_t budget)
{
    auto &s = *m_state;
    using Phase = State::Phase;
    switch (s.phase) {
    case Phase::Gather:
        if (s.cursor == 0 && budget >= s.instances.size() && s.instances.size() >= 512 &&
            !JobSystem::Get().IsInline() && JobSystem::Get().GetWorkerCount() > 1) {
            const size_t total = s.instances.size();
            s.bounds.resize(total);
            s.packed.resize(total);
            std::exception_ptr gatherError;
            std::mutex errorMutex;
            const uint32_t workers = std::min<uint32_t>(JobSystem::Get().GetWorkerCount(),
                                                        static_cast<uint32_t>((total + 255) / 256));
            JobSystem::Get().ParallelFor(
                workers,
                [&](uint32_t workerIndex) {
                    const size_t chunk = (total + workers - 1) / workers;
                    const size_t begin = workerIndex * chunk;
                    const size_t end = std::min(total, begin + chunk);
                    try {
                        for (size_t index = begin; index < end; ++index) {
                            const auto &instance = s.instances[index];
                            if (instance.mesh.subBoundsCount > 1u) {
                                Bounds tight;
                                for (uint32_t sub = 0; sub < instance.mesh.subBoundsCount; ++sub)
                                    tight.Include(TransformBounds(instance.mesh.subBounds[sub], instance.objectToWorld));
                                s.bounds[index] = tight;
                            } else {
                                s.bounds[index] = TransformBounds(instance.mesh.bounds, instance.objectToWorld);
                            }
                            s.packed[index] = EncodeInstance(instance);
                        }
                    } catch (...) {
                        std::lock_guard lock(errorMutex);
                        if (!gatherError)
                            gatherError = std::current_exception();
                    }
                },
                JobDomain::Render, JobPriority::Normal);
            if (gatherError)
                std::rethrow_exception(gatherError);
            s.cursor = total;
            budget -= static_cast<uint32_t>(total);
        } else {
            VisitWindow(s.cursor, s.instances.size(), budget, [&](size_t index) {
                const auto &instance = s.instances[index];
                if (instance.mesh.subBoundsCount > 1u) {
                    Bounds tight;
                    for (uint32_t sub = 0; sub < instance.mesh.subBoundsCount; ++sub)
                        tight.Include(TransformBounds(instance.mesh.subBounds[sub], instance.objectToWorld));
                    s.bounds.push_back(tight);
                } else {
                    s.bounds.push_back(TransformBounds(instance.mesh.bounds, instance.objectToWorld));
                }
                s.packed.push_back(EncodeInstance(instance));
            });
        }
        if (s.cursor == s.instances.size()) {
            if (s.previous && s.previous->primitiveOrder.size() == s.bounds.size()) {
                s.refit.emplace(*s.previous, s.bounds);
                s.phase = Phase::Refit;
            } else {
                s.StartBuild();
            }
        }
        return false;
    case Phase::Refit: {
        if (!s.refit->Advance(budget))
            return false;
        // Relative SAH preserves a well-partitioned tree under uniform motion or scale.
        if (s.refit->Cost() <= s.previous->buildCost * RebuildCostRatio) {
            s.page.nodes = s.refit->Take();
            s.Reorder(std::move(s.previous));
        } else {
            s.StartBuild();
        }
        s.refit.reset();
        return false;
    }
    case Phase::Build: {
        if (!s.builder->Advance(budget))
            return false;
        auto hierarchy = s.builder->Take();
        s.builder.reset();
        s.page.nodes = std::move(hierarchy.nodes);
        s.captured = std::make_shared<spatial::BvhTopology>();
        s.captured->primitiveOrder = std::move(hierarchy.primitiveOrder);
        s.captured->links.reserve(s.page.nodes.size());
        s.cursor = 0;
        s.phase = Phase::CaptureTopology;
        return false;
    }
    case Phase::CaptureTopology:
        VisitWindow(s.cursor, s.page.nodes.size(), budget, [&](size_t index) {
            const auto &node = s.page.nodes[index];
            s.captured->links.push_back({node.first, node.second});
            s.buildCost += spatial::BvhNodeCost(node);
        });
        if (s.cursor == s.page.nodes.size()) {
            s.captured->buildCost = spatial::NormalizeBvhCost(s.buildCost, s.page.nodes);
            s.Reorder(std::move(s.captured));
        }
        return false;
    case Phase::Reorder:
        VisitWindow(s.cursor, s.packed.size(), budget, [&](size_t index) {
            s.page.instances.push_back(s.packed[s.page.topology->primitiveOrder[index]]);
        });
        if (s.cursor != s.packed.size())
            return false;
        s.phase = Phase::Done;
        return true;
    case Phase::Done:
        return true;
    }
    std::terminate();
}

RayInstancePage RayInstancePageBuild::Take()
{
    m_state->page.sourceBounds = std::move(m_state->bounds);
    return std::move(m_state->page);
}

RayMesh BuildRayMesh(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices, uint32_t indexStart,
                     uint32_t indexCount, int32_t vertexStart)
{
    RayMeshBuild build(vertices, indices, indexStart, indexCount, vertexStart);
    while (!build.Advance(UINT32_MAX)) {
    }
    return build.Take();
}

namespace
{
template <typename T> RayGeometryBytes MeshSection(const std::vector<T> &values)
{
    static_assert(sizeof(T) % sizeof(RayGeometryWord) == 0);
    return {values.data(), values.size() * sizeof(T)};
}

uint32_t PageWordOffset(uint64_t bytes)
{
    const auto words = bytes / sizeof(RayGeometryWord);
    if (words > kInvalidRayIndex)
        throw std::length_error("Ray geometry exceeds the uvec4 address range");
    return static_cast<uint32_t>(words);
}
} // namespace

RayPageUpload::RayPageUpload(const RayMeshPage &page)
    : m_headerBytes(2 * sizeof(RayGeometryWord)),
      m_sections{MeshSection(page.nodes),      MeshSection(page.positions), MeshSection(page.triangles),
                 MeshSection(page.attributes), MeshSection(page.wideNodes), MeshSection(page.wideTriangles)}
{
    // Word 0: BVH2 nodes, positions, triangles, attributes. Word 1: wide nodes,
    // wide leaf triangles.
    bytes = m_headerBytes;
    for (size_t index = 0; index < m_sections.size(); ++index) {
        m_header[index / 4][index % 4] = PageWordOffset(bytes);
        bytes += m_sections[index].bytes;
    }
    (void)PageWordOffset(bytes);
}

RayPageUpload::RayPageUpload(const RayInstancePage &page, RayGeometryStatus status, uint32_t visibilitySerial,
                             const std::vector<RayGeometryWord> &visibility)
    : m_headerBytes(sizeof(m_header)),
      m_sections{MeshSection(page.nodes),             MeshSection(page.instances),
                 MeshSection(visibility),             MeshSection(page.emissiveRanges),
                 MeshSection(page.emissiveTriangles), MeshSection(page.emissiveBounds)}
{
    const auto instances = m_headerBytes + m_sections[0].bytes;
    const auto shadowHistory = instances + m_sections[1].bytes;
    const auto emissiveRanges = shadowHistory + m_sections[2].bytes;
    const auto emissiveTriangles = emissiveRanges + m_sections[3].bytes;
    m_header[0] = {page.nodes.empty() ? kInvalidRayIndex : 0u, PageWordOffset(m_headerBytes), PageWordOffset(instances),
                   static_cast<uint32_t>(status)};
    m_header[1] = {PageWordOffset(shadowHistory), visibilitySerial, 0u, 0u};
    m_header[2] = {PageWordOffset(emissiveRanges), PageWordOffset(emissiveTriangles),
                   static_cast<uint32_t>(page.emissiveTriangles.size()),
                   static_cast<uint32_t>(page.emissiveRanges.size())};
    bytes = emissiveTriangles + m_sections[4].bytes + m_sections[5].bytes;
    (void)PageWordOffset(bytes);
}

RayGeometryBytes RayPageUpload::Section(size_t index) const noexcept
{
    return index ? m_sections[index - 1] : RayGeometryBytes{m_header.data(), m_headerBytes};
}

spatial::Bounds TransformRayBounds(const spatial::Bounds &root, const glm::mat4 &matrix)
{
    return TransformBounds(root, matrix);
}

} // namespace infernux::raytracing
