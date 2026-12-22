/**
 * @file MeshCollider.cpp
 * @brief MeshCollider implementation — triangle mesh or convex hull shape creation.
 */

// Include Jolt/Jolt.h before the other Jolt headers.
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

// Jolt's codec relies on MeshShape.h for AABox, ByteBuffer and IndexedTriangleList.
#include <Jolt/AABBTree/TriangleCodec/TriangleCodecIndexed8BitPackSOA4Flags.h>

#include "ComponentDocumentValidation.h"
#include "MeshCollider.h"

#include "ComponentFactory.h"
#include "GameObject.h"
#include "MeshRenderer.h"
#include "Rigidbody.h"
#include "core/math/Bvh.h"
#include "core/threading/JobSystem.h"
#include "physics/PhysicsECSStore.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <core/log/InxLog.h>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <vector>

namespace infernux
{

struct CookedGeometry
{
    JPH::RefConst<JPH::Shape> shape;
    std::vector<glm::vec3> hullPositions;
    std::vector<uint32_t> hullEdges;
    bool closedMesh = false;
};

struct CookingCacheKey
{
    uint64_t hashA = 0;
    uint64_t hashB = 0;
    size_t vertexCount = 0;
    size_t indexCount = 0;
    bool convex = false;
    glm::vec3 worldScale{1.0f};

    bool operator==(const CookingCacheKey &other) const
    {
        return hashA == other.hashA && hashB == other.hashB && vertexCount == other.vertexCount &&
               indexCount == other.indexCount && convex == other.convex && worldScale == other.worldScale;
    }
};

struct CookingCacheKeyHash
{
    size_t operator()(const CookingCacheKey &key) const
    {
        return static_cast<size_t>(key.hashA ^
                                   (key.hashB + 0x9e3779b97f4a7c15ULL + (key.hashA << 6) + (key.hashA >> 2)));
    }
};

struct MeshCookingResult
{
    CookingCacheKey key;
    std::shared_ptr<const CookedGeometry> geometry;
    std::string error;
};

namespace
{
constexpr size_t kMaxCookingCacheEntries = 128;
std::mutex g_cookingCacheMutex;
std::unordered_map<CookingCacheKey, std::shared_ptr<const CookedGeometry>, CookingCacheKeyHash> g_cookingCache;
std::deque<CookingCacheKey> g_cookingCacheOrder;
std::atomic<size_t> g_cookingCacheHits{0};
std::atomic<size_t> g_cookingCacheMisses{0};
std::atomic<size_t> g_asyncCookingSubmissions{0};

struct CookingWaiter
{
    PhysicsTargetReference target;
    uint64_t revision = 0;
};

struct InflightCooking
{
    JobHandle job;
    std::vector<CookingWaiter> waiters;
};

// In-flight ownership is main-thread only. Workers publish immutable payloads
// through the completion queue and never retain Collider/GameObject pointers.
std::unordered_map<CookingCacheKey, InflightCooking, CookingCacheKeyHash> g_inflightCooking;
std::mutex g_cookingCompletionMutex;
std::deque<std::shared_ptr<const MeshCookingResult>> g_cookingCompletions;

JPH::RefConst<JPH::Shape> OffsetMeshCenter(const JPH::RefConst<JPH::Shape> &shape, const glm::vec3 &center)
{
    if (center == glm::vec3(0.0f))
        return shape;
    return new JPH::RotatedTranslatedShape(JPH::Vec3(center.x, center.y, center.z), JPH::Quat::sIdentity(), shape);
}

CookingCacheKey HashGeometry(const std::vector<glm::vec3> &vertices, const std::vector<uint32_t> &indices, bool convex,
                             const glm::vec3 &worldScale)
{
    CookingCacheKey key{14695981039346656037ULL, 1099511628211ULL, vertices.size(), indices.size(), convex, worldScale};
    const auto append = [&key](const void *data, size_t size) {
        const auto *bytes = static_cast<const unsigned char *>(data);
        for (size_t index = 0; index < size; ++index) {
            key.hashA ^= bytes[index];
            key.hashA *= 1099511628211ULL;
            key.hashB ^= static_cast<uint64_t>(bytes[index]) + 0x9e3779b97f4a7c15ULL;
            key.hashB *= 14029467366897019727ULL;
        }
    };
    append(&convex, sizeof(convex));
    append(&worldScale.x, sizeof(float));
    append(&worldScale.y, sizeof(float));
    append(&worldScale.z, sizeof(float));
    for (const auto &vertex : vertices) {
        append(&vertex.x, sizeof(vertex.x));
        append(&vertex.y, sizeof(vertex.y));
        append(&vertex.z, sizeof(vertex.z));
    }
    if (!indices.empty())
        append(indices.data(), indices.size() * sizeof(uint32_t));
    return key;
}

std::shared_ptr<const CookedGeometry> FindCookedGeometry(const CookingCacheKey &key)
{
    std::lock_guard<std::mutex> lock(g_cookingCacheMutex);
    const auto it = g_cookingCache.find(key);
    if (it == g_cookingCache.end())
        return nullptr;
    ++g_cookingCacheHits;
    return it->second;
}

void StoreCookedGeometry(const CookingCacheKey &key, std::shared_ptr<const CookedGeometry> geometry)
{
    std::lock_guard<std::mutex> lock(g_cookingCacheMutex);
    if (g_cookingCache.find(key) != g_cookingCache.end())
        return;
    while (g_cookingCache.size() >= kMaxCookingCacheEntries) {
        g_cookingCache.erase(g_cookingCacheOrder.front());
        g_cookingCacheOrder.pop_front();
    }
    g_cookingCache.emplace(key, std::move(geometry));
    g_cookingCacheOrder.push_back(key);
}

} // namespace

void MeshCollider::ClearCookingCache()
{
    FlushCompletedCooking(true);
    std::lock_guard<std::mutex> lock(g_cookingCacheMutex);
    g_cookingCache.clear();
    g_cookingCacheOrder.clear();
    g_cookingCacheHits.store(0);
    g_cookingCacheMisses.store(0);
    g_asyncCookingSubmissions.store(0);
}

std::pair<size_t, size_t> MeshCollider::GetCookingCacheStats()
{
    return {g_cookingCacheHits.load(), g_cookingCacheMisses.load()};
}

size_t MeshCollider::GetPendingCookingCount()
{
    return g_inflightCooking.size();
}

size_t MeshCollider::GetAsyncCookingSubmissionCount()
{
    return g_asyncCookingSubmissions.load();
}

// ---------------------------------------------------------------------------
// Mesh cooking — mirrors Unity's MeshCollider cooking options:
//   WeldColocatedVertices + EnableMeshCleaning.
// Merges near-duplicate vertices and removes degenerate triangles so that
// Jolt's MeshShape receives clean, well-formed geometry.
// ---------------------------------------------------------------------------
static void CookMeshGeometry(std::vector<glm::vec3> &vertices, std::vector<uint32_t> &indices)
{
    if (vertices.empty() || indices.size() < 3)
        return;

    // --- Step 1: Weld colocated vertices ---
    // Quantize vertex positions into a grid; vertices that fall into the same
    // cell are treated as identical.  This eliminates duplicates created by
    // different normals / UVs in the rendering mesh.
    constexpr float kWeldCellSize = 1e-4f;
    const float invCell = 1.0f / kWeldCellSize;

    struct IVec3Hash
    {
        size_t operator()(const glm::ivec3 &v) const
        {
            size_t h = std::hash<int>()(v.x);
            h ^= std::hash<int>()(v.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(v.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    std::unordered_map<glm::ivec3, uint32_t, IVec3Hash> posMap;
    std::vector<glm::vec3> newVerts;
    std::vector<uint32_t> remap(vertices.size());
    newVerts.reserve(vertices.size());

    for (size_t i = 0; i < vertices.size(); ++i) {
        glm::ivec3 key(static_cast<int>(std::round(vertices[i].x * invCell)),
                       static_cast<int>(std::round(vertices[i].y * invCell)),
                       static_cast<int>(std::round(vertices[i].z * invCell)));
        auto it = posMap.find(key);
        if (it != posMap.end()) {
            remap[i] = it->second;
        } else {
            uint32_t idx = static_cast<uint32_t>(newVerts.size());
            posMap[key] = idx;
            newVerts.push_back(vertices[i]);
            remap[i] = idx;
        }
    }

    for (auto &idx : indices)
        idx = remap[idx];
    vertices = std::move(newVerts);

    // --- Step 2: Remove degenerate triangles ---
    // Discard triangles with collapsed indices or near-zero area.
    constexpr float kMinTriAreaSq = 1e-12f;

    std::vector<uint32_t> clean;
    clean.reserve(indices.size());

    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        if (i0 == i1 || i1 == i2 || i0 == i2)
            continue;
        glm::vec3 e1 = vertices[i1] - vertices[i0];
        glm::vec3 e2 = vertices[i2] - vertices[i0];
        float areaSq = glm::dot(glm::cross(e1, e2), glm::cross(e1, e2));
        if (areaSq < kMinTriAreaSq)
            continue;
        clean.push_back(i0);
        clean.push_back(i1);
        clean.push_back(i2);
    }

    indices = std::move(clean);
}

static uint64_t MeshEdgeKey(uint32_t a, uint32_t b)
{
    return (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
}

static std::unordered_map<uint64_t, uint32_t> CountMeshEdges(const std::vector<uint32_t> &indices)
{
    std::unordered_map<uint64_t, uint32_t> uses;
    uses.reserve(indices.size());
    for (size_t face = 0; face < indices.size(); face += 3)
        for (size_t edge = 0; edge < 3; ++edge)
            ++uses[MeshEdgeKey(indices[face + edge], indices[face + (edge + 1) % 3])];
    return uses;
}

// Stitch partial, coplanar edge matches before Jolt classifies active edges.
// Reusing existing vertices preserves the surface and leaves exposed portions
// of a partly shared edge active. A child keeps its original cooked triangle ID.
static std::vector<uint32_t> StitchMeshEdges(const std::vector<glm::vec3> &vertices, std::vector<uint32_t> &indices,
                                             const JPH::VertexList &nativeVertices,
                                             const std::unordered_map<uint64_t, uint32_t> &uses)
{
    constexpr float matchDistance = 1.0e-6f;
    const glm::vec3 padding(matchDistance);
    struct Edge
    {
        size_t index;
        uint32_t start;
        uint32_t end;
        glm::dvec3 normal;
    };
    std::vector<Edge> edges;
    std::vector<spatial::Bounds> bounds;
    for (size_t face = 0; face < indices.size(); face += 3) {
        const glm::dvec3 a = vertices[indices[face]];
        const glm::dvec3 b = vertices[indices[face + 1]];
        const glm::dvec3 c = vertices[indices[face + 2]];
        const glm::dvec3 normal = glm::normalize(glm::cross(b - a, c - a));
        for (size_t edge = 0; edge < 3; ++edge) {
            const auto start = indices[face + edge];
            const auto end = indices[face + (edge + 1) % 3];
            if (uses.at(MeshEdgeKey(start, end)) != 1)
                continue;
            edges.push_back({face + edge, start, end, normal});
            bounds.push_back({glm::min(vertices[start], vertices[end]), glm::max(vertices[start], vertices[end])});
        }
    }
    if (edges.size() < 2)
        return {};

    const auto tree = spatial::BuildBvh(bounds);
    std::unordered_map<size_t, std::vector<uint32_t>> cuts;
    const auto interior = [](double distance, double length) {
        return distance > matchDistance && distance < length - matchDistance;
    };
    const auto match = [&](const Edge &edge, const Edge &other) {
        if (edge.index / 3 == other.index / 3 || glm::dot(edge.normal, other.normal) < 1.0 - 1.0e-12)
            return;
        const glm::dvec3 a = vertices[edge.start], b = vertices[edge.end];
        const glm::dvec3 c = vertices[other.start], d = vertices[other.end];
        const glm::dvec3 ab = b - a;
        const double length = glm::length(ab);
        const glm::dvec3 axis = ab / length;
        const double tc = glm::dot(c - a, axis), td = glm::dot(d - a, axis);
        if (tc <= td || std::min(tc, length) - std::max(td, 0.0) <= matchDistance)
            return;
        if (glm::length(c - a - tc * axis) > matchDistance || glm::length(d - a - td * axis) > matchDistance)
            return;
        if (interior(tc, length))
            cuts[edge.index].push_back(other.start);
        if (interior(td, length))
            cuts[edge.index].push_back(other.end);
        if (interior(-td, tc - td))
            cuts[other.index].push_back(edge.start);
        if (interior(length - td, tc - td))
            cuts[other.index].push_back(edge.end);
    };
    for (size_t index = 0; index < edges.size(); ++index) {
        const auto lo = bounds[index].minimum - padding;
        const auto hi = bounds[index].maximum + padding;
        const auto visit = [&](const auto &self, uint32_t nodeIndex) -> void {
            const auto &node = tree.nodes[nodeIndex];
            const glm::vec3 nodeLo(node.minimum[0], node.minimum[1], node.minimum[2]);
            const glm::vec3 nodeHi(node.maximum[0], node.maximum[1], node.maximum[2]);
            if (glm::any(glm::lessThan(hi, nodeLo)) || glm::any(glm::lessThan(nodeHi, lo)))
                return;
            if ((node.second & spatial::kBvhLeafBit) == 0) {
                self(self, node.first);
                self(self, node.second);
                return;
            }
            const uint32_t end = node.first + (node.second & ~spatial::kBvhLeafBit);
            for (uint32_t i = node.first; i < end; ++i) {
                const auto other = tree.primitiveOrder[i];
                if (other > index)
                    match(edges[index], edges[other]);
            }
        };
        visit(visit, 0);
    }
    if (cuts.empty())
        return {};

    // Jolt can reject a short split segment after compressing its vertices.
    // The source and its subdivisions have the same bounds for that encoding.
    JPH::IndexedTriangleList originalFaces;
    originalFaces.reserve(indices.size() / 3);
    for (size_t face = 0; face < indices.size(); face += 3)
        originalFaces.emplace_back(indices[face], indices[face + 1], indices[face + 2], 0);
    const JPH::TriangleCodecIndexed8BitPackSOA4Flags::ValidationContext codec(originalFaces, nativeVertices);
    std::vector<uint32_t> stitched;
    stitched.reserve(indices.size() + 3 * cuts.size());
    std::vector<uint32_t> sourceTriangles;
    sourceTriangles.reserve(stitched.capacity() / 3);
    using Triangle = std::array<uint32_t, 3>;
    std::vector<Triangle> faces;
    for (size_t face = 0; face < indices.size(); face += 3) {
        const Triangle original{indices[face], indices[face + 1], indices[face + 2]};
        faces.assign(1, original);
        for (size_t edge = 0; edge < 3; ++edge) {
            const auto split = cuts.find(face + edge);
            if (split == cuts.end())
                continue;
            const uint32_t start = original[edge], end = original[(edge + 1) % 3];
            auto &points = split->second;
            const glm::dvec3 origin = vertices[start];
            const glm::dvec3 direction = glm::dvec3(vertices[end]) - origin;
            const auto along = [&](uint32_t vertex) {
                return glm::dot(glm::dvec3(vertices[vertex]) - origin, direction);
            };
            std::sort(points.begin(), points.end(),
                      [&](uint32_t a, uint32_t b) { return std::pair{along(a), a} < std::pair{along(b), b}; });
            points.erase(std::unique(points.begin(), points.end()), points.end());
            // Splitting another original side never removes this side.
            for (auto &piece : faces) {
                const auto startAt = std::find(piece.begin(), piece.end(), start);
                if (startAt == piece.end() || piece[(startAt - piece.begin() + 1) % 3] != end)
                    continue;
                const auto apex = piece[(startAt - piece.begin() + 2) % 3];
                piece = {start, points.front(), apex};
                points.push_back(end);
                for (size_t i = 1; i < points.size(); ++i)
                    faces.push_back({points[i - 1], points[i], apex});
                break;
            }
        }
        if (faces.size() > 1 && std::any_of(faces.begin(), faces.end(), [&](const Triangle &piece) {
                const JPH::IndexedTriangle triangle(piece[0], piece[1], piece[2], 0);
                return triangle.IsDegenerate(nativeVertices) || codec.IsDegenerate(triangle);
            }))
            faces.assign(1, original);
        for (const auto &piece : faces) {
            stitched.insert(stitched.end(), piece.begin(), piece.end());
            sourceTriangles.push_back(static_cast<uint32_t>(face / 3));
        }
    }
    if (stitched.size() == indices.size())
        return {};
    indices = std::move(stitched);
    return sourceTriangles;
}

// ---------------------------------------------------------------------------
// Winding-order correction for Jolt MeshShape (CCW = outward-facing front).
//
// Uses the signed-volume heuristic (divergence theorem): for a *closed* mesh,
// positive signed volume ⇒ CCW-outward winding; negative ⇒ winding is
// inverted.  For near-planar / open meshes the signed volume is tiny, so we
// fall back to checking the scale determinant (negative ⇒ odd number of axis
// reflections which flips winding).
// ---------------------------------------------------------------------------
static void EnsureOutwardWinding(std::vector<glm::vec3> &vertices, std::vector<uint32_t> &indices,
                                 const glm::vec3 &worldScale, bool closedMesh)
{
    if (indices.size() < 3)
        return;

    bool needFlip = false;
    double signedVol6 = 0.0;
    double aabbVol = 0.0;
    if (closedMesh) {
        // Compute signed volume × 6 in double precision (already-scaled vertices).
        // The divergence theorem applies only to closed manifolds; open shells have
        // origin-dependent signed tetrahedral sums.
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const glm::dvec3 a(vertices[indices[i]]);
            const glm::dvec3 b(vertices[indices[i + 1]]);
            const glm::dvec3 c(vertices[indices[i + 2]]);
            signedVol6 += glm::dot(a, glm::cross(b, c));
        }

        glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
        for (const auto &v : vertices) {
            mn = glm::min(mn, v);
            mx = glm::max(mx, v);
        }
        aabbVol =
            static_cast<double>(mx.x - mn.x) * static_cast<double>(mx.y - mn.y) * static_cast<double>(mx.z - mn.z);
    }

    if (closedMesh && std::abs(signedVol6) > aabbVol * 0.01) {
        needFlip = (signedVol6 < 0.0);
    } else {
        // Open or degenerate mesh — preserve authored front faces unless odd-axis reflection inverted them.
        needFlip = (worldScale.x * worldScale.y * worldScale.z < 0.0f);
    }

    if (needFlip) {
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            std::swap(indices[i + 1], indices[i + 2]);
        }
        INXLOG_INFO("MeshCollider: flipped triangle winding (signed-vol=", signedVol6, ", aabb-vol=", aabbVol,
                    ", need-flip=true)");
    }
}

static std::shared_ptr<const CookedGeometry> CookGeometry(std::vector<glm::vec3> vertices,
                                                          std::vector<uint32_t> indices, bool convex,
                                                          const glm::vec3 &worldScale, std::string &error)
{
    auto cooked = std::make_shared<CookedGeometry>();
    const auto finish = [&cooked, &error](const JPH::ShapeSettings::ShapeResult &result,
                                          const char *description) -> std::shared_ptr<const CookedGeometry> {
        if (result.HasError()) {
            error = std::string(description) + ": " + result.GetError().c_str();
            return nullptr;
        }
        cooked->shape = result.Get();
        return cooked;
    };
    if (convex) {
        JPH::Array<JPH::Vec3> allPoints;
        allPoints.reserve(static_cast<int>(vertices.size()));
        for (const auto &vertex : vertices)
            allPoints.emplace_back(vertex.x, vertex.y, vertex.z);

        JPH::ConvexHullShapeSettings settings(allPoints);
        // Keep the rounded support and the actual hull within narrow-phase accuracy.
        settings.mMaxErrorConvexRadius = JPH::cDefaultCollisionTolerance;
        const auto result = settings.Create();
        if (result.HasError())
            return finish(result, "convex mesh cooking failed");
        // Queries and gizmos describe the same final native hull used by physics.
        const auto *hull = static_cast<const JPH::ConvexHullShape *>(result.Get().GetPtr());
        const glm::vec3 inverseScale(worldScale.x != 0.0f ? 1.0f / worldScale.x : 1.0f,
                                     worldScale.y != 0.0f ? 1.0f / worldScale.y : 1.0f,
                                     worldScale.z != 0.0f ? 1.0f / worldScale.z : 1.0f);
        cooked->hullPositions.reserve(hull->GetNumPoints());
        for (uint32_t index = 0; index < hull->GetNumPoints(); ++index) {
            const auto point = hull->GetPoint(index) + hull->GetCenterOfMass();
            cooked->hullPositions.emplace_back(glm::vec3(point.GetX(), point.GetY(), point.GetZ()) * inverseScale);
        }
        uint32_t faceVertices[JPH::ConvexHullShape::cMaxPointsInHull];
        for (uint32_t face = 0; face < hull->GetNumFaces(); ++face) {
            const uint32_t count = hull->GetFaceVertices(face, JPH::ConvexHullShape::cMaxPointsInHull, faceVertices);
            for (uint32_t index = 0; index < count; ++index) {
                cooked->hullEdges.push_back(faceVertices[index]);
                cooked->hullEdges.push_back(faceVertices[(index + 1) % count]);
            }
        }
        return finish(result, "convex mesh cooking failed");
    }

    CookMeshGeometry(vertices, indices);
    if (indices.size() < 3) {
        error = "mesh cooking removed every triangle";
        return nullptr;
    }
    // The source has already been welded and cleaned. Preserve its topological
    // boundary with the immutable cook: ray parity and signed-volume winding
    // checks only define an interior for a closed manifold, never for an open surface.
    JPH::MeshShapeSettings settings;
    settings.mTriangleVertices.reserve(static_cast<int>(vertices.size()));
    for (const auto &vertex : vertices)
        settings.mTriangleVertices.emplace_back(vertex.x, vertex.y, vertex.z);
    auto edgeUses = CountMeshEdges(indices);
    const bool hasBoundary =
        std::any_of(edgeUses.begin(), edgeUses.end(), [](const auto &edge) { return edge.second == 1; });
    const auto sourceTriangles = hasBoundary ? StitchMeshEdges(vertices, indices, settings.mTriangleVertices, edgeUses)
                                             : std::vector<uint32_t>();
    if (!sourceTriangles.empty())
        edgeUses = CountMeshEdges(indices);
    cooked->closedMesh = !edgeUses.empty() && std::all_of(edgeUses.begin(), edgeUses.end(),
                                                          [](const auto &edge) { return edge.second == 2; });
    EnsureOutwardWinding(vertices, indices, worldScale, cooked->closedMesh);
    settings.mIndexedTriangles.reserve(static_cast<int>(indices.size() / 3));
    for (size_t index = 0; index < indices.size(); index += 3) {
        const uint32_t triangle = static_cast<uint32_t>(index / 3);
        settings.mIndexedTriangles.emplace_back(indices[index], indices[index + 1], indices[index + 2], 0,
                                                sourceTriangles.empty() ? triangle : sourceTriangles[triangle]);
    }
    settings.mPerTriangleUserData = true;
    settings.SetEmbedded();
    return finish(settings.Create(), "mesh shape cooking failed");
}

namespace
{
SemanticTypeDescriptor DescribeMeshCollider()
{
    auto type = Collider::DescribeSemanticType("MeshCollider", "infernux.component.mesh-collider", "Mesh Collider");
    Collider::AddSemanticField(type, "convex", "BOOL", false, "mesh_collider.convex", "mesh_collider.tooltip.convex");
    return type;
}

const bool registeredMeshCollider = ComponentFactory::Register(
    "MeshCollider", [] { return std::make_unique<MeshCollider>(); }, MeshCollider::ValidateSerializedDocument,
    MeshCollider::GetTypeConstraints(), DescribeMeshCollider);
} // namespace

void MeshCollider::Awake()
{
    if (auto *go = GetGameObject()) {
        if (auto *rigidbody = go->GetComponent<Rigidbody>();
            rigidbody && rigidbody->IsEnabled() && !rigidbody->IsKinematic()) {
            m_convex = true;
        }
    }
    Collider::Awake();
}

void MeshCollider::SetConvex(bool convex)
{
    if (!convex) {
        if (auto *go = GetGameObject()) {
            if (auto *rigidbody = go->GetComponent<Rigidbody>();
                rigidbody && rigidbody->IsEnabled() && !rigidbody->IsKinematic()) {
                throw std::invalid_argument("dynamic Rigidbody requires MeshCollider.convex = true");
            }
        }
    }
    if (m_convex == convex) {
        return;
    }
    m_convex = convex;
    InvalidatePendingCooking();
    RequestShapeUpdate();
}

void MeshCollider::OnMeshGeometryChanged()
{
    CaptureMeshGeometry();
    InvalidatePendingCooking();
    RequestShapeUpdate();
}

void MeshCollider::RequestShapeUpdate()
{
    if (GetBodyId() == 0xFFFFFFFF)
        PhysicsECSStore::Instance().QueueBodyCreation(Data().actorHandle);
    else
        RebuildShape();
}

void MeshCollider::InvalidatePendingCooking() const
{
    ++m_cookingRevision;
    m_cookingPending = false;
    m_cookingResult.reset();
}

void MeshCollider::AutoFitToMesh()
{
    // MeshCollider uses the actual mesh vertices directly,
    // so center should remain at origin (no offset needed).
    DataMut().center = glm::vec3(0.0f);
}

void MeshCollider::CaptureMeshGeometry() const
{
    // Asset-backed MeshRenderers can publish their GUID before the registry
    // has resolved the actual mesh.  Do not turn that transient state into a
    // permanent empty snapshot: the next physics safe point must be allowed
    // to discover the now-ready sibling geometry.
    m_hasGeometrySnapshot = CollectMeshGeometry(m_sourceVertices, m_sourceIndices);
}

bool MeshCollider::CollectMeshGeometry(std::vector<glm::vec3> &outVertices, std::vector<uint32_t> &outIndices) const
{
    outVertices.clear();
    outIndices.clear();

    auto *go = GetGameObject();
    if (!go) {
        return false;
    }

    auto *mr = go->GetComponent<MeshRenderer>();
    if (mr && mr->HasInlineMesh() && !mr->GetInlineVertices().empty() && mr->GetInlineIndices().size() >= 3) {
        outVertices.reserve(mr->GetInlineVertices().size());
        for (const auto &vertex : mr->GetInlineVertices()) {
            outVertices.push_back(vertex.pos);
        }
        outIndices = mr->GetInlineIndices();
        return true;
    }

    // PATH 2: Asset-managed mesh (loaded from .fbx/.obj/.gltf etc.)
    if (mr && mr->HasMeshAsset()) {
        auto mesh = mr->GetMeshAssetRef().Get();
        if (mesh && !mesh->GetVertices().empty() && mesh->GetIndices().size() >= 3) {
            // Match the renderer's selection, not the complete source model.
            // Compact selected vertices as well: convex cooking consumes all
            // supplied positions, including ones not referenced by triangles.
            const auto geometry = mr->GetAssetGeometry();
            if (!geometry)
                return false;
            std::unordered_map<uint32_t, uint32_t> selectedVertices;
            const auto append = [&](size_t start, size_t count, const glm::vec3 &pivot) {
                for (size_t offset = 0; offset < count; ++offset) {
                    const uint32_t source = geometry->indices.at(start + offset);
                    const auto [entry, inserted] =
                        selectedVertices.emplace(source, static_cast<uint32_t>(outVertices.size()));
                    if (inserted)
                        outVertices.push_back(geometry->vertices.at(source).pos + pivot);
                    outIndices.push_back(entry->second);
                }
            };
            const auto &subMeshes = geometry->subMeshes;
            const int32_t selectedSubmesh = mr->GetSubmeshIndex();
            if (subMeshes.empty()) {
                append(0, geometry->indices.size(), glm::vec3(0));
            } else if (selectedSubmesh >= 0 && static_cast<size_t>(selectedSubmesh) < subMeshes.size()) {
                const auto &sub = subMeshes[selectedSubmesh];
                append(sub.indexStart, sub.indexCount, mr->GetMeshPivotOffset());
            } else {
                for (const auto &sub : subMeshes)
                    if (mr->GetNodeGroup() < 0 || static_cast<int32_t>(sub.nodeGroup) == mr->GetNodeGroup())
                        append(sub.indexStart, sub.indexCount, glm::vec3(0));
            }
            return !outIndices.empty();
        }
    }

    return false;
}

JPH::RefConst<JPH::Shape> MeshCollider::CreateJoltShape() const
{
    m_shapeError.clear();
    if (!m_hasGeometrySnapshot)
        CaptureMeshGeometry();
    std::vector<glm::vec3> vertices = m_sourceVertices;
    std::vector<uint32_t> indices = m_sourceIndices;
    glm::vec3 worldScale(1.0f);
    if (auto *go = GetGameObject()) {
        if (auto *transform = go->GetTransform())
            worldScale = transform->GetWorldScale();
    }
    for (auto &vertex : vertices)
        vertex *= worldScale;
    if (vertices.empty()) {
        InvalidatePendingCooking();
        m_shapeError = "MeshCollider requires a MeshRenderer with valid mesh geometry";
        return nullptr;
    }
    if (indices.size() < 3 || indices.size() % 3 != 0) {
        InvalidatePendingCooking();
        m_shapeError = "MeshCollider index data must contain complete triangles";
        return nullptr;
    }
    for (const auto &vertex : vertices) {
        if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z)) {
            InvalidatePendingCooking();
            m_shapeError = "MeshCollider vertices must contain only finite coordinates";
            return nullptr;
        }
    }
    for (const uint32_t index : indices) {
        if (index >= vertices.size()) {
            InvalidatePendingCooking();
            m_shapeError = "MeshCollider index data references a missing vertex";
            return nullptr;
        }
    }

    const bool useConvex = m_convex;
    if (auto *rb = PhysicsECSStore::FindAttachedRigidbody(GetGameObject());
        rb && rb->IsEnabled() && !rb->IsKinematic()) {
        if (!m_convex) {
            InvalidatePendingCooking();
            m_shapeError = "dynamic Rigidbody requires MeshCollider.convex = true";
            return nullptr;
        }
    }
    const CookingCacheKey cookingKey = HashGeometry(vertices, indices, useConvex, worldScale);
    if (m_cookingResult && !(m_cookingResult->key == cookingKey))
        InvalidatePendingCooking();
    if (m_cookingResult && !m_cookingResult->error.empty()) {
        m_shapeError = m_cookingResult->error;
        return nullptr;
    }
    auto cookedGeometry = m_cookingResult ? m_cookingResult->geometry : FindCookedGeometry(cookingKey);

    if (!cookedGeometry && !JobSystem::IsAvailable()) {
        ++g_cookingCacheMisses;
        cookedGeometry = CookGeometry(std::move(vertices), std::move(indices), useConvex, worldScale, m_shapeError);
        m_cookingResult =
            std::make_shared<MeshCookingResult>(MeshCookingResult{cookingKey, cookedGeometry, m_shapeError});
        if (!cookedGeometry)
            return nullptr;
        StoreCookedGeometry(cookingKey, cookedGeometry);
    } else if (!cookedGeometry) {
        const bool sameRequest = m_cookingPending && m_pendingHashA == cookingKey.hashA &&
                                 m_pendingHashB == cookingKey.hashB && m_pendingVertexCount == cookingKey.vertexCount &&
                                 m_pendingIndexCount == cookingKey.indexCount && m_pendingConvex == cookingKey.convex;
        if (!sameRequest) {
            const uint64_t revision = ++m_cookingRevision;
            m_pendingHashA = cookingKey.hashA;
            m_pendingHashB = cookingKey.hashB;
            m_pendingVertexCount = cookingKey.vertexCount;
            m_pendingIndexCount = cookingKey.indexCount;
            m_pendingConvex = cookingKey.convex;
            m_cookingPending = true;

            CookingWaiter waiter{PhysicsTargetReference(this), revision};
            auto inflight = g_inflightCooking.find(cookingKey);
            if (inflight != g_inflightCooking.end()) {
                inflight->second.waiters.push_back(waiter);
            } else {
                ++g_cookingCacheMisses;
                ++g_asyncCookingSubmissions;
                InflightCooking request;
                request.waiters.push_back(waiter);
                request.job =
                    JobSystem::Get().Schedule([key = cookingKey, vertices = std::move(vertices),
                                               indices = std::move(indices), useConvex, worldScale]() mutable {
                        auto completion = std::make_shared<MeshCookingResult>();
                        completion->key = key;
                        try {
                            completion->geometry = CookGeometry(std::move(vertices), std::move(indices), useConvex,
                                                                worldScale, completion->error);
                        } catch (const std::exception &exception) {
                            completion->error = std::string("mesh cooking worker failed: ") + exception.what();
                        } catch (...) {
                            completion->error = "mesh cooking worker failed with an unknown exception";
                        }
                        std::lock_guard<std::mutex> lock(g_cookingCompletionMutex);
                        g_cookingCompletions.push_back(std::move(completion));
                    });
                g_inflightCooking.emplace(cookingKey, std::move(request));
            }
        }
        return nullptr;
    }

    if (m_cookingPending)
        InvalidatePendingCooking();
    if (!m_cookingResult)
        m_cookingResult = std::make_shared<MeshCookingResult>(MeshCookingResult{cookingKey, cookedGeometry, {}});
    return OffsetMeshCenter(cookedGeometry->shape, GetCenterInRigidSpace());
}

JPH::RefConst<JPH::Shape> MeshCollider::GetPublishedConvexQueryShape() const
{
    if (m_publishedGeometry && m_publishedGeometry->shape->GetType() == JPH::EShapeType::Convex)
        return OffsetMeshCenter(m_publishedGeometry->shape, Data().publishedRigidCenter);
    if (m_publishedGeometry || !IsConvex())
        throw std::invalid_argument("Collider penetration requires MeshCollider.convex = true");
    throw std::runtime_error("MeshCollider has no published convex geometry for a penetration query");
}

bool MeshCollider::IsPublishedMeshClosed() const noexcept
{
    return m_publishedGeometry && m_publishedGeometry->closedMesh;
}

std::shared_ptr<const CookedGeometry> MeshCollider::CaptureCookedGeometry() const
{
    // Only contributing members of a completed actor candidate are captured.
    return m_cookingResult->geometry;
}

void MeshCollider::PublishCookedGeometry(std::shared_ptr<const CookedGeometry> geometry) noexcept
{
    if (m_publishedGeometry == geometry)
        return;
    m_publishedGeometry = std::move(geometry);
    ++m_collisionGeometryRevision;
    m_store->NotifyCollisionSceneChanged();
}

const std::vector<glm::vec3> &MeshCollider::GetConvexHullPositions() const
{
    static const std::vector<glm::vec3> empty;
    return m_publishedGeometry ? m_publishedGeometry->hullPositions : empty;
}

const std::vector<uint32_t> &MeshCollider::GetConvexHullEdges() const
{
    static const std::vector<uint32_t> empty;
    return m_publishedGeometry ? m_publishedGeometry->hullEdges : empty;
}

void MeshCollider::CompleteCooking(std::shared_ptr<const MeshCookingResult> result, uint64_t revision)
{
    const auto &key = result->key;
    if (!m_cookingPending || m_cookingRevision != revision || m_pendingHashA != key.hashA ||
        m_pendingHashB != key.hashB || m_pendingVertexCount != key.vertexCount ||
        m_pendingIndexCount != key.indexCount || m_pendingConvex != key.convex)
        return;

    m_cookingPending = false;
    m_cookingResult = std::move(result);
    m_shapeError = m_cookingResult->error;
    if (m_shapeError.empty())
        RequestShapeUpdate();
}

void MeshCollider::FlushCompletedCooking(bool waitForAll)
{
    if (waitForAll && !g_inflightCooking.empty()) {
        if (!JobSystem::IsAvailable())
            throw std::logic_error("cannot wait for mesh cooking after JobSystem shutdown");
        std::vector<JobHandle> jobs;
        jobs.reserve(g_inflightCooking.size());
        for (const auto &entry : g_inflightCooking)
            jobs.push_back(entry.second.job);
        for (const auto &job : jobs)
            JobSystem::Get().Wait(job);
    }

    std::deque<std::shared_ptr<const MeshCookingResult>> completions;
    {
        std::lock_guard<std::mutex> lock(g_cookingCompletionMutex);
        completions.swap(g_cookingCompletions);
    }

    for (auto &completion : completions) {
        auto inflight = g_inflightCooking.find(completion->key);
        if (inflight == g_inflightCooking.end())
            continue;
        auto waiters = std::move(inflight->second.waiters);
        g_inflightCooking.erase(inflight);
        if (completion->geometry)
            StoreCookedGeometry(completion->key, completion->geometry);

        for (const auto &waiter : waiters) {
            auto *collider = dynamic_cast<MeshCollider *>(waiter.target.GetComponent());
            if (!collider)
                continue;
            collider->CompleteCooking(completion, waiter.revision);
        }
    }
}

nlohmann::json MeshCollider::SerializeDocument() const
{
    auto baseJson = Collider::SerializeDocument();
    baseJson["convex"] = m_convex;
    return baseJson;
}

void MeshCollider::ValidateSerializedDocument(const nlohmann::json &j)
{
    using namespace component_document_validation;
    ValidateComponentDocument(j, "MeshCollider", {"is_trigger", "center", "physic_material_guid", "convex"});
    RequireBoolean(j, "is_trigger", "MeshCollider");
    RequireFiniteVector(j, "center", 3, "MeshCollider");
    RequireString(j, "physic_material_guid", "MeshCollider");
    RequireBoolean(j, "convex", "MeshCollider");
}

bool MeshCollider::DeserializeDocument(const nlohmann::json &j)
{
    try {
        ValidateSerializedDocument(j);
        const bool stagedConvex = j["convex"].get<bool>();
        if (!Collider::DeserializeDocument(j))
            return false;
        if (m_convex != stagedConvex) {
            m_convex = stagedConvex;
            InvalidatePendingCooking();
        }
        RequestShapeUpdate();
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("MeshCollider::Deserialize failed: ", e.what());
        return false;
    }
}

std::unique_ptr<Component> MeshCollider::Clone() const
{
    auto clone = std::make_unique<MeshCollider>();
    CloneBaseColliderData(*clone);
    clone->m_convex = m_convex;
    clone->m_hasGeometrySnapshot = m_hasGeometrySnapshot;
    clone->m_sourceVertices = m_sourceVertices;
    clone->m_sourceIndices = m_sourceIndices;
    clone->m_shapeError = m_shapeError;
    clone->m_cookingResult = m_cookingResult;
    return clone;
}

} // namespace infernux
