#pragma once

#include <core/math/Bvh.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace infernux
{
struct Vertex;

namespace raytracing
{

inline constexpr uint32_t kInvalidRayIndex = UINT32_MAX;
// Wide traversal packs the 6-bit tree depth (0..63) into bits 26..31 of childBase.
inline constexpr uint32_t kMaxWideNodeIndex = 0x03ffffffu;
using RayGeometryWord = std::array<uint32_t, 4>;

struct alignas(16) RayPosition
{
    float x, y, z, reserved = 0.0f;
};

struct alignas(16) RayTriangle
{
    uint32_t a, b, c;
    uint32_t primitive;
};

/// Kept apart from positions so the traversal only reads shading data on a hit.
struct alignas(16) RayVertexAttributes
{
    std::array<float, 4> uv;
    std::array<float, 4> normal;
    std::array<float, 4> tangent;
    std::array<float, 4> color;
};

struct alignas(16) RayInstance
{
    // World-to-object rows, including translation. The direction is transformed without normalization.
    std::array<float, 4> worldToObjectX;
    std::array<float, 4> worldToObjectY;
    std::array<float, 4> worldToObjectZ;
    uint32_t root;
    uint32_t surfaceId;
    uint32_t layerMask;
    // The high bit is set for a mirrored transform. The remaining bits address the wide BLAS.
    uint32_t wideRootAndOrientation = 0;
    std::array<float, 4> objectToWorldX;
    std::array<float, 4> objectToWorldY;
    std::array<float, 4> objectToWorldZ;
};

static_assert(sizeof(RayPosition) == 16 && sizeof(RayTriangle) == 16 && sizeof(RayInstance) == 112);
static_assert(sizeof(RayVertexAttributes) == 64);
static_assert(offsetof(RayInstance, root) == 48 && offsetof(RayInstance, wideRootAndOrientation) == 60);
static_assert(offsetof(RayInstance, objectToWorldX) == 64);
inline constexpr uint32_t kRayInstanceWords = sizeof(RayInstance) / sizeof(RayGeometryWord);

/// Immutable object-space data for one contiguous indexed triangle slice.
struct RayMesh
{
    std::vector<spatial::BvhNode> nodes;
    std::vector<RayPosition> positions;
    std::vector<RayVertexAttributes> attributes;
    std::vector<RayTriangle> triangles;
    std::shared_ptr<const spatial::BvhTopology> topology;
    std::vector<uint32_t> sourceVertices;
    std::vector<std::vector<uint32_t>> refitLevels;
    std::vector<uint32_t> refitLeaves;
    bool gpuRefit = false;
};

struct RayMeshPlacement
{
    spatial::Bounds bounds;
    // Index of the immutable local bounds (or the binary topology used for GPU refit).
    uint32_t root = kInvalidRayIndex;
    uint32_t wideRoot = 0;
    uint32_t subBoundsCount = 0;
    std::array<spatial::Bounds, 8> subBounds{};
};

struct RayMeshInstance
{
    RayMeshPlacement mesh;
    glm::mat4 objectToWorld;
    uint32_t surfaceId;
    uint32_t layerMask;
};

/// Eight-wide compressed node (Ylitie et al. 2017). Five uvec4 words:
///   0: origin xyz, exponents xyz (biased bytes) | inner-child mask << 24
///   1: first inner child, first leaf triangle, slot metadata 0-3, 4-7
///   2-4: quantized child bounds, lo.x lo.y lo.z hi.x hi.y hi.z (8 bytes each)
/// Inner children occupy consecutive nodes in slot order. Slot metadata holds
/// 0 for an empty slot, 0b001'11sss (24 + slot) for an inner child, or a unary
/// triangle count in the upper three bits and the leaf's triangle offset below.
struct alignas(16) RayWideNode
{
    std::array<RayGeometryWord, 5> words{};
};

/// Leaf triangles in node order: three object-space corners; corner a stores the
/// original page triangle index in w so hits resolve shading attributes as before,
/// corner b stores the primitive.
struct alignas(16) RayWideTriangle
{
    std::array<RayGeometryWord, 3> words{};
};

static_assert(sizeof(RayWideNode) == 80 && sizeof(RayWideTriangle) == 48);

/// Object-space slices live in this page independently of the instance transforms.
struct RayMeshPage
{
    // Static slices keep one bounds record for mixed TLAS refit. Deformed slices also keep their links.
    std::vector<spatial::BvhNode> nodes;
    std::vector<RayPosition> positions;
    std::vector<RayTriangle> triangles;
    std::vector<RayVertexAttributes> attributes;
    std::vector<RayMeshPlacement> placements;
    std::vector<std::shared_ptr<const std::vector<RayMeshPlacement>>> level1SubPlacements;
    std::vector<std::shared_ptr<const std::vector<RayMeshPlacement>>> level2SubPlacements;
    // Static traversal uses a wide root stored directly in each instance.
    std::vector<RayWideNode> wideNodes;
    std::vector<RayWideTriangle> wideTriangles;
};

struct RayInstancePage
{
    std::vector<spatial::BvhNode> nodes;
    std::vector<RayInstance> instances;
    std::shared_ptr<const spatial::BvhTopology> topology;
    std::vector<spatial::Bounds> sourceBounds;
    std::vector<RayGeometryWord> emissiveRanges;
    std::vector<RayGeometryWord> emissiveTriangles;
    std::vector<RayGeometryWord> emissiveBounds;
};

[[nodiscard]] spatial::Bounds TransformRayBounds(const spatial::Bounds &root, const glm::mat4 &matrix);

/// The draw's streams remain alive and unchanged until the last continuation.
class RayMeshBuild
{
  public:
    RayMeshBuild(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices, uint32_t indexStart,
                 uint32_t indexCount, int32_t vertexStart, const std::vector<glm::mat4> *skinPalette = nullptr,
                 std::shared_ptr<const spatial::BvhTopology> topology = {}, bool captureSources = false);
    ~RayMeshBuild();
    [[nodiscard]] bool Advance(uint32_t budget);
    [[nodiscard]] RayMesh Take();

  private:
    struct State;
    std::unique_ptr<State> m_state;
};

/// Packs each independent BLAS once. Source meshes remain alive through the build.
class RayMeshPageBuild
{
  public:
    explicit RayMeshPageBuild(const std::vector<RayMesh> &meshes,
                              std::vector<RayMeshPage> *wideParts = nullptr);
    ~RayMeshPageBuild();
    [[nodiscard]] bool Advance(uint32_t budget);
    [[nodiscard]] RayMeshPage Take();

  private:
    struct State;
    std::unique_ptr<State> m_state;
};

class RayInstancePageBuild
{
  public:
    explicit RayInstancePageBuild(const std::vector<RayMeshInstance> &instances,
                                  std::shared_ptr<const spatial::BvhTopology> topology = {});
    ~RayInstancePageBuild();
    [[nodiscard]] bool Advance(uint32_t budget);
    [[nodiscard]] RayInstancePage Take();

  private:
    struct State;
    std::unique_ptr<State> m_state;
};

[[nodiscard]] RayMesh BuildRayMesh(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices,
                                   uint32_t indexStart, uint32_t indexCount, int32_t vertexStart);

enum class RayGeometryStatus : uint32_t
{
    Pending,
    Ready,
    Unavailable,
};

struct RayGeometryBytes
{
    const void *data;
    size_t bytes;
};

/// A page lives at its final offsets through the bounded upload, without a second packed copy.
struct RayPageUpload
{
    RayPageUpload(const RayMeshPage &page);
    RayPageUpload(const RayInstancePage &page, RayGeometryStatus status, uint32_t visibilitySerial = 0,
                  const std::vector<RayGeometryWord> &visibility = {});
    [[nodiscard]] RayGeometryBytes Section(size_t index) const noexcept;
    static constexpr size_t sectionCount = 7;
    uint64_t bytes = 0;

  private:
    std::array<RayGeometryWord, 3> m_header{};
    size_t m_headerBytes = sizeof(RayGeometryWord);
    std::array<RayGeometryBytes, sectionCount - 1> m_sections{};
};

} // namespace raytracing
} // namespace infernux
