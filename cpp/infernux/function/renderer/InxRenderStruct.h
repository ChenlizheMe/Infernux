#pragma once

#include <function/renderer/RenderPoseBuffer.h>
#define GLM_FORCE_RADIANS
#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif

#include "RendererParameterBlock.h"
#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <function/renderer/Frustum.h>
#include <function/renderer/RenderIdentity.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <limits>
#include <stdexcept>

namespace infernux
{
#ifdef DrawCall
#undef DrawCall
#endif

class InxMaterial;

struct ImGuiTexturePublication
{
    uint64_t textureId = 0;
    uint64_t uploadVersion = 0;
    int width = 0;
    int height = 0;
};

/// Requested index storage for model/runtime mesh GPU publication. CPU
/// geometry remains uint32_t so physics and editing never inherit a packed
/// representation.
enum class MeshIndexFormat : uint32_t
{
    Auto,
    UInt16,
    UInt32,
};

/// Distinguishes the two immutable GPU geometry views of an imported model.
/// The GUID and runtime version remain the asset identity; this view is a
/// storage-domain discriminator, never a synthetic GUID suffix.
enum class MeshGeometryView : uint8_t
{
    MergedModelSpace,
    NodeLocal,
};

inline constexpr char BuiltinMeshGuidPrefix[] = "builtin-mesh:";
inline constexpr char CachedMeshGuidPrefix[] = "cached-mesh:";

inline bool IsBuiltinMeshGuid(std::string_view guid)
{
    return guid.rfind(BuiltinMeshGuidPrefix, 0) == 0;
}

inline MeshIndexFormat ResolveMeshIndexFormat(MeshIndexFormat requested, size_t vertexCount,
                                              const std::vector<uint32_t> &indices)
{
    const bool fits16 = vertexCount <= static_cast<size_t>(std::numeric_limits<uint16_t>::max()) + 1U;
    bool indicesFit16 = fits16;
    for (const uint32_t index : indices) {
        if (index >= vertexCount)
            throw std::invalid_argument("Mesh contains an out-of-range vertex index");
        if (index > std::numeric_limits<uint16_t>::max())
            indicesFit16 = false;
    }
    if (requested == MeshIndexFormat::UInt16 && !indicesFit16)
        throw std::invalid_argument("Mesh index_format uint16 exceeds the 16-bit vertex/index range");
    return requested == MeshIndexFormat::Auto ? (indicesFit16 ? MeshIndexFormat::UInt16 : MeshIndexFormat::UInt32)
                                              : requested;
}
namespace rhi
{
class ComputeBuffer;
}

/**
 * @brief Vertex structure for mesh rendering.
 *
 * Contains all vertex attributes needed for PBR rendering:
 * - Position: 3D world-space position
 * - Normal: Surface normal for lighting calculations
 * - Tangent: Tangent vector for normal mapping (w = handedness)
 * - Color: Vertex color (can be used for tinting or debugging)
 * - TexCoord: Primary UV coordinates
 * - TexCoord1: Secondary/lightmap UV coordinates
 */
struct Vertex
{
    glm::vec3 pos{0.0f};                       ///< Position in local space
    glm::vec3 normal{0.0f, 1.0f, 0.0f};        ///< Missing source normals deterministically face +Y
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f}; ///< Missing tangent direction + handedness
    glm::vec3 color{1.0f, 1.0f, 1.0f};         ///< Vertex color (default white)
    glm::vec2 texCoord{0.0f};                  ///< Missing UVs deterministically use the origin
    glm::vec2 texCoord1{0.0f};                 ///< Secondary/lightmap UV; missing channels use the origin
    glm::uvec4 boneIndices{0, 0, 0, 0};        ///< GPU skinning bone indices
    glm::vec4 boneWeights{0.0f};               ///< GPU skinning weights

    /// @brief Create a vertex with position, normal, and UV (common case)
    static Vertex Create(const glm::vec3 &position, const glm::vec3 &norm, const glm::vec2 &uv,
                         const glm::vec3 &col = glm::vec3(1.0f))
    {
        Vertex v;
        v.pos = position;
        v.normal = norm;
        v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f); // Default tangent
        v.color = col;
        v.texCoord = uv;
        return v;
    }

    /// @brief Create a vertex with all attributes
    static Vertex CreateFull(const glm::vec3 &position, const glm::vec3 &norm, const glm::vec4 &tan,
                             const glm::vec3 &col, const glm::vec2 &uv)
    {
        Vertex v;
        v.pos = position;
        v.normal = norm;
        v.tangent = tan;
        v.color = col;
        v.texCoord = uv;
        return v;
    }
};

struct GPUSkinInstanceData
{
    uint32_t boneOffset = 0;
    uint32_t boneCount = 0;
    uint32_t flags = 0;
    // Motion variants address the previous palette through the same buffer.
    // Non-motion passes alias this to boneOffset and upload no duplicate data.
    uint32_t previousBoneOffset = 0;
};

static_assert(sizeof(GPUSkinInstanceData) == 16, "GPU skin instance data must remain std430-compatible");
static_assert(offsetof(GPUSkinInstanceData, previousBoneOffset) == 12,
              "Previous skin palette offset must remain the fourth std430 word");

static constexpr uint32_t kGPUSkinFlagEnabled = 1u;

struct UniformBufferObject
{
    alignas(16) glm::mat4 viewProj;
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::mat4 previousViewProj;
    alignas(16) glm::mat4 inverseViewProj;
    // Per-view projection data. These values deliberately live beside the
    // camera matrices instead of EngineGlobals: Scene and Game views can be
    // rendered in the same frame with different clipping planes.
    // x = near, y = far, z = 1 / far, w = near / far
    alignas(16) glm::vec4 projectionParams{0.01f, 5000.0f, 0.0002f, 0.000002f};
    // Reversed-Z linearization from depth::LinearizationParams. Perspective
    // eye depth is 1 / (z * deviceDepth + w); the shared policy owns the formula.
    alignas(16) glm::vec4 zBufferParams{1.0f, 0.0f, 0.0f, 0.0f};
};

/**
 * @brief DrawCall - Unity-style draw call information
 *
 * Represents a single draw call with its own material, transform,
 * and per-object mesh buffer references.
 *
 * Each DrawCall keeps its material alive while carrying non-owning pointers
 * to the object's vertex/index data. The
 * renderer creates persistent
 * per-object GPU buffers, eliminating the per-frame combined-buffer copy.
 */
struct DrawCall
{
    uint32_t indexStart = 0;               // Offset into index buffer
    uint32_t indexCount = 0;               // Number of indices to draw
    int32_t vertexStart = 0;               // Base vertex offset (for submesh rendering)
    glm::mat4 worldMatrix{1.0f};           // Object's world transform matrix
    RenderPoseBinding devicePose;          // Optional immutable GPU model/bounds value
    std::shared_ptr<InxMaterial> material; // Owns the material for the lifetime of cached/render-thread draw calls
    // Immutable per-renderer values layered over material defaults. This is
    // parameter state only; shader and fixed-function pipeline state remain
    // owned by the material.
    std::shared_ptr<const RendererParameterBlock> parameterBlock;
    uint32_t materialSlot = 0;
    uint64_t objectId = 0;        // Compatibility key for buffer lookup and picking
    uint64_t pickingObjectId = 0; // Optional scene owner exposed by picking passes
    uint32_t layerMask = 1u;      // Owning GameObject layer bit for per-light culling masks
    uint32_t surfaceId = 0;       // Surface slot in this render world's publication; zero is background
    RenderDrawIdentity identity;  // Stable source identity across scene/component lifetimes
    bool frustumVisible = true;   // Whether object passed main-camera frustum culling
    bool castsShadows = true;     // Whether the source renderer participates in shadow passes
    bool receivesShadows = true;  // Per-renderer light visibility, independent of the shared material
    bool isStatic = false;        // Standard GameObject static contract; skinned renderers remain dynamic
    bool isLineGeometry = false;  // Camera-facing LineRenderer ribbon stream using LINE_VERTEX_MARKER
    AABB worldBounds;             // World-space bounding box for shadow cascade culling

    // Per-object mesh data pointers
    // Non-owning references to MeshRenderer's persistent vertex/index data.
    // Used by the renderer to create/update per-object GPU buffers.
    const std::vector<Vertex> *meshVertices = nullptr;
    const std::vector<uint32_t> *meshIndices = nullptr;
    MeshIndexFormat meshIndexFormat = MeshIndexFormat::Auto;
    // Keeps the storage behind meshVertices/meshIndices alive for immutable
    // RenderWorld snapshots. Asset meshes retain their asset generation;
    // inline meshes retain an extraction-owned snapshot.
    std::shared_ptr<const void> meshDataOwner;
    // Optional resident vertex stream. Its bytes use the canonical Vertex
    // layout, so compute and graphics consume one allocation without a
    // GPU->CPU->GPU publication loop. Indices remain owned by the source mesh.
    std::shared_ptr<rhi::ComputeBuffer> meshVertexBuffer;
    std::string meshAssetGuid;
    uint64_t meshRuntimeVersion = 0;
    bool meshUsesDetachedStorage = false; // Explicit draws share immutable geometry independently of draw identity.
    MeshGeometryView meshGeometryView = MeshGeometryView::MergedModelSpace;

    // Immutable palette for this draw. A binding change starts new motion history.
    std::shared_ptr<const std::vector<glm::mat4>> skinBoneMatrices;
    uint64_t skinContinuity = 0;

    // When true, forces GPU buffer re-upload even if vertex/index count hasn't
    // changed (e.g. vertex colour change for gizmo highlight).
    bool forceBufferUpdate = false;

    // Transparent particles preserve their sorted instance order while sharing
    // one mesh/material draw. Ordinary transparent draw calls remain unbatched.
    bool allowTransparentInstancing = false;
};

/**
 * @brief Result of building draw calls from renderables.
 *
 * Contains the combined vertex/index buffer and per-object draw call info
 * ready to upload to the GPU.
 */
struct DrawCallResult
{
    std::vector<DrawCall> drawCalls;
    std::vector<Vertex> combinedVertices;
    std::vector<uint32_t> combinedIndices;

    /// @brief Append another DrawCallResult (e.g. gizmo data) to this one
    void Append(const DrawCallResult &other)
    {
        if (other.drawCalls.empty())
            return;

        uint32_t indexOffset = static_cast<uint32_t>(combinedIndices.size());
        uint32_t vertexOffset = static_cast<uint32_t>(combinedVertices.size());

        combinedVertices.reserve(combinedVertices.size() + other.combinedVertices.size());
        combinedVertices.insert(combinedVertices.end(), other.combinedVertices.begin(), other.combinedVertices.end());

        combinedIndices.reserve(combinedIndices.size() + other.combinedIndices.size());
        for (uint32_t idx : other.combinedIndices) {
            combinedIndices.push_back(vertexOffset + idx);
        }

        drawCalls.reserve(drawCalls.size() + other.drawCalls.size());
        for (const auto &dc : other.drawCalls) {
            DrawCall newDc = dc;
            newDc.indexStart = indexOffset + dc.indexStart;
            drawCalls.push_back(newDc);
        }
    }
};
} // namespace infernux
