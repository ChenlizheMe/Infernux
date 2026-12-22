#pragma once

#include "RenderPoseBuffer.h"
#include "rhi/RhiCommand.h"

#include <array>
#include <glm/vec4.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace infernux
{

class Frustum;
struct DrawCall;
class InxMaterial;
struct RendererParameterBlock;
class RenderInstanceHistory;
struct ShaderTargetCode;
enum class MeshIndexFormat : uint32_t;

[[nodiscard]] bool IsSceneMeshVisibilityMaterial(const InxMaterial &material) noexcept;

[[nodiscard]] constexpr uint64_t SceneMeshBufferKey(rhi::BufferHandle handle) noexcept
{
    return uint64_t(handle.generation) << 32u | handle.index;
}
namespace rhi
{
class ComputeBuffer;
class Device;
struct DeviceCaps;
} // namespace rhi

struct alignas(16) SceneVisibilityCandidate
{
    glm::vec4 minimum{};
    glm::vec4 maximum{};
    uint32_t instance = 0;
    uint32_t layers = 0;
    uint32_t boundsKind = 0;
    uint32_t boundsIndex = 0;
};
static_assert(sizeof(SceneVisibilityCandidate) == 48);

struct SceneVisibilityBatch
{
    uint32_t instanceCount;
    uint32_t indexCount;
    uint32_t firstIndex;
    int32_t baseVertex;
};

struct alignas(16) SceneMeshInstanceSeed
{
    std::array<glm::vec4, 3> model;
    std::array<glm::vec4, 3> previous;
    glm::uvec4 object;
    glm::uvec4 pose;
};
static_assert(sizeof(SceneMeshInstanceSeed) == 128);

[[nodiscard]] SceneMeshInstanceSeed MakeSceneMeshInstanceSeed(const DrawCall &draw,
                                                              const RenderInstanceHistory *history);
[[nodiscard]] SceneMeshInstanceSeed MakeSceneMeshInstanceSeedFromPrevious(const DrawCall &draw,
                                                                          const void *resolvedPreviousPose);

struct SceneMeshBatchKey
{
    const InxMaterial *material;
    const RendererParameterBlock *parameters;
    RenderPoseAllocations pose;
    uint64_t vertices;
    uint64_t indices;
    MeshIndexFormat indexFormat;
    uint32_t indexCount;
    uint32_t firstIndex;
    int32_t baseVertex;

    [[nodiscard]] bool operator==(const SceneMeshBatchKey &other) const noexcept;
};

/// Builds batches in draw order, retaining a stable source instance ordinal
/// for each candidate. A direct draw is a boundary between adjacent batches.
struct SceneMeshVisibilityPlan
{
    struct BatchLocation
    {
        uint32_t batch;
        bool head;
    };

    void Clear() noexcept;
    void BreakBatch() noexcept;
    [[nodiscard]] BatchLocation Add(const DrawCall &draw, uint32_t instance, const SceneMeshBatchKey &key);
    [[nodiscard]] bool FitsDevice(const rhi::DeviceCaps &caps) const noexcept;

    std::vector<SceneVisibilityCandidate> candidates;
    std::vector<SceneVisibilityBatch> batches;
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> batchBounds;

  private:
    std::optional<SceneMeshBatchKey> m_previous;
};

enum class SceneVisibilityStage : uint8_t
{
    Classify,
    PrepareDraws,
    Scatter,
    InitializeInstances = 4,
};

namespace visibility
{
enum Buffer : uint32_t
{
    View,
    Candidates,
    Batches,
    Tiles,
    Ranks,
    TileVisibility,
    Visible,
    IndirectArguments,
    PoseRanges,
    PoseBounds,
    InstanceSeeds,
    InstanceModels,
    InstanceSkins,
    InstanceAux,
    BufferCount,
};

struct GraphStage
{
    SceneVisibilityStage stage;
    const char *name;
    uint32_t reads;
    uint32_t writes;

    template <typename Visit> void VisitBuffers(const Visit &visit) const
    {
        for (uint32_t index = 0; index < BufferCount; ++index) {
            const auto bit = 1u << index;
            if ((reads | writes) & bit)
                visit(static_cast<Buffer>(index), bool(reads & bit), bool(writes & bit));
        }
    }
};

[[nodiscard]] constexpr uint32_t BufferBit(Buffer buffer) noexcept
{
    return 1u << buffer;
}

inline constexpr uint32_t InstanceStreams =
    BufferBit(InstanceModels) | BufferBit(InstanceSkins) | BufferBit(InstanceAux);
inline constexpr uint32_t DrawInputs = InstanceStreams | BufferBit(Visible) | BufferBit(IndirectArguments);
inline constexpr std::array GraphStages{
    GraphStage{SceneVisibilityStage::InitializeInstances, "MeshVisibility/InitializeInstances",
               BufferBit(View) | BufferBit(InstanceSeeds), InstanceStreams},
    GraphStage{SceneVisibilityStage::Classify, "MeshVisibility/Classify",
               BufferBit(View) | BufferBit(Candidates) | BufferBit(Tiles) | BufferBit(PoseRanges) |
                   BufferBit(PoseBounds),
               BufferBit(Ranks) | BufferBit(TileVisibility)},
    GraphStage{SceneVisibilityStage::PrepareDraws, "MeshVisibility/PrepareDraws",
               BufferBit(View) | BufferBit(Batches) | BufferBit(TileVisibility),
               BufferBit(TileVisibility) | BufferBit(IndirectArguments)},
    GraphStage{SceneVisibilityStage::Scatter, "MeshVisibility/Scatter",
               BufferBit(View) | BufferBit(Candidates) | BufferBit(Tiles) | BufferBit(Ranks) |
                   BufferBit(TileVisibility),
               BufferBit(Visible)},
};

[[nodiscard]] constexpr bool IsHostInput(Buffer buffer) noexcept
{
    return buffer < Ranks || buffer == PoseRanges || buffer == InstanceSeeds;
}
} // namespace visibility

/// Owns the visibility pipelines once per device. View callers supply a separate
/// frame slot for each view and for each set of inputs still in flight.
class SceneMeshVisibilityProgram final
{
  public:
    SceneMeshVisibilityProgram(rhi::Device &device, const ShaderTargetCode &code);
    ~SceneMeshVisibilityProgram();

    SceneMeshVisibilityProgram(const SceneMeshVisibilityProgram &) = delete;
    SceneMeshVisibilityProgram &operator=(const SceneMeshVisibilityProgram &) = delete;
    [[nodiscard]] bool TryPublish();

  private:
    friend class SceneMeshVisibilityFrame;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

struct SceneVisibilityPoseOffsets
{
    bool enabled = false;
    bool validHistory = false;
    uint32_t firstModel = 0;
    uint32_t previousFirstModel = 0;
    uint32_t firstBounds = 0;
};

/// One view prepares its fenced slots serially. Only the allocation sizes are
/// shared so that rotating slots can rebind the same compiled graph imports.
struct SceneMeshVisibilityCapacity
{
    std::array<uint64_t, visibility::BufferCount> bytes{};
    uint64_t revision = 0;
};

/// Per-view storage. The live subset of each batch's range is written on GPU;
/// the shader consumes it as a four-byte instance-rate vertex input.
class SceneMeshVisibilityFrame final
{
  public:
    static constexpr uint32_t ArgumentStride = 20;

    explicit SceneMeshVisibilityFrame(std::shared_ptr<const SceneMeshVisibilityProgram> program,
                                      std::shared_ptr<SceneMeshVisibilityCapacity> capacity = {});
    ~SceneMeshVisibilityFrame();

    SceneMeshVisibilityFrame(const SceneMeshVisibilityFrame &) = delete;
    SceneMeshVisibilityFrame &operator=(const SceneMeshVisibilityFrame &) = delete;

    /// A nonzero revision identifies immutable inputs for this frame object.
    /// Reusing it only updates the view; zero always rebuilds and uploads.
    void Prepare(const std::vector<SceneVisibilityCandidate> &candidates,
                 const std::vector<SceneVisibilityBatch> &batches, const Frustum &frustum, uint32_t layerMask,
                 uint32_t planeMask, const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &batchBounds = {},
                 const std::vector<SceneMeshInstanceSeed> &seeds = {}, uint64_t inputRevision = 0,
                 SceneVisibilityPoseOffsets poseOffsets = {}, uint64_t topologyRevision = 0);
    [[nodiscard]] rhi::BufferHandle GetBuffer(visibility::Buffer slot) const noexcept;
    [[nodiscard]] uint64_t GetBufferSize(visibility::Buffer slot) const noexcept;
    [[nodiscard]] uint64_t UploadBytes() const noexcept;
    [[nodiscard]] const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &PoseInputs() const noexcept;
    [[nodiscard]] bool HasWork(SceneVisibilityStage stage) const noexcept;
    void Record(SceneVisibilityStage stage, const rhi::ComputeCommandEncoder &encoder) const;
    void DrawIndexed(uint32_t batch, const rhi::GraphicsCommandEncoder &encoder) const;

    [[nodiscard]] rhi::BufferHandle VisibleInstances() const noexcept;
    [[nodiscard]] uint64_t VisibleByteOffset(uint32_t batch) const noexcept;
    [[nodiscard]] rhi::BufferHandle Arguments() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux
