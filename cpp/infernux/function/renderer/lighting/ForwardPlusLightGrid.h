#pragma once

#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/shader/ShaderProgramCode.h>
#include <glm/mat4x4.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace infernux::lighting
{

struct ForwardPlusGridPipeline;

struct ForwardPlusGraphBuffer
{
    const char *name;
    rhi::Access initialAccess;
    rhi::PipelineStage initialStages;
    rhi::Access computeAccess;
    bool writes;
    bool rasterReads;
};

inline constexpr std::array<ForwardPlusGraphBuffer, 4> ForwardPlusGraphBuffers{{
    {"CanonicalLights", rhi::Access::HostWrite, rhi::PipelineStage::Host, rhi::Access::ShaderRead, false, true},
    {"TileHeaders", rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader, rhi::Access::ShaderWrite, true, true},
    {"TileLightMasks", rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader, rhi::Access::ShaderWrite, true,
     true},
    {"Constants", rhi::Access::HostWrite, rhi::PipelineStage::Host, rhi::Access::UniformRead, false, false},
}};

struct ForwardPlusGridConfig
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tileCountX = 0;
    uint32_t tileCountY = 0;
    uint32_t tileCount = 0;
    uint32_t localLightCount = 0;
    uint32_t maskWordStride = 0;
    uint32_t domainMask = 0;
    uint64_t headerBytes = 0;
    uint64_t maskBytes = 0;

    [[nodiscard]] bool IsValid() const noexcept;
};

[[nodiscard]] ForwardPlusGridConfig BuildForwardPlusGridConfig(uint32_t width, uint32_t height,
                                                               uint32_t localLightCount, uint32_t domainMask);

struct alignas(16) ForwardPlusGridConstants
{
    float viewProjection[16]{};
    float viewportAndProjectionScale[4]{};
    uint32_t gridAndLights[4]{};
    uint32_t domainAndMaskWords[4]{};
};

static_assert(sizeof(ForwardPlusGridConstants) == 112);

[[nodiscard]] ForwardPlusGridConstants MakeForwardPlusGridConstants(const glm::mat4 &projection,
                                                                    const glm::mat4 &viewProjection);

struct ForwardPlusGridFrame
{
    rhi::BufferHandle headers;
    rhi::BufferHandle lightMasks;
    rhi::BindGroupHandle bindGroup;
    rhi::BindGroupHandle consumerBindGroup;
    rhi::BufferHandle canonicalLights;
    rhi::BufferHandle constants;
    std::vector<char> constantBytes;
    ForwardPlusGridConfig config{};
    uint64_t headerCapacityBytes = 0;
    uint64_t maskCapacityBytes = 0;
};

struct ForwardPlusRetiredResources
{
    rhi::BindGroupHandle bindGroup;
    rhi::BindGroupHandle consumerBindGroup;
    rhi::BufferHandle headers;
    rhi::BufferHandle lightMasks;
};

/// Per-view, frame-isolated tiled light-list builder. It owns no scene state;
/// callers provide the current canonical LightData buffer and camera matrices.
class ForwardPlusLightGrid
{
  public:
    static constexpr uint32_t TileSize = 16;

    ForwardPlusLightGrid() = default;
    ~ForwardPlusLightGrid();

    ForwardPlusLightGrid(const ForwardPlusLightGrid &) = delete;
    ForwardPlusLightGrid &operator=(const ForwardPlusLightGrid &) = delete;

    [[nodiscard]] static std::shared_ptr<ForwardPlusGridPipeline> CreateProgram(rhi::Device &device,
                                                                                const ShaderTargetCode &program);
    [[nodiscard]] static bool TryPublishProgram(ForwardPlusGridPipeline &program);
    [[nodiscard]] bool Initialize(std::shared_ptr<const ForwardPlusGridPipeline> program, uint32_t framesInFlight);
    void Shutdown() noexcept;

    /// The caller must wait for the selected frame slot before preparing it.
    [[nodiscard]] bool PrepareFrame(uint32_t frameIndex, uint32_t width, uint32_t height, uint32_t localLightCount,
                                    uint32_t domainMask, rhi::BufferHandle canonicalLights);
    void Record(uint32_t frameIndex, const rhi::ComputeCommandEncoder &encoder,
                const ForwardPlusGridConstants &constants);

    [[nodiscard]] bool IsValid() const noexcept;
    [[nodiscard]] uint32_t FrameCount() const noexcept;
    [[nodiscard]] const ForwardPlusGridFrame &Frame(uint32_t frameIndex) const;
    [[nodiscard]] std::array<rhi::BufferBinding, ForwardPlusGraphBuffers.size()>
    GraphBindings(uint32_t frameIndex, uint64_t canonicalLightBytes) const;
    [[nodiscard]] rhi::BindingLayoutHandle ConsumerLayout() const noexcept;
    [[nodiscard]] std::vector<ForwardPlusRetiredResources> TakeRetiredResources();

  private:
    [[nodiscard]] bool RebuildBindGroup(ForwardPlusGridFrame &frame, rhi::BufferHandle canonicalLights);

    rhi::Device *m_device = nullptr;
    std::shared_ptr<const ForwardPlusGridPipeline> m_program;
    std::vector<ForwardPlusGridFrame> m_frames;
    std::vector<ForwardPlusRetiredResources> m_retired;
};

struct ForwardPlusGraphWork
{
    ForwardPlusLightGrid *grid = nullptr;
    uint32_t frameIndex = 0;
    ForwardPlusGridConstants constants;
};

} // namespace infernux::lighting
