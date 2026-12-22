#pragma once

#include "rhi/RenderCoreApi.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace infernux
{

struct SceneHiZProgram;
struct ShaderTargetCode;
class GpuRetirementQueue;

/// Conservative reversed-Z min-depth mip pyramid stored in a self-describing
/// linear storage buffer so compute culling passes can query any screen region
/// in four buffer loads without multi-mip storage texture views.
class SceneHiZPyramid
{
  public:
    static constexpr uint32_t MaxLevels = 13;
    static constexpr uint32_t HeaderWords = 72;

    SceneHiZPyramid() = default;
    INFERNUX_RENDER_CORE_API ~SceneHiZPyramid();

    SceneHiZPyramid(const SceneHiZPyramid &) = delete;
    SceneHiZPyramid &operator=(const SceneHiZPyramid &) = delete;

    [[nodiscard]] INFERNUX_RENDER_CORE_API static uint32_t ComputeLevelCount(uint32_t width, uint32_t height) noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API static uint64_t ComputeBufferByteSize(uint32_t width,
                                                                                 uint32_t height) noexcept;

    [[nodiscard]] INFERNUX_RENDER_CORE_API static std::shared_ptr<SceneHiZProgram>
    CreateProgram(rhi::Device &device, const ShaderTargetCode &code);
    [[nodiscard]] INFERNUX_RENDER_CORE_API static bool TryPublishProgram(SceneHiZProgram &program);

    INFERNUX_RENDER_CORE_API void Initialize(std::shared_ptr<const SceneHiZProgram> program);
    INFERNUX_RENDER_CORE_API void Destroy() noexcept;

    [[nodiscard]] INFERNUX_RENDER_CORE_API bool IsValid() const noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool EnsureBuffer(rhi::Device &device, GpuRetirementQueue &retirement,
                                                             uint32_t width, uint32_t height);
    [[nodiscard]] rhi::BufferHandle Buffer() const noexcept
    {
        return m_buffer;
    }
    [[nodiscard]] uint64_t BufferByteSize() const noexcept
    {
        return m_bufferByteSize;
    }
    [[nodiscard]] uint32_t LevelCount() const noexcept
    {
        return m_levelCount;
    }

    INFERNUX_RENDER_CORE_API void RecordBase(const rhi::ComputeCommandEncoder &encoder,
                                             rhi::TextureViewHandle sourceDepth, uint32_t width, uint32_t height,
                                             const std::array<float, 16> &viewProjection);
    INFERNUX_RENDER_CORE_API void RecordTail(const rhi::ComputeCommandEncoder &encoder,
                                             rhi::TextureViewHandle sourceDepth, uint32_t width, uint32_t height,
                                             const std::array<float, 16> &viewProjection);

    INFERNUX_RENDER_CORE_API void RetireBindings(GpuRetirementQueue &queue);

  private:
    struct BindingEntry
    {
        rhi::TextureViewHandle sourceDepth;
        rhi::BufferHandle buffer;
        rhi::BindGroupHandle group;
    };

    [[nodiscard]] rhi::BindGroupHandle ResolveBindGroup(rhi::TextureViewHandle sourceDepth);

    rhi::Device *m_device = nullptr;
    rhi::Device *m_bufferDevice = nullptr;
    std::shared_ptr<const SceneHiZProgram> m_program;
    rhi::BufferHandle m_buffer{};
    uint64_t m_bufferByteSize = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_levelCount = 0;
    std::vector<BindingEntry> m_bindings;
};

class SceneHiZPyramidCache
{
  public:
    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<const SceneHiZProgram>
    TryAcquire(rhi::Device &device, ShaderTargetCode (*load)());

    void Reset() noexcept
    {
        m_program.reset();
    }

  private:
    std::shared_ptr<SceneHiZProgram> m_program;
};

} // namespace infernux
