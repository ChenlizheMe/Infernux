#pragma once

#include <function/renderer/rhi/RenderCoreApi.h>
#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDescriptors.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/rhi/RhiPipelinePreparation.h>
#include <function/renderer/shader/ShaderParameterValue.h>
#include <function/renderer/shader/ShaderProgramCode.h>
#include <function/renderer/shader/ShaderValueCopy.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernux
{

class FullscreenPipelineCache;
class DeviceShaderProgram;
namespace rhi
{
class RendererBackendHost;
}

struct FullscreenProgramSchema
{
    struct Input
    {
        std::string kind;
        std::string element;
    };
    struct Parameter
    {
        std::string name;
        ShaderParameterKind kind;
        std::vector<double> components;
    };
    std::vector<std::string> inputNames;
    std::vector<Input> inputs;
    std::vector<Parameter> parameters;
};

struct FullscreenProgram
{
    std::string assetGuid;
    std::string shaderId;
    std::shared_ptr<const ShaderTargetCode> code;
    bool coversEverySample = false;

    // Graph lowering, history validation and pipeline creation all consume
    // the same immutable reflection for this program revision.
    INFERNUX_RENDER_CORE_API void SetSchema(const std::string &text);
    [[nodiscard]] INFERNUX_RENDER_CORE_API const FullscreenProgramSchema &Schema() const;

    [[nodiscard]] bool UsesViewBinding(uint32_t binding) const noexcept
    {
        const std::array<uint32_t, 2> key{1, binding};
        for (const auto &entry : code->entries)
            if (std::find(entry.bindings.begin(), entry.bindings.end(), key) != entry.bindings.end())
                return true;
        return false;
    }

  private:
    std::shared_ptr<const FullscreenProgramSchema> m_schema;
};

/// Logical overrides and their target copy plans, prepared with the graph.
/// Each frame only copies bytes; it does not look up fields or convert types.
struct FullscreenParameters
{
    struct History
    {
        uint32_t input;
        uint32_t offset;
    };
    struct Buffer
    {
        uint32_t input;
        uint32_t offset;
        uint32_t count;
        rhi::ComputeBufferDesc element;
    };

    std::vector<char> defaults;
    std::vector<ShaderValueCopy> copies;
    std::vector<ShaderParameterValue> values;
    std::vector<History> histories;
    std::vector<Buffer> buffers;
};

// Indexed by the engine's set-1 binding, independently of a program's active subset.
inline constexpr uint32_t kEnvironmentPanoramaViewBinding = 9;
struct FullscreenViewBindings
{
    std::array<rhi::BufferBinding, 8> buffers;
    std::array<rhi::TextureBinding, kEnvironmentPanoramaViewBinding + 1> textures;
};

// Borrowed view resources. Their owner stages and retires the allocations;
// each fullscreen program binds only the resources its selected entries use.
struct FullscreenViewResources
{
    rhi::BufferBinding globals;
    const FullscreenViewBindings *perView = nullptr;
    rhi::BufferBinding canonicalLights;
    rhi::BufferBinding worldSurfaces;
};

class FullscreenRendererHost
{
  public:
    virtual ~FullscreenRendererHost() = default;

    [[nodiscard]] virtual rhi::Device &GetRhiDevice() noexcept = 0;
    [[nodiscard]] virtual uint32_t GetFrameCount() const noexcept = 0;
    [[nodiscard]] virtual uint32_t GetCurrentFrame() const noexcept = 0;

    [[nodiscard]] virtual std::shared_ptr<const FullscreenProgram> AcquireProgram(const std::string &name) = 0;
    virtual void ReportInfo(const std::string &message)
    {
        (void)message;
    }
};

struct FullscreenPipelineKey
{
    std::string shaderName;
    rhi::RenderTargetLayoutHandle renderTargetLayout;
    rhi::SampleCount samples = rhi::SampleCount::One;
    uint32_t colorCount = 1;
    std::array<rhi::PixelFormat, rhi::GraphicsPipelineDesc::MaxColorTargets> colorFormats{rhi::PixelFormat::RGBA8UNorm};
    rhi::PixelFormat depthFormat = rhi::PixelFormat::Undefined;
    rhi::DepthState depth;
    bool alphaBlend = false;
    uint8_t colorWriteMask = 0x0f;
    bool useDynamicRendering = false;
    std::shared_ptr<const FullscreenProgram> program;

    INFERNUX_RENDER_CORE_API bool operator==(const FullscreenPipelineKey &other) const noexcept;
};

/// Resolve the authored state and attachments before creating the device pipeline.
[[nodiscard]] INFERNUX_RENDER_CORE_API rhi::GraphicsPipelineDesc
DescribeFullscreenPipeline(const FullscreenPipelineKey &key);

/// Validate the compiled output locations against the declared attachments before creating a PSO.
INFERNUX_RENDER_CORE_API void ValidateFullscreenColorOutputs(const FullscreenProgram &program,
                                                             const rhi::PixelFormat *formats, uint32_t count);
// Render-target cost, including component alignment, is distinct from texture storage size.
INFERNUX_RENDER_CORE_API uint32_t FullscreenColorBytes(const rhi::PixelFormat *formats, uint32_t count);

struct FullscreenPipelineKeyHash
{
    INFERNUX_RENDER_CORE_API size_t operator()(const FullscreenPipelineKey &key) const noexcept;
};

struct FullscreenPipelineEntry
{
    static constexpr int32_t Parameters = -1;
    static constexpr int32_t Globals = -2;

    rhi::GraphicsPipelineHandle pipeline;
    std::shared_ptr<DeviceShaderProgram> program;
    std::vector<std::string> inputNames;
    std::vector<uint32_t> resourceIndices;
    std::vector<int32_t> resourceInputs;
    std::vector<uint32_t> viewBufferBindings;
    std::vector<uint32_t> viewTextureBindings;
};

class FullscreenPipeline
{
  public:
    explicit FullscreenPipeline(rhi::Device &device, std::string shaderName);
    INFERNUX_RENDER_CORE_API ~FullscreenPipeline();

    INFERNUX_RENDER_CORE_API void WaitUntilReady() const;
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool TryPublish();
    [[nodiscard]] const FullscreenPipelineEntry &Entry() const noexcept
    {
        return m_entry;
    }

  private:
    friend class FullscreenPipelineCache;

    void Publish(rhi::GraphicsPipelineHandle pipeline);
    rhi::Device &m_device;
    std::string m_shaderName;
    FullscreenPipelineEntry m_entry;
    rhi::GraphicsPipelinePreparation m_preparation;
};

struct FullscreenResourceInput
{
    rhi::TextureViewHandle view;
    rhi::PixelFormat format = rhi::PixelFormat::Undefined;
    bool depthRead = false;
    bool historyValid = false;
    rhi::BufferHandle buffer;
    uint64_t byteOffset = 0;
    uint64_t byteSize = 0;
    uint32_t dataByteOffset = 0;
    rhi::SamplerHandle sampler;
};

/// Immutable pipelines shared by views of one device and one host binding ABI.
/// Scene teardown releases its bind groups, while this bounded cache survives
/// to reuse the same compiled programs in the next scene. Eviction uses the
/// device's normal submission-based retirement.
class FullscreenPipelineCache
{
  public:
    INFERNUX_RENDER_CORE_API explicit FullscreenPipelineCache(std::shared_ptr<FullscreenRendererHost> host,
                                                              size_t capacity = 64);
    INFERNUX_RENDER_CORE_API ~FullscreenPipelineCache();
    FullscreenPipelineCache(const FullscreenPipelineCache &) = delete;
    FullscreenPipelineCache &operator=(const FullscreenPipelineCache &) = delete;

    INFERNUX_RENDER_CORE_API const FullscreenPipelineEntry &EnsurePipeline(const FullscreenPipelineKey &key);
    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<FullscreenPipeline>
    PreparePipeline(const FullscreenPipelineKey &key);
    INFERNUX_RENDER_CORE_API void InvalidateShader(const std::string &shaderName);

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<const FullscreenProgram>
    AcquireProgram(const std::string &name) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API bool HasShader(const std::string &name, rhi::ShaderStage stage) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API rhi::Device &GetDevice() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

class FullscreenRenderer
{
  public:
    INFERNUX_RENDER_CORE_API FullscreenRenderer();
    INFERNUX_RENDER_CORE_API ~FullscreenRenderer();

    FullscreenRenderer(const FullscreenRenderer &) = delete;
    FullscreenRenderer &operator=(const FullscreenRenderer &) = delete;

    INFERNUX_RENDER_CORE_API void Initialize(std::shared_ptr<FullscreenRendererHost> host,
                                             std::shared_ptr<FullscreenPipelineCache> pipelines = {});
    void Initialize(rhi::RendererBackendHost *backend);
    INFERNUX_RENDER_CORE_API void Destroy();
    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<FullscreenPipeline>
    PreparePipeline(const FullscreenPipelineKey &key);

    INFERNUX_RENDER_CORE_API const FullscreenPipelineEntry &EnsurePipeline(const FullscreenPipelineKey &key);
    /// Retire every cached pipeline compiled from @p shaderName. The next
    /// record resolves the newly published module and builds a fresh pipeline.
    INFERNUX_RENDER_CORE_API void InvalidateShader(const std::string &shaderName);

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<const FullscreenProgram>
    AcquireProgram(const std::string &name) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API static FullscreenParameters
    PrepareParameters(const FullscreenProgram &program,
                      const std::vector<std::pair<std::string, ShaderParameterValue>> &parameters);

    INFERNUX_RENDER_CORE_API void
    DrawProgram(rhi::GraphicsCommandEncoder &encoder, const FullscreenPipelineEntry &entry,
                const FullscreenResourceInput *inputs, const FullscreenParameters &parameters,
                const ShaderParameterValue *values = nullptr, const FullscreenViewResources &view = {});

    INFERNUX_RENDER_CORE_API void ResetPool();

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux
