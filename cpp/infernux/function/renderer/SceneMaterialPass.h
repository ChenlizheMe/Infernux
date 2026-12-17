#pragma once

#include "MaterialPassPipeline.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiPipelinePreparation.h"
#include "shader/DeviceShaderProgram.h"
#include "shader/MaterialUniformLayout.h"

#include <functional>

namespace infernux
{

/// Device objects shared by scene draws using the same shader and pass state.
class SceneMaterialPipeline final
{
  public:
    SceneMaterialPipeline(rhi::Device &device, std::shared_ptr<const ShaderProgramArtifact> artifact,
                          const RenderState &state, const MaterialPassPipelineDescriptor &pass, bool visibleInstances);
    ~SceneMaterialPipeline();
    SceneMaterialPipeline(const SceneMaterialPipeline &) = delete;
    SceneMaterialPipeline &operator=(const SceneMaterialPipeline &) = delete;

    [[nodiscard]] const DeviceShaderProgram &Program() const
    {
        return *m_program;
    }
    [[nodiscard]] rhi::GraphicsPipelineHandle Handle() const
    {
        return m_handle;
    }
    [[nodiscard]] bool TryPublish();

  private:
    rhi::Device &m_device;
    std::shared_ptr<const ShaderProgramArtifact> m_artifact;
    std::unique_ptr<DeviceShaderProgram> m_program;
    rhi::GraphicsPipelineHandle m_handle;
    rhi::GraphicsPipelinePreparation m_preparation;
    void Publish(rhi::GraphicsPipelineHandle handle);
};

/// Accepted resource values and bindings for one material/pass on a device.
class SceneMaterialPass final
{
  public:
    using ResolveResource = std::function<bool(const ShaderResourceLayout &, rhi::BindGroupDesc &)>;

    SceneMaterialPass(rhi::Device &device, std::shared_ptr<SceneMaterialPipeline> pipeline);
    ~SceneMaterialPass();
    SceneMaterialPass(const SceneMaterialPass &) = delete;
    SceneMaterialPass &operator=(const SceneMaterialPass &) = delete;

    /// Values change without compiling shaders or creating pipelines. Binding
    /// groups change only when their actual resource allocations change.
    bool Prepare(std::shared_ptr<const InxMaterial> material, std::shared_ptr<const RendererParameterBlock> parameters,
                 const ResolveResource &resolve, uint32_t view = 0);
    [[nodiscard]] bool TryPublishPipeline()
    {
        return m_pipeline->TryPublish();
    }
    [[nodiscard]] rhi::GraphicsPipelineHandle PipelineHandle() const noexcept
    {
        return m_pipeline->Handle();
    }
    void BindGroups(const rhi::GraphicsCommandEncoder &encoder, uint32_t view = 0) const;
    void Bind(const rhi::GraphicsCommandEncoder &encoder, uint32_t view = 0) const;

  private:
    rhi::Device &m_device;
    std::shared_ptr<SceneMaterialPipeline> m_pipeline;
    struct Uniform
    {
        ShaderResourceLayout resource;
        MaterialUniformLayout layout;
        rhi::BufferHandle buffer;
        std::vector<std::byte> bytes;
    };
    struct Group
    {
        rhi::BindGroupDesc description;
        rhi::BindGroupHandle handle;
    };
    std::vector<Uniform> m_uniforms;
    std::vector<std::vector<Group>> m_views;
    uint64_t m_valueVersion = UINT64_MAX;
    std::shared_ptr<const InxMaterial> m_values;
    std::shared_ptr<const RendererParameterBlock> m_parameters;
};

} // namespace infernux
