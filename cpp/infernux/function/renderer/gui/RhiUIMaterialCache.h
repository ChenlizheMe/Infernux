#pragma once

#include "UIRasterPipeline.h"
#include "UIRenderTypes.h"
#include <core/types/ShaderProgramArtifact.h>
#include <function/renderer/EngineGlobals.h>
#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/rhi/RhiPipelinePreparation.h>
#include <function/renderer/rhi/RhiTexture.h>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{

struct RenderViewData;
struct MaterialTextureSampler;
struct ShaderStageSelection;

namespace rhi
{
class BufferResource;
} // namespace rhi

/// Backend-neutral UI shader material cache over `rhi::Device`. Uses dynamic
/// uniform root bindings (`rhi::RootConstantBinding`) and reflected Slang target
/// selection (`SpirV` or `Wgsl`) from the owning device's shader source language.
class RhiUIMaterialCache final
{
  public:
    struct Prepared;
    using Material = std::shared_ptr<Prepared>;

    struct BindingGroup
    {
        rhi::Device &device;
        rhi::BindGroupHandle handle;
        BindingGroup(rhi::Device &device, const rhi::BindGroupDesc &desc);
        ~BindingGroup();
        BindingGroup(const BindingGroup &) = delete;
        BindingGroup &operator=(const BindingGroup &) = delete;
    };

    using Group = std::shared_ptr<const BindingGroup>;
    using TextureResolver = std::function<std::shared_ptr<const rhi::TextureResource>(
        const std::string &, const MaterialTextureSampler *)>;

    RhiUIMaterialCache();
    ~RhiUIMaterialCache();

    RhiUIMaterialCache(const RhiUIMaterialCache &) = delete;
    RhiUIMaterialCache &operator=(const RhiUIMaterialCache &) = delete;

    void Initialize(rhi::Device &device, TextureResolver textures);
    void Prune(const std::unordered_set<std::string> &activeMaterials);
    void StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height);
    void StageCamera(const RenderViewData &camera);

    [[nodiscard]] Group CreateSampledGroup(const rhi::TextureGpuView &texture) const;
    [[nodiscard]] Material Capture(const UIShaderMaterialBinding &binding, bool world);
    [[nodiscard]] bool PreparePipeline(Prepared &prepared, bool alwaysOnTop,
                                       const MaterialPassPipelineDescriptor &target);

    void Bind(const rhi::GraphicsCommandEncoder &commands, Prepared &prepared, bool alwaysOnTop,
              rhi::BufferHandle constants, uint32_t rootOwner, uint32_t dynamicOffset,
              const MaterialPassPipelineDescriptor &target, rhi::BindGroupHandle texture);

  private:
    struct Program;
    Material Resolve(const UIShaderMaterialBinding &binding, bool world);
    [[nodiscard]] std::shared_ptr<Program> PrepareProgram(const std::vector<ShaderStageSelection> &stages, bool world);
    [[nodiscard]] rhi::BindGroupHandle RootGroup(Prepared &prepared, rhi::BufferHandle constants, uint32_t rootOwner);

    rhi::Device *m_device = nullptr;
    TextureResolver m_textures;
    EngineGlobalsUBO m_frameGlobals{};
    std::shared_ptr<rhi::BufferResource> m_cameraBuffer;
    std::shared_ptr<rhi::BufferResource> m_globalsBuffer;
    Group m_cameraGroup;
    Group m_globalsGroup;
    std::array<rhi::BindingLayoutHandle, 3> m_sharedLayouts{};
    std::array<Material, 2> m_defaults{};
    std::unordered_map<std::string, Material> m_prepared;
    std::unordered_map<ShaderProgramKey, std::weak_ptr<Program>, ShaderProgramKeyHash> m_programs;
};

} // namespace infernux
