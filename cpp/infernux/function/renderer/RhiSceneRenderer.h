#pragma once

#include "EngineGlobals.h"
#include "FullscreenRenderer.h"
#include "MaterialPassPipeline.h"
#include "ScriptableRenderContext.h"
#include "raytracing/RayLitMaterials.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDescriptors.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiPipelinePreparation.h"
#include "rhi/RhiRenderTexture.h"
#include "rhi/RhiUpload.h"
#include "shader/ShaderViewBindings.h"
#include <function/resources/InxMaterial/MaterialProperty.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernux
{

class Camera;
class RhiRenderGraph;
class SceneMeshVisibilityFrame;
struct GraphWorkViewBuffers;
struct RenderWorldPublication;

namespace lighting
{
struct ForwardPlusGraphWork;
}

/// Asset-streaming hooks injected by the platform host into `RhiSceneRenderer`.
struct RhiSceneTextureCallbacks
{
    enum class AssetStatus : uint8_t
    {
        Pending,
        Ready,
        Missing,
    };

    struct AssetLookup
    {
        AssetStatus status = AssetStatus::Missing;
        std::shared_ptr<const rhi::TextureResource> texture;
    };

    std::function<std::shared_ptr<rhi::TextureResource>(const rhi::TextureUploadRequest &)> uploadTexture;
    std::function<AssetLookup(const std::string &guid, const MaterialTextureSampler &sampler)> resolveAsset;
};

/// Backend-neutral RHI scene renderer shared across RHI adapters. Owns mesh
/// vertex/index residency, per-view camera/lighting/instance buffers, GPU
/// mesh visibility culling, Forward+ light grids, and `SceneMaterialPass` draws.
class RhiSceneRenderer final
{
  public:
    RhiSceneRenderer();
    ~RhiSceneRenderer();

    RhiSceneRenderer(const RhiSceneRenderer &) = delete;
    RhiSceneRenderer &operator=(const RhiSceneRenderer &) = delete;

    bool Initialize(rhi::Device &device, RhiSceneTextureCallbacks callbacks = {});
    void SetOutputSize(uint32_t width, uint32_t height);

    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> CreateRenderTexture(const rhi::RenderTextureDesc &description);
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> LoadRenderTexture(const std::string &guid);

    [[nodiscard]] std::shared_ptr<const rhi::TextureResource>
    ResolveSampledTexture(const std::string &guid, const MaterialTextureSampler *sampler = nullptr);
    [[nodiscard]] std::shared_ptr<const rhi::TextureResource> ResolveGraphTextureAsset(const std::string &guid);
    [[nodiscard]] std::optional<raytracing::RayLitTexture>
    ResolveRayLitTexture(const InxMaterial &material, const RendererParameterBlock *parameters, std::string_view name);

    void StageFrame(const EngineGlobalsUBO &frame);
    void ConfigureCamera(Camera &camera);
    [[nodiscard]] bool CaptureViews(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                    RenderPipelineCallback &pipeline, const FullscreenPipelineCache &programs);
    [[nodiscard]] std::vector<MaterialTextureRead>
    CollectMaterialTextureReads(const RenderViewPlan &plan, const RenderGraphDescription &graph) const;

    /// Prepare the selected draws before the view dependency schedule is built.
    [[nodiscard]] bool Prepare(const RenderViewPlan &plan, RhiRenderGraph &graph);
    /// Bind the view chosen by the schedule and prepare its accepted frame uniforms.
    void BeginRecording(const RenderViewPlan &plan, RhiRenderGraph &graph);
    void AcceptView();
    void ReleaseView(uint64_t cameraId);

    [[nodiscard]] bool HasPreviousViewSample() const noexcept;
    [[nodiscard]] std::shared_ptr<GraphEventViewSample> CaptureViewSample() const;

    [[nodiscard]] const SceneMeshVisibilityFrame *VisibilityWork() const noexcept;
    [[nodiscard]] lighting::ForwardPlusGraphWork ForwardPlusWork() const;
    void Record(const rhi::GraphicsCommandEncoder &commands, const GraphCommandDesc &command,
                const rhi::TextureResource *sunShadowMask);

    [[nodiscard]] const RenderViewData &View() const noexcept;
    [[nodiscard]] rhi::BindingLayoutHandle ViewLayout() const noexcept;
    [[nodiscard]] ShaderViewBindings ParticleView(const rhi::TextureResource *sunShadowMask);
    [[nodiscard]] FullscreenViewResources FullscreenView() const noexcept;
    [[nodiscard]] GraphWorkViewBuffers CaptureGraphWorkViewBuffers() const noexcept;

    void SetSkyEnabledForDiagnostics(bool enabled) noexcept;
    void SetShadowsEnabledForDiagnostics(bool enabled) noexcept;

  private:
    void PrepareMaterial(InxMaterial &material);
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux
