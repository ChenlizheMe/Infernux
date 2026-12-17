#pragma once

#include "VkSceneMeshVisibility.h"
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/particle/ParticleGpuDrawRegistry.h>
#include <function/renderer/vk/ViewGlobalsBinding.h>
#include <function/renderer/vk/VkDescriptorManager.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VkPipelineManager.h>
#include <function/renderer/vk/VulkanGraphBindings.h>

namespace infernux
{

class InxVkCoreModular;
enum class GraphResolveEncoding;
struct GraphResolvedSample;

using ScenePassRenderCallback =
    std::function<void(vk::RenderContext &ctx, uint32_t width, uint32_t height, rhi::BindGroupHandle viewGroup)>;

struct SceneRenderGraph::BackendState
{
    [[nodiscard]] const char *FullscreenSpecialization(const RenderGraphDescription &description,
                                                       const GraphPassDesc &pass) const;

    SceneRenderGraph &owner;
    InxVkCoreModular *vkCore = nullptr;
    RhiRenderGraph viewGraph;
    std::unique_ptr<vk::VulkanGraphBindings> graphBindings =
        std::make_unique<vk::VulkanGraphBindings>(viewGraph.PreparedProgram());
    vk::ResourceHandle viewportOutputColor;
    vk::ResourceHandle viewportOutputRaster;
    vk::ResourceHandle viewportOutputDepth;
    std::unordered_map<std::string, vk::ResourceHandle> graphWorkTransientTextures;
    std::vector<std::pair<vk::ResourceHandle, size_t>> graphBufferImports;
    std::vector<std::pair<vk::ResourceHandle, const rhi::ComputeBuffer *>> materialBufferImports;
    std::unordered_map<std::string, ScenePassRenderCallback> pythonCallbacks;
    struct DeferredColorScope
    {
        uint32_t nativePass;
        size_t lightingAuthorPass;
        std::optional<size_t> skyAuthorPass;
        std::optional<size_t> transparentAuthorPass;
    };
    std::optional<DeferredColorScope> deferredColorScope;
    bool hasSkyboxDraws = true;
    bool neutralPrimarySunShadow = false;
    uint32_t screenDirectionalShadowOverride = 0;
    bool emptyWorldUI = false;
    bool emptyCameraUI = false;
    vk::ResourceHandle importedColorTarget;
    vk::ResourceHandle importedResolveTarget;
    vk::ResourceHandle importedDepthTarget;
    vk::ResourceHandle visibleRendererList;
    vk::ResourceHandle shadowRendererList;

    struct TemporalHistoryBinding
    {
        const GraphTemporalHistory *history;
        vk::ResourceHandle readHandle;
        vk::ResourceHandle writeHandle;
    };
    std::vector<TemporalHistoryBinding> temporalBindings;
    GraphWorkReadCache<std::shared_ptr<const RenderGraphWorkStorage::BoundPasses>> workReadCache;

    vk::ResourceHandle worldSurfaceHandle;
    std::array<vk::ResourceHandle, 3> worldRayHandles{};
    std::unique_ptr<VkSceneMeshVisibility> meshVisibility;
    particle::ParticleGpuDrawRegistry::SnapshotHandle loweredParticleDrawSnapshot;

    struct PerViewBufferBindingState
    {
        VkBuffer canonicalLights = VK_NULL_HANDLE;
        VkBuffer tileHeaders = VK_NULL_HANDLE;
        VkBuffer tileLightMasks = VK_NULL_HANDLE;
        VkBuffer lighting = VK_NULL_HANDLE;
        uint64_t canonicalBytes = 0;
        uint64_t tileHeaderBytes = 0;
        uint64_t tileLightMaskBytes = 0;
        bool initialized = false;
    };
    struct PerViewShadowBindingState
    {
        VkImageView imageView = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool usesDefaultTexture = false;
    };
    struct PerViewFrameState
    {
        struct SunMaskViewGroup
        {
            rhi::TextureViewHandle mask;
            bool particles;
            rhi::BindGroupHandle group;
        };
        vk::ViewGlobalsBinding globals;
        vk::DescriptorLease geometryDescriptor;
        vk::DescriptorLease particleDescriptor;
        vk::DescriptorLease editorOverlayDescriptor;
        rhi::BindGroupHandle geometryGroup;
        rhi::BindGroupHandle particleGroup;
        rhi::BindGroupHandle editorOverlayGroup;
        rhi::BufferHandle cameraMatrix;
        rhi::BufferHandle editorOverlayCameraMatrix;
        rhi::BufferHandle lighting;
        FullscreenViewBindings fullscreenBindings;
        std::shared_ptr<const rhi::TextureGpuView> environmentPanorama;
        uint64_t lightingRevision = 0;
        uint32_t screenDirectionalShadowOverride = 0;
        PerViewBufferBindingState geometryBindings;
        PerViewBufferBindingState particleBindings;
        PerViewShadowBindingState shadowBinding;
        std::vector<SunMaskViewGroup> sunMaskGroups;

        [[nodiscard]] VkDescriptorSet GeometrySet() const noexcept
        {
            return geometryDescriptor.set;
        }
        [[nodiscard]] VkDescriptorSet ParticleSet() const noexcept
        {
            return particleDescriptor.set;
        }
        [[nodiscard]] VkDescriptorSet EditorOverlaySet() const noexcept
        {
            return editorOverlayDescriptor.set;
        }
    };

    std::array<PerViewFrameState, EngineConfig::kFrameSlotCapacity> perViewFrames{};
    vk::ResourceHandle shadowMapInputHandle;

    explicit BackendState(SceneRenderGraph &graphOwner) : owner(graphOwner)
    {
    }

    [[nodiscard]] VkDescriptorSet GetPerViewDescriptorSet() const;
    [[nodiscard]] vk::ViewGlobalsBinding &GetViewGlobalsBinding();

    bool RegisterGraphTextures(uint32_t width, uint32_t height,
                               const std::vector<SceneRenderGraph::GraphAssetTexture> &assetTextures,
                               std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles);
    void DeclareMaterialBufferReads(vk::PassBuilder &builder, const std::string &passName);
    vk::ResourceHandle AppendGizmoPass(const char *name, vk::ResourceHandle colorTarget, vk::ResourceHandle depthTarget,
                                       int queueMin, int queueMax, const char *sortMode = "");
    GraphResolvedSample AddSampleResolve(const std::string &name, GraphResolveEncoding encoding,
                                         vk::ResourceHandle source, vk::ResourceHandle target,
                                         std::pair<uint32_t, uint32_t> extent, uint32_t samples);
    void FinalizeGraphOutput(const std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles);
    vk::ResourceHandle CopyViewportRegion(const std::string &name, vk::ResourceHandle source,
                                          vk::ResourceHandle destination, rhi::TextureAspect aspect, bool restore);
    vk::ResourceHandle AppendEditorOverlayDepth(vk::ResourceHandle sceneDepth, uint32_t width, uint32_t height);
    vk::ResourceHandle AppendEditorOutline(vk::ResourceHandle displayTarget);
    void ImportTemporalHistoryResources(std::unordered_map<std::string, vk::ResourceHandle> &handles,
                                        std::string_view omittedHistory);

    struct LoweringSession;
};

struct SceneRenderGraphBackendAccess
{
    [[nodiscard]] static vk::ViewGlobalsBinding &ViewGlobals(SceneRenderGraph &graph)
    {
        return graph.m_backend->GetViewGlobalsBinding();
    }
};

} // namespace infernux
