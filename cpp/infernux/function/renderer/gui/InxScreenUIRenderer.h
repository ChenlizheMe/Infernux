/**
 * @file InxScreenUIRenderer.h
 * @brief GPU-based 2D screen-space UI renderer for RenderGraph integration
 */

#pragma once
#include <function/scene/NativeLifetime.h>

#include "../RenderWorld.h"
#include "../rhi/GpuRetirementQueue.h"
#include "../host/RendererBackendHost.h"
#include "../rhi/RhiPipelinePreparation.h"
#include "../rhi/RhiRenderTexture.h"
#include "../rhi/RhiTextureResolve.h"
#include "CompletedUISnapshot.h"
#include "ScreenUITexturePublication.h"
#include "UIRasterPipeline.h"
#include "UIRenderTypes.h"
#include "WorldUIOcclusionPlan.h"
#include <core/types/ShaderProgramArtifact.h>
#include <function/scene/TransformECSStore.h>

#include <array>
#include <cstdint>
#include <functional>
#include <glm/mat4x4.hpp>
#include <imgui.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infernux
{
class DeviceShaderProgram;
namespace textlayout
{
class TextGeometry;
}

class InxScreenUIRenderer : public NativeLifetimeOwner
{
    friend struct ScreenUIVulkanTestAccess;

  public:
    using Snapshot = CompletedUIFrame;

    InxScreenUIRenderer();
    ~InxScreenUIRenderer();

    InxScreenUIRenderer(const InxScreenUIRenderer &) = delete;
    InxScreenUIRenderer &operator=(const InxScreenUIRenderer &) = delete;

    bool Initialize(rhi::Device &device, rhi::PixelFormat colorFormat, rhi::PixelFormat depthFormat,
                    rhi::SampleCount msaaSamples, uint32_t frameCount,
                    const std::array<rhi::BindingLayoutHandle, 2> &viewLayouts);

    void SetRetirementQueue(GpuRetirementQueue *queue)
    {
        m_deletionQueue = queue;
    }

    using TexturePublications = std::unordered_map<uint64_t, std::shared_ptr<const ScreenUITexturePublication>>;
    void
    SetTexturePublicationAcquire(std::function<std::shared_ptr<const ScreenUITexturePublication>(uint64_t)> acquire)
    {
        m_texturePublicationAcquire = std::move(acquire);
    }
    void SetTextureUsageValidator(std::function<bool(uint64_t)> validator)
    {
        m_textureUsageValidator = std::move(validator);
    }
    void SetRenderTextureResolver(std::function<std::shared_ptr<rhi::RenderTexture>(uint64_t)> resolver)
    {
        m_renderTextureResolver = std::move(resolver);
    }
    void SetTextureColorSpaceQuery(std::function<bool(uint64_t)> query)
    {
        m_textureColorSpaceQuery = std::move(query);
    }
    void SetFontTexturePublisher(std::function<void()> publisher)
    {
        m_fontTexturePublisher = std::move(publisher);
    }

    void SetMaterialProgramResolver(
        std::function<std::shared_ptr<const ShaderProgramArtifact>(const std::string &, uint64_t, ShaderProgramDomain)>
            resolver)
    {
        m_materialProgramResolver = std::move(resolver);
    }
    void SetMaterialIdentityValidator(std::function<bool(const std::string &, uint64_t)> validator)
    {
        m_materialIdentityValidator = std::move(validator);
    }
    void SetMaterialProgramRelease(std::function<void(const ShaderProgramKey &)> release)
    {
        m_materialProgramRelease = std::move(release);
    }
    void SetMaterialProgramAcquire(std::function<void(const ShaderProgramKey &)> acquire)
    {
        m_materialProgramAcquire = std::move(acquire);
    }
    void SetMaterialProgramReleaseSweep(std::function<void()> sweep)
    {
        m_materialProgramReleaseSweep = std::move(sweep);
    }
    void
    SetMaterialAssetResolver(std::function<std::shared_ptr<const InxMaterial>(const std::string &, uint64_t)> resolver)
    {
        m_materialAssetResolver = std::move(resolver);
    }
    void SetMaterialTextureResolver(rhi::MaterialTextureResolver resolver)
    {
        m_materialTextureResolver = std::move(resolver);
    }
    void SetMaterialTextureGenerationResolver(std::function<uint64_t(const std::string &)> resolver)
    {
        m_materialTextureGenerationResolver = std::move(resolver);
    }
    void InvalidateMaterialProgram(const ShaderStagePair &stages);
    void InvalidateMaterialRejection(const std::string &materialGuid);
    [[nodiscard]] size_t GetMaterialPipelineVariantCount() const noexcept
    {
        return m_materialPipelineVariants.size();
    }
    std::vector<std::shared_ptr<rhi::RenderTexture>>
    GetRenderTextureReads(ScreenUIList list, uint32_t cullingMask = 0xffffffffu, const Snapshot &snapshot = {}) const;
    [[nodiscard]] std::shared_ptr<const rhi::RenderTextureGeneration>
    GetRenderTextureReadGeneration(const std::shared_ptr<rhi::RenderTexture> &texture, const Snapshot &snapshot) const;

    void Destroy();

    void BeginFrame(uint32_t width, uint32_t height);
    bool BeginFrameCached(uint32_t width, uint32_t height, uint64_t contentRevision);

    class CommandPacket
    {
      public:
        CommandPacket();
        ~CommandPacket();

      private:
        friend class InxScreenUIRenderer;
        struct Data;
        std::unique_ptr<Data> m_data;
    };
    [[nodiscard]] Snapshot CaptureCompletedWorld(std::shared_ptr<const RenderWorldFrame> world);
    [[nodiscard]] Snapshot CaptureWorldCommands(std::shared_ptr<const RenderWorldFrame> world);
    [[nodiscard]] Snapshot CaptureEmptyWorldCommands(std::shared_ptr<const RenderWorldFrame> world, uint32_t width,
                                                     uint32_t height);
    [[nodiscard]] bool PrepareSnapshot(const Snapshot &snapshot);
    void SetAuthoringScreenMaterials(const std::vector<UIShaderMaterialBinding> &materials);
    void WarmMaterials(const std::vector<UIShaderMaterialBinding> &screenMaterials,
                       const std::vector<UIShaderMaterialBinding> &worldMaterials);
    [[nodiscard]] bool HasAuthoringScreenMaterials() const noexcept
    {
        return !m_authoringScreenMaterials.empty();
    }
    [[nodiscard]] bool PrepareScreenPipelines(ScreenUIList list, const rhi::GraphicsRenderingSignature &target,
                                              const Snapshot &snapshot, bool includeAuthoring, bool preparesDraw);
    [[nodiscard]] bool PrepareWorldPipelines(const rhi::GraphicsRenderingSignature &target, const glm::mat4 &view,
                                             uint32_t cullingMask, uint32_t firstOrdinal, uint32_t endOrdinal,
                                             const Snapshot &snapshot = {});
    bool SetPreparedPoseReads(bool enabled) noexcept
    {
        return std::exchange(m_preparedPoseReads, enabled);
    }
    void AdoptCompletedSnapshots(InxScreenUIRenderer &previous);

    void BeginCommandPacket();
    std::shared_ptr<CommandPacket> EndCommandPacket();
    void AbortCommandPacket();
    [[nodiscard]] bool IsRecordingPacketIncomplete() const noexcept
    {
        return m_packetGlyphsIncomplete;
    }
    void AppendCommandPackets(const std::vector<std::shared_ptr<CommandPacket>> &packets,
                              const std::vector<float> &opacities = {});
    std::array<uint64_t, 3> GetCommandPacketEpoch() const;

    void SetMaterialBinding(ScreenUIList list, const std::string &materialGuid, uint64_t generation,
                            const std::string &pipelineKey);
    void SetMaterialBinding(ScreenUIList list, const std::string &materialGuid, uint64_t generation,
                            const std::string &pipelineKey, const std::array<float, 4> &baseColor,
                            bool alphaClipEnabled = false, float alphaClipThreshold = 0.0f);
    const std::vector<UIShaderMaterialBinding> &GetCommandBindings(ScreenUIList list) const;

    void PushClipRect(ScreenUIList list, float minX, float minY, float maxX, float maxY);
    void PopClipRect(ScreenUIList list);

    void BeginWorldElement(const std::array<float, 16> &localToWorld, float pivotX, float pivotY,
                           uint32_t layerMask = 0xffffffffu, bool alwaysOnTop = false, bool billboard = false,
                           bool constantScreenSize = false);
    void BeginWorldObject(GameObject *object, float pivotX, float pivotY, bool alwaysOnTop = false,
                          bool billboard = false, bool constantScreenSize = false, uint64_t ignoredOccluderId = 0);
    void BeginScreenObject(GameObject *object, ScreenUIList list, float pivotX, float pivotY, float scaleX = 1.0f,
                           float scaleY = 1.0f);
    void EndScreenObject();
    void EndWorldElement();

    void AddFilledRect(ScreenUIList list, float minX, float minY, float maxX, float maxY, float r, float g, float b,
                       float a, float rounding = 0.0f, float rotation = 0.0f, bool mirrorH = false,
                       bool mirrorV = false);

    void AddImage(ScreenUIList list, uint64_t textureId, float minX, float minY, float maxX, float maxY,
                  float uv0X = 0.0f, float uv0Y = 0.0f, float uv1X = 1.0f, float uv1Y = 1.0f, float r = 1.0f,
                  float g = 1.0f, float b = 1.0f, float a = 1.0f, float rotation = 0.0f, bool mirrorH = false,
                  bool mirrorV = false, float rounding = 0.0f);
    void AddFilledImage(ScreenUIList list, uint64_t textureId, float minX, float minY, float maxX, float maxY,
                        float u0 = 0, float v0 = 0, float u1 = 1, float v1 = 1, float r = 1, float g = 1, float b = 1,
                        float a = 1, float amount = 1, int method = 4, int origin = 0, bool clockwise = true,
                        float rotation = 0, bool mirrorH = false, bool mirrorV = false);

    void AddText(ScreenUIList list, float minX, float minY, float maxX, float maxY, const std::string &text, float r,
                 float g, float b, float a, float alignX, float alignY, float fontSize, float wrapWidth = 0.0f,
                 float rotation = 0.0f, bool mirrorH = false, bool mirrorV = false, const std::string &fontPath = "",
                 float lineHeight = 1.0f, float letterSpacing = 0.0f, bool clip = false,
                 const std::vector<std::string> &fallbackFontPaths = {});
    std::pair<float, float> MeasureText(const std::string &text, float fontSize, float wrapWidth = 0.0f,
                                        const std::string &fontPath = "", float lineHeight = 1.0f,
                                        float letterSpacing = 0.0f,
                                        const std::vector<std::string> &fallbackFontPaths = {}) const;
    void AddTextGeometry(ScreenUIList list, float minX, float minY, float maxX, float maxY,
                         textlayout::TextGeometry &geometry, float r, float g, float b, float a, float alignX,
                         float alignY, float scale, float rotation, bool mirrorH, bool mirrorV, bool clip,
                         float opacity = 1.0f);

    bool HasCommands(ScreenUIList list) const;
    [[nodiscard]] bool HasSnapshotCommands(ScreenUIList list, const Snapshot &snapshot) const;

    uint32_t GetLastSubmittedDrawCount(ScreenUIList list) const
    {
        return m_lastSubmittedDrawCounts[ListIndex(list)];
    }

    struct GeometryStats
    {
        uint64_t preparations = 0;
        uint64_t uploads = 0;
        uint64_t uploadedBytes = 0;
        uint64_t packetCaptures = 0;
        uint64_t packetAppends = 0;
    };
    const GeometryStats &GetGeometryStats(ScreenUIList list) const
    {
        return m_geometryStats[ListIndex(list)];
    }

    uint64_t GetLastSubmittedIndexCount(ScreenUIList list) const
    {
        return m_lastSubmittedIndexCounts[ListIndex(list)];
    }

    void SetEnabled(bool enabled)
    {
        m_enabled = enabled;
    }
    bool IsEnabled() const
    {
        return m_enabled;
    }

    void Render(rhi::CommandRecordingHandle command, ScreenUIList list, uint32_t width, uint32_t height,
                uint32_t frameSlot, const std::array<rhi::BindGroupHandle, 2> &viewGroups,
                const Snapshot &snapshot = {}, const rhi::GraphicsRenderingSignature *target = nullptr);

    void RenderWorld(rhi::CommandRecordingHandle command, uint32_t width, uint32_t height,
                     const glm::mat4 &viewProjection, const rhi::GraphicsRenderingSignature &target, uint32_t frameSlot,
                     uint32_t cullingMask, const std::array<rhi::BindGroupHandle, 2> &viewGroups, const glm::mat4 &view,
                     const glm::mat4 &projection, const glm::mat4 &billboardView, uint32_t firstOrdinal = 0,
                     uint32_t endOrdinal = 0xffffffffu, const Snapshot &snapshot = {});

    using WorldDepthRun = WorldUIOcclusionRun;
    [[nodiscard]] bool HasSelectiveWorldOcclusion(uint32_t cullingMask = 0xffffffffu,
                                                  const Snapshot &snapshot = {}) const;
    [[nodiscard]] std::vector<WorldDepthRun>
    GetWorldDepthRuns(const glm::mat4 &view, uint32_t cullingMask = 0xffffffffu, const Snapshot &snapshot = {}) const;

  private:
    class CompletedSnapshot final : public CompletedUISnapshot
    {
      public:
        explicit CompletedSnapshot(std::shared_ptr<const RenderWorldFrame> world);
        ~CompletedSnapshot() override;
        struct Data;
        std::unique_ptr<Data> m_data;
    };
    class SnapshotScope;
    class SnapshotBufferPool;
    void RetireCompletedSnapshot(CompletedSnapshot::Data &data);
    CompletedSnapshot::Data *m_selectedSnapshot = nullptr;
    std::shared_ptr<SnapshotBufferPool> m_snapshotBufferPool;
    bool m_preparedPoseReads = false;
    std::vector<std::weak_ptr<const CompletedSnapshot>> m_completedSnapshots;
    static constexpr int ListIndex(ScreenUIList list) noexcept
    {
        return list == ScreenUIList::Camera ? 0 : (list == ScreenUIList::Overlay ? 1 : 2);
    }

    bool CreatePipelines(const std::array<rhi::BindingLayoutHandle, 2> &viewLayouts);
    rhi::GraphicsRenderingSignature DefaultTarget(bool world) const;
    rhi::GraphicsPipelineDesc DescribeRasterPipeline(const DeviceShaderProgram &program,
                                                     const rhi::GraphicsRenderingSignature &target, bool world,
                                                     bool alwaysOnTop) const;
    rhi::GraphicsPipelineHandle CreateRasterPipeline(const DeviceShaderProgram &program,
                                                     const rhi::GraphicsRenderingSignature &target, bool world,
                                                     bool alwaysOnTop = false);
    rhi::GraphicsPipelineHandle GetScreenPipeline(const rhi::GraphicsRenderingSignature *target);
    rhi::GraphicsPipelineHandle GetWorldPipeline(const rhi::GraphicsRenderingSignature &target,
                                                 bool alwaysOnTop, bool prepare = false);
    [[nodiscard]] bool PrepareMaterialPipeline(const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                                               const rhi::GraphicsRenderingSignature &target, bool alwaysOnTop);
    rhi::GraphicsPipelineHandle GetMaterialPipeline(const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                                                    const rhi::GraphicsRenderingSignature *target = nullptr,
                                                    bool alwaysOnTop = false, bool prepareAsync = false);
    bool TryResolveMaterial(const UIShaderMaterialBinding &binding, ShaderProgramDomain domain,
                            rhi::GraphicsPipelineHandle &pipeline, rhi::BindGroupHandle &descriptor,
                            const rhi::GraphicsRenderingSignature *target = nullptr, bool alwaysOnTop = false);
    rhi::BindGroupHandle GetMaterialDescriptor(const UIShaderMaterialBinding &binding,
                                               const ShaderProgramArtifact &artifact);
    struct UIMaterialDescriptor;
    void RetireMaterialResources(std::shared_ptr<UIMaterialDescriptor> resource);
    void RetireMaterialDescriptor(const std::string &guid);
    void RetireMaterialPipelineVariants(const ShaderProgramKey &key);
    void PruneUnusedMaterialPrograms();

    struct ListBuffers
    {
        rhi::BufferHandle vertexBuffer;
        uint64_t vertexBufferSize = 0;

        rhi::BufferHandle indexBuffer;
        uint64_t indexBufferSize = 0;
        uint64_t uploadedRevision = 0;
        int pendingPoseStart = 0;
        int pendingPoseEnd = 0;
    };

    ListBuffers &GeometryBuffers(ScreenUIList list, uint32_t frameSlot);
    bool EnsureBuffers(ListBuffers &buf, uint64_t vertexSize, uint64_t indexSize);
    bool UploadGeometry(ListBuffers &buf, ScreenUIList list, const void *vertices, size_t vertexBytes);

    ImDrawList *GetDrawList(ScreenUIList list);
    const ImDrawList *GetDrawList(ScreenUIList list) const;

    using GPUVertex = UIQuadVertex;
    using WorldGPUVertex = UIWorldVertex;

    struct WorldElementSpan
    {
        int vertexStart = 0;
        int vertexEnd = 0;
        int commandStart = 0;
        int commandEnd = 0;
        glm::mat4 localToWorld{1.0f};
        std::vector<float> vertexDepths;
        uint32_t layerMask = 0xffffffffu;
        float pivotX = 0.0f;
        float pivotY = 0.0f;
        bool alwaysOnTop = false;
        bool billboard = false;
        bool constantScreenSize = false;
        uint64_t ignoredOccluderId = 0;
        TransformECSStore::Handle transform;
    };

    void ResolveWorldPose(WorldElementSpan &span);

    struct ScreenElementSpan
    {
        int vertexStart = 0;
        int vertexEnd = 0;
        ScreenUIList list = ScreenUIList::Camera;
        TransformECSStore::Handle transform;
        glm::vec3 position{0.0f};
        float rotation = 0.0f;
        glm::vec3 delta{0.0f};
        float deltaRotation = 0.0f;
        float pivotX = 0.0f;
        float pivotY = 0.0f;
        float scaleX = 1.0f;
        float scaleY = 1.0f;
        float currentScaleX = 1.0f;
        float currentScaleY = 1.0f;
    };
    bool ResolveScreenPose(ScreenElementSpan &span);
    static void ApplyScreenPose(const ScreenElementSpan &span, const ImVec2 &source, std::array<float, 2> &target);

    struct HDRColorRange
    {
        int vertexStart = 0;
        int vertexEnd = 0;
        float rgbScale = 1.0f;
    };

    struct CommandBindingEvent
    {
        int commandIndex = -1;
        UIShaderMaterialBinding binding;
    };

    void TrackHDRColorRange(ScreenUIList list, int vertexStart, int vertexEnd, float rgbScale);
    std::vector<HDRColorRange> &GetHDRRanges(ScreenUIList list);
    const std::vector<HDRColorRange> &GetHDRRanges(ScreenUIList list) const;

    rhi::Device *m_rhiDevice = nullptr;
    rhi::PixelFormat m_colorFormat = rhi::PixelFormat::Undefined;
    rhi::PixelFormat m_depthFormat = rhi::PixelFormat::Undefined;
    rhi::SampleCount m_msaaSamples = rhi::SampleCount::One;

    std::vector<rhi::BindingLayoutHandle> m_uiLayouts;
    std::array<rhi::BindingLayoutHandle, 2> m_ownedLayouts{};
    std::unique_ptr<DeviceShaderProgram> m_screenProgram, m_worldProgram;
    rhi::GraphicsPipelineHandle m_pipeline, m_worldPipeline, m_worldTopPipeline;
    struct MaterialPipeline
    {
        rhi::GraphicsPipelineHandle handle;
        rhi::GraphicsPipelinePreparation preparation;
    };
    struct PipelineVariant
    {
        rhi::GraphicsRenderingSignature target;
        bool alwaysOnTop = false;
        MaterialPipeline pipeline;
    };
    std::vector<PipelineVariant> m_worldPipelineVariants;
    std::vector<PipelineVariant> m_screenPipelineVariants;
    struct MaterialPipelineKey
    {
        ShaderProgramKey key;
        ShaderProgramDomain domain = ShaderProgramDomain::ScreenUI;
        rhi::GraphicsRenderingSignature target{};
        bool alwaysOnTop = false;
        bool operator==(const MaterialPipelineKey &other) const noexcept
        {
            return key == other.key && domain == other.domain && target == other.target &&
                   alwaysOnTop == other.alwaysOnTop;
        }
    };
    struct MaterialPipelineKeyHash
    {
        size_t operator()(const MaterialPipelineKey &value) const noexcept;
    };
    void ReleaseMaterialPipeline(MaterialPipeline &pipeline) noexcept;
    std::unordered_map<MaterialPipelineKey, MaterialPipeline, MaterialPipelineKeyHash> m_materialPipelineVariants;
    std::unordered_map<ShaderProgramKey, std::unique_ptr<DeviceShaderProgram>, ShaderProgramKeyHash> m_devicePrograms;
    std::vector<UIShaderMaterialBinding> m_authoringScreenMaterials;
    std::vector<rhi::GraphicsRenderingSignature> m_preparedAuthoringScreenTargets;
    struct ResolvedMaterialProgram
    {
        uint64_t generation = 0;
        uint64_t validatedRender = 0;
        std::shared_ptr<const ShaderProgramArtifact> artifact;
    };
    std::unordered_map<std::string, ResolvedMaterialProgram> m_resolvedMaterialPrograms;
    struct RejectedMaterial
    {
        uint64_t generation = 0;
        std::string textureGuid;
        uint64_t textureGeneration = 0;
    };
    std::unordered_map<std::string, std::array<RejectedMaterial, 2>> m_rejectedMaterialGenerations;
    std::unordered_map<std::string, std::shared_ptr<UIMaterialDescriptor>> m_materialDescriptors;
    std::unordered_set<ShaderProgramKey, ShaderProgramKeyHash> m_ownedMaterialPrograms;
    std::function<std::shared_ptr<const ShaderProgramArtifact>(const std::string &, uint64_t, ShaderProgramDomain)>
        m_materialProgramResolver;
    std::function<void()> m_fontTexturePublisher;
    std::function<bool(const std::string &, uint64_t)> m_materialIdentityValidator;
    std::function<void(const ShaderProgramKey &)> m_materialProgramRelease;
    std::function<void(const ShaderProgramKey &)> m_materialProgramAcquire;
    std::function<void()> m_materialProgramReleaseSweep;
    std::function<std::shared_ptr<const InxMaterial>(const std::string &, uint64_t)> m_materialAssetResolver;
    rhi::MaterialTextureResolver m_materialTextureResolver;
    std::function<uint64_t(const std::string &)> m_materialTextureGenerationResolver;
    uint64_t m_materialRenderSerial = 0;
    uint64_t m_materialBindingsRevision = 0;
    uint64_t m_prunedMaterialBindingsRevision = 0;

    uint64_t m_fontTextureId = 0;

    std::vector<std::array<ListBuffers, 3>> m_frameBuffers;
    std::array<uint64_t, 3> m_geometryRevision{1, 1, 1};
    std::array<uint64_t, 3> m_preparedRevision{};
    std::array<GeometryStats, 3> m_geometryStats{};
    std::array<std::vector<GPUVertex>, 2> m_screenVertices;
    std::array<std::vector<ImVec2>, 2> m_screenLocalPositions;
    std::vector<WorldGPUVertex> m_worldVertices;

    ImDrawList *m_cameraDrawList = nullptr;
    ImDrawList *m_overlayDrawList = nullptr;
    ImDrawList *m_worldDrawList = nullptr;
    std::array<ImDrawList *, 3> m_packetDrawLists{};
    std::array<std::vector<UIShaderMaterialBinding>, 3> m_commandBindings;
    std::shared_ptr<CommandPacket> m_recordingPacket;
    bool m_packetGlyphsIncomplete = false;
    std::vector<HDRColorRange> m_cameraHDRRanges;
    std::vector<HDRColorRange> m_overlayHDRRanges;
    std::vector<HDRColorRange> m_worldHDRRanges;
    std::vector<WorldElementSpan> m_worldElementSpans;
    bool m_hasSelectiveWorldOcclusion = false;
    std::vector<ScreenElementSpan> m_screenElementSpans;
    int m_worldElementStart = -1;
    WorldElementSpan m_pendingWorldElement;

    bool m_initialized = false;
    bool m_enabled = true;
    bool m_commandCacheValid = false;
    bool m_reportedFirstDraw = false;
    uint32_t m_lastSubmittedDrawCounts[3]{};
    uint64_t m_lastSubmittedIndexCounts[3]{};
    uint32_t m_cachedWidth = 0;
    uint32_t m_cachedHeight = 0;
    uint64_t m_cachedContentRevision = 0;
    std::array<uint64_t, 3> m_cachedPacketEpoch{};
    GpuRetirementQueue *m_deletionQueue = nullptr;
    TexturePublications m_texturePublications;
    std::function<std::shared_ptr<const ScreenUITexturePublication>(uint64_t)> m_texturePublicationAcquire;
    void RetainTexturePublication(uint64_t textureId);
    bool ValidateTextureUsage(uint64_t textureId) const;
    bool TextureNeedsDisplayEncoding(uint64_t textureId) const;
    std::function<bool(uint64_t)> m_textureUsageValidator;
    std::function<std::shared_ptr<rhi::RenderTexture>(uint64_t)> m_renderTextureResolver;
    std::function<bool(uint64_t)> m_textureColorSpaceQuery;
};

} // namespace infernux

