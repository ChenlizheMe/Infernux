#pragma once

#include "SceneEnvironment.h"
#include "SceneRenderer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace infernux
{

class Camera;
class Scene;
class MeshRenderer;
class SkinnedMeshRenderer;
class Transform;
class RuntimeWorld;

/// Scene-side producer for immutable RenderWorld publications. Scene pointers
/// are confined to this type and never cross into SceneRenderer consumers.
class SceneRenderExtractor final
{
  public:
    [[nodiscard]] size_t ExtractEditorFrame(RenderWorldSnapshot &world, bool useActiveCameraCulling);
    [[nodiscard]] size_t ExtractCameraFrame(RenderWorldSnapshot &world, Camera *camera);
    // Called only after the logical frame's Late/Transform/Skeleton boundary.
    [[nodiscard]] size_t ExtractRuntimeFrame(RenderWorldSnapshot &publication, RuntimeWorld &world,
                                             PausedAuthorProvenance pausedAuthor = {});
    [[nodiscard]] static RenderViewData CaptureCameraView(const Camera &camera);

    using PrepareMaterial = std::function<void(const std::shared_ptr<InxMaterial> &)>;
    static void SetMaterialPreparation(PrepareMaterial prepare);
    /// Only valid inside preparation of the current source list. Every new
    /// extraction revalidates the first material for each selected program.
    [[nodiscard]] static bool HasPreparedMeshProgram(const InxMaterial &material);
    static void PrepareSceneMaterials(const Scene &scene);
    void SetAspectRatio(float aspect);

#if INFERNUX_FRAME_PROFILE
    [[nodiscard]] const SceneRendererProfileSnapshot &GetProfileSnapshot() const
    {
        return m_profileSnapshot;
    }
    void ResetProfileSnapshot()
    {
        m_profileSnapshot = {};
    }
#endif

  private:
    struct SceneRenderSource
    {
        RenderDrawIdentity identity;
        MeshRenderer *meshRenderer = nullptr;
        Transform *transform = nullptr;
        SkinnedMeshRenderer *skinnedRenderer = nullptr;
        const RenderPoseBuffer *cachedPoseSource = nullptr;
        uint32_t cachedPoseElement = 0;
        uint64_t cachedPoseContinuity = 0;
        uint64_t cachedParameterRevision = 0;
        bool cachedIsStatic = false;
        bool cachedPlainMeshRenderer = false;
        std::shared_ptr<const void> inlineMeshOwner;
        const std::vector<Vertex> *inlineVertices = nullptr;
        const std::vector<uint32_t> *inlineIndices = nullptr;
        uint64_t inlineMeshVersion = 0;
        std::shared_ptr<rhi::ComputeBuffer> vertexPublication;
    };

    void CollectRenderables(RenderWorldFrame &frame, const std::vector<MeshRenderer *> &active);
    RenderPoseBinding CaptureDevicePose(const MeshRenderer &renderer);
    void CaptureDevicePoseInto(const MeshRenderer &renderer, RenderPoseBinding &out);
    void CaptureCachedDevicePoseInto(const SceneRenderSource &source, RenderPoseBinding &out);
    void CaptureViews(RenderWorldFrame &frame, Camera *primary, bool includeEditorView);
    bool CaptureMeshPublications(RenderWorldFrame &frame);
    void RefreshMaterialPublications(RenderWorldFrame &frame);
    void CaptureMaterialPublications(RenderWorldFrame &frame, bool collected);
    void CaptureLighting(RenderWorldFrame &frame);
    enum class Source
    {
        Editor,
        CameraPreview,
        Runtime
    };
    size_t ExtractSourceFrame(RenderWorldSnapshot &publication, Camera *primary, uint64_t worldId,
                              uint64_t completedWorldFrame, uint64_t simulationEpoch, Source sourceKind,
                              PausedAuthorProvenance pausedAuthor = {});
    void SortRenderables(RenderWorldFrame &frame);
    void UpdateCachedRenderableTransforms(RenderWorldFrame &frame);
    void EmitDrawCallsForRenderable(DrawCallResult &result, const RenderProxy &renderable, SceneRenderSource &source,
                                    bool visible, bool bufferDirty) const;
    void RebuildDrawCalls(RenderWorldFrame &frame, RenderWorldSnapshot &publication);

    Camera *m_activeCamera = nullptr;
    std::vector<SceneRenderSource> m_sceneSources;
    size_t m_visibleCount = 0;
    bool m_allRenderersStatic = false;
    bool m_hasDynamicGeometryRenderers = false;
    bool m_hasPrivateInlineMeshes = false;
    bool m_hasSkinnedRenderers = false;
    bool m_hasDeviceVertexStreams = false;
    bool m_uniformPoseContinuity = false;
    bool m_nonPoseRenderableIndicesValid = false;
    uint64_t m_poseBindingRevision = 1;
    uint64_t m_observedMeshBufferDirtyRevision = 0;
    std::vector<size_t> m_nonPoseRenderableIndices;
    std::vector<std::shared_ptr<InxMaterial>> m_cachedUniqueMaterials;
    std::vector<MeshRenderer *> m_activeScratch;
    std::vector<Transform *> m_cpuPoseScratch;
    std::vector<std::string> m_observedMaterialKeys;
    std::unordered_set<std::string> m_observedMaterialAssets;
    uint64_t m_cachedMaterialListStructure = 0;
    uint64_t m_cachedMaterialListContent = 0;
    uint64_t m_poseRevision = 0;
    uint64_t m_sourceWorldId = 0;
    uint64_t m_sourceStructureRevision = 0;
    uint64_t m_sourceRoutingRevision = 0;
    uint64_t m_structurePublicationRevision = 0;
    uint64_t m_sourceContentRevision = 0;
    uint64_t m_contentPublicationRevision = 0;
    uint64_t m_sourceMeshMaterialRevision = 0;
    uint64_t m_meshMaterialPublicationRevision = 0;
    uint64_t m_lightingGeneration = 0;
    bool m_materialPublicationsChanged = false;
    bool m_materialAssetPublicationsChanged = false;
    struct MaterialPublication
    {
        std::weak_ptr<InxMaterial> value;
        size_t sourceIndex = SIZE_MAX;
        size_t firstProxy = SIZE_MAX;
        size_t firstDraw = SIZE_MAX;
    };
    std::unordered_map<const InxMaterial *, MaterialPublication> m_lastMaterialPublications;
    // Intrusive indices into an unchanged draw layout, never pointers into a recycled frame.
    std::vector<size_t> m_nextMaterialProxy;
    std::vector<size_t> m_nextMaterialDraw;
    struct ParameterPublication
    {
        std::weak_ptr<const RendererParameterBlock> source;
        std::shared_ptr<const RendererParameterBlock> frozen;
    };
    std::unordered_map<const RendererParameterBlock *, ParameterPublication> m_parameterPublications;
    std::shared_ptr<const RenderLightingSource> m_lighting;
    std::shared_ptr<const RenderSurfaceRecords> m_surfaceRecords;
    uint64_t m_surfaceStructureRevision = 0;
    std::shared_ptr<InxMaterial> m_baseSkybox;
    SceneEnvironmentSettings m_lightingEnvironment;
    struct PosePublication
    {
        std::weak_ptr<RenderPoseBuffer> source;
        std::shared_ptr<const RenderPoseValue> value;
    };
    std::unordered_map<const RenderPoseBuffer *, PosePublication> m_framePoseValues;
    std::unordered_map<const RenderPoseBuffer *, PosePublication> m_previousPoseValues;
    const RenderPoseBuffer *m_lastPoseSource = nullptr;
    std::shared_ptr<const RenderPoseValue> m_lastPoseValue;

#if INFERNUX_FRAME_PROFILE
    SceneRendererProfileSnapshot m_profileSnapshot;
#endif
};

} // namespace infernux
