#pragma once

#include <function/renderer/Frustum.h>
#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/RenderIdentity.h>
#include <function/renderer/RenderLightingSource.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

class SceneRenderExtractor;
class SceneRenderBridge;
class RenderSurfaceRecords;
enum class CameraClearFlags;
namespace rhi
{
class RenderTexture;
struct RenderTextureGeneration;
} // namespace rhi

/// Immutable structural values copied from a scene renderer at extraction.
/// No Scene, GameObject, Component, or Transform pointer may cross this boundary.
struct RenderProxyStructuralData
{
    uint64_t objectId = 0;
    uint32_t layerMask = 1u;
    bool isStatic = false;
    RenderProxyHandle identity;
    std::shared_ptr<InxMaterial> renderMaterial;
    int32_t renderQueue = 2000;
    uintptr_t materialSortKey = 0;
};

struct RenderProxyFrameData
{
    // CPU values serve CPU-authored poses and transform-dependent geometry.
    // For a device-only pose they are neutral placeholders, not observations.
    glm::mat4 worldMatrix{1.0f};
    glm::mat4 boundsWorldMatrix{1.0f};
    AABB worldBounds;
    RenderPoseBinding devicePose;
    bool visible = true;
};

struct RenderProxyCacheData
{
    size_t drawCallStart = 0;
    size_t drawCallCount = 0;
    uint32_t lastWorldMatrixSerial = 0;
};

struct RenderProxy
{
    RenderProxyStructuralData structural;
    RenderProxyFrameData frame;
    RenderProxyCacheData cache;
};

struct PausedAuthorProvenance
{
    uint64_t revision = 0;
    uint64_t baseCompletedWorldFrame = 0;
};

struct RenderViewData
{
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 viewProjection{1.0f};
    glm::vec3 position{0.0f, 0.0f, 5.0f};
    glm::vec3 forward{0.0f, 0.0f, 1.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
    uint32_t cullingMask = 0xFFFFFFFFu;
    uint64_t cameraId = 0;
    uint64_t worldId = 0;
    uint64_t completedWorldFrame = 0;
    PausedAuthorProvenance pausedAuthor;
    uint64_t simulationEpoch = 0;
    uint64_t cameraObjectId = 0;
    uint64_t sceneWorldId = 0;
    std::string name;
    std::string sceneName;
    uint64_t temporalHistoryRevision = 0;
    float nearClip = 0.1f;
    float farClip = 1000.0f;
    float depth = 0.0f;
    glm::vec4 rect{0.0f, 0.0f, 1.0f, 1.0f};
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    uint32_t pixelWidth = 0;
    uint32_t pixelHeight = 0;
    CameraClearFlags clearFlags = static_cast<CameraClearFlags>(0);
    glm::vec4 backgroundColor{0.0f, 0.0f, 0.0f, 1.0f};
    bool dithering = false;
    bool stopNaNs = false;
    bool invertCulling = false;
    bool editorView = false;
    bool isMainCamera = false;
    bool renderToTexture = false;
    bool renderOnDemand = false;
    bool wantsMemoryOutput = false;
    bool hasAuthoredTargetTexture = false;
    glm::uvec2 memoryOutputSize{0u, 0u};
    std::string outputTextureGuid;
    std::shared_ptr<rhi::RenderTexture> outputTexture;
    // Allocation/attachment lease only. Persistent output pixels intentionally
    // remain render-owned and may advance on every actual view execution.
    std::shared_ptr<const rhi::RenderTextureGeneration> outputGeneration;
    bool valid = false;
};

/// Immutable geometry, view, material and lighting values. Per-view graph
/// plans are published with this frame by SceneRenderBridge. UI and particle
/// device storage retain their separate publication boundaries.
/// The object is writable only
/// while owned by RenderWorldSnapshot::BeginFrame(); Publish() transfers it as
/// shared_ptr<const RenderWorldFrame>, so render consumers cannot mutate it.
class RenderWorldFrame final
{
  public:
    [[nodiscard]] const std::vector<RenderProxy> &Proxies() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->Proxies();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->Proxies();
        return m_proxies;
    }

    [[nodiscard]] const DrawCallResult &DrawCalls() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->DrawCalls();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->DrawCalls();
        return m_drawCalls;
    }

    [[nodiscard]] const std::shared_ptr<const RenderSurfaceRecords> &SurfaceRecords() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->SurfaceRecords();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->SurfaceRecords();
        return m_surfaceRecords;
    }

    [[nodiscard]] uint64_t MeshBufferIdentity() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->MeshBufferIdentity();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->MeshBufferIdentity();
        return m_meshBufferIdentity;
    }

    /// Identity of the frozen draw publication, including transforms and layer flags.
    [[nodiscard]] uint64_t DrawPublicationRevision() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->DrawPublicationRevision();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->DrawPublicationRevision();
        return m_frameRevision;
    }

    [[nodiscard]] bool HasForcedBufferUpdate() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->HasForcedBufferUpdate();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->HasForcedBufferUpdate();
        return m_hasForcedBufferUpdate;
    }

    [[nodiscard]] const RenderViewData &PrimaryView() const noexcept
    {
        return m_primaryView;
    }

    [[nodiscard]] const std::vector<RenderViewData> &Views() const noexcept
    {
        return m_views;
    }

    [[nodiscard]] const RenderViewData *FindView(uint64_t cameraId) const noexcept
    {
        const auto found = m_viewIndices.find(cameraId);
        return found == m_viewIndices.end() ? nullptr : &m_views[found->second];
    }

    [[nodiscard]] uint64_t CompletedWorldFrame() const noexcept
    {
        return m_completedWorldFrame;
    }

    [[nodiscard]] bool OwnsUI(const std::shared_ptr<const RenderWorldFrame> &source) const noexcept
    {
        return source.get() == this || (m_sourceFrame && m_sourceFrame->OwnsUI(source));
    }
    [[nodiscard]] bool IsSharedSceneView() const noexcept
    {
        return m_sourceFrame && m_primaryView.editorView;
    }

    [[nodiscard]] const PausedAuthorProvenance &PausedAuthor() const noexcept
    {
        return m_pausedAuthor;
    }
    [[nodiscard]] bool IsPausedAuthorPresentation() const noexcept
    {
        return m_pausedAuthor.revision != 0;
    }

    [[nodiscard]] uint64_t SimulationEpoch() const noexcept
    {
        return m_simulationEpoch;
    }
    [[nodiscard]] uint64_t ActiveSceneId() const noexcept
    {
        return m_activeSceneId;
    }
    [[nodiscard]] uint64_t ActiveSceneRevision() const noexcept
    {
        return m_activeSceneRevision;
    }
    [[nodiscard]] const std::shared_ptr<const RenderLightingSource> &Lighting() const noexcept
    {
        return m_sourceFrame ? m_sourceFrame->Lighting() : m_lighting;
    }

    [[nodiscard]] uint64_t WorldId() const noexcept
    {
        return m_worldId;
    }

    [[nodiscard]] uint64_t StructuralRevision() const noexcept
    {
        return m_structuralRevision;
    }

    [[nodiscard]] uint64_t TransformRevision() const noexcept
    {
        return m_transformRevision;
    }

    /// The ray instances change only when the captured transforms change.
    [[nodiscard]] uint64_t RayTransformRevision() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->RayTransformRevision();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->RayTransformRevision();
        return m_rayTransformRevision;
    }

    [[nodiscard]] uint64_t ContentRevision() const noexcept
    {
        return m_contentRevision;
    }

    [[nodiscard]] uint64_t MeshMaterialRevision() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->MeshMaterialRevision();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->MeshMaterialRevision();
        return m_meshMaterialRevision;
    }

    [[nodiscard]] uint64_t PoseRevision() const noexcept
    {
        return m_poseRevision;
    }

    [[nodiscard]] uint64_t PoseBindingRevision() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->PoseBindingRevision();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->PoseBindingRevision();
        return m_poseBindingRevision;
    }

    [[nodiscard]] bool HasUniformDevicePose() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->HasUniformDevicePose();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->HasUniformDevicePose();
        return m_hasUniformDevicePose;
    }

    [[nodiscard]] const std::vector<std::shared_ptr<const RenderPoseValue>> &DevicePoseValues() const noexcept
    {
        if (m_sourceFrame)
            return m_sourceFrame->DevicePoseValues();
        if (m_unchangedGeometryOwner)
            return m_unchangedGeometryOwner->DevicePoseValues();
        return m_devicePoseValues;
    }

    [[nodiscard]] uint64_t FrameRevision() const noexcept
    {
        return m_frameRevision;
    }

    [[nodiscard]] bool MatchesSource(uint64_t worldId, uint64_t structuralRevision) const noexcept
    {
        return m_worldId == worldId && m_structuralRevision == structuralRevision;
    }

  private:
    friend class RenderWorldSnapshot;
    friend class SceneRenderExtractor;
    friend class SceneRenderBridge;

    // A paused view can share a completed World, and a Scene camera can
    // in turn share that view. Both retain the original pose and UI owners.
    static std::shared_ptr<RenderWorldFrame> ShareSource(const std::shared_ptr<const RenderWorldFrame> &source);
    std::shared_ptr<const RenderWorldFrame> m_sourceFrame;
    // Non-physics render frames share immutable proxies and DrawCalls from the
    // latest geometry-producing frame instead of rescanning recycled pool slots.
    std::shared_ptr<const RenderWorldFrame> m_unchangedGeometryOwner;
    uint64_t m_meshBufferIdentity = 0;
    bool m_hasForcedBufferUpdate = false;
    bool m_hasUniformDevicePose = false;
    uint64_t m_poseBindingRevision = 0;
    std::vector<std::shared_ptr<const RenderPoseValue>> m_devicePoseValues;

    std::vector<RenderProxy> m_proxies;
    DrawCallResult m_drawCalls;
    std::shared_ptr<const RenderSurfaceRecords> m_surfaceRecords;
    RenderViewData m_primaryView;
    std::vector<RenderViewData> m_views;
    std::unordered_map<uint64_t, size_t> m_viewIndices;
    uint64_t m_completedWorldFrame = 0;
    PausedAuthorProvenance m_pausedAuthor;
    uint64_t m_simulationEpoch = 0;
    uint64_t m_activeSceneId = 0;
    uint64_t m_activeSceneRevision = 0;
    std::shared_ptr<const RenderLightingSource> m_lighting;
    uint64_t m_worldId = 0;
    uint64_t m_structuralRevision = 0;
    uint64_t m_transformRevision = 0;
    uint64_t m_rayTransformRevision = 0;
    uint64_t m_contentRevision = 0;
    uint64_t m_meshMaterialRevision = 0;
    uint64_t m_sourceContentRevision = 0;
    uint64_t m_sourceMeshMaterialRevision = 0;
    uint64_t m_poseRevision = 0;
    uint64_t m_ownedTransformRevision = 0;
    uint64_t m_ownedSourceContentRevision = 0;
    uint64_t m_ownedSourceMeshMaterialRevision = 0;
    uint64_t m_ownedPoseRevision = 0;
    uint64_t m_ownedPoseBindingRevision = 0;
    uint64_t m_frameRevision = 0;
};

/// Atomic immutable publication boundary between scene extraction and render
/// consumption. Older frames remain valid while a consumer owns an acquired
/// shared pointer. Reusable frames are recycled only after all consumers drop
/// them, avoiding both frame-sized copies and mutation of published state.
class RenderWorldSnapshot final
{
  public:
    RenderWorldSnapshot() = default;
    RenderWorldSnapshot(const RenderWorldSnapshot &) = delete;
    RenderWorldSnapshot &operator=(const RenderWorldSnapshot &) = delete;

    [[nodiscard]] std::shared_ptr<const RenderWorldFrame> Acquire() const noexcept
    {
        return std::atomic_load_explicit(&m_published, std::memory_order_acquire);
    }

    void Clear()
    {
        RenderWorldFrame &frame = BeginFrame(0, 0);
        frame.m_unchangedGeometryOwner.reset();
        frame.m_meshBufferIdentity = 0;
        frame.m_hasForcedBufferUpdate = false;
        frame.m_hasUniformDevicePose = false;
        frame.m_poseBindingRevision = 0;
        frame.m_devicePoseValues.clear();
        frame.m_proxies.clear();
        frame.m_drawCalls = {};
        frame.m_surfaceRecords.reset();
        frame.m_primaryView = {};
        frame.m_views.clear();
        frame.m_viewIndices.clear();
        frame.m_completedWorldFrame = 0;
        frame.m_pausedAuthor = {};
        frame.m_simulationEpoch = 0;
        frame.m_activeSceneId = 0;
        frame.m_activeSceneRevision = 0;
        frame.m_lighting.reset();
        frame.m_worldId = 0;
        frame.m_structuralRevision = 0;
        frame.m_transformRevision = 0;
        frame.m_rayTransformRevision = 0;
        frame.m_contentRevision = 0;
        frame.m_meshMaterialRevision = 0;
        frame.m_sourceContentRevision = 0;
        frame.m_sourceMeshMaterialRevision = 0;
        frame.m_poseRevision = 0;
        frame.m_ownedTransformRevision = 0;
        frame.m_ownedSourceContentRevision = 0;
        frame.m_ownedSourceMeshMaterialRevision = 0;
        frame.m_ownedPoseRevision = 0;
        frame.m_ownedPoseBindingRevision = 0;
        Publish();
    }

    [[nodiscard]] uint64_t WorldId() const noexcept
    {
        const auto frame = Acquire();
        return frame ? frame->WorldId() : 0;
    }

    [[nodiscard]] uint64_t StructuralRevision() const noexcept
    {
        const auto frame = Acquire();
        return frame ? frame->StructuralRevision() : 0;
    }

    [[nodiscard]] uint64_t ContentRevision() const noexcept
    {
        const auto frame = Acquire();
        return frame ? frame->ContentRevision() : 0;
    }

    [[nodiscard]] uint64_t FrameRevision() const noexcept
    {
        const auto frame = Acquire();
        return frame ? frame->FrameRevision() : m_frameRevision;
    }

    [[nodiscard]] bool IsPublished() const noexcept
    {
        return static_cast<bool>(Acquire());
    }

    [[nodiscard]] bool MatchesSource(uint64_t worldId, uint64_t structuralRevision) const noexcept
    {
        const auto frame = Acquire();
        return frame && frame->MatchesSource(worldId, structuralRevision);
    }

  private:
    friend class SceneRenderExtractor;
    friend class SceneRenderBridge;

    friend class SceneRenderer;

    // Renderer selection borrows a producer's immutable publication. Borrowed
    // frames must never enter this selector's writable recycle pool.
    void SelectPublication(std::shared_ptr<const RenderWorldFrame> frame)
    {
        std::atomic_store_explicit(&m_published, std::move(frame), std::memory_order_release);
    }

    void Reset()
    {
        SelectPublication(nullptr);
        m_writable.reset();
        m_recycled.clear();
        SetSurfaceWorld(0);
    }

    void SetSurfaceWorld(uint64_t worldId)
    {
        if (m_surfaceWorld == worldId)
            return;
        m_surfaceWorld = worldId;
        m_surfaceIds.clear();
        m_nextSurfaceId = 1;
    }

    [[nodiscard]] uint32_t SurfaceId(uint64_t rendererLifetime, uint32_t primitiveIndex)
    {
        // The lifetime generation is the original component identity, independent of sort order.
        const RenderDrawIdentity key{rendererLifetime, primitiveIndex, RenderDomain::SceneGeometry};
        const auto found = m_surfaceIds.find(key);
        if (found != m_surfaceIds.end())
            return found->second;
        // A frozen frame can still refer to any previously assigned slot.
        if (m_nextSurfaceId == 0)
            throw std::overflow_error("Render world exhausted its surface identifiers");
        const uint32_t id = m_nextSurfaceId;
        m_surfaceIds.emplace(key, id);
        ++m_nextSurfaceId;
        return id;
    }

    [[nodiscard]] RenderWorldFrame &BeginFrame(uint64_t worldId, uint64_t)
    {
        SetSurfaceWorld(worldId);
        // A frame in the recycle list is writable only when this publisher is
        // its sole owner. Consumers may retain any older publication freely.
        for (auto it = m_recycled.begin(); it != m_recycled.end(); ++it) {
            if (it->use_count() != 1)
                continue;
            m_writable = std::move(*it);
            m_recycled.erase(it);
            break;
        }
        if (!m_writable)
            m_writable = std::make_shared<RenderWorldFrame>();

        m_writable->m_frameRevision = ++m_frameRevision;
        return *m_writable;
    }

    [[nodiscard]] RenderWorldFrame &WritableFrame() noexcept
    {
        return *m_writable;
    }

    void Publish()
    {
        if (!m_writable)
            return;
        const auto worldId = m_writable->WorldId();
        const auto structuralRevision = m_writable->StructuralRevision();
        std::shared_ptr<const RenderWorldFrame> next = std::move(m_writable);
        auto previous = std::atomic_exchange_explicit(&m_published, std::move(next), std::memory_order_acq_rel);
        if (previous && previous->MatchesSource(worldId, structuralRevision)) {
            m_recycled.push_back(std::const_pointer_cast<RenderWorldFrame>(std::move(previous)));
        } else {
            // A retired view can share an older frame's geometry. Drop the
            // pool's references across a layout change so idle views do not
            // keep old geometry alive after their consumers release it.
            m_recycled.clear();
        }

        // Do not retain an unbounded number of frames when a slow consumer
        // intentionally keeps historical publications alive.
        if (m_recycled.size() > 8) {
            m_recycled.erase(m_recycled.begin(), m_recycled.begin() + static_cast<ptrdiff_t>(m_recycled.size() - 8));
        }
    }

    mutable std::shared_ptr<const RenderWorldFrame> m_published;
    std::shared_ptr<RenderWorldFrame> m_writable;
    std::vector<std::shared_ptr<RenderWorldFrame>> m_recycled;
    uint64_t m_frameRevision = 0;
    uint64_t m_surfaceWorld = 0;
    uint32_t m_nextSurfaceId = 1;
    std::unordered_map<RenderDrawIdentity, uint32_t, RenderDrawIdentityHash> m_surfaceIds;
};

} // namespace infernux
