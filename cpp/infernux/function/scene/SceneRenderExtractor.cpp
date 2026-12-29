#include "SceneRenderExtractor.h"
#include "SceneManager.h"
#include "SkinnedMeshRenderer.h"
#include "physics/PhysicsWorld.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <core/threading/JobSystem.h>
#include <core/types/ColorSpace.h>
#include <cstring>
#include <function/renderer/RenderInstanceHistory.h>
#include <function/renderer/RenderSurfaceRecords.h>
#include <function/renderer/SunSky.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/Light.h>
#include <function/scene/LightingData.h>
#include <glm/gtc/matrix_transform.hpp>
#include <memory>
#include <stdexcept>

namespace infernux
{

namespace
{
SceneRenderExtractor::PrepareMaterial prepareMaterial;

// All sources live in the extractor's material list for this synchronous
// pass. Nested extraction gets its own set, including on exception unwinding.
struct MeshProgramPreparation
{
    static thread_local MeshProgramPreparation *current;
    MeshProgramPreparation *previous = current;
    const InxMaterial *author = nullptr;
    std::unordered_map<const ShaderProgramArtifact *, const InxMaterial *> validated;

    MeshProgramPreparation()
    {
        current = this;
    }
    ~MeshProgramPreparation()
    {
        current = previous;
    }

    void Prepare(const std::shared_ptr<InxMaterial> &material)
    {
        author = material.get();
        prepareMaterial(material);
        author = nullptr;
        // Rejected authors keep an earlier display publication separately.
        // Only an actual successful selection can validate another material.
        const auto &program = material->GetSelectedShaderArtifact();
        if (program && !material->IsRenderPublication())
            validated.try_emplace(program.get(), material.get());
    }
};
thread_local MeshProgramPreparation *MeshProgramPreparation::current = nullptr;

bool SameVertexBufferPublication(const rhi::ComputeBuffer *live, const rhi::ComputeBuffer *frozen)
{
    if (!live || !frozen)
        return live == frozen;
    const auto &a = live->GetDesc();
    const auto &b = frozen->GetDesc();
    return live->GetAllocation() == frozen->GetAllocation() && a.elementCount == b.elementCount &&
           a.scalarType == b.scalarType && a.lanes == b.lanes;
}

bool SameRayTransforms(const DrawCallResult &previous, const DrawCallResult &current)
{
    return std::equal(previous.drawCalls.begin(), previous.drawCalls.end(), current.drawCalls.begin(),
                      current.drawCalls.end(), [](const DrawCall &a, const DrawCall &b) {
                          return a.surfaceId == b.surfaceId && a.worldMatrix == b.worldMatrix;
                      });
}

std::shared_ptr<const RenderSurfaceRecords>
CaptureSurfaceRecords(const DrawCallResult &geometry, const std::shared_ptr<const RenderSurfaceRecords> &previous)
{
    uint32_t lastSurface = 0;
    for (const auto &draw : geometry.drawCalls)
        lastSurface = std::max(lastSurface, draw.surfaceId);
    std::vector<RenderSurfaceRecord> records(static_cast<size_t>(lastSurface) + 1);
    for (const auto &draw : geometry.drawCalls) {
        auto &record = records[draw.surfaceId];
        const auto *material = draw.material.get();
        const auto *program = material ? material->GetSelectedShaderArtifact().get() : nullptr;
        const auto object = PackGPUObjectId(draw.objectId);
        const auto mesh = PackGPUObjectId(draw.meshRuntimeVersion);
        const auto content = PackGPUObjectId(material ? material->GetVersion() : 0);
        const bool castsShadows = draw.castsShadows && (!program || program->FindVariant(ShaderCompileTarget::Shadow));
        record.lighting = {draw.layerMask, program ? program->deferredModel : 0u,
                           draw.receivesShadows && program && program->receivesShadows ? 1u : 0u,
                           castsShadows ? 1u : 0u};
        record.identity = {object.x, object.y, draw.identity.primitiveIndex, draw.materialSlot};
        record.revisions = {mesh.x, mesh.y, content.x, content.y};
    }
    if (previous && previous->Matches(records))
        return previous;
    return std::make_shared<const RenderSurfaceRecords>(std::move(records));
}

struct InlineMeshSnapshot
{
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

struct CpuRenderPose
{
    glm::mat4 render;
    glm::mat4 bounds;
};

std::optional<CpuRenderPose> ReadCpuRenderPose(MeshRenderer &renderer, Transform &transform, bool devicePose)
{
    if (devicePose && !renderer.RequiresCpuPoseForGeometry())
        return std::nullopt;
    const auto &world = transform.GetWorldMatrix();
    return CpuRenderPose{renderer.ResolveRenderWorldMatrix(world), renderer.ResolveBoundsWorldMatrix(world)};
}

glm::mat4 ReadDevicePoseTopologySeed(MeshRenderer &renderer, Transform &transform)
{
    // The ray TLAS uses the authored placement for its initial partition.
    // A GPU publication supplies the actual matrices and refits the bounds.
    const TransformECSStore::PhysicsPoseReadScope authored(transform.Store());
    return renderer.ResolveRenderWorldMatrix(transform.GetWorldMatrix());
}

std::shared_ptr<const InlineMeshSnapshot> CaptureInlineMesh(const MeshRenderer &renderer)
{
    auto owner = std::make_shared<InlineMeshSnapshot>();
    owner->vertices = renderer.GetInlineVertices();
    owner->indices = renderer.GetInlineIndices();
    return owner;
}

void CaptureOrReferenceInlineMesh(const MeshRenderer &renderer, const std::vector<Vertex> *&vertices,
                                  const std::vector<uint32_t> *&indices, std::shared_ptr<const void> &owner)
{
    if (renderer.HasSharedInlineMesh()) {
        // Primitive streams live in PrimitiveMeshes static storage. Retaining
        // the renderer's direct references avoids N identical allocations and
        // copies when a scene contains thousands of ordinary Cube objects.
        vertices = &renderer.GetInlineVertices();
        indices = &renderer.GetInlineIndices();
        owner = renderer.GetSharedInlineMeshOwner();
        return;
    }

    auto inlineOwner = CaptureInlineMesh(renderer);
    vertices = &inlineOwner->vertices;
    indices = &inlineOwner->indices;
    owner = std::move(inlineOwner);
}
} // namespace

void SceneRenderExtractor::CaptureDevicePoseInto(const MeshRenderer &renderer, RenderPoseBinding &out)
{
    const auto &poseBuf = renderer.GetPoseBuffer();
    if (!poseBuf) {
        if (out.value)
            out.value.reset();
        out.element = 0;
        out.continuity = 0;
        return;
    }
    const auto *source = poseBuf.get();
    if (source != m_lastPoseSource) {
        const auto [entry, inserted] = m_framePoseValues.try_emplace(source, PosePublication{poseBuf, {}});
        if (inserted) {
            entry->second.value = poseBuf->Acquire();
            const auto previous = m_previousPoseValues.find(source);
            if (previous == m_previousPoseValues.end() || previous->second.value != entry->second.value)
                ++m_poseRevision;
        }
        m_lastPoseSource = source;
        m_lastPoseValue = entry->second.value;
    }
    if (out.value.get() != m_lastPoseValue.get())
        out.value = m_lastPoseValue;
    out.element = renderer.m_poseElement;
    out.continuity = renderer.m_poseContinuity;
}

RenderPoseBinding SceneRenderExtractor::CaptureDevicePose(const MeshRenderer &renderer)
{
    RenderPoseBinding out;
    CaptureDevicePoseInto(renderer, out);
    return out;
}

size_t SceneRenderExtractor::ExtractEditorFrame(RenderWorldSnapshot &world, bool useActiveCameraCulling)
{
    (void)useActiveCameraCulling;
#if defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    world.Clear();
    m_sceneSources.clear();
    m_activeCamera = nullptr;
    m_visibleCount = 0;
    return 0;
#else
    SceneManager &manager = SceneManager::Instance();
    auto &authoring = manager.AuthoringWorld();
    const WorldExecutionScope ownerScope(&authoring);
    // Scene View reads the authoring World's registries and skeleton poses,
    // independently of the runtime World that most recently executed.
    manager.PublishSkeletonPoses();
    return ExtractSourceFrame(world, manager.GetEditorCameraController().GetCamera(), authoring.id, 0, 0,
                              Source::Editor);
#endif
}

void SceneRenderExtractor::SetMaterialPreparation(PrepareMaterial prepare)
{
    prepareMaterial = std::move(prepare);
}

bool SceneRenderExtractor::HasPreparedMeshProgram(const InxMaterial &material)
{
    const auto *batch = MeshProgramPreparation::current;
    const auto &program = material.GetSelectedShaderArtifact();
    if (!batch || batch->author != &material || !program)
        return false;
    const auto it = batch->validated.find(program.get());
    if (it == batch->validated.end())
        return false;
    const auto &first = *it->second;
    // A symbolic name and an unresolved path hint can share a stage key
    // while requiring different asset resolution.
    const auto sameSource = [](const ShaderAssetReference &a, const ShaderAssetReference &b) {
        return a == b && a.pathHint == b.pathHint;
    };
    return first.GetSelectedShaderArtifact() == program &&
           sameSource(first.GetVertShaderReference(), material.GetVertShaderReference()) &&
           sameSource(first.GetFragShaderReference(), material.GetFragShaderReference());
}

void SceneRenderExtractor::PrepareSceneMaterials(const Scene &scene)
{
    if (!prepareMaterial)
        return;
    const WorldExecutionScope scope(scene.GetRuntimeWorld());
    std::unordered_set<const InxMaterial *> prepared;
    const auto prepareOnce = [&](const std::shared_ptr<InxMaterial> &material) {
        if (material && prepared.insert(material.get()).second) {
            prepareMaterial(material);
        }
    };
    // A scene owns these bindings even when the object or camera is inactive.
    // Use the renderer's slot resolution so implicit and embedded materials
    // select exactly the same shader pair as the first draw.
    for (auto *object : scene.GetAllObjects()) {
        for (const auto &component : object->GetAllComponents()) {
            auto *renderer = dynamic_cast<MeshRenderer *>(component.get());
            if (!renderer)
                continue;
            const uint32_t count = std::max(1u, renderer->GetMaterialCount());
            for (uint32_t slot = 0; slot < count; ++slot)
                prepareOnce(renderer->GetEffectiveMaterial(slot));
        }
    }
    prepareOnce(scene.ResolveSkyboxMaterial());
}

size_t SceneRenderExtractor::ExtractCameraFrame(RenderWorldSnapshot &world, Camera *camera)
{
    if (!camera) {
        world.Clear();
        m_sceneSources.clear();
        m_visibleCount = 0;
        return 0;
    }
    auto *object = camera->GetGameObject();
    auto *scene = object ? object->GetScene() : nullptr;
    auto *owner = scene ? scene->GetRuntimeWorld() : nullptr;
    if (!owner)
        throw std::logic_error("Scene camera preview requires its camera's scene World");
    const WorldExecutionScope ownerScope(owner);
    SceneManager &manager = SceneManager::Instance();
    manager.PublishSkeletonPoses();
    return ExtractSourceFrame(world, camera, owner->id, 0, 0, Source::CameraPreview);
}

size_t SceneRenderExtractor::ExtractRuntimeFrame(RenderWorldSnapshot &publication, RuntimeWorld &world,
                                                 PausedAuthorProvenance pausedAuthor)
{
    WorldExecutionScope scope(&world);
    std::optional<PhysicsPresentationPoseReadScope> preparedReads;
    if (pausedAuthor.revision)
        preparedReads.emplace();
    Scene *scene = world.scenes.active;
    Camera *editorCamera = nullptr;
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    editorCamera = SceneManager::Instance().GetEditorCameraController().GetCamera();
#endif
    Camera *primary = scene ? scene->FindGameCamera(editorCamera) : nullptr;
    // The caller has already completed skeleton/transform publication. Do not
    // perform another simulation update or borrow a later Host's live state.
    return ExtractSourceFrame(publication, primary, world.id,
                              pausedAuthor.revision ? 0 : world.simulation.frameTime.frameCount,
                              world.simulation.simulationEpoch, Source::Runtime, pausedAuthor);
}

size_t SceneRenderExtractor::ExtractSourceFrame(RenderWorldSnapshot &publication, Camera *primary, uint64_t worldId,
                                                uint64_t completedWorldFrame, uint64_t simulationEpoch,
                                                Source sourceKind, PausedAuthorProvenance pausedAuthor)
{
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    const auto prepareStart = Clock::now();
#endif
    m_activeCamera = primary;
    SceneManager &manager = SceneManager::Instance();
    // Procedural rebuilds and material defaults can change source revisions.
    // Finish author preparation before selecting structural/content caches.
    const auto assetGraph = AssetDependencyGraph::Current();
    const uint64_t preStructure = manager.GetMeshRendererVersion();
    const uint64_t preMeshMaterial = manager.GetRenderMeshMaterialRevision();
    const uint64_t preRouting = InxMaterial::GetRoutingPublicationRevision();
    const bool canReuseMaterialList = !m_hasPrivateInlineMeshes && m_sourceWorldId == worldId &&
                                      m_cachedMaterialListStructure == preStructure &&
                                      m_cachedMaterialListContent == preMeshMaterial &&
                                      m_sourceRoutingRevision == preRouting && !m_sceneSources.empty();
    if (!canReuseMaterialList) {
        std::unordered_set<const InxMaterial *> prepared;
        prepared.reserve(m_cachedUniqueMaterials.size());
        m_cachedUniqueMaterials.clear();
        bool foundDynamicGeometry = false;
        bool foundPrivateInlineMeshes = false;
        bool foundSkinnedRenderers = false;
        bool foundDeviceVertexStreams = false;
        for (auto *renderer : manager.GetActiveMeshRenderers()) {
            if (!renderer || !renderer->IsEnabled())
                continue;
            auto *object = renderer->GetGameObject();
            if (!object || !object->IsActiveInHierarchy())
                continue;
            // Shared primitives (Cube, Sphere, ...) reference immutable engine
            // storage; every edit detaches them through a notified path. Only
            // private inline streams and skins can change without a revision.
            const bool privateInlineMesh = renderer->HasInlineMesh() && !renderer->HasSharedInlineMesh();
            const bool isSkinned =
                typeid(*renderer) != typeid(MeshRenderer) && dynamic_cast<SkinnedMeshRenderer *>(renderer) != nullptr;
            if (privateInlineMesh || isSkinned)
                foundDynamicGeometry = true;
            foundPrivateInlineMeshes |= privateInlineMesh;
            foundSkinnedRenderers |= isSkinned;
            renderer->EnsureProceduralGeometryCurrent();
            foundDeviceVertexStreams |= bool(renderer->GetVertexBuffer());
            for (uint32_t slot = 0, count = std::max(1u, renderer->GetMaterialCount()); slot < count; ++slot) {
                auto material = renderer->GetEffectiveMaterial(slot);
                if (material && prepared.insert(material.get()).second)
                    m_cachedUniqueMaterials.push_back(std::move(material));
            }
        }
        m_hasDynamicGeometryRenderers = foundDynamicGeometry;
        m_hasPrivateInlineMeshes = foundPrivateInlineMeshes;
        m_hasSkinnedRenderers = foundSkinnedRenderers;
        m_hasDeviceVertexStreams = foundDeviceVertexStreams;
    }
    if (sourceKind == Source::Runtime) {
        // A topology change often leaves all materials in use. Publish the
        // complete set before author callbacks, including on a cold collection.
        const size_t count = m_cachedUniqueMaterials.size();
        bool changed = m_observedMaterialKeys.size() != count;
        m_observedMaterialKeys.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const auto &key = m_cachedUniqueMaterials[i]->GetMaterialKey();
            if (m_observedMaterialKeys[i] != key) {
                m_observedMaterialKeys[i] = key;
                changed = true;
            }
        }
        if (changed) {
            m_observedMaterialAssets.clear();
            for (const auto &key : m_observedMaterialKeys)
                if (!key.empty())
                    m_observedMaterialAssets.insert(key);
        }
        manager.BeginPresentationAssetObservation(m_observedMaterialAssets);
    }
    {
        MeshProgramPreparation programs;
        for (const auto &material : m_cachedUniqueMaterials) {
            material->BindDependencyGraph(assetGraph);
            if (sourceKind != Source::Runtime)
                manager.ObservePresentationAsset(material->GetMaterialKey());
            if (prepareMaterial)
                programs.Prepare(material);
        }
    }
    if (!canReuseMaterialList) {
        m_cachedMaterialListStructure = manager.GetMeshRendererVersion();
        m_cachedMaterialListContent = manager.GetRenderMeshMaterialRevision();
    }
    const uint64_t sourceStructure = manager.GetMeshRendererVersion();
    const uint64_t sourceRouting = InxMaterial::GetRoutingPublicationRevision();
    if (m_sourceWorldId != worldId || m_sourceStructureRevision != sourceStructure ||
        m_sourceRoutingRevision != sourceRouting) {
        ++m_structurePublicationRevision;
        m_sourceWorldId = worldId;
        m_sourceStructureRevision = sourceStructure;
        m_sourceRoutingRevision = sourceRouting;
    }
    const uint64_t currentVersion = m_structurePublicationRevision;
    const uint64_t transformRevision = manager.GetRenderTransformRevision();
    const uint64_t contentRevision = manager.GetRenderContentRevision();
    const uint64_t meshMaterialSourceRevision = manager.GetRenderMeshMaterialRevision();
    const auto previous = publication.Acquire();
    RenderWorldFrame &frame = publication.BeginFrame(worldId, currentVersion);
    auto borrowedGeometry = std::move(frame.m_unchangedGeometryOwner);
    CaptureViews(frame, primary, sourceKind == Source::Editor);
    const auto *activeScene = manager.GetActiveScene();
    frame.m_activeSceneId = activeScene ? activeScene->GetWorldId() : 0;
    frame.m_activeSceneRevision = activeScene ? activeScene->GetTemporalDiscontinuityRevision() : 0;
    frame.m_completedWorldFrame = completedWorldFrame;
    frame.m_pausedAuthor = pausedAuthor;
    frame.m_simulationEpoch = simulationEpoch;
    for (auto &view : frame.m_views) {
        view.worldId = worldId;
        view.completedWorldFrame = completedWorldFrame;
        view.pausedAuthor = pausedAuthor;
        view.simulationEpoch = simulationEpoch;
    }
    if (const auto *primaryView = primary ? frame.FindView(primary->GetComponentID()) : nullptr)
        frame.m_primaryView = *primaryView;
    m_framePoseValues.clear();
    m_lastPoseSource = nullptr;
    m_lastPoseValue.reset();

    // Explicit pose buffers can publish without changing an object's Transform.
    // Check each distinct source once before reusing a captured render frame.
    const bool unchangedPoseInputs =
        !m_hasDynamicGeometryRenderers &&
        std::all_of(m_previousPoseValues.begin(), m_previousPoseValues.end(), [](const auto &entry) {
            const auto source = entry.second.source.lock();
            return source && source->Acquire() == entry.second.value;
        });

    // Sharing an immutable owner avoids rescanning recycled geometry frames.
    bool previousTransformsMatch = previous && previous->TransformRevision() == transformRevision;
    if (!previousTransformsMatch && previous && previous->MatchesSource(worldId, currentVersion) &&
        previous->SimulationEpoch() == simulationEpoch && unchangedPoseInputs && !m_hasSkinnedRenderers &&
        !m_hasPrivateInlineMeshes && m_nonPoseRenderableIndicesValid && !m_previousPoseValues.empty() &&
        m_nonPoseRenderableIndices.size() * 8 <= m_sceneSources.size()) {
        const auto &prevOwner = previous->m_unchangedGeometryOwner ? *previous->m_unchangedGeometryOwner : *previous;
        const auto &prevProxies = prevOwner.Proxies();
        if (prevProxies.size() == m_sceneSources.size()) {
            previousTransformsMatch = true;
            for (const size_t idx : m_nonPoseRenderableIndices) {
                const SceneRenderSource &src = m_sceneSources[idx];
                MeshRenderer *mr = src.meshRenderer;
                Transform *tf = src.transform;
                if (!mr || !tf || mr->GetPoseBuffer() || (mr->HasInlineMesh() && !mr->HasSharedInlineMesh()) ||
                    mr->HasRawMeshBufferDirty()) {
                    previousTransformsMatch = false;
                    break;
                }
                const uint64_t cachedSerial = prevProxies[idx].cache.lastWorldMatrixSerial;
                if (cachedSerial == 0 || tf->Store().GetWorldMatrixDirty(tf->GetECSHandle()) ||
                    cachedSerial != tf->GetWorldMatrixSerial()) {
                    previousTransformsMatch = false;
                    break;
                }
            }
        }
    }
    bool canSharePreviousGeometry =
        previous && unchangedPoseInputs && previous->MatchesSource(worldId, currentVersion) &&
        previous->SimulationEpoch() == simulationEpoch && previousTransformsMatch &&
        previous->m_sourceContentRevision == contentRevision && contentRevision == m_sourceContentRevision &&
        previous->m_sourceMeshMaterialRevision == meshMaterialSourceRevision &&
        meshMaterialSourceRevision == m_sourceMeshMaterialRevision && m_parameterPublications.empty() &&
        // An implicit material on an unassigned submesh must also be validated.
        m_cachedUniqueMaterials.size() == m_lastMaterialPublications.size();
    if (canSharePreviousGeometry && m_hasDeviceVertexStreams) {
        canSharePreviousGeometry = std::all_of(m_sceneSources.begin(), m_sceneSources.end(), [](const auto &source) {
            return SameVertexBufferPublication(source.meshRenderer->GetVertexBuffer().get(),
                                               source.vertexPublication.get());
        });
    }
    if (canSharePreviousGeometry) {
        for (const auto &mat : m_cachedUniqueMaterials) {
            auto prev = m_lastMaterialPublications.find(mat.get());
            if (prev == m_lastMaterialPublications.end()) {
                canSharePreviousGeometry = false;
                break;
            }
            auto locked = prev->second.value.lock();
            if (!locked || mat->CaptureRenderPublication() != locked) {
                canSharePreviousGeometry = false;
                break;
            }
        }
    }

    if (canSharePreviousGeometry) {
        const auto rootOwner = previous->m_unchangedGeometryOwner ? previous->m_unchangedGeometryOwner : previous;
        frame.m_unchangedGeometryOwner = rootOwner;
        CaptureLighting(frame);
        frame.m_worldId = worldId;
        frame.m_structuralRevision = currentVersion;
        frame.m_transformRevision = transformRevision;
        frame.m_contentRevision = m_contentPublicationRevision;
        // MeshMaterialRevision() follows the borrowed owner. Leave the local
        // revision attached to this slot's own draw records until reuse.
        frame.m_sourceContentRevision = contentRevision;
        frame.m_sourceMeshMaterialRevision = meshMaterialSourceRevision;
        frame.m_poseRevision = m_poseRevision;
        frame.m_rayTransformRevision = rootOwner->RayTransformRevision();
        m_visibleCount = rootOwner->Proxies().size();
        publication.Publish();
        return m_visibleCount;
    }

    // A layout change retires every slot in the recycle pool. A new slot
    // can start from the last frozen draw list for this layout, just as if
    // it had borrowed that geometry from an unchanged frame. The lists
    // are copied before any transform, palette or material is patched.
    const bool seedLayout = !borrowedGeometry && !frame.MatchesSource(worldId, currentVersion) &&
                            !m_hasDynamicGeometryRenderers && canReuseMaterialList && previous &&
                            previous->MatchesSource(worldId, currentVersion) &&
                            previous->SimulationEpoch() == simulationEpoch && !previous->HasForcedBufferUpdate() &&
                            previous->m_sourceMeshMaterialRevision == meshMaterialSourceRevision &&
                            m_observedMeshBufferDirtyRevision == MeshRenderer::GetGlobalMeshBufferDirtyRevision() &&
                            previous->Proxies().size() == m_sceneSources.size();
    if (seedLayout)
        borrowedGeometry = previous->m_unchangedGeometryOwner ? previous->m_unchangedGeometryOwner : previous;
    if (borrowedGeometry) {
        if (borrowedGeometry->MatchesSource(worldId, currentVersion)) {
            const bool canReuseOwnedStorage =
                !m_hasDynamicGeometryRenderers && !borrowedGeometry->HasForcedBufferUpdate() &&
                frame.MatchesSource(worldId, currentVersion) &&
                frame.m_proxies.size() == borrowedGeometry->Proxies().size() &&
                frame.m_drawCalls.drawCalls.size() == borrowedGeometry->DrawCalls().drawCalls.size() &&
                frame.m_ownedSourceContentRevision == borrowedGeometry->m_sourceContentRevision &&
                frame.m_ownedSourceMeshMaterialRevision == borrowedGeometry->m_sourceMeshMaterialRevision &&
                frame.m_meshMaterialRevision == borrowedGeometry->MeshMaterialRevision() &&
                frame.m_ownedPoseBindingRevision == borrowedGeometry->PoseBindingRevision();
            if (canReuseOwnedStorage) {
                frame.m_surfaceRecords = borrowedGeometry->SurfaceRecords();
                frame.m_meshBufferIdentity = borrowedGeometry->MeshBufferIdentity();
                frame.m_hasForcedBufferUpdate = false;
                frame.m_hasUniformDevicePose = borrowedGeometry->HasUniformDevicePose();
                frame.m_devicePoseValues = borrowedGeometry->DevicePoseValues();
                frame.m_transformRevision = frame.m_ownedTransformRevision;
                frame.m_sourceContentRevision = frame.m_ownedSourceContentRevision;
                frame.m_sourceMeshMaterialRevision = frame.m_ownedSourceMeshMaterialRevision;
                frame.m_poseRevision = frame.m_ownedPoseRevision;
                frame.m_poseBindingRevision = frame.m_ownedPoseBindingRevision;
            } else {
                frame.m_proxies = borrowedGeometry->Proxies();
                frame.m_drawCalls = borrowedGeometry->DrawCalls();
                frame.m_surfaceRecords = borrowedGeometry->SurfaceRecords();
                frame.m_meshMaterialRevision = borrowedGeometry->MeshMaterialRevision();
                frame.m_meshBufferIdentity = borrowedGeometry->MeshBufferIdentity();
                frame.m_hasForcedBufferUpdate = borrowedGeometry->HasForcedBufferUpdate();
                frame.m_hasUniformDevicePose = borrowedGeometry->HasUniformDevicePose();
                frame.m_poseBindingRevision = borrowedGeometry->PoseBindingRevision();
                frame.m_ownedPoseBindingRevision = borrowedGeometry->PoseBindingRevision();
                frame.m_devicePoseValues = borrowedGeometry->DevicePoseValues();
                frame.m_transformRevision = borrowedGeometry->TransformRevision();
                frame.m_sourceContentRevision = borrowedGeometry->m_sourceContentRevision;
                frame.m_sourceMeshMaterialRevision = borrowedGeometry->m_sourceMeshMaterialRevision;
                frame.m_poseRevision = borrowedGeometry->PoseRevision();
                frame.m_ownedTransformRevision = borrowedGeometry->TransformRevision();
                frame.m_ownedSourceContentRevision = borrowedGeometry->m_sourceContentRevision;
                frame.m_ownedSourceMeshMaterialRevision = borrowedGeometry->m_sourceMeshMaterialRevision;
                frame.m_ownedPoseRevision = borrowedGeometry->PoseRevision();
            }
        } else {
            frame.m_structuralRevision = 0;
        }
    }

    const bool fastPath =
        (seedLayout || frame.MatchesSource(worldId, currentVersion)) && frame.m_proxies.size() == m_sceneSources.size();
    const bool unchangedContentAndTransforms =
        fastPath && unchangedPoseInputs && frame.m_poseRevision == m_poseRevision &&
        transformRevision == frame.m_transformRevision && contentRevision == frame.m_sourceContentRevision &&
        meshMaterialSourceRevision == frame.m_sourceMeshMaterialRevision;
    if (fastPath) {
        if (!unchangedContentAndTransforms)
            UpdateCachedRenderableTransforms(frame);
        else
            m_visibleCount = frame.m_proxies.size();
    } else {
        CollectRenderables(frame);
        SortRenderables(frame);
        // A renderer can emit many submeshes. Budget the extra draws seen
        // last frame, but don't multiply one large mesh by a new population.
        const size_t count = frame.m_proxies.size();
        size_t expected = count;
        if (previous && previous->WorldId() == worldId && !previous->Proxies().empty()) {
            const size_t previousCount = previous->Proxies().size();
            const size_t previousDraws = previous->DrawCalls().drawCalls.size();
            if (previousDraws > previousCount && count >= previousCount / 2)
                expected += previousDraws - previousCount;
        }
        frame.m_drawCalls.drawCalls.reserve(expected);
        RebuildDrawCalls(frame, publication);
    }
    // A numeric material edit can publish new immutable draw data without
    // changing the renderer's slots. The latest publication can be current
    // while a recycled frame still holds an older material for the same slot.
    const bool currentDrawPublication = frame.m_meshMaterialRevision == m_meshMaterialPublicationRevision;
    const auto refreshParameterBlocks = [&] {
        if (contentRevision == frame.m_sourceContentRevision)
            return true;
        for (size_t i = 0; i < m_sceneSources.size(); ++i) {
            const auto *renderer = m_sceneSources[i].meshRenderer;
            // Zero means no block was ever published. After a clear the revision
            // stays nonzero so older slots also drop their obsolete bindings.
            if (renderer->m_parameterRevision == 0)
                continue;
            const auto &range = frame.m_proxies[i].cache;
            const auto end = range.drawCallStart + range.drawCallCount;
            for (size_t j = range.drawCallStart; j < end; ++j) {
                auto &draw = frame.m_drawCalls.drawCalls[j];
                const auto block = renderer->GetParameterBlock(draw.materialSlot);
                if (block && !block->buffers.empty())
                    return false; // Buffer allocations must be frozen by the full capture.
                if (draw.parameterBlock != block)
                    draw.parameterBlock = block;
            }
        }
        return true;
    };
    const bool reuseMaterialBindings =
        fastPath && canReuseMaterialList && meshMaterialSourceRevision == m_sourceMeshMaterialRevision &&
        meshMaterialSourceRevision == frame.m_sourceMeshMaterialRevision && m_parameterPublications.empty() &&
        m_nextMaterialProxy.size() == frame.m_proxies.size() &&
        m_nextMaterialDraw.size() == frame.m_drawCalls.drawCalls.size() &&
        std::all_of(m_lastMaterialPublications.begin(), m_lastMaterialPublications.end(),
                    [&](const auto &entry) {
                        const auto index = entry.second.sourceIndex;
                        return index < m_cachedUniqueMaterials.size() &&
                               entry.first == m_cachedUniqueMaterials[index].get() && !entry.first->IsDeleted();
                    }) &&
        refreshParameterBlocks();
    // A GPU stream can publish new storage without changing transforms or component properties.
    const bool meshPublicationsChanged =
        (!reuseMaterialBindings || m_hasDeviceVertexStreams) && CaptureMeshPublications(frame);
    if (reuseMaterialBindings)
        RefreshMaterialPublications(frame);
    else
        CaptureMaterialPublications(frame, !fastPath);
    CaptureLighting(frame);
    // Fresh/recycled frame storage may need rebuilding with an unchanged
    // source. Only source identity or actual publications advance its revision.
    const bool sourceChanged = !previous || !previous->MatchesSource(worldId, currentVersion);
    const bool meshMaterialChanged = sourceChanged || m_sourceMeshMaterialRevision != meshMaterialSourceRevision ||
                                     m_materialAssetPublicationsChanged || meshPublicationsChanged;
    if (meshMaterialChanged) {
        ++m_meshMaterialPublicationRevision;
        m_sourceMeshMaterialRevision = meshMaterialSourceRevision;
    }
    const bool contentChanged =
        meshMaterialChanged || m_sourceContentRevision != contentRevision || m_materialPublicationsChanged;
    if (contentChanged) {
        ++m_contentPublicationRevision;
        m_sourceContentRevision = contentRevision;
    }
    if (!m_surfaceRecords || m_surfaceStructureRevision != currentVersion || meshMaterialChanged) {
        m_surfaceRecords = CaptureSurfaceRecords(frame.m_drawCalls, m_surfaceRecords);
        m_surfaceStructureRevision = currentVersion;
    }
    if (!fastPath || !currentDrawPublication || meshMaterialChanged || frame.m_meshBufferIdentity == 0) {
        uint64_t identity = 1469598103934665603ULL;
        bool forcedUpdate = false;
        auto mix = [&](uint64_t value) {
            identity ^= value;
            identity *= 1099511628211ULL;
        };
        for (const DrawCall &dc : frame.m_drawCalls.drawCalls) {
            mix(dc.objectId);
            mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dc.meshVertices)));
            mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dc.meshIndices)));
            mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dc.meshVertexBuffer.get())));
            mix(std::hash<std::string>{}(dc.meshAssetGuid));
            mix(dc.meshRuntimeVersion);
            mix(dc.meshUsesDetachedStorage);
            mix(static_cast<uint64_t>(dc.meshIndexFormat));
            mix(static_cast<uint64_t>(dc.meshGeometryView));
            forcedUpdate = forcedUpdate || dc.forceBufferUpdate;
        }
        frame.m_meshBufferIdentity = identity;
        frame.m_hasForcedBufferUpdate = forcedUpdate;
    }
    if (!unchangedContentAndTransforms) {
        frame.m_devicePoseValues.clear();
        frame.m_devicePoseValues.reserve(m_framePoseValues.size());
        for (const auto &[src, pub] : m_framePoseValues) {
            (void)src;
            if (pub.value)
                frame.m_devicePoseValues.push_back(pub.value);
        }
        frame.m_hasUniformDevicePose = frame.m_devicePoseValues.size() == 1 && m_uniformPoseContinuity;
        frame.m_poseBindingRevision = m_poseBindingRevision;
        frame.m_ownedPoseBindingRevision = m_poseBindingRevision;
    }
    frame.m_surfaceRecords = m_surfaceRecords;
    frame.m_worldId = worldId;
    frame.m_structuralRevision = currentVersion;
    frame.m_transformRevision = transformRevision;
    frame.m_contentRevision = m_contentPublicationRevision;
    frame.m_meshMaterialRevision = m_meshMaterialPublicationRevision;
    frame.m_sourceContentRevision = contentRevision;
    frame.m_sourceMeshMaterialRevision = meshMaterialSourceRevision;
    frame.m_poseRevision = m_poseRevision;
    frame.m_ownedTransformRevision = transformRevision;
    frame.m_ownedSourceContentRevision = contentRevision;
    frame.m_ownedSourceMeshMaterialRevision = meshMaterialSourceRevision;
    frame.m_ownedPoseRevision = m_poseRevision;
    // Dirty Transform notifications can include writes that cancel before
    // extraction. Keep the ray publication for an identical captured pose.
    frame.m_rayTransformRevision = transformRevision;
    if (previous && previous->MatchesSource(worldId, currentVersion) &&
        previous->SimulationEpoch() == simulationEpoch &&
        previous->MeshMaterialRevision() == frame.m_meshMaterialRevision &&
        previous->PoseRevision() == frame.m_poseRevision &&
        (previous->TransformRevision() == transformRevision ||
         SameRayTransforms(previous->DrawCalls(), frame.m_drawCalls)))
        frame.m_rayTransformRevision = previous->RayTransformRevision();
    if (!unchangedContentAndTransforms)
        m_previousPoseValues.swap(m_framePoseValues);
#if INFERNUX_FRAME_PROFILE
    m_profileSnapshot.prepareMs += std::chrono::duration<double, std::milli>(Clock::now() - prepareStart).count();
    m_profileSnapshot.prepareCalls += 1.0;
    m_profileSnapshot.prepareFastCalls += fastPath ? 1.0 : 0.0;
    m_profileSnapshot.prepareSlowCalls += fastPath ? 0.0 : 1.0;
    m_profileSnapshot.renderables += static_cast<double>(frame.m_proxies.size());
    m_profileSnapshot.visible += static_cast<double>(m_visibleCount);
#endif
    publication.Publish();
    return m_visibleCount;
}
void SceneRenderExtractor::SetAspectRatio(float aspect)
{
    if (m_activeCamera) {
        m_activeCamera->UpdateAutomaticAspectRatio(aspect);
    }
}

RenderViewData SceneRenderExtractor::CaptureCameraView(const Camera &camera)
{
    RenderViewData view;
    // An empty raster viewport has no render consumer and may have zero aspect.
    // Reject it before asking the camera to construct a projection matrix.
    if (camera.GetPixelWidth() == 0 || camera.GetPixelHeight() == 0)
        return view;
    view.view = camera.GetViewMatrix();
    view.projection = camera.GetProjectionMatrix();
    view.viewProjection = view.projection * view.view;
    view.cullingMask = camera.GetCullingMask();
    view.cameraId = camera.GetComponentID();
    if (const auto *object = camera.GetGameObject()) {
        view.cameraObjectId = object->GetID();
        view.name = object->GetName();
        if (const auto *scene = object->GetScene()) {
            view.sceneWorldId = scene->GetWorldId();
            view.sceneName = scene->GetName();
        }
    }
    view.temporalHistoryRevision = camera.GetTemporalHistoryRevision();
    view.nearClip = camera.GetNearClip();
    view.farClip = camera.GetFarClip();
    view.depth = camera.GetDepth();
    view.rect = camera.GetRect();
    view.outputWidth = camera.GetOutputWidth();
    view.outputHeight = camera.GetOutputHeight();
    view.pixelWidth = camera.GetPixelWidth();
    view.pixelHeight = camera.GetPixelHeight();
    view.clearFlags = camera.GetClearFlags();
    view.backgroundColor = camera.GetBackgroundColor();
    view.dithering = camera.GetDithering();
    view.stopNaNs = camera.GetStopNaNs();
    view.invertCulling = camera.GetInvertCulling();
    view.renderToTexture = camera.GetRenderToTexture();
    view.renderOnDemand = camera.GetRenderOnDemand();
    view.wantsMemoryOutput = camera.WantsMemoryOutput();
    view.memoryOutputSize = camera.GetMemoryOutputSize();
    view.hasAuthoredTargetTexture = camera.HasTargetTexture();
    view.outputTextureGuid = camera.GetTargetTextureGuid();
    view.outputTexture = camera.GetOutputTexture();
    view.outputGeneration = view.outputTexture ? view.outputTexture->Acquire() : nullptr;
    view.valid = true;
    const auto cameraToWorld = camera.GetCameraToWorldMatrix();
    view.position = glm::vec3(cameraToWorld[3]);
    view.forward = glm::normalize(glm::vec3(cameraToWorld[2]));
    view.up = glm::normalize(glm::vec3(cameraToWorld[1]));
    return view;
}

void SceneRenderExtractor::CapturePrimaryView(RenderWorldFrame &frame, Camera *camera)
{
    frame.m_primaryView = camera ? CaptureCameraView(*camera) : RenderViewData{};
}

void SceneRenderExtractor::CaptureViews(RenderWorldFrame &frame, Camera *primary, bool includeEditorView)
{
    frame.m_views.clear();
    frame.m_viewIndices.clear();
    CapturePrimaryView(frame, primary);
    Camera *editorCamera = nullptr;
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    editorCamera = SceneManager::Instance().GetEditorCameraController().GetCamera();
#endif
    Scene *scene = SceneManager::Instance().GetActiveScene();
    const auto *gamePrimary = scene ? scene->FindGameCamera(editorCamera) : nullptr;
    const auto append = [&](Camera &camera, bool editor) {
        RenderViewData view = CaptureCameraView(camera);
        if (!view.valid)
            return;
        view.editorView = editor;
        view.isMainCamera = !editor && &camera == gamePrimary;
        frame.m_viewIndices.emplace(view.cameraId, frame.m_views.size());
        frame.m_views.push_back(std::move(view));
    };
    if (scene) {
        // Includes all loaded/persistent Scene cameras, deterministically
        // ordered by depth + component ID. Output cameras remain continuous.
        for (Camera *camera : scene->GetActiveGameCameras(editorCamera))
            append(*camera, false);
    }
    if (includeEditorView && editorCamera)
        append(*editorCamera, true);
    if (primary && !frame.FindView(primary->GetComponentID()))
        append(*primary, primary == editorCamera);
    if (const auto *captured = primary ? frame.FindView(primary->GetComponentID()) : nullptr)
        frame.m_primaryView = *captured;
}
namespace
{
bool SameLightingEnvironment(const SceneEnvironmentSettings &previous, const SceneEnvironmentSettings &current)
{
    return previous.skyboxMaterialGuid == current.skyboxMaterialGuid && previous.skyTopColor == current.skyTopColor &&
           previous.skyHorizonColor == current.skyHorizonColor && previous.skyGroundColor == current.skyGroundColor &&
           previous.skyExposure == current.skyExposure && previous.skySeason == current.skySeason &&
           previous.ambientSource == current.ambientSource && previous.ambientIntensity == current.ambientIntensity &&
           previous.ambientColor == current.ambientColor && previous.ambientSkyColor == current.ambientSkyColor &&
           previous.ambientEquatorColor == current.ambientEquatorColor &&
           previous.ambientGroundColor == current.ambientGroundColor;
}
} // namespace

void SceneRenderExtractor::CaptureLighting(RenderWorldFrame &frame)
{
    RenderLightingSource next;
    SceneManager &manager = SceneManager::Instance();
    next.lights = CaptureRenderLights();
    Scene *scene = manager.GetActiveScene();
    const SceneEnvironmentSettings environment = scene ? scene->GetEnvironment() : SceneEnvironmentSettings{};
    auto sourceSky =
        scene ? scene->ResolveSkyboxMaterial() : AssetRegistry::Instance().GetBuiltinMaterial("SkyboxProcedural");
    if (sourceSky) {
        sourceSky->BindDependencyGraph(AssetDependencyGraph::Current());
        manager.ObservePresentationAsset(sourceSky->GetMaterialKey());
    }
    if (sourceSky && prepareMaterial)
        prepareMaterial(sourceSky);
    auto capturedSky = sourceSky ? sourceSky->CaptureRenderPublication() : nullptr;
    const auto baseSky = capturedSky;
    if (m_lighting && m_baseSkybox == baseSky && SameLightingEnvironment(m_lightingEnvironment, environment) &&
        m_lighting->lights == next.lights) {
        const auto &panorama = m_lighting->environmentPanorama;
        if (!panorama || AssetRegistry::Instance().GetAssetContentGeneration(panorama->image.textureGuid) ==
                             panorama->image.contentGeneration) {
            // Reusing the lighting still subscribes this publication to its texture.
            if (panorama)
                manager.ObservePresentationAsset(panorama->image.textureGuid);
            frame.m_lighting = m_lighting;
            return;
        }
    }
    if (environment.skyboxMaterialGuid.empty() && sourceSky) {
        const auto previous = m_lighting ? m_lighting->skyboxMaterial : nullptr;
        const auto matchesColor = [&](const char *name, const glm::vec3 &color) {
            const auto *property = previous ? previous->GetProperty(name) : nullptr;
            return property && std::holds_alternative<glm::vec4>(property->value) &&
                   std::get<glm::vec4>(property->value) == glm::vec4(color, 1.0f);
        };
        const auto *exposure = previous ? previous->GetProperty("exposure") : nullptr;
        const auto *season = previous ? previous->GetProperty("season") : nullptr;
        const bool unchanged = m_baseSkybox == capturedSky && matchesColor("sky_top_color", environment.skyTopColor) &&
                               matchesColor("sky_horizon_color", environment.skyHorizonColor) &&
                               matchesColor("ground_color", environment.skyGroundColor) && exposure &&
                               std::holds_alternative<float>(exposure->value) &&
                               std::get<float>(exposure->value) == environment.skyExposure && season &&
                               std::holds_alternative<int>(season->value) &&
                               std::get<int>(season->value) == environment.skySeason;
        if (unchanged) {
            capturedSky = previous;
        } else {
            // A private authoring copy prepares this environment override;
            // published render values are then sealed through the same cache.
            auto authoredSky = sourceSky->Clone();
            authoredSky->SetColor("sky_top_color", glm::vec4(environment.skyTopColor, 1.0f));
            authoredSky->SetColor("sky_horizon_color", glm::vec4(environment.skyHorizonColor, 1.0f));
            authoredSky->SetColor("ground_color", glm::vec4(environment.skyGroundColor, 1.0f));
            authoredSky->SetFloat("exposure", environment.skyExposure);
            authoredSky->SetInt("season", environment.skySeason);
            capturedSky = authoredSky->CaptureRenderPublication();
        }
    }
    next.skyboxMaterial = capturedSky;

    // Sky light: the Sun's hour and the sky material's season (a Tiny Glade glade or its own colors).
    // Skies without these properties get the spring/summer glade over the default ground.
    const auto property = [&](const char *name) { return capturedSky ? capturedSky->GetProperty(name) : nullptr; };
    const auto skyColor = [&](const char *name, const glm::vec3 &fallback) {
        const auto *value = property(name);
        return inx::color::SrgbToLinear(value && std::holds_alternative<glm::vec4>(value->value)
                                            ? glm::vec3(std::get<glm::vec4>(value->value))
                                            : fallback);
    };
    const SceneEnvironmentSettings defaults;
    const auto *season = property("season");
    const auto *exposure = property("exposure");
    const bool hasSun = !next.lights.empty() && next.lights.front().sun;
    next.sky = EvaluateSkyLight(
        season && std::holds_alternative<int>(season->value)
            ? static_cast<SkySeason>(std::clamp(std::get<int>(season->value), 0, SkySeasonCount - 1))
            : SkySeason::Flowery,
        hasSun ? next.lights.front().timeOfDay : 12.0f, skyColor("sky_horizon_color", defaults.skyHorizonColor),
        skyColor("sky_top_color", defaults.skyTopColor), skyColor("ground_color", defaults.skyGroundColor));
    const float skyExposure =
        exposure && std::holds_alternative<float>(exposure->value) ? std::get<float>(exposure->value) : 1.0f;
    const float dayBrightness = SunSkyLuminance(glm::vec3(next.sky.tint));

    SceneLightCollector ambient;
    ambient.Clear();
    using AmbientSource = SceneEnvironmentSettings::AmbientSource;
    const auto ambientSource = static_cast<AmbientSource>(environment.ambientSource);
    const bool panoramicSky = capturedSky && capturedSky->GetFragShaderName() == "infernux/skybox/panoramic";
    if (ambientSource == AmbientSource::Color) {
        ambient.SetAmbientColor(environment.ambientColor, environment.ambientIntensity);
    } else if (ambientSource == AmbientSource::Gradient) {
        ambient.SetAmbientGradient(environment.ambientSkyColor, environment.ambientEquatorColor,
                                   environment.ambientGroundColor, environment.ambientIntensity);
    } else if (panoramicSky) {
        const auto &guid = capturedSky->GetTextureGuid("albedo_map");
        if (!guid.empty()) {
            manager.ObservePresentationAsset(guid);
            const auto tint = inx::color::SrgbToLinear(glm::vec3(capturedSky->GetColor("tint")));
            const float scale = skyExposure * std::max(0.0f, environment.ambientIntensity);
            const float turns = capturedSky->GetFloat("rotation") / 360.0f;
            next.environmentPanorama =
                RenderEnvironmentPanorama{{guid, AssetRegistry::Instance().GetAssetContentGeneration(guid)},
                                          glm::vec4(tint * scale, turns - std::floor(turns))};
        }
        ambient.SetAmbientGradient(glm::vec3(0.5f), glm::vec3(0.4f), glm::vec3(0.25f),
                                   environment.ambientIntensity * skyExposure);
    }
    const auto &values = ambient.GetLightingUBO();
    next.ambientSky = values.ambientSkyColor;
    next.ambientEquator = values.ambientEquatorColor;
    next.ambientGround = values.ambientGroundColor;
    const auto apply = [](glm::vec4 &color, const glm::vec4 &key) {
        color = glm::vec4(ApplySunSky(glm::vec3(color), key), color.w);
    };
    if (ambientSource == AmbientSource::Skybox && panoramicSky) {
        apply(next.ambientSky, next.sky.tint);
        apply(next.ambientEquator, next.sky.tint);
        apply(next.ambientGround, next.sky.tint);
    } else if (ambientSource == AmbientSource::Skybox) {
        // The sky dome's own light, without its night dimming.
        const float scale = skyExposure * std::max(0.0f, environment.ambientIntensity);
        next.ambientSky = glm::vec4(glm::vec3(next.sky.zenith) * scale, 1.0f);
        next.ambientEquator = glm::vec4(glm::vec3(next.sky.horizon) * scale, 1.0f);
        next.ambientGround = glm::vec4(glm::vec3(next.sky.ground) * scale, 1.0f);
    } else if (ambientSource == AmbientSource::Gradient && hasSun) {
        // Authored gradients follow the Sun's day as the sky does; the ground keeps its color.
        apply(next.ambientSky, next.sky.zenithTint);
        apply(next.ambientEquator, next.sky.tint);
        next.ambientGround = glm::vec4(glm::vec3(next.ambientGround) * dayBrightness, next.ambientGround.w);
    }
    if (!m_lighting || !next.SameValues(*m_lighting)) {
        next.sampling = m_lighting && next.lights == m_lighting->lights ? m_lighting->sampling
                                                                        : BuildLightSamplingDistribution(next.lights);
        next.generation = ++m_lightingGeneration;
        next.UpdateDiffuseHistory(m_lighting.get());
        m_lighting = std::make_shared<const RenderLightingSource>(std::move(next));
    }
    m_lightingEnvironment = environment;
    m_baseSkybox = baseSky;
    frame.m_lighting = m_lighting;
}
bool SceneRenderExtractor::CaptureMeshPublications(RenderWorldFrame &frame)
{
    bool changed = false;
    for (size_t index = 0; index < frame.m_proxies.size(); ++index) {
        auto &source = m_sceneSources[index];
        const auto &live = source.meshRenderer->GetVertexBuffer();
        auto &value = source.vertexPublication;
        if (!SameVertexBufferPublication(live.get(), value.get())) {
            value = live ? live->Freeze() : nullptr;
            changed = true;
        }
        const auto &range = frame.m_proxies[index].cache;
        const auto end = range.drawCallStart + range.drawCallCount;
        for (size_t draw = range.drawCallStart; draw < end; ++draw)
            frame.m_drawCalls.drawCalls[draw].meshVertexBuffer = value;
    }
    return changed;
}

void SceneRenderExtractor::RefreshMaterialPublications(RenderWorldFrame &frame)
{
    // A material can publish new constants, texture generations or buffer allocations
    // without rebinding a renderer. Resolve it once and patch just its consumers.
    const bool recycled = frame.m_meshMaterialRevision != m_meshMaterialPublicationRevision;
    m_materialAssetPublicationsChanged = false;
    for (auto &[material, binding] : m_lastMaterialPublications) {
        const auto value = material->CaptureRenderPublication();
        if (binding.value.lock() != value) {
            binding.value = value;
            m_materialAssetPublicationsChanged = true;
        } else if (!recycled) {
            continue;
        }

        // All uses of a given source share one immutable publication within a slot.
        // Its first consumer identifies whether this slot also needs the change.
        if (binding.firstProxy != SIZE_MAX && frame.m_proxies[binding.firstProxy].structural.renderMaterial != value) {
            for (size_t i = binding.firstProxy; i != SIZE_MAX; i = m_nextMaterialProxy[i]) {
                auto &proxy = frame.m_proxies[i].structural;
                proxy.renderMaterial = value;
                proxy.renderQueue = value->GetRenderQueue();
                proxy.materialSortKey = reinterpret_cast<uintptr_t>(value.get());
            }
        }
        if (binding.firstDraw != SIZE_MAX && frame.m_drawCalls.drawCalls[binding.firstDraw].material != value) {
            for (size_t i = binding.firstDraw; i != SIZE_MAX; i = m_nextMaterialDraw[i])
                frame.m_drawCalls.drawCalls[i].material = value;
        }
    }
    m_materialPublicationsChanged = m_materialAssetPublicationsChanged;
}

void SceneRenderExtractor::CaptureMaterialPublications(RenderWorldFrame &frame, bool collected)
{
    decltype(m_lastMaterialPublications) materials;
    materials.reserve(m_cachedUniqueMaterials.size());
    m_nextMaterialProxy.resize(frame.m_proxies.size());
    m_nextMaterialDraw.resize(frame.m_drawCalls.drawCalls.size());
    std::unordered_map<const RendererParameterBlock *, ParameterPublication> parameters;
    m_materialPublicationsChanged = false;
    m_materialAssetPublicationsChanged = false;
    const auto captureMaterial = [&](const std::shared_ptr<InxMaterial> &source,
                                     std::shared_ptr<InxMaterial> &target) -> MaterialPublication * {
        if (!source) {
            target.reset();
            return nullptr;
        }
        auto [entry, inserted] = materials.try_emplace(source.get());
        if (inserted) {
            target = source->CaptureRenderPublication();
            const auto previous = m_lastMaterialPublications.find(source.get());
            if (previous == m_lastMaterialPublications.end() || previous->second.value.lock() != target) {
                m_materialPublicationsChanged = true;
                m_materialAssetPublicationsChanged = true;
            }
            entry->second.value = target;
        } else {
            target = entry->second.value.lock();
        }
        return &entry->second;
    };
    const auto captureParameters = [&](const std::shared_ptr<const RendererParameterBlock> &source) {
        if (!source || source->buffers.empty())
            return source;
        if (const auto sameFrame = parameters.find(source.get()); sameFrame != parameters.end())
            return sameFrame->second.frozen;
        const auto previous = m_parameterPublications.find(source.get());
        auto frozen = previous == m_parameterPublications.end() ? nullptr : previous->second.frozen;
        bool unchanged = frozen && previous->second.source.lock() == source;
        for (const auto &[name, buffer] : source->buffers) {
            if (!unchanged)
                break;
            const auto found = frozen->buffers.find(name);
            unchanged = found != frozen->buffers.end() && bool(found->second) == bool(buffer) &&
                        (!buffer || found->second->GetAllocation() == buffer->GetAllocation());
        }
        if (!unchanged) {
            auto next = std::make_shared<RendererParameterBlock>(*source);
            for (auto &[name, buffer] : next->buffers)
                if (buffer && !buffer->GetAllocation()->IsGraphWritable())
                    buffer = buffer->Freeze();
            frozen = std::move(next);
            m_materialPublicationsChanged = true;
        }
        parameters.emplace(source.get(), ParameterPublication{source, frozen});
        return frozen;
    };
    const InxMaterial *lastSource = nullptr;
    MaterialPublication *primary = nullptr;
    for (size_t index = 0; index < frame.m_proxies.size(); ++index) {
        auto &proxy = frame.m_proxies[index];
        MeshRenderer *renderer = m_sceneSources[index].meshRenderer;
        // CollectRenderables already resolved slot zero to sort the new proxies.
        auto source = collected ? std::move(proxy.structural.renderMaterial) : renderer->GetEffectiveMaterial();
        if (primary && lastSource == source.get()) {
            // Adjacent proxies often use the same slot zero. The previous
            // proxy owns the publication, and map entries survive rehash.
            proxy.structural.renderMaterial = frame.m_proxies[index - 1].structural.renderMaterial;
        } else {
            primary = captureMaterial(source, proxy.structural.renderMaterial);
            lastSource = source.get();
        }
        if (primary) {
            m_nextMaterialProxy[index] = primary->firstProxy;
            primary->firstProxy = index;
        }
        proxy.structural.renderQueue =
            proxy.structural.renderMaterial ? proxy.structural.renderMaterial->GetRenderQueue() : 2000;
        proxy.structural.materialSortKey = reinterpret_cast<uintptr_t>(proxy.structural.renderMaterial.get());
        const size_t end =
            std::min(proxy.cache.drawCallStart + proxy.cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
        for (size_t drawIndex = proxy.cache.drawCallStart; drawIndex < end; ++drawIndex) {
            auto &draw = frame.m_drawCalls.drawCalls[drawIndex];
            MaterialPublication *binding = primary;
            if (draw.materialSlot == 0)
                draw.material = proxy.structural.renderMaterial;
            else
                binding = captureMaterial(renderer->GetEffectiveMaterial(draw.materialSlot), draw.material);
            if (binding) {
                m_nextMaterialDraw[drawIndex] = binding->firstDraw;
                binding->firstDraw = drawIndex;
            }
            if (renderer->m_parameterRevision != 0)
                draw.parameterBlock = captureParameters(renderer->GetParameterBlock(draw.materialSlot));
            else
                draw.parameterBlock.reset();
        }
    }
    // Some prepared slots are unused (filtered submeshes or no drawable geometry).
    // Only retain indices to sources owned by this extractor's prepared list.
    for (size_t i = 0; i < m_cachedUniqueMaterials.size(); ++i) {
        if (auto entry = materials.find(m_cachedUniqueMaterials[i].get()); entry != materials.end())
            entry->second.sourceIndex = i;
    }
    m_lastMaterialPublications.swap(materials);
    m_parameterPublications.swap(parameters);
}
void SceneRenderExtractor::CollectRenderables(RenderWorldFrame &frame)
{
    std::unordered_map<RenderDrawIdentity, std::shared_ptr<rhi::ComputeBuffer>, RenderDrawIdentityHash> vertexValues;
    if (m_hasDeviceVertexStreams) {
        for (auto &source : m_sceneSources)
            if (source.vertexPublication)
                vertexValues.emplace(source.identity, std::move(source.vertexPublication));
    }
    frame.m_proxies.clear();
    frame.m_drawCalls.drawCalls.clear();
    frame.m_drawCalls.combinedVertices.clear();
    frame.m_drawCalls.combinedIndices.clear();
    m_sceneSources.clear();
    m_allRenderersStatic = true;
    m_uniformPoseContinuity = true;
    ++m_poseBindingRevision;
    m_observedMeshBufferDirtyRevision = MeshRenderer::GetGlobalMeshBufferDirtyRevision();
    bool sawDevicePose = false;
    uint64_t expectedPoseContinuity = 0;

    Scene *activeScene = SceneManager::Instance().GetActiveScene();
    if (!activeScene)
        return;

    // Use the MeshRenderer registry — O(N) over active renderers only,
    // no GetAllObjects() tree walk, no dynamic_cast, no vector allocation.
    const auto &meshRenderers = SceneManager::Instance().GetActiveMeshRenderers();

    frame.m_proxies.reserve(meshRenderers.size());
    m_sceneSources.reserve(meshRenderers.size());

    // Pose readback and extraction consume the same active set. In particular,
    // avoid walking the parent chain of every mesh twice during a rebuild.
    const bool preparePoses =
        activeScene->GetPhysicsBackend() == PhysicsBackend::GPU && SceneManager::Instance().IsPlaying();
    std::vector<Transform *> cpuPoseTransforms;
    std::vector<MeshRenderer *> active;
    active.reserve(meshRenderers.size());
    if (preparePoses)
        cpuPoseTransforms.reserve(meshRenderers.size());
    for (MeshRenderer *renderer : meshRenderers) {
        if (!renderer || !renderer->IsEnabled())
            continue;
        auto *obj = renderer->GetGameObject();
        if (!obj || !obj->IsActiveInHierarchy())
            continue;
        active.push_back(renderer);
        if (preparePoses && (!renderer->GetPoseBuffer() || renderer->RequiresCpuPoseForGeometry()))
            cpuPoseTransforms.push_back(obj->GetTransform());
    }
    if (preparePoses)
        PhysicsWorld::Instance().PrepareCpuPoseReads(cpuPoseTransforms, true);

    for (MeshRenderer *renderer : active) {
        auto *obj = renderer->GetGameObject();
        const bool plainMesh = typeid(*renderer) == typeid(MeshRenderer);
        auto *skin = plainMesh ? nullptr : dynamic_cast<SkinnedMeshRenderer *>(renderer);
        if (!obj->IsStatic() || renderer->GetPoseBuffer() || skin)
            m_allRenderersStatic = false;

        uint32_t objectLayerBit = 1u << static_cast<uint32_t>(obj->GetLayer());

        auto devicePose = CaptureDevicePose(*renderer);
        const auto cpuPose = ReadCpuRenderPose(*renderer, *obj->GetTransform(), devicePose.HasValue());

        // Check if renderer has inline mesh, asset mesh, or mesh reference
        if (!renderer->HasMeshAsset() && !renderer->HasInlineMesh() && !renderer->GetMesh().IsValid())
            continue;

        if (skin && !skin->HasRuntimeSkinnedMesh())
            continue;
        auto &renderable = frame.m_proxies.emplace_back();
        renderable.frame.devicePose = std::move(devicePose);
        renderable.structural.objectId = obj->GetID();
        renderable.structural.layerMask = objectLayerBit;
        renderable.structural.isStatic = obj->IsStatic() && !renderer->GetPoseBuffer() && !skin;
        renderable.structural.identity = RenderProxyHandle::FromScene(obj->GetHandle(), renderer->GetHandle());
        if (cpuPose) {
            renderable.frame.worldMatrix = cpuPose->render;
            renderable.frame.boundsWorldMatrix = cpuPose->bounds;
        } else {
            renderable.frame.worldMatrix = ReadDevicePoseTopologySeed(*renderer, *obj->GetTransform());
        }
        renderable.structural.renderMaterial = renderer->GetEffectiveMaterial();
        renderable.structural.renderQueue =
            renderable.structural.renderMaterial ? renderable.structural.renderMaterial->GetRenderQueue() : 2000;
        renderable.structural.materialSortKey = reinterpret_cast<uintptr_t>(renderable.structural.renderMaterial.get());

        auto &source = m_sceneSources.emplace_back();
        source.identity = renderable.structural.identity.MakeDrawIdentity();
        if (!vertexValues.empty()) {
            if (const auto previous = vertexValues.find(source.identity); previous != vertexValues.end())
                source.vertexPublication = std::move(previous->second);
        }
        source.meshRenderer = renderer;
        source.transform = obj->GetTransform();
        source.skinnedRenderer = skin;
        source.cachedPlainMeshRenderer = plainMesh;
        source.cachedParameterRevision = renderer->m_parameterRevision;
        source.cachedPoseSource = renderer->GetPoseBuffer().get();
        source.cachedPoseElement = renderer->m_poseElement;
        source.cachedPoseContinuity = renderer->m_poseContinuity;
        renderable.cache.lastWorldMatrixSerial =
            (source.transform && !source.transform->Store().GetWorldMatrixDirty(source.transform->GetECSHandle()))
                ? source.transform->GetWorldMatrixSerial()
                : 0u;
        source.cachedIsStatic = renderable.structural.isStatic;
        if (source.cachedPoseSource) {
            if (!sawDevicePose) {
                sawDevicePose = true;
                expectedPoseContinuity = source.cachedPoseContinuity;
            } else if (source.cachedPoseContinuity != expectedPoseContinuity) {
                m_uniformPoseContinuity = false;
            }
        }
        if (renderer->HasInlineMesh()) {
            CaptureOrReferenceInlineMesh(*renderer, source.inlineVertices, source.inlineIndices,
                                         source.inlineMeshOwner);
            source.inlineMeshVersion = renderer->GetInlineMeshVersion();
        }

        // Get world-space bounding box for frustum culling — reuse the world matrix
        if (cpuPose) {
            glm::vec3 boundsMin, boundsMax;
            renderer->ComputeWorldBounds(cpuPose->bounds, boundsMin, boundsMax);
            renderable.frame.worldBounds = AABB(boundsMin, boundsMax);
        }
        // RenderWorld is shared by every camera. Visibility is intentionally
        // not stored here; each camera derives and caches its own renderer list.
        renderable.frame.visible = true;
    }

    m_visibleCount = frame.m_proxies.size();
}

void SceneRenderExtractor::UpdateCachedRenderableTransforms(RenderWorldFrame &frame)
{
    // Fast path: renderer set unchanged. Refresh transforms, bounds, and
    // cached draw calls in one O(N) pass. Culling is per-camera downstream.
    // Optimization: skip bounds recomputation and heavy draw-call patching
    // for objects whose world transform has not changed since last frame.
    m_visibleCount = 0;
    m_allRenderersStatic = true;
    const bool contentUnchanged = !m_hasPrivateInlineMeshes &&
                                  SceneManager::Instance().GetRenderContentRevision() == frame.m_sourceContentRevision;
    const bool meshMaterialUnchanged =
        !m_hasPrivateInlineMeshes &&
        SceneManager::Instance().GetRenderMeshMaterialRevision() == frame.m_sourceMeshMaterialRevision;
    const bool transformUnchanged = SceneManager::Instance().GetRenderTransformRevision() == frame.m_transformRevision;
    const uint64_t currentMeshDirtyRevision = MeshRenderer::GetGlobalMeshBufferDirtyRevision();

    // Reuse draw records when only the GPU RenderPoseBuffer has changed:
    // resolve live RenderPoseValue handles once from m_previousPoseValues without touching
    // scattered MeshRenderer* or Transform* heap objects.
    bool sparseNonPoseTransformsReady = transformUnchanged;
    if (!sparseNonPoseTransformsReady && contentUnchanged && meshMaterialUnchanged && !m_hasSkinnedRenderers &&
        m_nonPoseRenderableIndicesValid && m_nonPoseRenderableIndices.size() * 8 <= frame.m_proxies.size()) {
        sparseNonPoseTransformsReady = true;
        for (const size_t idx : m_nonPoseRenderableIndices) {
            SceneRenderSource &src = m_sceneSources[idx];
            MeshRenderer *mr = src.meshRenderer;
            Transform *tf = src.transform;
            if (!mr || !tf || mr->GetPoseBuffer() || (mr->HasInlineMesh() && !mr->HasSharedInlineMesh()) ||
                mr->HasRawMeshBufferDirty()) {
                sparseNonPoseTransformsReady = false;
                break;
            }
            auto &renderable = frame.m_proxies[idx];
            auto &frameData = renderable.frame;
            auto &cache = renderable.cache;
            if (frameData.devicePose.HasValue()) {
                sparseNonPoseTransformsReady = false;
                break;
            }
            renderable.structural.isStatic = mr->GetGameObject()->IsStatic();
            if (cache.lastWorldMatrixSerial != 0 && !tf->Store().GetWorldMatrixDirty(tf->GetECSHandle()) &&
                cache.lastWorldMatrixSerial == tf->GetWorldMatrixSerial()) {
                continue;
            }
            const auto cpuPose = ReadCpuRenderPose(*mr, *tf, false);
            cache.lastWorldMatrixSerial =
                !tf->Store().GetWorldMatrixDirty(tf->GetECSHandle()) ? tf->GetWorldMatrixSerial() : 0u;
            const glm::mat4 worldMat = cpuPose ? cpuPose->render : glm::mat4(1);
            const glm::mat4 boundsMat = cpuPose ? cpuPose->bounds : glm::mat4(1);
            const bool renderChanged = std::memcmp(&worldMat, &frameData.worldMatrix, sizeof(glm::mat4)) != 0;
            const bool boundsChanged = std::memcmp(&boundsMat, &frameData.boundsWorldMatrix, sizeof(glm::mat4)) != 0;
            if (!renderChanged && !boundsChanged)
                continue;
            if (boundsChanged) {
                const bool translationOnly =
                    std::memcmp(&boundsMat[0], &frameData.boundsWorldMatrix[0], sizeof(glm::vec4) * 3) == 0;
                const glm::vec3 delta = glm::vec3(boundsMat[3] - frameData.boundsWorldMatrix[3]);
                frameData.boundsWorldMatrix = boundsMat;
                if (translationOnly) {
                    frameData.worldBounds.min += delta;
                    frameData.worldBounds.max += delta;
                } else {
                    glm::vec3 bmin, bmax;
                    mr->ComputeWorldBounds(boundsMat, bmin, bmax);
                    frameData.worldBounds = AABB(bmin, bmax);
                }
            }
            if (renderChanged)
                frameData.worldMatrix = worldMat;
            frameData.visible = true;
            if (cache.drawCallCount > 0) {
                const size_t drawCallEnd =
                    std::min(cache.drawCallStart + cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
                const glm::mat4 drawWorldMat = mr->ResolveSubmeshWorldMatrix(worldMat);
                for (size_t dcIdx = cache.drawCallStart; dcIdx < drawCallEnd; ++dcIdx) {
                    DrawCall &dc = frame.m_drawCalls.drawCalls[dcIdx];
                    dc.isStatic = renderable.structural.isStatic;
                    dc.worldMatrix = drawWorldMat;
                    dc.worldBounds = frameData.worldBounds;
                    dc.frustumVisible = true;
                    dc.forceBufferUpdate = false;
                }
            }
        }
    }
    const bool canUseCachedPoseBindings = contentUnchanged && sparseNonPoseTransformsReady && !m_hasSkinnedRenderers &&
                                          currentMeshDirtyRevision == m_observedMeshBufferDirtyRevision &&
                                          !m_previousPoseValues.empty() &&
                                          std::all_of(m_previousPoseValues.begin(), m_previousPoseValues.end(),
                                                      [](const auto &entry) { return !entry.second.source.expired(); });
    if (canUseCachedPoseBindings) {
        for (const auto &[poseSrc, prevPub] : m_previousPoseValues) {
            auto locked = prevPub.source.lock();
            auto val = locked->Acquire();
            if (val != prevPub.value)
                ++m_poseRevision;
            m_framePoseValues.emplace(poseSrc, PosePublication{prevPub.source, std::move(val)});
        }
        const RenderPoseBuffer *singleSrc = m_framePoseValues.size() == 1 ? m_framePoseValues.begin()->first : nullptr;
        const auto singleVal = singleSrc ? m_framePoseValues.begin()->second.value : nullptr;
        if (singleSrc && m_uniformPoseContinuity && m_nonPoseRenderableIndicesValid &&
            m_nonPoseRenderableIndices.size() < frame.m_proxies.size() &&
            frame.m_ownedPoseBindingRevision == m_poseBindingRevision) {
            for (auto &proxy : frame.m_proxies) {
                if (proxy.frame.devicePose.value && proxy.frame.devicePose.value.get() != singleVal.get())
                    proxy.frame.devicePose.value = singleVal;
            }
            for (DrawCall &dc : frame.m_drawCalls.drawCalls) {
                if (dc.devicePose.value && dc.devicePose.value.get() != singleVal.get())
                    dc.devicePose.value = singleVal;
            }
            m_allRenderersStatic = false;
            m_visibleCount = frame.m_proxies.size();
            return;
        }
        for (size_t renderableIndex = 0; renderableIndex < frame.m_proxies.size(); ++renderableIndex) {
            auto &renderable = frame.m_proxies[renderableIndex];
            auto &frameData = renderable.frame;
            const auto &cache = renderable.cache;
            const SceneRenderSource &source = m_sceneSources[renderableIndex];
            if (source.cachedPoseSource) {
                const auto &poseVal = (source.cachedPoseSource == singleSrc)
                                          ? singleVal
                                          : m_framePoseValues.at(source.cachedPoseSource).value;
                if (frameData.devicePose.value.get() != poseVal.get())
                    frameData.devicePose.value = poseVal;
                frameData.devicePose.element = source.cachedPoseElement;
                frameData.devicePose.continuity = source.cachedPoseContinuity;
                renderable.structural.isStatic = false;
                m_allRenderersStatic = false;
                frameData.visible = true;
                const size_t drawCallEnd =
                    std::min(cache.drawCallStart + cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
                for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                    DrawCall &dc = frame.m_drawCalls.drawCalls[drawCallIndex];
                    if (dc.devicePose.value.get() != poseVal.get())
                        dc.devicePose.value = poseVal;
                    dc.devicePose.element = source.cachedPoseElement;
                    dc.devicePose.continuity = source.cachedPoseContinuity;
                    dc.isStatic = false;
                    dc.forceBufferUpdate = false;
                }
            } else {
                m_allRenderersStatic &= renderable.structural.isStatic;
                frameData.visible = true;
            }
            ++m_visibleCount;
        }
        return;
    }

    Scene *activeScene = SceneManager::Instance().GetActiveScene();
    const bool cpuPhysicsWorld = activeScene && activeScene->GetRuntimeWorld() &&
                                 activeScene->GetRuntimeWorld()->GetPhysicsBackend() == PhysicsBackend::CPU;

    if (cpuPhysicsWorld && contentUnchanged && !m_hasSkinnedRenderers &&
        currentMeshDirtyRevision == m_observedMeshBufferDirtyRevision && m_previousPoseValues.empty() &&
        frame.m_proxies.size() >= 1024 && JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
        if (auto *rw = activeScene->GetRuntimeWorld(); rw && rw->stores.transforms)
            rw->stores.transforms->SyncSceneWorldMatrices(activeScene);
        std::atomic<bool> sawUnexpectedPose{false};
        std::atomic<bool> allStatic{true};
        std::atomic<size_t> visibleTotal{0};
        const uint32_t totalCount = static_cast<uint32_t>(frame.m_proxies.size());
        JobSystem::Get().ParallelForChunks(
            totalCount, 512u,
            [&](uint32_t begin, uint32_t end) {
                size_t localVisible = 0;
                bool localAllStatic = true;
                for (uint32_t idx = begin; idx < end; ++idx) {
                    SceneRenderSource &source = m_sceneSources[idx];
                    MeshRenderer *mr = source.meshRenderer;
                    Transform *transform = source.transform;
                    if (!mr || !transform)
                        continue;
                    if (mr->GetPoseBuffer()) {
                        sawUnexpectedPose.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    auto &renderable = frame.m_proxies[idx];
                    auto &frameData = renderable.frame;
                    auto &cache = renderable.cache;
                    const bool poseAuthorityChanged = frameData.devicePose.HasValue();
                    if (poseAuthorityChanged)
                        frameData.devicePose = {};
                    if (source.cachedPoseSource != nullptr || source.cachedPoseElement != 0 ||
                        source.cachedPoseContinuity != 0) {
                        source.cachedPoseSource = nullptr;
                        source.cachedPoseElement = 0;
                        source.cachedPoseContinuity = 0;
                    }
                    renderable.structural.isStatic = mr->GetGameObject()->IsStatic();
                    localAllStatic &= renderable.structural.isStatic;
                    if (!poseAuthorityChanged && ((transformUnchanged && renderable.structural.isStatic) ||
                                                  (!mr->HasInlineMesh() && cache.lastWorldMatrixSerial != 0 &&
                                                   !transform->Store().GetWorldMatrixDirty(transform->GetECSHandle()) &&
                                                   cache.lastWorldMatrixSerial == transform->GetWorldMatrixSerial()))) {
                        frameData.visible = true;
                        ++localVisible;
                        continue;
                    }
                    const glm::mat4 &rawWorld = transform->GetWorldMatrix();
                    const glm::mat4 worldMatrix = mr->ResolveRenderWorldMatrix(rawWorld);
                    const glm::mat4 boundsWorldMatrix = mr->ResolveBoundsWorldMatrix(rawWorld);
                    cache.lastWorldMatrixSerial = transform->GetWorldMatrixSerial();
                    const bool renderTransformChanged =
                        poseAuthorityChanged ||
                        std::memcmp(&worldMatrix, &frameData.worldMatrix, sizeof(glm::mat4)) != 0;
                    const bool boundsTransformChanged =
                        poseAuthorityChanged ||
                        std::memcmp(&boundsWorldMatrix, &frameData.boundsWorldMatrix, sizeof(glm::mat4)) != 0;
                    if (boundsTransformChanged) {
                        const bool translationOnly =
                            !poseAuthorityChanged && std::memcmp(&boundsWorldMatrix[0], &frameData.boundsWorldMatrix[0],
                                                                 sizeof(glm::vec4) * 3) == 0;
                        const glm::vec3 translationDelta =
                            glm::vec3(boundsWorldMatrix[3] - frameData.boundsWorldMatrix[3]);
                        frameData.boundsWorldMatrix = boundsWorldMatrix;
                        if (translationOnly) {
                            frameData.worldBounds.min += translationDelta;
                            frameData.worldBounds.max += translationDelta;
                        } else {
                            glm::vec3 bmin, bmax;
                            mr->ComputeWorldBounds(boundsWorldMatrix, bmin, bmax);
                            frameData.worldBounds = AABB(bmin, bmax);
                        }
                    }
                    if (renderTransformChanged)
                        frameData.worldMatrix = worldMatrix;
                    frameData.visible = true;
                    if (cache.drawCallCount > 0 &&
                        (renderTransformChanged || boundsTransformChanged || poseAuthorityChanged)) {
                        const size_t drawCallEnd =
                            std::min(cache.drawCallStart + cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
                        const glm::mat4 drawWorldMatrix = mr->ResolveSubmeshWorldMatrix(worldMatrix);
                        for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                            DrawCall &dc = frame.m_drawCalls.drawCalls[drawCallIndex];
                            if (poseAuthorityChanged)
                                dc.devicePose = {};
                            dc.isStatic = renderable.structural.isStatic;
                            dc.worldMatrix = drawWorldMatrix;
                            dc.worldBounds = frameData.worldBounds;
                            dc.frustumVisible = true;
                            dc.forceBufferUpdate = false;
                        }
                    }
                    ++localVisible;
                }
                visibleTotal.fetch_add(localVisible, std::memory_order_relaxed);
                if (!localAllStatic)
                    allStatic.store(false, std::memory_order_relaxed);
            },
            JobDomain::Render, JobPriority::High);

        if (!sawUnexpectedPose.load(std::memory_order_relaxed)) {
            m_visibleCount = visibleTotal.load(std::memory_order_relaxed);
            m_allRenderersStatic = allStatic.load(std::memory_order_relaxed);
            m_uniformPoseContinuity = true;
            if (!m_nonPoseRenderableIndicesValid) {
                m_nonPoseRenderableIndices.resize(frame.m_proxies.size());
                for (size_t idx = 0; idx < frame.m_proxies.size(); ++idx)
                    m_nonPoseRenderableIndices[idx] = idx;
                m_nonPoseRenderableIndicesValid = true;
            }
            m_observedMeshBufferDirtyRevision = currentMeshDirtyRevision;
            return;
        }
        m_visibleCount = 0;
        m_allRenderersStatic = true;
    }
    bool anyPoseBindingChanged = false;
    bool sawDevicePose = false;
    uint64_t expectedPoseContinuity = 0;
    m_uniformPoseContinuity = true;

    for (size_t renderableIndex = 0; renderableIndex < frame.m_proxies.size(); ++renderableIndex) {
        auto &renderable = frame.m_proxies[renderableIndex];
        auto &frameData = renderable.frame;
        auto &cache = renderable.cache;
        SceneRenderSource &source = m_sceneSources[renderableIndex];
        MeshRenderer *mr = source.meshRenderer;
        if (!mr)
            continue;
        Transform *transform = source.transform;
        if (!transform)
            continue;

        const bool hadDevicePose = frameData.devicePose.HasValue();
        CaptureDevicePoseInto(*mr, frameData.devicePose);
        const auto *livePoseSource = mr->GetPoseBuffer().get();
        if (source.cachedPoseSource != livePoseSource || source.cachedPoseElement != frameData.devicePose.element ||
            source.cachedPoseContinuity != frameData.devicePose.continuity) {
            source.cachedPoseSource = livePoseSource;
            source.cachedPoseElement = frameData.devicePose.element;
            source.cachedPoseContinuity = frameData.devicePose.continuity;
            anyPoseBindingChanged = true;
        }
        if (livePoseSource) {
            if (!sawDevicePose) {
                sawDevicePose = true;
                expectedPoseContinuity = source.cachedPoseContinuity;
            } else if (source.cachedPoseContinuity != expectedPoseContinuity) {
                m_uniformPoseContinuity = false;
            }
        }
        const bool poseAuthorityChanged = hadDevicePose != frameData.devicePose.HasValue();
        const bool rendererContentUnchanged =
            contentUnchanged || (meshMaterialUnchanged && source.cachedPlainMeshRenderer && !mr->HasInlineMesh() &&
                                 source.cachedParameterRevision == mr->m_parameterRevision);

        // Reuse the draw records when only the GPU rigid-body pose handle changes.
        if (rendererContentUnchanged && !poseAuthorityChanged && frameData.devicePose.HasValue() &&
            !source.skinnedRenderer && (!mr->HasRawMeshBufferDirty() || !mr->ConsumeMeshBufferDirty())) {
            renderable.structural.isStatic = false;
            m_allRenderersStatic = false;
            frameData.visible = true;
            const size_t drawCallEnd =
                std::min(cache.drawCallStart + cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
            for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                DrawCall &dc = frame.m_drawCalls.drawCalls[drawCallIndex];
                if (dc.devicePose.value.get() != frameData.devicePose.value.get())
                    dc.devicePose.value = frameData.devicePose.value;
                dc.devicePose.element = frameData.devicePose.element;
                dc.devicePose.continuity = frameData.devicePose.continuity;
                dc.isStatic = false;
                dc.forceBufferUpdate = false;
            }
            ++m_visibleCount;
            continue;
        }

        if (rendererContentUnchanged && transformUnchanged && !poseAuthorityChanged &&
            !frameData.devicePose.HasValue() && renderable.structural.isStatic && !source.skinnedRenderer &&
            !mr->HasRawMeshBufferDirty()) {
            frameData.visible = true;
            ++m_visibleCount;
            continue;
        }

        if (cpuPhysicsWorld && rendererContentUnchanged && !poseAuthorityChanged && !frameData.devicePose.HasValue() &&
            !source.skinnedRenderer && !mr->HasRawMeshBufferDirty() && !mr->HasInlineMesh() &&
            cache.lastWorldMatrixSerial != 0 && !transform->Store().GetWorldMatrixDirty(transform->GetECSHandle()) &&
            cache.lastWorldMatrixSerial == transform->GetWorldMatrixSerial()) {
            m_allRenderersStatic &= renderable.structural.isStatic;
            frameData.visible = true;
            ++m_visibleCount;
            continue;
        }

        renderable.structural.isStatic =
            mr->GetGameObject()->IsStatic() && !source.skinnedRenderer && !frameData.devicePose.HasValue();
        m_allRenderersStatic &= renderable.structural.isStatic;

        const auto cpuPose = ReadCpuRenderPose(*mr, *transform, frameData.devicePose.HasValue());
        cache.lastWorldMatrixSerial =
            !transform->Store().GetWorldMatrixDirty(transform->GetECSHandle()) ? transform->GetWorldMatrixSerial() : 0u;
        const glm::mat4 worldMatrix = cpuPose ? cpuPose->render : frameData.worldMatrix;
        const glm::mat4 boundsWorldMatrix = cpuPose ? cpuPose->bounds : glm::mat4(1);

        // World-space resident vertices deliberately render with an identity
        // matrix, while their conservative bounds still follow the object's
        // Transform anchor. Track those two matrices independently so the
        // fast path cannot freeze culling, picking, or editor handles.
        const bool renderTransformChanged =
            poseAuthorityChanged || std::memcmp(&worldMatrix, &frameData.worldMatrix, sizeof(glm::mat4)) != 0;
        const bool boundsTransformChanged =
            poseAuthorityChanged ||
            std::memcmp(&boundsWorldMatrix, &frameData.boundsWorldMatrix, sizeof(glm::mat4)) != 0;
        const bool dynamicSkinBounds = source.skinnedRenderer && source.skinnedRenderer->HasRuntimeSkinnedMesh();
        const bool bufferDirty = mr->ConsumeMeshBufferDirty();
        const size_t cachedDrawCallEnd =
            std::min(cache.drawCallStart + cache.drawCallCount, frame.m_drawCalls.drawCalls.size());
        bool inlinePublicationChanged = false;
        if (mr->HasInlineMesh()) {
            const uint64_t version = mr->GetInlineMeshVersion();
            inlinePublicationChanged = source.inlineMeshVersion != version;
            for (size_t drawCallIndex = cache.drawCallStart;
                 !inlinePublicationChanged && drawCallIndex < cachedDrawCallEnd; ++drawCallIndex) {
                const DrawCall &draw = frame.m_drawCalls.drawCalls[drawCallIndex];
                inlinePublicationChanged = draw.meshRuntimeVersion != version;
            }
        }
        const bool geometryPublicationChanged = bufferDirty || inlinePublicationChanged;
        if (geometryPublicationChanged && mr->HasInlineMesh()) {
            CaptureOrReferenceInlineMesh(*mr, source.inlineVertices, source.inlineIndices, source.inlineMeshOwner);
            source.inlineMeshVersion = mr->GetInlineMeshVersion();
        }

        // Procedural meshes can move their vertices while the owning Transform
        // remains unchanged (LineRenderer world-space trails are the common
        // case). Their cached bounds must follow the content publication or
        // per-camera frustum culling will keep testing the previous shape.
        if (!cpuPose) {
            // Device model and bounds drive visibility. The CPU matrix seeds
            // the ray TLAS partition without forcing a physics pose readback.
            frameData.boundsWorldMatrix = boundsWorldMatrix;
            frameData.worldBounds = {};
        } else if (boundsTransformChanged || geometryPublicationChanged || dynamicSkinBounds) {
            const bool translationOnly =
                boundsTransformChanged && !poseAuthorityChanged && !geometryPublicationChanged &&
                std::memcmp(&boundsWorldMatrix[0], &frameData.boundsWorldMatrix[0], sizeof(glm::vec4) * 3) == 0;
            const glm::vec3 translationDelta = glm::vec3(boundsWorldMatrix[3] - frameData.boundsWorldMatrix[3]);
            frameData.boundsWorldMatrix = boundsWorldMatrix;

            if (translationOnly && !dynamicSkinBounds) {
                frameData.worldBounds.min += translationDelta;
                frameData.worldBounds.max += translationDelta;
            } else {
                glm::vec3 bmin, bmax;
                mr->ComputeWorldBounds(boundsWorldMatrix, bmin, bmax);
                frameData.worldBounds = AABB(bmin, bmax);
            }
        }
        if (renderTransformChanged)
            frameData.worldMatrix = worldMatrix;

        frameData.visible = true;

        if (cache.drawCallCount > 0) {
            if (rendererContentUnchanged && !poseAuthorityChanged && !renderTransformChanged &&
                !boundsTransformChanged && !geometryPublicationChanged && !dynamicSkinBounds &&
                !source.skinnedRenderer) {
                ++m_visibleCount;
                continue;
            }
            const size_t drawCallEnd = cachedDrawCallEnd;
            auto *skinned = source.skinnedRenderer;
            const auto pose =
                skinned && skinned->HasRuntimeSkinnedMesh() ? skinned->GetRuntimeSkinPoseSnapshot() : nullptr;

            auto patchSkinPalette = [&](DrawCall &dc) {
                if (!skinned)
                    return;
                dc.skinBoneMatrices = pose ? pose->current : nullptr;
                dc.skinContinuity = pose ? pose->continuity : 0;
            };

            for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                DrawCall &dc = frame.m_drawCalls.drawCalls[drawCallIndex];
                dc.devicePose = frameData.devicePose;
                dc.isStatic = renderable.structural.isStatic;
                dc.isLineGeometry = mr->IsLineGeometry();
                if (!meshMaterialUnchanged) {
                    dc.castsShadows = mr->CastsShadows();
                    dc.receivesShadows = mr->ReceivesShadows();
                }
                // A rebuilt procedural mesh frequently reuses the freed heap
                // block of its previous build, so EnsureObjectBuffers' pointer
                // + size fast path cannot detect the content change on its
                // own. bufferDirty is the authoritative content-change signal
                // and must reach the GPU path exactly like RebuildDrawCalls
                // does, otherwise every-frame trails freeze at the last frame
                // whose allocation happened to move (and flicker between the
                // frozen and the fresh publication as sizes drift).
                dc.forceBufferUpdate = geometryPublicationChanged && mr->HasInlineMesh();
                if (geometryPublicationChanged && mr->HasInlineMesh()) {
                    dc.meshDataOwner = source.inlineMeshOwner;
                    dc.meshVertices = source.inlineVertices;
                    dc.meshIndices = source.inlineIndices;
                    dc.meshIndexFormat = MeshIndexFormat::Auto;
                    dc.meshVertexBuffer = mr->GetVertexBuffer();
                    dc.meshRuntimeVersion = mr->GetInlineMeshVersion();
                    dc.meshAssetGuid = mr->HasSharedInlineMesh() ? mr->GetSharedInlineMeshGuid() : std::string{};
                    dc.indexStart = 0;
                    dc.indexCount = source.inlineIndices ? static_cast<uint32_t>(source.inlineIndices->size()) : 0;
                    dc.vertexStart = 0;
                }
            }
            source.cachedParameterRevision = mr->m_parameterRevision;

            if (renderTransformChanged || boundsTransformChanged || geometryPublicationChanged || dynamicSkinBounds) {
                // Full patch: transform/bounds changed or dynamic mesh data
                // needs a GPU re-upload.
                const glm::mat4 drawWorldMatrix = mr->ResolveSubmeshWorldMatrix(worldMatrix);

                bool firstDirty = true;
                for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                    DrawCall &dc = frame.m_drawCalls.drawCalls[drawCallIndex];
                    dc.worldMatrix = drawWorldMatrix;
                    dc.worldBounds = frameData.worldBounds;
                    dc.frustumVisible = true;
                    dc.forceBufferUpdate = firstDirty ? geometryPublicationChanged : false;
                    patchSkinPalette(dc);
                    firstDirty = false;
                }
            } else if (skinned) {
                for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
                    patchSkinPalette(frame.m_drawCalls.drawCalls[drawCallIndex]);
                }
            }
            // else: unchanged static draw calls are already correct.
        }

        if (frameData.visible) {
            ++m_visibleCount;
        }
    }

    if (anyPoseBindingChanged)
        ++m_poseBindingRevision;
    if (anyPoseBindingChanged || !m_nonPoseRenderableIndicesValid) {
        m_nonPoseRenderableIndices.clear();
        for (size_t idx = 0; idx < m_sceneSources.size(); ++idx) {
            const auto &src = m_sceneSources[idx];
            if (!src.cachedPoseSource || (src.meshRenderer && src.meshRenderer->RequiresCpuPoseForGeometry()))
                m_nonPoseRenderableIndices.push_back(idx);
        }
        m_nonPoseRenderableIndicesValid = true;
    }
    m_observedMeshBufferDirtyRevision = currentMeshDirtyRevision;
}

void SceneRenderExtractor::SortRenderables(RenderWorldFrame &frame)
{
    // Sort by material render queue (for proper render order)
    // - Lower queue = render first (opaque before transparent)
    // - Within same queue, sort by material pointer (minimize state changes)

    // Keep the comparison keys contiguous. The full proxies include matrices,
    // bounds and device bindings that are cold during the sort.
    struct SortKey
    {
        int32_t renderQueue;
        uintptr_t materialSortKey;
    };
    std::vector<SortKey> keys;
    keys.reserve(frame.m_proxies.size());
    // The old indices refer to the layout being replaced. Reuse their
    // storage until the new index list is filled after the permutation.
    m_nonPoseRenderableIndicesValid = false;
    auto &order = m_nonPoseRenderableIndices;
    order.resize(frame.m_proxies.size());
    for (size_t i = 0; i < order.size(); ++i) {
        const auto &proxy = frame.m_proxies[i].structural;
        keys.push_back({proxy.renderQueue, proxy.materialSortKey});
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&keys](size_t lhs, size_t rhs) {
        const auto &a = keys[lhs];
        const auto &b = keys[rhs];
        if (a.renderQueue != b.renderQueue)
            return a.renderQueue < b.renderQueue;
        return a.materialSortKey < b.materialSortKey;
    });

    // order[dst] is the original source index. Apply each cycle in place
    // so a layout change doesn't allocate two more scene-sized arrays.
    for (size_t first = 0; first < order.size(); ++first) {
        if (order[first] == first)
            continue;
        auto proxy = std::move(frame.m_proxies[first]);
        auto source = std::move(m_sceneSources[first]);
        size_t dst = first;
        while (order[dst] != first) {
            const size_t src = order[dst];
            frame.m_proxies[dst] = std::move(frame.m_proxies[src]);
            m_sceneSources[dst] = std::move(m_sceneSources[src]);
            order[dst] = dst;
            dst = src;
        }
        frame.m_proxies[dst] = std::move(proxy);
        m_sceneSources[dst] = std::move(source);
        order[dst] = dst;
    }
    m_nonPoseRenderableIndices.clear();
    for (size_t idx = 0; idx < m_sceneSources.size(); ++idx) {
        const auto &src = m_sceneSources[idx];
        if (!src.cachedPoseSource || (src.meshRenderer && src.meshRenderer->RequiresCpuPoseForGeometry()))
            m_nonPoseRenderableIndices.push_back(idx);
    }
    m_nonPoseRenderableIndicesValid = true;
    m_observedMeshBufferDirtyRevision = MeshRenderer::GetGlobalMeshBufferDirtyRevision();
}

// ============================================================================
// Shared draw-call emission (eliminates duplication between the two Build paths)
// ============================================================================
void SceneRenderExtractor::EmitDrawCallsForRenderable(DrawCallResult &result, const RenderProxy &renderable,
                                                      SceneRenderSource &source, bool visible, bool bufferDirty) const
{
    const auto &structural = renderable.structural;
    const auto &frame = renderable.frame;
    MeshRenderer *renderer = source.meshRenderer;
    if (!renderer)
        return;

    if (renderer->HasMeshAsset()) {
        const auto &assetRef = renderer->GetMeshAssetRef();
        if (!assetRef || !AssetRegistry::Instance().IsVersionLoaded(assetRef.GetGuid(), assetRef.GetCachedVersion()))
            return;
        const auto geometry = renderer->GetAssetGeometry();
        if (!geometry)
            return;
        const std::vector<Vertex> *objVerticesPtr = &geometry->vertices;
        const std::vector<uint32_t> *objIndicesPtr = &geometry->indices;
        const std::vector<SubMesh> *subMeshesPtr = &geometry->subMeshes;
        std::shared_ptr<const void> meshDataOwner = geometry;
        SkinPoseHistory::SnapshotPtr skinPose;
        MeshIndexFormat drawIndexFormat = assetRef->GetIndexFormat();
        if (auto *skinned = source.skinnedRenderer; skinned && skinned->HasRuntimeSkinnedMesh()) {
            objVerticesPtr = &skinned->GetRuntimeSkinnedVertices();
            objIndicesPtr = &skinned->GetRuntimeSkinnedIndices();
            subMeshesPtr = &skinned->GetRuntimeSkinnedSubMeshes();
            const auto runtimeModel = skinned->GetRuntimeModelSnapshot();
            meshDataOwner = runtimeModel;
            if (runtimeModel)
                drawIndexFormat = runtimeModel->indexFormat;
            skinPose = skinned->GetRuntimeSkinPoseSnapshot();
        }
        const auto stampGeometry = [&](DrawCall &draw, uint32_t primitiveIndex) {
            // Collection already hashed both object lifetimes. A submesh only changes the primitive index.
            draw.identity = source.identity;
            if (draw.identity.IsValid())
                draw.identity.primitiveIndex = primitiveIndex;
            draw.meshAssetGuid = assetRef.GetGuid();
            draw.meshRuntimeVersion = assetRef.GetCachedVersion();
            draw.meshGeometryView =
                renderer->IsModelNodeLocal() ? MeshGeometryView::NodeLocal : MeshGeometryView::MergedModelSpace;
            draw.meshDataOwner = meshDataOwner;
            if (skinPose) {
                draw.skinBoneMatrices = skinPose->current;
                draw.skinContinuity = skinPose->continuity;
            }
        };
        const auto &objVertices = *objVerticesPtr;
        const auto &objIndices = *objIndicesPtr;
        const bool gpuResidentOnly = !source.skinnedRenderer && !assetRef->HasCpuGeometry();
        if ((objVertices.empty() || objIndices.empty()) && !gpuResidentOnly)
            return;

        const glm::mat4 &worldMatrix = frame.worldMatrix;

        uint32_t subMeshCount = static_cast<uint32_t>(subMeshesPtr ? subMeshesPtr->size() : 0);
        int32_t submeshFilter = renderer->GetSubmeshIndex();
        int32_t nodeGroup = renderer->GetNodeGroup();
        if (subMeshCount == 0) {
            // Fallback: single draw call for entire mesh
            DrawCall &dc = result.drawCalls.emplace_back();
            dc.indexStart = 0;
            dc.indexCount = gpuResidentOnly ? geometry->indexCount : static_cast<uint32_t>(objIndices.size());
            dc.vertexStart = 0;
            dc.worldMatrix = worldMatrix;
            dc.materialSlot = 0;
            dc.objectId = structural.objectId;
            dc.layerMask = structural.layerMask;
            dc.frustumVisible = visible;
            dc.castsShadows = renderer->CastsShadows();
            dc.receivesShadows = renderer->ReceivesShadows();
            dc.isStatic = structural.isStatic;
            dc.worldBounds = frame.worldBounds;
            dc.devicePose = frame.devicePose;
            dc.meshVertices = &objVertices;
            dc.meshIndices = &objIndices;
            dc.meshIndexFormat = drawIndexFormat;
            stampGeometry(dc, 0);
            dc.forceBufferUpdate = bufferDirty;
        } else if (submeshFilter >= 0 && static_cast<uint32_t>(submeshFilter) < subMeshCount) {
            // Single submesh mode — render only the specified submesh
            const auto &sub = (*subMeshesPtr)[static_cast<uint32_t>(submeshFilter)];
            const glm::mat4 effectiveMatrix = renderer->ResolveSubmeshWorldMatrix(worldMatrix);
            DrawCall &dc = result.drawCalls.emplace_back();
            dc.indexStart = sub.indexStart;
            dc.indexCount = sub.indexCount;
            dc.vertexStart = 0;
            dc.worldMatrix = effectiveMatrix;
            dc.materialSlot = 0;
            dc.objectId = structural.objectId;
            dc.layerMask = structural.layerMask;
            dc.frustumVisible = visible;
            dc.castsShadows = renderer->CastsShadows();
            dc.receivesShadows = renderer->ReceivesShadows();
            dc.isStatic = structural.isStatic;
            dc.worldBounds = frame.worldBounds;
            dc.devicePose = frame.devicePose;
            dc.meshVertices = &objVertices;
            dc.meshIndices = &objIndices;
            dc.meshIndexFormat = drawIndexFormat;
            stampGeometry(dc, static_cast<uint32_t>(submeshFilter));
            dc.forceBufferUpdate = bufferDirty;
        } else {
            // One DrawCall per submesh with its own material slot
            // Build local slot remap for nodeGroup so material indices are contiguous
            constexpr uint32_t SLOT_REMAP_CAP = 32;
            uint32_t slotRemap[SLOT_REMAP_CAP];
            uint32_t nextSlotIdx = 0;
            if (nodeGroup >= 0) {
                std::memset(slotRemap, 0xFF, sizeof(slotRemap));
                for (uint32_t si = 0; si < subMeshCount; ++si) {
                    const auto &s = (*subMeshesPtr)[si];
                    if (static_cast<int32_t>(s.nodeGroup) != nodeGroup)
                        continue;
                    if (s.materialSlot < SLOT_REMAP_CAP && slotRemap[s.materialSlot] == 0xFFFFFFFF)
                        slotRemap[s.materialSlot] = nextSlotIdx++;
                }
            }
            bool firstDirty = true;
            for (uint32_t si = 0; si < subMeshCount; ++si) {
                const auto &sub = (*subMeshesPtr)[si];
                if (nodeGroup >= 0 && static_cast<int32_t>(sub.nodeGroup) != nodeGroup)
                    continue;
                DrawCall &dc = result.drawCalls.emplace_back();
                dc.indexStart = sub.indexStart;
                dc.indexCount = sub.indexCount;
                dc.vertexStart = 0;
                dc.worldMatrix = worldMatrix;
                uint32_t matSlot = sub.materialSlot;
                if (nodeGroup >= 0 && matSlot < SLOT_REMAP_CAP && slotRemap[matSlot] != 0xFFFFFFFF)
                    matSlot = slotRemap[matSlot];
                dc.materialSlot = matSlot;
                dc.objectId = structural.objectId;
                dc.layerMask = structural.layerMask;
                dc.frustumVisible = visible;
                dc.castsShadows = renderer->CastsShadows();
                dc.receivesShadows = renderer->ReceivesShadows();
                dc.isStatic = structural.isStatic;
                dc.worldBounds = frame.worldBounds;
                dc.devicePose = frame.devicePose;
                dc.meshVertices = &objVertices;
                dc.meshIndices = &objIndices;
                dc.meshIndexFormat = drawIndexFormat;
                stampGeometry(dc, si);
                dc.forceBufferUpdate = firstDirty ? bufferDirty : false;
                firstDirty = false;
            }
        }
    } else if (renderer->HasInlineMesh()) {
        if (!source.inlineVertices || !source.inlineIndices ||
            source.inlineMeshVersion != renderer->GetInlineMeshVersion()) {
            CaptureOrReferenceInlineMesh(*renderer, source.inlineVertices, source.inlineIndices,
                                         source.inlineMeshOwner);
            source.inlineMeshVersion = renderer->GetInlineMeshVersion();
        }
        const auto &objVertices = *source.inlineVertices;
        const auto &objIndices = *source.inlineIndices;
        if (objVertices.empty() || objIndices.empty())
            return;

        const glm::mat4 &worldMatrix = frame.worldMatrix;
        DrawCall &dc = result.drawCalls.emplace_back();
        dc.indexStart = 0;
        dc.indexCount = static_cast<uint32_t>(objIndices.size());
        dc.vertexStart = 0;
        dc.worldMatrix = worldMatrix;
        dc.materialSlot = 0;
        dc.objectId = structural.objectId;
        dc.layerMask = structural.layerMask;
        dc.identity = source.identity;
        dc.frustumVisible = visible;
        dc.castsShadows = renderer->CastsShadows();
        dc.receivesShadows = renderer->ReceivesShadows();
        dc.isStatic = structural.isStatic;
        dc.isLineGeometry = renderer->IsLineGeometry();
        dc.worldBounds = frame.worldBounds;
        dc.devicePose = frame.devicePose;
        dc.meshVertices = &objVertices;
        dc.meshIndices = &objIndices;
        dc.meshDataOwner = source.inlineMeshOwner;
        dc.meshVertexBuffer = renderer->GetVertexBuffer();
        dc.meshRuntimeVersion = renderer->GetInlineMeshVersion();
        if (renderer->HasSharedInlineMesh()) {
            dc.meshAssetGuid = renderer->GetSharedInlineMeshGuid();
        }
        dc.forceBufferUpdate = bufferDirty;
    }
}

void SceneRenderExtractor::RebuildDrawCalls(RenderWorldFrame &frame, RenderWorldSnapshot &publication)
{
    // CollectRenderables cleared this writable slot. Resolve materials and
    // parameter blocks only in the subsequent immutable publication pass.
    DrawCallResult &result = frame.m_drawCalls;

    for (size_t index = 0; index < frame.m_proxies.size(); ++index) {
        RenderProxy &renderable = frame.m_proxies[index];
        SceneRenderSource &source = m_sceneSources[index];
        MeshRenderer *renderer = source.meshRenderer;
        if (!renderer)
            continue;

        bool bufferDirty = renderer->ConsumeMeshBufferDirty();
        renderable.cache.drawCallStart = result.drawCalls.size();
        EmitDrawCallsForRenderable(result, renderable, source, renderable.frame.visible, bufferDirty);
        const uint64_t lifetime = renderable.structural.identity.source.generation;
        for (size_t drawIndex = renderable.cache.drawCallStart; drawIndex < result.drawCalls.size(); ++drawIndex) {
            auto &draw = result.drawCalls[drawIndex];
            draw.surfaceId = publication.SurfaceId(lifetime, draw.identity.primitiveIndex);
        }
        renderable.cache.drawCallCount = result.drawCalls.size() - renderable.cache.drawCallStart;
    }
}

} // namespace infernux
