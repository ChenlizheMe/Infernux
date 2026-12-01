#include "RayWorldGeometry.h"

#include "RayDeformation.h"
#include "RayEmissive.h"
#include "RayGeometry.h"
#include "RayMaterial.h"
#include "RayShadowChanges.h"
#include "RayWideBvh.h"

#include <core/error/InxError.h>
#include <core/types/ColorSpace.h>
#include <function/renderer/RenderSurfaceRecords.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/RendererParameterBlock.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/shader/BuiltinSceneProgram.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxMesh/MeshArtifactReader.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace infernux::raytracing
{
namespace
{
using MeshRevision = std::array<uint64_t, 5>;
using MeshSlice = std::tuple<uintptr_t, uintptr_t, MeshGeometryView, uint32_t, uint32_t, int32_t>;
enum class DeformationSource
{
    None,
    Skin,
    DeviceVertices
};

DeformationSource SourceOf(const DrawCall &draw) noexcept
{
    if (draw.meshVertexBuffer)
        return DeformationSource::DeviceVertices;
    if (draw.skinBoneMatrices && !draw.skinBoneMatrices->empty())
        return DeformationSource::Skin;
    return DeformationSource::None;
}

MeshSlice GetMeshSlice(const DrawCall &draw)
{
    return {reinterpret_cast<uintptr_t>(draw.meshVertices),
            reinterpret_cast<uintptr_t>(draw.meshIndices),
            draw.meshGeometryView,
            draw.indexStart,
            draw.indexCount,
            draw.vertexStart};
}

struct WorldRevision
{
    MeshRevision meshes;
    uint64_t transform;
    uint64_t lighting;
    bool operator==(const WorldRevision &other) const noexcept
    {
        return meshes == other.meshes && transform == other.transform && lighting == other.lighting;
    }

    bool operator!=(const WorldRevision &other) const noexcept
    {
        return !(*this == other);
    }

    bool SharesDrawSlots(const WorldRevision &other) const noexcept
    {
        // Surface slots can be reused only within the same World, simulation epoch and structure.
        return std::equal(meshes.begin(), meshes.begin() + 3, other.meshes.begin());
    }

    bool SharesWorld(const WorldRevision &other) const noexcept
    {
        return meshes[0] == other.meshes[0] && meshes[1] == other.meshes[1];
    }
};
constexpr uint32_t FullBuild = UINT32_MAX;
constexpr uint32_t InlineWorkWindow = 1024;
constexpr uint32_t InlineInstanceWindow = 16384;
constexpr uint64_t UploadWindow = 4 * 1024 * 1024;
constexpr uint64_t RequiredUploadWindow = 32 * 1024 * 1024;
const RenderLightingSource kNoWorldLighting;

WorldRevision GetRevision(const RenderWorldFrame &world)
{
    return {{world.WorldId(), world.SimulationEpoch(), world.StructuralRevision(), world.ContentRevision(),
             world.PoseRevision()},
            world.RayTransformRevision(), world.Lighting() ? world.Lighting()->generation : 0u};
}

uint64_t AddStorage(uint64_t bytes, uint64_t extra)
{
    const auto maximum = (std::numeric_limits<uint64_t>::max)();
    return bytes > maximum - extra ? maximum : bytes + extra;
}

std::shared_ptr<const rhi::BufferResource> AllocatePage(rhi::Device &device, uint64_t bytes)
{
    if (!device.GetCapabilities().IsStorageBufferRangeValid(0, bytes))
        throw std::length_error("World ray geometry exceeds the device storage range");
    rhi::BufferDesc desc;
    desc.byteSize = bytes;
    desc.usage = rhi::BufferUsageFlags::Storage;
    desc.memory = rhi::BufferMemory::Upload;
    desc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    const auto allocation = device.CreateBuffer(desc);
    if (!allocation.IsValid())
        throw std::runtime_error("Could not allocate the world's ray geometry page");
    return std::make_shared<rhi::BufferResource>(device, allocation, bytes);
}

void WritePage(rhi::Device &device, const rhi::BufferResource &buffer, uint64_t offset, const void *data,
               uint64_t bytes)
{
    if (!device.WriteBuffer(buffer.GetBuffer(), offset, data, bytes))
        throw std::runtime_error("Could not publish the world's ray geometry page");
}

struct DrawMeshPlacement
{
    uint32_t surfaceId;
    RayMeshPlacement placement;
    MeshSlice source;
    std::shared_ptr<const void> owner;
    std::string assetGuid;
    uint64_t version;
    DeformationSource deformation;
    uint32_t triangleStart;
    uint32_t triangleCount;
    const InxMaterial *cachedMaterial = nullptr;
    uint64_t cachedMaterialVersion = 0;
    float cachedEmissivePower = 0.0f;
};

// A selection proxy only: the shader evaluates emission and the current world
// triangle area. Uniform mixing keeps every triangle in the supported domain.
float RayEmissivePower(const InxMaterial &material, const RendererParameterBlock *parameters)
{
    const auto kind = ClassifyRayMaterial(material);
    if (kind == RayMaterialParticipation::Lit) {
        const auto &program = material.GetSelectedShaderArtifact();
        if (program && program->hasRaySurface)
            return program->raySurfaceMayEmit ? 1.0f : 0.0f;
    }
    const bool lit = kind == RayMaterialParticipation::Lit;
    if (!lit && kind != RayMaterialParticipation::Unlit)
        return 0.0f;
    const char *property = lit ? "emission_color" : "base_color";
    if (lit) {
        const auto *enabled = material.GetProperty("emission_enabled");
        const auto *effectiveEnabled = enabled;
        if (parameters && enabled) {
            const auto found = parameters->properties.find("emission_enabled");
            if (found != parameters->properties.end() && MaterialPropertyOverrideCompatible(*enabled, found->second))
                effectiveEnabled = &found->second;
        }
        if (effectiveEnabled && effectiveEnabled->type == MaterialPropertyType::Bool &&
            !std::get<bool>(effectiveEnabled->value))
            return 0.0f;
    }
    const auto *declared = material.GetProperty(property);
    if (!declared)
        return 0.0f;
    const auto *value = declared;
    if (parameters) {
        const auto found = parameters->properties.find(property);
        if (found != parameters->properties.end() && MaterialPropertyOverrideCompatible(*declared, found->second))
            value = &found->second;
    }
    const auto color = std::get<glm::vec4>(value->value);
    const auto linear = declared->type == MaterialPropertyType::Color ? inx::color::SrgbToLinear(color) : color;
    const auto magnitude = glm::abs(glm::vec3(linear));
    return std::max({magnitude.x, magnitude.y, magnitude.z}) * (lit ? std::abs(color.w) : 1.0f);
}

struct RayWorldMeshPage
{
    std::vector<DrawMeshPlacement> draws;
    std::vector<float> referenceAreas;
    std::shared_ptr<const rhi::BufferResource> buffer;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::shared_ptr<const RayWorldMeshPage> geometryOwner;
    RayRefitPlan refit;
    // The frame owner caches the latest validated TLAS topology for this mesh set.
    mutable std::shared_ptr<const spatial::BvhTopology> topology;
    mutable RayShadowState shadowHistory;

    const std::vector<float> &ReferenceAreas() const noexcept
    {
        return geometryOwner ? geometryOwner->referenceAreas : referenceAreas;
    }
};

bool SupportsRayDraw(const DrawCall &draw, DeformationSource deformation) noexcept
{
    return draw.surfaceId && !draw.devicePose.HasValue() &&
           (deformation == DeformationSource::None ||
            (draw.material && draw.material->GetVertShaderName() == kStandardVertexShaderId &&
             !(draw.skinBoneMatrices && draw.meshVertexBuffer)));
}

bool SameResidentRayDraws(const RenderWorldFrame &world, const RayWorldMeshPage &page)
{
    if (world.DrawCalls().drawCalls.size() > InlineInstanceWindow)
        return false;
    size_t next = 0;
    for (const auto &draw : world.DrawCalls().drawCalls) {
        if (!draw.indexCount)
            continue;
        if (next == page.draws.size() || !SupportsRayDraw(draw, SourceOf(draw)))
            return false;
        const auto &old = page.draws[next++];
        if (old.surfaceId != draw.surfaceId || old.source != GetMeshSlice(draw) ||
            old.owner != draw.meshDataOwner || old.assetGuid != draw.meshAssetGuid ||
            old.version != draw.meshRuntimeVersion ||
            old.deformation != SourceOf(draw))
            return false;
    }
    return next == page.draws.size();
}

std::shared_ptr<const RayWorldMeshPage> RebindResidentRayDraws(
    const RenderWorldFrame &world, const std::shared_ptr<const RayWorldMeshPage> &page, FrameWorkOwner &owner)
{
    const auto &draws = world.DrawCalls().drawCalls;
    const auto &geometry = page->geometryOwner ? page->geometryOwner : page;
    if (draws.size() > InlineInstanceWindow || geometry->draws.size() > InlineInstanceWindow)
        return {};

    using Key = std::tuple<MeshSlice, uintptr_t, uint64_t, std::string_view, DeformationSource>;
    std::map<Key, const DrawMeshPlacement *> sources;
    for (const auto &entry : geometry->draws)
        sources.try_emplace(Key{entry.source, reinterpret_cast<uintptr_t>(entry.owner.get()), entry.version,
                                entry.assetGuid, entry.deformation}, &entry);

    auto rebound = std::make_shared<RayWorldMeshPage>();
    rebound->draws.reserve(draws.size());
    uint64_t refitBytes = 0;
    for (const auto &draw : draws) {
        if (!draw.indexCount)
            continue;
        const auto kind = SourceOf(draw);
        if (!SupportsRayDraw(draw, kind))
            return {};
        const auto found = sources.find({GetMeshSlice(draw), reinterpret_cast<uintptr_t>(draw.meshDataOwner.get()),
                                         draw.meshRuntimeVersion, draw.meshAssetGuid, kind});
        if (found == sources.end())
            return {};
        const auto &shape = *found->second;
        if (kind != DeformationSource::None && shape.placement.root != kInvalidRayIndex) {
            const auto &plans = geometry->refit.meshes;
            const auto refit = std::find_if(plans.begin(), plans.end(),
                                            [&](const auto &mesh) { return mesh.surfaceId == shape.surfaceId; });
            if (refit == plans.end())
                return {};
            auto &target = rebound->refit.meshes.emplace_back(*refit);
            target.surfaceId = draw.surfaceId;
            refitBytes += target.levels.capacity() * sizeof(RayRefitRange);
        }
        auto &placement = rebound->draws.emplace_back(shape);
        placement.surfaceId = draw.surfaceId;
    }
    // The republished slots share exact BLAS offsets. A fresh TLAS, shadow
    // history, and per-instance deformation describe the new frozen draw set.
    rebound->storage = owner.TryReserveCpuStorage(
        rebound->draws.capacity() * (sizeof(DrawMeshPlacement) + sizeof(RayShadowInstance) +
                                      2 * sizeof(spatial::BvhLink) + sizeof(uint32_t)) +
        rebound->refit.meshes.capacity() * sizeof(RayRefitMesh) + refitBytes);
    if (!rebound->storage)
        return {};
    rebound->geometryOwner = geometry;
    rebound->buffer = geometry->buffer;
    rebound->refit.buffer = geometry->refit.buffer;
    return rebound;
}

bool SameRayInstances(const RenderWorldFrame &a, const RenderWorldFrame &b)
{
    if (a.SurfaceRecords() != b.SurfaceRecords())
        return false;
    const auto &left = a.DrawCalls().drawCalls;
    const auto &right = b.DrawCalls().drawCalls;
    return std::equal(left.begin(), left.end(), right.begin(), right.end(), [](const auto &x, const auto &y) {
        return !x.meshVertexBuffer && !y.meshVertexBuffer && !x.devicePose.HasValue() && !y.devicePose.HasValue() &&
               x.surfaceId == y.surfaceId && GetMeshSlice(x) == GetMeshSlice(y) &&
               x.meshDataOwner == y.meshDataOwner && x.meshAssetGuid == y.meshAssetGuid &&
               x.meshRuntimeVersion == y.meshRuntimeVersion && x.worldMatrix == y.worldMatrix &&
               x.layerMask == y.layerMask && x.skinBoneMatrices == y.skinBoneMatrices &&
               x.material == y.material &&
               (x.parameterBlock == y.parameterBlock || !UsesRayMaterialParameters(x.material.get()));
    });
}
} // namespace

class RayWorldGeometryPublication final
{
  public:
    explicit RayWorldGeometryPublication(std::shared_ptr<const RenderWorldFrame> frame)
        : revision(GetRevision(*frame)), visibilityLighting(revision.lighting), source(frame), world(std::move(frame))
    {
    }

    const WorldRevision revision;
    const uint64_t visibilityLighting;
    const std::shared_ptr<const RenderWorldFrame> source;
    std::shared_ptr<const RenderWorldFrame> world;
    std::shared_ptr<const rhi::BufferResource> buffer;
    std::shared_ptr<const RayWorldMeshPage> meshes;
    std::shared_ptr<const RayWorldMeshPage> meshBasis;
    rhi::SubmissionTicket producer;
    uint32_t visibilitySerial = 0;
    RayGeometryStatus status = RayGeometryStatus::Pending;
    const char *preparation = "Queued";
};

rhi::SubmissionTicket
RayGeometryProducer(const std::shared_ptr<const RayWorldGeometryPublication> &publication) noexcept
{
    return publication ? publication->producer : rhi::SubmissionTicket{};
}

bool IsRayGeometryReady(const std::shared_ptr<const RayWorldGeometryPublication> &publication) noexcept
{
    return publication && publication->status == RayGeometryStatus::Ready;
}

std::string RayGeometryProgress(const std::shared_ptr<const RayWorldGeometryPublication> &publication)
{
    if (!publication || publication->status != RayGeometryStatus::Pending)
        return {};
    const auto &revision = publication->revision;
    return std::string(publication->preparation) + " (world " + std::to_string(revision.meshes[0]) +
           ", structure " + std::to_string(revision.meshes[2]) + ", content " + std::to_string(revision.meshes[3]) +
           ", pose " + std::to_string(revision.meshes[4]) + ", transform " + std::to_string(revision.transform) + ")";
}

class RayWorldGeometryBuild final
{
  public:
    enum class Step : uint8_t
    {
        Plan,
        Open,
        Decode,
        BuildRecovered,
        BuildResident,
        PackMeshes,
        BuildReferenceAreas,
        CollectInstances,
        BuildInstances,
        UpdateShadows,
        BuildEmissiveTable,
        Upload,
        Deform,
    };

    bool Plan(uint32_t window, uint32_t workers, uint64_t storageLimit);
    void Run(uint32_t window);
    [[nodiscard]] bool Upload(rhi::Device &device, uint64_t bytes);
    [[nodiscard]] FrameWorkResource Resource() const;
    [[nodiscard]] uint64_t PredictWork(const FrameWorkOwner &owner, FrameWorkResource resource) const;
    [[nodiscard]] uint64_t UploadBytes(uint64_t remaining, uint64_t window = UploadWindow) const;
    [[nodiscard]] std::shared_ptr<const RayWorldMeshPage> PublishedMeshes();
    bool NeedsDeformation() const noexcept
    {
        const auto &page = meshCandidate ? meshCandidate : sharedMeshes;
        return page && !page->refit.meshes.empty();
    }
    void PrepareDeformation(rhi::Device &device, rhi::ComputeQueue &queue,
                            const std::shared_ptr<RayDeformationProgram> &program)
    {
        const auto &page = meshCandidate ? meshCandidate : sharedMeshes;
        deformation = std::make_shared<RayDeformation>(
            device, queue, program, page->refit, instancePage, world->DrawCalls().drawCalls,
            RayPageUpload(instancePage, RayGeometryStatus::Ready, shadowHistory.serial, shadowHistory.stamps),
            page->buffer);
    }
    [[nodiscard]] uint32_t VisibilitySerial() const noexcept
    {
        return shadowHistory.serial;
    }
    [[nodiscard]] uint64_t DecodeWorkspace() const
    {
        return reader->WorkspaceBytes();
    }

    Step step = Step::Plan;
    std::weak_ptr<RayWorldGeometryPublication> publication;
    std::shared_ptr<const RenderWorldFrame> world;
    std::shared_ptr<const RayWorldMeshPage> sharedMeshes;
    std::shared_ptr<const RayWorldMeshPage> meshBasis;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::shared_ptr<FrameCpuStorageClaim> decodeStorage;
    std::shared_ptr<const rhi::BufferResource> buffer;
    std::exception_ptr failure;
    uint64_t workspace = 3 * sizeof(RayGeometryWord);
    uint64_t meshStorage = 0;
    uint64_t meshScratch = 0;
    uint64_t wideStorage = 0;
    uint64_t elapsed = 0;
    uint64_t inlineCpuNanoseconds = 0;
    std::shared_ptr<RayDeformation> deformation;
    bool hasDeformedMeshes = false;
    uint64_t topologyUploadBytes = 0;

  private:
    using SliceKey = std::tuple<size_t, MeshSlice, DeformationSource, uint32_t>;

    struct Slice
    {
        const DrawCall *draw;
        size_t mesh;
    };

    struct Recovery
    {
        MeshArtifactReference artifact;
        std::vector<Slice> slices;
    };

    std::unique_ptr<RayMeshBuild> StartMesh(const DrawCall &draw) const;
    void BuildSlicesParallel(const std::vector<Slice> &work);
    bool BuildSlices(const std::vector<Slice> &work, uint32_t window);
    void StartUpload(const RayPageUpload &page);
    void MakeRefitPlan();

    std::map<SliceKey, size_t> sliceIndices;
    std::map<std::pair<std::string, uint64_t>, size_t> artifactIndices;
    size_t nextDraw = 0;
    std::vector<RayMesh> meshes;
    std::vector<RayMeshPage> wideParts;
    std::vector<Slice> instances;
    std::vector<Slice> resident;
    std::vector<Recovery> recovery;
    size_t nextArtifact = 0;
    uint32_t meshWorkers = 1;
    std::unique_ptr<MeshArtifactReader> reader;
    std::shared_ptr<InxMesh> decodedMesh;
    size_t nextSlice = 0;
    std::unique_ptr<RayMeshBuild> meshBuild;
    std::unique_ptr<RayMeshPageBuild> meshPageBuild;
    RayMeshPage meshPage;
    std::vector<std::array<uint32_t, 2>> triangleRanges;
    size_t nextReferenceArea = 0;
    std::shared_ptr<RayWorldMeshPage> meshCandidate;
    std::vector<RayDeformedMesh> deformed;
    std::vector<const std::vector<Vertex> *> bindPoseSources;
    std::map<const std::vector<Vertex> *, std::shared_ptr<const rhi::BufferResource>> bindPoseBuffers;
    decltype(bindPoseBuffers)::iterator skinUpload;
    uint64_t skinUploadedBytes = 0;
    bool reusesSources = true;
    std::vector<RayMeshInstance> rays;
    std::vector<RayShadowInstance> shadowInstances;
    size_t surfaceCount = 1;
    size_t nextInstanceDraw = 0;
    size_t nextPlacement = 0;
    std::unique_ptr<RayInstancePageBuild> instanceBuild;
    RayInstancePage instancePage;
    std::unique_ptr<RayShadowChanges> shadowChanges;
    RayShadowState shadowHistory;
    std::vector<RayEmissiveSource> emissiveSources;
    std::unique_ptr<RayEmissiveBuild> emissiveBuild;
    std::optional<RayPageUpload> layout;
    uint64_t uploadedBytes = 0;
    size_t uploadSection = 0;
    uint64_t sectionOffset = 0;
};

bool RayWorldGeometryBuild::Plan(uint32_t window, uint32_t workers, uint64_t storageLimit)
{
    // Matches the exact draw ranges of the frozen raster world. Ray queries
    // also need geometry outside the current camera frustum.
    const auto &draws = world->DrawCalls().drawCalls;
    const auto end = nextDraw + std::min<size_t>(window, draws.size() - nextDraw);
    for (; nextDraw < end; ++nextDraw) {
        const auto &draw = draws[nextDraw];
        if (!draw.indexCount)
            continue;
        const auto deformationSource = SourceOf(draw);
        if (!SupportsRayDraw(draw, deformationSource))
            return false;
        hasDeformedMeshes |= deformationSource != DeformationSource::None;
        surfaceCount = std::max(surfaceCount, size_t{draw.surfaceId} + 1);

        size_t artifact = 0;
        // The frozen draw borrows process-lifetime primitive streams or owns a mesh snapshot.
        const bool hasStreams =
            draw.meshVertices && draw.meshIndices && !draw.meshVertices->empty() && !draw.meshIndices->empty();
        if (!hasStreams) {
            if (draw.skinBoneMatrices || draw.meshUsesDetachedStorage || draw.meshAssetGuid.empty())
                return false;
            auto [entry, inserted] =
                artifactIndices.try_emplace({draw.meshAssetGuid, draw.meshRuntimeVersion}, recovery.size() + 1);
            if (inserted) {
                auto reference =
                    AssetRegistry::Instance().CaptureMeshArtifact(draw.meshAssetGuid, draw.meshRuntimeVersion);
                if (!reference)
                    return false;
                recovery.push_back({std::move(*reference), {}});
            }
            artifact = entry->second;
        }
        auto source = GetMeshSlice(draw);
        if (!hasStreams) {
            std::get<0>(source) = 0;
            std::get<1>(source) = 0;
        }
        // Animated instances share bind-pose topology. Each frozen draw
        // receives its own transformed vertices and refitted bounds.
        const SliceKey key{artifact, source, deformationSource,
                           deformationSource == DeformationSource::DeviceVertices ? draw.surfaceId : 0u};
        if (meshBasis && reusesSources) {
            const auto index = instances.size();
            reusesSources = index < meshBasis->draws.size();
            if (reusesSources) {
                const auto &old = meshBasis->draws[index];
                reusesSources = old.surfaceId == draw.surfaceId && old.source == GetMeshSlice(draw) &&
                                old.owner == draw.meshDataOwner && old.assetGuid == draw.meshAssetGuid &&
                                old.version == draw.meshRuntimeVersion &&
                                old.deformation == deformationSource;
            }
        }
        auto [entry, inserted] = sliceIndices.try_emplace(key, sliceIndices.size());
        const Slice slice{&draw, entry->second};
        instances.push_back(slice);
        workspace = AddStorage(workspace, 640 + sizeof(RayShadowInstance) + sizeof(RayEmissiveSource) +
                                              uint64_t{draw.indexCount / 3u} * sizeof(RayGeometryWord));
        const uint64_t triangles = draw.indexCount / 3u;
        const uint64_t vertices = hasStreams ? std::min<uint64_t>(draw.meshVertices->size(), draw.indexCount)
                                            : draw.indexCount;
        if (deformationSource != DeformationSource::None)
            workspace = AddStorage(workspace, (vertices + 6 * triangles) * sizeof(uint32_t) + 4096);
        if (inserted) {
            const uint64_t nodes = 2 * triangles;
            const auto compact = vertices * (sizeof(RayPosition) + sizeof(RayVertexAttributes)) +
                                 triangles * sizeof(RayTriangle);
            // Completed meshes and the packed page coexist. Live worker scratch is reserved separately.
            uint64_t retained = 2 * compact + nodes * sizeof(spatial::BvhNode) +
                                triangles * sizeof(float) + sizeof(RayMeshPlacement) + 256;
            if (deformationSource != DeformationSource::None) {
                retained += nodes * (sizeof(spatial::BvhNode) + 4 * sizeof(uint32_t)) +
                            vertices * 3 * sizeof(uint32_t) + 4096;
            } else {
                retained += triangles * (sizeof(RayWideNode) + sizeof(RayWideTriangle)) + sizeof(spatial::BvhNode);
                // Separately encoded records coexist with the final contiguous page.
                wideStorage = AddStorage(wideStorage,
                                         nodes * sizeof(RayWideNode) + 2 * triangles * sizeof(RayWideTriangle));
            }
            meshStorage = AddStorage(meshStorage, retained);
            constexpr uint64_t remapPageSize = 256;
            const auto sourcePages = hasStreams ? (draw.meshVertices->size() + remapPageSize - 1) / remapPageSize
                                                : uint64_t{draw.indexCount};
            const auto remap = sourcePages * sizeof(void *) +
                               std::min<uint64_t>(draw.indexCount, sourcePages) * remapPageSize * sizeof(uint32_t);
            const uint64_t scratch = 64 * 1024u + remap + nodes * sizeof(spatial::BvhNode) +
                triangles * (sizeof(spatial::Bounds) + sizeof(RayTriangle) + sizeof(glm::vec3) + 2 * sizeof(uint32_t));
            meshScratch = std::max(meshScratch, scratch);
            meshes.emplace_back();
            auto &work = hasStreams ? resident : recovery[artifact - 1].slices;
            work.push_back(slice);
        }
    }
    if (nextDraw == draws.size()) {
        workspace = AddStorage(workspace, (sizeof(uint32_t) + sizeof(RayGeometryWord)) * (surfaceCount + 3u));
        if (meshBasis && reusesSources && meshBasis->draws.size() == instances.size()) {
            sharedMeshes = std::move(meshBasis);
            step = Step::CollectInstances;
            return true;
        }
        workspace = AddStorage(workspace, meshStorage);
        if (meshScratch && workspace < storageLimit) {
            const auto budgeted = (storageLimit - workspace) / meshScratch;
            const auto limit = std::min<uint64_t>({workers, meshes.size(), budgeted});
            meshWorkers = static_cast<uint32_t>(std::max<uint64_t>(limit, 1));
        }
        for (uint32_t i = 0; i < meshWorkers; ++i)
            workspace = AddStorage(workspace, meshScratch);
        if (meshWorkers > 1 && AddStorage(workspace, wideStorage) <= storageLimit) {
            workspace += wideStorage;
            wideParts.resize(meshes.size());
        }
        rays.reserve(instances.size());
        shadowInstances.reserve(instances.size());
        meshCandidate = std::make_shared<RayWorldMeshPage>();
        meshCandidate->draws.reserve(instances.size());
        step = recovery.empty() ? Step::BuildResident : Step::Open;
    }
    return true;
}

FrameWorkResource RayWorldGeometryBuild::Resource() const
{
    switch (step) {
    case Step::Open:
    case Step::Decode:
        return FrameWorkResource::Io;
    case Step::Plan:
    case Step::BuildRecovered:
    case Step::BuildResident:
    case Step::PackMeshes:
    case Step::BuildReferenceAreas:
    case Step::CollectInstances:
    case Step::BuildInstances:
    case Step::UpdateShadows:
    case Step::BuildEmissiveTable:
        return FrameWorkResource::Cpu;
    case Step::Upload:
        return FrameWorkResource::Transfer;
    case Step::Deform:
        return FrameWorkResource::Gpu;
    }
    std::terminate();
}

uint64_t RayWorldGeometryBuild::PredictWork(const FrameWorkOwner &owner, FrameWorkResource resource) const
{
    if (resource == FrameWorkResource::Transfer) {
        const auto remaining = owner.ResourceRemaining(resource);
        const auto configured = owner.ResourceState(resource).limit;
        // An admitted view can publish a larger contiguous piece when no earlier
        // transfer used the opportunity. Charge the entire write before any successor.
        if (owner.IsRequiredService() && remaining == configured &&
            configured >= FrameWorkOwner::DefaultTransferBytesPerHost && !JobSystem::Get().IsInline())
            return UploadBytes(RequiredUploadWindow, RequiredUploadWindow);
        return UploadBytes(remaining);
    }
    if (resource == FrameWorkResource::Cpu)
        return std::min(inlineCpuNanoseconds, owner.ResourceState(resource).limit);
    return 0;
}

std::unique_ptr<RayMeshBuild> RayWorldGeometryBuild::StartMesh(const DrawCall &draw) const
{
    const auto *vertices = draw.meshVertices;
    const auto *indices = draw.meshIndices;
    if (decodedMesh) {
        const auto geometry = draw.meshGeometryView == MeshGeometryView::NodeLocal
                                  ? decodedMesh->GetModelSourceGeometry()
                                  : decodedMesh->GetGeometrySnapshot();
        if (!geometry)
            throw std::runtime_error("The cooked mesh does not contain the frozen geometry view");
        vertices = &geometry->vertices;
        indices = &geometry->indices;
    }
    return std::make_unique<RayMeshBuild>(*vertices, *indices, draw.indexStart, draw.indexCount,
                                          draw.vertexStart, nullptr, nullptr,
                                          SourceOf(draw) != DeformationSource::None);
}

void RayWorldGeometryBuild::BuildSlicesParallel(const std::vector<Slice> &work)
{
    std::atomic_size_t next{0};
    const auto jobs = static_cast<uint32_t>(std::min<size_t>(work.size(), meshWorkers));
    JobSystem::Get().ParallelFor(jobs, [&](uint32_t) {
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= work.size())
                break;
            const auto &slice = work[i];
            auto build = StartMesh(*slice.draw);
            while (!build->Advance(FullBuild)) {
            }
            auto mesh = build->Take();
            if (!wideParts.empty() && !mesh.gpuRefit && !mesh.nodes.empty()) {
                RayWideBvhBuild wide(mesh, 0, wideParts[slice.mesh]);
                auto budget = FullBuild;
                while (!wide.Advance(budget))
                    budget = FullBuild;
            }
            meshes[slice.mesh] = std::move(mesh);
        }
    }, JobDomain::Render, JobPriority::Normal);
}

bool RayWorldGeometryBuild::BuildSlices(const std::vector<Slice> &work, uint32_t window)
{
    if (window == FullBuild && meshWorkers > 1) {
        BuildSlicesParallel(work);
        return true;
    }
    if (nextSlice == work.size()) {
        nextSlice = 0;
        return true;
    }
    do {
        const auto &slice = work[nextSlice];
        if (!meshBuild)
            meshBuild = StartMesh(*slice.draw);
        if (!meshBuild->Advance(window))
            break;
        meshes[slice.mesh] = meshBuild->Take();
        meshBuild.reset();
        ++nextSlice;
    } while (window == FullBuild && nextSlice != work.size());
    if (nextSlice != work.size())
        return false;
    nextSlice = 0;
    return true;
}

void RayWorldGeometryBuild::Run(uint32_t window)
{
    const auto start = std::chrono::steady_clock::now();
    try {
        switch (step) {
        case Step::Plan:
            std::terminate();
        case Step::Open:
            reader = std::make_unique<MeshArtifactReader>(recovery[nextArtifact].artifact);
            step = Step::Decode;
            break;
        case Step::Decode:
            decodedMesh = reader->Read();
            reader.reset();
            step = Step::BuildRecovered;
            break;
        case Step::BuildRecovered:
            if (BuildSlices(recovery[nextArtifact].slices, window)) {
                decodedMesh.reset();
                step = ++nextArtifact == recovery.size() ? Step::BuildResident : Step::Open;
            }
            break;
        case Step::BuildResident:
            if (!BuildSlices(resident, window))
                break;
            meshBasis.reset();
            meshPageBuild = std::make_unique<RayMeshPageBuild>(meshes, wideParts.empty() ? nullptr : &wideParts);
            step = Step::PackMeshes;
            if (window != FullBuild)
                break;
            [[fallthrough]];
        case Step::PackMeshes:
            do {
                if (meshPageBuild->Advance(window)) {
                    meshPage = meshPageBuild->Take();
                    meshPageBuild.reset();
                    MakeRefitPlan();
                    meshes.clear();
                    wideParts.clear();
                    meshCandidate->referenceAreas.resize(meshPage.triangles.size());
                    step = Step::BuildReferenceAreas;
                    break;
                }
            } while (window == FullBuild);
            if (window != FullBuild)
                break;
            [[fallthrough]];
        case Step::BuildReferenceAreas: {
            const auto end =
                nextReferenceArea + std::min<size_t>(window, meshPage.triangles.size() - nextReferenceArea);
            for (; nextReferenceArea != end; ++nextReferenceArea) {
                const auto &triangle = meshPage.triangles[nextReferenceArea];
                const auto point = [&](uint32_t index) {
                    const auto &p = meshPage.positions[index];
                    return glm::vec3(p.x, p.y, p.z);
                };
                meshCandidate->referenceAreas[nextReferenceArea] =
                    0.5f * glm::length(glm::cross(point(triangle.b) - point(triangle.a),
                                                  point(triangle.c) - point(triangle.a)));
            }
            if (nextReferenceArea != meshPage.triangles.size())
                break;
            step = Step::CollectInstances;
            if (window != FullBuild)
                break;
            [[fallthrough]];
        }
        case Step::CollectInstances: {
            const auto &draws = world->DrawCalls().drawCalls;
            const auto &records = world->SurfaceRecords();
            if (!nextInstanceDraw && sharedMeshes) {
                rays.reserve(sharedMeshes->draws.size());
                shadowInstances.reserve(sharedMeshes->draws.size());
            }
            const auto end = nextInstanceDraw + std::min<size_t>(window, draws.size() - nextInstanceDraw);
            for (; nextInstanceDraw != end; ++nextInstanceDraw) {
                const auto &draw = draws[nextInstanceDraw];
                if (!draw.indexCount)
                    continue;
                RayMeshPlacement placement;
                std::array<uint32_t, 2> triangles;
                float cachedPower = -1.0f;
                if (sharedMeshes) {
                    if (nextPlacement == sharedMeshes->draws.size() ||
                        sharedMeshes->draws[nextPlacement].surfaceId != draw.surfaceId)
                        throw std::logic_error("World mesh revision reused with a different frozen draw order");
                    const auto &cachedDraw = sharedMeshes->draws[nextPlacement];
                    placement = cachedDraw.placement;
                    triangles = {cachedDraw.triangleStart, cachedDraw.triangleCount};
                    if (draw.material && !draw.parameterBlock &&
                        draw.material.get() == cachedDraw.cachedMaterial &&
                        draw.material->GetVersion() == cachedDraw.cachedMaterialVersion) {
                        cachedPower = cachedDraw.cachedEmissivePower;
                    }
                } else {
                    const auto mesh = instances[nextPlacement].mesh;
                    placement = meshPage.placements[mesh];
                    triangles = triangleRanges[mesh];
                    const InxMaterial *matPtr = draw.material && !draw.parameterBlock ? draw.material.get() : nullptr;
                    const uint64_t matVer = matPtr ? matPtr->GetVersion() : 0u;
                    const float matPower = matPtr ? RayEmissivePower(*matPtr, nullptr) : 0.0f;
                    if (matPtr)
                        cachedPower = matPower;
                    meshCandidate->draws.push_back({draw.surfaceId, placement, GetMeshSlice(draw), draw.meshDataOwner,
                                                    draw.meshAssetGuid, draw.meshRuntimeVersion, SourceOf(draw),
                                                    triangles[0], triangles[1], matPtr, matVer, matPower});
                }
                ++nextPlacement;
                if (placement.root != kInvalidRayIndex) {
                    surfaceCount = std::max(surfaceCount, size_t{draw.surfaceId} + 1);
                    rays.push_back({placement, draw.worldMatrix, draw.surfaceId, draw.layerMask});
                    const glm::uvec4 lighting = records ? records->Lighting(draw.surfaceId) : glm::uvec4(0u);
                    shadowInstances.push_back(
                        {draw.surfaceId, draw.layerMask, lighting.w != 0u, lighting.z != 0u, draw.worldMatrix, {}});
                    if (draw.material) {
                        const auto power =
                            cachedPower >= 0.0f ? cachedPower : RayEmissivePower(*draw.material, draw.parameterBlock.get());
                        if (power > 0.0f) {
                            emissiveSources.push_back({draw.surfaceId, triangles[0], triangles[1], power});
                        }
                    }
                }
            }
            if (nextInstanceDraw != draws.size())
                break;
            if (sharedMeshes && nextPlacement != sharedMeshes->draws.size())
                throw std::logic_error("World mesh revision reused with a different frozen draw count");
            instanceBuild =
                std::make_unique<RayInstancePageBuild>(rays, sharedMeshes ? sharedMeshes->topology : nullptr);
            step = Step::BuildInstances;
            if (window != FullBuild)
                break;
            [[fallthrough]];
        }
        case Step::BuildInstances:
            do {
                if (instanceBuild->Advance(window)) {
                    instancePage = instanceBuild->Take();
                    instanceBuild.reset();
                    const auto &lighting = world->Lighting();
                    shadowChanges = std::make_unique<RayShadowChanges>(
                        sharedMeshes ? &sharedMeshes->shadowHistory : nullptr, std::move(shadowInstances), instancePage,
                        lighting ? *lighting : kNoWorldLighting, surfaceCount,
                        NeedsDeformation() || !deformed.empty());
                    step = Step::UpdateShadows;
                    break;
                }
            } while (window == FullBuild);
            if (window != FullBuild)
                break;
            [[fallthrough]];
        case Step::UpdateShadows:
            do {
                uint32_t shadowBudget = window;
                if (shadowChanges->Advance(shadowBudget)) {
                    shadowHistory = shadowChanges->Take();
                    shadowChanges.reset();
                    emissiveBuild = std::make_unique<RayEmissiveBuild>(
                        emissiveSources, (meshCandidate ? meshCandidate : sharedMeshes)->ReferenceAreas(), instancePage,
                        surfaceCount);
                    step = Step::BuildEmissiveTable;
                    break;
                }
            } while (window == FullBuild);
            if (window != FullBuild)
                break;
            [[fallthrough]];
        case Step::BuildEmissiveTable:
            do {
                if (emissiveBuild->Advance(window)) {
                    emissiveBuild.reset();
                    if (sharedMeshes && NeedsDeformation()) {
                        step = Step::Deform;
                        break;
                    }
                    StartUpload(meshCandidate ? RayPageUpload(meshPage)
                                              : RayPageUpload(instancePage, RayGeometryStatus::Ready,
                                                              shadowHistory.serial, shadowHistory.stamps));
                    step = Step::Upload;
                    break;
                }
            } while (window == FullBuild);
            break;
        case Step::Upload:
        case Step::Deform:
            std::terminate();
        }
    } catch (...) {
        failure = std::current_exception();
    }
    elapsed = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

void RayWorldGeometryBuild::MakeRefitPlan()
{
    std::vector<uint32_t> vertexBases;
    vertexBases.reserve(meshes.size());
    uint32_t vertexBase = 0, triangleBase = 0;
    for (const auto &mesh : meshes) {
        const auto count = static_cast<uint32_t>(mesh.triangles.size());
        triangleRanges.push_back({triangleBase, count});
        triangleBase += count;
        vertexBases.push_back(vertexBase);
        vertexBase += static_cast<uint32_t>(mesh.positions.size());
    }
    std::vector<std::shared_ptr<const RayRefitTopology>> topologies(meshes.size());
    for (const auto &instance : instances) {
        auto &mesh = meshes[instance.mesh];
        if (!mesh.gpuRefit || mesh.nodes.empty())
            continue;
        auto &topology = topologies[instance.mesh];
        if (!topology)
            topology = std::make_shared<RayRefitTopology>(RayRefitTopology{
                std::move(mesh.sourceVertices), std::move(mesh.refitLeaves), std::move(mesh.refitLevels)});
        const auto &draw = *instance.draw;
        const auto *skinSource = SourceOf(draw) == DeformationSource::Skin ? draw.meshVertices : nullptr;
        if (skinSource)
            bindPoseBuffers.try_emplace(skinSource);
        bindPoseSources.push_back(skinSource);
        deformed.push_back({draw.surfaceId, static_cast<uint32_t>(instance.mesh),
                            meshPage.placements[instance.mesh].root, vertexBases[instance.mesh],
                            static_cast<uint32_t>(mesh.nodes.size()), topology});
    }
}

void RayWorldGeometryBuild::StartUpload(const RayPageUpload &page)
{
    layout = page;
    uploadedBytes = 0;
    uploadSection = 0;
    sectionOffset = 0;
}

uint64_t RayWorldGeometryBuild::UploadBytes(uint64_t remaining, uint64_t window) const
{
    if (!remaining)
        return 0;
    const auto capacity = std::max<uint64_t>(sizeof(RayGeometryWord), remaining);
    const auto bytes = std::min(capacity, window);
    const uint64_t pending = meshCandidate && meshCandidate->buffer && skinUpload != bindPoseBuffers.end()
                                 ? uint64_t{skinUpload->first->size()} * sizeof(Vertex) - skinUploadedBytes
                                 : layout->bytes - uploadedBytes;
    return std::min(pending, bytes / sizeof(RayGeometryWord) * sizeof(RayGeometryWord));
}

bool RayWorldGeometryBuild::Upload(rhi::Device &device, uint64_t bytes)
{
    if (meshCandidate && meshCandidate->buffer && skinUpload != bindPoseBuffers.end()) {
        const auto &vertices = *skinUpload->first;
        auto &target = skinUpload->second;
        const uint64_t totalBytes = vertices.size() * sizeof(Vertex);
        if (!target)
            target = AllocatePage(device, totalBytes);
        const auto *source = reinterpret_cast<const std::byte *>(vertices.data()) + skinUploadedBytes;
        WritePage(device, *target, skinUploadedBytes, source, bytes);
        skinUploadedBytes += bytes;
        if (skinUploadedBytes == totalBytes) {
            skinUploadedBytes = 0;
            ++skinUpload;
        }
        if (skinUpload == bindPoseBuffers.end()) {
            step = Step::Deform;
            for (size_t i = 0; i < bindPoseSources.size(); ++i)
                if (bindPoseSources[i])
                    meshCandidate->refit.meshes[i].bindPoseVertices = bindPoseBuffers.at(bindPoseSources[i]);
        }
        return false;
    }
    if (!buffer)
        buffer = AllocatePage(device, layout->bytes);
    while (bytes) {
        const auto section = layout->Section(uploadSection);
        const auto part = std::min<uint64_t>(bytes, section.bytes - sectionOffset);
        if (part) {
            const auto *data = static_cast<const std::byte *>(section.data) + sectionOffset;
            WritePage(device, *buffer, uploadedBytes, data, part);
            uploadedBytes += part;
            sectionOffset += part;
            bytes -= part;
        }
        if (sectionOffset == section.bytes) {
            ++uploadSection;
            sectionOffset = 0;
        }
    }
    if (uploadedBytes != layout->bytes)
        return false;
    if (meshCandidate && !meshCandidate->buffer) {
        meshCandidate->buffer = std::move(buffer);
        skinUpload = bindPoseBuffers.begin();
        if (!deformed.empty()) {
            meshCandidate->refit = UploadRayRefitPlan(device, std::move(deformed));
            topologyUploadBytes = meshCandidate->refit.buffer->GetByteSize();
        }
        meshPage = {};
        if (!meshCandidate->refit.meshes.empty()) {
            if (skinUpload == bindPoseBuffers.end())
                step = Step::Deform;
            return false;
        }
        StartUpload(RayPageUpload(instancePage, RayGeometryStatus::Ready, shadowHistory.serial, shadowHistory.stamps));
        return false;
    }
    return true;
}

std::shared_ptr<const RayWorldMeshPage> RayWorldGeometryBuild::PublishedMeshes()
{
    if (meshCandidate) {
        // A binary TLAS has at most twice as many links as instance records.
        constexpr auto topologyBytesPerDraw = 2 * sizeof(spatial::BvhLink) + sizeof(uint32_t);
        const auto shadowBytes = shadowHistory.instances.capacity() * sizeof(RayShadowInstance) +
                                 shadowHistory.stamps.capacity() * sizeof(RayGeometryWord);
        uint64_t refitBytes = meshCandidate->refit.meshes.capacity() * sizeof(RayRefitMesh);
        for (const auto &mesh : meshCandidate->refit.meshes)
            refitBytes += mesh.levels.capacity() * sizeof(RayRefitRange);
        storage->ReduceTo(meshCandidate->draws.capacity() * (sizeof(DrawMeshPlacement) + topologyBytesPerDraw) +
                          meshCandidate->referenceAreas.capacity() * sizeof(float) + shadowBytes +
                          refitBytes);
        meshCandidate->storage = std::move(storage);
        sharedMeshes = std::move(meshCandidate);
    }
    sharedMeshes->topology = std::move(instancePage.topology);
    sharedMeshes->shadowHistory = std::move(shadowHistory);
    return std::move(sharedMeshes);
}

RayWorldGeometry::RayWorldGeometry(FrameWorkOwner &owner, rhi::Device &device, rhi::ComputeQueue &queue)
    : m_owner(owner), m_device(device), m_queue(queue)
{
    FrameWorkSource source;
    source.observe = [this] { Observe(); };
    source.refresh = source.observe;
    source.describe = [this] { return Describe(); };
    source.advance = [this](bool gpu, uint64_t) { return Advance(gpu); };
    m_source = owner.AddSource(std::move(source));
}

RayWorldGeometry::~RayWorldGeometry()
{
    m_owner.RemoveSource(m_source);
    if (m_job.IsValid()) {
        m_job.Cancel();
        JobSystem::Get().WaitPassiveCompletion(m_job);
    }
}

RayWorldGeometryBinding RayWorldGeometry::Acquire(const std::shared_ptr<const RenderWorldFrame> &world,
                                                  std::shared_ptr<const RayWorldGeometryPublication> &publication)
{
    const auto revision = GetRevision(*world);
    // Let the request finish while transforms for the same draw slots arrive.
    // A completed publication is validated against the requested frame below.
    if (publication && publication->status == RayGeometryStatus::Pending &&
        revision.SharesDrawSlots(publication->revision))
        return {{}, {}, true};
    if (!publication || (publication->revision != revision &&
                         (!revision.SharesDrawSlots(publication->revision) ||
                          revision.lighting != publication->revision.lighting ||
                          !SameRayInstances(*publication->source, *world)))) {
        auto meshes = publication && publication->revision.meshes == revision.meshes ? publication->meshes : nullptr;
        auto meshBasis = publication && revision.SharesWorld(publication->revision)
                             ? (publication->meshes ? publication->meshes : publication->meshBasis)
                             : nullptr;
        publication.reset();
        m_publications.erase(std::remove_if(m_publications.begin(), m_publications.end(),
                                            [](const auto &entry) { return entry.expired(); }),
                             m_publications.end());
        for (const auto &entry : m_publications) {
            auto value = entry.lock();
            if (!value || !revision.SharesWorld(value->revision))
                continue;
            if (!meshBasis && value->meshes)
                meshBasis = value->meshes;
            if (value->revision.meshes != revision.meshes)
                continue;
            if (value->revision == revision) {
                publication = std::move(value);
                break;
            }
            if (!meshes)
                meshes = value->meshes;
        }
        if (!publication) {
            auto value = std::make_shared<RayWorldGeometryPublication>(world);
            value->meshes = std::move(meshes);
            if (!value->meshes && meshBasis) {
                if (SameResidentRayDraws(*world, *meshBasis))
                    value->meshes = std::move(meshBasis);
                else
                    value->meshes = RebindResidentRayDraws(*world, meshBasis, m_owner);
            }
            if (!value->meshes)
                value->meshBasis = std::move(meshBasis);
            m_publications.emplace_back(value);
            if (!TryPublishInlineInstances(value))
                m_owner.Wake(m_source);
            publication = std::move(value);
        }
    }
    if (publication->buffer) {
        // Histories compare the immutable slot layout's ownership. A rebound
        // layout can share the same physical BLAS buffer and still invalidate history.
        auto meshBuffer = std::shared_ptr<const rhi::BufferResource>(
            publication->meshes, publication->meshes->buffer.get());
        return {publication->buffer, std::move(meshBuffer), false,
                publication->visibilitySerial, publication->visibilityLighting, publication->producer};
    }
    if (publication->status == RayGeometryStatus::Pending)
        return {{}, {}, true};
    if (!m_unavailableBuffer) {
        const RayPageUpload layout(RayInstancePage{}, RayGeometryStatus::Unavailable);
        auto buffer = AllocatePage(m_device, layout.bytes);
        WritePage(m_device, *buffer, 0, layout.Section(0).data, layout.bytes);
        m_unavailableBuffer = std::move(buffer);
    }
    if (!m_emptyMeshBuffer) {
        const RayPageUpload layout(RayMeshPage{});
        auto buffer = AllocatePage(m_device, layout.bytes);
        WritePage(m_device, *buffer, 0, layout.Section(0).data, layout.bytes);
        m_emptyMeshBuffer = std::move(buffer);
    }
    return {m_unavailableBuffer, m_emptyMeshBuffer, false};
}

std::shared_ptr<RayWorldGeometryPublication> RayWorldGeometry::FindPending() const
{
    for (const auto &entry : m_publications) {
        auto value = entry.lock();
        if (value && value->world)
            return value;
    }
    return {};
}

bool RayWorldGeometry::TryPublishInlineInstances(const std::shared_ptr<RayWorldGeometryPublication> &publication)
{
    if (m_active || m_job.IsValid() || !publication->meshes ||
        publication->meshes->draws.size() > InlineWorkWindow) {
        return false;
    }
    if (!m_owner.CanAdmitResource(FrameWorkResource::Cpu, 0, true))
        return false;

    uint64_t workspace = 3 * sizeof(RayGeometryWord);
    workspace = AddStorage(
        workspace,
        publication->meshes->draws.size() * (640u + sizeof(RayShadowInstance) + sizeof(RayEmissiveSource)) +
            publication->meshes->shadowHistory.stamps.size() * 2u * sizeof(RayGeometryWord));
    for (const auto &draw : publication->meshes->draws)
        workspace = AddStorage(workspace, uint64_t{draw.triangleCount} * sizeof(RayGeometryWord));
    if (workspace > m_owner.CpuStorageLimit())
        return false;
    auto storage = m_owner.TryReserveCpuStorage(workspace);
    if (!storage)
        return false;

    auto build = std::make_shared<RayWorldGeometryBuild>();
    build->publication = publication;
    build->world = std::move(publication->world);
    build->sharedMeshes = publication->meshes;
    build->workspace = workspace;
    build->storage = std::move(storage);
    build->step = RayWorldGeometryBuild::Step::CollectInstances;

    const auto opportunity = m_owner.Opportunity();
    const auto cpuGrant = m_owner.RecordAcceptedResource(FrameWorkResource::Cpu, 0);
    build->Run(FullBuild);
    m_owner.ObserveResource(FrameWorkResource::Cpu, build->elapsed, opportunity, cpuGrant);

    if (build->failure) {
        try {
            std::rethrow_exception(build->failure);
        } catch (const std::exception &error) {
            INXLOG_ERROR("World ray geometry preparation failed: ", error.what());
        }
        publication->status = RayGeometryStatus::Unavailable;
        return true;
    }

    if (build->step == RayWorldGeometryBuild::Step::Deform && m_deformationProgram &&
        m_deformationProgram->CanPublish() && m_deformationProgram->TryPublish() &&
        m_owner.CanAdmitResource(FrameWorkResource::Gpu, m_deformationNanoseconds, true)) {
        try {
            FrameWorkOwner::Scope host(m_owner);
            build->PrepareDeformation(m_device, m_queue, m_deformationProgram);
            if (m_owner.CanAdmitResource(FrameWorkResource::Transfer, build->deformation->TransferBytes(), true) &&
                SubmitDeformation(*build, *publication))
                return true;
        } catch (const std::exception &error) {
            INXLOG_ERROR("World ray deformation preparation failed: ", error.what());
            publication->status = RayGeometryStatus::Unavailable;
            return true;
        }
    }

    if (build->step == RayWorldGeometryBuild::Step::Upload) {
        const auto bytes = build->UploadBytes(m_owner.ResourceRemaining(FrameWorkResource::Transfer));
        if (bytes > 0 && m_owner.CanAdmitResource(FrameWorkResource::Transfer, bytes, true)) {
            try {
                const bool done = build->Upload(m_device, bytes);
                m_owner.RecordAcceptedResource(FrameWorkResource::Transfer,
                                               bytes + std::exchange(build->topologyUploadBytes, 0));
                if (done) {
                    publication->buffer = std::move(build->buffer);
                    publication->visibilitySerial = build->VisibilitySerial();
                    publication->meshes = build->PublishedMeshes();
                    publication->meshBasis.reset();
                    publication->status = RayGeometryStatus::Ready;
                    return true;
                }
            } catch (const std::exception &error) {
                INXLOG_ERROR("World ray geometry upload failed: ", error.what());
                publication->status = RayGeometryStatus::Unavailable;
                return true;
            }
        }
    }

    m_active = std::move(build);
    return false;
}

void RayWorldGeometry::Observe()
{
    m_deformations.erase(std::remove_if(m_deformations.begin(), m_deformations.end(), [&](const auto &work) {
        if (!work.job->IsComplete())
            return false;
        const auto elapsed = work.job->Elapsed();
        m_owner.ObserveResource(FrameWorkResource::Gpu, elapsed, work.opportunity, work.gpuGrant);
        m_owner.ObserveResource(FrameWorkResource::Transfer, work.job->TransferBytes(),
                                work.opportunity, work.transferGrant);
        if (elapsed)
            m_deformationNanoseconds = elapsed;
        return true;
    }), m_deformations.end());
    if (!m_job.IsValid() || !m_job.IsComplete())
        return;
    m_job = {};
    CollectReceipt();
}

void RayWorldGeometry::CollectReceipt()
{
    m_owner.ObserveResource(m_workResource, m_active->elapsed, m_submittedOpportunity, m_workGrant);
    if (m_active->step != RayWorldGeometryBuild::Step::BuildRecovered)
        m_active->decodeStorage.reset();
}

RayDeformationProgram &RayWorldGeometry::PrepareDeformationProgram()
{
    if (!m_deformationProgram)
        m_deformationProgram = std::make_shared<RayDeformationProgram>(
            m_device, LoadBuiltinSceneProgram(BuiltinSceneProgram::RayDeformation));
    return *m_deformationProgram;
}

bool RayWorldGeometry::SubmitDeformation(RayWorldGeometryBuild &build, RayWorldGeometryPublication &publication)
{
    if (!build.deformation->Submit())
        return false;
    const auto gpuGrant = m_owner.RecordAcceptedResource(FrameWorkResource::Gpu, m_deformationNanoseconds);
    const auto transferGrant =
        m_owner.RecordAcceptedResource(FrameWorkResource::Transfer, build.deformation->TransferBytes());
    m_deformations.push_back({build.deformation, m_owner.Opportunity(), gpuGrant, transferGrant});
    // The graph imports this exact producer and orders the GPU read after it.
    publication.buffer = build.deformation->Output();
    publication.producer = build.deformation->Submission();
    publication.visibilitySerial = build.VisibilitySerial();
    publication.meshes = build.PublishedMeshes();
    publication.meshBasis.reset();
    publication.status = RayGeometryStatus::Ready;
    m_owner.Wake(m_source);
    return true;
}

FrameWorkFacts RayWorldGeometry::Describe()
{
    FrameWorkFacts facts;
    if (m_active) {
        facts.pending = true;
        if (m_active->step == RayWorldGeometryBuild::Step::Deform) {
            if (m_active->publication.expired()) {
                facts.host.ready = true;
                return facts;
            }
            if (!m_active->deformation) {
                facts.workerBusy = m_deformationProgram && !m_deformationProgram->CanPublish();
                facts.host.ready = !facts.workerBusy && m_owner.CanAdmitResource(FrameWorkResource::Cpu, 0);
            } else {
                facts.gpu.ready =
                    m_owner.CanAdmitResource(FrameWorkResource::Gpu, m_deformationNanoseconds, true) &&
                    m_owner.CanAdmitResource(FrameWorkResource::Transfer, m_active->deformation->TransferBytes(), true);
            }
            return facts;
        }
        facts.workerBusy = m_job.IsValid();
        if (!facts.workerBusy) {
            const auto resource = m_active->Resource();
            const auto prediction = m_active->PredictWork(m_owner, resource);
            facts.host.ready = m_active->publication.expired() || m_active->failure ||
                               ((resource != FrameWorkResource::Transfer || prediction != 0) &&
                                m_owner.CanAdmitResource(resource, prediction, resource == FrameWorkResource::Transfer));
            facts.ioReady = facts.host.ready && resource == FrameWorkResource::Io;
        }
    } else if (FindPending()) {
        facts.pending = true;
        facts.host.ready = m_owner.CanAdmitResource(FrameWorkResource::Cpu, 0);
    } else {
        facts.pending = facts.gpuBusy = !m_deformations.empty();
    }
    return facts;
}

bool RayWorldGeometry::Advance(bool gpu)
{
    if (m_job.IsValid())
        return false;
    const auto publication = m_active ? m_active->publication.lock() : FindPending();
    if (!publication) {
        const bool wasActive = static_cast<bool>(m_active);
        m_active.reset();
        return wasActive;
    }
    try {
        if (!m_active) {
            auto build = std::make_shared<RayWorldGeometryBuild>();
            build->publication = publication;
            build->world = std::move(publication->world);
            build->sharedMeshes = publication->meshes;
            build->meshBasis = publication->meshBasis;
            if (build->sharedMeshes) {
                build->step = RayWorldGeometryBuild::Step::CollectInstances;
                build->workspace = AddStorage(
                    build->workspace,
                    build->sharedMeshes->draws.size() * (640u + sizeof(RayShadowInstance) + sizeof(RayEmissiveSource)) +
                        build->sharedMeshes->shadowHistory.stamps.size() * 2u * sizeof(RayGeometryWord));
                for (const auto &draw : build->sharedMeshes->draws)
                    build->workspace =
                        AddStorage(build->workspace, uint64_t{draw.triangleCount} * sizeof(RayGeometryWord));
            }
            m_active = std::move(build);
        }
        if (m_active->failure)
            std::rethrow_exception(m_active->failure);
        constexpr std::array stages{"Plan", "Open", "Decode", "Build recovered meshes", "Build resident meshes",
                                    "Pack meshes", "Reference areas", "Collect instances", "Build instances",
                                    "Update shadows", "Build emissive table", "Upload", "Deform"};
        publication->preparation = stages[static_cast<size_t>(m_active->step)];
        const auto resource = m_active->Resource();
        const auto prediction = m_active->PredictWork(m_owner, resource);
        if (resource == FrameWorkResource::Transfer && !prediction)
            return false;
        if (resource != FrameWorkResource::Gpu &&
            !m_owner.CanAdmitResource(resource, prediction, resource == FrameWorkResource::Transfer))
            return false;
        if (resource == FrameWorkResource::Transfer) {
            const bool done = m_active->Upload(m_device, prediction);
            m_owner.RecordAcceptedResource(resource, prediction + std::exchange(m_active->topologyUploadBytes, 0));
            if (done) {
                if (m_active->NeedsDeformation()) {
                    m_active->step = RayWorldGeometryBuild::Step::Deform;
                    return true;
                }
                publication->buffer = std::move(m_active->buffer);
                publication->visibilitySerial = m_active->VisibilitySerial();
                publication->meshes = m_active->PublishedMeshes();
                publication->meshBasis.reset();
                publication->status = RayGeometryStatus::Ready;
                m_active.reset();
            }
            return true;
        }
        if (resource == FrameWorkResource::Gpu) {
            if (!m_active->deformation) {
                if (m_deformationProgram && !m_deformationProgram->CanPublish())
                    return false;
                const auto before = std::chrono::steady_clock::now();
                const auto opportunity = m_owner.Opportunity();
                const auto grant = m_owner.RecordAcceptedResource(FrameWorkResource::Cpu, 0);
                if (PrepareDeformationProgram().TryPublish())
                    m_active->PrepareDeformation(m_device, m_queue, m_deformationProgram);
                const auto elapsed = std::chrono::steady_clock::now() - before;
                m_owner.ObserveResource(FrameWorkResource::Cpu,
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
                                        opportunity, grant);
                return true;
            }
            if (!gpu || !SubmitDeformation(*m_active, *publication))
                return false;
            m_active.reset();
            return true;
        }
        auto &jobs = JobSystem::Get();
        if (m_active->step == RayWorldGeometryBuild::Step::Plan) {
            // Planning runs inside the frame owner's measured host scope. Keep
            // the worker allowance available to start the accepted build here.
            const bool supported = m_active->Plan(jobs.IsInline() ? InlineWorkWindow : FullBuild,
                                                  std::max(1u, jobs.GetWorkerCount()), m_owner.CpuStorageLimit());
            if (supported && m_active->step != RayWorldGeometryBuild::Step::Plan && m_active->hasDeformedMeshes)
                PrepareDeformationProgram();
            m_owner.ReportProgress();
            if (!supported) {
                publication->status = RayGeometryStatus::Unavailable;
                m_active.reset();
            }
            return true;
        }
        const auto decode = m_active->step == RayWorldGeometryBuild::Step::Decode ? m_active->DecodeWorkspace() : 0;
        if (AddStorage(m_active->workspace, decode) > m_owner.CpuStorageLimit())
            throw std::length_error("Build and mesh decode need " +
                                    std::to_string(AddStorage(m_active->workspace, decode)) +
                                    " CPU bytes, exceeding the limit of " + std::to_string(m_owner.CpuStorageLimit()));
        if (!m_active->storage) {
            m_active->storage = m_owner.TryReserveCpuStorage(m_active->workspace);
            if (!m_active->storage) {
                publication->preparation = "Wait for CPU workspace";
                return false;
            }
        }
        if (decode) {
            m_active->decodeStorage = m_owner.TryReserveCpuStorage(decode);
            if (!m_active->decodeStorage)
                return false;
        }
        if (!jobs.IsInline())
            m_job = jobs.Schedule([build = m_active] { build->Run(FullBuild); },
                                  resource == FrameWorkResource::Io ? JobDomain::IO : JobDomain::Render,
                                  JobPriority::Low, JobAffinity::WorkerOnly);
        m_workResource = resource;
        m_submittedOpportunity = m_owner.Opportunity();
        m_workGrant = m_owner.RecordAcceptedResource(resource, prediction);
        if (jobs.IsInline()) {
            const auto step = m_active->step;
            m_active->Run(InlineWorkWindow);
            // Price another slice from the observed cost only within this build stage.
            // Unknown stages still use the owner's calibration allowance.
            m_active->inlineCpuNanoseconds = resource == FrameWorkResource::Cpu && m_active->step == step
                                                 ? std::max<uint64_t>(m_active->elapsed, 1)
                                                 : 0;
            CollectReceipt();
        }
    } catch (const std::exception &error) {
        INXLOG_ERROR("World ray geometry preparation failed: ", error.what());
        publication->world.reset();
        publication->status = RayGeometryStatus::Unavailable;
        m_active.reset();
    }
    return true;
}
} // namespace infernux::raytracing
