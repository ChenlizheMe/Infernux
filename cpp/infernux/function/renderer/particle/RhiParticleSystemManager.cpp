#include "RhiParticleSystemManager.h"

#include "BuiltinParticleProgram.h"
#include "ParticleComputePipeline.h"
#include "ParticleComputePreflight.h"
#include "ParticleGpuBounds.h"
#include "ParticleGpuCuller.h"
#include "ParticleGpuGraphicsProgram.h"
#include "ParticleGpuMigrator.h"
#include "ParticleGpuRenderer.h"
#include "ParticleGpuRibbonTopology.h"
#include "ParticleGpuRuntime.h"
#include "ParticleGpuSorter.h"
#include "ParticleGpuSpawnDomain.h"
#include "ParticleMeshPacking.h"
#include "ParticleSceneSources.h"

#include <function/renderer/RhiSceneRenderer.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernux::particle
{
namespace
{

constexpr uint32_t kRequiredParticleStorageBuffersPerStage = 12;
constexpr uint32_t kFusedUpdateStorageBuffersThreshold = 16;

void SetError(std::string *error, std::string message)
{
    if (error)
        *error = std::move(message);
}

bool IsFiniteTransforms(const GpuParticleTransforms &transforms) noexcept
{
    const auto finite = [](const auto &matrix) {
        return std::all_of(matrix.begin(), matrix.end(), [](float value) { return std::isfinite(value); });
    };
    return finite(transforms.emitterToWorld) && finite(transforms.worldToEmitter) &&
           finite(transforms.simulationToWorld) && finite(transforms.worldToSimulation);
}

bool IsValidFrameRequest(const GpuParticleFrameRequest &request) noexcept
{
    if (!std::isfinite(request.deltaTime) || request.deltaTime < 0.0f)
        return false;
    if (request.boundsMode != GpuParticleBoundsMode::Automatic && request.boundsMode != GpuParticleBoundsMode::Manual)
        return false;
    if (request.offscreenPolicy != GpuParticleOffscreenPolicy::AlwaysSimulate &&
        request.offscreenPolicy != GpuParticleOffscreenPolicy::PauseWhenOffscreen)
        return false;
    if (request.boundsMode == GpuParticleBoundsMode::Manual) {
        for (size_t axis = 0; axis < request.manualBoundsLower.size(); ++axis) {
            if (!std::isfinite(request.manualBoundsLower[axis]) || !std::isfinite(request.manualBoundsUpper[axis]) ||
                request.manualBoundsLower[axis] > request.manualBoundsUpper[axis])
                return false;
        }
    }
    return true;
}

CompiledParticleShader LoadBuiltinCompute(BuiltinParticleProgram program)
{
    return std::make_shared<const ShaderTargetCode>(LoadBuiltinParticleProgram(program));
}

GpuBillboardTextureResolver MakeSceneMaterialTextureResolver(RhiSceneRenderer &scene,
                                                             std::shared_ptr<InxMaterial> material)
{
    return [scenePtr = &scene, material = std::move(material),
            textureViews = std::unordered_map<std::string, std::weak_ptr<const rhi::TextureGpuView>>{}](
               const std::string &guid, const std::string &binding,
               GpuParticleTextureRequest) mutable -> GpuBillboardTextureLease {
        const MaterialTextureSampler *samplerSpec = material ? material->GetTextureSampler(binding) : nullptr;
        auto texture = scenePtr->ResolveSampledTexture(guid, samplerSpec);
        if (!texture)
            return {};
        const auto handle = texture->GetView();
        const auto sampler = texture->GetSampler();
        auto &previous = textureViews[binding + "|" + guid];
        auto view = previous.lock();
        if (!view || view->GetView() != handle || view->GetSampler() != sampler) {
            const uint64_t revision = (static_cast<uint64_t>(handle.generation) << 32u) | handle.index;
            view = std::make_shared<const rhi::TextureGpuView>(
                guid.empty() ? "white" : guid, revision, texture->GetTexture(), handle, sampler,
                texture->GetResidentBytes(), texture, texture->GetFormat(), texture->GetViewDesc(),
                texture->GetUploadSubmission());
            previous = view;
        }
        return {GpuBillboardTextureStatus::Ready, handle, sampler, {}, std::move(view)};
    };
}

bool PrepareOutputShaderProgram(GpuParticleOutputProgram &output, std::string *error)
{
    if (output.shaderProgram)
        return true;
    if (!output.material || output.material->IsDeleted()) {
        SetError(error, "GPU particle output '" + output.stableId + "' requires a valid native material");
        return false;
    }
    ShaderLoader::PrepareMaterial(*output.material);
    output.shaderProgram = output.material->GetSelectedShaderArtifact();
    if (!output.shaderProgram || output.shaderProgram->domain != ShaderProgramDomain::ParticleSprite) {
        SetError(error, "GPU particle output '" + output.stableId + "' requires a particle Surface shader");
        return false;
    }
    const auto &state = output.material->GetRenderState();
    output.fallbackMaterial = {
        state.renderQueue,
        state.blendEnable,
        state.depthTestEnable,
        state.depthWriteEnable,
        state.srcColorBlendFactor == MaterialBlendFactor::One &&
            state.dstColorBlendFactor == MaterialBlendFactor::OneMinusSourceAlpha,
    };
    return true;
}

} // namespace

struct RhiParticleSystemManager::Impl
{
    struct Emitter
    {
        struct Output
        {
            uint64_t id = 0;
            std::string stableId;
            GpuParticleOutputType type = GpuParticleOutputType::Sprite;
            ParticleOutputSemantics semantics;
            std::shared_ptr<ParticleGpuOutputRenderer> renderer;
        };

        uint64_t id = 0;
        uint64_t graphInstanceId = 0;
        uint32_t slot = 0;
        uint64_t ownerObjectId = 0;
        uint32_t ownerLayerMask = 1u;
        uint64_t artifactRevision = 0;
        std::string stableId;
        bool statePreservedOnPublish = false;
        bool resetPending = false;
        bool hasRenderPublication = false;
        bool exportedThisFrame = false;
        GpuParticleTransforms transforms{};
        std::vector<GpuParticleFrameRequest> pendingRequests;
        GpuParticleEmitterProgram sourceProgram;
        std::unique_ptr<ParticleGpuRuntime> runtime;
        std::unique_ptr<ParticleGpuBounds> bounds;
        std::shared_ptr<ParticleGpuRibbonTopology> ribbonTopology;
        std::shared_ptr<ParticleGpuMigrator> migration;
        std::shared_ptr<Emitter> migrationSource;
        std::vector<Output> outputs;
    };

    using EmitterMap = std::map<uint64_t, std::shared_ptr<Emitter>>;

    rhi::Device *device = nullptr;
    ParticleGpuDrawRegistry *drawRegistry = nullptr;
    RhiSceneRenderer *scene = nullptr;
    GpuBillboardTextureResolver textureResolver;
    GpuParticleVectorFieldTextureResolver vectorFieldResolver;
    GpuParticleSkinnedMeshResolver skinnedMeshResolver;

    std::shared_ptr<const GpuParticleCullProgramStorage> cullProgram;
    std::shared_ptr<const GpuParticleSortProgramStorage> sortProgram;
    std::shared_ptr<const GpuParticleBoundsProgramStorage> boundsProgram;
    std::shared_ptr<const GpuParticleMigrationProgramStorage> migrationProgram;
    std::shared_ptr<const GpuParticleSpawnProgramStorage> spawnProgram;
    std::shared_ptr<const GpuParticleRibbonProgramStorage> ribbonProgram;
    std::shared_ptr<ParticleComputeProgramCache> computePrograms;
    std::unique_ptr<ParticleGpuGraphicsProgramCache> graphicsProgramCache;
    GpuParticleGraphicsPrograms graphicsPrograms{};

    std::unordered_map<const InxMesh *, std::pair<uint64_t, std::shared_ptr<GpuParticleMeshBuffers>>> meshCache;
    std::unordered_map<uint64_t, std::shared_ptr<ParticleGpuGraphSpawnDomain>> spawnDomains;
    EmitterMap emitters;

    std::unordered_set<uint64_t> capacityLimitedGraphs;
    std::unordered_map<uint64_t, uint64_t> capacityLimitedEmitterGraphs;
    std::unordered_map<uint64_t, uint64_t> capacityLimitedEmitterRevisions;

    uint64_t scheduleFrameIndex = 1;
    bool emissionSupported = true;
    bool isWebBackend = false;
    std::string lastError;

    [[nodiscard]] bool UsesGraphSpawnLayout() const
    {
        return device->GetShaderSourceLanguage() != rhi::ShaderSourceLanguage::Wgsl;
    }

    [[nodiscard]] bool SupportsFusedUpdate() const
    {
        return UsesGraphSpawnLayout() &&
               device->GetCapabilities().limits.maxStorageBuffersPerStage >= kFusedUpdateStorageBuffersThreshold;
    }

    [[nodiscard]] uint64_t FindEmitterGraph(uint64_t id) const noexcept
    {
        if (const auto found = emitters.find(id); found != emitters.end())
            return found->second->graphInstanceId;
        const auto found = capacityLimitedEmitterGraphs.find(id);
        return found == capacityLimitedEmitterGraphs.end() ? 0 : found->second;
    }

    [[nodiscard]] std::shared_ptr<GpuParticleMeshBuffers> ResolveMesh(const std::shared_ptr<InxMesh> &mesh,
                                                                      std::string *error)
    {
        if (!mesh) {
            SetError(error, "GPU particle Mesh reference is missing");
            return {};
        }
        const uint64_t generation = mesh->GetGeneration();
        auto &cached = meshCache[mesh.get()];
        if (cached.second && cached.first == generation)
            return cached.second;
        auto uploaded = UploadParticleMeshBuffers(*device, *mesh, error);
        if (!uploaded)
            return {};
        cached = {generation, uploaded};
        return uploaded;
    }

    [[nodiscard]] bool PreflightEmitter(const GpuParticleEmitterProgram &program,
                                        const std::shared_ptr<Emitter> &previous, std::string *error) const
    {
        if (program.id == 0 || program.graphInstanceId == 0 || program.stableId.empty() ||
            program.artifactRevision == 0 || program.capacity == 0 || program.capacity > (1u << 24u) ||
            program.stateStride == 0 || program.stateStride % 16 != 0 || program.parameterWords.size() % 4 != 0) {
            SetError(error, "GPU particle program identity, capacity, or state stride is invalid");
            return false;
        }
        if (!HasParticleSimulationTargets(program.shaderTargets.get(), program.supportsFusedUpdateRendering)) {
            SetError(error, "GPU particle program is missing a compiled Slang compute stage");
            return false;
        }
        const uint32_t maxBindingLayouts = device->GetCapabilities().limits.maxBindingLayouts;
        if (program.collisionEnabled) {
            SetError(error, "GPU particle collision requires the full-scene collision backend");
            return false;
        }
        if (program.continuationCapacity > 0) {
            if (!program.continuationProgram.IsValid()) {
                SetError(error, "GPU particle continuations require Prepare/Classify/Dispatch Slang artifacts");
                return false;
            }
            if (maxBindingLayouts < 6) {
                SetError(error, "GPU particle continuations exceed the device's maxBindingLayouts limit");
                return false;
            }
        }
        if (program.outputs.empty()) {
            SetError(error, "GPU particle program requires at least one rendering output");
            return false;
        }
        std::unordered_set<uint64_t> outputIds;
        std::unordered_set<std::string> outputStableIds;
        for (const auto &output : program.outputs) {
            if (output.id == 0 || output.stableId.empty() || !outputIds.insert(output.id).second ||
                !outputStableIds.insert(output.stableId).second || !output.semantics.IsValid()) {
                SetError(error, "GPU particle output identity or semantics are invalid");
                return false;
            }
            if (output.type == GpuParticleOutputType::Mesh && !output.mesh) {
                SetError(error, "GPU particle Mesh output '" + output.stableId + "' requires a loaded mesh");
                return false;
            }
            if (output.type == GpuParticleOutputType::Ribbon &&
                (!std::isfinite(output.ribbonUvScale) || output.ribbonUvScale <= 0.0f || !ribbonProgram ||
                 !ribbonProgram->IsValid())) {
                SetError(error, "GPU particle Ribbon output '" + output.stableId + "' configuration is invalid");
                return false;
            }
        }
        if (program.preserveState &&
            (!previous || previous->id != program.id || previous->graphInstanceId != program.graphInstanceId ||
             previous->stableId != program.stableId)) {
            SetError(error, "GPU particle state preservation requires the same live emitter identity");
            return false;
        }
        return true;
    }

    [[nodiscard]] bool BuildRuntimeDesc(const GpuParticleEmitterProgram &program,
                                        const ParticleGpuGraphSpawnDomain &domain, GpuEmitterDesc &runtimeDesc,
                                        std::string *error)
    {
        runtimeDesc.capacity = program.capacity;
        runtimeDesc.stateStride = program.stateStride;
        runtimeDesc.eventTypeCount = program.eventTypeCount;
        runtimeDesc.collisionEnabled = false;
        runtimeDesc.supportsFusedUpdateRendering = program.supportsFusedUpdateRendering && SupportsFusedUpdate();
        runtimeDesc.exportReadsOnlySpawnDomain = program.exportReadsOnlySpawnDomain;
        runtimeDesc.shaderTargets = program.shaderTargets.get();
        runtimeDesc.programCache = computePrograms;
        if (!UsesGraphSpawnLayout())
            runtimeDesc.reflectedSpawnBindings = domain.ReflectedEmitterBindings(program.graphEmitterIndex);

        runtimeDesc.continuation.capacity = program.continuationCapacity;
        if (program.continuationCapacity > 0) {
            runtimeDesc.continuation.recordStride = program.continuationRecordStride;
            runtimeDesc.continuation.laneCount = program.continuationLaneCount;
            runtimeDesc.continuation.joinCount = program.continuationJoinCount;
            runtimeDesc.continuation.program = program.continuationProgram;
        }

        runtimeDesc.meshInterfaces.reserve(program.meshInterfaces.size());
        for (const auto &mesh : program.meshInterfaces) {
            const auto meshBuffers = ResolveMesh(mesh.mesh, error);
            if (!meshBuffers)
                return false;
            GpuMeshInterfaceDesc runtimeMesh;
            runtimeMesh.stableId = mesh.stableId;
            runtimeMesh.interfaceIndex = mesh.interfaceIndex;
            runtimeMesh.metadataOffsetWords = mesh.metadataOffsetWords;
            runtimeMesh.vertexBinding = mesh.vertexBinding;
            runtimeMesh.triangleBinding = mesh.triangleBinding;
            runtimeMesh.influenceBinding = mesh.influenceBinding;
            runtimeMesh.paletteBinding = mesh.paletteBinding;
            runtimeMesh.worldSpace = mesh.worldSpace;
            runtimeMesh.meshToSpace = mesh.meshToSpace;
            runtimeMesh.vertexCount = meshBuffers->vertexCount;
            runtimeMesh.triangleCount = meshBuffers->samplingTriangleCount;
            runtimeMesh.edgeCount = meshBuffers->samplingEdgeCount;
            runtimeMesh.vertices = meshBuffers->vertices->GetBuffer();
            runtimeMesh.triangles = meshBuffers->samplingTriangles->GetBuffer();
            runtimeMesh.vertexBufferBytes = meshBuffers->vertices->GetByteSize();
            runtimeMesh.triangleBufferBytes = meshBuffers->samplingTriangles->GetByteSize();
            if (mesh.skinnedRendererHandle) {
                if (!skinnedMeshResolver) {
                    SetError(error, "GPU particle SkinnedMeshRenderer resolver is unavailable");
                    return false;
                }
                const auto snapshot = skinnedMeshResolver(mesh.skinnedRendererHandle());
                if (!snapshot || !snapshot->mesh || snapshot->mesh.get() != mesh.mesh.get() || !snapshot->model ||
                    !snapshot->currentPalette || snapshot->currentPalette->empty() ||
                    snapshot->currentPalette->size() != snapshot->model->skeleton.bones.size() ||
                    !meshBuffers->skinInfluences || !meshBuffers->skinInfluences->IsValid()) {
                    SetError(error, "GPU particle SkinnedMeshRenderer source has no valid live skin pose");
                    return false;
                }
                runtimeMesh.worldSpace = true;
                runtimeMesh.meshToSpace = snapshot->sourceToWorld;
                runtimeMesh.boneCount = static_cast<uint32_t>(snapshot->currentPalette->size());
                runtimeMesh.poseRevision = snapshot->revision;
                runtimeMesh.influences = meshBuffers->skinInfluences->GetBuffer();
                runtimeMesh.influenceBufferBytes = meshBuffers->skinInfluences->GetByteSize();
                runtimeMesh.initialPalette.assign(snapshot->currentPalette->begin(), snapshot->currentPalette->end());
            }
            runtimeMesh.keepAlive = meshBuffers;
            runtimeDesc.meshInterfaces.push_back(std::move(runtimeMesh));
        }

        runtimeDesc.vectorFields.metadataBinding = program.vectorFields.metadataBinding;
        runtimeDesc.vectorFields.interfaceStrideWords = program.vectorFields.interfaceStrideWords;
        for (const auto &field : program.vectorFields.vectorFields) {
            if (!field.texture || !vectorFieldResolver) {
                SetError(error, "GPU particle volume texture resolver is unavailable");
                return false;
            }
            auto lease = vectorFieldResolver(field.texture->GetGuid(), field.linearFiltering, field.repeat,
                                             GpuParticleTextureRequest::Prepare);
            if (lease.status != GpuBillboardTextureStatus::Ready || !lease.texture.IsValid() ||
                !lease.sampler.IsValid() || !lease.gpuView) {
                SetError(error, "GPU particle volume texture upload is not ready");
                return false;
            }
            GpuVectorFieldDesc runtimeField;
            runtimeField.kind = field.kind;
            runtimeField.interfaceIndex = field.interfaceIndex;
            runtimeField.textureBinding = field.textureBinding;
            runtimeField.worldSpace = field.worldSpace;
            runtimeField.fieldToSpace = field.fieldToSpace;
            runtimeField.vectorScale = field.vectorScale;
            runtimeField.texture = lease.texture;
            runtimeField.sampler = lease.sampler;
            runtimeField.keepAlive = std::move(lease.gpuView);
            runtimeDesc.vectorFields.vectorFields.push_back(std::move(runtimeField));
        }
        for (const auto &parameter : program.vectorFields.textureParameters) {
            GpuBillboardTextureLease lease;
            if (textureResolver) {
                lease = textureResolver(parameter.textureGuid, parameter.stableId, GpuParticleTextureRequest::Prepare);
            } else if (scene) {
                auto resolver = MakeSceneMaterialTextureResolver(*scene, {});
                lease = resolver(parameter.textureGuid, parameter.stableId, GpuParticleTextureRequest::Prepare);
            }
            if (lease.status != GpuBillboardTextureStatus::Ready || !lease.texture.IsValid() ||
                !lease.sampler.IsValid() || !lease.gpuView) {
                SetError(error, "GPU particle Texture2D parameter upload is not ready");
                return false;
            }
            GpuTexture2DParameterDesc runtimeParameter;
            runtimeParameter.resourceIndex = parameter.resourceIndex;
            runtimeParameter.parameterSlot = parameter.parameterSlot;
            runtimeParameter.textureBinding = parameter.textureBinding;
            runtimeParameter.texture = lease.texture;
            runtimeParameter.sampler = lease.sampler;
            runtimeParameter.keepAlive = std::move(lease.gpuView);
            runtimeDesc.vectorFields.textureParameters.push_back(std::move(runtimeParameter));
        }
        runtimeDesc.externalTensors.reserve(program.externalTensors.size());
        for (const auto &ext : program.externalTensors) {
            if (!ext.buffer) {
                SetError(error, "GPU particle ExternalTensorInterface buffer is missing");
                return false;
            }
            const auto allocation = ext.buffer->GetAllocation();
            if (!allocation || !allocation->GetBuffer().IsValid() || ext.byteOffset > allocation->GetByteSize()) {
                SetError(error, "GPU particle ExternalTensorInterface buffer allocation is invalid");
                return false;
            }
            const uint64_t avail = allocation->GetByteSize() - ext.byteOffset;
            const uint64_t bytes = ext.byteSize != 0 ? ext.byteSize : avail;
            if (bytes == 0 || bytes > avail) {
                SetError(error, "GPU particle ExternalTensorInterface byte range exceeds buffer allocation");
                return false;
            }
            GpuExternalTensorDesc runtimeExt;
            runtimeExt.stableId = ext.stableId;
            runtimeExt.bindingSlot = ext.bindingSlot;
            runtimeExt.buffer = allocation->GetBuffer();
            runtimeExt.byteOffset = ext.byteOffset;
            runtimeExt.byteSize = bytes;
            runtimeExt.keepAlive = allocation;
            runtimeDesc.externalTensors.push_back(std::move(runtimeExt));
        }
        return true;
    }

    [[nodiscard]] std::shared_ptr<Emitter> CreateEmitter(GpuParticleEmitterProgram program,
                                                         const ParticleGpuGraphSpawnDomain &domain,
                                                         const std::shared_ptr<Emitter> &previous, std::string *error)
    {
        for (auto &output : program.outputs) {
            if (!PrepareOutputShaderProgram(output, error))
                return {};
            if (output.semantics.receiveSceneLighting &&
                !output.shaderProgram->FindVariant(ShaderCompileTarget::ForwardPlus)) {
                SetError(error, "GPU particle output '" + output.stableId +
                                    "' requires a linked Particle Forward+ shader variant");
                return {};
            }
        }

        auto emitter = std::make_shared<Emitter>();
        emitter->id = program.id;
        emitter->graphInstanceId = program.graphInstanceId;
        emitter->slot = program.graphEmitterIndex;
        emitter->ownerObjectId = program.ownerObjectId;
        emitter->ownerLayerMask = program.ownerLayerMask;
        emitter->artifactRevision = program.artifactRevision;
        emitter->stableId = program.stableId;
        emitter->statePreservedOnPublish = program.preserveState;
        if (program.preserveState && previous) {
            emitter->hasRenderPublication = previous->hasRenderPublication;
            emitter->transforms = previous->transforms;
        }
        emitter->runtime = std::make_unique<ParticleGpuRuntime>();

        GpuEmitterDesc runtimeDesc;
        if (!BuildRuntimeDesc(program, domain, runtimeDesc, error))
            return {};
        emitter->sourceProgram = std::move(program);

        const bool requiresMigration =
            emitter->sourceProgram.preserveState && emitter->sourceProgram.migration.has_value();
        const bool created = requiresMigration ? emitter->runtime->Create(*device, runtimeDesc)
                             : emitter->sourceProgram.preserveState
                                 ? emitter->runtime->CreateCompatible(*device, runtimeDesc, *previous->runtime)
                                 : emitter->runtime->Create(*device, runtimeDesc);
        if (!created) {
            SetError(error, "Failed to create GPU particle simulation runtime");
            return {};
        }

        if (requiresMigration) {
            const auto &migration = *emitter->sourceProgram.migration;
            if (!migrationProgram || !migrationProgram->IsValid() ||
                migration.sourceStride != previous->runtime->StateStride() ||
                migration.destinationStride != emitter->runtime->StateStride()) {
                SetError(error, "GPU particle migration descriptor does not match the live state ABI");
                return {};
            }
            GpuParticleMigrationDesc migrationDesc;
            migrationDesc.sourceCapacity = previous->runtime->Capacity();
            migrationDesc.destinationCapacity = emitter->runtime->Capacity();
            migrationDesc.sourceStride = migration.sourceStride;
            migrationDesc.destinationStride = migration.destinationStride;
            migrationDesc.sourceStates = previous->runtime->StateBuffer();
            migrationDesc.sourceCounters = previous->runtime->CounterBuffer();
            migrationDesc.sourceCounterByteSize = previous->runtime->CounterBufferByteSize();
            migrationDesc.destinationStates = emitter->runtime->StateBuffer();
            migrationDesc.destinationFreeList = emitter->runtime->FreeListBuffer();
            migrationDesc.destinationCounters = emitter->runtime->CounterBuffer();
            migrationDesc.destinationAliveIndices = emitter->runtime->AliveIndexBuffer(0);
            migrationDesc.destinationAliveControl = emitter->runtime->AliveControlBuffer();
            migrationDesc.copyRanges = migration.copyRanges;
            migrationDesc.defaultStateWords = migration.defaultStateWords;
            migrationDesc.program = migrationProgram->View();
            migrationDesc.programCache = computePrograms.get();
            emitter->migration = std::make_shared<ParticleGpuMigrator>();
            if (!emitter->migration->Create(*device, migrationDesc)) {
                SetError(error, "Failed to create GPU particle state migrator");
                return {};
            }
            emitter->migrationSource = previous;
        } else if (emitter->sourceProgram.preserveState && previous && previous->migration &&
                   emitter->runtime->SharesStateWith(*previous->runtime)) {
            emitter->migration = previous->migration;
            emitter->migrationSource = previous->migrationSource;
        }

        emitter->bounds = std::make_unique<ParticleGpuBounds>();
        GpuParticleBoundsDesc boundsDesc;
        boundsDesc.capacity = emitter->runtime->Capacity();
        boundsDesc.visibility = emitter->runtime->VisibilityBuffer();
        boundsDesc.sourceIndices = emitter->runtime->RenderIndexBuffer();
        boundsDesc.sourceIndirectArguments = emitter->runtime->IndirectBuffer();
        boundsDesc.simulationControl = emitter->runtime->SimulationControlBuffer();
        boundsDesc.program = boundsProgram->View();
        boundsDesc.programCache = computePrograms.get();
        if (!emitter->bounds->Create(*device, boundsDesc)) {
            SetError(error, "Failed to create GPU particle bounds reducer");
            return {};
        }

        const bool needsRibbon =
            std::any_of(emitter->sourceProgram.outputs.begin(), emitter->sourceProgram.outputs.end(),
                        [](const auto &out) { return out.type == GpuParticleOutputType::Ribbon; });
        if (needsRibbon) {
            GpuParticleRibbonDesc ribbonDesc;
            ribbonDesc.capacity = emitter->runtime->Capacity();
            ribbonDesc.instances = emitter->runtime->InstanceBuffer();
            ribbonDesc.sourceIndices = emitter->runtime->RenderIndexBuffer();
            ribbonDesc.sourceIndirectArguments = emitter->runtime->IndirectBuffer();
            ribbonDesc.simulationControl = emitter->runtime->SimulationControlBuffer();
            ribbonDesc.program = ribbonProgram->View();
            ribbonDesc.programCache = computePrograms.get();
            emitter->ribbonTopology = std::make_shared<ParticleGpuRibbonTopology>();
            if (!emitter->ribbonTopology->Create(*device, ribbonDesc)) {
                SetError(error, "Failed to create GPU particle Ribbon topology");
                return {};
            }
        }

        emitter->outputs.reserve(emitter->sourceProgram.outputs.size());
        for (const auto &output : emitter->sourceProgram.outputs) {
            GpuParticleRendererDesc desc;
            desc.type = output.type;
            desc.geometry = graphicsPrograms.at(static_cast<size_t>(output.type));
            desc.surface = output.shaderProgram;
            desc.material = output.material;
            desc.materialState = output.fallbackMaterial;
            desc.semantics = output.semantics;
            if (output.type == GpuParticleOutputType::Ribbon)
                desc.semantics.sortMode = ParticleSortMode::None;
            desc.instances = emitter->runtime->InstanceBuffer();
            desc.renderIndices = emitter->runtime->RenderIndexBuffer();
            desc.flipbookColumns = output.flipbookColumns;
            desc.flipbookRows = output.flipbookRows;
            desc.ribbon = emitter->ribbonTopology;
            desc.ribbonUvMode = output.ribbonUvMode;
            desc.ribbonUvScale = output.ribbonUvScale;
            desc.programCache = graphicsProgramCache.get();
            desc.textureResolver = textureResolver ? textureResolver
                                   : scene         ? MakeSceneMaterialTextureResolver(*scene, output.material)
                                                   : GpuBillboardTextureResolver{};
            if (output.type == GpuParticleOutputType::Mesh) {
                const auto mesh = ResolveMesh(output.mesh, error);
                if (!mesh)
                    return {};
                desc.meshOwner = mesh;
                desc.meshVertices = {mesh->vertices->GetBuffer(), mesh->vertices->GetByteSize()};
                desc.meshIndices = {mesh->indices->GetBuffer(), mesh->indices->GetByteSize()};
                desc.indexCount = mesh->indexCount;
                if (output.mesh) {
                    const glm::vec3 maxCorner =
                        glm::max(glm::abs(output.mesh->GetBoundsMin()), glm::abs(output.mesh->GetBoundsMax()));
                    const float originRadius = glm::length(maxCorner);
                    if (std::isfinite(originRadius) && originRadius > 0.0f)
                        desc.visibilityRadiusScale = std::max(1.0f, originRadius / 1.41421356f);
                }
            }
            auto renderer = std::make_shared<ParticleGpuRenderer>();
            if (!renderer->Create(*device, desc)) {
                SetError(error, "Failed to create GPU particle output renderer");
                return {};
            }
            Emitter::Output publishedOutput;
            publishedOutput.id = output.id;
            publishedOutput.stableId = output.stableId;
            publishedOutput.type = output.type;
            publishedOutput.semantics = desc.semantics;
            if (output.type == GpuParticleOutputType::Ribbon)
                publishedOutput.semantics.castShadows = false;
            publishedOutput.renderer = std::move(renderer);
            emitter->outputs.push_back(std::move(publishedOutput));
        }
        return emitter;
    }

    [[nodiscard]] std::vector<GpuParticleDrawEntry> BuildDrawEntries() const
    {
        std::vector<GpuParticleDrawEntry> entries;
        for (const auto &[_, emitter] : emitters) {
            if (!emitter->hasRenderPublication)
                continue;
            for (const auto &output : emitter->outputs) {
                GpuParticleDrawEntry entry;
                entry.id = output.id;
                entry.emitterId = emitter->id;
                entry.graphInstanceId = emitter->graphInstanceId;
                entry.emitterIndex = emitter->slot;
                entry.outputStableId = output.stableId;
                entry.ownerObjectId = emitter->ownerObjectId;
                entry.ownerLayerMask = emitter->ownerLayerMask;
                entry.capacity = emitter->runtime->Capacity();
                entry.instances = emitter->runtime->InstanceBuffer();
                entry.visibility = emitter->runtime->VisibilityBuffer();
                entry.renderIndices = output.renderer->RenderIndexBuffer();
                entry.indirectArguments = output.type == GpuParticleOutputType::Ribbon
                                              ? emitter->ribbonTopology->DrawIndirectBuffer()
                                              : emitter->runtime->IndirectBuffer();
                entry.bounds = emitter->bounds->BoundsBuffer();
                entry.simulationControl = emitter->runtime->SimulationControlBuffer();
                entry.renderer = output.renderer;
                entry.cullProgram = cullProgram;
                entry.computePrograms = computePrograms;
                entry.cullMode = output.type == GpuParticleOutputType::Ribbon ? GpuParticleCullMode::RibbonSegments
                                                                              : GpuParticleCullMode::Instances;
                entry.sortProgram =
                    output.type == GpuParticleOutputType::Ribbon || output.semantics.sortMode == ParticleSortMode::None
                        ? nullptr
                        : sortProgram;
                entry.semantics = output.semantics;
                entries.push_back(std::move(entry));
            }
        }
        return entries;
    }

    bool RefreshSkinnedMeshSources(Emitter &emitter)
    {
        if (emitter.sourceProgram.meshInterfaces.empty() || !skinnedMeshResolver)
            return true;
        std::vector<GpuSkinnedMeshFrameData> sources;
        for (const auto &mesh : emitter.sourceProgram.meshInterfaces) {
            if (!mesh.skinnedRendererHandle)
                continue;
            const auto snapshot = skinnedMeshResolver(mesh.skinnedRendererHandle());
            if (!snapshot || !snapshot->currentPalette)
                continue;
            sources.push_back(
                {mesh.interfaceIndex, snapshot->revision, snapshot->sourceToWorld, snapshot->currentPalette});
        }
        return sources.empty() || emitter.runtime->UpdateSkinnedMeshSources(sources);
    }
};

RhiParticleSystemManager::RhiParticleSystemManager() : m_impl(std::make_unique<Impl>())
{
}

RhiParticleSystemManager::~RhiParticleSystemManager()
{
    Shutdown();
}

bool RhiParticleSystemManager::Initialize(rhi::Device &device, ParticleGpuDrawRegistry &drawRegistry,
                                          RhiSceneRenderer *scene, GpuBillboardTextureResolver textureResolver,
                                          GpuParticleVectorFieldTextureResolver vectorFieldResolver,
                                          GpuParticleSkinnedMeshResolver skinnedMeshResolver)
{
    Shutdown();
    m_impl->lastError.clear();
    m_impl->device = &device;
    m_impl->drawRegistry = &drawRegistry;
    m_impl->scene = scene;
    m_impl->textureResolver = std::move(textureResolver);
    m_impl->vectorFieldResolver = std::move(vectorFieldResolver);
    m_impl->skinnedMeshResolver = skinnedMeshResolver ? std::move(skinnedMeshResolver)
                                                      : GpuParticleSkinnedMeshResolver{ResolveSceneSkinnedMeshSource};
    m_impl->isWebBackend = device.GetCapabilities().BackendName() == "webgpu";

    const uint32_t availableStorageBuffers = device.GetCapabilities().limits.maxStorageBuffersPerStage;
    if (availableStorageBuffers < kRequiredParticleStorageBuffersPerStage) {
        m_impl->emissionSupported = false;
        if (m_impl->isWebBackend) {
            std::printf("INFERNUX_WEBGPU_PARTICLE_CAPACITY_LIMIT available=%u required=%u emission=paused\n",
                        availableStorageBuffers, kRequiredParticleStorageBuffersPerStage);
        }
        return true;
    }

    try {
        m_impl->computePrograms = std::make_shared<ParticleComputeProgramCache>(device);
        m_impl->graphicsProgramCache = std::make_unique<ParticleGpuGraphicsProgramCache>(device);

        auto spawnStorage = std::make_shared<GpuParticleSpawnProgramStorage>();
        auto boundsStorage = std::make_shared<GpuParticleBoundsProgramStorage>();
        auto migrationStorage = std::make_shared<GpuParticleMigrationProgramStorage>();
        auto ribbonStorage = std::make_shared<GpuParticleRibbonProgramStorage>();
        auto cullStorage = std::make_shared<GpuParticleCullProgramStorage>();
        auto sortStorage = std::make_shared<GpuParticleSortProgramStorage>();

        const bool assigned = spawnStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::SpawnAdvance),
                                                    LoadBuiltinCompute(BuiltinParticleProgram::SpawnPrepare)}) &&
                              boundsStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::BoundsPrepare),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::BoundsReset),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::BoundsReduce)}) &&
                              migrationStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::MigrationReset),
                                                        LoadBuiltinCompute(BuiltinParticleProgram::Migration)}) &&
                              ribbonStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::RibbonReset),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::RibbonInitialize),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::RibbonHistogram),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::RibbonScan),
                                                     LoadBuiltinCompute(BuiltinParticleProgram::RibbonScatter)}) &&
                              cullStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::CullReset),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::Cull),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::CullFinalize)}) &&
                              sortStorage->Assign({LoadBuiltinCompute(BuiltinParticleProgram::SortSmall),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::SortGenerate),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::SortHistogram),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::SortScan),
                                                   LoadBuiltinCompute(BuiltinParticleProgram::SortScatter)});
        if (!assigned) {
            m_impl->lastError = "Built-in particle compute shader archive is incomplete";
            Shutdown();
            return false;
        }

        m_impl->spawnProgram = std::move(spawnStorage);
        m_impl->boundsProgram = std::move(boundsStorage);
        m_impl->migrationProgram = std::move(migrationStorage);
        m_impl->ribbonProgram = std::move(ribbonStorage);
        m_impl->cullProgram = std::move(cullStorage);
        m_impl->sortProgram = std::move(sortStorage);
        m_impl->graphicsPrograms = {
            LoadBuiltinParticleGraphicsProgram(BuiltinParticleProgram::Billboard),
            LoadBuiltinParticleGraphicsProgram(BuiltinParticleProgram::Mesh),
            LoadBuiltinParticleGraphicsProgram(BuiltinParticleProgram::Ribbon),
        };
    } catch (const std::exception &error) {
        m_impl->lastError = error.what();
        Shutdown();
        return false;
    }

    if (m_impl->isWebBackend)
        std::printf("INFERNUX_WEBGPU_PARTICLE_RUNTIME_READY\n");
    return true;
}

void RhiParticleSystemManager::Shutdown() noexcept
{
    if (!m_impl)
        return;
    if (m_impl->drawRegistry)
        m_impl->drawRegistry->Clear();
    m_impl->emitters.clear();
    m_impl->spawnDomains.clear();
    m_impl->meshCache.clear();
    m_impl->capacityLimitedGraphs.clear();
    m_impl->capacityLimitedEmitterGraphs.clear();
    m_impl->capacityLimitedEmitterRevisions.clear();
    m_impl->graphicsPrograms = {};
    m_impl->cullProgram.reset();
    m_impl->sortProgram.reset();
    m_impl->boundsProgram.reset();
    m_impl->migrationProgram.reset();
    m_impl->spawnProgram.reset();
    m_impl->ribbonProgram.reset();
    m_impl->computePrograms.reset();
    m_impl->graphicsProgramCache.reset();
    m_impl->textureResolver = {};
    m_impl->vectorFieldResolver = {};
    m_impl->skinnedMeshResolver = {};
    m_impl->scene = nullptr;
    m_impl->drawRegistry = nullptr;
    m_impl->device = nullptr;
    m_impl->emissionSupported = true;
}

GpuParticlePublicationStatus RhiParticleSystemManager::ApplyGraph(const GpuParticleGraphProgram &program,
                                                                  std::string *error)
{
    return ApplyGraphs(std::vector<GpuParticleGraphProgram>{program}, error);
}

GpuParticlePublicationStatus RhiParticleSystemManager::ApplyGraphs(const std::vector<GpuParticleGraphProgram> &programs,
                                                                   std::string *error)
{
    if (error)
        error->clear();
    if (!m_impl->device || !m_impl->drawRegistry) {
        SetError(error, "GPU particle manager is not initialized");
        return GpuParticlePublicationStatus::Failed;
    }
    if (programs.empty()) {
        SetError(error, "GPU particle graph publication batch cannot be empty");
        return GpuParticlePublicationStatus::Failed;
    }

    std::unordered_set<uint64_t> graphIds;
    std::unordered_set<uint64_t> batchEmitterIds;
    Impl::EmitterMap candidateEmitters = m_impl->emitters;
    auto candidateDomains = m_impl->spawnDomains;
    auto candidateCapGraphs = m_impl->capacityLimitedGraphs;
    auto candidateCapEmitterGraphs = m_impl->capacityLimitedEmitterGraphs;
    auto candidateCapEmitterRevisions = m_impl->capacityLimitedEmitterRevisions;
    struct CandidateGraph
    {
        const GpuParticleGraphProgram &source;
        std::vector<GpuParticleEmitterProgram> emitters;
    };
    std::vector<CandidateGraph> candidateGraphs;
    size_t newlyPublishedEmitters = 0;

    try {
        for (const auto &graph : programs) {
            if (graph.graphInstanceId == 0 || !graphIds.insert(graph.graphInstanceId).second) {
                SetError(error, "GPU particle publication batch contains an invalid or duplicate graph id");
                return GpuParticlePublicationStatus::Failed;
            }
            if (graph.emitters.empty() && graph.removeEmitterIds.empty()) {
                SetError(error, "GPU particle graph update cannot be empty");
                return GpuParticlePublicationStatus::Failed;
            }
            for (const uint64_t removeId : graph.removeEmitterIds) {
                if (removeId == 0 || !batchEmitterIds.insert(removeId).second) {
                    SetError(error, "GPU particle remove_ids contains an invalid or duplicate emitter id");
                    return GpuParticlePublicationStatus::Failed;
                }
                const uint64_t owner = m_impl->FindEmitterGraph(removeId);
                if (owner != 0 && owner != graph.graphInstanceId) {
                    SetError(error, "GPU particle graph cannot remove another graph's emitter");
                    return GpuParticlePublicationStatus::Failed;
                }
                candidateEmitters.erase(removeId);
                candidateCapEmitterGraphs.erase(removeId);
                candidateCapEmitterRevisions.erase(removeId);
            }

            for (const auto &emitterProgram : graph.emitters) {
                if (emitterProgram.graphInstanceId != graph.graphInstanceId ||
                    !batchEmitterIds.insert(emitterProgram.id).second) {
                    SetError(error, "GPU particle publication batch contains conflicting emitter ids");
                    return GpuParticlePublicationStatus::Failed;
                }
                const uint64_t owner = m_impl->FindEmitterGraph(emitterProgram.id);
                if (owner != 0 && owner != graph.graphInstanceId) {
                    SetError(error, "GPU particle emitter id already belongs to another graph");
                    return GpuParticlePublicationStatus::Failed;
                }
                const auto prevIt = m_impl->emitters.find(emitterProgram.id);
                const auto previous = prevIt == m_impl->emitters.end() ? nullptr : prevIt->second;
                if (!m_impl->PreflightEmitter(emitterProgram, previous, error))
                    return GpuParticlePublicationStatus::Failed;
            }

            if (!m_impl->emissionSupported) {
                if (graph.emitters.empty()) {
                    const bool anyRemaining =
                        std::any_of(candidateCapEmitterGraphs.begin(), candidateCapEmitterGraphs.end(),
                                    [&](const auto &kv) { return kv.second == graph.graphInstanceId; });
                    if (!anyRemaining)
                        candidateCapGraphs.erase(graph.graphInstanceId);
                } else {
                    candidateCapGraphs.insert(graph.graphInstanceId);
                    for (const auto &emitterProgram : graph.emitters) {
                        candidateCapEmitterGraphs[emitterProgram.id] = graph.graphInstanceId;
                        candidateCapEmitterRevisions[emitterProgram.id] = emitterProgram.artifactRevision;
                    }
                }
                continue;
            }

            // Collect the complete post-transaction emitter set for this graph instance.
            std::vector<GpuParticleEmitterProgram> mergedPrograms;
            for (const auto &[id, existing] : candidateEmitters) {
                if (existing->graphInstanceId != graph.graphInstanceId)
                    continue;
                const bool replaced = std::any_of(graph.emitters.begin(), graph.emitters.end(),
                                                  [id = id](const auto &p) { return p.id == id; });
                if (!replaced)
                    mergedPrograms.push_back(existing->sourceProgram);
            }
            for (const auto &emitterProgram : graph.emitters)
                mergedPrograms.push_back(emitterProgram);

            if (mergedPrograms.empty()) {
                candidateDomains.erase(graph.graphInstanceId);
                continue;
            }

            std::sort(mergedPrograms.begin(), mergedPrograms.end(),
                      [](const auto &lhs, const auto &rhs) { return lhs.graphEmitterIndex < rhs.graphEmitterIndex; });
            for (uint32_t slot = 0; slot < mergedPrograms.size(); ++slot) {
                if (mergedPrograms[slot].graphEmitterIndex != slot) {
                    SetError(error, "GPU particle graph emitter indices must be dense and start at zero");
                    return GpuParticlePublicationStatus::Failed;
                }
            }
            const auto &parameterWords = mergedPrograms.front().parameterWords;
            if (std::any_of(mergedPrograms.begin(), mergedPrograms.end(),
                            [&](const auto &p) { return p.parameterWords != parameterWords; })) {
                SetError(error, "GPU particle graph emitters disagree on the shared parameter block");
                return GpuParticlePublicationStatus::Failed;
            }

            candidateGraphs.push_back({graph, std::move(mergedPrograms)});
        }

        if (!candidateGraphs.empty()) {
            const ParticleBuiltinComputePrograms builtins{*m_impl->spawnProgram,     *m_impl->boundsProgram,
                                                          *m_impl->migrationProgram, m_impl->cullProgram.get(),
                                                          m_impl->sortProgram.get(), m_impl->ribbonProgram.get()};
            const bool graphSpawn = m_impl->UsesGraphSpawnLayout();
            const bool canFuse = m_impl->SupportsFusedUpdate();
            bool ready = true;
            for (const auto &candidate : candidateGraphs)
                for (const auto &emitter : candidate.emitters)
                    ready &= PrepareParticleEmitterCompute(*m_impl->computePrograms, emitter, builtins, graphSpawn,
                                                           canFuse && emitter.supportsFusedUpdateRendering);
            if (!ready)
                return GpuParticlePublicationStatus::Pending;
        }

        for (auto &[graph, mergedPrograms] : candidateGraphs) {
            auto domain = std::make_shared<ParticleGpuGraphSpawnDomain>();
            if (!domain->Create(*m_impl->device, graph.graphInstanceId, static_cast<uint32_t>(mergedPrograms.size()),
                                m_impl->spawnProgram->View(), mergedPrograms.front().parameterWords,
                                m_impl->computePrograms.get())) {
                SetError(error, "Failed to create the GPU particle graph spawn domain");
                return GpuParticlePublicationStatus::Failed;
            }

            for (const auto &emitterProgram : mergedPrograms) {
                const bool explicitlyUpdated =
                    std::any_of(graph.emitters.begin(), graph.emitters.end(),
                                [id = emitterProgram.id](const auto &p) { return p.id == id; });
                auto candidateProg = emitterProgram;
                if (!explicitlyUpdated)
                    candidateProg.preserveState = true;
                const auto prevIt = m_impl->emitters.find(candidateProg.id);
                const auto previous = prevIt == m_impl->emitters.end() ? nullptr : prevIt->second;
                auto built = m_impl->CreateEmitter(std::move(candidateProg), *domain, previous, error);
                if (!built || !domain->RegisterEmitter(built->slot, *built->runtime)) {
                    if (error && error->empty())
                        SetError(error, "Failed to register emitter in the GPU particle graph spawn domain");
                    return GpuParticlePublicationStatus::Failed;
                }
                candidateEmitters[built->id] = std::move(built);
                if (explicitlyUpdated)
                    ++newlyPublishedEmitters;
            }
            candidateDomains[graph.graphInstanceId] = std::move(domain);
        }
        if (m_impl->computePrograms)
            m_impl->computePrograms->Prune();
    } catch (const std::exception &exception) {
        SetError(error, exception.what());
        return GpuParticlePublicationStatus::Failed;
    }

    m_impl->emitters = std::move(candidateEmitters);
    m_impl->spawnDomains = std::move(candidateDomains);
    m_impl->capacityLimitedGraphs = std::move(candidateCapGraphs);
    m_impl->capacityLimitedEmitterGraphs = std::move(candidateCapEmitterGraphs);
    m_impl->capacityLimitedEmitterRevisions = std::move(candidateCapEmitterRevisions);
    (void)m_impl->drawRegistry->Replace(m_impl->BuildDrawEntries());

    if (m_impl->isWebBackend && newlyPublishedEmitters != 0)
        std::printf("INFERNUX_WEBGPU_PARTICLE_OUTPUT_READY geometry=slang emitters=%zu\n", newlyPublishedEmitters);
    return GpuParticlePublicationStatus::Published;
}

bool RhiParticleSystemManager::UpdateGraphParameters(uint64_t graphInstanceId,
                                                     const std::vector<GpuParticleParameterUpdate> &updates,
                                                     std::string *error)
{
    if (error)
        error->clear();
    if (!m_impl->emissionSupported) {
        if (m_impl->capacityLimitedGraphs.count(graphInstanceId) != 0)
            return true;
        SetError(error, "GPU particle graph is not resident");
        return false;
    }
    const auto found = m_impl->spawnDomains.find(graphInstanceId);
    if (found == m_impl->spawnDomains.end()) {
        SetError(error, "GPU particle graph is not resident");
        return false;
    }
    auto sorted = updates;
    std::sort(sorted.begin(), sorted.end(),
              [](const auto &lhs, const auto &rhs) { return lhs.wordOffset < rhs.wordOffset; });
    if (!found->second->UpdateParameters(sorted)) {
        SetError(error, "GPU particle parameter update does not match the graph's parameter layout");
        return false;
    }
    for (auto &[_, emitter] : m_impl->emitters) {
        if (emitter->graphInstanceId != graphInstanceId)
            continue;
        for (const auto &update : sorted) {
            std::copy(update.words.begin(), update.words.end(),
                      emitter->sourceProgram.parameterWords.begin() + update.wordOffset);
        }
    }
    return true;
}

uint64_t RhiParticleSystemManager::CurrentScheduleFrameIndex() const noexcept
{
    return m_impl->scheduleFrameIndex;
}

bool RhiParticleSystemManager::BeginFrameBatch(uint64_t graphInstanceId,
                                               const std::vector<GpuParticleBatchFrameItem> &items)
{
    if (!m_impl->emissionSupported)
        return m_impl->capacityLimitedGraphs.count(graphInstanceId) != 0;
    const auto domainIt = m_impl->spawnDomains.find(graphInstanceId);
    if (!m_impl->device || domainIt == m_impl->spawnDomains.end())
        return false;

    for (const auto &item : items) {
        const auto found = m_impl->emitters.find(item.emitterId);
        if (found == m_impl->emitters.end() || found->second->graphInstanceId != graphInstanceId ||
            !found->second->pendingRequests.empty() || !IsFiniteTransforms(item.transforms) ||
            !IsValidFrameRequest(item.request))
            return false;
        for (const auto &preroll : item.prerollRequests) {
            if (!IsValidFrameRequest(preroll))
                return false;
        }
    }

    for (const auto &item : items) {
        auto &emitter = *m_impl->emitters.at(item.emitterId);
        emitter.ownerLayerMask = item.ownerLayerMask;
        emitter.transforms = item.transforms;
        emitter.pendingRequests.reserve(item.prerollRequests.size() + 1);
        for (const auto &preroll : item.prerollRequests)
            emitter.pendingRequests.push_back(preroll);
        emitter.pendingRequests.push_back(item.request);
        (void)domainIt->second->SetEmitterAcceptingBurstRequests(emitter.slot, item.request.simulate);
    }
    domainIt->second->MarkFramePending();
    return true;
}

bool RhiParticleSystemManager::SetEmitterPlaying(uint64_t id, bool playing)
{
    if (!m_impl->emissionSupported)
        return m_impl->capacityLimitedEmitterGraphs.count(id) != 0;
    const auto found = m_impl->emitters.find(id);
    if (found == m_impl->emitters.end())
        return false;
    const auto domain = m_impl->spawnDomains.find(found->second->graphInstanceId);
    if (domain == m_impl->spawnDomains.end() || !domain->second->SetEmitterPlaying(found->second->slot, playing))
        return false;
    domain->second->MarkFramePending();
    return true;
}

bool RhiParticleSystemManager::Reset(uint64_t id)
{
    if (!m_impl->emissionSupported)
        return m_impl->capacityLimitedEmitterGraphs.count(id) != 0;
    const auto found = m_impl->emitters.find(id);
    if (found == m_impl->emitters.end())
        return false;
    found->second->pendingRequests.clear();
    found->second->resetPending = true;
    return true;
}

void RhiParticleSystemManager::ResetAll()
{
    for (auto &[_, emitter] : m_impl->emitters) {
        emitter->pendingRequests.clear();
        emitter->resetPending = true;
    }
}

void RhiParticleSystemManager::Clear()
{
    m_impl->emitters.clear();
    m_impl->spawnDomains.clear();
    m_impl->capacityLimitedGraphs.clear();
    m_impl->capacityLimitedEmitterGraphs.clear();
    m_impl->capacityLimitedEmitterRevisions.clear();
    if (m_impl->drawRegistry)
        m_impl->drawRegistry->Clear();
}

bool RhiParticleSystemManager::HasPendingGpuWork() const noexcept
{
    if (!m_impl->emissionSupported)
        return false;
    for (const auto &[_, domain] : m_impl->spawnDomains) {
        if (domain->HasPendingUploads() || domain->HasFramePending())
            return true;
    }
    for (const auto &[_, emitter] : m_impl->emitters) {
        if (!emitter->pendingRequests.empty() || emitter->resetPending || emitter->runtime->HasPendingUploads())
            return true;
    }
    return false;
}

bool RhiParticleSystemManager::RecordSimulation(const rhi::CommandEncoder &encoder)
{
    if (!m_impl->emissionSupported)
        return true;
    if (!m_impl->device || !encoder.IsValid()) {
        m_impl->lastError = "GPU particle simulation requires a valid command encoder";
        return false;
    }

    for (auto &[_, emitter] : m_impl->emitters) {
        if (emitter->pendingRequests.empty())
            continue;
        if (!m_impl->RefreshSkinnedMeshSources(*emitter) || !emitter->runtime->UpdateTransforms(emitter->transforms)) {
            m_impl->lastError = "GPU particle transform or SkinnedMesh upload preparation failed";
            return false;
        }
    }

    const bool hasUploads = std::any_of(m_impl->spawnDomains.begin(), m_impl->spawnDomains.end(),
                                        [](const auto &kv) { return kv.second->HasPendingUploads(); }) ||
                            std::any_of(m_impl->emitters.begin(), m_impl->emitters.end(),
                                        [](const auto &kv) { return kv.second->runtime->HasPendingUploads(); });
    if (hasUploads) {
        bool uploadOk = true;
        encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
            for (const auto &[_, domain] : m_impl->spawnDomains) {
                if (domain->HasPendingUploads() && !domain->RecordPendingUploads(transfer)) {
                    uploadOk = false;
                    return;
                }
            }
            for (const auto &[_, emitter] : m_impl->emitters) {
                if (emitter->runtime->HasPendingUploads() && !emitter->runtime->RecordPendingUploads(transfer)) {
                    uploadOk = false;
                    return;
                }
            }
        });
        if (!uploadOk) {
            m_impl->lastError = "GPU particle transfer upload recording failed";
            return false;
        }
    }

    const auto recordComputeStage = [&](const auto &fn) {
        bool ok = true;
        encoder.ComputePass("ParticleSimulation",
                            [&](const rhi::ComputeCommandEncoder &commands) { ok = fn(commands); });
        return ok;
    };

    for (const auto &domainEntry : m_impl->spawnDomains) {
        const auto &domain = domainEntry.second;
        if (domain->HasFramePending()) {
            (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                (void)domain->RecordAdvance(commands);
                return true;
            });
        }
    }

    bool registryDirty = false;
    for (auto &[_, emitterPtr] : m_impl->emitters) {
        auto &emitter = *emitterPtr;
        const auto &domain = *m_impl->spawnDomains.at(emitter.graphInstanceId);
        const rhi::BindGroupHandle spawnGroup = domain.RuntimeGroup(emitter.slot);

        const bool wasReset = emitter.resetPending;
        if (emitter.resetPending) {
            emitter.migration.reset();
            emitter.migrationSource.reset();
            emitter.runtime->RequestBootstrap();
            emitter.runtime->RequestContinuationReset();
            emitter.resetPending = false;
            if (emitter.pendingRequests.empty()) {
                if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordBootstrap(commands, 0u, spawnGroup);
                    }) ||
                    !recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordRenderReset(commands, spawnGroup);
                    })) {
                    m_impl->lastError = "GPU particle reset recording failed";
                    return false;
                }
                if (emitter.hasRenderPublication) {
                    emitter.hasRenderPublication = false;
                    registryDirty = true;
                }
                continue;
            }
        }

        if (emitter.pendingRequests.empty())
            continue;

        bool resetSpawnState = wasReset;
        for (const GpuParticleFrameRequest &request : emitter.pendingRequests) {
            if (emitter.migration) {
                (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                    emitter.migration->RecordReset(commands);
                    return true;
                });
                (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                    emitter.migration->RecordMigrate(commands);
                    return true;
                });
                if (emitter.migration->WasRecorded()) {
                    emitter.runtime->MarkStateInitialized();
                    emitter.migration.reset();
                    emitter.migrationSource.reset();
                }
            } else if (emitter.runtime->NeedsBootstrap()) {
                if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordBootstrap(commands, request.systemSeed, spawnGroup);
                    })) {
                    m_impl->lastError = "GPU particle bootstrap recording failed";
                    return false;
                }
            }

            (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                emitter.bounds->RecordPrepare(commands, request.offscreenPolicy, request.forceSimulation);
                return true;
            });
            (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                domain.RecordPrepare(commands, emitter.slot, emitter.runtime->Capacity(), request, !request.simulate,
                                     resetSpawnState);
                return true;
            });
            resetSpawnState = false;

            const bool useFused = request.simulate && request.render && emitter.runtime->SupportsFusedUpdateRendering();
            if (request.simulate) {
                if (emitter.runtime->HasContinuations()) {
                    (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordContinuationPrepare(commands, request.simulationStep,
                                                                          request.continuationTimeTicks);
                    });
                }
                (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                    emitter.runtime->RecordInitIndirect(
                        commands, request.spawnCount, request.spawnBaseId, request.spawnGeneration, request.systemSeed,
                        request.simulationStep, request.deltaTime, spawnGroup, domain.MetadataBuffer(),
                        domain.InitIndirectOffset(emitter.slot));
                    return true;
                });
                if (emitter.runtime->HasContinuations()) {
                    (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordContinuationClassify(commands, request.simulationStep,
                                                                           request.continuationTimeTicks);
                    });
                    (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordContinuationDispatch(
                            commands, request.simulationStep, request.continuationTimeTicks, request.systemSeed,
                            request.deltaTime, spawnGroup);
                    });
                }
                if (!useFused) {
                    if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            return emitter.runtime->RecordRenderReset(commands, spawnGroup, false, true);
                        }) ||
                        !recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            return emitter.runtime->RecordUpdate(commands, request.systemSeed, request.simulationStep,
                                                                 request.deltaTime, spawnGroup);
                        })) {
                        m_impl->lastError = "GPU particle simulation update recording failed";
                        return false;
                    }
                    emitter.runtime->PublishAliveWrite();
                }
            }

            if (request.render) {
                if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        return emitter.runtime->RecordRenderReset(commands, spawnGroup, false, useFused);
                    })) {
                    m_impl->lastError = "GPU particle render reset recording failed";
                    return false;
                }
                if (useFused) {
                    if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            return emitter.runtime->RecordUpdateRenderingFused(
                                commands, request.systemSeed, request.simulationStep, request.deltaTime, spawnGroup);
                        })) {
                        m_impl->lastError = "GPU particle fused update/rendering recording failed";
                        return false;
                    }
                    emitter.runtime->PublishAliveWrite();
                } else {
                    if (!recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            return emitter.runtime->RecordRendering(commands, request.systemSeed,
                                                                    request.simulationStep, spawnGroup);
                        })) {
                        m_impl->lastError = "GPU particle rendering export recording failed";
                        return false;
                    }
                }
                if (emitter.ribbonTopology) {
                    (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        emitter.ribbonTopology->RecordReset(commands);
                        return true;
                    });
                    (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                        emitter.ribbonTopology->RecordInitialize(commands);
                        return true;
                    });
                    for (uint32_t pass = 0; pass < ParticleGpuRibbonTopology::PassCount; ++pass) {
                        (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            emitter.ribbonTopology->RecordHistogram(commands, pass);
                            return true;
                        });
                        (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            emitter.ribbonTopology->RecordScan(commands, pass);
                            return true;
                        });
                        (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                            emitter.ribbonTopology->RecordScatter(commands, pass);
                            return true;
                        });
                    }
                }
                emitter.exportedThisFrame = true;
            }

            (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                emitter.bounds->RecordReset(commands, request.boundsMode, request.manualBoundsLower,
                                            request.manualBoundsUpper);
                return true;
            });
            (void)recordComputeStage([&](const rhi::ComputeCommandEncoder &commands) {
                emitter.bounds->RecordReduce(commands);
                return true;
            });

            if (emitter.hasRenderPublication != request.render) {
                emitter.hasRenderPublication = request.render;
                registryDirty = true;
            }
        }
        emitter.pendingRequests.clear();
    }

    if (registryDirty)
        (void)m_impl->drawRegistry->Replace(m_impl->BuildDrawEntries());
    ++m_impl->scheduleFrameIndex;
    return true;
}

void RhiParticleSystemManager::NotifySubmission(bool submitted) noexcept
{
    for (const auto &[_, domain] : m_impl->spawnDomains)
        domain->NotifySubmission(submitted);
    for (const auto &[_, emitter] : m_impl->emitters) {
        emitter->runtime->NotifySubmission(submitted);
        if (submitted)
            emitter->exportedThisFrame = false;
    }
}

bool RhiParticleSystemManager::RequiresSceneDepth(uint32_t cameraMask, int32_t queueMin,
                                                  int32_t queueMax) const noexcept
{
    if (!m_impl->drawRegistry)
        return false;
    const auto entries = m_impl->drawRegistry->SnapshotShared(queueMin, queueMax);
    if (!entries)
        return false;
    return std::any_of(entries->begin(), entries->end(), [cameraMask](const GpuParticleDrawEntry &entry) {
        return (entry.ownerLayerMask & cameraMask) != 0 && entry.renderer && entry.renderer->RequiresSceneDepth();
    });
}

bool RhiParticleSystemManager::WasEmitterExportedThisFrame(uint64_t emitterId) const noexcept
{
    const auto found = m_impl->emitters.find(emitterId);
    return found != m_impl->emitters.end() && found->second->exportedThisFrame;
}

void RhiParticleSystemManager::ReleaseView(rhi::BufferHandle globals) noexcept
{
    if (!globals.IsValid())
        return;
    for (const auto &[_, emitter] : m_impl->emitters) {
        for (const auto &output : emitter->outputs) {
            if (output.renderer)
                output.renderer->ReleaseView(globals);
        }
    }
}

uint64_t RhiParticleSystemManager::ActiveArtifactRevision(uint64_t id) const noexcept
{
    if (!m_impl->emissionSupported) {
        const auto found = m_impl->capacityLimitedEmitterRevisions.find(id);
        return found == m_impl->capacityLimitedEmitterRevisions.end() ? 0 : found->second;
    }
    const auto found = m_impl->emitters.find(id);
    return found == m_impl->emitters.end() ? 0 : found->second->artifactRevision;
}

bool RhiParticleSystemManager::ActiveStateWasPreserved(uint64_t id) const noexcept
{
    const auto found = m_impl->emitters.find(id);
    return found != m_impl->emitters.end() && found->second->statePreservedOnPublish;
}

size_t RhiParticleSystemManager::ActiveOutputCount(uint64_t id) const noexcept
{
    const auto found = m_impl->emitters.find(id);
    return found == m_impl->emitters.end() ? 0 : found->second->outputs.size();
}

int32_t RhiParticleSystemManager::ActiveOutputRenderQueue(uint64_t emitterId, uint64_t outputId) const noexcept
{
    const auto found = m_impl->emitters.find(emitterId);
    if (found == m_impl->emitters.end())
        return -1;
    for (const auto &output : found->second->outputs) {
        if (output.id == outputId && output.renderer)
            return output.renderer->RenderQueue();
    }
    return -1;
}

std::optional<ParticleOutputSemantics> RhiParticleSystemManager::ActiveOutputSemantics(uint64_t emitterId,
                                                                                       uint64_t outputId) const noexcept
{
    const auto found = m_impl->emitters.find(emitterId);
    if (found == m_impl->emitters.end())
        return std::nullopt;
    for (const auto &output : found->second->outputs) {
        if (output.id == outputId)
            return output.semantics;
    }
    return std::nullopt;
}

const std::string &RhiParticleSystemManager::LastError() const noexcept
{
    return m_impl->lastError;
}

} // namespace infernux::particle
