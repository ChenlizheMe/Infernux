#include "ParticleGpuSystemManagerImpl.h"

#include <function/renderer/particle/ParticleComputePreflight.h>

namespace infernux::particle
{

ParticleGpuSystemManager::ParticleGpuSystemManager() : m_impl(std::make_unique<Impl>())
{
}

ParticleGpuSystemManager::~ParticleGpuSystemManager()
{
    Shutdown();
}

struct ParticleGpuSystemManagerBackendAccess
{
    static ParticleGpuSystemManager::Impl *Get(ParticleGpuSystemManager &manager) noexcept
    {
        return manager.m_impl.get();
    }
};

bool InitializeVulkanParticleGpuSystemManager(
    ParticleGpuSystemManager &manager, vk::VkDeviceContext &context, vk::VkPipelineManager &pipelines,
    vk::VkResourceManager &resources, GpuRetirementQueue &deletionQueue, ParticleGpuDrawRegistry &drawRegistry,
    GpuBillboardTextureResolver textureResolver, GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver,
    GpuParticleSkinnedMeshResolver skinnedMeshResolver, const GpuParticleSortProgram &sortProgram,
    const GpuParticleCullProgram &cullProgram, const GpuParticleBoundsProgram &boundsProgram,
    const GpuParticleMigrationProgram &migrationProgram, const GpuParticleSpawnProgram &spawnProgram,
    const GpuParticleRibbonProgram &ribbonTopologyProgram, CompiledParticleShader stateGatherShader,
    const GpuParticleGraphicsPrograms &graphicsPrograms)
{
    auto *impl = ParticleGpuSystemManagerBackendAccess::Get(manager);
    if (!impl || impl->context || !context.IsValid() || !boundsProgram.IsValid() || !migrationProgram.IsValid() ||
        !spawnProgram.IsValid()) {
        INXLOG_ERROR("ParticleGpuSystemManager initialization contract rejected: impl=", impl != nullptr,
                     " already_initialized=", impl && impl->context != nullptr, " context=", context.IsValid(),
                     " bounds=", boundsProgram.IsValid(), " migration=", migrationProgram.IsValid(),
                     " spawn=", spawnProgram.IsValid());
        return false;
    }
    impl->context = &context;
    impl->pipelines = &pipelines;
    impl->resources = &resources;
    impl->deletionQueue = &deletionQueue;
    impl->drawRegistry = &drawRegistry;
    impl->textureResolver = std::move(textureResolver);
    impl->vectorFieldTextureResolver = std::move(vectorFieldTextureResolver);
    impl->skinnedMeshResolver = std::move(skinnedMeshResolver);
    impl->graphicsPrograms = graphicsPrograms;
    impl->computePrograms = std::make_shared<ParticleComputeProgramCache>(context.GetRhiDevice());
    impl->graphicsProgramCache = std::make_unique<ParticleGpuGraphicsProgramCache>(context.GetRhiDevice());
    impl->collisionScene = std::make_unique<ParticleGpuCollisionScene>();
    if (!impl->collisionScene->Create(context.GetRhiDevice(), ParticleGpuCollisionScene::DefaultCapacity)) {
        INXLOG_ERROR("ParticleGpuSystemManager failed to create the collision scene");
        manager.Shutdown();
        return false;
    }
    auto boundsStorage = std::make_shared<GpuParticleBoundsProgramStorage>();
    if (!boundsStorage->Assign(boundsProgram)) {
        INXLOG_ERROR("ParticleGpuSystemManager failed to retain the bounds program");
        manager.Shutdown();
        return false;
    }
    impl->boundsProgram = std::move(boundsStorage);
    auto migrationStorage = std::make_shared<GpuParticleMigrationProgramStorage>();
    if (!migrationStorage->Assign(migrationProgram)) {
        INXLOG_ERROR("ParticleGpuSystemManager failed to retain the migration program");
        manager.Shutdown();
        return false;
    }
    impl->migrationProgram = std::move(migrationStorage);
    auto spawnStorage = std::make_shared<GpuParticleSpawnProgramStorage>();
    if (!spawnStorage->Assign(spawnProgram)) {
        INXLOG_ERROR("ParticleGpuSystemManager failed to retain the graph spawn program");
        manager.Shutdown();
        return false;
    }
    impl->spawnProgram = std::move(spawnStorage);
    if (IsCompiledParticleShaderValid(stateGatherShader))
        impl->stateGatherShader = std::move(stateGatherShader);
    if (ribbonTopologyProgram.IsValid()) {
        auto ribbonTopologyStorage = std::make_shared<GpuParticleRibbonProgramStorage>();
        if (!ribbonTopologyStorage->Assign(ribbonTopologyProgram)) {
            INXLOG_ERROR("ParticleGpuSystemManager failed to retain the ribbon programs");
            manager.Shutdown();
            return false;
        }
        impl->ribbonTopologyProgram = std::move(ribbonTopologyStorage);
    }
    if (cullProgram.IsValid()) {
        auto storage = std::make_shared<GpuParticleCullProgramStorage>();
        if (!storage->Assign(cullProgram)) {
            INXLOG_ERROR("ParticleGpuSystemManager failed to retain the cull program");
            manager.Shutdown();
            return false;
        }
        impl->cullProgram = std::move(storage);
    }
    if (sortProgram.IsValid()) {
        auto storage = std::make_shared<GpuParticleSortProgramStorage>();
        if (!storage->Assign(sortProgram)) {
            INXLOG_ERROR("ParticleGpuSystemManager failed to retain the sort program");
            manager.Shutdown();
            return false;
        }
        impl->sortProgram = std::move(storage);
    }
    std::string graphError;
    impl->graphState = impl->BuildGraph({}, &graphError);
    if (!impl->graphState) {
        INXLOG_ERROR("ParticleGpuSystemManager failed to create the initial graph: ", graphError);
        manager.Shutdown();
        return false;
    }
    return true;
}

bool ParticleGpuSystemManager::PrepareOutputPipeline(const GpuParticleOutputProgram &output,
                                                     const MaterialPassPipelineDescriptor &pass,
                                                     rhi::BindingLayoutHandle viewLayout, bool sceneDepthIsDepth)
{
    const auto &semantics = output.semantics;
    auto program = m_impl->graphicsProgramCache->Acquire(m_impl->graphicsPrograms.at(static_cast<size_t>(output.type)),
                                                         output.shaderProgram, semantics.softParticles,
                                                         ParticleOutputCull(output.type));
    if (!program)
        throw std::runtime_error("Could not prepare particle output shader: " + output.stableId);
    return program->Prepare(
        ParticleOutputPass(pass, semantics.receiveSceneLighting),
        ResolveParticleMaterialState(output.material.get(), output.fallbackMaterial, semantics.softParticles),
        viewLayout, ParticleOutputDepthKind(pass.target, semantics.softParticles, sceneDepthIsDepth));
}

void ParticleGpuSystemManager::Shutdown() noexcept
{
    if (!m_impl)
        return;
    if (m_impl->meshUploadOwner) {
        m_impl->meshUploadOwner->RemoveSource(m_impl->meshUploadSource);
        m_impl->meshUploadOwner = nullptr;
        m_impl->meshUploadSource = 0;
    }
    if (m_impl->drawRegistry)
        m_impl->drawRegistry->Clear();
    m_impl->FailDiagnostics(0, "GPU particle manager shut down before diagnostic recording completed");
    m_impl->recordedDiagnostics.clear();
    m_impl->preparedStateCaptures.clear();
    m_impl->stateCaptures.clear();
    m_impl->graphState.reset();
    m_impl->emitters.clear();
    m_impl->requiresCollisionScene = false;
    for (auto &[key, upload] : m_impl->meshUploads)
        upload.packJob.Cancel();
    m_impl->meshUploads.clear();
    m_impl->collisionScene.reset();
    m_impl->drawRegistry = nullptr;
    m_impl->textureResolver = {};
    m_impl->vectorFieldTextureResolver = {};
    m_impl->skinnedMeshResolver = {};
    m_impl->cullProgram.reset();
    m_impl->sortProgram.reset();
    m_impl->boundsProgram.reset();
    m_impl->migrationProgram.reset();
    m_impl->spawnProgram.reset();
    m_impl->ribbonTopologyProgram.reset();
    m_impl->graphicsPrograms = {};
    m_impl->stateGatherProgram.reset();
    m_impl->stateGatherShader.reset();
    m_impl->stateGatherError.clear();
    m_impl->computePrograms.reset();
    m_impl->graphicsProgramCache.reset();
    m_impl->deletionQueue = nullptr;
    m_impl->pipelines = nullptr;
    m_impl->resources = nullptr;
    m_impl->context = nullptr;
}

void ParticleGpuSystemManager::RegisterMeshUploadWork(FrameWorkOwner &owner)
{
    auto &impl = *m_impl;
    if (impl.meshUploadOwner)
        return;

    FrameWorkSource source;
    // These meshes are prerequisites of a requested graph publication, like
    // on-demand texture assets; active simulation must not starve their upload.
    source.interactive = true;
    source.observe = [&impl] { impl.PollMeshUploads(); };
    source.refresh = source.observe;
    source.describe = [&impl, &owner] {
        FrameWorkFacts facts;
        const auto order = [](uint64_t token, uint64_t cursor) { return std::pair(token <= cursor, token); };
        for (const auto &[key, upload] : impl.meshUploads) {
            if (!upload.source) {
                facts.pending |= std::any_of(upload.tickets.begin(), upload.tickets.end(),
                                             [](const auto &ticket) { return ticket && ticket->IsPending(); });
                continue;
            }
            facts.pending = true;
            if (upload.packJob.IsValid()) {
                facts.workerBusy = true;
                continue;
            }
            if (!upload.tickets[Impl::MeshUpload::Vertices]) {
                if ((!facts.host.ready ||
                     order(upload.token, impl.lastMeshPackToken) < order(facts.host.token, impl.lastMeshPackToken)) &&
                    owner.CanAdmitResource(FrameWorkResource::Cpu, impl.lastMeshPackNanoseconds, true) &&
                    owner.CanReserveCpuStorage(upload.source->WorkspaceBytes()))
                    facts.host = {upload.token, 0, true, false};
                continue;
            }
            const auto &ticket = upload.tickets[upload.NextPart()];
            if (impl.resources->PlanBufferUploadBlock(*ticket, owner, sizeof(uint32_t)) &&
                (!facts.gpu.ready ||
                 order(upload.token, impl.lastMeshUploadToken) < order(facts.gpu.token, impl.lastMeshUploadToken)))
                facts.gpu = {upload.token, 0, true, false};
        }
        if (facts.workerBusy)
            facts.host = {};
        return facts;
    };
    source.advance = [&impl, &owner](bool gpu, uint64_t token) {
        for (auto &[key, upload] : impl.meshUploads) {
            if (upload.token != token || !upload.source)
                continue;
            try {
                if (!gpu) {
                    impl.lastMeshPackToken = token;
                    return impl.StartMeshPack(upload);
                }
                impl.lastMeshUploadToken = token;
                const auto part = upload.NextPart();
                const auto bytes =
                    impl.resources->PlanBufferUploadBlock(*upload.tickets[part], owner, sizeof(uint32_t));
                return bytes && impl.AppendMeshUpload(upload, part, bytes);
            } catch (const std::exception &exception) {
                upload.Fail(std::string("GPU particle Mesh upload failed: ") + exception.what());
                return true;
            }
        }
        return false;
    };
    impl.meshUploadSource = owner.AddSource(std::move(source));
    impl.meshUploadOwner = &owner;
}

GpuParticlePublicationStatus ParticleGpuSystemManager::ApplyGraph(const GpuParticleGraphProgram &program,
                                                                  std::string *error, bool waitForCompute)
{
    return ApplyGraphs(std::vector<GpuParticleGraphProgram>{program}, error, waitForCompute);
}

GpuParticlePublicationStatus ParticleGpuSystemManager::ApplyGraphs(const std::vector<GpuParticleGraphProgram> &programs,
                                                                   std::string *error, bool waitForCompute)
{
    if (error)
        error->clear();
    if (!m_impl || !m_impl->context || !m_impl->drawRegistry) {
        SetError(error, "GPU particle manager is not initialized");
        return GpuParticlePublicationStatus::Failed;
    }
    if (programs.empty()) {
        SetError(error, "GPU particle graph publication batch cannot be empty");
        return GpuParticlePublicationStatus::Failed;
    }

    Impl::EmitterMap candidates = m_impl->emitters;
    std::unordered_set<uint64_t> batchIds;
    std::unordered_set<uint64_t> graphInstanceIds;
    std::size_t operationCount = 0;
    for (const auto &program : programs)
        operationCount += program.emitters.size() + program.removeEmitterIds.size();
    batchIds.reserve(operationCount);
    graphInstanceIds.reserve(programs.size());

    for (const auto &program : programs) {
        if (program.graphInstanceId == 0 || !graphInstanceIds.insert(program.graphInstanceId).second) {
            SetError(error, "GPU particle publication batch contains an invalid or duplicate graph instance id");
            return GpuParticlePublicationStatus::Failed;
        }
        if (program.emitters.empty() && program.removeEmitterIds.empty()) {
            SetError(error, "GPU particle update batch cannot be empty");
            return GpuParticlePublicationStatus::Failed;
        }
        for (const uint64_t id : program.removeEmitterIds) {
            if (id == 0 || !batchIds.insert(id).second) {
                SetError(error, "GPU particle update batch contains invalid or duplicate removal ids");
                return GpuParticlePublicationStatus::Failed;
            }
            const auto existing = m_impl->emitters.find(id);
            if (existing != m_impl->emitters.end() && existing->second->graphInstanceId != program.graphInstanceId) {
                SetError(error, "GPU particle graph cannot remove another graph's emitter");
                return GpuParticlePublicationStatus::Failed;
            }
            candidates.erase(id);
        }
        for (const auto &emitterProgram : program.emitters) {
            if (emitterProgram.graphInstanceId != program.graphInstanceId) {
                SetError(error, "GPU particle update batch mixes multiple graph instances");
                return GpuParticlePublicationStatus::Failed;
            }
            if (!batchIds.insert(emitterProgram.id).second) {
                SetError(error, "GPU particle update batch contains duplicate or conflicting emitter ids");
                return GpuParticlePublicationStatus::Failed;
            }
            const auto previous = m_impl->emitters.find(emitterProgram.id);
            if (previous != m_impl->emitters.end() && previous->second->graphInstanceId != program.graphInstanceId) {
                SetError(error, "GPU particle emitter id is already owned by another graph");
                return GpuParticlePublicationStatus::Failed;
            }
            if (!m_impl->PreflightEmitterProgram(
                    emitterProgram,
                    previous != m_impl->emitters.end() ? previous->second : std::shared_ptr<Impl::Emitter>{}, error))
                return GpuParticlePublicationStatus::Failed;
        }
    }

    // Inactive emitters still reserve their draw identities. Validate the
    // complete replacement set before uploads or the first render request.
    std::unordered_set<uint64_t> outputIds;
    for (const auto &[id, emitter] : candidates)
        if (!batchIds.count(id))
            for (const auto &output : emitter->outputs)
                outputIds.insert(output.id);
    for (const auto &program : programs)
        for (const auto &emitter : program.emitters)
            for (const auto &output : emitter.outputs)
                if (!outputIds.insert(output.id).second) {
                    SetError(error, "GPU particle draw output IDs must be unique across emitters");
                    return GpuParticlePublicationStatus::Failed;
                }

    // Keep the live graph intact while mesh uploads and Slang pipeline preparations advance.
    bool waitingForMesh = false;
    bool computeReady = true;
    const ParticleBuiltinComputePrograms builtins{*m_impl->spawnProgram,     *m_impl->boundsProgram,
                                                  *m_impl->migrationProgram, m_impl->cullProgram.get(),
                                                  m_impl->sortProgram.get(), m_impl->ribbonTopologyProgram.get()};
    try {
        for (const auto &program : programs) {
            for (const auto &emitterProgram : program.emitters) {
                if (!m_impl->PrepareMeshUploads(emitterProgram, waitingForMesh, error))
                    return GpuParticlePublicationStatus::Failed;
                computeReady &= PrepareParticleEmitterCompute(*m_impl->computePrograms, emitterProgram, builtins, true,
                                                              emitterProgram.supportsFusedUpdateRendering);
            }
        }
        // Explicit callers with a stopped frame driver have no future tick to
        // publish these jobs. Queue the whole batch before joining any of it.
        if (!computeReady && !waitingForMesh && waitForCompute) {
            computeReady = true;
            for (const auto &program : programs)
                for (const auto &emitterProgram : program.emitters)
                    computeReady &=
                        PrepareParticleEmitterCompute(*m_impl->computePrograms, emitterProgram, builtins, true,
                                                      emitterProgram.supportsFusedUpdateRendering, true);
        }
    } catch (const std::exception &exception) {
        SetError(error, exception.what());
        return GpuParticlePublicationStatus::Failed;
    }
    if (waitingForMesh || !computeReady)
        return GpuParticlePublicationStatus::Pending;

    for (const auto &program : programs) {
        for (const auto &emitterProgram : program.emitters) {
            const auto previous = m_impl->emitters.find(emitterProgram.id);
            bool uploadPending = false;
            auto emitter = m_impl->CreateEmitter(emitterProgram,
                                                 previous != m_impl->emitters.end() ? previous->second
                                                                                    : std::shared_ptr<Impl::Emitter>{},
                                                 uploadPending, error);
            if (!emitter)
                return uploadPending ? GpuParticlePublicationStatus::Pending : GpuParticlePublicationStatus::Failed;
            candidates[emitterProgram.id] = std::move(emitter);
        }
    }

    auto candidateGraph = m_impl->BuildGraph(candidates, error);
    if (!candidateGraph)
        return GpuParticlePublicationStatus::Failed;
    m_impl->computePrograms->Prune();
    if (!m_impl->drawRegistry->Replace(m_impl->BuildDrawEntries(candidates))) {
        SetError(error, "failed to publish GPU particle draw entries");
        return GpuParticlePublicationStatus::Failed;
    }

    auto oldGraph = std::move(m_impl->graphState);
    auto oldEmitters = std::move(m_impl->emitters);
    for (const auto &program : programs) {
        m_impl->FailDiagnostics(program.graphInstanceId,
                                "GPU particle graph changed before diagnostic recording completed");
    }
    m_impl->graphState = std::move(candidateGraph);
    m_impl->emitters = std::move(candidates);
    m_impl->requiresCollisionScene =
        std::any_of(m_impl->emitters.begin(), m_impl->emitters.end(),
                    [](const auto &entry) { return entry.second && entry.second->sourceProgram.collisionEnabled; });
    m_impl->Retire(std::move(oldGraph), std::move(oldEmitters));
    return GpuParticlePublicationStatus::Published;
}

bool ParticleGpuSystemManager::UpdateGraphParameters(uint64_t graphInstanceId,
                                                     const std::vector<GpuParticleParameterUpdate> &updates,
                                                     std::string *error)
{
    if (error)
        error->clear();
    if (!m_impl || !m_impl->context || graphInstanceId == 0 || updates.empty()) {
        SetError(error, "GPU particle parameter update is invalid");
        return false;
    }
    std::vector<std::shared_ptr<Impl::Emitter>> targets;
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)id;
        if (emitter && emitter->graphInstanceId == graphInstanceId)
            targets.push_back(emitter);
    }
    if (targets.empty()) {
        SetError(error, "GPU particle graph instance is not active");
        return false;
    }
    const size_t wordCount = targets.front()->sourceProgram.parameterWords.size();
    if (std::any_of(targets.begin(), targets.end(),
                    [&](const auto &emitter) {
                        return !emitter->runtime || emitter->sourceProgram.parameterWords.size() != wordCount;
                    }) ||
        std::any_of(updates.begin(), updates.end(), [&](const auto &update) {
            return uint64_t(update.wordOffset) + update.words.size() > wordCount;
        })) {
        SetError(error, "GPU particle parameter layout does not match the active graph");
        return false;
    }
    if (!m_impl->graphState) {
        SetError(error, "GPU particle graph state is unavailable");
        return false;
    }
    const auto domain = m_impl->graphState->spawnDomains.find(graphInstanceId);
    if (domain == m_impl->graphState->spawnDomains.end() || !domain->second->UpdateParameters(updates)) {
        SetError(error, "GPU particle shared parameter upload failed");
        return false;
    }
    for (const auto &emitter : targets)
        for (const auto &update : updates)
            std::copy(update.words.begin(), update.words.end(),
                      emitter->sourceProgram.parameterWords.begin() + update.wordOffset);
    return true;
}

void ParticleGpuSystemManager::NotifySubmission(bool submitted) noexcept
{
    if (!m_impl)
        return;
    if (!submitted)
        for (const auto &work : m_impl->preparedStateCaptures)
            work->capture->Cancel("GPU particle state capture submission was not accepted");
    m_impl->preparedStateCaptures.clear();
    for (auto &diagnostic : m_impl->recordedDiagnostics) {
        if (submitted) {
            m_impl->deletionQueue->Retire(std::move(diagnostic.complete));
        } else {
            std::scoped_lock lock(m_impl->diagnosticState->mutex);
            auto &snapshot = m_impl->diagnosticState->snapshots.at(diagnostic.requestId);
            snapshot.status = GpuParticleDiagnosticStatus::Failed;
            snapshot.error = "GPU particle diagnostic submission was not accepted";
        }
    }
    m_impl->recordedDiagnostics.clear();
    if (m_impl->collisionScene) {
        // Export buffers are read by the raw particle transfer recording. Keep
        // their frozen owners until this actual submission completes, just as
        // diagnostic captures above retain their submission-owned resources.
        if (submitted) {
            auto payloads = m_impl->collisionScene->RecordedDeviceConsumers();
            if (!payloads.empty())
                m_impl->deletionQueue->Retire([payloads = std::move(payloads)] {});
        }
        m_impl->collisionScene->NotifySubmission(submitted);
    }
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)id;
        emitter->runtime->NotifySubmission(submitted);
    }
    if (m_impl->graphState) {
        for (const auto &[id, domain] : m_impl->graphState->spawnDomains) {
            (void)id;
            domain->NotifySubmission(submitted);
        }
    }
}

bool ParticleGpuSystemManager::PublishCollisionScene(const GpuParticleCollisionSceneSnapshot &snapshot,
                                                     std::string *error)
{
    if (!m_impl || !m_impl->collisionScene) {
        SetError(error, "GPU particle collision scene is not initialized");
        return false;
    }
    return m_impl->collisionScene->Publish(snapshot, error);
}

uint64_t ParticleGpuSystemManager::CollisionSceneRevision() const noexcept
{
    return m_impl && m_impl->collisionScene ? m_impl->collisionScene->PublishedRevision() : 0;
}

uint32_t ParticleGpuSystemManager::CollisionSceneColliderCount() const noexcept
{
    return m_impl && m_impl->collisionScene ? m_impl->collisionScene->PublishedColliderCount() : 0;
}

bool ParticleGpuSystemManager::RequiresCollisionScene() const noexcept
{
    return m_impl && m_impl->requiresCollisionScene;
}

void ParticleGpuSystemManager::InvalidateTextureAssets(const std::string &textureGuid)
{
    if (!m_impl || textureGuid.empty())
        return;
    std::unordered_set<InxMaterial *> invalidated;
    for (const auto &[id, emitter] : m_impl->emitters) {
        for (const auto &output : emitter->outputs) {
            const auto &material = output.material;
            if (!material || material->IsDeleted() || invalidated.count(material.get()))
                continue;
            for (const auto &[name, property] : material->GetAllProperties()) {
                if (property.type == MaterialPropertyType::Texture2D &&
                    std::get<std::string>(property.value) == textureGuid) {
                    material->InvalidateTextureAssets(textureGuid, false);
                    invalidated.insert(material.get());
                    break;
                }
            }
        }
    }
}

bool ParticleGpuSystemManager::RefreshMaterialProgram(const std::shared_ptr<InxMaterial> &material,
                                                      std::shared_ptr<const ShaderProgramArtifact> shaderProgram,
                                                      std::string *error)
{
    if (error)
        error->clear();
    if (!m_impl || !m_impl->context || !m_impl->drawRegistry) {
        SetError(error, "GPU particle manager is not initialized");
        return false;
    }
    if (!material) {
        SetError(error, "GPU particle material refresh requires a live material");
        return false;
    }
    const bool referenced = std::any_of(m_impl->emitters.begin(), m_impl->emitters.end(), [&](const auto &entry) {
        return std::any_of(entry.second->outputs.begin(), entry.second->outputs.end(),
                           [&](const auto &output) { return output.material.get() == material.get(); });
    });
    if (!referenced)
        return true;
    if (shaderProgram && (!shaderProgram->IsValid() || shaderProgram->domain != ShaderProgramDomain::ParticleSprite)) {
        SetError(error, "GPU particle material must resolve to a valid linked ParticleSprite shader program");
        return false;
    }

    struct Replacement
    {
        Impl::Emitter::Output *output = nullptr;
        std::shared_ptr<const ShaderProgramArtifact> previousProgram;
        std::shared_ptr<ParticleGpuOutputRenderer> previousRenderer;
        std::shared_ptr<ParticleGpuOutputRenderer> nextRenderer;
    };
    std::vector<Replacement> replacements;
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)id;
        for (auto &output : emitter->outputs) {
            if (output.material.get() != material.get())
                continue;
            const bool sameProgram =
                output.shaderProgram && shaderProgram && output.shaderProgram->key == shaderProgram->key;
            if (sameProgram)
                continue;
            if (!shaderProgram || !shaderProgram->IsValid() ||
                shaderProgram->domain != ShaderProgramDomain::ParticleSprite) {
                SetError(error, "GPU particle surface output requires a valid linked ParticleSprite shader program");
                return false;
            }
            if (output.semantics.receiveSceneLighting &&
                !shaderProgram->FindVariant(ShaderCompileTarget::ForwardPlus)) {
                SetError(error, "GPU particle output '" + output.stableId +
                                    "' requires a linked Particle Forward+ shader variant when Receive Scene "
                                    "Lighting is enabled");
                return false;
            }
            GpuParticleOutputProgram candidate;
            candidate.id = output.id;
            candidate.stableId = output.stableId;
            candidate.type = output.type;
            candidate.mesh = output.mesh;
            candidate.material = material;
            candidate.shaderProgram = shaderProgram;
            candidate.fallbackMaterial = output.fallbackMaterial;
            candidate.semantics = output.semantics;
            candidate.flipbookColumns = output.flipbookColumns;
            candidate.flipbookRows = output.flipbookRows;
            candidate.ribbonUvMode = output.ribbonUvMode;
            candidate.ribbonUvScale = output.ribbonUvScale;
            bool uploadPending = false;
            auto renderer = m_impl->CreateOutputRenderer(*emitter, candidate, uploadPending, error);
            if (!renderer) {
                SetError(error, "failed to refresh GPU particle material for output '" + output.stableId + "'");
                return false;
            }
            replacements.push_back({&output, output.shaderProgram, output.renderer, std::move(renderer)});
        }
    }
    if (replacements.empty())
        return true;

    for (auto &replacement : replacements) {
        replacement.output->shaderProgram = shaderProgram;
        replacement.output->renderer = replacement.nextRenderer;
    }
    if (!m_impl->drawRegistry->Replace(m_impl->BuildDrawEntries(m_impl->emitters))) {
        for (auto &replacement : replacements) {
            replacement.output->shaderProgram = std::move(replacement.previousProgram);
            replacement.output->renderer = std::move(replacement.previousRenderer);
        }
        SetError(error, "failed to publish refreshed GPU particle material draw entries");
        return false;
    }

    std::vector<std::shared_ptr<ParticleGpuOutputRenderer>> retired;
    retired.reserve(replacements.size());
    for (auto &replacement : replacements)
        retired.push_back(std::move(replacement.previousRenderer));
    if (m_impl->deletionQueue) {
        m_impl->deletionQueue->Retire([retired = std::move(retired)]() mutable { retired.clear(); });
    }
    return true;
}

void ParticleGpuSystemManager::Clear()
{
    if (!m_impl || !m_impl->context || m_impl->emitters.empty())
        return;
    auto candidateGraph = m_impl->BuildGraph({}, nullptr);
    if (!candidateGraph)
        return;
    if (m_impl->drawRegistry && !m_impl->drawRegistry->Replace({}))
        return;
    auto oldGraph = std::move(m_impl->graphState);
    auto oldEmitters = std::move(m_impl->emitters);
    m_impl->FailDiagnostics(0, "GPU particle graph was cleared before diagnostic recording completed");
    m_impl->graphState = std::move(candidateGraph);
    m_impl->emitters.clear();
    m_impl->requiresCollisionScene = false;
    m_impl->Retire(std::move(oldGraph), std::move(oldEmitters));
}

bool ParticleGpuSystemManager::BeginFrame(uint64_t id, const GpuParticleFrameRequest &request,
                                          const GpuParticleTransforms &transforms)
{
    if (!m_impl)
        return false;
    const auto emitter = m_impl->emitters.find(id);
    if (emitter == m_impl->emitters.end())
        return false;
    return BeginFrameBatch(emitter->second->graphInstanceId,
                           {{id, {}, request, transforms, emitter->second->sourceProgram.ownerLayerMask}});
}

bool ParticleGpuSystemManager::BeginFrameBatch(uint64_t graphInstanceId,
                                               const std::vector<GpuParticleBatchFrameItem> &items)
{
    if (!m_impl || !m_impl->graphState || graphInstanceId == 0 || items.empty())
        return false;

    // Migration callbacks mark completion while recording the command buffer,
    // before that command buffer has a submission ticket. Rebuilding the graph
    // from RecordAsyncExport/Execute therefore allowed the migration source,
    // descriptors, and pipelines to enter the retirement queue against the
    // previous GPU epoch. A rapid ParticleGraph save could destroy those
    // resources before the freshly recorded prime submission executed. The
    // next frame boundary runs after the prior submission has been published,
    // so retirement can safely inherit its completion epoch here.
    m_impl->RetireCompletedMigrations();

    struct PreparedItem
    {
        const GpuParticleBatchFrameItem *item = nullptr;
        std::shared_ptr<Impl::Emitter> emitter;
        ParticleRenderGraph *scheduler = nullptr;
        std::vector<GpuParticleFrameRequest> sequence;
    };
    std::vector<PreparedItem> prepared;
    prepared.reserve(items.size());
    std::unordered_set<uint64_t> emitterIds;
    emitterIds.reserve(items.size());
    const uint64_t frameIndex = items.front().request.frameIndex;
    auto &diagnostics = m_impl->pendingDiagnostics;
    auto diagnostic = std::find_if(diagnostics.begin(), diagnostics.end(), [graphInstanceId](const auto &request) {
        return request.graphInstanceId == graphInstanceId && request.remainingSampleFrames != 0;
    });
    if (diagnostic != diagnostics.end() && diagnostic->stateSampleCount && !m_impl->TryPrepareStateGather()) {
        if (!m_impl->stateGatherError.empty()) {
            std::scoped_lock lock(m_impl->diagnosticState->mutex);
            auto &snapshot = m_impl->diagnosticState->snapshots.at(diagnostic->requestId);
            snapshot.status = GpuParticleDiagnosticStatus::Failed;
            snapshot.error = m_impl->stateGatherError;
            diagnostics.erase(diagnostic);
        }
        diagnostic = diagnostics.end();
    }
    const bool resetCollisionDiagnostics = diagnostic != diagnostics.end() && diagnostic->resetPending;
    const bool collectCollisionDiagnostics = diagnostic != diagnostics.end() && !diagnostic->resetPending;
    const auto spawnDomain = m_impl->graphState->spawnDomains.find(graphInstanceId);
    if (spawnDomain == m_impl->graphState->spawnDomains.end())
        return false;

    for (const auto &item : items) {
        const auto emitter = m_impl->emitters.find(item.emitterId);
        const auto scheduler = m_impl->graphState->schedulerById.find(item.emitterId);
        if (item.emitterId == 0 || !emitterIds.insert(item.emitterId).second || item.request.frameIndex != frameIndex ||
            !IsFinite(item.transforms) || emitter == m_impl->emitters.end() ||
            scheduler == m_impl->graphState->schedulerById.end() ||
            emitter->second->graphInstanceId != graphInstanceId || !emitter->second->queuedFrameRequests.empty() ||
            item.prerollRequests.size() > 4096u)
            return false;
        PreparedItem decoded{&item, emitter->second, scheduler->second, item.prerollRequests};
        decoded.sequence.push_back(item.request);
        decoded.sequence.back().collectCollisionDiagnostics = collectCollisionDiagnostics;
        decoded.sequence.back().resetCollisionDiagnostics = resetCollisionDiagnostics;
        for (size_t substep = 0; substep < decoded.sequence.size(); ++substep) {
            const auto &request = decoded.sequence[substep];
            if (request.frameIndex != frameIndex || request.substepIndex != substep ||
                !ParticleRenderGraph::IsFrameRequestValid(request))
                return false;
        }
        // A pending reset is part of the next real frame, not a synthetic
        // frame of its own. Keeping bootstrap, reset-aware spawn preparation,
        // and the resumed simulation in one RenderGraph execution guarantees
        // that their resource transitions are described by one compiled pass
        // chain. Splitting reset into an execution followed by ContinueExecution
        // let CPU-side recording state advance before the bootstrap dispatch
        // had run, which could feed stale indirect arguments to the resumed
        // update after Play -> Stop -> Play.
        prepared.push_back(std::move(decoded));
    }

    for (const auto &entry : prepared)
        (void)m_impl->RefreshResources(*entry.emitter);

    // This is the transaction boundary for the batch: all schedulers are
    // preflighted before any one of them is armed, and the graph-level spawn
    // token is published only after every BeginFrame succeeds.
    for (const auto &entry : prepared) {
        if (!entry.scheduler->CanBeginFrame(entry.sequence.front()))
            return false;
    }
    for (const auto &entry : prepared) {
        std::vector<GpuSkinnedMeshFrameData> skinnedSources;
        for (const auto &mesh : entry.emitter->sourceProgram.meshInterfaces) {
            if (!mesh.skinnedRendererHandle)
                continue;
            if (!m_impl->skinnedMeshResolver)
                return false;
            const auto snapshot = m_impl->skinnedMeshResolver(mesh.skinnedRendererHandle());
            // A scene object may be destroyed between authoring and this frame.
            // Retain the last valid pose until the graph parameter is changed;
            // never invalidate a resident bind group mid-frame.
            if (!snapshot || !snapshot->mesh || snapshot->mesh.get() != mesh.mesh.get() || !snapshot->currentPalette ||
                snapshot->currentPalette->empty())
                continue;
            skinnedSources.push_back(
                {mesh.interfaceIndex, snapshot->revision, snapshot->sourceToWorld, snapshot->currentPalette});
        }
        if (!entry.emitter->runtime->UpdateSkinnedMeshSources(skinnedSources))
            return false;
        if (!entry.emitter->runtime->UpdateTransforms(entry.item->transforms))
            return false;
    }
    std::vector<bool> previousAcceptance;
    previousAcceptance.reserve(prepared.size());
    for (const auto &entry : prepared) {
        previousAcceptance.push_back(entry.emitter->lastSimulate);
        if (!spawnDomain->second->SetEmitterAcceptingBurstRequests(entry.emitter->sourceProgram.graphEmitterIndex,
                                                                   entry.sequence.front().simulate)) {
            for (size_t rollback = 0; rollback < previousAcceptance.size() - 1; ++rollback) {
                (void)spawnDomain->second->SetEmitterAcceptingBurstRequests(
                    prepared[rollback].emitter->sourceProgram.graphEmitterIndex, previousAcceptance[rollback]);
            }
            return false;
        }
    }
    for (const auto &entry : prepared) {
        if (!entry.scheduler->BeginFrame(entry.sequence.front())) {
            for (size_t rollback = 0; rollback < prepared.size(); ++rollback) {
                (void)spawnDomain->second->SetEmitterAcceptingBurstRequests(
                    prepared[rollback].emitter->sourceProgram.graphEmitterIndex, previousAcceptance[rollback]);
            }
            return false;
        }
    }
    spawnDomain->second->MarkFramePending();
    std::vector<GpuParticleDrawEntry> changedEntries;
    for (const auto &entry : prepared) {
        bool emitterDrawChanged = false;
        entry.emitter->queuedFrameRequests.assign(entry.sequence.begin() + 1, entry.sequence.end());
        if (entry.item->request.render && !entry.emitter->hasRenderPublication) {
            entry.emitter->hasRenderPublication = true;
            emitterDrawChanged = true;
        }
        entry.emitter->hasFrameRequest = true;
        entry.emitter->lastFrameIndex = entry.item->request.frameIndex;
        entry.emitter->lastSpawnCount = entry.item->request.spawnCount;
        entry.emitter->lastSimulate = entry.item->request.simulate;
        entry.emitter->lastRender = entry.item->request.render;
        entry.emitter->lastOffscreenPolicy = entry.item->request.offscreenPolicy;
        entry.emitter->lastBoundsMode = entry.item->request.boundsMode;
        auto &ownerLayerMask = entry.emitter->sourceProgram.ownerLayerMask;
        if (ownerLayerMask != entry.item->ownerLayerMask) {
            ownerLayerMask = entry.item->ownerLayerMask;
            emitterDrawChanged = emitterDrawChanged || entry.emitter->hasRenderPublication;
        }
        if (emitterDrawChanged)
            m_impl->AppendEmitterDrawEntries(*entry.emitter, changedEntries);
    }
    // Layer edits publish only draw metadata. The resident simulation, state
    // buffers, scheduler and emitter identities remain unchanged.
    if (!changedEntries.empty() && !m_impl->drawRegistry->UpsertBatch(std::move(changedEntries)))
        throw std::logic_error("Resident particle layer update produced invalid draw entries");
    if (resetCollisionDiagnostics)
        diagnostic->resetPending = false;
    else if (collectCollisionDiagnostics)
        --diagnostic->remainingSampleFrames;
    return true;
}

bool ParticleGpuSystemManager::SetEmitterPlaying(uint64_t id, bool playing)
{
    if (!m_impl || !m_impl->graphState)
        return false;
    const auto emitter = m_impl->emitters.find(id);
    if (emitter == m_impl->emitters.end())
        return false;
    const auto domain = m_impl->graphState->spawnDomains.find(emitter->second->graphInstanceId);
    return domain != m_impl->graphState->spawnDomains.end() &&
           domain->second->SetEmitterPlaying(emitter->second->sourceProgram.graphEmitterIndex, playing);
}

bool ParticleGpuSystemManager::Reset(uint64_t id)
{
    if (!m_impl || !m_impl->graphState)
        return false;
    const auto scheduler = m_impl->graphState->schedulerById.find(id);
    if (scheduler == m_impl->graphState->schedulerById.end())
        return false;
    const auto emitter = m_impl->emitters.find(id);
    if (emitter == m_impl->emitters.end())
        return false;
    const auto domain = m_impl->graphState->spawnDomains.find(emitter->second->graphInstanceId);
    if (domain == m_impl->graphState->spawnDomains.end() ||
        !domain->second->SetEmitterAcceptingBurstRequests(emitter->second->sourceProgram.graphEmitterIndex, false))
        return false;
    emitter->second->lastSimulate = false;
    const bool wasRendering = emitter->second->hasRenderPublication;
    emitter->second->lastRender = false;
    emitter->second->hasRenderPublication = false;
    emitter->second->queuedFrameRequests.clear();
    scheduler->second->Reset();
    domain->second->MarkFramePending();
    if (wasRendering && !m_impl->drawRegistry->RemoveEmitter(id))
        throw std::logic_error("Particle reset produced invalid draw entries");
    m_impl->FailDiagnostics(emitter->second->graphInstanceId,
                            "GPU particle graph was reset before diagnostic recording completed");
    return true;
}

void ParticleGpuSystemManager::ResetAll()
{
    if (!m_impl || !m_impl->graphState)
        return;
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)emitter;
        (void)Reset(id);
    }
}

void ParticleGpuSystemManager::Execute(rhi::CommandRecordingHandle command)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (!m_impl || !m_impl->graphState || !m_impl->graphState->graph || commandBuffer == VK_NULL_HANDLE)
        return;
    if (!m_impl->RecordPendingUploads(commandBuffer))
        throw std::runtime_error("GPU particle input upload failed");
    bool hasPendingEmitter = std::any_of(m_impl->graphState->schedulers.begin(), m_impl->graphState->schedulers.end(),
                                         [](const auto &scheduler) { return scheduler->HasPendingFrame(); });
    uint32_t recordedSteps = 0;
    while (hasPendingEmitter && recordedSteps < Impl::MaxQueuedSimulationStepsPerSubmission) {
        if (!m_impl->RecordPendingGraphExecution(commandBuffer))
            break;
        ++recordedSteps;
        if (!m_impl->HasQueuedFrameRequests())
            break;
        if (!m_impl->ArmNextQueuedFrameRequests()) {
            INXLOG_ERROR("GPU particle preroll sequence could not arm its next fixed step");
            m_impl->ClearQueuedFrameRequests();
            break;
        }
        hasPendingEmitter = true;
        if (recordedSteps < Impl::MaxQueuedSimulationStepsPerSubmission && !m_impl->RecordPendingUploads(commandBuffer))
            throw std::runtime_error("GPU particle substep input upload failed");
    }
    m_impl->RecordDiagnostics(commandBuffer);
    m_impl->RecordStateCaptures(commandBuffer, rhi::QueueRole::Graphics);
}

void ParticleGpuSystemManager::AbortAsyncRecording() noexcept
{
    if (m_impl)
        m_impl->AbortAsyncRecording();
}

bool ParticleGpuSystemManager::CanRecordPartitioned() const noexcept
{
    if (!m_impl || !m_impl->context || !m_impl->context->HasIndependentComputeQueue() || !m_impl->graphState ||
        !m_impl->graphState->graph || !m_impl->graphState->asyncPhasePartitioned || m_impl->emitters.empty())
        return false;
    const auto &plan = m_impl->graphState->graph->ComputeSubmissionPlan();
    const uint32_t boundary = m_impl->graphState->renderExportBatch;
    if (boundary == rhi::InvalidSubmissionBatchIndex || boundary == 0 || boundary >= plan.batches.size())
        return false;
    return std::any_of(m_impl->graphState->schedulers.begin(), m_impl->graphState->schedulers.end(),
                       [](const auto &scheduler) { return scheduler && scheduler->HasPendingFrame(); });
}

bool ParticleGpuSystemManager::CanExecuteAsync() const noexcept
{
    return CanRecordPartitioned() && !m_impl->HasQueuedFrameRequests() &&
           std::all_of(m_impl->emitters.begin(), m_impl->emitters.end(), [](const auto &entry) {
               return !entry.second->hasFrameRequest ||
                      entry.second->lastOffscreenPolicy == GpuParticleOffscreenPolicy::AlwaysSimulate;
           });
}

bool ParticleGpuSystemManager::HasPendingGpuWork() const noexcept
{
    if (!m_impl || !m_impl->graphState || m_impl->emitters.empty())
        return false;

    if (m_impl->requiresCollisionScene && m_impl->collisionScene && m_impl->collisionScene->HasPendingUpload())
        return true;
    if (!m_impl->pendingDiagnostics.empty() || !m_impl->stateCaptures.empty() || m_impl->HasQueuedFrameRequests())
        return true;
    if (std::any_of(m_impl->emitters.begin(), m_impl->emitters.end(),
                    [](const auto &entry) { return entry.second->runtime->HasPendingUploads(); }))
        return true;
    if (std::any_of(m_impl->graphState->spawnDomains.begin(), m_impl->graphState->spawnDomains.end(),
                    [](const auto &entry) { return entry.second->HasPendingUploads(); }))
        return true;

    return std::any_of(m_impl->graphState->schedulers.begin(), m_impl->graphState->schedulers.end(),
                       [](const auto &scheduler) { return scheduler && scheduler->HasPendingFrame(); });
}

uint64_t ParticleGpuSystemManager::AsyncExecutionGeneration() const noexcept
{
    return m_impl && m_impl->graphState ? m_impl->graphState->generation : 0;
}

bool ParticleGpuSystemManager::RecordAsyncSimulation(rhi::CommandRecordingHandle command)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (!CanRecordPartitioned() || commandBuffer == VK_NULL_HANDLE)
        return false;
    if (m_impl->graphState->asyncRecordingActive)
        m_impl->AbortAsyncRecording();
    if (!m_impl->RecordPendingUploads(commandBuffer)) {
        INXLOG_ERROR("GPU particle input upload failed during async simulation");
        return false;
    }
    auto &state = *m_impl->graphState;
    m_impl->RecordComputeBatches(state, commandBuffer, 0, state.renderExportBatch);
    state.asyncRecordingActive = true;
    return true;
}

bool ParticleGpuSystemManager::RecordAsyncExport(rhi::CommandRecordingHandle command)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (!m_impl || !m_impl->graphState || !m_impl->graphState->graph || commandBuffer == VK_NULL_HANDLE ||
        !m_impl->graphState->asyncRecordingActive)
        return false;
    auto &state = *m_impl->graphState;
    const auto &plan = state.graph->ComputeSubmissionPlan();
    state.asyncRecordingActive = false;
    m_impl->RecordComputeBatches(state, commandBuffer, state.renderExportBatch,
                                 static_cast<uint32_t>(plan.batches.size()));
    m_impl->RecordDiagnostics(commandBuffer);
    m_impl->RecordStateCaptures(commandBuffer, rhi::QueueRole::Compute);
    if (m_impl->HasQueuedFrameRequests() && !m_impl->ArmNextQueuedFrameRequests()) {
        INXLOG_ERROR("GPU particle preroll sequence could not arm its next fixed step");
        m_impl->ClearQueuedFrameRequests();
    }
    return true;
}

bool ParticleGpuSystemManager::Contains(uint64_t id) const
{
    return m_impl && m_impl->emitters.find(id) != m_impl->emitters.end();
}

size_t ParticleGpuSystemManager::Size() const
{
    return m_impl ? m_impl->emitters.size() : 0;
}

GpuParticleTelemetrySnapshot ParticleGpuSystemManager::TelemetrySnapshot() const
{
    GpuParticleTelemetrySnapshot snapshot;
    if (!m_impl)
        return snapshot;

    snapshot.systemCount = m_impl->emitters.size();
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)id;
        snapshot.outputCount += emitter->outputs.size();
        snapshot.totalCapacity += emitter->sourceProgram.capacity;
        const auto continuation = emitter->runtime->ContinuationTelemetry();
        if (continuation.capacity > 0) {
            ++snapshot.continuationSystemCount;
            snapshot.totalContinuationCapacity += continuation.capacity;
            snapshot.maximumContinuationProgramGeneration =
                std::max(snapshot.maximumContinuationProgramGeneration, continuation.programGeneration);
            snapshot.continuationPrepareRecordCalls += continuation.prepareRecordCalls;
            snapshot.continuationClassifyRecordCalls += continuation.classifyRecordCalls;
            snapshot.continuationDispatchRecordCalls += continuation.dispatchRecordCalls;
            snapshot.continuationResetPendingCount += continuation.resetPending ? 1u : 0u;
        }
        const auto contacts = emitter->runtime->ContactTelemetry();
        if (contacts.particleCapacity > 0) {
            ++snapshot.contactRuntimeSystemCount;
            snapshot.totalContactRecordCapacity += contacts.contactRecordCapacity;
            snapshot.totalContactWorkItemCapacity += contacts.workItemCapacity;
            snapshot.totalContactResidentBytes += contacts.contactBytes + contacts.hashBytes +
                                                  contacts.particleIndexBytes + contacts.particleStateBytes +
                                                  contacts.workItemBytes + contacts.continuationSnapshotBytes +
                                                  sizeof(GpuParticleContactCounters) + sizeof(std::array<uint32_t, 4>);
            snapshot.contactPrepareRecordCalls += emitter->runtime->ContactPrepareRecordCalls();
            snapshot.contactSolveRecordCalls += emitter->runtime->ContactSolveRecordCalls();
        }
        if (emitter->hasFrameRequest)
            snapshot.lastScheduledFrame = std::max(snapshot.lastScheduledFrame, emitter->lastFrameIndex);
    }
    for (const auto &[id, emitter] : m_impl->emitters) {
        (void)id;
        if (!emitter->hasFrameRequest || emitter->lastFrameIndex != snapshot.lastScheduledFrame)
            continue;
        ++snapshot.scheduledSystemCount;
        snapshot.simulatingSystemCount += emitter->lastSimulate ? 1u : 0u;
        snapshot.renderingSystemCount += emitter->lastRender ? 1u : 0u;
        snapshot.requestedSpawnCount += emitter->lastSpawnCount;
    }
    if (m_impl->collisionScene) {
        snapshot.collisionSceneRevision = m_impl->collisionScene->PublishedRevision();
        snapshot.collisionSceneColliderCount = m_impl->collisionScene->PublishedColliderCount();
        snapshot.collisionSceneTopologyRevision = m_impl->collisionScene->PublishedTopologyRevision();
        snapshot.collisionSceneMeshVertexCount = m_impl->collisionScene->PublishedMeshVertexCount();
        snapshot.collisionSceneMeshIndexCount = m_impl->collisionScene->PublishedMeshIndexCount();
        snapshot.collisionSceneMeshBvhNodeCount = m_impl->collisionScene->PublishedMeshBvhNodeCount();
    }
    return snapshot;
}

uint64_t ParticleGpuSystemManager::ActiveArtifactRevision(uint64_t id) const
{
    if (!m_impl)
        return 0;
    const auto found = m_impl->emitters.find(id);
    return found != m_impl->emitters.end() ? found->second->artifactRevision : 0;
}

bool ParticleGpuSystemManager::ActiveStateWasPreserved(uint64_t id) const
{
    if (!m_impl)
        return false;
    const auto found = m_impl->emitters.find(id);
    return found != m_impl->emitters.end() && found->second->statePreservedOnPublish;
}

size_t ParticleGpuSystemManager::ActiveOutputCount(uint64_t id) const
{
    if (!m_impl)
        return 0;
    const auto found = m_impl->emitters.find(id);
    return found != m_impl->emitters.end() ? found->second->outputs.size() : 0;
}

uint64_t ParticleGpuSystemManager::ActiveVectorFieldGeneration(uint64_t id, uint32_t interfaceIndex) const
{
    if (!m_impl)
        return 0;
    const auto found = m_impl->emitters.find(id);
    if (found == m_impl->emitters.end() || interfaceIndex >= found->second->vectorFieldGenerations.size())
        return 0;
    return found->second->vectorFieldGenerations[interfaceIndex];
}

int32_t ParticleGpuSystemManager::ActiveOutputRenderQueue(uint64_t emitterId, uint64_t outputId) const
{
    if (!m_impl || outputId == 0)
        return -1;
    const auto emitter = m_impl->emitters.find(emitterId);
    if (emitter == m_impl->emitters.end())
        return -1;
    const auto output = std::find_if(emitter->second->outputs.begin(), emitter->second->outputs.end(),
                                     [outputId](const auto &candidate) { return candidate.id == outputId; });
    return output != emitter->second->outputs.end() ? output->renderer->RenderQueue() : -1;
}

std::optional<ParticleOutputSemantics> ParticleGpuSystemManager::ActiveOutputSemantics(uint64_t emitterId,
                                                                                       uint64_t outputId) const
{
    if (!m_impl || outputId == 0)
        return std::nullopt;
    const auto emitter = m_impl->emitters.find(emitterId);
    if (emitter == m_impl->emitters.end())
        return std::nullopt;
    const auto output = std::find_if(emitter->second->outputs.begin(), emitter->second->outputs.end(),
                                     [outputId](const auto &candidate) { return candidate.id == outputId; });
    return output != emitter->second->outputs.end() ? std::optional{output->semantics} : std::nullopt;
}

std::vector<std::shared_ptr<GpuParticleStatePort>>
ParticleGpuSystemManager::CaptureState(uint64_t graphInstanceId, uint64_t emitterId, uint64_t artifactRevision,
                                       uint32_t firstRow, uint32_t rowCount, std::vector<GpuParticleStateField> fields)
{
    const auto found = m_impl->emitters.find(emitterId);
    if (!m_impl->stateGatherShader || found == m_impl->emitters.end() ||
        found->second->graphInstanceId != graphInstanceId || found->second->artifactRevision != artifactRevision)
        throw std::invalid_argument("GPU particle capture requires an active emitter with the requested layout");
    const auto stride = found->second->runtime->StateStride() / sizeof(uint32_t);
    const auto &limits = m_impl->context->GetDeviceProperties().limits;
    const uint64_t maxDispatchRows = uint64_t(limits.maxComputeWorkGroupCount[0]) * StateGatherProgram::WorkgroupSize;
    const uint64_t rowBytesPerWord = uint64_t(rowCount) * sizeof(uint32_t);
    if (rowCount == 0 || rowCount > maxDispatchRows || uint64_t(firstRow) + rowCount > UINT32_MAX || fields.empty() ||
        rowBytesPerWord * StateGatherProgram::IdentityWords > limits.maxStorageBufferRange)
        throw std::invalid_argument("GPU particle capture range does not fit the dispatch or state layout");
    for (const auto &field : fields) {
        if (field.wordCount == 0 || uint64_t(field.wordOffset) + field.wordCount > stride ||
            field.scalarType == rhi::ComputeScalarType::Int64 ||
            rowBytesPerWord * field.wordCount > limits.maxStorageBufferRange)
            throw std::invalid_argument("GPU particle capture field does not fit the state layout");
    }

    if (!m_impl->TryPrepareStateGather() && !m_impl->stateGatherError.empty())
        throw std::runtime_error(m_impl->stateGatherError);

    auto capture = std::make_shared<GpuParticleStateCapture>();
    capture->graphInstanceId = graphInstanceId;
    capture->emitterId = emitterId;
    capture->artifactRevision = artifactRevision;
    capture->requestId = m_impl->nextCaptureRequestId++;
    std::vector<std::shared_ptr<GpuParticleStatePort>> ports;
    ports.reserve(fields.size() + 1);
    capture->ports.reserve(ports.capacity());
    // Fields keep their request order, followed by the shared row identities.
    for (size_t i = 0; i <= fields.size(); ++i) {
        auto port = std::make_shared<GpuParticleStatePort>();
        port->capture = capture;
        capture->ports.push_back(port);
        ports.push_back(std::move(port));
    }
    m_impl->stateCaptures.push_back({capture, firstRow, rowCount, std::move(fields)});
    return ports;
}

void ParticleGpuSystemManager::PrepareStateCaptures(rhi::FrameSubmissionHost &frame, rhi::ComputeHost &host,
                                                    FrameWorkOwner &owner)
{
    m_impl->preparedStateCaptures.clear();
    auto &requests = m_impl->stateCaptures;
    requests.erase(std::remove_if(requests.begin(), requests.end(),
                                  [](const auto &request) {
                                      const auto capture = request.capture.lock();
                                      return !capture || capture->Done();
                                  }),
                   requests.end());
    if (requests.empty())
        return;
    if (!m_impl->TryPrepareStateGather()) {
        if (!m_impl->stateGatherError.empty()) {
            for (const auto &request : requests)
                if (const auto capture = request.capture.lock())
                    capture->Cancel(m_impl->stateGatherError.c_str());
            requests.clear();
        }
        return;
    }
    auto &device = m_impl->context->GetRhiDevice();
    uint64_t preparedNanoseconds = 0;
    for (const auto &request : requests) {
        const auto capture = request.capture.lock();
        const auto found = m_impl->emitters.find(capture->emitterId);
        if (found == m_impl->emitters.end() || found->second->artifactRevision != capture->artifactRevision) {
            capture->Cancel("GPU particle capture layout is no longer active");
            continue;
        }
        const uint64_t identityWords = uint64_t(request.rowCount) * StateGatherProgram::IdentityWords;
        uint64_t estimatedNanoseconds = 2 * identityWords * sizeof(uint32_t);
        for (const auto &field : request.fields)
            estimatedNanoseconds += 10000 + 2 * uint64_t(request.rowCount) * field.wordCount * sizeof(uint32_t);
        if (estimatedNanoseconds > owner.ResourceState(FrameWorkResource::Gpu).limit) {
            capture->Cancel("GPU particle capture exceeds the host GPU allowance; select fewer rows or attributes");
            continue;
        }
        if (!owner.CanAdmitResource(FrameWorkResource::Gpu, preparedNanoseconds + estimatedNanoseconds))
            continue;
        auto work = std::make_shared<Impl::StateCaptureWork>(device);
        work->capture = capture;
        work->emitter = found->second;
        work->fields.reserve(request.fields.size());
        work->bindings.groups.reserve(request.fields.size());
        const auto stride = static_cast<uint32_t>(work->emitter->runtime->StateStride() / sizeof(uint32_t));
        for (const auto &field : request.fields) {
            Impl::StateCaptureDispatch dispatch{{stride, field.wordOffset, field.wordCount, 0, request.firstRow,
                                                 request.rowCount, 0,
                                                 work->fields.empty() ? 0 : StateGatherProgram::SkipIdentities},
                                                {}};
            if (!dispatch.output.Prepare(host, {uint64_t(request.rowCount) * field.wordCount, field.scalarType}))
                break;
            work->fields.push_back(std::move(dispatch));
        }
        if (work->fields.size() != request.fields.size() ||
            !work->identities.Prepare(host, {identityWords, rhi::ComputeScalarType::UInt32}))
            continue;
        frame.Retain(work);
        frame.OnAccepted([work, &owner, estimatedNanoseconds](rhi::SubmissionTicket ticket) {
            work->Publish(ticket, owner, estimatedNanoseconds);
        });
        m_impl->preparedStateCaptures.push_back(std::move(work));
        preparedNanoseconds += estimatedNanoseconds;
    }
}

uint64_t ParticleGpuSystemManager::RequestDiagnostics(uint64_t graphInstanceId, uint32_t sampleFrames,
                                                      uint32_t stateSampleCount)
{
    if (!m_impl)
        return 0;
    const uint64_t requestId = m_impl->nextDiagnosticRequestId++;
    GpuParticleDiagnosticSnapshot snapshot;
    snapshot.requestId = requestId;
    snapshot.graphInstanceId = graphInstanceId;
    const bool hasEmitter =
        graphInstanceId != 0 &&
        std::any_of(m_impl->emitters.begin(), m_impl->emitters.end(), [graphInstanceId](const auto &entry) {
            return entry.second && entry.second->graphInstanceId == graphInstanceId;
        });
    if (sampleFrames == 0 || sampleFrames > 4096u) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "GPU particle diagnostic sample frames must be between 1 and 4096";
    } else if (stateSampleCount > 64u) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "GPU particle diagnostic state sample count must be between 0 and 64";
    } else if (m_impl->pendingDiagnostics.size() >= 8) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "Too many GPU particle diagnostic requests are pending";
    } else if (std::any_of(
                   m_impl->pendingDiagnostics.begin(), m_impl->pendingDiagnostics.end(),
                   [graphInstanceId](const auto &request) { return request.graphInstanceId == graphInstanceId; })) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "A GPU particle diagnostic request is already pending for this graph";
    } else if (!hasEmitter) {
        snapshot.status = GpuParticleDiagnosticStatus::Inactive;
        snapshot.error = "GPU particle graph is not resident";
    } else if (!m_impl->context || !m_impl->deletionQueue) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "GPU particle diagnostics are unavailable";
    } else if (stateSampleCount != 0 && !m_impl->stateGatherShader) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = "GPU particle state gathering is unavailable";
    } else if (stateSampleCount != 0 && !m_impl->TryPrepareStateGather() && !m_impl->stateGatherError.empty()) {
        snapshot.status = GpuParticleDiagnosticStatus::Failed;
        snapshot.error = m_impl->stateGatherError;
    } else {
        snapshot.status = GpuParticleDiagnosticStatus::Pending;
        m_impl->pendingDiagnostics.push_back({requestId, graphInstanceId, sampleFrames, stateSampleCount, true});
    }
    std::scoped_lock lock(m_impl->diagnosticState->mutex);
    if (m_impl->diagnosticState->snapshots.size() >= 128) {
        auto oldest = m_impl->diagnosticState->snapshots.end();
        for (auto it = m_impl->diagnosticState->snapshots.begin(); it != m_impl->diagnosticState->snapshots.end();
             ++it) {
            if (it->second.status == GpuParticleDiagnosticStatus::Pending)
                continue;
            if (oldest == m_impl->diagnosticState->snapshots.end() || it->first < oldest->first)
                oldest = it;
        }
        if (oldest != m_impl->diagnosticState->snapshots.end())
            m_impl->diagnosticState->snapshots.erase(oldest);
    }
    m_impl->diagnosticState->snapshots[requestId] = std::move(snapshot);
    return requestId;
}

GpuParticleDiagnosticSnapshot ParticleGpuSystemManager::QueryDiagnostics(uint64_t requestId) const
{
    if (!m_impl || requestId == 0)
        return {};
    std::scoped_lock lock(m_impl->diagnosticState->mutex);
    const auto found = m_impl->diagnosticState->snapshots.find(requestId);
    return found != m_impl->diagnosticState->snapshots.end() ? found->second : GpuParticleDiagnosticSnapshot{};
}

} // namespace infernux::particle
