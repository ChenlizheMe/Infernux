/**
 * @file InfernuxMaterialPreviews.cpp
 * @brief Preview worker job queue, FrameWorkOwner integration, and material preview pipeline.
 */

#include "InfernuxPreviewInternal.h"

#include <chrono>
#include <function/renderer/gui/InxResourcePreviewer.h>
#include <function/renderer/gui/PreviewImage.h>
#include <function/renderer/vk/VulkanBackendContext.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxFileLoader/InxTextureLoader.hpp>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxTexture/TextureDecoder.h>
#include <platform/filesystem/IoAffinity.h>
#include <stdexcept>
#include <utility>

namespace infernux
{
using namespace preview_detail;

void Infernux::DrainPreviewJobs()
{
    JobHandle dispatcher;
    std::deque<PendingPreviewJob> unaccepted;
    {
        std::lock_guard<std::mutex> lock(m_previewJobMutex);
        m_acceptPreviewJobs = false;
        m_previewJobs.swap(unaccepted);
        dispatcher = m_previewDispatcherJob;
    }

    // Drop unaccepted input references outside the queue lock. Only the one
    // accepted callback must finish while the engine's services are still live.
    unaccepted = {};

    if (dispatcher.IsValid() && JobSystem::IsAvailable())
        JobSystem::Get().WaitPassive(dispatcher);
    ObservePreviewJob();

    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    m_texturePreviewCompletedQueue.clear();
    m_materialPreviewRequestQueue.clear();
    m_meshPreviewRequestQueue.clear();
    m_materialPreviewStates.clear();
    m_texturePreviewStates.clear();
    m_meshPreviewStates.clear();
    m_cubePreviewCandidate.reset();
    m_timelineCubeDirty = false;
    m_hasPendingPreviewUploads.store(false, std::memory_order_release);
    m_hasPreviewPumpWork.store(false, std::memory_order_release);
}

void Infernux::EnqueuePreviewTask(std::function<void()> fn, std::optional<std::weak_ptr<const void>> owner)
{
    if (!fn)
        throw std::invalid_argument("preview job requires a callable");
    EnqueuePreviewTask([task = std::move(fn)](auto) { task(); }, 0, std::move(owner));
}

void Infernux::EnqueuePreviewTask(std::function<void(std::shared_ptr<FrameCpuStorageClaim>)> fn, uint64_t storageBytes,
                                  std::optional<std::weak_ptr<const void>> owner)
{
    if (!JobSystem::IsAvailable())
        throw std::logic_error("preview jobs require an initialized JobSystem");

    {
        std::lock_guard<std::mutex> lock(m_previewJobMutex);
        if (!m_acceptPreviewJobs)
            throw std::runtime_error("preview jobs are no longer accepted during engine shutdown");
        m_previewJobs.push_back({std::move(fn), std::move(owner), storageBytes});
    }
    // Enqueue can also run on a worker. The owner wakes this source at the
    // next host boundary; workers never touch the frame coordinator.
}

void Infernux::ObservePreviewJob()
{
    if (!m_previewDispatcherJob.IsValid() || !m_previewDispatcherJob.IsComplete())
        return;
    m_frameWork.ObserveResource(FrameWorkResource::Io, m_previewExecutionNanoseconds, m_previewJobFrame,
                                m_previewJobGrant);
    m_previewDispatcherJob = {};
    m_previewJobFrame = m_previewJobGrant = 0;
}

std::deque<Infernux::PendingPreviewJob>::iterator Infernux::FindReadyPreviewJob()
{
    m_previewJobs.erase(
        std::remove_if(m_previewJobs.begin(), m_previewJobs.end(), [](const auto &job) { return job.IsRetired(); }),
        m_previewJobs.end());
    return std::find_if(m_previewJobs.begin(), m_previewJobs.end(), [this](const auto &job) {
        // A permanently oversized request runs only to report its capacity error.
        return !job.storageBytes || job.storageBytes > m_frameWork.CpuStorageLimit() ||
               m_frameWork.CanReserveCpuStorage(job.storageBytes);
    });
}

FrameWorkSource Infernux::GetPreviewIoWorkSource()
{
    FrameWorkSource source;
    source.interactive = true;
    source.observe = [this] { ObservePreviewJob(); };
    source.refresh = source.observe;
    source.describe = [this] {
        FrameWorkFacts facts;
        std::lock_guard<std::mutex> lock(m_previewJobMutex);
        const bool canStart = m_acceptPreviewJobs && !m_previewDispatcherJob.IsValid() &&
                              m_frameWork.CanAdmitResource(FrameWorkResource::Io, 0) &&
                              FindReadyPreviewJob() != m_previewJobs.end();
        facts.pending = !m_previewJobs.empty() || m_previewDispatcherJob.IsValid();
        facts.workerBusy = m_previewDispatcherJob.IsValid() && !m_previewDispatcherJob.IsComplete();
        facts.observe = facts.pending;
        facts.host.ready = canStart;
        facts.ioReady = facts.host.ready;
        return facts;
    };
    source.advance = [this](bool, uint64_t) {
        if (m_previewDispatcherJob.IsValid() || !m_frameWork.CanAdmitResource(FrameWorkResource::Io, 0))
            return false;
        PendingPreviewJob task;
        std::shared_ptr<FrameCpuStorageClaim> storage;
        {
            std::lock_guard<std::mutex> lock(m_previewJobMutex);
            const auto ready = FindReadyPreviewJob();
            if (!m_acceptPreviewJobs || ready == m_previewJobs.end())
                return false;
            if (ready->storageBytes && ready->storageBytes <= m_frameWork.CpuStorageLimit()) {
                storage = m_frameWork.TryReserveCpuStorage(ready->storageBytes);
                if (!storage)
                    return false;
            }
            task = std::move(*ready);
            m_previewJobs.erase(ready);
        }
        m_previewExecutionNanoseconds = 0;
        m_previewDispatcherJob = JobSystem::Get().Schedule(
            [this, run = std::move(task.run), storage = std::move(storage)]() mutable {
                const auto started = std::chrono::steady_clock::now();
                try {
                    run(std::move(storage));
                } catch (const std::exception &error) {
                    INXLOG_ERROR("Preview worker job failed: ", error.what());
                } catch (...) {
                    INXLOG_ERROR("Preview worker job failed with an unknown exception");
                }
                m_previewExecutionNanoseconds = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started)
                        .count());
            },
            JobDomain::IO, JobPriority::Low, detail::IoJobAffinity);
        m_previewJobFrame = m_frameWork.Opportunity();
        m_previewJobGrant = m_frameWork.RecordAcceptedResource(FrameWorkResource::Io, 0);
        return true;
    };
    return source;
}

std::string Infernux::BuildPreviewTextureName(const std::string &resourceKey)
{
    const auto hv = std::hash<std::string>{}(resourceKey);
    return std::string("__cpp_preview_mat__") + std::to_string(static_cast<unsigned long long>(hv));
}

std::string Infernux::BuildTexturePreviewTextureName(const std::string &resourceKey)
{
    const auto hv = std::hash<std::string>{}(resourceKey);
    return std::string("__cpp_preview_tex__") + std::to_string(static_cast<unsigned long long>(hv));
}

std::string Infernux::BuildMeshPreviewTextureName(const std::string &resourceKey)
{
    const auto hv = std::hash<std::string>{}(resourceKey);
    return std::string("__cpp_preview_mesh__") + std::to_string(static_cast<unsigned long long>(hv));
}

uint64_t Infernux::QueryOrScheduleMaterialPreview(const std::string &resourceKey, const std::string &matFilePath,
                                                  const std::string &materialJson, uint64_t fileMtimeHint,
                                                  bool authoring)
{
    if (resourceKey.empty())
        return 0;

    const std::string key = CanonicalizePreviewKey(resourceKey);
    const uint64_t revision = materialJson.empty() ? GetPreviewDependencyRevision(matFilePath) : 0;
    std::lock_guard lock(m_previewResultMutex);
    auto &state = m_materialPreviewStates[key];
    if (state.textureName.empty())
        state.textureName = BuildPreviewTextureName(key);

    const auto textureId = LiveImGuiTextureId(m_renderer.get(), state.textureName);
    // A live editor document owns the shared image until its save hands it back to Project.
    if ((!authoring && state.authoring) || (matFilePath.empty() && materialJson.empty()))
        return textureId;
    state.authoring |= authoring;

    const bool hadLiveMaterial = state.latestLiveMaterial != nullptr;
    state.latestLiveMaterial.reset();
    state.latestLiveMaterialSource.reset();
    state.latestLiveMaterialVersion = 0;

    const bool fileChanged = state.latestMatFilePath != matFilePath &&
                             CanonicalizePreviewKey(state.latestMatFilePath) != CanonicalizePreviewKey(matFilePath);
    const bool documentChanged = hadLiveMaterial || state.latestMaterialJson != materialJson;
    if (fileChanged || documentChanged ||
        (state.submittedInputs && !MaterialPreviewInputsCurrent(*state.submittedInputs)) ||
        (materialJson.empty() &&
         (revision != state.lastDependencyRevision || (fileMtimeHint && fileMtimeHint != state.lastFileMtime))))
        BumpMaterialPreviewGeneration(state);

    if (fileChanged)
        state.latestMatFilePath = matFilePath;
    if (documentChanged)
        state.latestMaterialJson = materialJson;
    if (fileChanged || fileMtimeHint)
        state.lastFileMtime = fileMtimeHint;
    state.lastDependencyRevision = revision;
    if (!textureId && state.readyGeneration == state.generation)
        state.readyGeneration = 0;
    ScheduleDirtyMaterialPreview(key, state);
    return textureId;
}

uint64_t Infernux::QueryOrScheduleLiveMaterialPreview(const std::string &resourceKey, const std::string &matFilePath,
                                                      const std::shared_ptr<InxMaterial> &liveMaterial, bool authoring)
{
    if (resourceKey.empty() || !liveMaterial)
        return 0;

    const std::string key = CanonicalizePreviewKey(resourceKey);
    auto *database = GetAssetDatabase();
    std::lock_guard lock(m_previewResultMutex);
    auto &state = m_materialPreviewStates[key];
    if (state.textureName.empty())
        state.textureName = BuildPreviewTextureName(key);

    const auto textureId = LiveImGuiTextureId(m_renderer.get(), state.textureName);
    if (!authoring && state.authoring)
        return textureId;
    state.authoring |= authoring;

    const uint64_t liveVer = liveMaterial->GetVersion();
    const bool fileChanged = state.latestMatFilePath != matFilePath &&
                             CanonicalizePreviewKey(state.latestMatFilePath) != CanonicalizePreviewKey(matFilePath);
    const bool materialChanged = !state.latestMaterialJson.empty() || state.latestLiveMaterial == nullptr ||
                                 state.latestLiveMaterialSource.lock() != liveMaterial ||
                                 state.latestLiveMaterialVersion != liveVer;
    if (fileChanged || materialChanged ||
        (state.submittedInputs && !MaterialPreviewInputsCurrent(*state.submittedInputs))) {
        BumpMaterialPreviewGeneration(state);
        state.latestLiveMaterial = MaterialPreviewer::ClonePreviewMaterial(liveMaterial, database);
        state.latestLiveMaterialSource = liveMaterial;
        state.latestLiveMaterialVersion = liveVer;
        state.latestMaterialJson.clear();
    }
    if (fileChanged)
        state.latestMatFilePath = matFilePath;
    state.lastDependencyRevision = 0;
    if (!textureId && state.readyGeneration == state.generation)
        state.readyGeneration = 0;
    ScheduleDirtyMaterialPreview(key, state);
    return textureId;
}

void Infernux::BumpMaterialPreviewGeneration(MaterialPreviewState &state)
{
    ++state.generation;
    state.submittedInputs.reset();
    if (state.upload.version) {
        m_renderer->SupersedePendingImGuiTextureUploads(state.textureName);
        state.upload = {};
    }
}

bool Infernux::RefreshMaterialPreviewDependency(MaterialPreviewState &state)
{
    const auto revision = (state.latestMaterialJson.empty() && !state.latestLiveMaterial)
                              ? GetPreviewDependencyRevision(state.latestMatFilePath)
                              : 0;
    if (revision == state.lastDependencyRevision &&
        (!state.submittedInputs || MaterialPreviewInputsCurrent(*state.submittedInputs)))
        return false;
    state.lastDependencyRevision = revision;
    BumpMaterialPreviewGeneration(state);
    return true;
}

void Infernux::ScheduleDirtyMaterialPreview(const std::string &key, MaterialPreviewState &state)
{
    if (state.pendingGeneration || state.renderGeneration == state.generation ||
        state.upload.generation == state.generation || state.readyGeneration >= state.generation ||
        state.failedGeneration == state.generation ||
        (state.latestMatFilePath.empty() && state.latestMaterialJson.empty() && !state.latestLiveMaterial))
        return;
    MaterialPreviewRequest req;
    req.resourceKey = key;
    req.matFilePath = state.latestMatFilePath;
    req.generation = state.generation;
    req.materialJson = state.latestMaterialJson;
    req.sourceLiveMaterial = state.latestLiveMaterial;
    m_materialPreviewRequestQueue.push_back(std::move(req));
    state.pendingGeneration = state.generation;
    m_hasPreviewPumpWork.store(true, std::memory_order_release);
    if (m_renderer)
        m_renderer->RequestFullSpeedFrame();
}

Infernux::PreviewStep Infernux::DescribeMaterialPreviewRequest(const MaterialPreviewRequest &request) const
{
    const auto state = m_materialPreviewStates.find(request.resourceKey);
    if (state == m_materialPreviewStates.end() || state->second.pendingGeneration != request.generation ||
        state->second.generation != request.generation ||
        (request.materialJson.empty() && !request.sourceLiveMaterial &&
         GetPreviewDependencyRevision(request.matFilePath) != state->second.lastDependencyRevision))
        return PreviewStep::Host;
    if (!IsMaterialPreviewSourceCurrent(request))
        return PreviewStep::Host;
    if (request.material) {
        if (!request.raster || request.raster->complete.load(std::memory_order_acquire))
            return PreviewStep::Gpu;
        return !request.raster->storage && (kMaterialPreviewRasterBytes > m_frameWork.CpuStorageLimit() ||
                                            m_frameWork.CanReserveCpuStorage(kMaterialPreviewRasterBytes))
                   ? PreviewStep::Host
                   : PreviewStep::Wait;
    }
    return request.loadTicket && !request.loadTicket->IsComplete() ? PreviewStep::Wait : PreviewStep::Host;
}

bool Infernux::IsMaterialPreviewSourceCurrent(const MaterialPreviewRequest &request) const
{
    const auto &registry = AssetRegistry::Instance();
    if (request.loadTicket)
        return registry.IsAssetLoadContentCurrent(request.loadTicket);
    if (!request.assetGuid.empty() &&
        registry.GetAssetContentGeneration(request.assetGuid) != request.assetContentGeneration)
        return false;
    if (!request.material)
        return true;
    return request.material->GetVersion() == request.materialVersion &&
           MaterialPreviewInputsCurrent(request.inputRevisions);
}

bool Infernux::PrepareMaterialPreview(MaterialPreviewRequest &request, bool &progressed)
{
    auto *database = GetAssetDatabase();
    request.raster.reset();
    if (request.sourceLiveMaterial) {
        request.material = MaterialPreviewer::ClonePreviewMaterial(request.sourceLiveMaterial, database);
    } else if (!request.materialJson.empty()) {
        request.material = MaterialPreviewer::BuildPreviewMaterialFromJson(request.materialJson, database);
    } else {
        std::string modelPath;
        int slot = 0;
        const bool embedded = ParseModelEmbeddedMaterialSlot(request.matFilePath, modelPath, slot);
        const std::string guid =
            database ? database->GetGuidFromCatalogPath(embedded ? modelPath : request.matFilePath) : std::string{};
        request.material.reset();
        if (guid.empty()) {
            // The source may have been removed while its thumbnail waited for a host turn.
            request.loadTicket.reset();
            return true;
        }

        const auto type = embedded ? ResourceType::Mesh : ResourceType::Material;
        if (!RequirePreviewAsset(request.loadTicket, guid, type, progressed))
            return false;

        auto &registry = AssetRegistry::Instance();
        if (embedded) {
            if (auto mesh = registry.GetAsset<InxMesh>(guid))
                request.material = mesh->CreateMaterialCopy(static_cast<uint32_t>(slot));
        } else if (auto material = registry.GetAsset<InxMaterial>(guid)) {
            request.material = MaterialPreviewer::ClonePreviewMaterial(material, database);
        }
        // Keeping the ticket here can pin geometry while a cold texture needs space.
        request.assetGuid = guid;
        request.assetContentGeneration = registry.GetAssetContentGeneration(guid);
        request.loadTicket.reset();
    }

    if (!request.material)
        return true;
    request.materialVersion = request.material->GetVersion();
    request.inputRevisions.clear();
    const auto captureRevision = [&](const std::string &guid) {
        if (!guid.empty())
            request.inputRevisions.emplace_back(guid, AssetDependencyGraph::Instance().GetContentRevision(guid));
    };
    const auto captureShader = [&](const ShaderAssetReference &shader, const char *stage) {
        if (!shader.guid.empty())
            captureRevision(shader.guid);
        else if (database && shader.pathHint.empty() && !shader.shaderId.empty())
            captureRevision(database->GetGuidFromCatalogPath(database->FindShaderPathById(shader.shaderId, stage)));
    };
    captureRevision(request.assetGuid);
    captureShader(request.material->GetVertShaderReference(), "vertex");
    captureShader(request.material->GetFragShaderReference(), "fragment");
    for (const auto &[name, property] : request.material->GetAllProperties()) {
        if (property.type == MaterialPropertyType::Texture2D)
            if (const auto *guid = std::get_if<std::string>(&property.value))
                captureRevision(*guid);
    }
    if (!m_renderer->CanPreviewMaterialOnMesh(request.material))
        request.raster = std::make_shared<MaterialPreviewRaster>();
    return true;
}

int Infernux::AdvanceMaterialPreview(bool gpu, int uploadBudget, bool &progressed)
{
    int consumed = 0;
    if (!gpu) {
        std::lock_guard lock(m_previewResultMutex);
        for (auto &[key, state] : m_materialPreviewStates) {
            if (consumed >= uploadBudget)
                break;
            if (!state.renderTicket || !state.renderTicket->IsComplete())
                continue;

            const auto generation = std::exchange(state.renderGeneration, 0);
            auto image = std::move(state.renderTicket);
            RefreshMaterialPreviewDependency(state);
            progressed = true;
            // Publish the completed frame with the new readyGeneration before
            // rescheduling a newer generation; otherwise continuous 60Hz slider
            // drags starve the ImGui preview sphere for the entire drag gesture.
            if (generation > state.readyGeneration) {
                try {
                    const auto textureId = m_renderer->PublishPreviewImageForImGui(state.textureName, image);
                    if (textureId) {
                        state.readyGeneration = generation;
                        state.readyPixels.reset();
                        ++consumed;
                        if (state.generation != generation)
                            ScheduleDirtyMaterialPreview(key, state);
                        continue;
                    }
                } catch (const std::exception &error) {
                    INXLOG_ERROR("Failed to publish GPU material preview: ", error.what());
                }
                state.failedGeneration = generation;
            }
            if (state.generation != generation) {
                ScheduleDirtyMaterialPreview(key, state);
            }
        }
        if (consumed >= uploadBudget)
            return consumed;
    }

    MaterialPreviewRequest request;
    {
        std::lock_guard lock(m_previewResultMutex);
        const auto step = gpu ? PreviewStep::Gpu : PreviewStep::Host;
        const auto next = std::find_if(
            m_materialPreviewRequestQueue.begin(), m_materialPreviewRequestQueue.end(),
            [this, step](const auto &candidate) { return DescribeMaterialPreviewRequest(candidate) == step; });
        if (next == m_materialPreviewRequestQueue.end())
            return consumed;

        request = std::move(*next);
        m_materialPreviewRequestQueue.erase(next);
        const auto found = m_materialPreviewStates.find(request.resourceKey);
        if (found == m_materialPreviewStates.end() || found->second.pendingGeneration != request.generation) {
            progressed = true;
            return consumed;
        }

        auto &state = found->second;
        if (RefreshMaterialPreviewDependency(state) || request.generation != state.generation) {
            request = {request.resourceKey, state.latestMatFilePath, state.generation, state.latestMaterialJson};
            request.sourceLiveMaterial = state.latestLiveMaterial;
            state.pendingGeneration = request.generation;
            progressed = true;
        }
    }

    const auto defer = [&] {
        std::lock_guard lock(m_previewResultMutex);
        const auto state = m_materialPreviewStates.find(request.resourceKey);
        if (state != m_materialPreviewStates.end() && state->second.pendingGeneration == request.generation) {
            m_materialPreviewRequestQueue.push_back(std::move(request));
            m_hasPreviewPumpWork.store(true, std::memory_order_release);
        }
    };
    const auto finish = [&](std::shared_ptr<PreviewImage> image) {
        std::lock_guard lock(m_previewResultMutex);
        const auto state = m_materialPreviewStates.find(request.resourceKey);
        if (state == m_materialPreviewStates.end() || state->second.pendingGeneration != request.generation)
            return;
        auto &current = state->second;
        current.pendingGeneration = 0;
        if (image) {
            current.renderGeneration = request.generation;
            current.renderTicket = std::move(image);
            if (current.generation == request.generation)
                current.submittedInputs =
                    std::make_shared<const decltype(request.inputRevisions)>(std::move(request.inputRevisions));
            m_hasPreviewPumpWork.store(true, std::memory_order_release);
        } else {
            current.failedGeneration = request.generation;
        }
        ScheduleDirtyMaterialPreview(state->first, current);
        progressed = true;
    };

    try {
        if (!gpu) {
            if (!request.material || !IsMaterialPreviewSourceCurrent(request)) {
                const bool prepared = PrepareMaterialPreview(request, progressed);
                if (prepared && !request.material) {
                    finish(nullptr);
                    return consumed;
                }
                progressed |= prepared;
            } else if (const auto &raster = request.raster; raster && !raster->storage) {
                if (kMaterialPreviewRasterBytes > m_frameWork.CpuStorageLimit())
                    throw std::length_error("Material preview raster exceeds host CPU storage capacity");
                raster->storage = m_frameWork.TryReserveCpuStorage(kMaterialPreviewRasterBytes);
                if (raster->storage) {
                    // The ordinary clone receives shader updates on the host.
                    // A private copy has no live shader registrations or GPU bindings.
                    auto frozen = std::make_shared<InxMaterial>(*request.material);
                    for (const auto &binding : request.material->GetBuffers())
                        frozen->SetBuffer(binding.first, nullptr);
                    EnqueuePreviewTask(
                        [weak = std::weak_ptr(raster), material = std::shared_ptr<const InxMaterial>(std::move(frozen)),
                         database = GetAssetDatabase()] {
                            if (const auto work = weak.lock()) {
                                try {
                                    InxTextureData image;
                                    image.width = image.height = kMaterialPreviewSize;
                                    MaterialPreviewer::RenderCpuPreview(*material, kMaterialPreviewSize, image.pixels,
                                                                        database);
                                    if (image.IsValid()) {
                                        work->pixels = TextureDecoder::TakePreview(std::move(image), false);
                                        work->summary = SummarizePreviewPixels(*work->pixels);
                                    }
                                } catch (...) {
                                    work->failure = std::current_exception();
                                }
                                work->complete.store(true, std::memory_order_release);
                            }
                        },
                        std::weak_ptr<const void>(raster));
                    progressed = true;
                }
            }
            defer();
            return consumed;
        }

        if (!request.material) {
            defer();
            return consumed;
        }
        if (m_renderer->CanPreviewMaterialOnMesh(request.material) == static_cast<bool>(request.raster)) {
            request.material.reset();
            request.raster.reset();
            defer();
            progressed = true;
            return consumed;
        }
        if (!request.raster) {
            auto image = m_renderer->BeginMaterialPreviewGPU(request.material, kMaterialPreviewSize, progressed);
            if (!image)
                defer();
            else {
                finish(std::move(image));
                ++consumed;
            }
            return consumed;
        }

        auto &raster = *request.raster;
        if (raster.failure)
            std::rethrow_exception(raster.failure);
        if (!raster.pixels) {
            finish(nullptr);
            return consumed;
        }
        const auto &summary = raster.summary;
        std::lock_guard lock(m_previewResultMutex);
        const auto found = m_materialPreviewStates.find(request.resourceKey);
        if (found == m_materialPreviewStates.end() || found->second.pendingGeneration != request.generation)
            return consumed;
        auto &state = found->second;
        RefreshMaterialPreviewDependency(state);
        if (state.generation != request.generation) {
            state.pendingGeneration = 0;
            ScheduleDirtyMaterialPreview(found->first, state);
            progressed = true;
            return consumed;
        }
        auto inputs = std::make_shared<const decltype(request.inputRevisions)>(std::move(request.inputRevisions));
        const auto canPublish = [this, key = request.resourceKey, generation = request.generation, inputs] {
            std::lock_guard stateLock(m_previewResultMutex);
            const auto current = m_materialPreviewStates.find(key);
            return current != m_materialPreviewStates.end() && current->second.generation == generation &&
                   MaterialPreviewInputsCurrent(*inputs);
        };
        const auto uploadVersion =
            m_renderer->SubmitTextureForImGui(state.textureName, std::move(raster.pixels), rhi::FilterMode::Linear,
                                              false, canPublish, std::move(raster.storage));
        state.pendingGeneration = 0;
        if (!uploadVersion) {
            state.failedGeneration = request.generation;
            progressed = true;
            return consumed;
        }
        state.submittedInputs = std::move(inputs);
        state.upload = {uploadVersion, request.generation, kMaterialPreviewSize, kMaterialPreviewSize, summary};
        m_hasPendingPreviewUploads.store(true, std::memory_order_release);
        m_hasPreviewPumpWork.store(true, std::memory_order_release);
        progressed = true;
        ++consumed;
    } catch (const ShaderProgramSelectionError &) {
        // A thumbnail must not add a permanent second Console row for a
        // rejected author selection. Material/source owners track its repair.
        finish(nullptr);
    } catch (const std::exception &error) {
        INXLOG_ERROR("Material preview rejected for '", request.resourceKey, "': ", error.what());
        finish(nullptr);
    }
    return consumed;
}

bool Infernux::CommitPublishedPreviewTextures()
{
    if (!m_hasPendingPreviewUploads.exchange(false, std::memory_order_acq_rel))
        return false;

    bool progressed = false;
    bool hasUnpublishedUploads = false;
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    const auto commitUpload = [this, &progressed, &hasUnpublishedUploads](auto &state) {
        const auto &upload = state.upload;
        if (!upload.version)
            return false;
        const auto published = m_renderer->GetImGuiTextureVersion(state.textureName);
        if (published == upload.version) {
            state.readyGeneration = upload.generation;
            state.readyPixels = upload.summary;
        } else if (m_renderer->GetFailedImGuiTextureVersion(state.textureName) >= upload.version) {
            state.failedGeneration = upload.generation;
        } else if (published < upload.version) {
            hasUnpublishedUploads = true;
            return false;
        }
        state.upload = {};
        progressed = true;
        return true;
    };
    for (auto &[key, state] : m_materialPreviewStates) {
        if (state.upload.version && RefreshMaterialPreviewDependency(state)) {
            ScheduleDirtyMaterialPreview(key, state);
            progressed = true;
        } else if (commitUpload(state)) {
            ScheduleDirtyMaterialPreview(key, state);
        }
    }
    for (auto &[key, state] : m_texturePreviewStates) {
        (void)key;
        commitUpload(state);
    }
    if (hasUnpublishedUploads) {
        m_hasPendingPreviewUploads.store(true, std::memory_order_release);
        m_hasPreviewPumpWork.store(true, std::memory_order_release);
    }
    return progressed;
}

void Infernux::PumpPreviewTasks()
{
    if (!m_renderer)
        return;
    if (!m_previewWorkSource) {
        FrameWorkSource source;
        source.interactive = true;
        source.observe = [this] {
            ObserveSubmittedPreviews();
            PollGpuCompletions();
        };
        source.refresh = source.observe;
        source.describe = [this] { return DescribePreviewWork(); };
        source.advance = [this](bool gpu, uint64_t lane) { return AdvancePreviewTasks(gpu, lane); };
        m_previewWorkSource = m_frameWork.AddSource(std::move(source));
    }
    m_frameWork.Wake(m_previewWorkSource);
}

FrameWorkFacts Infernux::DescribePreviewWork()
{
    FrameWorkFacts facts;
    facts.gpuBusy = m_renderer->HasPendingBackgroundGpuWork();
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    const auto completed = [](const auto &entry) {
        return entry.second.renderTicket && entry.second.renderTicket->IsComplete();
    };
    const auto readiness = [](const auto &queue, const auto &describe) {
        bool host = false;
        bool gpu = false;
        for (const auto &request : queue) {
            const auto step = describe(request);
            host |= step == PreviewStep::Host;
            gpu |= step == PreviewStep::Gpu;
            if (host && gpu)
                break;
        }
        return std::pair{host, gpu};
    };
    const auto [materialPrepareReady, materialGpuReady] = readiness(
        m_materialPreviewRequestQueue, [this](const auto &request) { return DescribeMaterialPreviewRequest(request); });
    const auto [meshPrepareReady, meshGpuReady] = readiness(
        m_meshPreviewRequestQueue, [this](const auto &request) { return DescribeMeshPreviewRequest(request); });
    const bool materialHostReady =
        materialPrepareReady || std::any_of(m_materialPreviewStates.begin(), m_materialPreviewStates.end(), completed);
    const bool meshHostReady =
        meshPrepareReady || std::any_of(m_meshPreviewStates.begin(), m_meshPreviewStates.end(), completed);
    const bool hostReady[] = {
        std::any_of(m_texturePreviewStates.begin(), m_texturePreviewStates.end(),
                    [](const auto &entry) { return entry.second.importedGpuPending; }),
        materialHostReady,
        false,
        meshHostReady,
        false,
    };
    for (uint64_t offset = 0; offset < std::size(hostReady); ++offset) {
        const auto lane = (m_nextPreviewHostLane + offset) % std::size(hostReady);
        if (hostReady[lane]) {
            facts.host = {lane, 0, true, false};
            break;
        }
    }
    const bool materialRenderPending = std::any_of(m_materialPreviewStates.begin(), m_materialPreviewStates.end(),
                                                   [](const auto &entry) { return bool(entry.second.renderTicket); });
    const bool ready[] = {
        false,
        !materialRenderPending && materialGpuReady,
        !m_texturePreviewCompletedQueue.empty(),
        meshGpuReady,
        m_timelineCubeDirty,
    };
    for (uint64_t offset = 0; offset < std::size(ready); ++offset) {
        const auto lane = (m_nextPreviewLane + offset) % std::size(ready);
        if (ready[lane]) {
            facts.gpu = {lane, 0, true, false};
            break;
        }
    }
    const auto waiting = [](const auto &entry) { return entry.second.HasPendingWork(); };
    facts.pending = facts.host.ready || facts.gpu.ready ||
                    std::any_of(m_texturePreviewStates.begin(), m_texturePreviewStates.end(), waiting) ||
                    std::any_of(m_materialPreviewStates.begin(), m_materialPreviewStates.end(),
                                [](const auto &entry) { return entry.second.HasPendingWork(); }) ||
                    std::any_of(m_meshPreviewStates.begin(), m_meshPreviewStates.end(), [](const auto &entry) {
                        return entry.second.pendingGeneration || entry.second.renderTicket;
                    });
    facts.observe = facts.pending || facts.gpuBusy || m_hasPendingPreviewUploads.load(std::memory_order_acquire);
    return facts;
}

bool Infernux::AdvancePreviewTasks(bool gpu, uint64_t lane)
{
    if (gpu)
        m_nextPreviewLane = (lane + 1) % 5;
    else
        m_nextPreviewHostLane = (lane + 1) % 5;
    bool progressed = false;

    // Registered project textures never enter the CPU thumbnail pipeline.
    // A pump-disabled query records only its GUID; the first normal preview
    // pump resolves the immutable runtime GPU publication and exposes that
    // same view to ImGui.
    struct ImportedPreviewPublication
    {
        std::string key;
        std::string textureName;
        std::string guid;
    };
    std::vector<ImportedPreviewPublication> importedPublications;
    // Resolving a preview prepares CPU data or binds a completed GPU view.
    // The renderer's texture source owns the actual GPU upload separately.
    if (!gpu && lane == 0) {
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        for (const auto &[key, state] : m_texturePreviewStates) {
            if (state.importedGpuPending && !state.importedTextureGuid.empty())
                importedPublications.push_back({key, state.textureName, state.importedTextureGuid});
        }
    }
    std::sort(importedPublications.begin(), importedPublications.end(),
              [](const auto &left, const auto &right) { return left.key < right.key; });
    const auto nextImported = std::find_if(importedPublications.begin(), importedPublications.end(),
                                           [this](const auto &item) { return item.key > m_lastImportedPreviewKey; });
    if (nextImported != importedPublications.end())
        std::rotate(importedPublications.begin(), nextImported, importedPublications.end());
    for (const auto &publication : importedPublications) {
        m_lastImportedPreviewKey = publication.key;
        auto &registry = AssetRegistry::Instance();
        const auto content = registry.GetAssetContentGeneration(publication.guid);
        bool pending = false;
        const uint64_t textureId =
            m_renderer->QueryImportedTextureForImGui(publication.textureName, publication.guid, progressed, pending);
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        const auto stateIt = m_texturePreviewStates.find(publication.key);
        if (stateIt == m_texturePreviewStates.end() || stateIt->second.importedTextureGuid != publication.guid)
            break;
        if (pending) {
            m_hasPreviewPumpWork.store(true, std::memory_order_release);
            m_renderer->RequestFullSpeedFrame();
            break;
        }
        if (textureId == 0) {
            stateIt->second.failedGeneration = stateIt->second.generation;
            stateIt->second.importedGpuPending = false;
            stateIt->second.importedContentGeneration = content;
            stateIt->second.importedRuntimeVersion = registry.GetAssetVersion(publication.guid);
            progressed = true;
            break;
        }
        stateIt->second.readyGeneration = stateIt->second.generation;
        stateIt->second.readyPixels.reset();
        stateIt->second.importedGpuPending = false;
        stateIt->second.importedContentGeneration = content;
        stateIt->second.importedRuntimeVersion = registry.GetAssetVersion(publication.guid);
        progressed = true;
        break;
    }

    int uploadBudget = 1; // One advance selected by the common frame owner.

    if (lane == 1)
        uploadBudget -= AdvanceMaterialPreview(gpu, uploadBudget, progressed);

    // ── Process completed texture uploads ────────────────────────
    if (lane == 2) {
        std::lock_guard lock(m_previewResultMutex);
        while (!m_texturePreviewCompletedQueue.empty() && uploadBudget > 0) {
            TexturePreviewCompleted completed = std::move(m_texturePreviewCompletedQueue.front());
            m_texturePreviewCompletedQueue.pop_front();
            progressed = true; // Consume this distinct completion, including a retired generation.

            const auto found = m_texturePreviewStates.find(completed.resourceKey);
            if (found == m_texturePreviewStates.end() || found->second.decodeGeneration != completed.generation)
                continue;
            auto &state = found->second;
            state.decodeGeneration = 0;
            state.fileRequest.reset();
            if (state.generation != completed.generation)
                continue;

            if (!completed.pixels) {
                state.failedGeneration = completed.generation;
                continue;
            }

            const auto canPublish = [this, key = completed.resourceKey, generation = completed.generation] {
                std::lock_guard stateLock(m_previewResultMutex);
                const auto current = m_texturePreviewStates.find(key);
                return current != m_texturePreviewStates.end() && current->second.generation == generation;
            };
            try {
                const auto &mip = completed.pixels->mipLevels.front();
                const auto width = static_cast<int>(mip.width);
                const auto height = static_cast<int>(mip.height);
                const auto version =
                    completed.displayEncoding
                        ? m_renderer->SubmitDocumentTextureForImGui(state.textureName, std::move(completed.pixels),
                                                                    canPublish, std::move(completed.storage))
                        : m_renderer->SubmitTextureForImGui(state.textureName, std::move(completed.pixels),
                                                            completed.nearest ? rhi::FilterMode::Nearest
                                                                              : rhi::FilterMode::Linear,
                                                            false, canPublish, std::move(completed.storage));
                if (!version) {
                    state.failedGeneration = completed.generation;
                    continue;
                }
                state.upload = {version, completed.generation, width, height, completed.summary};
                m_hasPendingPreviewUploads.store(true, std::memory_order_release);
                m_hasPreviewPumpWork.store(true, std::memory_order_release);
                --uploadBudget;
            } catch (const std::exception &error) {
                INXLOG_ERROR("Failed to submit image preview texture: ", error.what());
                state.failedGeneration = completed.generation;
            }
        }

        if (!m_texturePreviewCompletedQueue.empty())
            m_hasPreviewPumpWork.store(true, std::memory_order_release);
    }

    // ── Mesh preview render + direct GPU publication ─────────────────
    if (lane == 3) {
        constexpr int kMeshPreviewSize = 256;
        if (!gpu) {
            std::lock_guard<std::mutex> lock(m_previewResultMutex);
            for (auto &[key, state] : m_meshPreviewStates) {
                if (uploadBudget <= 0)
                    break;
                if (!state.renderTicket || !state.renderTicket->IsComplete())
                    continue;
                const auto generation = std::exchange(state.renderGeneration, 0);
                auto image = std::move(state.renderTicket);
                RefreshMeshPreviewDependency(state);
                progressed = true;
                if (state.generation != generation) {
                    ScheduleDirtyMeshPreview(key, state);
                    continue;
                }
                try {
                    if (m_renderer->PublishPreviewImageForImGui(state.textureName, image)) {
                        state.readyGeneration = generation;
                        --uploadBudget;
                        continue;
                    }
                } catch (const std::exception &error) {
                    INXLOG_ERROR("Failed to publish GPU mesh preview: ", error.what());
                }
                state.failedGeneration = generation;
            }
        }

        bool renderBusy = false;
        MeshPreviewRequest request;
        {
            std::lock_guard<std::mutex> lock(m_previewResultMutex);
            renderBusy = std::any_of(m_meshPreviewStates.begin(), m_meshPreviewStates.end(),
                                     [](const auto &entry) { return bool(entry.second.renderTicket); });
            if (uploadBudget > 0) {
                const auto step = gpu ? PreviewStep::Gpu : PreviewStep::Host;
                const auto next = std::find_if(
                    m_meshPreviewRequestQueue.begin(), m_meshPreviewRequestQueue.end(),
                    [this, step](const auto &candidate) { return DescribeMeshPreviewRequest(candidate) == step; });
                if (next != m_meshPreviewRequestQueue.end()) {
                    request = std::move(*next);
                    m_meshPreviewRequestQueue.erase(next);
                }
            }
        }
        if (!request.resourceKey.empty()) {
            const auto refreshRequest = [&]() {
                std::lock_guard<std::mutex> lock(m_previewResultMutex);
                const auto state = m_meshPreviewStates.find(request.resourceKey);
                if (state == m_meshPreviewStates.end() || state->second.pendingGeneration != request.generation) {
                    progressed = true; // Retire the popped request; do not requeue it.
                    return false;
                }
                progressed |= RefreshMeshPreviewDependency(state->second);
                if (request.generation != state->second.generation ||
                    request.meshFilePath != state->second.meshFilePath) {
                    // A private candidate belongs to its original inputs. Drop
                    // it on change; never relabel old bytes/geometry as latest.
                    request.geometry.reset();
                    request = {request.resourceKey, state->second.meshFilePath, state->second.generation};
                    state->second.pendingGeneration = request.generation;
                    progressed = true;
                }
                return true;
            };
            const auto deferRequest = [&]() {
                std::lock_guard<std::mutex> lock(m_previewResultMutex);
                const auto state = m_meshPreviewStates.find(request.resourceKey);
                if (state != m_meshPreviewStates.end() && state->second.pendingGeneration == request.generation) {
                    m_meshPreviewRequestQueue.push_back(std::move(request));
                    m_hasPreviewPumpWork.store(true, std::memory_order_release);
                }
            };
            try {
                if (refreshRequest()) {
                    std::shared_ptr<InxMesh> mesh;
                    std::vector<std::shared_ptr<InxMaterial>> materials;
                    const bool ready = PrepareMeshPreview(request, gpu, mesh, materials, progressed);
                    const auto prepared = request.preparation;
                    if (refreshRequest()) {
                        if (!ready || prepared != request.preparation || renderBusy) {
                            deferRequest();
                        } else if (!mesh) {
                            progressed |= FinishMeshPreviewPreparation(request, nullptr);
                        } else {
                            bool materialsChanged = false;
                            auto ticket = m_renderer->BeginMeshPreviewGPU(
                                *mesh, materials, kMeshPreviewSize, request.geometry, progressed, materialsChanged);
                            if (!ticket) {
                                if (materialsChanged) {
                                    request.geometry.reset();
                                    request.preparation.reset();
                                    progressed = true;
                                }
                                deferRequest();
                            } else {
                                progressed |= FinishMeshPreviewPreparation(request, std::move(ticket));
                            }
                        }
                    }
                }
            } catch (const std::exception &error) {
                INXLOG_ERROR("Mesh preview preparation failed for '", request.meshFilePath, "': ", error.what());
                progressed |= FinishMeshPreviewPreparation(request, nullptr);
            }
        }
    }

    // A submitted preview still needs later frames for true GPU completion and
    // publication. Do not enter the editor's idle cadence between those
    // stages, including completed tickets deferred by this frame's budget.
    bool gpuPublicationPending = m_hasPendingPreviewUploads.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(m_previewResultMutex);
        gpuPublicationPending = gpuPublicationPending ||
                                std::any_of(m_materialPreviewStates.begin(), m_materialPreviewStates.end(),
                                            [](const auto &entry) { return bool(entry.second.renderTicket); }) ||
                                std::any_of(m_meshPreviewStates.begin(), m_meshPreviewStates.end(),
                                            [](const auto &entry) { return bool(entry.second.renderTicket); });
        if (!m_meshPreviewRequestQueue.empty())
            m_hasPreviewPumpWork.store(true, std::memory_order_release);
    }
    if (gpuPublicationPending) {
        m_hasPreviewPumpWork.store(true, std::memory_order_release);
        m_renderer->RequestFullSpeedFrame();
    }

    if (lane == 4)
        progressed |= PumpTimelineCubePreviewIfDirty();
    return progressed;
}

void Infernux::PollGpuCompletions()
{
    if (!m_renderer) {
        if (m_gpuServices)
            m_gpuServices->CollectComputeResources();
        return;
    }
    // Retiring foreground GPU work is part of advancing the renderer itself.
    m_renderer->PollGpuCompletions();
    FrameWorkOwner::Scope scope(m_frameWork);
    if (CommitPublishedPreviewTextures())
        m_frameWork.ReportProgress();
}

bool Infernux::IsGpuSubmissionCompleted(rhi::SubmissionTicket ticket) const noexcept
{
    return m_gpuServices && m_gpuServices->IsSubmissionCompleted(ticket);
}

uint64_t Infernux::GetMaterialPreviewTextureId(const std::string &resourceKey) const
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_materialPreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_materialPreviewStates.end())
        return 0;
    return LiveImGuiTextureId(m_renderer.get(), it->second.textureName);
}

bool Infernux::IsMaterialPreviewReady(const std::string &resourceKey) const
{
    std::lock_guard<std::mutex> lock(m_previewResultMutex);
    auto it = m_materialPreviewStates.find(CanonicalizePreviewKey(resourceKey));
    if (it == m_materialPreviewStates.end())
        return false;
    const auto &state = it->second;
    return state.generation != 0 && state.readyGeneration == state.generation &&
           LiveImGuiTextureId(m_renderer.get(), state.textureName) != 0;
}

} // namespace infernux
