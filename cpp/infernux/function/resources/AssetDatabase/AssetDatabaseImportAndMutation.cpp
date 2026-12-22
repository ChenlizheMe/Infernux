/**
 * @file AssetDatabaseImportAndMutation.cpp
 * @brief Asset import, reimport, file-watcher transactions, model Apply reimport, move, and delete operations.
 */

#include "AssetDatabaseInternal.h"

namespace infernux
{

AssetMutationResult AssetDatabase::ImportAsset(const std::string &requestedPath, const PathWriteScope &parentScope)
{
    AssertMutationThread("ImportAsset");
    CompleteWatcherWriteForExplicitImport(parentScope);
    AssertNoPendingCommit("ImportAsset");
    // Derive sidecars and writer ranges from the same actual source spelling.
    const auto path = ResolveFilesystemPath(requestedPath);
    AssetMutationResult result;
    result.operation = "import";
    result.path = path;
    result.resourceType = GetResourceTypeForPath(path);
    std::filesystem::path fsPath = ToFsPath(path);
    if (!std::filesystem::exists(fsPath) || !std::filesystem::is_regular_file(fsPath)) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "asset path is not a regular file";
        return result;
    }

    if (IsIgnoredImportPath(fsPath)) {
        result.errorCode = AssetMutationErrorCode::UnsupportedType;
        result.error = "version control files, bytecode and cache paths are not importable assets";
        return result;
    }

    if (IsMetaFile(fsPath)) {
        result.errorCode = AssetMutationErrorCode::UnsupportedType;
        result.error = "metadata sidecars cannot be imported as assets";
        return result;
    }

    const ResourceType type = result.resourceType;
    if (type == ResourceType::Meta) {
        result.errorCode = AssetMutationErrorCode::UnsupportedType;
        result.error = "metadata resources cannot be imported directly";
        return result;
    }

    const std::string normalizedPath = FilesystemPathKey(path);
    const bool readOnly = IsReadOnlyPath(normalizedPath);
    std::optional<AtomicFileState> expectedMetadata;
    TextureSourceSnapshot capture;
    capture.boundedProjectRoot = m_frameWork ? &m_projectRoot : nullptr;
    auto *textureSource = type == ResourceType::Texture ? &capture : nullptr;
    const auto writeScope = PathWriteScope::BeginWrite({path, InxResourceMeta::GetMetaFilePath(path)}, parentScope);
    const auto &authorization = parentScope.IsOpen() ? parentScope : writeScope;
    std::string guid =
        CreateOrLoadMetadata(result, readOnly, normalizedPath, &expectedMetadata, authorization, textureSource);
    if (guid.empty()) {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        if (result.error.empty())
            result.error = capture.error.empty() ? "asset metadata could not be created or loaded" : capture.error;
        return result;
    }
    result.guid = guid;

    UpdateMapping(guid, path);
    // Python handles script compilation, dependencies, and class publication.
    // The generic importer has no artifact to produce for a script.
    // Skip the extra metadata write on the editor thread.
    std::optional<std::string> failure;
    if (type == ResourceType::Script)
        m_importResults[guid] = {true, {}};
    else
        failure = RunImporter(guid, path, false, !readOnly, nullptr, nullptr,
                              expectedMetadata ? &*expectedMetadata : nullptr, authorization, textureSource);
    if (failure) {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        result.error = std::move(*failure);
        m_importResults[guid] = {false, result.error};
    }
    FinishImport(result, !failure);
    return result;
}

void AssetDatabase::FinishImport(AssetMutationResult &result, bool imported, const CachedFileState *committedFiles,
                                 bool notify)
{
    // Failed files retain their authored identity, as during Refresh, but have no runtime publication.
    if (committedFiles)
        m_fileStates[LexicalFilesystemPathKey(result.path)] = *committedFiles;
    else
        UpdateCachedFileState(result.path, IsReadOnlyPath(FilesystemPathKey(result.path)));
    m_assetIndexDirty = true;
    const auto previous = LoadQuerySnapshot();
    const auto changedSubAssets = PublishQuerySnapshotForPaths({result.path});
    result.succeeded = imported;
    result.databaseCommitted = true;
    result.changed = true;
    result.queryGeneration = GetQueryGeneration();
    // Import may restore a previously deleted GUID. Incoming dependency edges
    // intentionally survive deletion, so publish availability only after the
    // catalog and importer outputs have committed. Existing runtime references
    // can then resolve their cache without any Project-panel-specific repair.
    if (imported && notify) {
        PublishModelSubAssetEvents(previous, &changedSubAssets);
        auto *registry = BoundRegistry();
        if (!registry || !registry->NotifySourceImported(result.guid, result.resourceType))
            m_dependencyGraph->NotifyEvent(result.guid, result.resourceType, AssetEvent::Modified);
    }
}

AssetMutationResult AssetDatabase::ReimportAsset(const std::string &path, const nlohmann::json &settings,
                                                 const PathWriteScope &parentScope)
{
    AssertMutationThread("ReimportAsset");
    CompleteWatcherWriteForExplicitImport(parentScope);
    AssertNoPendingCommit("ReimportAsset");
    AssetMutationResult result;
    WorkerMetadataPrepare candidate;
    const auto selected = GetMetaByPath(path);
    if (selected && selected->HasKey("import_document")) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "model animation clips are edited through their model import settings";
        return result;
    }
    const bool ownedTexture = selected && selected->HasKey("import_owner_guid");
    if (ownedTexture && settings.is_null()) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "model Texture reimport requires settings; reimport its owner to refresh source content";
        return result;
    }
    const auto sourcePath = ownedTexture ? GetPathFromGuid(selected->GetDataAs<std::string>("import_owner_guid"))
                                         : ResolveFilesystemPath(path);
    const auto writeScope =
        PathWriteScope::BeginWrite({sourcePath, InxResourceMeta::GetMetaFilePath(sourcePath)}, parentScope);
    const auto &authorization = parentScope.IsOpen() ? parentScope : writeScope;
    if (!PrepareReimportInput(sourcePath, candidate, result))
        return result;
    TextureSourceSnapshot capture;
    capture.boundedProjectRoot = m_frameWork ? &m_projectRoot : nullptr;
    auto *textureSource = result.resourceType == ResourceType::Texture ? &capture : nullptr;
    if (const auto metadataStorage = ReserveMetadataRead(candidate);
        !PrepareReimportMetadata(candidate, ownedTexture ? nlohmann::json{} : settings, result, textureSource))
        return result;
    if (textureSource && !textureSource->Reserve(m_frameWork)) {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        result.error = textureSource->error;
        return result;
    }
    if (ownedTexture)
        ApplyModelTextureSettings(*candidate.metadata, selected->GetGuid(), settings);
    if (auto failure = RunImporter(result.guid, sourcePath, true, true, &*candidate.metadata, &candidate.file.source,
                                   &candidate.expectedMetadata.value(), authorization, textureSource)) {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        result.error = std::move(*failure);
        // An invalid settings draft does not invalidate the published generation.
        // A source edit made alongside that draft still needs an import diagnostic.
        const auto published = m_fileStates.find(candidate.file.normalizedPath);
        if (settings.is_null() || published == m_fileStates.end() || published->second.source != candidate.file.source)
            ReportAssetLoadFailure(result.guid, result.error);
        result.queryGeneration = GetQueryGeneration();
        return result;
    }
    FinishReimport(result);
    return result;
}

bool AssetDatabase::PrepareReimportInput(const std::string &path, WorkerMetadataPrepare &candidate,
                                         AssetMutationResult &result)
{
    result.operation = "reimport";
    result.path = path;
    result.resourceType = GetResourceTypeForPath(path);
    const std::filesystem::path fsPath = ToFsPath(path);
    if (IsIgnoredImportPath(fsPath)) {
        result.errorCode = AssetMutationErrorCode::UnsupportedType;
        result.error = "version control files, bytecode and cache paths are not importable assets";
        return false;
    }
    if (!std::filesystem::is_regular_file(fsPath) || IsMetaFile(fsPath) || result.resourceType == ResourceType::Meta) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "registered asset path is not a supported regular file";
        return false;
    }

    const std::string guid = GetGuidFromPath(path);
    if (guid.empty()) {
        result.errorCode = AssetMutationErrorCode::NotFound;
        result.error = "asset is not registered";
        return false;
    }
    result.guid = guid;

    // Prepare a candidate without publishing sidecars or touching live metadata.
    // The importer transaction owns the single durable publication point.
    candidate.file.path = path;
    candidate.file.normalizedPath = FilesystemPathKey(path);
    candidate.file.readOnly = IsReadOnlyPath(candidate.file.normalizedPath);
    if (candidate.file.readOnly) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "read-only assets cannot be reimported";
        return false;
    }
    candidate.resourceType = result.resourceType;
    candidate.fallbackGuid = guid;
    const auto loader = m_loaders.find(result.resourceType);
    if (loader == m_loaders.end() || !loader->second)
        throw std::logic_error("Registered asset has no metadata loader");
    candidate.loader = loader->second;
    if (!ReadFingerprint(fsPath, candidate.file.source)) {
        result.errorCode = AssetMutationErrorCode::InvalidPath;
        result.error = "could not read source fingerprint";
        return false;
    }
    return true;
}

bool AssetDatabase::PrepareReimportMetadata(WorkerMetadataPrepare &candidate, const nlohmann::json &settings,
                                            AssetMutationResult &result, TextureSourceSnapshot *textureSource)
{
    const auto type = candidate.resourceType;
    if (!settings.is_null() && (!settings.is_object() || (type != ResourceType::Mesh && type != ResourceType::Texture &&
                                                          type != ResourceType::Audio)))
        throw std::invalid_argument("import settings require a model, texture or audio asset and an object");
    const auto *sourceSettings = !settings.is_null() && type != ResourceType::Mesh ? &settings : nullptr;
    PrepareMetadata(candidate, textureSource, sourceSettings);
    if (!candidate.error.empty() || !candidate.metadata || candidate.metadata->GetGuid() != result.guid) {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        result.error =
            candidate.error.empty() ? "metadata preparation did not preserve the registered GUID" : candidate.error;
        result.shaderDiagnostics = std::move(candidate.shaderDiagnostics);
        return false;
    }
    if (!settings.is_null() && type == ResourceType::Mesh)
        MeshImportSettings::ApplyPatch(*candidate.metadata, settings);
    return true;
}

void AssetDatabase::FinishReimport(AssetMutationResult &result, const CachedFileState *committedFiles,
                                   const std::shared_ptr<AssetLoadTicket> &repairTicket, bool notify)
{
    if (committedFiles)
        m_fileStates[LexicalFilesystemPathKey(result.path)] = *committedFiles;
    else
        UpdateCachedFileState(result.path, false);
    m_assetIndexDirty = true;
    if (notify) {
        m_runtimeLoadFailures.erase(result.guid);
        m_importResults[result.guid] = {true, {}};
    }
    const auto previous = LoadQuerySnapshot();
    const auto changedSubAssets = PublishQuerySnapshotForPaths({result.path});
    if (notify) {
        ClearRuntimeLoadFailuresForDependents(result.guid);
        PublishModelSubAssetEvents(previous, &changedSubAssets);
        auto *registry = BoundRegistry();
        const bool meshPublication =
            registry && registry->NotifySourceImported(result.guid, result.resourceType, repairTicket);
        // Python owns ordinary script dependency and live class publication.
        const auto error = GetImportError(result.guid);
        if (!error.empty()) {
            result.errorCode = AssetMutationErrorCode::RuntimeApplyFailed;
            result.error = error;
        } else if (result.resourceType != ResourceType::Script && !meshPublication) {
            m_dependencyGraph->NotifyEvent(result.guid, result.resourceType, AssetEvent::Modified);
        }
    }
    result.succeeded = result.error.empty();
    result.databaseCommitted = true;
    result.changed = true;
    result.queryGeneration = GetQueryGeneration();
}

bool AssetDatabase::IsWatcherImportPending() const noexcept
{
    return bool(m_pendingWatcherImport);
}

bool AssetDatabase::BeginWatcherImport(const std::string &requestedPath, WatcherImportReady ready,
                                       WatcherImportFinished finished, bool metadataOnly, bool retrySourceFailure)
{
    AssertMutationThread("BeginWatcherImport");
    if (IsWatcherImportPending() || IsRefreshPending() || IsModelReimportPublishing())
        return false;
    if (!JobSystem::IsAvailable())
        throw std::logic_error("External import requires the engine JobSystem");

    auto pending = std::make_shared<PendingWatcherImport>();
    auto &metadata = pending->metadata;
    auto &result = pending->result;
    result.path = ResolveFilesystemPath(requestedPath);
    const auto path = ToFsPath(result.path);
    result.resourceType = GetResourceTypeForPath(result.path);
    pending->retrySourceFailure =
        retrySourceFailure && !metadataOnly &&
        (result.resourceType == ResourceType::Mesh || result.resourceType == ResourceType::Texture);
    metadata.file.path = result.path;
    metadata.file.normalizedPath = FilesystemPathKey(result.path);
    metadata.file.identityKey = metadata.file.normalizedPath;
    metadata.file.readOnly = IsReadOnlyPath(metadata.file.normalizedPath);
    metadata.fallbackGuid = GetGuidFromCatalogPath(result.path);
    metadata.resourceType = result.resourceType;
    result.guid = metadata.fallbackGuid;
    if (metadataOnly) {
        metadata.publishedSidecar = GetMetaByGuid(result.guid);
        if (!metadata.publishedSidecar)
            return false;
        metadata.sidecarProjectRoot = &m_projectRoot;
    }
    const bool reimport = !result.guid.empty();
    result.operation = reimport ? "reimport" : "import";
    if (IsIgnoredImportPath(path) || IsMetaFile(path) || result.resourceType == ResourceType::Meta ||
        (metadata.file.readOnly && reimport))
        throw std::invalid_argument("External import path does not support this asset mutation");
    if (!std::filesystem::is_regular_file(path) || !ReadFingerprint(path, metadata.file.source))
        throw std::runtime_error("External import source is not ready");
    metadata.loader = m_loaders.at(result.resourceType);
    pending->ready = std::move(ready);
    pending->finished = std::move(finished);
    auto &worker = pending->worker;
    worker.importer = m_importerRegistry.GetImporterForExtension(asset_formats::SourceExtension(result.path));
    worker.expectedSource = metadata.file.source;
    worker.request = MakeImportRequestBase(result.guid, result.path, reimport, InxResourceMeta{});
    if (result.resourceType == ResourceType::Mesh) {
        pending->snapshot = LoadQuerySnapshot();
        worker.request.resolveTextureGuid = ModelTextureResolver(pending->snapshot);
    }
    const bool boundedTexture =
        m_frameWork && result.resourceType == ResourceType::Texture && TextureDecoder::IsRasterSource(result.path);
    pending->preparing = m_frameWork && (!reimport || boundedTexture);
    if (boundedTexture)
        pending->textureSource.boundedProjectRoot = &m_projectRoot;
    if (m_frameWork)
        QueueWatcherMetadataPlan(pending);
    else
        QueueWatcherCook(pending);
    m_pendingWatcherImport = std::move(pending);
    return true;
}

void AssetDatabase::QueueWatcherMetadataPlan(const std::shared_ptr<PendingWatcherImport> &pending)
{
    QueueMetadataPreparationStep(m_watcherWork, {pending, &pending->metadata});
}

void AssetDatabase::QueueWatcherCook(const std::shared_ptr<PendingWatcherImport> &pending)
{
    const bool prepared = bool(pending->metadata.metadata);
    auto cook = [pending,
                 snapshot = std::move(pending->snapshot)](std::shared_ptr<FrameCpuStorageClaim> metadataStorage) {
        auto &metadata = pending->metadata;
        auto &worker = pending->worker;
        auto &request = worker.request;
        auto &capture = pending->textureSource;
        const auto releaseSource = MakeScopeExit([&] {
            request.source = nullptr;
            capture.source.reset();
        });
        try {
            if (!metadata.metadata)
                PrepareMetadata(metadata, request.resourceType == ResourceType::Texture ? &capture : nullptr);
            metadataStorage.reset();
            if (metadata.skipSidecarChange)
                return;
            if (!metadata.metadata)
                throw std::runtime_error(metadata.error);
            request.guid = metadata.metadata->GetGuid();
            if (request.isReimport && request.guid != metadata.fallbackGuid)
                throw std::runtime_error("metadata preparation did not preserve the registered GUID");
            pending->result.guid = request.guid;
            request.metadata = *metadata.metadata;
            if (capture.revision) {
                capture.OpenForCook(request.sourcePath);
                request.source = capture.source.get();
            }
            if (const auto owner = CopiedSkeletonOwner(request); !owner.empty()) {
                const auto definition = snapshot->metas.find(owner);
                const auto hash =
                    SkeletonSourceHash(definition == snapshot->metas.end() ? nullptr : definition->second.get());
                if (snapshot->importErrors.count(owner))
                    throw std::invalid_argument("copied skeleton definition import failed: " + owner);
                const auto relative = RuntimeArtifactRelativePath(owner, ResourceType::Mesh,
                                                                  ImportArtifact::RuntimeArtifactKind::SkinnedMesh);
                request.skeletonDefinition = CaptureSkeletonDefinition(
                    hash, FromFsPath(ToFsPath(request.projectRoot) / std::filesystem::u8path(relative)), true);
            }
            worker.artifact =
                (!worker.importer || request.resourceType == ResourceType::Script)
                    ? ImportArtifact(request.metadata)
                    : (request.isReimport ? worker.importer->Reimport(request) : worker.importer->Import(request));
            if (capture.revision)
                capture.RequireCurrent(request.sourcePath);
            if (capture.storage &&
                (metadata.file.readOnly || IsFilesystemPathWithin(request.sourcePath, request.projectRoot))) {
                request.source = nullptr;
                capture.source.reset();
                StageTextureArtifact(worker, std::move(capture.storage));
            }
        } catch (const std::exception &exception) {
            worker.error = Utf8Diagnostic(exception.what());
            worker.artifact.reset();
        } catch (...) {
            worker.error = "Importer raised a non-standard exception";
            worker.artifact.reset();
        }
        if (!worker.artifact)
            capture.storage.reset();
        request.skeletonDefinition = {};
    };
    if (prepared)
        QueueCatalogJob(m_watcherWork, CatalogIoStage::Cook, [cook = std::move(cook)] { cook(nullptr); });
    else
        QueueMetadataRead(m_watcherWork, CatalogIoStage::Cook, pending->metadata, std::move(cook));
}

bool AssetDatabase::CanAdvanceWatcherImport() const
{
    if (!IsWatcherImportPending())
        return false;
    if (!m_watcherWork.Complete())
        return CanSubmitCatalogWork(m_watcherWork) || (!m_frameWork->IsLate() && IsWatcherMetadataWaiting());
    if (const auto &write = m_pendingWatcherImport->worker.stageWrite; write && !write->IsComplete())
        return false;
    if (m_watcherWork.stage == CatalogIoStage::MetadataPlan || m_watcherWork.stage == CatalogIoStage::MetadataCapture ||
        m_watcherWork.stage == CatalogIoStage::MetadataDecode || m_pendingWatcherImport->metadata.skipSidecarChange)
        return !m_frameWork->IsLate();
    if (m_pendingWatcherImport->preparing) {
        const auto &pending = *m_pendingWatcherImport;
        const auto bytes = pending.textureSource.workingBytes;
        return !m_frameWork->IsLate() &&
               (m_guidToPath.count(pending.metadata.authoredGuid) || !pending.metadata.metadata ||
                bytes > m_frameWork->CpuStorageLimit() ||
                (CanSubmitCatalogStage(CatalogIoStage::Cook) && (!bytes || m_frameWork->CanReserveCpuStorage(bytes))));
    }
    return !m_frameWork->IsLate() &&
           (m_pendingWatcherImport->writing ||
            (!IsRefreshPending() && !IsModelReimportPublishing() && CanSubmitCatalogStage(CatalogIoStage::Persist)));
}

bool AssetDatabase::IsWatcherMetadataWaiting() const
{
    const auto bytes = m_watcherWork.waiting.empty() ? 0 : m_watcherWork.waiting.back().first;
    return bytes && bytes <= m_frameWork->CpuStorageLimit() && !m_frameWork->CanReserveCpuStorage(bytes);
}

bool AssetDatabase::IsWatcherSourceCurrent(const PendingWatcherImport &pending)
{
    const auto path = ToFsPath(pending.result.path);
    AssetFileFingerprint current;
    if (!ReadFingerprint(path, current) || current != pending.worker.expectedSource)
        return false;
    const auto &revision = pending.metadata.textureRevision;
    return !revision || IsFileRevisionCurrent(path, *revision);
}

void AssetDatabase::CompletePendingWatcherImport()
{
    AssertMutationThread("CompletePendingWatcherImport");
    const auto pending = m_pendingWatcherImport;
    if (!pending)
        return;
    if (IsRefreshPending())
        CompletePendingRefresh();
    if (IsModelReimportPublishing())
        CompletePendingModelReimport();
    while (m_pendingWatcherImport == pending) {
        WaitForCatalogWork(m_watcherWork);
        AdvanceWatcherImport(false);
    }
}

void AssetDatabase::CompleteWatcherWriteForExplicitImport(const PathWriteScope &scope)
{
    // Synchronous editor actions may wait on an accepted write, never on a
    // watcher cook. A supplied scope retains the caller's conflict contract.
    if (!scope.IsOpen() && m_pendingWatcherImport && m_pendingWatcherImport->writing && m_watcherWork.submitted)
        CompletePendingWatcherImport();
}

bool AssetDatabase::AdvanceWatcherImport(bool managed)
{
    const auto pending = m_pendingWatcherImport;
    if (!pending)
        return false;
    auto &result = pending->result;
    auto &worker = pending->worker;
    const bool reimport = worker.request.isReimport;
    uint64_t previousVersion = 0;
    std::optional<float> previousScale;
    try {
        if (!m_watcherWork.Complete() && !IsWatcherMetadataWaiting())
            return SubmitCatalogWork(m_watcherWork, managed);
        if (managed && m_frameWork->IsLate())
            return false;
        if (worker.stageFailure)
            std::rethrow_exception(worker.stageFailure);
        if (worker.stageWrite) {
            if (managed && !worker.stageWrite->IsComplete())
                return false;
            worker.stageWrite->Wait();
            worker.stageWrite.reset();
        }
        if (m_watcherWork.Complete() && !pending->writing) {
            result.authoredMetadataGuid = pending->metadata.authoredGuid;
            result.observedMetadata = pending->metadata.expectedMetadata;
        }
        if (!m_watcherWork.Complete()) {
            // Deferral releases the watcher slot for unrelated assets.
            pending->outcome = "busy";
        } else if (!pending->writing && pending->metadata.publishedSidecar &&
                   GetMetaByGuid(result.guid) != pending->metadata.publishedSidecar) {
            pending->outcome = "superseded";
        } else if ((m_watcherWork.stage == CatalogIoStage::MetadataPlan ||
                    m_watcherWork.stage == CatalogIoStage::MetadataCapture ||
                    m_watcherWork.stage == CatalogIoStage::MetadataDecode) &&
                   !pending->metadata.skipSidecarChange) {
            if (!pending->metadata.sidecarPlanned) {
                QueueWatcherMetadataPlan(pending);
            } else if (pending->preparing) {
                QueueMetadataRead(m_watcherWork, CatalogIoStage::Metadata, pending->metadata, [pending](auto) {
                    auto *texture =
                        pending->result.resourceType == ResourceType::Texture ? &pending->textureSource : nullptr;
                    PrepareMetadata(pending->metadata, texture);
                });
            } else {
                QueueWatcherCook(pending);
            }
            return true;
        } else if (!pending->writing &&
                   (pending->metadata.skipSidecarChange || !pending->metadata.error.empty() ||
                    !result.authoredMetadataGuid.empty()) &&
                   pending->metadata.sidecarRevision &&
                   !IsFileRevisionCurrent(ToFsPath(InxResourceMeta::GetMetaFilePath(result.path)),
                                          *pending->metadata.sidecarRevision)) {
            pending->outcome = "superseded";
        } else if (pending->metadata.skipSidecarChange) {
            pending->outcome = "skipped";
        } else if (!pending->writing && m_guidToPath.count(result.authoredMetadataGuid)) {
            // A relocation can keep its existing artifact without admitting a destination cook.
            result.guid = result.authoredMetadataGuid;
            if (pending->ready(result, false))
                throw std::runtime_error("Asset GUID is already registered at another path: " + result.guid);
            pending->outcome = "skipped";
        } else if (pending->preparing) {
            auto &capture = pending->textureSource;
            if (!pending->metadata.metadata && !IsWatcherSourceCurrent(*pending)) {
                pending->outcome = "superseded";
            } else if (!pending->metadata.metadata && pending->retrySourceFailure) {
                pending->outcome = "retry_source";
            } else if (!pending->metadata.metadata || capture.workingBytes > m_frameWork->CpuStorageLimit()) {
                result.errorCode = AssetMutationErrorCode::ImportFailed;
                result.error = !pending->metadata.metadata
                                   ? pending->metadata.error
                                   : "texture import requires " + std::to_string(capture.workingBytes) +
                                         " CPU bytes, exceeding the configured capacity of " +
                                         std::to_string(m_frameWork->CpuStorageLimit());
            } else {
                if (managed && !CanSubmitCatalogStage(CatalogIoStage::Cook))
                    return false;
                if (capture.Reserve(m_frameWork)) {
                    pending->preparing = false;
                    QueueWatcherCook(pending);
                    return SubmitCatalogWork(m_watcherWork, managed);
                }
                if (managed)
                    return false;
                result.errorCode = AssetMutationErrorCode::ImportFailed;
                result.error = capture.error;
            }
        } else if (pending->writing) {
            if (pending->persisted && reimport && result.resourceType == ResourceType::Mesh) {
                if (const auto *registry = BoundRegistry()) {
                    if (const auto mesh = registry->GetAsset<InxMesh>(result.guid)) {
                        previousVersion = registry->GetAssetVersion(result.guid);
                        previousScale = mesh->GetImportedScale();
                    }
                }
            }
            pending->writing = false;
            pending->writeScope.Close();
            if (pending->persisted)
                PublishWatcherImport(*pending);
        } else {
            if (IsRefreshPending() || IsModelReimportPublishing() ||
                (managed && !CanSubmitCatalogStage(CatalogIoStage::Persist)))
                return false;
            if (GetGuidFromCatalogPath(result.path) != pending->metadata.fallbackGuid ||
                !IsWatcherSourceCurrent(*pending)) {
                pending->outcome = "superseded";
            } else if (!worker.artifact && pending->retrySourceFailure) {
                // A watched source may be open for a non-atomic copy or export.
                // Leave the catalog and its published bindings intact during settling.
                pending->outcome = "retry_source";
            } else if (!pending->ready(result, true)) {
                pending->outcome = "skipped";
            } else if (pending->metadata.publishedSidecar &&
                       GetMetaByGuid(result.guid) != pending->metadata.publishedSidecar) {
                pending->outcome = "superseded";
            } else {
                const auto registered = m_guidToPath.find(result.guid);
                if (!reimport && registered != m_guidToPath.end())
                    throw std::runtime_error("Asset GUID is already registered at another path: " + result.guid);
                if (worker.artifact) {
                    try {
                        ValidateImportPublication(worker.request, *worker.artifact, !reimport);
                    } catch (const std::exception &exception) {
                        worker.error = Utf8Diagnostic(exception.what());
                        worker.artifact.reset();
                    }
                }
                if (!worker.artifact && (reimport || result.guid.empty())) {
                    result.errorCode = AssetMutationErrorCode::ImportFailed;
                    result.error = worker.error;
                    if (reimport && pending->metadata.metadata && result.guid == worker.request.guid)
                        ReportAssetLoadFailure(result.guid, result.error);
                } else {
                    if (managed && !CanSubmitCatalogStage(CatalogIoStage::Persist))
                        return false;
                    pending->writeScope = PathWriteScope::BeginWrite(
                        {result.path, InxResourceMeta::GetMetaFilePath(result.path), m_assetIndexPath});
                    if (worker.artifact) {
                        pending->artifactGuids.insert(result.guid);
                        for (const auto &output : worker.artifact->runtimeCpuArtifacts)
                            if (!output.guid.empty())
                                pending->artifactGuids.insert(output.guid);
                    }
                    pending->writing = true;
                    QueueCatalogJob(m_watcherWork, CatalogIoStage::Persist,
                                    [this, pending] { WriteWatcherImport(*pending); });
                    if (m_frameWork)
                        SubmitCatalogWork(m_watcherWork, managed);
                    return true;
                }
            }
        }
    } catch (const PathWriteBusy &) {
        pending->outcome = "busy";
    } catch (const std::exception &exception) {
        result.succeeded = false;
        result.errorCode = result.databaseCommitted ? AssetMutationErrorCode::RuntimeApplyFailed
                                                    : AssetMutationErrorCode::ImportFailed;
        result.error = Utf8Diagnostic(exception.what());
    }
    m_watcherWork.DropUnsubmitted();
    if (pending->outcome.empty())
        pending->outcome = result.succeeded ? "published" : "failed";
    if (pending->outcome == "failed") {
        result.shaderDiagnostics = std::move(pending->metadata.shaderDiagnostics);
        if (result.shaderDiagnostics.empty())
            INXLOG_ERROR_INTERNAL("External asset import failed for '", result.path, "': ", result.error);
    }
    pending->writeScope.Close();
    pending->worker.artifact.reset();
    pending->textureSource.source.reset();
    pending->textureSource.storage.reset();
    m_pendingWatcherImport.reset();
    try {
        pending->finished(pending->outcome, result, previousVersion, previousScale);
    } catch (const std::exception &exception) {
        INXLOG_ERROR("External import completion failed for '", result.path, "': ", Utf8Diagnostic(exception.what()));
    }
    return true;
}

void AssetDatabase::WriteWatcherImport(PendingWatcherImport &pending)
{
    auto &worker = pending.worker;
    const auto &request = worker.request;
    const auto metaPath = InxResourceMeta::GetMetaFilePath(request.sourcePath);
    try {
        if (!IsWatcherSourceCurrent(pending)) {
            pending.outcome = "superseded";
            return;
        }
        const auto expectedMetadata = pending.metadata.expectedMetadata ? &*pending.metadata.expectedMetadata : nullptr;
        std::vector<DocumentTransactionEntry> writes;
        if (worker.artifact) {
            try {
                writes =
                    BuildImportWrites(request, *worker.artifact, expectedMetadata, std::move(worker.stagedTexture));
            } catch (const std::exception &exception) {
                if (request.isReimport)
                    throw;
                worker.error = Utf8Diagnostic(exception.what());
                worker.artifact.reset();
            }
        }
        if (!worker.artifact && expectedMetadata) {
            // A failed first cook still owns its authored identity. It has
            // only a sidecar to publish, with no required runtime artifact.
            writes.push_back({metaPath,
                              pending.metadata.metadata->SerializeDocumentPortable(m_projectRoot).dump(4) + "\n",
                              *expectedMetadata});
        }
        ClaimImportWrites(writes, expectedMetadata != nullptr, pending.textureSource.storage);
        const auto files = PersistImportWrites(request, std::move(writes), pending.writeScope);
        pending.persisted = true;
        const auto key = LexicalFilesystemPathKey(metaPath);
        const auto committed = std::find_if(
            files.begin(), files.end(), [&](const auto &file) { return LexicalFilesystemPathKey(file.path) == key; });
        pending.committedFiles = {worker.expectedSource,
                                  committed == files.end()
                                      ? AssetFileFingerprint{}
                                      : AssetFileFingerprint{committed->state.size, committed->state.modifiedNs},
                                  pending.metadata.file.readOnly};
        if (expectedMetadata) {
            if (committed == files.end())
                throw std::logic_error("External import did not persist its metadata");
            pending.committedMetadata = committed->state;
        }
    } catch (const PathWriteBusy &) {
        pending.outcome = "busy";
    } catch (const DocumentWriteSuperseded &) {
        pending.outcome = "superseded";
    } catch (const std::exception &exception) {
        if (pending.persisted || std::string_view(exception.what()).find("document transaction target changed") == 0) {
            pending.outcome = "superseded";
            return;
        }
        pending.result.errorCode = AssetMutationErrorCode::ImportFailed;
        pending.result.error = Utf8Diagnostic(exception.what());
    } catch (...) {
        pending.result.errorCode = AssetMutationErrorCode::ImportFailed;
        pending.result.error = "External import persistence raised a non-standard exception";
    }
}

void AssetDatabase::PublishWatcherImport(PendingWatcherImport &pending)
{
    auto &result = pending.result;
    auto &worker = pending.worker;
    bool notify = pending.outcome.empty() && IsWatcherSourceCurrent(pending) && pending.ready(result, false);
    if (notify && pending.committedMetadata) {
        try {
            notify =
                CaptureAtomicFileState(InxResourceMeta::GetMetaFilePath(result.path)) == *pending.committedMetadata;
        } catch (const std::exception &) {
            notify = false;
        }
    }
    if (!notify)
        pending.outcome = "superseded";
    if (worker.request.isReimport) {
        InstallImportArtifact(result.guid, std::move(*worker.artifact));
        FinishReimport(result, &pending.committedFiles, {}, notify);
        return;
    }
    m_metas[result.guid] = pending.metadata.metadata;
    UpdateMapping(result.guid, result.path);
    if (worker.artifact) {
        InstallImportArtifact(result.guid, std::move(*worker.artifact));
    } else {
        result.errorCode = AssetMutationErrorCode::ImportFailed;
        result.error = worker.error;
        m_importResults[result.guid] = {false, worker.error};
    }
    FinishImport(result, bool(worker.artifact), &pending.committedFiles, notify);
}

void AssetDatabase::BeginModelReimport(const std::string &path, const nlohmann::json &settings,
                                       ModelReimportPublished onPublished)
{
    AssertMutationThread("BeginModelReimport");
    AssertNoPendingCommit("BeginModelReimport");
    ObserveCatalogWork(m_applyWork);
    if (m_pendingModelReimport && m_pendingModelReimport->IsDiscarded() && m_applyWork.Complete())
        AdvanceModelReimport(false);
    if (m_finishedModelApply && m_finishedModelApply->abandoned)
        m_finishedModelApply.reset();
    if (m_pendingModelReimport || m_finishedModelApply)
        throw std::logic_error("An asset Apply is already in progress");
    const auto selected = GetMetaByPath(path);
    if (selected && selected->HasKey("import_document"))
        throw std::invalid_argument("model animation clips are edited through their model import settings");
    const auto textureGuid = selected && selected->HasKey("import_owner_guid") ? selected->GetGuid() : std::string{};
    const auto sourcePath = textureGuid.empty()
                                ? ResolveFilesystemPath(path)
                                : GetPathFromGuid(selected->GetDataAs<std::string>("import_owner_guid"));
    const auto type = GetResourceTypeForPath(sourcePath);
    if (!settings.is_object() ||
        (type != ResourceType::Mesh && type != ResourceType::Texture && type != ResourceType::Audio))
        throw std::invalid_argument("Apply requires a model, texture or audio asset and settings object");
    if (type != ResourceType::Mesh && !IsFilesystemPathWithin(sourcePath, m_projectRoot))
        throw std::invalid_argument("import settings Apply requires a project asset");

    if (type == ResourceType::Mesh) {
        m_lastModelReimportWorkerMilliseconds = 0.0;
        m_lastModelReimportPrepareMilliseconds = 0.0;
        m_lastModelReimportPersistenceMilliseconds = 0.0;
        m_lastModelReimportLivePublicationMilliseconds = 0.0;
    }
    StartModelReimport(sourcePath, textureGuid, settings, std::move(onPublished));
}

bool AssetDatabase::CanBeginMeshArtifactRepair() const
{
    return !m_pendingModelReimport && !IsRefreshPending() &&
           !(m_pendingWatcherImport && m_pendingWatcherImport->writing);
}

void AssetDatabase::BeginMeshArtifactRepair(const std::shared_ptr<AssetLoadTicket> &ticket)
{
    const auto path = GetPathFromGuid(ticket->GetGuid());
    if (!m_importerRegistry.GetImporterForExtension(asset_formats::SourceExtension(path)))
        throw std::runtime_error("Imported runtime artifact is unavailable for " + path);
    const auto settings = ticket->GetResourceType() == ResourceType::Mesh ? nlohmann::json::object() : nlohmann::json{};
    StartModelReimport(path, {}, settings, {}, ticket);
}

void AssetDatabase::StartModelReimport(const std::string &sourcePath, const std::string &textureGuid,
                                       const nlohmann::json &settings, ModelReimportPublished onPublished,
                                       std::shared_ptr<AssetLoadTicket> repairTicket)
{
    if (!JobSystem::IsAvailable())
        throw std::logic_error("Asset Apply requires the engine JobSystem");
    auto pending = std::make_shared<PendingModelReimport>();
    pending->onPublished = std::move(onPublished);
    pending->repairTicket = std::move(repairTicket);
    pending->writeScope =
        PathWriteScope::BeginWrite({sourcePath, InxResourceMeta::GetMetaFilePath(sourcePath), m_assetIndexPath});
    if (!PrepareReimportInput(sourcePath, pending->metadata, pending->result))
        throw std::runtime_error(pending->result.error);
    auto &worker = pending->worker;
    worker.importer = m_importerRegistry.GetImporterForExtension(asset_formats::SourceExtension(sourcePath));
    if (!worker.importer)
        throw std::logic_error("Asset Apply has no registered importer");
    // Capture any external definition against the settings to be applied by
    // the worker, while the owner catalog and artifacts are still stable.
    if (pending->result.resourceType == ResourceType::Mesh) {
        auto requestMetadata = *m_metas.at(pending->result.guid);
        if (textureGuid.empty())
            MeshImportSettings::ApplyPatch(requestMetadata, settings);
        worker.request = MakeImportRequest(pending->result.guid, sourcePath, true, requestMetadata);
    } else {
        worker.request = MakeImportRequestBase(pending->result.guid, sourcePath, true, {});
    }
    worker.expectedSource = pending->metadata.file.source;
    pending->sourceRevision = FileInput(ToFsPath(sourcePath)).InspectRevision();
    pending->textureGuid = textureGuid;
    pending->settings = settings;
    pending->metadataRevision = ReadMetadataRevision(sourcePath);
    if (m_frameWork) {
        pending->phase = PendingModelReimport::Phase::MetadataPlan;
        QueueModelMetadataPlan(pending);
    } else if (pending->result.resourceType == ResourceType::Texture) {
        QueueTextureApplyPreparation(pending);
    } else {
        QueueModelCook(pending);
    }
    m_pendingModelReimport = std::move(pending);
}

void AssetDatabase::QueueModelMetadataPlan(const std::shared_ptr<PendingModelReimport> &pending)
{
    QueueMetadataPreparationStep(m_applyWork, {pending, &pending->metadata});
}

void AssetDatabase::QueueTextureApplyPreparation(const std::shared_ptr<PendingModelReimport> &pending)
{
    pending->phase = PendingModelReimport::Phase::TexturePrepare;
    pending->textureSource = std::make_shared<TextureSourceSnapshot>();
    if (m_frameWork)
        pending->textureSource->boundedProjectRoot = &pending->worker.request.projectRoot;
    QueueMetadataRead(m_applyWork, CatalogIoStage::Metadata, pending->metadata, [pending](auto) {
        if (!PrepareReimportMetadata(pending->metadata, pending->settings, pending->result,
                                     pending->textureSource.get()))
            pending->worker.error = pending->result.error;
        else if (!(pending->textureSource->revision == pending->sourceRevision))
            pending->worker.error = "Texture source changed before Apply cook";
    });
}

void AssetDatabase::QueueModelCook(const std::shared_ptr<PendingModelReimport> &pending)
{
    pending->phase = PendingModelReimport::Phase::Cook;
    auto cook = [pending](std::shared_ptr<FrameCpuStorageClaim> metadataStorage) {
        auto &worker = pending->worker;
        const auto &textureGuid = pending->textureGuid;
        auto *textureSource = pending->textureSource.get();
        worker.producerThread = std::this_thread::get_id();
        try {
            RequireFileRevisionCurrent(worker.request.sourcePath, pending->sourceRevision);
            if (textureSource) {
                textureSource->OpenForCook(worker.request.sourcePath);
                worker.request.source = textureSource->source.get();
            } else if (!PrepareReimportMetadata(pending->metadata,
                                                textureGuid.empty() ? pending->settings : nlohmann::json{},
                                                pending->result)) {
                throw std::runtime_error(pending->result.error);
            }
            metadataStorage.reset();
            if (!textureGuid.empty())
                ApplyModelTextureSettings(*pending->metadata.metadata, textureGuid, pending->settings);
            worker.request.metadata = std::move(*pending->metadata.metadata);
            const auto importStarted = std::chrono::steady_clock::now();
            worker.artifact = worker.importer->Reimport(worker.request);
            RequireFileRevisionCurrent(worker.request.sourcePath, pending->sourceRevision);
            pending->workerMilliseconds =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - importStarted).count();
            if (textureSource) {
                worker.request.source = nullptr;
                textureSource->source.reset();
                if (textureSource->storage && !pending->IsDiscarded() && !pending->repairTicket)
                    StageTextureArtifact(worker, std::move(textureSource->storage));
            }
        } catch (const std::exception &exception) {
            worker.error = Utf8Diagnostic(exception.what());
        } catch (...) {
            worker.error = "Importer raised a non-standard exception";
        }
        if (textureSource && (!worker.error.empty() || pending->IsDiscarded())) {
            worker.request.source = nullptr;
            textureSource->source.reset();
            worker.artifact.reset();
            textureSource->storage.reset();
        }
        worker.request.skeletonDefinition = {};
        pending->FinishWorker();
    };
    if (pending->textureSource)
        QueueCatalogJob(m_applyWork, CatalogIoStage::Cook, [cook = std::move(cook)] { cook({}); });
    else
        QueueMetadataRead(m_applyWork, CatalogIoStage::Apply, pending->metadata, std::move(cook));
}

std::optional<AssetMutationResult> AssetDatabase::TryCommitModelReimport()
{
    AssertMutationThread("TryCommitModelReimport");
    if (!m_finishedModelApply) {
        if (!m_pendingModelReimport || m_pendingModelReimport->repairTicket)
            throw std::logic_error("No model Apply is in progress");
        ObserveCatalogWork(m_applyWork);
        if (!m_frameWork || !m_frameWork->IsActive())
            AdvanceModelReimport(false);
        if (!m_finishedModelApply)
            return std::nullopt;
    }
    auto result = std::move(m_finishedModelApply->result);
    m_finishedModelApply.reset();
    return result;
}

std::optional<AssetMutationResult> AssetDatabase::CompletePendingModelReimport()
{
    AssertMutationThread("CompletePendingModelReimport");
    if (IsDeliveringModelReimport())
        throw std::logic_error("Model Apply cannot be awaited from its publication callback");
    if (const auto pending = m_pendingModelReimport) {
        if (IsRefreshPending())
            CompletePendingRefresh();
        if (m_pendingWatcherImport && m_pendingWatcherImport->writing)
            CompletePendingWatcherImport();
        while (pending->phase != PendingModelReimport::Phase::Complete) {
            WaitForCatalogWork(m_applyWork);
            AdvanceModelReimport(false, true);
        }
        if (pending->repairTicket && !pending->result.succeeded)
            return pending->result;
    }
    if (m_finishedModelApply && !m_finishedModelApply->discarded)
        return m_finishedModelApply->result;
    return std::nullopt;
}

bool AssetDatabase::CanAdvanceModelReimport() const
{
    const auto &pending = m_pendingModelReimport;
    if (!IsModelReimportPending() || IsDeliveringModelReimport())
        return false;
    if (!m_applyWork.Complete())
        return CanSubmitCatalogWork(m_applyWork);
    if (pending->worker.stageWrite && !pending->worker.stageWrite->IsComplete())
        return false;
    if (m_frameWork->IsLate())
        return false;
    if (pending->phase == PendingModelReimport::Phase::TexturePrepare && !pending->IsDiscarded() &&
        pending->worker.error.empty()) {
        const auto bytes = pending->textureSource->workingBytes;
        return bytes > m_frameWork->CpuStorageLimit() ||
               (CanSubmitCatalogStage(CatalogIoStage::Cook) && (!bytes || m_frameWork->CanReserveCpuStorage(bytes)));
    }
    return pending->phase == PendingModelReimport::Phase::MetadataPlan ||
           pending->phase == PendingModelReimport::Phase::Write || pending->IsDiscarded() ||
           !pending->worker.error.empty() ||
           (!IsRefreshPending() && !(m_pendingWatcherImport && m_pendingWatcherImport->writing) &&
            CanSubmitCatalogStage(CatalogIoStage::Persist));
}

bool AssetDatabase::AdvanceModelReimport(bool managed, bool drain)
{
    const auto pending = m_pendingModelReimport;
    if (!IsModelReimportPending() || IsDeliveringModelReimport())
        return false;
    auto &worker = pending->worker;
    auto &result = pending->result;
    try {
        if (!m_applyWork.Complete())
            return SubmitCatalogWork(m_applyWork, managed, drain);
        if (managed && m_frameWork->IsLate())
            return false;
        if (worker.stageFailure)
            std::rethrow_exception(worker.stageFailure);
        if (worker.stageWrite) {
            if (!drain && !worker.stageWrite->IsComplete()) {
                if (!managed)
                    worker.stageWrite->Expedite();
                return false;
            }
            worker.stageWrite->Wait();
            worker.stageWrite.reset();
        }
        if (pending->IsDiscarded())
            throw std::runtime_error("Asset Apply was discarded before publication");
        if (pending->phase == PendingModelReimport::Phase::MetadataPlan) {
            if (pending->metadata.sidecarPlanned && pending->metadata.error.empty() &&
                !(pending->metadata.sidecarRevision == pending->metadataRevision))
                throw std::runtime_error("Import settings changed outside this Apply");
            if (!pending->metadata.sidecarPlanned)
                QueueModelMetadataPlan(pending);
            else if (result.resourceType == ResourceType::Texture)
                QueueTextureApplyPreparation(pending);
            else
                QueueModelCook(pending);
            return true;
        }
        if (!worker.error.empty())
            throw std::runtime_error(worker.error);
        if (pending->phase == PendingModelReimport::Phase::TexturePrepare) {
            if (managed && !CanSubmitCatalogStage(CatalogIoStage::Cook) &&
                pending->textureSource->workingBytes <= m_frameWork->CpuStorageLimit())
                return false;
            if (!pending->textureSource->Reserve(m_frameWork)) {
                if (!drain && pending->textureSource->workingBytes <= m_frameWork->CpuStorageLimit())
                    return false;
                throw std::runtime_error(pending->textureSource->error);
            }
            QueueModelCook(pending);
            return true;
        }
        if (pending->phase == PendingModelReimport::Phase::Write) {
            PublishModelReimport(*pending);
        } else {
            // Refresh may have seen an external edit. Observe its published catalog before accepting a write.
            if (IsRefreshPending() || (m_pendingWatcherImport && m_pendingWatcherImport->writing) ||
                (managed && !CanSubmitCatalogStage(CatalogIoStage::Persist)))
                return false;
            const auto started = std::chrono::steady_clock::now();
            if (GetGuidFromCatalogPath(result.path) != result.guid)
                throw std::runtime_error("Asset identity changed while Apply was in progress");
            ValidateImportPublication(worker.request, worker.artifact.value());
            pending->artifactGuids.insert(result.guid);
            for (const auto &output : worker.artifact->runtimeCpuArtifacts)
                if (!output.guid.empty())
                    pending->artifactGuids.insert(output.guid);
            pending->prepareMilliseconds =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            pending->phase = PendingModelReimport::Phase::Write;
            QueueCatalogJob(m_applyWork, CatalogIoStage::Persist, [this, pending] { WriteModelReimport(*pending); });
            if (m_frameWork)
                SubmitCatalogWork(m_applyWork, managed);
            return true;
        }
    } catch (const std::exception &exception) {
        m_applyWork.DropUnsubmitted();
        result.succeeded = false;
        result.errorCode = result.databaseCommitted ? AssetMutationErrorCode::RuntimeApplyFailed
                                                    : AssetMutationErrorCode::ImportFailed;
        result.error = Utf8Diagnostic(exception.what());
        INXLOG_ERROR("Asset Apply failed for '", result.path, "': ", result.error);
    }
    pending->phase = PendingModelReimport::Phase::Complete;
    pending->writeScope.Close();
    pending->onPublished = {};
    if (pending->repairTicket) {
        BoundRegistry()->FinishMeshArtifactRepair(*pending->repairTicket, result);
    } else {
        if (result.resourceType == ResourceType::Mesh) {
            m_lastModelReimportWorkerMilliseconds = pending->workerMilliseconds;
            m_lastModelReimportPrepareMilliseconds = pending->prepareMilliseconds;
            m_lastModelReimportPersistenceMilliseconds = pending->persistenceMilliseconds;
        }
        m_finishedModelApply = FinishedModelApply{std::move(result), pending->IsDiscarded(), pending->abandoned};
    }
    m_pendingModelReimport.reset();
    return true;
}

void AssetDatabase::WriteModelReimport(PendingModelReimport &pending)
{
    auto &worker = pending.worker;
    const auto &path = worker.request.sourcePath;
    try {
        const auto started = std::chrono::steady_clock::now();
        RequireFileRevisionCurrent(path, pending.sourceRevision);
        const auto metaPath = InxResourceMeta::GetMetaFilePath(path);
        if (!(ReadMetadataRevision(path) == pending.metadataRevision))
            throw std::runtime_error("Import settings changed outside this Apply");
        auto writes = BuildImportWrites(worker.request, *worker.artifact, &pending.metadata.expectedMetadata.value(),
                                        std::move(worker.stagedTexture));
        RequireFileRevisionCurrent(path, pending.sourceRevision);
        const auto writing = std::chrono::steady_clock::now();
        pending.prepareMilliseconds += std::chrono::duration<double, std::milli>(writing - started).count();
        const auto files = PersistImportWrites(worker.request, std::move(writes), pending.writeScope);
        pending.persistenceMilliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - writing).count();
        const auto key = LexicalFilesystemPathKey(metaPath);
        const auto committed = std::find_if(
            files.begin(), files.end(), [&](const auto &file) { return LexicalFilesystemPathKey(file.path) == key; });
        if (committed == files.end())
            throw std::logic_error("Asset Apply did not persist its metadata");
        pending.committedFiles = {worker.expectedSource, {committed->state.size, committed->state.modifiedNs}, false};
    } catch (const std::exception &exception) {
        worker.error = Utf8Diagnostic(exception.what());
    } catch (...) {
        worker.error = "Asset Apply persistence raised a non-standard exception";
    }
}

void AssetDatabase::PublishModelReimport(PendingModelReimport &pending)
{
    const auto started = std::chrono::steady_clock::now();
    auto &result = pending.result;
    uint64_t previousVersion = 0;
    std::optional<float> previousScale;
    if (pending.onPublished && result.resourceType == ResourceType::Mesh) {
        if (const auto *registry = BoundRegistry()) {
            if (const auto mesh = registry->GetAsset<InxMesh>(result.guid)) {
                previousVersion = registry->GetAssetVersion(result.guid);
                previousScale = mesh->GetImportedScale();
            }
        }
    }
    result.databaseCommitted = true;
    InstallImportArtifact(result.guid, std::move(*pending.worker.artifact));
    // Listeners now see the new snapshot and may acquire its runtime artifacts.
    pending.phase = PendingModelReimport::Phase::Publish;
    FinishReimport(result, &pending.committedFiles, pending.repairTicket);
    if (!pending.repairTicket && result.resourceType == ResourceType::Mesh)
        m_lastModelReimportLivePublicationMilliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (const auto published = std::exchange(pending.onPublished, {}))
        published(result, previousVersion, previousScale);
}

bool AssetDatabase::DiscardModelReimport()
{
    AssertMutationThread("DiscardModelReimport");
    if (m_finishedModelApply) {
        m_finishedModelApply->abandoned = true;
        return false;
    }
    const auto &pending = m_pendingModelReimport;
    if (!pending || pending->repairTicket)
        return false;
    pending->abandoned = true;
    if (pending->phase == PendingModelReimport::Phase::Complete || IsDeliveringModelReimport() ||
        (pending->phase == PendingModelReimport::Phase::Write && m_applyWork.submitted))
        return false;
    pending->Discard();
    if (!m_applyWork.submitted && pending->phase == PendingModelReimport::Phase::Cook)
        pending->textureSource.reset();
    if (m_applyWork.active.empty() && pending->phase == PendingModelReimport::Phase::MetadataPlan)
        pending->metadata.sidecarRead.reset();
    if (!m_applyWork.submitted || pending->phase == PendingModelReimport::Phase::MetadataPlan ||
        pending->phase == PendingModelReimport::Phase::TexturePrepare) {
        m_applyWork.DropUnsubmitted();
        pending->FinishWorker();
    }
    return true;
}

std::vector<std::string> AssetDatabase::GetDeletionWritePaths(const std::vector<std::string> &roots) const
{
    std::vector<std::string> paths;
    std::vector<std::string> rootKeys;
    for (const auto &root : roots) {
        rootKeys.push_back(FilesystemPathKey(root));
        paths.push_back(root);
        paths.push_back(InxResourceMeta::GetMetaFilePath(root));
    }
    const auto snapshot = LoadQuerySnapshot();
    for (const auto &[guid, path] : snapshot->guidToPath) {
        const auto backing = path.substr(0, path.find("::"));
        const auto key = LexicalFilesystemPathKey(backing);
        if (std::none_of(rootKeys.begin(), rootKeys.end(),
                         [&](const auto &root) { return IsFilesystemPathKeyWithin(key, root); }))
            continue;
        paths.push_back(backing);
        paths.push_back(InxResourceMeta::GetMetaFilePath(backing));
        const auto type = snapshot->metas.at(guid)->GetResourceType();
        const auto artifact = GetRuntimeArtifactPath(guid, type);
        if (!artifact.empty())
            paths.push_back(artifact);
        if (type == ResourceType::Mesh)
            paths.push_back(GetSkinnedMeshArtifactPath(guid));
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return paths;
}

AssetMutationResult AssetDatabase::DeleteAsset(const std::string &requestedPath, const PathWriteScope &parentScope)
{
    AssertMutationThread("DeleteAsset");
    AssertNoPendingCommit("DeleteAsset");
    std::string guid = GetGuidFromPath(requestedPath);
    const auto path = guid.empty() ? ResolveFilesystemPath(requestedPath) : GetPathFromGuid(guid);
    ResourceType type = GetResourceTypeForPath(path);
    AssetMutationResult result;
    result.operation = "delete";
    result.guid = guid;
    result.path = path;
    result.resourceType = type;

    const auto deletionPaths = GetDeletionWritePaths({path});
    std::vector<std::string> delegated, independent;
    for (const auto &target : deletionPaths)
        (parentScope.Covers(target) ? delegated : independent).push_back(target);
    const auto owned = PathWriteScope::BeginMutation(delegated, {}, parentScope);
    const auto derived = PathWriteScope::BeginMutation(independent);

    if (!guid.empty()) {
        const auto sourceKey = FilesystemPathKey(path);
        const auto metaKey = FilesystemPathKey(InxResourceMeta::GetMetaFilePath(path));
        for (const auto &artifactPath : deletionPaths) {
            const auto key = FilesystemPathKey(artifactPath);
            if (key == sourceKey || key == metaKey)
                continue;
            std::error_code artifactError;
            std::filesystem::remove(ToFsPath(artifactPath), artifactError);
            if (artifactError)
                throw std::runtime_error("Failed to remove runtime CPU artifact: " + artifactError.message());
        }
    }

    // Retire catalog and runtime state only after the sidecar deletion
    // succeeds. Notifications must observe a missing GUID, not reload the
    // just-evicted payload through the old catalog.
    DeleteMetadata(path);
    if (!guid.empty()) {
        RemoveMappingByGuid(guid);
    } else {
        RemoveMappingByPath(path);
    }
    if (!guid.empty())
        m_importResults.erase(guid);
    m_fileStates.erase(FilesystemPathKey(path));
    m_assetIndexDirty = true;
    if (!guid.empty()) {
        if (auto *registry = BoundRegistry())
            registry->RemoveAsset(guid);
        m_dependencyGraph->RemoveAsset(guid);
    }
    const auto previous = LoadQuerySnapshot();
    const auto changedSubAssets = PublishQuerySnapshotForPaths({path});
    result.succeeded = true;
    result.databaseCommitted = true;
    result.changed = !guid.empty();
    result.queryGeneration = GetQueryGeneration();
    PublishModelSubAssetEvents(previous, &changedSubAssets);
    if (!guid.empty())
        m_dependencyGraph->NotifyEvent(guid, type, AssetEvent::Deleted);
    return result;
}

AssetMutationResult AssetDatabase::MoveAsset(const std::string &oldPath, const std::string &newPath,
                                             const PathWriteScope &writeScope)
{
    auto results = MoveAssetsBatch({{oldPath, newPath}}, writeScope);
    auto result = std::move(results.front());
    result.operation = "move";
    return result;
}

std::vector<AssetMutationResult>
AssetDatabase::MoveAssetsBatch(const std::vector<std::pair<std::string, std::string>> &moves,
                               const PathWriteScope &parentScope)
{
    AssertMutationThread("MoveAssetsBatch");
    AssertNoPendingCommit("MoveAssetsBatch");
    if (moves.empty())
        return {};

    struct PreparedMove
    {
        std::string oldPath;
        std::string newPath;
        std::string oldKey;
        std::string newKey;
        std::string guid;
        ResourceType resourceType = ResourceType::DefaultText;
        bool reclassifySource = false;
    };

    auto failure = [](const std::string &oldPath, const std::string &newPath, AssetMutationErrorCode code,
                      const std::string &message) {
        AssetMutationResult result;
        result.operation = "move_batch";
        result.previousPath = oldPath;
        result.path = newPath;
        result.errorCode = code;
        result.error = message;
        return std::vector<AssetMutationResult>{std::move(result)};
    };

    std::vector<PreparedMove> prepared;
    prepared.reserve(moves.size());
    std::unordered_set<std::string> sourceKeys;
    std::unordered_set<std::string> destinationKeys;
    for (const auto &[oldPath, newPath] : moves) {
        const std::string oldKey = FilesystemPathKey(oldPath);
        const std::string newKey = FilesystemPathKey(newPath);
        if (oldKey.empty() || newKey.empty() ||
            NormalizeFilesystemPathLexically(oldPath) == NormalizeFilesystemPathLexically(newPath))
            return failure(oldPath, newPath, AssetMutationErrorCode::InvalidPath,
                           "asset relocation requires two different paths");
        if (!sourceKeys.insert(oldKey).second || !destinationKeys.insert(newKey).second)
            return failure(oldPath, newPath, AssetMutationErrorCode::InvalidPath,
                           "asset relocation contains duplicate source or destination paths");
        const std::string guid = GetGuidFromPath(oldPath);
        if (guid.empty())
            return failure(oldPath, newPath, AssetMutationErrorCode::NotFound,
                           "asset relocation source has no registered GUID");
        std::error_code destinationError;
        if (!std::filesystem::exists(ToFsPath(newPath), destinationError))
            return failure(oldPath, newPath,
                           destinationError ? AssetMutationErrorCode::InvalidPath : AssetMutationErrorCode::NotFound,
                           destinationError
                               ? "asset relocation destination cannot be inspected: " + destinationError.message()
                               : "asset relocation destination must exist before notification");
        const auto destination = ResolveFilesystemPath(newPath);
        prepared.push_back(
            {GetPathFromGuid(guid), destination, oldKey, newKey, guid, GetResourceTypeForPath(destination)});
    }

    const auto isSourceOnly = [](ResourceType type) {
        return type == ResourceType::Script || type == ResourceType::DefaultText || type == ResourceType::DefaultBinary;
    };
    for (PreparedMove &move : prepared) {
        if (move.oldKey != move.newKey && sourceKeys.count(move.newKey) != 0)
            return failure(move.oldPath, move.newPath, AssetMutationErrorCode::InvalidPath,
                           "asset relocation destinations cannot overlap another source in the same batch");
        const auto occupied = m_pathToGuid.find(move.newKey);
        if (occupied != m_pathToGuid.end() && occupied->second != move.guid)
            return failure(move.oldPath, move.newPath, AssetMutationErrorCode::InvalidPath,
                           "asset relocation destination is occupied by another GUID");
        const ResourceType previousType = m_metas.at(move.guid)->GetResourceType();
        if (previousType != move.resourceType) {
            // Raw sources and scripts have no native import artifacts to
            // migrate. Rebuild their metadata for the completed rename.
            if (!isSourceOnly(previousType) || !isSourceOnly(move.resourceType))
                return failure(move.oldPath, move.newPath, AssetMutationErrorCode::UnsupportedType,
                               "asset relocation cannot change its imported resource type");
            move.reclassifySource = true;
        }
    }

    std::vector<std::string> writePaths;
    for (const auto &move : prepared)
        for (const auto &path : {move.oldPath, move.newPath}) {
            writePaths.push_back(path);
            writePaths.push_back(InxResourceMeta::GetMetaFilePath(path));
        }
    const auto writeScope = PathWriteScope::BeginMutation(writePaths, {}, parentScope);
    const auto guidToPathBefore = m_guidToPath;
    const auto pathToGuidBefore = m_pathToGuid;
    const auto metasBefore = m_metas;
    const auto fileStatesBefore = m_fileStates;
    const bool assetIndexDirtyBefore = m_assetIndexDirty;
    const auto previous = LoadQuerySnapshot();
    std::unordered_set<std::string> changedSubAssets;
    std::vector<const PreparedMove *> metadataMoved;
    metadataMoved.reserve(prepared.size());
    try {
        for (const PreparedMove &move : prepared) {
            std::optional<InxResourceMeta> replacement;
            if (move.reclassifySource) {
                AssetSource source(move.newPath);
                replacement.emplace();
                m_loaders.at(move.resourceType)->CreateMeta(source, *replacement);
                replacement->AddMetadata("guid", move.guid);
            }
            MoveMetadata(move.oldPath, move.newPath, writeScope, replacement ? &*replacement : nullptr);
            metadataMoved.push_back(&move);
            UpdateMapping(move.guid, move.newPath);
            if (move.oldKey != move.newKey)
                RemoveMappingByPath(move.oldPath);
            m_fileStates.erase(move.oldKey);
            UpdateCachedFileState(move.newPath, IsReadOnlyPath(move.newKey));
        }
        m_assetIndexDirty = true;
        std::vector<std::string> changedPaths;
        changedPaths.reserve(prepared.size() * 2);
        for (const PreparedMove &move : prepared) {
            changedPaths.push_back(move.oldPath);
            changedPaths.push_back(move.newPath);
        }
        changedSubAssets = PublishQuerySnapshotForPaths(changedPaths);
    } catch (const std::exception &exc) {
        std::string rollbackFailures;
        for (auto it = metadataMoved.rbegin(); it != metadataMoved.rend(); ++it) {
            try {
                const InxResourceMeta *original = (*it)->reclassifySource ? metasBefore.at((*it)->guid).get() : nullptr;
                MoveMetadata((*it)->newPath, (*it)->oldPath, writeScope, original);
            } catch (const std::exception &rollbackError) {
                if (!rollbackFailures.empty())
                    rollbackFailures += "; ";
                rollbackFailures += (*it)->newPath + ": " + rollbackError.what();
            }
        }
        m_guidToPath = guidToPathBefore;
        m_pathToGuid = pathToGuidBefore;
        m_metas = metasBefore;
        m_fileStates = fileStatesBefore;
        m_assetIndexDirty = assetIndexDirtyBefore || !rollbackFailures.empty();
        if (!rollbackFailures.empty())
            INXLOG_ERROR("Asset relocation failed: ", exc.what(),
                         "; metadata rollback also failed: ", rollbackFailures);
        return failure(
            prepared.front().oldPath, prepared.front().newPath, AssetMutationErrorCode::RuntimeApplyFailed,
            std::string("asset relocation batch failed: ") + exc.what() +
                (rollbackFailures.empty() ? std::string{} : "; metadata rollback failed: " + rollbackFailures));
    }

    std::vector<AssetMutationResult> results;
    results.reserve(prepared.size());
    if (auto *registry = BoundRegistry()) {
        for (const PreparedMove &move : prepared) {
            if (move.reclassifySource)
                registry->InvalidateAsset(move.guid);
            else
                registry->UpdateLoadedAssetPath(move.guid, m_guidToPath.at(move.guid));
        }
    }
    PublishModelSubAssetEvents(previous, &changedSubAssets);
    for (const PreparedMove &move : prepared) {
        m_dependencyGraph->NotifyEvent(move.guid, move.resourceType, AssetEvent::Moved);
        AssetMutationResult result;
        result.succeeded = true;
        result.databaseCommitted = true;
        result.changed = true;
        result.operation = "move_batch";
        result.guid = move.guid;
        result.path = move.newPath;
        result.previousPath = move.oldPath;
        result.resourceType = move.resourceType;
        result.queryGeneration = GetQueryGeneration();
        ApplyDocumentationTextureMovePolicy(*this, result, writeScope);
        results.push_back(std::move(result));
    }
    return results;
}

std::optional<std::string> AssetDatabase::RunImporter(const std::string &guid, const std::string &path, bool isReimport,
                                                      bool persistMetadata, const InxResourceMeta *candidateMetadata,
                                                      const AssetFileFingerprint *expectedSource,
                                                      const AtomicFileState *expectedMetadata,
                                                      const PathWriteScope &writeScope,
                                                      TextureSourceSnapshot *textureSource)
{
    if (guid.empty() || path.empty())
        throw std::invalid_argument("AssetDatabase importer request requires GUID and path");

    std::string ext = asset_formats::SourceExtension(path);
    AssetImporter *importer = m_importerRegistry.GetImporterForExtension(ext);
    if (!importer && !candidateMetadata) {
        m_importResults[guid] = {true, {}};
        return std::nullopt;
    }

    const auto metaIt = m_metas.find(guid);
    if (metaIt == m_metas.end() || !metaIt->second)
        throw std::logic_error("AssetDatabase importer request has no metadata snapshot");

    std::string error;
    try {
        ImportRequest request =
            MakeImportRequest(guid, path, isReimport, candidateMetadata ? *candidateMetadata : *metaIt->second);
        if (textureSource) {
            textureSource->OpenForCook(path);
            request.source = textureSource->source.get();
        }
        // Ordinary scripts publish only their source metadata here; their
        // compiler and dependency transaction are owned by Python.
        ImportArtifact artifact = (!importer || request.resourceType == ResourceType::Script)
                                      ? ImportArtifact(request.metadata)
                                      : (isReimport ? importer->Reimport(request) : importer->Import(request));
        if (textureSource) {
            request.source = nullptr;
            textureSource->RequireCurrent(path);
            textureSource->source.reset();
        } else if (expectedSource) {
            RequireUnchangedFingerprint(path, *expectedSource);
        }
        if (persistMetadata && !expectedMetadata)
            throw std::logic_error("Author metadata publication requires its captured input state");
        ValidateImportPublication(request, artifact);
        auto writes = BuildImportWrites(request, artifact, persistMetadata ? expectedMetadata : nullptr);
        if (textureSource)
            ClaimImportWrites(writes, persistMetadata, textureSource->storage);
        if (textureSource)
            textureSource->RequireCurrent(path);
        PersistImportWrites(request, std::move(writes), writeScope);
        InstallImportArtifact(guid, std::move(artifact));
        return std::nullopt;
    } catch (const std::exception &exception) {
        error = Utf8Diagnostic(exception.what());
    } catch (...) {
        error = "Importer raised a non-standard exception";
    }
    INXLOG_ERROR_INTERNAL("Asset import failed for '", path, "': ", error);
    return error;
}

ImportRequest AssetDatabase::MakeImportRequest(const std::string &guid, const std::string &path, bool isReimport,
                                               const InxResourceMeta &metadata) const
{
    auto request = MakeImportRequestBase(guid, path, isReimport, metadata);
    if (request.resourceType == ResourceType::Mesh)
        request.resolveTextureGuid = ModelTextureResolver(LoadQuerySnapshot());
    const auto owner = CopiedSkeletonOwner(request);
    if (!owner.empty()) {
        const auto definitionMeta = m_metas.find(owner);
        const auto sourceHash =
            SkeletonSourceHash(definitionMeta == m_metas.end() ? nullptr : definitionMeta->second.get());
        const auto result = m_importResults.find(owner);
        if (result != m_importResults.end() && !result->second.succeeded)
            throw std::invalid_argument("copied skeleton definition import failed: " + owner);
        request.skeletonDefinition = CaptureSkeletonDefinition(sourceHash, GetSkinnedMeshArtifactPath(owner), true);
    }
    return request;
}

ImportRequest AssetDatabase::MakeImportRequestBase(const std::string &guid, const std::string &path, bool isReimport,
                                                   const InxResourceMeta &metadata) const
{
    ImportRequest request;
    request.sourcePath = path;
    request.projectRoot = m_projectRoot;
    request.blenderExecutable = m_blenderExecutable;
    request.blenderExportScript = m_blenderExportScript;
    request.guid = guid;
    request.resourceType = GetResourceTypeForPath(path);
    request.metadata = metadata;
    request.metadata.AddMetadata("file_path", InxResourceMeta::NormalizeFilePath(path));
    request.isReimport = isReimport;
    return request;
}

void AssetDatabase::ValidateImportPublication(const ImportRequest &request, ImportArtifact &artifact,
                                              bool creating) const
{
    if (!creating && m_metas.find(request.guid) == m_metas.end())
        throw std::logic_error("Import publication has no registered metadata");
    ResolveImportedDependencyPathHints(artifact, m_pathToGuid, request.sourcePath);
    ValidateImportedDependencyIdentities(artifact, request.sourcePath);
    ValidateModelMaterialTargets(artifact, [this](const std::string &dependency) { return GetMetaByGuid(dependency); });
}

void AssetDatabase::StageTextureArtifact(WorkerImport &item, std::shared_ptr<FrameCpuStorageClaim> storage)
{
    const auto &request = item.request;
    auto writes = TakeRuntimeArtifactWrites(item.artifact->runtimeCpuArtifacts, request.guid, request.resourceType,
                                            request.projectRoot);
    if (writes.size() != 1 || writes.front().content.capacity() > storage->Bytes())
        throw std::logic_error("texture import output exceeded its admitted CPU storage");
    auto &write = writes.front();
    storage->ReduceTo(write.content.capacity());
    write.preclaimedStorage = std::move(storage);
    item.stageWrite = DocumentTransaction::Stage(request.projectRoot, write);
    item.stagedTexture.emplace(std::move(write));
}

std::vector<DocumentTransactionEntry>
AssetDatabase::BuildImportWrites(const ImportRequest &request, ImportArtifact &artifact,
                                 const AtomicFileState *expectedMetadata,
                                 std::optional<DocumentTransactionEntry> stagedTexture)
{
    std::vector<DocumentTransactionEntry> writes;
    writes.reserve(1 + artifact.runtimeCpuArtifacts.size());
    if (expectedMetadata) {
        writes.push_back({InxResourceMeta::GetMetaFilePath(request.sourcePath),
                          artifact.metadata.SerializeDocumentPortable(request.projectRoot).dump(4) + "\n",
                          *expectedMetadata});
    }
    if (stagedTexture) {
        writes.push_back(std::move(*stagedTexture));
    } else {
        auto runtimeArtifactWrites = TakeRuntimeArtifactWrites(artifact.runtimeCpuArtifacts, request.guid,
                                                               request.resourceType, request.projectRoot);
        for (auto &runtimeArtifactWrite : runtimeArtifactWrites)
            writes.push_back(std::move(runtimeArtifactWrite));
    }
    return writes;
}

std::vector<DocumentTransactionFileState>
AssetDatabase::PersistImportWrites(const ImportRequest &request, std::vector<DocumentTransactionEntry> writes,
                                   const PathWriteScope &writeScope) const
{
    if (writes.empty())
        return {};
    if (IsFilesystemPathWithin(request.sourcePath, m_projectRoot) ||
        std::all_of(writes.begin(), writes.end(),
                    [&](const auto &write) { return IsFilesystemPathWithin(write.path, m_projectRoot); })) {
        return DocumentTransaction::Commit(m_projectRoot, m_assetTransactionJournalPath, std::move(writes),
                                           {m_assetIndexPath}, writeScope)
            .committedFileStates;
    }

    std::vector<PathWriteScope> outputScopes;
    for (const auto &write : writes)
        outputScopes.push_back(
            PathWriteScope::BeginWrite({write.path}, writeScope.Covers(write.path) ? writeScope : PathWriteScope{}));
    outputScopes.push_back(PathWriteScope::BeginWrite(
        {m_assetIndexPath}, writeScope.Covers(m_assetIndexPath) ? writeScope : PathWriteScope{}));
    std::vector<DocumentTransactionFileState> files;
    files.reserve(writes.size());
    for (auto &write : writes) {
        const std::filesystem::path parent = ToFsPath(write.path).parent_path();
        if (!parent.empty()) {
            std::error_code directoryError;
            std::filesystem::create_directories(NativeFilePath(parent), directoryError);
            if (directoryError)
                throw std::runtime_error("Failed to create external import target directory: " +
                                         directoryError.message());
        }
        DocumentWriteOptions options;
        options.expectedFileState = write.expectedFileState;
        options.preclaimedStorage = std::move(write.preclaimedStorage);
        if (writeScope.Covers(write.path))
            options.writeScope = writeScope;
        auto ticket = DocumentStore::Instance().Submit(write.path, std::move(write.content), options);
        ticket->Wait();
        const auto state = ticket->GetCommittedFileState().value();
        files.push_back({std::move(write.path), state});
    }
    std::error_code indexError;
    std::filesystem::remove(ToFsPath(m_assetIndexPath), indexError);
    if (indexError)
        throw std::runtime_error("Failed to invalidate AssetIndex after external import: " + indexError.message());
    return files;
}

void AssetDatabase::InstallImportArtifact(const std::string &guid, ImportArtifact artifact)
{
    if (artifact.dependenciesAuthoritative) {
        const std::unordered_set<std::string> dependencies(artifact.dependencies.begin(), artifact.dependencies.end());
        m_dependencyGraph->SetAssetDependencies(guid, dependencies);
    }
    m_metas.at(guid) = std::make_shared<InxResourceMeta>(std::move(artifact.metadata));
    m_importResults[guid] = {true, {}};
}

} // namespace infernux
