/**
 * @file AssetDatabaseRefresh.cpp
 * @brief Asynchronous directory scan, CatalogWork scheduler, Refresh commit state machine, and index builders.
 */

#include "AssetDatabaseInternal.h"

#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <function/scene/SceneManager.h>

#include <charconv>
#include <iterator>
#ifndef INX_PLATFORM_WINDOWS
#include <signal.h>
#endif

namespace infernux
{
namespace
{
bool IsOrphanedAtomicTempFile(const std::filesystem::path &path) noexcept
{
    if (!IsAtomicTemporaryPath(path))
        return false;
    const std::string name = FromFsPath(path.filename());
    constexpr std::string_view marker = ".inx-tmp.";
    const auto pos = name.rfind(marker);
    if (pos == std::string::npos)
        return false;
    const size_t pidBegin = pos + marker.size();
    const size_t pidEnd = name.find('.', pidBegin);
    if (pidEnd == std::string::npos || pidEnd == pidBegin)
        return false;
    uint64_t ownerPid = 0;
    const auto [ptr, ec] = std::from_chars(name.data() + pidBegin, name.data() + pidEnd, ownerPid);
    if (ec != std::errc{} || ptr != name.data() + pidEnd || ownerPid == 0)
        return false;
#ifdef INX_PLATFORM_WINDOWS
    if (ownerPid == ::GetCurrentProcessId())
        return false;
    HANDLE proc = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(ownerPid));
    if (!proc) {
        return ::GetLastError() == ERROR_INVALID_PARAMETER;
    }
    DWORD exitCode = 0;
    const bool alive = ::GetExitCodeProcess(proc, &exitCode) && exitCode == STILL_ACTIVE;
    ::CloseHandle(proc);
    return !alive;
#else
    if (static_cast<pid_t>(ownerPid) == ::getpid())
        return false;
    return ::kill(static_cast<pid_t>(ownerPid), 0) != 0 && errno == ESRCH;
#endif
}
} // namespace

AssetDatabase::AssetScanRequest AssetDatabase::CaptureScanRequest() const
{
    AssetScanRequest request;
    request.assetIndexPath = m_assetIndexPath;
    request.transactionJournalPath = m_assetTransactionJournalPath;
    request.projectRoot = m_projectRoot;
    request.normalizedProjectRoot = FilesystemPathKey(m_projectRoot);
    request.expectedQueryGeneration = m_queryGeneration;
    if (!m_assetsRoot.empty())
        request.roots.push_back({m_assetsRoot, false});
    for (const auto &extra : m_extraScanRoots) {
        request.roots.push_back(
            {extra, m_readOnlyScanRoots.find(FromFsPath(ToFsPath(extra))) != m_readOnlyScanRoots.end()});
    }
    return request;
}

AssetIndexRoots AssetDatabase::CaptureScanRootIdentity() const
{
    AssetIndexRoots roots;
    for (const auto &root : CaptureScanRequest().roots)
        roots.emplace_back(LexicalFilesystemPathKey(root.path), root.readOnly);
    return roots;
}

AssetDatabase::AssetScanArtifact AssetDatabase::BuildScanArtifact(const AssetScanRequest &request)
{
    const auto started = std::chrono::steady_clock::now();
    AssetScanArtifact artifact;
    artifact.producerThread = std::this_thread::get_id();
    try {
        const bool loadedIndex = artifact.index.Load(request.assetIndexPath, request.normalizedProjectRoot);
        (void)loadedIndex;
    } catch (const std::exception &error) {
        artifact.diagnostics.push_back(std::string("discarded invalid AssetIndex: ") + error.what());
        artifact.index.Reset(request.normalizedProjectRoot);
    }

    // Startup recovery owns journaled siblings. Find abandoned private texture
    // writes by their journal and process ownership. A restored index can
    // coexist with files left by an earlier interrupted refresh.
    std::error_code stageError;
    if (!std::filesystem::exists(ToFsPath(request.transactionJournalPath), stageError) && !stageError) {
        const auto directory = ToFsPath(request.projectRoot) / "Library" / "Artifacts" / "Texture";
        const auto textureStages = std::filesystem::weakly_canonical(directory, stageError);
        if (!stageError && IsFilesystemPathWithin(FromFsPath(textureStages), request.projectRoot, false)) {
            constexpr std::string_view prefix = ".inx-stage.inx-tmp.";
            for (auto entry = std::filesystem::directory_iterator(textureStages, stageError);
                 !stageError && entry != std::filesystem::directory_iterator(); entry.increment(stageError)) {
                const auto path = entry->path();
                if (FromFsPath(path.filename()).compare(0, prefix.size(), prefix) != 0)
                    continue;
                std::error_code typeError;
                if (std::filesystem::is_regular_file(entry->symlink_status(typeError)) && !typeError &&
                    IsOrphanedAtomicTempFile(path))
                    artifact.orphanedTempFiles.push_back(FromFsPath(path));
            }
        }
    }

    artifact.files.reserve(artifact.index.Size());
    const std::string normalizedIndexPath = FilesystemPathKey(request.assetIndexPath);
    std::unordered_set<std::string> observedPaths;
    std::unordered_map<std::string, AssetFileFingerprint> metadataFingerprints;
    metadataFingerprints.reserve(artifact.index.Size());
    for (const auto &scanRoot : request.roots) {
        const std::filesystem::path rootPath = ToFsPath(scanRoot.path);
        if (!std::filesystem::exists(rootPath)) {
            artifact.diagnostics.push_back("scan root does not exist: " + scanRoot.path);
            continue;
        }

        std::unordered_set<std::string> visitedCanonicalDirs;
        {
            std::error_code rootEc;
            const auto canonicalRoot = std::filesystem::weakly_canonical(rootPath, rootEc);
            if (!rootEc)
                visitedCanonicalDirs.insert(FoldFilesystemPathCase(FromFsPath(canonicalRoot)));
        }

        for (auto iterator = std::filesystem::recursive_directory_iterator(
                 rootPath, std::filesystem::directory_options::skip_permission_denied);
             iterator != std::filesystem::recursive_directory_iterator(); ++iterator) {
            const auto &entry = *iterator;
            const std::filesystem::path filePath = entry.path();
            std::error_code symEc;
            if (entry.is_symlink(symEc) && !symEc) {
                std::error_code targetEc;
                const auto resolvedTarget = std::filesystem::weakly_canonical(filePath, targetEc);
                if (targetEc) {
                    if (entry.is_directory(symEc))
                        iterator.disable_recursion_pending();
                    continue;
                }
                const std::string resolvedKey = FoldFilesystemPathCase(FromFsPath(resolvedTarget));
                // Prevent NTFS junction / symlink directory cycles and block writable
                // scans from escaping the project root to write external .meta sidecars.
                if (!scanRoot.readOnly && !request.normalizedProjectRoot.empty() &&
                    !IsFilesystemPathKeyWithin(resolvedKey, request.normalizedProjectRoot, true)) {
                    if (entry.is_directory(symEc))
                        iterator.disable_recursion_pending();
                    continue;
                }
                if (entry.is_directory(symEc) && !visitedCanonicalDirs.insert(resolvedKey).second) {
                    iterator.disable_recursion_pending();
                    continue;
                }
            } else if (entry.is_directory(symEc) && !symEc) {
                visitedCanonicalDirs.insert(LexicalFilesystemPathKey(FromFsPath(filePath)));
            }
            // Collect orphaned atomic temporary files before filtering ignored import paths.
            if (!scanRoot.readOnly) {
                std::error_code regEc;
                if (entry.is_regular_file(regEc) && !regEc && IsOrphanedAtomicTempFile(filePath)) {
                    artifact.orphanedTempFiles.push_back(FromFsPath(filePath));
                    continue;
                }
            }
            if (IsIgnoredImportPath(filePath)) {
                if (entry.is_directory(symEc))
                    iterator.disable_recursion_pending();
                continue;
            }
            std::error_code typeError;
            if (!entry.is_regular_file(typeError) || typeError)
                continue;

            const std::string path = FromFsPath(filePath);
            if (filePath.extension() == ".tmp") {
                if (!scanRoot.readOnly)
                    artifact.orphanedTempFiles.push_back(path);
                continue;
            }
            if (filePath.extension() == ".meta") {
                if (!scanRoot.readOnly) {
                    AssetFileFingerprint fingerprint;
                    if (ReadFingerprint(entry, fingerprint)) {
                        std::filesystem::path sourcePath = filePath;
                        sourcePath.replace_extension();
                        metadataFingerprints[LexicalFilesystemPathKey(FromFsPath(sourcePath))] = fingerprint;
                    }
                }
                continue;
            }

            const std::string normalizedPath = FilesystemPathKey(path);
            if (normalizedPath == normalizedIndexPath)
                continue;
            if (!observedPaths.insert(normalizedPath).second)
                throw std::runtime_error("asset appears in overlapping scan roots: " + path);

            AssetScanFile scanned;
            scanned.path = path;
            scanned.normalizedPath = normalizedPath;
            scanned.readOnly = scanRoot.readOnly;
            if (!ReadFingerprint(entry, scanned.source))
                continue;
            // Writable assets inherit their GUID from their metadata. Only
            // read-only roots derive a GUID from the source's relative path.
            if (scanRoot.readOnly && !TryMakeRelativeFilesystemPath(path, scanRoot.path, scanned.identityKey))
                scanned.identityKey = FromFsPath(filePath.filename());
            artifact.files.push_back(std::move(scanned));
        }
    }

    const auto projectPath = ToFsPath(request.projectRoot);
    const auto rootKeyPath = ToFsPath(request.normalizedProjectRoot);
    for (auto &file : artifact.files) {
        if (!file.readOnly) {
            const auto metadata = metadataFingerprints.find(LexicalFilesystemPathKey(file.path));
            if (metadata == metadataFingerprints.end())
                continue;
            file.meta = metadata->second;
        }
        const auto *indexed = artifact.index.Find(file.normalizedPath);
        file.reusableIndexEntry =
            indexed && indexed->source == file.source && indexed->meta == file.meta &&
            indexed->readOnly == file.readOnly && indexed->importSucceeded && (file.readOnly || file.meta.size > 0) &&
            HasCurrentShaderSourceMetadata(indexed->metadata, file.path) &&
            HasCurrentBuiltinTextureMetadata(indexed->metadata, file.path, file.readOnly) &&
            HasCurrentIndexedPluginPageTextureMetadata(indexed->metadata, file.normalizedPath, rootKeyPath) &&
            HasReusableRuntimeArtifact(*indexed, indexed->resourceType, projectPath);
    }

    std::sort(artifact.files.begin(), artifact.files.end(), [](const AssetScanFile &left, const AssetScanFile &right) {
        return left.normalizedPath < right.normalizedPath;
    });
    std::sort(artifact.orphanedTempFiles.begin(), artifact.orphanedTempFiles.end());
    artifact.scanMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return artifact;
}

void AssetDatabase::QueueCatalogWork(CatalogWork &work, CatalogIoStage stage, uint32_t count, CatalogWork::Factory make,
                                     CatalogWork::StoragePlan storagePlan)
{
    work = {};
    work.stage = stage;
    work.count = count;
    if (!count)
        return;
    work.make = std::move(make);
    if (storagePlan) {
        work.waiting.reserve(count);
        for (uint32_t index = 0; index < count; ++index)
            work.waiting.emplace_back(storagePlan(index), index);
        // Smaller work can use the current capacity without polling every
        // request when a large document is waiting.
        std::sort(work.waiting.rbegin(), work.waiting.rend());
    }
    if (!m_frameWork)
        SubmitCatalogWork(work, false);
}

void AssetDatabase::QueueCatalogJob(CatalogWork &work, CatalogIoStage stage, JobSystem::JobFn job)
{
    QueueCatalogWork(work, stage, 1, [job = std::move(job)](uint32_t, auto) mutable { return std::move(job); });
}

void AssetDatabase::QueueMetadataRead(CatalogWork &work, CatalogIoStage stage, WorkerMetadataPrepare &item,
                                      std::function<void(std::shared_ptr<FrameCpuStorageClaim>)> read)
{
    CatalogWork::StoragePlan plan;
    if (m_frameWork)
        plan = [&item](uint32_t) { return item.SidecarWorkspace(); };
    QueueCatalogWork(
        work, stage, 1,
        [this, &item, read = std::move(read)](uint32_t, auto storage) mutable {
            if (m_frameWork)
                RequireMetadataStorage(item, storage);
            return [read = std::move(read), storage = std::move(storage)]() mutable { read(std::move(storage)); };
        },
        std::move(plan));
}

void AssetDatabase::QueueMetadataPreparationStep(CatalogWork &work, std::shared_ptr<WorkerMetadataPrepare> item)
{
    auto *read = item->sidecarRead.get();
    if (!read) {
        QueueCatalogJob(work, CatalogIoStage::MetadataPlan, [item] { PlanMetadataRead(*item, kMetadataPlanRange); });
        return;
    }
    const auto &revision = item->sidecarRevision.value();
    if (read->scan.offset == revision.data.size) {
        QueueCatalogJob(work, CatalogIoStage::MetadataDecode, [item] {
            auto capture = std::move(item->sidecarRead);
            const auto path = InxResourceMeta::GetMetaFilePath(item->file.path);
            try {
                if (!IsFileRevisionCurrent(ToFsPath(path), item->sidecarRevision.value()))
                    throw std::runtime_error("metadata source changed before decoding: " + path);
                if (sizeof(MetadataInput) + capture->scan.shape.Workspace() > item->sidecarWorkingBytes)
                    throw std::runtime_error("metadata content changed beyond its admitted workspace: " + path);
                std::optional<MetadataMatch> match;
                if (item->publishedSidecar)
                    match.emplace(MetadataMatch{*item->publishedSidecar, *item->sidecarProjectRoot});
                const auto *begin = capture->normalized.get();
                auto metadata =
                    DecodeMetadataDocument(nlohmann::json::parse(begin, begin + capture->written, nullptr, false), path,
                                           match ? &*match : nullptr);
                item->expectedMetadata = capture->state;
                item->skipSidecarChange = match && match->equal;
                if (!item->skipSidecarChange)
                    item->decodedSidecar = std::make_unique<InxResourceMeta>(std::move(metadata));
            } catch (const std::exception &error) {
                item->error = Utf8Diagnostic(error.what());
            }
            item->sidecarPlanned = true;
        });
        return;
    }
    const auto windowBytes = std::make_shared<uint64_t>(0);
    const auto bytes = read->storage ? 0 : item->SidecarWorkspace() + read->normalizedBytes;
    QueueCatalogWork(
        work, CatalogIoStage::MetadataCapture, 1,
        [this, item, windowBytes](uint32_t, auto storage) {
            if (!item->sidecarRead->storage)
                RequireMetadataStorage(*item, storage, item->sidecarRead->normalizedBytes);
            return [item, window = *windowBytes, storage = std::move(storage)]() mutable {
                auto &capture = *item->sidecarRead;
                if (storage)
                    capture.storage = std::move(storage);
                try {
                    if (item->error.empty()) {
                        capture.Capture(InxResourceMeta::GetMetaFilePath(item->file.path),
                                        item->sidecarRevision.value(), window);
                        return;
                    }
                } catch (const std::exception &error) {
                    item->error = Utf8Diagnostic(error.what());
                }
                item->sidecarRead.reset();
                item->sidecarPlanned = true;
            };
        },
        [bytes](uint32_t) { return bytes; });
    work.selectFileWindow = [this, windowBytes, remaining = revision.data.size - read->scan.offset,
                             rate = read->bytesPerNanosecond](bool managed) {
        const auto allowance =
            managed ? m_frameWork->ResourceRemaining(FrameWorkResource::Io) : (std::numeric_limits<uint64_t>::max)();
        const auto window = detail::PlanFileIoWindow(remaining, allowance, rate);
        *windowBytes = window.bytes;
        return window.prediction;
    };
}

void AssetDatabase::DrainMetadataCapture(CatalogWork &work, const std::shared_ptr<WorkerMetadataPrepare> &item)
{
    if (work.stage != CatalogIoStage::MetadataCapture && work.stage != CatalogIoStage::MetadataDecode)
        return;
    WaitForCatalogWork(work);
    while (item->sidecarRead && item->sidecarRead->storage) {
        if (work.Complete())
            QueueMetadataPreparationStep(work, item);
        SubmitCatalogWork(work, false, true);
        WaitForCatalogWork(work);
    }
}

FrameWorkResource AssetDatabase::CatalogStageResource(CatalogIoStage stage)
{
    return stage == CatalogIoStage::MetadataDecode ? FrameWorkResource::Cpu : FrameWorkResource::Io;
}

bool AssetDatabase::CanSubmitCatalogStage(CatalogIoStage stage, std::optional<uint64_t> prediction) const
{
    const auto &jobs = JobSystem::Get();
    const auto workers = (std::max)(jobs.GetWorkerCount(), 1u);
    const auto limit = jobs.GetDomainConcurrency(JobDomain::Asset);
    const auto slots = limit ? (std::min)(workers, limit) : workers;
    return m_refreshWork.active.size() + m_applyWork.active.size() + m_watcherWork.active.size() +
                   m_runtimeCatalogWork.active.size() <
               slots &&
           m_frameWork->CanAdmitResource(CatalogStageResource(stage),
                                         prediction.value_or(m_catalogIoCosts[static_cast<size_t>(stage)]), true);
}

bool AssetDatabase::CanSubmitCatalogWork(const CatalogWork &work) const
{
    if (work.submitted == work.count ||
        !CanSubmitCatalogStage(work.stage,
                               work.selectFileWindow ? std::optional(work.selectFileWindow(true)) : std::nullopt))
        return false;
    const auto bytes = work.waiting.empty() ? 0 : work.waiting.back().first;
    return !bytes || bytes > m_frameWork->CpuStorageLimit() || m_frameWork->CanReserveCpuStorage(bytes);
}

bool AssetDatabase::SubmitCatalogWork(CatalogWork &work, bool managed, bool drain)
{
    const auto first = work.submitted;
    if (first == work.count)
        return false;
    const auto prediction =
        work.selectFileWindow ? work.selectFileWindow(managed) : m_catalogIoCosts[static_cast<size_t>(work.stage)];
    if (managed && !CanSubmitCatalogStage(work.stage, prediction))
        return false;
    if (!managed && work.waiting.empty())
        work.active.reserve(work.active.size() + work.count - first);
    const bool importFrontier = &work == &m_refreshWork && work.stage == CatalogIoStage::Cook;
    do {
        uint32_t index = work.submitted;
        std::shared_ptr<FrameCpuStorageClaim> storage;
        auto selected = work.waiting.end();
        if (!work.waiting.empty()) {
            const auto smallest = std::prev(work.waiting.end());
            selected = smallest;
            const auto limit = smallest->first ? m_frameWork->CpuStorageLimit() : 0;
            if (importFrontier && smallest->first) {
                // Give the largest available cook a head start without evicting resident assets for it.
                const auto available = limit - std::min(limit, m_frameWork->CpuStorageBytes());
                const auto fit = std::lower_bound(work.waiting.begin(), work.waiting.end(), available,
                                                  [](const auto &claim, uint64_t bytes) {
                                                      return claim.first > bytes;
                                                  });
                if (fit != work.waiting.end()) {
                    // Equal claims are sorted by descending index; admit the earliest item.
                    selected = std::prev(std::upper_bound(fit, work.waiting.end(), fit->first,
                                                         [](uint64_t bytes, const auto &claim) {
                                                             return bytes > claim.first;
                                                         }));
                }
            }
            const auto bytes = selected->first;
            if (bytes && bytes <= limit) {
                storage = m_frameWork->TryReserveCpuStorage(bytes);
                if (!storage && selected != smallest) {
                    // Capacity can change after choosing a fit. Retain the ordinary admission path.
                    selected = smallest;
                    storage = m_frameWork->TryReserveCpuStorage(selected->first);
                }
                // A synchronous drain cannot wait for unrelated work to release capacity.
                if (!storage && (!drain || !work.active.empty()))
                    break;
            }
            index = selected->second;
        }
        if (work.active.size() == work.active.capacity())
            work.active.reserve(work.active.size() * 2 + 1);
        auto elapsed = std::make_shared<uint64_t>(0);
        auto &jobs = JobSystem::Get();
        const auto resource = CatalogStageResource(work.stage);
        auto job = jobs.Schedule(
            [task = work.make(index, std::move(storage)), elapsed] {
                const auto started = std::chrono::steady_clock::now();
                const auto measure = MakeScopeExit([&] {
                    *elapsed = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started)
                            .count());
                });
                task();
            },
            JobDomain::Asset, managed ? JobPriority::Low : JobPriority::Normal,
            jobs.IsInline() || resource == FrameWorkResource::Cpu ? JobAffinity::AnyThread : detail::IoJobAffinity);
        CatalogWork::Receipt receipt{std::move(job), std::move(elapsed)};
        if (managed) {
            receipt.frame = m_frameWork->Opportunity();
            receipt.grant = m_frameWork->RecordAcceptedResource(resource, prediction);
        }
        work.active.push_back(std::move(receipt));
        if (selected != work.waiting.end())
            work.waiting.erase(selected);
        ++work.submitted;
    } while (!managed && work.submitted < work.count);
    if (work.submitted == work.count)
        work.DropUnsubmitted();
    return work.submitted != first;
}

void AssetDatabase::ObserveCatalogWork(CatalogWork &work) noexcept
{
    const auto remaining = std::remove_if(work.active.begin(), work.active.end(), [&](const auto &receipt) {
        if (!receipt.job.IsComplete())
            return false;
        const auto actual = *receipt.elapsed;
        if (actual)
            m_catalogIoCosts[static_cast<size_t>(work.stage)] = actual;
        if (m_frameWork)
            m_frameWork->ObserveResource(CatalogStageResource(work.stage), actual, receipt.frame, receipt.grant);
        return true;
    });
    work.active.erase(remaining, work.active.end());
}

void AssetDatabase::WaitForCatalogWork(CatalogWork &work) noexcept
{
    for (const auto &receipt : work.active) {
        if (!receipt.job.IsComplete()) {
            if (JobSystem::IsAvailable())
                JobSystem::Get().WaitPassiveCompletion(receipt.job);
            else
                INXLOG_ERROR("AssetDatabase pending work outlived JobSystem");
        }
    }
    ObserveCatalogWork(work);
}

FrameWorkSource AssetDatabase::GetCatalogWorkSource(FrameWorkOwner &owner)
{
    m_frameWork = &owner;
    FrameWorkSource source;
    source.observe = source.refresh = [this] {
        ObserveCatalogWork(m_refreshWork);
        ObserveCatalogWork(m_applyWork);
        ObserveCatalogWork(m_watcherWork);
        ObserveCatalogWork(m_runtimeCatalogWork);
    };
    source.describe = [this] {
        FrameWorkFacts facts;
        const bool early = !m_frameWork->IsLate();
        const bool refresh = m_pendingAssetScan || m_pendingRefreshCommit;
        const bool deferStartupRefreshForPlay =
            m_isStartupRefresh && SceneManager::Instance().IsPlaying() && !SceneManager::Instance().IsPaused();
        // Owner transitions must run before rendering. Job submission uses the late allowance.
        bool advanceRefresh = !deferStartupRefreshForPlay && refresh &&
                              (early ? m_refreshWork.Complete() : CanSubmitCatalogWork(m_refreshWork));
        if (advanceRefresh && early && m_pendingRefreshCommit &&
            m_pendingRefreshCommit->phase == PendingRefreshCommit::Phase::Import) {
            const auto &state = *m_pendingRefreshCommit;
            advanceRefresh = AreImportWaveWritesComplete(state);
        }
        if (advanceRefresh && early && m_pendingRefreshCommit &&
            m_pendingRefreshCommit->phase == PendingRefreshCommit::Phase::MetadataOutputStage)
            advanceRefresh = AreMetadataOutputsComplete(*m_pendingRefreshCommit);
        const bool advanceApply = (!early || m_applyWork.Complete()) && CanAdvanceModelReimport();
        const bool advanceWatcher = (!early || m_watcherWork.Complete() || IsWatcherMetadataWaiting()) &&
                                    CanAdvanceWatcherImport();
        const bool advanceRuntimeCatalog = !early && CanSubmitCatalogWork(m_runtimeCatalogWork);
        facts.pending = refresh || !m_refreshWork.Complete() || IsModelReimportPending() || IsWatcherImportPending() ||
                        !m_runtimeCatalogWork.Complete();
        facts.workerBusy = !m_refreshWork.active.empty() || !m_applyWork.active.empty() ||
                           !m_watcherWork.active.empty() || !m_runtimeCatalogWork.active.empty();
        facts.observe = facts.workerBusy;
        const CatalogWork *selected = nullptr;
        if (advanceRefresh || advanceApply) {
            const bool apply = advanceApply && (m_preferApply || !advanceRefresh);
            facts.host = {static_cast<uint64_t>(apply), 0, true, early};
            selected = apply ? &m_applyWork : &m_refreshWork;
        } else if (advanceWatcher) {
            facts.host = {3, 0, true, early};
            selected = &m_watcherWork;
        } else if (advanceRuntimeCatalog) {
            facts.host = {2, 0, true, false};
            selected = &m_runtimeCatalogWork;
        }
        facts.ioReady = selected && !early && CatalogStageResource(selected->stage) == FrameWorkResource::Io;
        return facts;
    };
    source.advance = [this](bool, uint64_t token) {
        if (token == 3)
            return AdvanceWatcherImport(true);
        if (token == 2)
            return SubmitCatalogWork(m_runtimeCatalogWork, true);
        const bool apply = token != 0;
        m_preferApply = !apply;
        if (apply)
            return AdvanceModelReimport(true);
        try {
            return AdvanceRefresh(true);
        } catch (...) {
            m_refreshFailure = std::current_exception();
            m_pendingAssetScan.reset();
            m_pendingRefreshCommit.reset();
            m_refreshWork.DropUnsubmitted();
            return true;
        }
    };
    return source;
}

void AssetDatabase::BeginRefresh()
{
    m_isStartupRefresh = false;
    QueueRefreshScan(false);
}

void AssetDatabase::BeginEditorStartupRefresh()
{
    m_isStartupRefresh = true;
    m_startupRescanUsed = false;
    QueueRefreshScan(true);
}

std::vector<ShaderDiagnostic> AssetDatabase::TakeEditorStartupShaderDiagnostics()
{
    AssertMutationThread("TakeEditorStartupShaderDiagnostics");
    return std::exchange(m_editorStartupShaderDiagnostics, {});
}

void AssetDatabase::QueueRefreshScan(bool allowShaderDrafts)
{
    AssertMutationThread("BeginRefresh");
    AssertNoPendingCommit("BeginRefresh");
    if (m_pendingAssetScan || !m_refreshWork.Complete() || m_refreshFailure)
        throw std::logic_error("AssetDatabase refresh is already pending");
    if (!JobSystem::IsAvailable())
        throw std::logic_error("AssetDatabase asynchronous refresh requires JobSystem");

    AssetScanRequest request = CaptureScanRequest();
    auto state = std::make_shared<PendingAssetScan>(request.expectedQueryGeneration, allowShaderDrafts);
    m_pendingAssetScan = state;
    try {
        QueueCatalogJob(m_refreshWork, CatalogIoStage::Scan, [state, request = std::move(request)] {
            try {
                state->artifact = BuildScanArtifact(request);
            } catch (...) {
                state->failure = std::current_exception();
            }
        });
    } catch (...) {
        m_pendingAssetScan.reset();
        m_refreshWork.DropUnsubmitted();
        throw;
    }
}

bool AssetDatabase::TryCommitRefresh()
{
    AssertMutationThread("TryCommitRefresh");
    RethrowRefreshFailure();
    if (m_frameWork && m_frameWork->IsActive())
        return !IsRefreshPending();
    (void)AdvanceRefresh(false);
    return !IsRefreshPending();
}

void AssetDatabase::RethrowRefreshFailure()
{
    if (auto failure = std::exchange(m_refreshFailure, {}))
        std::rethrow_exception(failure);
}

bool AssetDatabase::AdvanceRefresh(bool managed, bool drain)
{
    ObserveCatalogWork(m_refreshWork);
    if (!m_refreshWork.Complete()) {
        const bool importing = m_pendingRefreshCommit &&
                               m_pendingRefreshCommit->phase == PendingRefreshCommit::Phase::Import;
        try {
            if (!managed && m_pendingRefreshCommit) {
                if (importing)
                    ServiceImportWaveWrites(*m_pendingRefreshCommit, drain);
                else if (m_refreshWork.active.empty() &&
                         m_pendingRefreshCommit->phase == PendingRefreshCommit::Phase::MetadataOutputStage)
                    ServiceMetadataOutputs(*m_pendingRefreshCommit, drain);
            }
            const bool stageModels = importing && drain && m_pendingRefreshCommit->coldModelStaging;
            if (stageModels && m_refreshWork.active.empty())
                (void)ObserveColdModelStages(*m_pendingRefreshCommit, true);
            const bool submitted = SubmitCatalogWork(m_refreshWork, managed, drain);
            if (stageModels)
                StageColdModelTextures(*m_pendingRefreshCommit);
            return submitted;
        } catch (...) {
            if (importing) {
                m_pendingRefreshCommit.reset();
                m_isStartupRefresh = false;
                m_refreshWork.DropUnsubmitted();
            }
            throw;
        }
    }
    if (!m_pendingAssetScan && !m_pendingRefreshCommit)
        return false;
    (void)CommitReadyRefresh(managed, drain);
    return true;
}

bool AssetDatabase::CommitReadyRefresh(bool managed, bool drain)
{
    if (m_pendingRefreshCommit) {
        const auto state = m_pendingRefreshCommit;
        try {
            if (state->phase == PendingRefreshCommit::Phase::MetadataPlan ||
                state->phase == PendingRefreshCommit::Phase::SidecarPlan) {
                auto &plans = state->metadataPlans;
                plans.erase(std::remove_if(plans.begin(), plans.end(),
                                           [&](uint32_t index) { return state->workerMetadata[index].sidecarPlanned; }),
                            plans.end());
                if (!plans.empty()) {
                    QueueRefreshMetadataPlan(state);
                    return false;
                }
                const bool adopting = state->phase == PendingRefreshCommit::Phase::SidecarPlan;
                QueueRefreshMetadata(state, adopting);
                state->phase = adopting ? PendingRefreshCommit::Phase::MetadataPublish
                                        : PendingRefreshCommit::Phase::MetadataPrepare;
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataPrepare) {
                state->phase = PendingRefreshCommit::Phase::MetadataMerge;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataMerge) {
                (void)ContinuePendingMetadataMerge(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::SidecarCreate) {
                for (const auto index : state->metadataPublications) {
                    if (state->workerMetadata[index].adoptingSidecar) {
                        state->metadataAdoptions.push_back(index);
                        state->metadataPlans.push_back(static_cast<uint32_t>(index));
                    }
                }
                if (!state->metadataPlans.empty()) {
                    state->phase = PendingRefreshCommit::Phase::SidecarPlan;
                    QueueRefreshMetadataPlan(state);
                    return false;
                }
                state->phase = PendingRefreshCommit::Phase::MetadataPublish;
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataPublish) {
                (void)ContinuePendingMetadataPublish(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::ImportPrepare) {
                (void)ContinuePendingImportPrepare(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::Import) {
                if (!FinishImportWave(*state, managed, drain) || BeginNextImportWave(state))
                    return false;
                if (state->coldModelStaging && !ObserveColdModelStages(*state, drain))
                    return false;
                state->phase = PendingRefreshCommit::Phase::ImportMerge;
            }
            if (state->phase == PendingRefreshCommit::Phase::ImportMerge) {
                (void)ContinuePendingImportMerge(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataOutputPlan) {
                QueueRefreshMetadataOutput(state, PendingRefreshCommit::Phase::MetadataOutputMeasure);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataOutputMeasure) {
                for (const auto &output : state->metadataOutputs)
                    if (output.failure)
                        std::rethrow_exception(output.failure);
                state->metadataOutputs.erase(std::remove_if(state->metadataOutputs.begin(),
                                                            state->metadataOutputs.end(),
                                                            [](const auto &output) { return !output.bytes; }),
                                             state->metadataOutputs.end());
                if (state->metadataOutputs.empty())
                    BeginRefreshMetadataTransaction(state);
                else
                    QueueRefreshMetadataOutput(state, PendingRefreshCommit::Phase::MetadataOutputStage);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataOutputStage) {
                if (!drain && !AreMetadataOutputsComplete(*state)) {
                    if (!managed)
                        ServiceMetadataOutputs(*state, false);
                    return false;
                }
                ServiceMetadataOutputs(*state, true);
                for (auto &output : state->metadataOutputs) {
                    if (output.failure)
                        std::rethrow_exception(output.failure);
                    state->metadataWrites.push_back(std::move(output.staged.value()));
                }
                state->metadataOutputs.clear();
                BeginRefreshMetadataTransaction(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::MetadataWrite) {
                if (state->metadataWriteFailure)
                    std::rethrow_exception(state->metadataWriteFailure);
                m_lastRefreshStagedBytes = state->stagedBytes;
                m_lastRefreshStagingMilliseconds = state->stagingMilliseconds;
                m_lastRefreshJournalBytes = state->journalBytes;
                m_lastRefreshJournalSerializeMilliseconds = state->journalSerializeMilliseconds;
                m_lastRefreshJournalWriteMilliseconds = state->journalWriteMilliseconds;
                m_lastRefreshJournalApplyMilliseconds = state->journalApplyMilliseconds;
                m_lastRefreshMetadataWriteMilliseconds =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              state->metadataWriteStarted)
                        .count();
                state->phase = PendingRefreshCommit::Phase::FileStateMerge;
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::FileStateMerge) {
                (void)ContinuePendingFileStateMerge(state);
                return false;
            }
            if (state->phase == PendingRefreshCommit::Phase::ReadyToBuildIndex)
                BeginPendingIndexBuild(state);
            if (state->phase == PendingRefreshCommit::Phase::IndexBuild) {
                if (!m_refreshWork.Complete())
                    return false;
                if (state->indexBuildFailure)
                    std::rethrow_exception(state->indexBuildFailure);
                if (state->indexRebuildRequired) {
                    if (!state->builtAssetIndex)
                        throw std::logic_error("AssetIndex worker completed without an artifact");
                    state->stagedWorkingSet.assetIndex = std::move(*state->builtAssetIndex);
                    state->stagedWorkingSet.assetIndexDirty = false;
                    m_lastRefreshIndexBuildMilliseconds = state->indexBuildMilliseconds;
                    m_lastRefreshIndexSaveMilliseconds = state->indexSaveMilliseconds;
                    m_lastRefreshIndexBuildOnWorker = state->indexProducerThread != m_ownerThread;
                }
                if (!state->builtQuerySnapshot)
                    throw std::logic_error("query snapshot worker completed without an artifact");
                if (!state->builtDependencySnapshot)
                    throw std::logic_error("dependency snapshot worker completed without an artifact");
                m_lastRefreshQueryBuildMilliseconds = state->queryBuildMilliseconds;
                m_lastRefreshQueryBuildOnWorker = state->queryProducerThread != m_ownerThread;
                m_lastRefreshDependencyBuildMilliseconds = state->dependencyBuildMilliseconds;
                m_lastRefreshDependencyBuildOnWorker = state->dependencyProducerThread != m_ownerThread;
                state->phase = PendingRefreshCommit::Phase::ReadyToFinalize;
            }
            FinalizePendingRefreshCommit(state);
        } catch (const AssetSourceChanged &change) {
            // No transaction has been applied yet. Discard the entire candidate
            // catalog so the next scan observes the new source and its sidecar
            // together. A continuous writer must not keep startup spinning.
            m_pendingRefreshCommit.reset();
            m_refreshWork.DropUnsubmitted();
            if (!m_isStartupRefresh || m_startupRescanUsed) {
                m_isStartupRefresh = false;
                throw;
            }
            m_startupRescanUsed = true;
            INXLOG_INFO("Rescanning startup catalog after concurrent save: ", change.what());
            QueueRefreshScan(true);
            return false;
        } catch (...) {
            m_pendingRefreshCommit.reset();
            m_isStartupRefresh = false;
            m_refreshWork.DropUnsubmitted();
            throw;
        }
        m_pendingRefreshCommit.reset();
        m_isStartupRefresh = false;
        return true;
    }

    const auto state = m_pendingAssetScan;
    if (!state)
        throw std::logic_error("AssetDatabase has no pending refresh");

    m_pendingAssetScan.reset();
    if (state->failure) {
        m_isStartupRefresh = false;
        std::rethrow_exception(state->failure);
    }
    if (!state->artifact) {
        m_isStartupRefresh = false;
        throw std::logic_error("AssetDatabase scan completed without an artifact");
    }
    if (state->expectedQueryGeneration != m_queryGeneration) {
        QueueRefreshScan(state->allowShaderDrafts);
        return false;
    }
    const bool finished =
        CommitScanArtifact(std::move(*state->artifact), state->expectedQueryGeneration, state->allowShaderDrafts);
    if (finished)
        m_isStartupRefresh = false;
    return finished;
}

bool AssetDatabase::IsRefreshPending() const
{
    AssertMutationThread("IsRefreshPending");
    return m_pendingAssetScan || m_pendingRefreshCommit || !m_refreshWork.Complete() || m_refreshFailure;
}

void AssetDatabase::Refresh()
{
    AssertMutationThread("Refresh");
    BeginRefresh();
    CompletePendingRefresh();
}

void AssetDatabase::CompletePendingRefresh()
{
    AssertMutationThread("CompletePendingRefresh");
    if (!IsRefreshPending())
        throw std::logic_error("AssetDatabase has no pending refresh");
    // Accepted cooks can own capacity needed by the refresh. Finish their private writes without publishing them.
    if (const auto &apply = m_pendingModelReimport) {
        if (apply->IsDiscarded() && apply->phase == PendingModelReimport::Phase::MetadataPlan) {
            WaitForCatalogWork(m_applyWork);
            apply->metadata.sidecarRead.reset();
        } else {
            DrainMetadataCapture(m_applyWork, {apply, &apply->metadata});
        }
        if (apply->phase == PendingModelReimport::Phase::Cook && apply->textureSource)
            DrainCatalogTextureStage(m_applyWork, apply->worker);
    }
    if (const auto &watcher = m_pendingWatcherImport) {
        DrainMetadataCapture(m_watcherWork, {watcher, &watcher->metadata});
        if (m_watcherWork.stage == CatalogIoStage::Cook && watcher->result.resourceType == ResourceType::Texture)
            DrainCatalogTextureStage(m_watcherWork, watcher->worker);
    }
    while (IsRefreshPending()) {
        RethrowRefreshFailure();
        (void)AdvanceRefresh(false, true);
        const auto state = m_pendingRefreshCommit;
        if (state && state->phase == PendingRefreshCommit::Phase::Import &&
            (state->coldModelStaging || m_refreshWork.submitted < m_refreshWork.count) &&
            !m_refreshWork.active.empty() && !JobSystem::Get().IsInline()) {
            std::unique_lock lock(state->importCompletionMutex);
            if (state->importCompletedCount < m_refreshWork.submitted) {
                // Only explicit synchronous drain waits here. A completed cook
                // can free capacity for the next one before a long peer ends.
                // Cancelled queued callbacks do not publish a cook result.
                // Their existing job tickets remain the terminal authority.
                state->importCompletionChanged.wait_for(lock, std::chrono::milliseconds(100), [&] {
                    return state->importCompletedCount > state->importObservedCount ||
                           std::any_of(m_refreshWork.active.begin(), m_refreshWork.active.end(),
                                       [](const auto &receipt) { return receipt.job.IsComplete(); });
                });
                continue;
            }
        }
        WaitForCatalogWork(m_refreshWork);
    }
    m_isStartupRefresh = false;
}

void AssetDatabase::DrainCatalogTextureStage(CatalogWork &work, WorkerImport &item)
{
    SubmitCatalogWork(work, false, true);
    WaitForCatalogWork(work);
    if (item.stageWrite) {
        try {
            item.stageWrite->Wait();
        } catch (...) {
            item.stageFailure = std::current_exception();
        }
        item.stageWrite.reset();
    }
}

void AssetDatabase::PlanMetadataRead(WorkerMetadataPrepare &item, uint64_t range)
{
    if (item.file.readOnly) {
        item.sidecarPlanned = true;
        return;
    }
    try {
        const auto path = InxResourceMeta::GetMetaFilePath(item.file.path);
        if (!item.sidecarPlan) {
            item.sidecarPlanned = false;
            item.sidecarRevision.reset();
            item.sidecarWorkingBytes = 0;
            item.sidecarComparisonBytes = 0;
            if (std::filesystem::is_regular_file(ToFsPath(path)))
                item.sidecarPlan = std::make_shared<MetadataPlanCursor>();
        }
        if (item.sidecarPlan) {
            const auto bytes = PlanMetadataDocument(path, item.sidecarRevision, item.sidecarPlan->scan, range);
            if (!bytes)
                return;
            item.sidecarWorkingBytes = *bytes;
            if (item.publishedSidecar)
                item.sidecarComparisonBytes = EstimateMetadataDocumentWorkspace(*item.publishedSidecar);
            if (range && item.sidecarRevision->data.size > kMetadataPlanRange) {
                const auto normalizedBytes = item.sidecarPlan->scan.shape.bytes;
                if (normalizedBytes > (std::numeric_limits<size_t>::max)())
                    throw std::length_error("metadata document exceeds addressable storage");
                item.sidecarRead = std::make_shared<MetadataReadCursor>(normalizedBytes);
                item.sidecarPlan.reset();
                return;
            }
        }
    } catch (const std::exception &exception) {
        item.sidecarWorkingBytes = 0;
        item.sidecarComparisonBytes = 0;
        item.error = Utf8Diagnostic(exception.what());
    }
    item.sidecarPlan.reset();
    item.sidecarPlanned = true;
}

void AssetDatabase::RequireMetadataStorage(WorkerMetadataPrepare &item,
                                           const std::shared_ptr<FrameCpuStorageClaim> &storage,
                                           uint64_t extraBytes) const
{
    const auto bytes = item.SidecarWorkspace() + extraBytes;
    if (!item.error.empty() || !bytes || storage)
        return;
    item.error = "metadata read requires " + std::to_string(bytes) + " CPU bytes";
    if (bytes > m_frameWork->CpuStorageLimit())
        item.error += ", exceeding the configured capacity of " + std::to_string(m_frameWork->CpuStorageLimit());
    else
        item.error += "; retry when capacity is available";
}

std::shared_ptr<FrameCpuStorageClaim> AssetDatabase::ReserveMetadataRead(WorkerMetadataPrepare &item) const
{
    if (!m_frameWork)
        return {};
    if (!item.sidecarPlanned)
        PlanMetadataRead(item);
    const auto bytes = item.SidecarWorkspace();
    auto storage = bytes ? m_frameWork->TryReserveCpuStorage(bytes) : nullptr;
    RequireMetadataStorage(item, storage);
    return storage;
}

void AssetDatabase::PrepareMetadata(WorkerMetadataPrepare &item, TextureSourceSnapshot *textureSource,
                                    const nlohmann::json *sourceSettings)
{
    item.producerThread = std::this_thread::get_id();
    TextureSourceSnapshot localTexture;
    if (!textureSource && item.resourceType == ResourceType::Texture)
        textureSource = &localTexture;
    if (!item.error.empty() || item.skipSidecarChange) {
        if (textureSource)
            textureSource->error = item.error;
        return;
    }
    try {
        if (!item.loader)
            throw std::logic_error("metadata preparation requires a loader");

        const std::string metaPath = InxResourceMeta::GetMetaFilePath(item.file.path);
        const bool sidecarExists = item.sidecarPlanned ? item.sidecarRevision.has_value()
                                                       : std::filesystem::is_regular_file(ToFsPath(metaPath));
        if (!item.file.readOnly && !item.decodedSidecar)
            item.expectedMetadata = AtomicFileState{};
        InxResourceMeta metadata;
        InxResourceMeta previousMetadata;
        bool previousMetadataLoaded = false;
        std::string preservedGuid = item.fallbackGuid;

        // Read-only package roots never consume sidecars. They are derived
        // project state and may have been produced by a different engine.
        if (item.publishedSidecar && !sidecarExists) {
            item.skipSidecarChange = true;
            return;
        }
        if (sidecarExists && !item.file.readOnly) {
            if (auto decoded = std::move(item.decodedSidecar)) {
                if (!IsFileRevisionCurrent(ToFsPath(metaPath), item.sidecarRevision.value()))
                    throw std::runtime_error("metadata source changed before preparation: " + metaPath);
                previousMetadata = std::move(*decoded);
            } else {
                const auto *revision = item.sidecarRevision ? &*item.sidecarRevision : nullptr;
                std::optional<MetadataMatch> match;
                if (item.publishedSidecar)
                    match.emplace(MetadataMatch{*item.publishedSidecar, *item.sidecarProjectRoot});
                previousMetadata = LoadMetadataDocument(metaPath, &*item.expectedMetadata, revision,
                                                        item.sidecarWorkingBytes, match ? &*match : nullptr);
                if (match && match->equal) {
                    item.skipSidecarChange = true;
                    return;
                }
            }
            previousMetadataLoaded = true;
            preservedGuid = previousMetadata.GetGuid();
            if (preservedGuid.empty())
                throw std::runtime_error("asset metadata sidecar has no GUID: " + metaPath);
            if (item.fallbackGuid.empty())
                item.authoredGuid = preservedGuid;
        }
        ApplyBuiltinTextureMetadata(previousMetadata, item.file.path, item.file.readOnly);
        if (sourceSettings)
            ApplySourceImportSettings(previousMetadata, item.resourceType, *sourceSettings);

        std::optional<AssetSource> source;
        if (textureSource)
            textureSource->Capture(item.file.path, nullptr, &previousMetadata);
        else
            source.emplace(item.file.path);
        if (textureSource && !textureSource->planningError.empty()) {
            // Preserve the failed import's authored identity without loading
            // the whole image solely to report an invalid cook configuration.
            TextureLoader::CreateSourceMeta(*textureSource->source, metadata, true);
        } else {
            item.shaderDiagnostics.clear();
            try {
                item.loader->CreateMeta(textureSource ? *textureSource->source : *source, metadata);
            } catch (const ShaderCompilationError &error) {
                if (!item.allowShaderDrafts)
                    throw;
                // ShaderLoader has initialized the source identity. Author declarations
                // remain absent until the draft passes the regular reimport.
                item.shaderDiagnostics = error.diagnostics;
            }
        }
        if (textureSource && textureSource->workingBytes &&
            !(textureSource->source->OpenedFile()->InspectRevision() == textureSource->revision.value()))
            throw std::runtime_error("texture source changed during metadata preparation: " + item.file.path);
        metadata.AddMetadata("file_path", InxResourceMeta::NormalizeFilePath(item.file.path));
        item.createdGuid = metadata.GetGuid();
        item.inheritedGuid = !previousMetadataLoaded && !item.file.readOnly && !preservedGuid.empty();

        if (item.shaderDiagnostics.empty())
            metadata.InheritSettings(previousMetadata);
        if (!preservedGuid.empty()) {
            metadata.AddMetadata("guid", preservedGuid);
        } else if (item.file.readOnly) {
            metadata.AddMetadata("guid", MakeReadOnlyGuid(item.file.identityKey));
            metadata.AddMetadata("read_only", true);
        }
        if (metadata.GetResourceType() == ResourceType::Mesh && !previousMetadataLoaded)
            MeshImportSettings::InitializeDefaults(metadata);

        if (metadata.GetGuid().empty())
            throw std::runtime_error("metadata preparation produced an empty GUID");
        RequireUnchangedFingerprint(item.file.path, item.file.source);
        if (textureSource)
            textureSource->RequireCurrent(item.file.path);
        item.metadata = std::make_shared<InxResourceMeta>(std::move(metadata));
    } catch (const ShaderCompilationError &exception) {
        item.error = exception.what();
        item.shaderDiagnostics = exception.diagnostics;
    } catch (const std::exception &exception) {
        item.error = Utf8Diagnostic(exception.what());
    } catch (...) {
        item.error = "metadata preparation raised a non-standard exception";
    }
    if (textureSource) {
        if (!item.error.empty()) {
            textureSource->error = item.error;
            textureSource->source.reset();
        } else if (!textureSource->planningError.empty()) {
            textureSource->source.reset();
        } else if (textureSource->workingBytes) {
            textureSource->source->CloseFile();
        }
        item.textureRevision = textureSource->revision;
        item.textureWorkingBytes = textureSource->workingBytes;
        item.texturePlanningError = textureSource->planningError;
    }
}

void AssetDatabase::FinishMetadataAdoption(WorkerMetadataPrepare &item, TextureSourceSnapshot *textureSource)
{
    // Recreate the source facts before applying the winning document. In
    // particular, a Mesh must not inherit the losing candidate's defaults.
    PrepareMetadata(item, textureSource);
    if (!item.error.empty())
        return;
    if (!item.expectedMetadata->exists) {
        item.error = "metadata creation winner disappeared before adoption: " + item.file.path;
        return;
    }
    item.file.meta = {item.expectedMetadata->size, item.expectedMetadata->modifiedNs};
}

void AssetDatabase::PublishMissingMetadata(WorkerMetadataPrepare &item, const std::string &projectRoot,
                                           TextureSourceSnapshot *textureSource, bool deferAdoption)
{
    if (item.file.readOnly || (item.expectedMetadata && item.expectedMetadata->exists))
        return;
    try {
        std::string content = item.metadata->SerializeDocumentPortable(projectRoot).dump(4) + "\n";
        DocumentWriteOptions options;
        options.mode = FileWriteMode::Create;
        options.writeScope = item.writeScope;
        const auto ticket = DocumentStore::Instance().Submit(InxResourceMeta::GetMetaFilePath(item.file.path),
                                                             std::move(content), options);
        ticket->Wait();
        const auto publication = ticket->GetPublication().value();
        if (publication == FilePublication::Written) {
            item.expectedMetadata = ticket->GetCommittedFileState().value();
            item.inheritedGuid = false;
        } else if (item.sidecarPlanned) {
            item.adoptingSidecar = true;
            if (deferAdoption)
                item.sidecarPlanned = false;
            else
                PlanMetadataRead(item);
            return;
        } else {
            FinishMetadataAdoption(item, textureSource);
            return;
        }
        item.file.meta = {item.expectedMetadata->size, item.expectedMetadata->modifiedNs};
        RequireUnchangedFingerprint(item.file.path, item.file.source);
        if (item.textureRevision)
            RequireFileRevisionCurrent(item.file.path, *item.textureRevision);
    } catch (const std::exception &exception) {
        item.error = Utf8Diagnostic(exception.what());
    } catch (...) {
        item.error = "metadata identity publication raised a non-standard exception";
    }
}

bool AssetDatabase::CommitScanArtifact(AssetScanArtifact artifact, uint64_t expectedQueryGeneration,
                                       bool allowShaderDrafts)
{
    const auto commitStarted = std::chrono::steady_clock::now();
    if (m_queryGeneration != expectedQueryGeneration)
        throw std::logic_error("AssetDatabase scan artifact is stale after a newer owner-thread mutation");

    m_lastRefreshReusedCount = 0;
    m_lastRefreshImportedCount = 0;
    m_lastRefreshImportedPaths.clear();
    m_lastRefreshImporterTaskCount = 0;
    m_lastRefreshMetadataTaskCount = 0;
    m_lastRefreshWorkerMetadataCount = 0;
    m_lastRefreshWorkerImporterCount = 0;
    m_lastRefreshScannedCount = artifact.files.size();
    m_lastRefreshScanMilliseconds = artifact.scanMilliseconds;
    m_lastRefreshScanOnWorker = artifact.producerThread != m_ownerThread;
    m_lastRefreshRestoreMilliseconds = 0.0;
    m_lastRefreshImportMilliseconds = 0.0;
    m_lastRefreshImportProfile.clear();
    m_lastRefreshPrepareMilliseconds = 0.0;
    m_lastRefreshFinalizeMilliseconds = 0.0;
    m_lastRefreshOwnerMergeMaxSliceMilliseconds = 0.0;
    m_lastRefreshOwnerMergeSliceCount = 0;
    m_lastRefreshMetadataWriteMilliseconds = 0.0;
    m_lastRefreshStagedBytes = 0;
    m_lastRefreshStagingMilliseconds = 0.0;
    m_lastRefreshJournalBytes = 0;
    m_lastRefreshJournalSerializeMilliseconds = 0.0;
    m_lastRefreshJournalWriteMilliseconds = 0.0;
    m_lastRefreshJournalApplyMilliseconds = 0.0;
    m_lastRefreshIndexBuildMilliseconds = 0.0;
    m_lastRefreshIndexSaveMilliseconds = 0.0;
    m_lastRefreshIndexBuildOnWorker = false;
    m_lastRefreshQueryBuildMilliseconds = 0.0;
    m_lastRefreshQueryBuildOnWorker = false;
    m_lastRefreshDependencyBuildMilliseconds = 0.0;
    m_lastRefreshDependencyBuildOnWorker = false;
    m_lastRefreshPublishMilliseconds = 0.0;
    for (const auto &diagnostic : artifact.diagnostics)
        INXLOG_WARN("AssetDatabase: ", diagnostic);
    for (const auto &tempPath : artifact.orphanedTempFiles) {
        std::error_code error;
        std::filesystem::remove(ToFsPath(tempPath), error);
    }

    bool unchanged = !m_assetIndexDirty && artifact.files.size() == CountSourceAssets(artifact.index) &&
                     m_guidToPath.size() == artifact.index.Size() && m_pathToGuid.size() == artifact.index.Size() &&
                     m_fileStates.size() == artifact.index.Size();
    for (const auto &file : artifact.files) {
        if (!unchanged)
            break;
        const AssetIndexEntry *indexed = artifact.index.Find(file.normalizedPath);
        const auto pathMapping = m_pathToGuid.find(file.normalizedPath);
        const auto fileState = m_fileStates.find(file.normalizedPath);
        if (!file.reusableIndexEntry || indexed->resourceType != GetResourceTypeForPath(file.path) ||
            pathMapping == m_pathToGuid.end() ||
            pathMapping->second != indexed->guid || fileState == m_fileStates.end() ||
            fileState->second.source != file.source || fileState->second.meta != file.meta ||
            fileState->second.readOnly != file.readOnly) {
            unchanged = false;
            break;
        }
        const auto guidMapping = m_guidToPath.find(indexed->guid);
        const auto importResult = m_importResults.find(indexed->guid);
        if (guidMapping == m_guidToPath.end() || guidMapping->second != file.path ||
            m_metas.find(indexed->guid) == m_metas.end() || importResult == m_importResults.end() ||
            !importResult->second.succeeded) {
            unchanged = false;
        }
    }
    if (unchanged) {
        m_assetIndex = std::move(artifact.index);
        m_lastRefreshReusedCount = artifact.files.size();
        m_lastRefreshCommitMilliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - commitStarted).count();
        m_lastRefreshPrepareMilliseconds = m_lastRefreshCommitMilliseconds;
        INXLOG_INFO("AssetDatabase.Refresh completed without owner-state changes. Total assets: ", m_guidToPath.size(),
                    ", scanned: ", m_lastRefreshScannedCount, ", scan_ms: ", m_lastRefreshScanMilliseconds,
                    ", commit_ms: ", m_lastRefreshCommitMilliseconds);
        return true;
    }

    const bool coldModelStaging = artifact.index.Size() == 0 && m_guidToPath.empty() && m_frameWork &&
                                  !JobSystem::Get().IsInline();
    WorkingSet previousWorkingSet = TakeWorkingSet();
    auto restorePreviousWorkingSet = MakeScopeExit([this, &previousWorkingSet] {
        (void)TakeWorkingSet();
        InstallWorkingSet(std::move(previousWorkingSet));
    });
    m_assetIndex = std::move(artifact.index);

    m_guidToPath.clear();
    m_pathToGuid.clear();
    m_metas.clear();
    m_importResults.clear();
    m_fileStates.clear();
    m_fileStates.reserve(artifact.files.size());
    for (const auto &file : artifact.files)
        m_fileStates.emplace(file.normalizedPath, CachedFileState{file.source, file.meta, file.readOnly});

    std::vector<WorkerMetadataPrepare> workerMetadata;
    std::unordered_map<std::string, std::vector<std::string>> restoredDependencies;
    restoredDependencies.reserve(artifact.files.size());
    const auto updateScannedMapping = [this](const std::string &guid, const AssetScanFile &file) {
        if (guid.empty())
            throw std::logic_error("AssetDatabase scan produced an empty GUID");
        m_guidToPath[guid] = file.path;
        m_pathToGuid[file.normalizedPath] = guid;
    };
    const auto restoreStarted = std::chrono::steady_clock::now();
    for (const auto &file : artifact.files) {
        const ResourceType type = GetResourceTypeForPath(file.path);
        if (type == ResourceType::Meta)
            continue;

        const AssetIndexEntry *indexed = m_assetIndex.Find(file.normalizedPath);
        if (file.reusableIndexEntry && indexed->resourceType == type) {
            m_metas[indexed->guid] = std::make_shared<InxResourceMeta>(indexed->metadata);
            updateScannedMapping(indexed->guid, file);
            restoredDependencies.emplace(indexed->guid, indexed->dependencies);
            m_importResults[indexed->guid] = {true, {}};
            ++m_lastRefreshReusedCount;
            continue;
        }

        WorkerMetadataPrepare item;
        item.file = file;
        item.resourceType = type;
        item.allowShaderDrafts = allowShaderDrafts && type == ResourceType::Shader && !file.readOnly;
        const auto loader = m_loaders.find(type);
        if (loader == m_loaders.end() || !loader->second)
            throw std::logic_error("AssetDatabase metadata preparation has no loader");
        item.loader = loader->second;
        if (!file.readOnly) {
            // The live catalog owns registered identities. A derived index can
            // disappear while a sidecar is being rebuilt; losing that cache
            // must not create a new GUID for an existing path.
            const auto registered = previousWorkingSet.pathToGuid.find(file.normalizedPath);
            if (registered != previousWorkingSet.pathToGuid.end())
                item.fallbackGuid = registered->second;
            else if (indexed)
                item.fallbackGuid = indexed->guid;
        }
        workerMetadata.push_back(std::move(item));
        ++m_lastRefreshImportedCount;
        m_lastRefreshImportedPaths.push_back(file.path);
    }
    m_lastRefreshRestoreMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - restoreStarted).count();

    auto state = std::make_shared<PendingRefreshCommit>();
    state->commitStarted = commitStarted;
    state->coldModelStaging = coldModelStaging;
    state->scanArtifact = std::move(artifact);
    state->projectRoot = m_projectRoot;
    state->workerMetadata = std::move(workerMetadata);
    std::vector<std::string> writePaths{m_assetIndexPath, m_assetStartupCachePath};
    for (const auto &item : state->workerMetadata)
        if (!item.file.readOnly) {
            writePaths.push_back(item.file.path);
            writePaths.push_back(InxResourceMeta::GetMetaFilePath(item.file.path));
        }
    state->writeScope = PathWriteScope::BeginWrite(writePaths);
    for (auto &item : state->workerMetadata)
        item.writeScope = state->writeScope;
    m_lastRefreshMetadataTaskCount = state->workerMetadata.size();
    state->restoredDependencies = std::move(restoredDependencies);
    state->stagedWorkingSet = TakeWorkingSet();
    InstallWorkingSet(std::move(previousWorkingSet));
    restorePreviousWorkingSet.Release();

    if (state->workerMetadata.size() > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("AssetDatabase metadata batch exceeds JobSystem capacity");
    m_pendingRefreshCommit = state;
    try {
        if (m_frameWork) {
            state->phase = PendingRefreshCommit::Phase::MetadataPlan;
            state->metadataPlans.resize(state->workerMetadata.size());
            std::iota(state->metadataPlans.begin(), state->metadataPlans.end(), 0u);
            QueueRefreshMetadataPlan(state);
        } else {
            QueueRefreshMetadata(state, false);
        }
    } catch (...) {
        m_pendingRefreshCommit.reset();
        m_refreshWork.DropUnsubmitted();
        throw;
    }
    m_lastRefreshPrepareMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - commitStarted).count();

    return false;
}

void AssetDatabase::QueueRefreshMetadataPlan(const std::shared_ptr<PendingRefreshCommit> &state)
{
    // A large read owns its full workspace until decoding. Advance it before admitting another capture.
    WorkerMetadataPrepare *next = nullptr;
    uint64_t smallest = (std::numeric_limits<uint64_t>::max)();
    std::vector<uint32_t> unplanned;
    for (const auto index : state->metadataPlans) {
        auto &item = state->workerMetadata[index];
        if (!item.sidecarRead) {
            unplanned.push_back(index);
            continue;
        }
        if (item.sidecarRead->storage) {
            QueueMetadataPreparationStep(m_refreshWork, {state, &item});
            return;
        }
        const auto bytes = item.SidecarWorkspace() + item.sidecarRead->normalizedBytes;
        if (bytes < smallest) {
            smallest = bytes;
            next = &item;
        }
    }
    if (unplanned.empty() && next) {
        QueueMetadataPreparationStep(m_refreshWork, {state, next});
        return;
    }
    const auto count = static_cast<uint32_t>(unplanned.size());
    QueueCatalogWork(m_refreshWork, CatalogIoStage::MetadataPlan, count,
                     [state, unplanned = std::move(unplanned)](uint32_t index, auto) {
                         return [state, index = unplanned[index]] {
                             PlanMetadataRead(state->workerMetadata[index], kMetadataPlanRange);
                         };
                     });
}

void AssetDatabase::QueueRefreshMetadata(const std::shared_ptr<PendingRefreshCommit> &state, bool adopting)
{
    const auto itemAt = [state, adopting](uint32_t index) -> WorkerMetadataPrepare & {
        return state->workerMetadata[adopting ? state->metadataAdoptions[index] : index];
    };
    CatalogWork::StoragePlan storagePlan;
    if (m_frameWork)
        storagePlan = [itemAt](uint32_t index) { return itemAt(index).sidecarWorkingBytes; };
    const auto count = adopting ? state->metadataAdoptions.size() : state->workerMetadata.size();
    QueueCatalogWork(
        m_refreshWork, CatalogIoStage::Metadata, static_cast<uint32_t>(count),
        [this, state, itemAt, adopting, bounded = m_frameWork != nullptr](uint32_t index, auto storage) {
            if (bounded)
                RequireMetadataStorage(itemAt(index), storage);
            return [state, itemAt, index, adopting, bounded, storage = std::move(storage)]() mutable {
                const auto reservation = std::move(storage);
                auto &item = itemAt(index);
                TextureSourceSnapshot capture;
                capture.boundedProjectRoot = bounded ? &state->projectRoot : nullptr;
                auto *texture = item.resourceType == ResourceType::Texture ? &capture : nullptr;
                if (adopting)
                    FinishMetadataAdoption(item, texture);
                else
                    PrepareMetadata(item, texture);
            };
        },
        std::move(storagePlan));
}

bool AssetDatabase::ContinuePendingMetadataMerge(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::MetadataMerge)
        throw std::logic_error("AssetDatabase metadata merge phase has invalid state");

    const auto ownerStarted = std::chrono::steady_clock::now();
    size_t processed = 0;
    auto &workingSet = state->stagedWorkingSet;
    if (state->metadataMergeCursor == 0 && state->pendingImports.empty())
        state->pendingImports.reserve(state->workerMetadata.size());

    // Resolve authored identities for the complete batch before assigning a
    // missing sidecar's inherited path identity. An external move carries its
    // GUID in the sidecar; a new source at the old path is a different asset.
    // Keep both passes inside the existing owner-thread merge budget.
    while (state->metadataIdentityCursor < state->workerMetadata.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        auto &item = state->workerMetadata[state->metadataIdentityCursor++];
        ++processed;
        if (!item.allowShaderDrafts && !item.shaderDiagnostics.empty()) {
            auto &diagnostics = state->metadataShaderDiagnostics;
            diagnostics.insert(diagnostics.end(), std::make_move_iterator(item.shaderDiagnostics.begin()),
                               std::make_move_iterator(item.shaderDiagnostics.end()));
            continue;
        }
        if (!item.error.empty()) {
            // Workers also report read failures as diagnostics. Only a changed
            // source invalidates the scan. Preserve errors for stable inputs.
            if (m_isStartupRefresh)
                RequireUnchangedFingerprint(item.file.path, item.file.source);
            throw std::runtime_error("Metadata preparation failed for '" + item.file.path + "': " + item.error);
        }
        if (!item.metadata)
            throw std::logic_error("Metadata worker completed without an artifact");
        if (!item.inheritedGuid) {
            const std::string guid = item.metadata->GetGuid();
            const auto [existing, inserted] = state->authoredGuidPaths.emplace(guid, item.file.path);
            if (!inserted && existing->second != item.file.path)
                throw std::runtime_error("Duplicate asset GUID produced during refresh: " + guid);
        }
    }
    if (state->metadataIdentityCursor == state->workerMetadata.size() && !state->metadataShaderDiagnostics.empty())
        throw ShaderCompilationError(std::move(state->metadataShaderDiagnostics));

    while (state->metadataIdentityCursor == state->workerMetadata.size() &&
           state->metadataMergeCursor < state->workerMetadata.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto metadataIndex = state->metadataMergeCursor++;
        auto &item = state->workerMetadata[metadataIndex];
        if (item.producerThread != m_ownerThread)
            ++m_lastRefreshWorkerMetadataCount;
        if (item.inheritedGuid) {
            const std::string inherited = item.metadata->GetGuid();
            const auto authored = state->authoredGuidPaths.find(inherited);
            const auto restored = workingSet.guidToPath.find(inherited);
            if ((authored != state->authoredGuidPaths.end() && authored->second != item.file.path) ||
                (restored != workingSet.guidToPath.end() && restored->second != item.file.path)) {
                if (item.createdGuid.empty())
                    throw std::logic_error("Metadata worker produced no identity for a replacement asset");
                item.metadata->AddMetadata("guid", item.createdGuid);
            }
        }
        const std::string guid = item.metadata->GetGuid();
        if (guid.empty())
            throw std::logic_error("Metadata worker produced an empty GUID");
        const auto existingGuid = workingSet.guidToPath.find(guid);
        if (existingGuid != workingSet.guidToPath.end() && existingGuid->second != item.file.path)
            throw std::runtime_error("Duplicate asset GUID produced during refresh: " + guid);
        const auto existingPath = workingSet.pathToGuid.find(item.file.normalizedPath);
        if (existingPath != workingSet.pathToGuid.end() && existingPath->second != guid)
            throw std::runtime_error("Asset path produced multiple GUIDs during refresh: " + item.file.path);

        workingSet.metas[guid] = item.metadata;
        workingSet.guidToPath[guid] = item.file.path;
        workingSet.pathToGuid[item.file.normalizedPath] = guid;
        if (!item.file.readOnly && item.expectedMetadata && !item.expectedMetadata->exists)
            state->metadataPublications.push_back(metadataIndex);
        state->pendingImports.push_back({guid, item.file.path, item.file.normalizedPath, item.file.source,
                                         item.file.meta, item.file.readOnly, !item.file.readOnly,
                                         item.expectedMetadata});
        ++processed;
    }

    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ownerStarted).count();
    m_lastRefreshPrepareMilliseconds += elapsed;
    state->ownerMergeMaxSliceMilliseconds = std::max(state->ownerMergeMaxSliceMilliseconds, elapsed);
    ++state->ownerMergeSliceCount;
    if (state->metadataMergeCursor != state->workerMetadata.size())
        return false;

    if (state->metadataPublications.empty()) {
        state->phase = PendingRefreshCommit::Phase::ImportPrepare;
        return false;
    }
    QueueCatalogWork(m_refreshWork, CatalogIoStage::Sidecar, static_cast<uint32_t>(state->metadataPublications.size()),
                     [state, bounded = m_frameWork != nullptr](uint32_t index, auto) {
                         return [state, bounded, index] {
                             auto &item = state->workerMetadata[state->metadataPublications[index]];
                             TextureSourceSnapshot capture;
                             capture.boundedProjectRoot = bounded ? &state->projectRoot : nullptr;
                             PublishMissingMetadata(item, state->projectRoot,
                                                    item.resourceType == ResourceType::Texture ? &capture : nullptr,
                                                    bounded);
                         };
                     });
    state->phase = PendingRefreshCommit::Phase::SidecarCreate;
    return false;
}

bool AssetDatabase::ContinuePendingMetadataPublish(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::MetadataPublish)
        throw std::logic_error("AssetDatabase metadata publication phase has invalid state");
    const auto ownerStarted = std::chrono::steady_clock::now();
    size_t processed = 0;
    auto &workingSet = state->stagedWorkingSet;

    // Remove changed candidates together before checking adopted identities.
    // The staged maps have not escaped to importers or a published catalog.
    while (state->metadataPublicationEraseCursor < state->metadataPublications.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto index = state->metadataPublications[state->metadataPublicationEraseCursor++];
        auto &item = state->workerMetadata[index];
        const auto &asset = state->pendingImports[index];
        if (!item.allowShaderDrafts && !item.shaderDiagnostics.empty())
            throw ShaderCompilationError(std::move(item.shaderDiagnostics));
        if (!item.error.empty()) {
            if (m_isStartupRefresh)
                RequireUnchangedFingerprint(item.file.path, item.file.source);
            throw std::runtime_error("Metadata identity publication failed for '" + item.file.path +
                                     "': " + item.error);
        }
        if (item.metadata->GetGuid() != asset.guid) {
            workingSet.metas.erase(asset.guid);
            workingSet.guidToPath.erase(asset.guid);
            workingSet.pathToGuid.erase(asset.normalizedPath);
        }
        ++processed;
    }
    while (state->metadataPublicationEraseCursor == state->metadataPublications.size() &&
           state->metadataPublicationMergeCursor < state->metadataPublications.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto index = state->metadataPublications[state->metadataPublicationMergeCursor++];
        auto &item = state->workerMetadata[index];
        auto &asset = state->pendingImports[index];
        const std::string guid = item.metadata->GetGuid();
        const auto registered = workingSet.guidToPath.find(guid);
        if (registered != workingSet.guidToPath.end() && registered->second != item.file.path)
            throw std::runtime_error("Duplicate asset GUID adopted during refresh: " + guid);
        workingSet.metas[guid] = item.metadata;
        workingSet.guidToPath[guid] = item.file.path;
        workingSet.pathToGuid[item.file.normalizedPath] = guid;
        asset.guid = guid;
        asset.meta = item.file.meta;
        asset.expectedMetadata = item.expectedMetadata;
        ++processed;
    }
    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ownerStarted).count();
    m_lastRefreshPrepareMilliseconds += elapsed;
    state->ownerMergeMaxSliceMilliseconds = std::max(state->ownerMergeMaxSliceMilliseconds, elapsed);
    ++state->ownerMergeSliceCount;
    if (state->metadataPublicationMergeCursor != state->metadataPublications.size())
        return false;
    state->phase = PendingRefreshCommit::Phase::ImportPrepare;
    return false;
}

bool AssetDatabase::ContinuePendingImportPrepare(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::ImportPrepare)
        throw std::logic_error("AssetDatabase import preparation phase has invalid state");
    const auto ownerStarted = std::chrono::steady_clock::now();
    size_t processed = 0;
    auto &workingSet = state->stagedWorkingSet;
    if (state->metadataMergeCursor == state->workerMetadata.size() && state->importRequestCursor == 0 &&
        !state->pendingImports.empty()) {
        state->workerImports.reserve(state->pendingImports.size());
    }
    while (state->metadataMergeCursor == state->workerMetadata.size() &&
           state->importRequestCursor < state->pendingImports.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const size_t assetIndex = state->importRequestCursor++;
        auto &asset = state->pendingImports[assetIndex];
        auto &prepared = state->workerMetadata[assetIndex];
        if (!prepared.shaderDiagnostics.empty()) {
            workingSet.importResults[asset.guid] = {false, FormatShaderDiagnostics(prepared.shaderDiagnostics)};
            asset.persistMetadata = false;
            auto &diagnostics = state->metadataShaderDiagnostics;
            diagnostics.insert(diagnostics.end(), std::make_move_iterator(prepared.shaderDiagnostics.begin()),
                               std::make_move_iterator(prepared.shaderDiagnostics.end()));
            ++processed;
            continue;
        }
        const std::string extension = asset_formats::SourceExtension(asset.path);
        AssetImporter *importer = m_importerRegistry.GetImporterForExtension(extension);
        if (!importer) {
            workingSet.importResults[asset.guid] = {true, {}};
            ++processed;
            continue;
        }
        const auto metadata = workingSet.metas.find(asset.guid);
        if (metadata == workingSet.metas.end() || !metadata->second)
            throw std::logic_error("AssetDatabase worker importer has no metadata snapshot");

        WorkerImport item;
        item.assetIndex = assetIndex;
        item.importer = importer;
        item.request = MakeImportRequestBase(asset.guid, asset.path, false, *metadata->second);
        item.expectedSource = asset.source;
        item.error = std::move(prepared.texturePlanningError);
        state->workerImports.push_back(std::move(item));
        ++processed;
    }

    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ownerStarted).count();
    m_lastRefreshPrepareMilliseconds += elapsed;
    state->ownerMergeMaxSliceMilliseconds = std::max(state->ownerMergeMaxSliceMilliseconds, elapsed);
    ++state->ownerMergeSliceCount;
    if (state->metadataMergeCursor != state->workerMetadata.size() ||
        state->importRequestCursor != state->pendingImports.size())
        return false;

    m_lastRefreshImporterTaskCount = state->workerImports.size();
    if (state->workerImports.size() > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("AssetDatabase importer batch exceeds JobSystem capacity");
    state->importWorkerFinished.resize(state->workerImports.size(), 0);

    // One immutable catalog for the batch, including freshly assigned GUIDs
    // whose sidecars have not yet been written. Workers never query live state.
    std::shared_ptr<QuerySnapshot> textureCatalog;
    std::unordered_map<std::string, size_t> importByGuid;
    for (size_t index = 0; index < state->workerImports.size(); ++index)
        importByGuid.emplace(state->workerImports[index].request.guid, index);
    std::unordered_map<std::string, ImportRequest::SkeletonDefinitionReader> reusedDefinitions;
    for (auto &item : state->workerImports) {
        if (item.request.resourceType != ResourceType::Mesh)
            continue;
        if (!textureCatalog) {
            textureCatalog = std::make_shared<QuerySnapshot>();
            textureCatalog->pathToGuid = workingSet.pathToGuid;
            textureCatalog->metas.insert(workingSet.metas.begin(), workingSet.metas.end());
        }
        item.request.resolveTextureGuid = ModelTextureResolver(textureCatalog);
        try {
            const auto owner = CopiedSkeletonOwner(item.request);
            if (owner.empty())
                continue;
            const auto metadata = workingSet.metas.find(owner);
            const auto sourceHash =
                SkeletonSourceHash(metadata == workingSet.metas.end() ? nullptr : metadata->second.get());
            if (const auto dependency = importByGuid.find(owner); dependency != importByGuid.end()) {
                item.skeletonDependency = dependency->second;
                state->workerImports[dependency->second].request.retainSkeletonDefinition = true;
            } else {
                const auto result = workingSet.importResults.find(owner);
                if (result != workingSet.importResults.end() && !result->second.succeeded)
                    throw std::invalid_argument("copied skeleton definition import failed: " + owner);
                auto &definition = reusedDefinitions[owner];
                if (!definition)
                    definition = CaptureSkeletonDefinition(sourceHash, GetSkinnedMeshArtifactPath(owner), false);
                item.request.skeletonDefinition = definition;
            }
        } catch (const std::exception &exception) {
            item.error = Utf8Diagnostic(exception.what());
        }
    }

    state->phase = PendingRefreshCommit::Phase::Import;
    state->importStarted = std::chrono::steady_clock::now();
    const char *profileStartup = std::getenv("INFERNUX_PROFILE_STARTUP");
    state->profileImports = profileStartup && profileStartup[0] == '1' && profileStartup[1] == '\0';
    return true;
}

bool AssetDatabase::AreImportWaveWritesComplete(const PendingRefreshCommit &state)
{
    return std::all_of(state.importWave.begin(), state.importWave.end(), [&](size_t index) {
        const auto &write = state.workerImports[index].stageWrite;
        return !write || write->IsComplete();
    });
}

void AssetDatabase::ServiceImportWaveWrites(PendingRefreshCommit &state, bool drain)
{
    std::vector<size_t> ready;
    {
        std::lock_guard lock(state.importCompletionMutex);
        for (const auto index : state.importWave) {
            if (state.importWorkerFinished[index]) {
                if (drain && state.coldModelStaging && state.importWorkerFinished[index] == 1 &&
                    state.workerImports[index].request.resourceType == ResourceType::Mesh)
                    state.coldModelReady.push_back(index);
                state.importWorkerFinished[index] = 2;
                ready.push_back(index);
            }
        }
        state.importObservedCount = state.importCompletedCount;
    }
    // Only published private results are read. Other cooks can continue, while
    // their output claims remain owned until their own DocumentStore writes end.
    for (const auto index : ready) {
        auto &item = state.workerImports[index];
        if (!item.stageWrite)
            continue;
        if (!drain) {
            item.stageWrite->Expedite();
            continue;
        }
        try {
            item.stageWrite->Wait();
        } catch (...) {
            item.stageFailure = std::current_exception();
        }
        item.stageWrite.reset();
    }
}

bool AssetDatabase::ObserveColdModelStages(PendingRefreshCommit &state, bool wait)
{
    bool complete = true;
    for (auto &stage : state.coldModelStages) {
        if (!stage.ticket)
            continue;
        if (!wait && !stage.ticket->IsComplete()) {
            complete = false;
            continue;
        }
        try {
            stage.ticket->Wait();
            state.coldModelStageBytes += stage.ticket->GetCommittedFileState().value().size;
        } catch (...) {
            state.workerImports[stage.workerIndex].coldModelStageFailure = std::current_exception();
        }
        stage.ticket.reset();
    }
    return complete;
}

void AssetDatabase::StageColdModelTextures(PendingRefreshCommit &state)
{
    (void)ObserveColdModelStages(state, false);
    for (auto &stage : state.coldModelStages) {
        if (stage.ticket)
            continue;
        while (state.coldModelReadyCursor < state.coldModelReady.size()) {
            const auto index = state.coldModelReady[state.coldModelReadyCursor];
            auto &item = state.workerImports[index];
            if (item.coldModelWrites.empty() && item.error.empty() && item.artifact &&
                asset_formats::SourceExtension(item.request.sourcePath) == ".glb") {
                const auto &products = item.artifact->runtimeCpuArtifacts;
                if (std::any_of(products.begin(), products.end(), [](const auto &product) {
                        return product.resourceType == ResourceType::Texture && !product.guid.empty();
                    })) {
                    try {
                        // Dependent cooks retain the producer's skeleton pointer. Move only product bytes.
                        item.coldModelWrites = TakeRuntimeArtifactWrites(item.artifact->runtimeCpuArtifacts,
                                                                       item.request.guid, item.request.resourceType,
                                                                       state.projectRoot);
                    } catch (...) {
                        item.coldModelPreparationFailure = std::current_exception();
                    }
                }
            }
            if (item.coldModelPreparationFailure || item.coldModelStageFailure ||
                item.coldModelWriteCursor == item.coldModelWrites.size()) {
                ++state.coldModelReadyCursor;
                continue;
            }

            // The normal conversion emits one write per product in the same order.
            const auto writeIndex = item.coldModelWriteCursor++;
            const auto &product = item.artifact->runtimeCpuArtifacts[writeIndex];
            if (product.resourceType != ResourceType::Texture || product.guid.empty())
                continue;
            auto &write = item.coldModelWrites[writeIndex];
            if (write.content.capacity() > m_frameWork->CpuStorageLimit())
                continue;
            write.preclaimedStorage = m_frameWork->TryReserveCompletionCpuStorage(write.content.capacity());
            if (!write.preclaimedStorage) {
                --item.coldModelWriteCursor;
                return;
            }
            try {
                stage.workerIndex = index;
                stage.ticket = DocumentTransaction::Stage(state.projectRoot, write);
                stage.ticket->Expedite();
                break;
            } catch (...) {
                write.preclaimedStorage.reset();
                item.coldModelStageFailure = std::current_exception();
                if (stage.ticket)
                    break;
            }
        }
    }
}

bool AssetDatabase::FinishImportWave(PendingRefreshCommit &state, bool managed, bool drain)
{
    if (!drain && !AreImportWaveWritesComplete(state)) {
        if (!managed)
            for (const auto index : state.importWave)
                if (const auto &write = state.workerImports[index].stageWrite)
                    write->Expedite();
        return false;
    }
    for (const auto index : state.importWave) {
        auto &item = state.workerImports[index];
        if (item.stageFailure)
            std::rethrow_exception(item.stageFailure);
        if (item.stageWrite) {
            item.stageWrite->Wait();
            item.stageWrite.reset();
        }
        item.complete = true;
        if (item.profile)
            item.profile->completionObservedMilliseconds = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - state.importStarted).count();
    }
    state.importWave.clear();
    return true;
}

bool AssetDatabase::BeginNextImportWave(const std::shared_ptr<PendingRefreshCommit> &state)
{
    for (size_t index = 0; index < state->workerImports.size(); ++index) {
        auto &item = state->workerImports[index];
        if (item.scheduled || item.complete)
            continue;
        if (item.skeletonDependency && !state->workerImports[*item.skeletonDependency].complete)
            continue;
        const auto bytes = state->workerMetadata[item.assetIndex].textureWorkingBytes;
        if (m_frameWork && bytes > m_frameWork->CpuStorageLimit() && item.error.empty()) {
            TextureSourceSnapshot plan;
            plan.workingBytes = bytes;
            (void)plan.Reserve(m_frameWork);
            item.error = std::move(plan.error);
        }
        item.scheduled = true;
        state->importWave.push_back(index);
    }
    if (state->importWave.empty()) {
        // Every runnable predecessor has finished. Remaining nodes are in, or
        // blocked by, a cycle; they never consume stale on-disk artifacts.
        for (auto &item : state->workerImports) {
            if (!item.complete) {
                item.error = "copied skeleton import dependency cycle: " + item.request.guid;
                item.complete = true;
                item.producerThread = m_ownerThread;
            }
        }
        return false;
    }
    const auto wave = state->importProfileWave++;
    state->importCompletedCount = 0;
    state->importObservedCount = 0;
    // A wave is a dependency frontier, not a memory-sized batch. Claims are
    // admitted by CatalogWork immediately before real submission, and released
    // by the existing cook/output-write owners while the frontier is in flight.
    QueueCatalogWork(m_refreshWork, CatalogIoStage::Cook, static_cast<uint32_t>(state->importWave.size()),
                     [state, wave](uint32_t waveIndex, auto storage) {
                         const auto index = state->importWave[waveIndex];
                         auto &item = state->workerImports[index];
                         const auto bytes = state->workerMetadata[item.assetIndex].textureWorkingBytes;
                         if (bytes && !storage && item.error.empty())
                             throw std::runtime_error("texture import is waiting for " + std::to_string(bytes) +
                                                      " CPU bytes; retry when capacity is available");
                         if (state->profileImports) {
                             item.profile = std::make_unique<ImportProfile>();
                             item.profile->path = item.request.sourcePath;
                             item.profile->resourceType = item.request.resourceType;
                             item.profile->sourceBytes = item.expectedSource.size;
                             item.profile->storageBytes = bytes;
                             item.profile->wave = wave;
                             item.profile->admittedMilliseconds = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - state->importStarted).count();
                         }
                         return [state, index, storage = std::move(storage)]() mutable {
                             const auto publishCompletion = MakeScopeExit([&] {
                                 {
                                     std::lock_guard lock(state->importCompletionMutex);
                                     state->importWorkerFinished[index] = 1;
                                     ++state->importCompletedCount;
                                 }
                                 state->importCompletionChanged.notify_one();
                             });
                             auto &item = state->workerImports[index];
                             auto *profile = item.profile.get();
                             using Clock = std::chrono::steady_clock;
                             auto segment = profile ? Clock::now() : Clock::time_point{};
                             double *segmentDuration = profile ? &profile->sourceMilliseconds : nullptr;
                             if (profile)
                                 profile->workerStartMilliseconds =
                                     std::chrono::duration<double, std::milli>(segment - state->importStarted).count();
                             const auto finishProfile = MakeScopeExit([&] {
                                 if (profile) {
                                     const auto now = Clock::now();
                                     if (segmentDuration)
                                         *segmentDuration =
                                             std::chrono::duration<double, std::milli>(now - segment).count();
                                     profile->workerEndMilliseconds = std::chrono::duration<double, std::milli>(
                                         now - state->importStarted).count();
                                 }
                             });
                             auto claim = std::move(storage);
                             item.producerThread = std::this_thread::get_id();
                             try {
                                 if (!item.error.empty())
                                     return;
                                 if (item.skeletonDependency) {
                                     const auto &dependency = state->workerImports[*item.skeletonDependency];
                                     if (!dependency.error.empty() || !dependency.artifact ||
                                         !dependency.artifact->skeletonDefinition)
                                         throw std::invalid_argument("copied skeleton definition import failed: " +
                                                                     dependency.request.guid);
                                     item.request.skeletonDefinition =
                                         [definition = dependency.artifact->skeletonDefinition] { return definition; };
                                 }
                                 // Metadata and pending imports are merged in the same order.
                                 const auto &revision = state->workerMetadata[item.assetIndex].textureRevision;
                                 TextureSourceSnapshot capture;
                                 if (item.request.resourceType == ResourceType::Texture) {
                                     if (!revision)
                                         throw std::logic_error("texture importer has no prepared source revision");
                                     capture.Capture(item.request.sourcePath, &*revision, nullptr,
                                                     claim ? claim->Bytes() : 0);
                                     item.request.source = capture.source.get();
                                 }
                                 const auto releaseSource = MakeScopeExit([&item] { item.request.source = nullptr; });
                                 if (profile) {
                                     const auto now = Clock::now();
                                     profile->sourceMilliseconds =
                                         std::chrono::duration<double, std::milli>(now - segment).count();
                                     segment = now;
                                     segmentDuration = &profile->importerMilliseconds;
                                 }
                                 item.artifact = item.importer->Import(item.request);
                                 if (profile) {
                                     const auto now = Clock::now();
                                     profile->importerMilliseconds =
                                         std::chrono::duration<double, std::milli>(now - segment).count();
                                     segment = now;
                                     segmentDuration = &profile->validationMilliseconds;
                                 }
                                 ValidateImportedDependencyIdentities(*item.artifact, item.request.sourcePath);
                                 RequireUnchangedFingerprint(item.request.sourcePath, item.expectedSource);
                                 if (capture.revision)
                                     capture.RequireCurrent(item.request.sourcePath);
                                 if (profile) {
                                     profile->validationMilliseconds =
                                         std::chrono::duration<double, std::milli>(Clock::now() - segment).count();
                                     segmentDuration = nullptr;
                                 }
                             } catch (const std::exception &exception) {
                                 item.error = Utf8Diagnostic(exception.what());
                             } catch (...) {
                                 item.error = "Importer raised a non-standard exception";
                             }
                             item.request.skeletonDefinition = {};
                             if (!claim)
                                 return;
                             if (!item.error.empty()) {
                                 item.artifact.reset();
                                 return;
                             }
                             try {
                                 if (profile) {
                                     segment = Clock::now();
                                     segmentDuration = &profile->stageSubmitMilliseconds;
                                 }
                                 StageTextureArtifact(item, std::move(claim));
                                 if (profile) {
                                     profile->stageSubmitMilliseconds =
                                         std::chrono::duration<double, std::milli>(Clock::now() - segment).count();
                                     segmentDuration = nullptr;
                                 }
                             } catch (...) {
                                 item.stagedTexture.reset();
                                 item.artifact.reset();
                                 item.stageFailure = std::current_exception();
                             }
                         };
                     },
                     [state](uint32_t waveIndex) {
                         const auto &item = state->workerImports[state->importWave[waveIndex]];
                         return item.error.empty() ? state->workerMetadata[item.assetIndex].textureWorkingBytes : 0;
                     });
    return true;
}

bool AssetDatabase::ContinuePendingImportMerge(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::ImportMerge)
        throw std::logic_error("AssetDatabase import merge phase has invalid state");

    const auto ownerStarted = std::chrono::steady_clock::now();
    size_t processed = 0;
    auto &workingSet = state->stagedWorkingSet;
    if (!state->importMergeInitialized) {
        state->metadataWrites.reserve(state->pendingImports.size() * 3);
        state->committedDependencies = state->restoredDependencies;
        state->importMergeInitialized = true;
    }

    while (state->importResultMergeCursor < state->workerImports.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        auto &item = state->workerImports[state->importResultMergeCursor++];
        const auto &asset = state->pendingImports[item.assetIndex];
        if (item.producerThread != m_ownerThread)
            ++m_lastRefreshWorkerImporterCount;
        if (m_isStartupRefresh && !item.error.empty())
            RequireUnchangedFingerprint(asset.path, asset.source);
        try {
            if (!item.error.empty())
                throw std::runtime_error(item.error);
            if (!item.artifact)
                throw std::logic_error("Worker importer completed without an artifact");
            item.artifact->skeletonDefinition.reset();
            ResolveImportedDependencyPathHints(*item.artifact, workingSet.pathToGuid, asset.path);
            ValidateImportedDependencyIdentities(*item.artifact, asset.path);
            ValidateModelMaterialTargets(*item.artifact, [&workingSet](const std::string &guid) {
                const auto found = workingSet.metas.find(guid);
                return found == workingSet.metas.end() ? nullptr : found->second;
            });
            if (item.coldModelPreparationFailure)
                std::rethrow_exception(item.coldModelPreparationFailure);
            std::vector<DocumentTransactionEntry> runtimeArtifactWrites;
            if (item.stagedTexture)
                runtimeArtifactWrites.push_back(std::move(*item.stagedTexture));
            else if (!item.coldModelWrites.empty())
                runtimeArtifactWrites = std::move(item.coldModelWrites);
            else
                runtimeArtifactWrites = TakeRuntimeArtifactWrites(item.artifact->runtimeCpuArtifacts, asset.guid,
                                                                  item.request.resourceType, m_projectRoot);
            std::vector<std::string> artifactPaths;
            for (const auto &write : runtimeArtifactWrites)
                artifactPaths.push_back(write.path);
            state->artifactWriteScopes.push_back(PathWriteScope::BeginWrite(artifactPaths));
            if (item.stagedTexture)
                state->stagedTextureGuids.insert(asset.guid);
            workingSet.metas[asset.guid] = std::make_shared<InxResourceMeta>(std::move(item.artifact->metadata));
            workingSet.importResults[asset.guid] = {true, {}};
            for (auto &runtimeArtifactWrite : runtimeArtifactWrites)
                state->metadataWrites.push_back(std::move(runtimeArtifactWrite));
        } catch (const std::exception &exception) {
            const auto error = Utf8Diagnostic(exception.what());
            workingSet.importResults[asset.guid] = {false, error};
            INXLOG_ERROR_INTERNAL("Asset import failed for '", asset.path, "': ", error);
        }
        if (item.coldModelStageFailure && workingSet.importResults.at(asset.guid).succeeded)
            std::rethrow_exception(item.coldModelStageFailure);
        if (item.profile) {
            item.profile->succeeded = workingSet.importResults.at(asset.guid).succeeded;
            m_lastRefreshImportProfile.push_back(std::move(*item.profile));
            item.profile.reset();
        }
        ++processed;
    }

    while (state->importResultMergeCursor == state->workerImports.size() &&
           state->metadataWritePrepareCursor < state->pendingImports.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto assetIndex = state->metadataWritePrepareCursor++;
        auto &asset = state->pendingImports[assetIndex];
        state->committedDependencies.try_emplace(asset.guid, std::vector<std::string>{});
        if (asset.persistMetadata) {
            const auto metadata = workingSet.metas.find(asset.guid);
            if (metadata == workingSet.metas.end() || !metadata->second) {
                workingSet.importResults[asset.guid] = {false, "Pending import has no metadata to persist"};
                asset.persistMetadata = false;
            } else {
                state->metadataOutputs.push_back({assetIndex, metadata->second});
            }
        }
        ++processed;
    }

    while (state->metadataWritePrepareCursor == state->pendingImports.size() &&
           state->dependencyMergeCursor < state->workerImports.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto &item = state->workerImports[state->dependencyMergeCursor++];
        const auto &asset = state->pendingImports[item.assetIndex];
        const auto result = workingSet.importResults.find(asset.guid);
        if (result != workingSet.importResults.end() && result->second.succeeded && item.artifact &&
            item.artifact->dependenciesAuthoritative) {
            state->committedDependencies[asset.guid] = item.artifact->dependencies;
        }
        ++processed;
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double, std::milli>(now - ownerStarted).count();
    state->ownerFinalizeMilliseconds += elapsed;
    state->ownerMergeMaxSliceMilliseconds = std::max(state->ownerMergeMaxSliceMilliseconds, elapsed);
    ++state->ownerMergeSliceCount;
    if (state->importResultMergeCursor != state->workerImports.size() ||
        state->metadataWritePrepareCursor != state->pendingImports.size() ||
        state->dependencyMergeCursor != state->workerImports.size())
        return false;

    m_lastRefreshImportMilliseconds = std::chrono::duration<double, std::milli>(now - state->importStarted).count();
    if (state->profileImports && state->coldModelStageBytes)
        INXLOG_DIAGNOSTIC("AssetDatabase cold GLB private texture bytes=", state->coldModelStageBytes);
    state->metadataWriteStarted = now;
    if (state->metadataOutputs.empty())
        BeginRefreshMetadataTransaction(state);
    else
        QueueRefreshMetadataOutput(state, PendingRefreshCommit::Phase::MetadataOutputPlan);
    return true;
}

void AssetDatabase::QueueRefreshMetadataOutput(const std::shared_ptr<PendingRefreshCommit> &state,
                                               PendingRefreshCommit::Phase phase)
{
    using Phase = PendingRefreshCommit::Phase;
    const auto storageBytes = [state, phase](uint32_t index) {
        const auto &output = state->metadataOutputs[index];
        return output.workspace + (phase == Phase::MetadataOutputStage ? output.bytes + 64 : 0);
    };
    const auto stage = phase == Phase::MetadataOutputPlan      ? CatalogIoStage::MetadataPlan
                       : phase == Phase::MetadataOutputMeasure ? CatalogIoStage::SidecarMeasure
                                                               : CatalogIoStage::SidecarStage;
    const bool bounded = m_frameWork && phase != Phase::MetadataOutputPlan;
    QueueCatalogWork(
        m_refreshWork, stage, static_cast<uint32_t>(state->metadataOutputs.size()),
        [this, state, phase, storageBytes, bounded](uint32_t index, auto storage) {
            auto &output = state->metadataOutputs[index];
            if (bounded && !storage && !output.failure) {
                const auto bytes = storageBytes(index);
                const auto reason = bytes > m_frameWork->CpuStorageLimit()
                                        ? " bytes, exceeding the configured CPU capacity"
                                        : " bytes; retry when CPU capacity is available";
                output.failure = std::make_exception_ptr(
                    std::runtime_error("metadata output requires " + std::to_string(bytes) + reason));
            }
            return [state, phase, index, storage = std::move(storage)]() mutable {
                auto claim = std::move(storage);
                auto &output = state->metadataOutputs[index];
                if (output.failure)
                    return;
                auto &asset = state->pendingImports[output.assetIndex];
                try {
                    if (phase == Phase::MetadataOutputPlan) {
                        output.workspace = EstimateMetadataDocumentWorkspace(*output.metadata) + sizeof(MetadataOutput);
                    } else if (phase == Phase::MetadataOutputMeasure) {
                        MetadataOutput measurement;
                        measurement.Encode(output.metadata->SerializeDocumentPortable(state->projectRoot));
                        output.fingerprint = measurement.Fingerprint();
                        const auto &consumed = asset.expectedMetadata.value();
                        asset.persistMetadata = !consumed.exists || consumed.size != measurement.Size() ||
                                                consumed.contentHash != output.fingerprint;
                        if (asset.persistMetadata)
                            output.bytes = measurement.Size();
                        else
                            asset.meta = {consumed.size, consumed.modifiedNs};
                    } else {
                        std::string content(output.bytes, '\0');
                        MetadataOutput encoding(&content);
                        encoding.Encode(output.metadata->SerializeDocumentPortable(state->projectRoot));
                        if (encoding.Size() != output.bytes ||
                            detail::FileFingerprint::Of(content) != output.fingerprint)
                            throw std::runtime_error("portable metadata changed between measurement and staging: " +
                                                     asset.path);
                        if (claim)
                            claim->ReduceTo(content.capacity() + 1);
                        DocumentTransactionEntry entry(InxResourceMeta::GetMetaFilePath(asset.path), std::move(content),
                                                       asset.expectedMetadata);
                        entry.preclaimedStorage = std::move(claim);
                        output.write = DocumentTransaction::Stage(state->projectRoot, entry);
                        output.staged.emplace(std::move(entry));
                    }
                } catch (...) {
                    output.failure = std::current_exception();
                }
            };
        },
        bounded ? CatalogWork::StoragePlan(storageBytes) : CatalogWork::StoragePlan{});
    state->phase = phase;
}

bool AssetDatabase::AreMetadataOutputsComplete(const PendingRefreshCommit &state)
{
    return std::all_of(state.metadataOutputs.begin(), state.metadataOutputs.end(),
                       [](const auto &output) { return !output.write || output.write->IsComplete(); });
}

void AssetDatabase::ServiceMetadataOutputs(PendingRefreshCommit &state, bool drain)
{
    for (auto &output : state.metadataOutputs) {
        if (!output.write)
            continue;
        if (!drain) {
            output.write->Expedite();
            continue;
        }
        try {
            output.write->Wait();
        } catch (...) {
            output.failure = std::current_exception();
        }
        output.write.reset();
    }
}

void AssetDatabase::BeginRefreshMetadataTransaction(const std::shared_ptr<PendingRefreshCommit> &state)
{
    // Several source scenes/Prefabs can cook the same immutable stream in one
    // refresh. The transaction owns one write per content-addressed product.
    std::unordered_set<std::string> inlineMeshes;
    state->metadataWrites.erase(std::remove_if(state->metadataWrites.begin(), state->metadataWrites.end(),
                                               [&](const auto &write) {
                                                   return write.path.find("/Library/Artifacts/Mesh/Inline/") !=
                                                              std::string::npos &&
                                                          !inlineMeshes.insert(write.path).second;
                                               }),
                                state->metadataWrites.end());
    const bool validateSources = !state->metadataWrites.empty() || !state->pendingImports.empty();
    state->phase =
        validateSources ? PendingRefreshCommit::Phase::MetadataWrite : PendingRefreshCommit::Phase::FileStateMerge;
    if (validateSources) {
        const std::string projectRoot = m_projectRoot;
        const std::string journalPath = m_assetTransactionJournalPath;
        const std::string assetIndexPath = m_assetIndexPath;
        QueueCatalogJob(
            m_refreshWork, CatalogIoStage::Persist,
            [state, projectRoot, journalPath, assetIndexPath, writes = std::move(state->metadataWrites)]() mutable {
                try {
                    for (size_t index = 0; index < state->pendingImports.size(); ++index) {
                        const auto &asset = state->pendingImports[index];
                        RequireUnchangedFingerprint(asset.path, asset.source);
                        const auto &prepared = state->workerMetadata[index];
                        if (const auto &revision = prepared.textureRevision)
                            RequireFileRevisionCurrent(asset.path, *revision);
                        if (!asset.persistMetadata && asset.expectedMetadata) {
                            const auto path = InxResourceMeta::GetMetaFilePath(asset.path);
                            const bool current = prepared.sidecarRevision
                                                     ? IsFileRevisionCurrent(ToFsPath(path), *prepared.sidecarRevision)
                                                     : CaptureAtomicFileState(path) == *asset.expectedMetadata;
                            if (!current)
                                throw std::runtime_error("asset metadata changed before refresh publication: " +
                                                         asset.path);
                        }
                    }
                    if (writes.empty())
                        return;
                    const DocumentTransactionStats stats = DocumentTransaction::Commit(
                        projectRoot, journalPath, std::move(writes), {assetIndexPath}, state->writeScope);
                    state->stagedBytes = stats.preparedBytes;
                    state->stagingMilliseconds = stats.prepareMilliseconds;
                    state->journalBytes = stats.journalBytes;
                    state->journalSerializeMilliseconds = stats.serializeMilliseconds;
                    state->journalWriteMilliseconds = stats.journalWriteMilliseconds;
                    state->journalApplyMilliseconds = stats.applyMilliseconds;
                    state->committedMetadataFingerprints.clear();
                    state->committedMetadataFingerprints.reserve(stats.committedFileStates.size());
                    const auto metaSuffix = FoldFilesystemPathCase(".meta");
                    for (const auto &file : stats.committedFileStates) {
                        if (file.path.size() > metaSuffix.size() &&
                            file.path.compare(file.path.size() - metaSuffix.size(), metaSuffix.size(), metaSuffix) == 0)
                            state->committedMetadataFingerprints.emplace(
                                file.path.substr(0, file.path.size() - metaSuffix.size()),
                                AssetFileFingerprint{file.state.size, file.state.modifiedNs});
                    }
                } catch (...) {
                    state->metadataWriteFailure = std::current_exception();
                }
            });
    }
}

bool AssetDatabase::ContinuePendingFileStateMerge(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::FileStateMerge)
        throw std::logic_error("AssetDatabase file-state merge phase has invalid state");

    const auto ownerStarted = std::chrono::steady_clock::now();
    size_t processed = 0;
    while (state->fileStateMergeCursor < state->pendingImports.size() &&
           HasOwnerMergeBudget(m_frameWork, ownerStarted, processed)) {
        const auto &asset = state->pendingImports[state->fileStateMergeCursor++];
        AssetFileFingerprint meta = asset.meta;
        if (asset.persistMetadata) {
            const auto committed = state->committedMetadataFingerprints.find(asset.normalizedPath);
            if (committed == state->committedMetadataFingerprints.end())
                throw std::logic_error("metadata transaction did not return a committed fingerprint");
            meta = committed->second;
        }
        state->stagedWorkingSet.fileStates[asset.normalizedPath] = {asset.source, meta, asset.readOnly};
        ++processed;
    }

    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ownerStarted).count();
    state->ownerFinalizeMilliseconds += elapsed;
    state->ownerMergeMaxSliceMilliseconds = std::max(state->ownerMergeMaxSliceMilliseconds, elapsed);
    ++state->ownerMergeSliceCount;
    if (state->fileStateMergeCursor != state->pendingImports.size())
        return false;
    state->phase = PendingRefreshCommit::Phase::ReadyToBuildIndex;
    return true;
}

AssetIndex AssetDatabase::BuildDerivedIndexArtifact(
    const WorkingSet &workingSet, const std::unordered_map<std::string, std::vector<std::string>> &dependenciesByGuid,
    const std::string &normalizedProjectRoot, const AssetIndexRoots &scanRoots)
{
    AssetIndex index;
    index.Reset(normalizedProjectRoot, scanRoots);
    for (const auto &[normalizedPath, guid] : workingSet.pathToGuid) {
        const auto path = workingSet.guidToPath.find(guid);
        if (path == workingSet.guidToPath.end())
            throw std::logic_error("AssetIndex build found an incomplete GUID/path mapping");
        const auto metadata = workingSet.metas.find(guid);
        if (metadata == workingSet.metas.end() || !metadata->second)
            throw std::logic_error("AssetIndex build found a missing metadata artifact");
        const auto fileState = workingSet.fileStates.find(normalizedPath);
        if (fileState == workingSet.fileStates.end())
            throw std::logic_error("AssetIndex build found a missing file-state artifact");

        AssetIndexEntry entry;
        entry.normalizedPath = normalizedPath;
        entry.guid = guid;
        entry.resourceType = metadata->second->GetResourceType();
        const std::string artifactRelativePath = RuntimeArtifactRelativePath(guid, entry.resourceType);
        if (!artifactRelativePath.empty()) {
            std::error_code artifactError;
            const auto artifactPath = ToFsPath(normalizedProjectRoot) / std::filesystem::u8path(artifactRelativePath);
            if (std::filesystem::is_regular_file(artifactPath, artifactError) && !artifactError)
                entry.artifactPath = artifactRelativePath;
        }
        entry.source = fileState->second.source;
        entry.meta = fileState->second.meta;
        entry.readOnly = fileState->second.readOnly;
        entry.metadata = *metadata->second;
        if (entry.metadata.HasKey("content_hash"))
            entry.contentHash = entry.metadata.GetDataAs<std::string>("content_hash");
        const auto dependencies = dependenciesByGuid.find(guid);
        if (dependencies != dependenciesByGuid.end())
            entry.dependencies = dependencies->second;
        if (entry.metadata.HasKey("import_document"))
            entry.dependencies = {entry.metadata.GetDataAs<std::string>("import_owner_guid")};
        const auto importResult = workingSet.importResults.find(guid);
        if (importResult != workingSet.importResults.end()) {
            entry.importSucceeded = importResult->second.succeeded;
            entry.importError = importResult->second.error;
        }
        if (entry.importSucceeded && entry.contentHash.empty())
            throw std::logic_error("AssetIndex build found a successful import without a content hash");
        index.Upsert(std::move(entry));
    }
    return index;
}

std::shared_ptr<AssetDatabase::QuerySnapshot> AssetDatabase::BuildQuerySnapshotArtifact(
    const std::unordered_map<std::string, std::string> &guidToPath,
    const std::unordered_map<std::string, std::string> &pathToGuid,
    const std::unordered_map<std::string, std::shared_ptr<InxResourceMeta>> &metas,
    const std::unordered_map<std::string, CachedFileState> &fileStates,
    const std::unordered_map<std::string, ImportResultState> &importResults, uint64_t generation, bool includeCatalog)
{
    auto snapshot = std::make_shared<QuerySnapshot>();
    snapshot->generation = generation;
    snapshot->guidToPath = guidToPath;
    snapshot->pathToGuid = pathToGuid;
    snapshot->metas.reserve(metas.size());
    for (const auto &[guid, metadata] : metas) {
        if (!metadata)
            throw std::logic_error("Query snapshot build found null metadata");
        snapshot->metas.emplace(guid, metadata);
    }
    BuildShaderIdIndex(*snapshot);
    for (const auto &[guid, result] : importResults)
        if (!result.succeeded)
            snapshot->importErrors.emplace(guid, result.error);

    auto catalog = std::make_shared<AssetCatalogSnapshot>();
    catalog->m_generation = generation;
    for (const auto &[guid, path] : guidToPath)
        if (IsRaySurfaceCandidate(*metas.at(guid)))
            catalog->m_raySurfaceSources.emplace_back(guid, path);
    std::sort(catalog->m_raySurfaceSources.begin(), catalog->m_raySurfaceSources.end());
    if (!includeCatalog) {
        snapshot->catalog = std::move(catalog);
        return snapshot;
    }
    catalog->m_directories.reserve(pathToGuid.size());
    for (const auto &[normalizedPath, guid] : pathToGuid) {
        const auto mappedPath = guidToPath.find(guid);
        if (mappedPath == guidToPath.end())
            throw std::logic_error("Query snapshot path map references an unknown GUID");
        const auto metadata = metas.find(guid);
        if (metadata == metas.end() || !metadata->second)
            throw std::logic_error("Query snapshot path map references missing metadata");
        if (metadata->second->HasKey("import_owner_guid"))
            continue; // Project lists these below their model, not as loose source files.
        const auto fileState = fileStates.find(normalizedPath);
        if (fileState == fileStates.end())
            throw std::logic_error("Query snapshot path map references missing file state");

        AssetCatalogEntry entry;
        entry.guid = guid;
        entry.path = mappedPath->second;
        entry.name = FromFsPath(ToFsPath(entry.path).filename());
        entry.sortKey = entry.name;
        for (char &character : entry.sortKey) {
            if (character >= 'A' && character <= 'Z')
                character = static_cast<char>(character + ('a' - 'A'));
        }
        entry.resourceType = metadata->second->GetResourceType();
        entry.source = fileState->second.source;
        const auto importError = snapshot->importErrors.find(guid);
        if (importError != snapshot->importErrors.end())
            entry.importError = importError->second;
        const size_t separator = normalizedPath.find_last_of('/');
        const std::string parent = separator == std::string::npos ? std::string{} : normalizedPath.substr(0, separator);
        catalog->m_directories[parent].push_back(std::move(entry));
    }
    for (auto &[directory, entries] : catalog->m_directories) {
        (void)directory;
        std::sort(entries.begin(), entries.end(), [](const AssetCatalogEntry &left, const AssetCatalogEntry &right) {
            if (left.sortKey != right.sortKey)
                return left.sortKey < right.sortKey;
            return left.path < right.path;
        });
    }
    snapshot->catalog = std::move(catalog);
    return snapshot;
}

void AssetDatabase::BeginPendingIndexBuild(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state || state->phase != PendingRefreshCommit::Phase::ReadyToBuildIndex)
        throw std::logic_error("AssetDatabase index build phase has invalid state");

    auto &working = state->stagedWorkingSet;
    ExpandModelSubAssets(working.guidToPath, working.pathToGuid, working.metas, working.fileStates,
                         working.importResults);
    for (const auto &[guid, metadata] : working.metas)
        if (metadata->HasKey("import_document"))
            state->committedDependencies[guid] = {metadata->GetDataAs<std::string>("import_owner_guid")};

    const auto scanRoots = CaptureScanRootIdentity();
    const bool reusedLoadedIndex =
        state->stagedWorkingSet.assetIndex.ScanRoots() == scanRoots && state->pendingImports.empty() &&
        m_lastRefreshReusedCount == state->scanArtifact.files.size() &&
        state->stagedWorkingSet.guidToPath.size() == state->stagedWorkingSet.assetIndex.Size() &&
        state->scanArtifact.files.size() == CountSourceAssets(state->stagedWorkingSet.assetIndex);
    state->indexRebuildRequired = !reusedLoadedIndex;
    const std::string normalizedProjectRoot = FilesystemPathKey(m_projectRoot);
    const std::string assetIndexPath = m_assetIndexPath;
    const std::string assetStartupCachePath = m_assetStartupCachePath;
    const uint64_t queryGeneration = m_queryGeneration + 1;
    state->expectedDependencyGeneration = m_dependencyGraph->GetAssetGeneration();
    const uint64_t dependencyGeneration = state->expectedDependencyGeneration + 1;
    state->phase = PendingRefreshCommit::Phase::IndexBuild;
    QueueCatalogJob(
        m_refreshWork, CatalogIoStage::Index,
        [state, normalizedProjectRoot, scanRoots, assetIndexPath, assetStartupCachePath, queryGeneration,
         dependencyGeneration] {
            try {
                if (state->indexRebuildRequired) {
                    state->indexProducerThread = std::this_thread::get_id();
                    const auto buildStarted = std::chrono::steady_clock::now();
                    AssetIndex index = BuildDerivedIndexArtifact(state->stagedWorkingSet, state->committedDependencies,
                                                                 normalizedProjectRoot, scanRoots);
                    state->indexBuildMilliseconds =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStarted)
                            .count();
                    const auto saveStarted = std::chrono::steady_clock::now();
                    index.Save(assetIndexPath, state->writeScope);
                    index.Save(assetStartupCachePath, state->writeScope);
                    state->indexSaveMilliseconds =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - saveStarted)
                            .count();
                    state->builtAssetIndex = std::move(index);
                } else {
                    // A valid live index may predate the startup-cache feature.
                    // Publish its immutable snapshot asynchronously so a later
                    // metadata transaction can invalidate AssetIndex.json without
                    // turning the next launch into a full source-tree scan.
                    const auto saveStarted = std::chrono::steady_clock::now();
                    state->stagedWorkingSet.assetIndex.Save(assetStartupCachePath, state->writeScope);
                    state->indexSaveMilliseconds =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - saveStarted)
                            .count();
                }

                state->queryProducerThread = std::this_thread::get_id();
                const auto queryStarted = std::chrono::steady_clock::now();
                state->builtQuerySnapshot =
                    BuildQuerySnapshotArtifact(state->stagedWorkingSet.guidToPath, state->stagedWorkingSet.pathToGuid,
                                               state->stagedWorkingSet.metas, state->stagedWorkingSet.fileStates,
                                               state->stagedWorkingSet.importResults, queryGeneration);
                state->queryBuildMilliseconds =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - queryStarted).count();

                state->dependencyProducerThread = std::this_thread::get_id();
                const auto dependencyStarted = std::chrono::steady_clock::now();
                state->builtDependencySnapshot =
                    AssetDependencyGraph::BuildAssetSnapshot(state->committedDependencies, dependencyGeneration);
                state->dependencyBuildMilliseconds =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dependencyStarted)
                        .count();
            } catch (...) {
                state->indexBuildFailure = std::current_exception();
            }
        });
}

void AssetDatabase::FinalizePendingRefreshCommit(const std::shared_ptr<PendingRefreshCommit> &state)
{
    if (!state)
        throw std::invalid_argument("AssetDatabase refresh commit state cannot be null");
    if (state->phase != PendingRefreshCommit::Phase::ReadyToFinalize)
        throw std::logic_error("AssetDatabase refresh commit is not ready to finalize");
    if (!state->builtQuerySnapshot || state->builtQuerySnapshot->generation != m_queryGeneration + 1 ||
        !state->builtQuerySnapshot->catalog ||
        state->builtQuerySnapshot->catalog->GetGeneration() != state->builtQuerySnapshot->generation)
        throw std::logic_error("AssetDatabase refresh query artifact has an invalid generation");
    if (!state->builtDependencySnapshot ||
        state->builtDependencySnapshot->GetGeneration() != state->expectedDependencyGeneration + 1 ||
        m_dependencyGraph->GetAssetGeneration() != state->expectedDependencyGeneration)
        throw std::logic_error("AssetDatabase refresh dependency artifact is stale");
    const auto finalizeStarted = std::chrono::steady_clock::now();
    const auto previousSnapshot = LoadQuerySnapshot();
    WorkingSet previousWorkingSet = TakeWorkingSet();
    InstallWorkingSet(std::move(state->stagedWorkingSet));
    auto restorePreviousWorkingSet = MakeScopeExit([this, &previousWorkingSet] {
        (void)TakeWorkingSet();
        InstallWorkingSet(std::move(previousWorkingSet));
    });

    m_dependencyGraph->InstallAssetSnapshot(std::move(state->builtDependencySnapshot));
    m_assetIndexDirty = false;
    const auto publishStarted = std::chrono::steady_clock::now();
    InstallQuerySnapshot(std::move(state->builtQuerySnapshot));
    m_lastRefreshPublishMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - publishStarted).count();
    m_lastRefreshCommitMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - state->commitStarted).count();
    m_lastRefreshOwnerMergeMaxSliceMilliseconds = state->ownerMergeMaxSliceMilliseconds;
    m_lastRefreshOwnerMergeSliceCount = state->ownerMergeSliceCount;
    m_lastRefreshFinalizeMilliseconds =
        state->ownerFinalizeMilliseconds +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - finalizeStarted).count();
    restorePreviousWorkingSet.Release();
    if (!state->metadataShaderDiagnostics.empty())
        m_editorStartupShaderDiagnostics = std::move(state->metadataShaderDiagnostics);
    PublishRefreshAssetEvents(previousWorkingSet);
    PublishModelSubAssetEvents(previousSnapshot);
    for (auto &item : state->workerMetadata)
        item.writeScope.Close();
    state->artifactWriteScopes.clear();
    state->writeScope.Close();
}

bool AssetDatabase::IsReadOnlyPath(const std::string &normalizedPath) const
{
    for (const auto &root : m_readOnlyScanRoots) {
        if (IsFilesystemPathWithin(normalizedPath, root))
            return true;
    }
    return false;
}

void AssetDatabase::RebuildDerivedIndex()
{
    WorkingSet workingSet = TakeWorkingSet();
    auto restoreWorkingSet = MakeScopeExit([this, &workingSet] { InstallWorkingSet(std::move(workingSet)); });
    std::vector<std::string> indexedGuids;
    indexedGuids.reserve(workingSet.guidToPath.size());
    for (const auto &[guid, path] : workingSet.guidToPath) {
        (void)path;
        indexedGuids.push_back(guid);
    }
    const auto dependencySets = m_dependencyGraph->GetDependenciesBatch(indexedGuids);
    std::unordered_map<std::string, std::vector<std::string>> dependenciesByGuid;
    dependenciesByGuid.reserve(dependencySets.size());
    for (const auto &[guid, dependencies] : dependencySets)
        dependenciesByGuid.emplace(guid, std::vector<std::string>(dependencies.begin(), dependencies.end()));
    workingSet.assetIndex = BuildDerivedIndexArtifact(workingSet, dependenciesByGuid, FilesystemPathKey(m_projectRoot),
                                                      CaptureScanRootIdentity());
    InstallWorkingSet(std::move(workingSet));
    restoreWorkingSet.Release();
}

void AssetDatabase::FlushDerivedIndex(bool waitForPendingScan)
{
    AssertMutationThread("FlushDerivedIndex");
    if (!waitForPendingScan && (IsRefreshPending() || IsModelReimportPublishing() || IsWatcherImportPending())) {
        // Shutdown path: the derived index is a startup cache, and the next
        // launch revalidates it against the real asset state anyway. Blocking
        // engine teardown on a full background project scan (worst case:
        // quitting right after startup) trades seconds of exit latency for a
        // cache write we can simply skip.
        INXLOG_INFO("FlushDerivedIndex skipped: asset catalog work is still pending at shutdown");
        return;
    }
    CompleteRuntimeArtifactPublication();
    if (!m_assetIndexDirty)
        return;
    const auto writeScope = PathWriteScope::BeginWrite({m_assetIndexPath, m_assetStartupCachePath});
    RebuildDerivedIndex();
    m_assetIndex.Save(m_assetIndexPath, writeScope);
    m_assetIndex.Save(m_assetStartupCachePath, writeScope);
    m_assetIndexDirty = false;
}

} // namespace infernux
