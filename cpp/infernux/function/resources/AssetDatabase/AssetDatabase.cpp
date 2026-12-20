/**
 * @file AssetDatabase.cpp
 * @brief Core AssetDatabase lifecycle, working-set & snapshot publication, runtime catalog, and queries.
 *
 * Asynchronous scan, refresh waves & index build -> AssetDatabaseRefresh.cpp
 * Asset import, reimport, watcher, model apply, move & delete -> AssetDatabaseImportAndMutation.cpp
 */

#include "AssetDatabaseInternal.h"

namespace infernux
{

const std::vector<AssetCatalogEntry> &AssetCatalogSnapshot::GetDirectory(const std::string &normalizedDirectory) const
{
    static const std::vector<AssetCatalogEntry> empty;
    const auto found = m_directories.find(normalizedDirectory);
    return found != m_directories.end() ? found->second : empty;
}

AssetDatabase::AssetDatabase()
{
    m_querySnapshot = std::make_shared<const QuerySnapshot>();
    // Loaders are populated later by AssetRegistry::PopulateAssetDatabaseLoaders()
    // after all IAssetLoader plug-ins have been registered.
}

AssetDatabase::~AssetDatabase()
{
    WaitForCatalogWork(m_refreshWork);
    WaitForCatalogWork(m_applyWork);
    WaitForCatalogWork(m_watcherWork);
    WaitForCatalogWork(m_runtimeCatalogWork);
}

AssetDatabase::RuntimeContentMount::~RuntimeContentMount()
{
    if (!mountId.empty())
        vfs::VfsRegistry::Instance().Unmount(mountId);
}

AssetRegistry *AssetDatabase::BoundRegistry() const
{
    auto &registry = AssetRegistry::Instance();
    return registry.GetAssetDatabase() == this ? &registry : nullptr;
}

std::string AssetDatabase::GetRuntimeArtifactPath(const std::string &guid, ResourceType type) const
{
    const std::string relative = RuntimeArtifactRelativePath(guid, type);
    if (relative.empty() || m_projectRoot.empty())
        return {};
    return FromFsPath(ToFsPath(RuntimeArtifactRoot(guid)) / std::filesystem::u8path(relative));
}

std::string AssetDatabase::GetSceneMeshArtifactPath(const std::string &key) const
{
    return FromFsPath(ToFsPath(RuntimeArtifactRoot("cached-mesh:" + key)) /
                      ToFsPath(SceneMeshArtifacts::RelativePath(key)));
}

std::string AssetDatabase::GetSkinnedMeshArtifactPath(const std::string &guid) const
{
    const std::string relative =
        RuntimeArtifactRelativePath(guid, ResourceType::Mesh, ImportArtifact::RuntimeArtifactKind::SkinnedMesh);
    if (m_projectRoot.empty())
        return {};
    return FromFsPath(ToFsPath(RuntimeArtifactRoot(guid)) / std::filesystem::u8path(relative));
}

std::string AssetDatabase::RuntimeArtifactRoot(const std::string &guid) const
{
    if (m_cookedRuntimeCatalogInstalled) {
        const auto snapshot = LoadQuerySnapshot();
        if (const auto &roots = snapshot->runtimeArtifactRoots) {
            const auto root = roots->find(guid);
            if (root != roots->end())
                return root->second;
        }
    }
    return m_projectRoot;
}

bool AssetDatabase::HasCurrentMeshArtifacts(const std::string &guid) const
{
    const auto primary = ToFsPath(GetRuntimeArtifactPath(guid, ResourceType::Mesh));
    const auto skinned = ToFsPath(GetSkinnedMeshArtifactPath(guid));
    return HasCurrentRuntimeArtifactHeader(primary, ResourceType::Mesh, ImportArtifact::RuntimeArtifactKind::Primary) &&
           HasCurrentRuntimeArtifactHeader(skinned, ResourceType::Mesh,
                                           ImportArtifact::RuntimeArtifactKind::SkinnedMesh);
}

bool AssetDatabase::IsModelReimportPending() const noexcept
{
    return m_pendingModelReimport && m_pendingModelReimport->phase != PendingModelReimport::Phase::Complete;
}

bool AssetDatabase::IsModelReimportPublishing() const noexcept
{
    return m_pendingModelReimport && (m_pendingModelReimport->phase == PendingModelReimport::Phase::Write ||
                                      m_pendingModelReimport->phase == PendingModelReimport::Phase::Publish);
}

bool AssetDatabase::IsDeliveringModelReimport() const noexcept
{
    return m_pendingModelReimport && m_pendingModelReimport->phase == PendingModelReimport::Phase::Publish;
}

bool AssetDatabase::IsStagingRuntimeArtifact(const std::string &guid, ResourceType type) const noexcept
{
    if (type == ResourceType::Mesh && m_pendingRefreshCommit &&
        m_pendingRefreshCommit->phase != PendingRefreshCommit::Phase::ReadyToFinalize)
        return true;
    if (type == ResourceType::Texture && m_pendingRefreshCommit &&
        m_pendingRefreshCommit->phase >= PendingRefreshCommit::Phase::MetadataWrite &&
        m_pendingRefreshCommit->phase != PendingRefreshCommit::Phase::ReadyToFinalize &&
        m_pendingRefreshCommit->stagedTextureGuids.count(guid))
        return true;
    return (IsModelReimportPublishing() && !IsDeliveringModelReimport() &&
            m_pendingModelReimport->artifactGuids.count(guid) != 0) ||
           (m_pendingWatcherImport && m_pendingWatcherImport->writing &&
            m_pendingWatcherImport->artifactGuids.count(guid) != 0);
}

void AssetDatabase::CompleteRuntimeArtifactPublication()
{
    AssertMutationThread("CompleteRuntimeArtifactPublication");
    if (m_pendingWatcherImport && m_pendingWatcherImport->writing)
        CompletePendingWatcherImport();
    else if (IsModelReimportPublishing())
        CompletePendingModelReimport();
    else if (IsRefreshPending())
        CompletePendingRefresh();
}

void AssetDatabase::AssertMutationThread(const char *operation) const
{
    if (!m_initialized)
        throw std::logic_error(std::string("AssetDatabase::") + operation + " requires Initialize()");
    if (std::this_thread::get_id() != m_ownerThread)
        throw std::logic_error(std::string("AssetDatabase::") + operation + " must run on its owner thread");
}

void AssetDatabase::AssertNoPendingCommit(const char *operation) const
{
    if (m_pendingRefreshCommit)
        throw std::logic_error(std::string("AssetDatabase::") + operation +
                               " is unavailable while a refresh commit is pending");
    if (IsModelReimportPublishing())
        throw std::logic_error(std::string("AssetDatabase::") + operation +
                               " is unavailable while a model Apply commit is pending");
    if (m_pendingWatcherImport && m_pendingWatcherImport->writing)
        throw std::logic_error(std::string("AssetDatabase::") + operation +
                               " is unavailable while an external import commit is pending");
}

bool AssetDatabase::IsOwnerThread() const
{
    return m_initialized && std::this_thread::get_id() == m_ownerThread;
}

bool AssetDatabase::CanReadWorkingSet() const
{
    return IsOwnerThread() && !m_pendingRefreshCommit;
}

AssetDatabase::WorkingSet AssetDatabase::TakeWorkingSet()
{
    WorkingSet result;
    result.guidToPath.swap(m_guidToPath);
    result.pathToGuid.swap(m_pathToGuid);
    result.metas.swap(m_metas);
    result.fileStates.swap(m_fileStates);
    result.importResults.swap(m_importResults);
    result.assetIndex = std::move(m_assetIndex);
    m_assetIndex = AssetIndex{};
    result.assetIndexDirty = m_assetIndexDirty;
    m_assetIndexDirty = false;
    return result;
}

void AssetDatabase::InstallWorkingSet(WorkingSet workingSet)
{
    m_guidToPath = std::move(workingSet.guidToPath);
    m_pathToGuid = std::move(workingSet.pathToGuid);
    m_metas = std::move(workingSet.metas);
    m_fileStates = std::move(workingSet.fileStates);
    m_importResults = std::move(workingSet.importResults);
    m_assetIndex = std::move(workingSet.assetIndex);
    m_assetIndexDirty = workingSet.assetIndexDirty;
}

std::shared_ptr<const AssetDatabase::QuerySnapshot> AssetDatabase::LoadQuerySnapshot() const
{
    return std::atomic_load_explicit(&m_querySnapshot, std::memory_order_acquire);
}

void AssetDatabase::PublishQuerySnapshot(bool includeCatalog)
{
    ExpandModelSubAssets(m_guidToPath, m_pathToGuid, m_metas, m_fileStates, m_importResults);
    InstallQuerySnapshot(BuildQuerySnapshotArtifact(m_guidToPath, m_pathToGuid, m_metas, m_fileStates, m_importResults,
                                                    m_queryGeneration + 1, includeCatalog));
}

void AssetDatabase::PublishModelSubAssetEvents(const std::shared_ptr<const QuerySnapshot> &previous,
                                               const std::unordered_set<std::string> *changedGuids)
{
    auto *registry = BoundRegistry();
    auto &graph = *m_dependencyGraph;
    const auto publish = [&](const std::string &guid) {
        const auto current = m_metas.find(guid);
        if (current != m_metas.end() && current->second->HasKey("import_document")) {
            const auto owner = current->second->GetDataAs<std::string>("import_owner_guid");
            if (!graph.HasDependency(guid, owner))
                graph.SetAssetDependencies(guid, {owner});
        }
        if (!previous)
            return;
        const auto old = previous->metas.find(guid);
        if (old == previous->metas.end()) {
            if (current != m_metas.end() && current->second->HasKey("import_owner_guid"))
                graph.NotifyEvent(guid, current->second->GetResourceType(), AssetEvent::Modified);
            return;
        }
        const auto &metadata = old->second;
        if (!metadata->HasKey("import_owner_guid"))
            return;
        if (current == m_metas.end()) {
            if (registry)
                registry->RemoveAsset(guid);
            graph.NotifyEvent(guid, metadata->GetResourceType(), AssetEvent::Deleted);
            graph.RemoveAsset(guid);
        } else if (metadata != current->second) {
            auto before = metadata->SerializeDocument();
            auto after = current->second->SerializeDocument();
            if (before == after)
                return;
            const bool moved = previous->guidToPath.at(guid) != m_guidToPath.at(guid);
            if (moved) {
                before["metadata"].erase("file_path");
                after["metadata"].erase("file_path");
            }
            const auto event = moved && before == after ? AssetEvent::Moved : AssetEvent::Modified;
            if (registry) {
                registry->UpdateLoadedAssetPath(guid, m_guidToPath.at(guid));
                if (event == AssetEvent::Modified && current->second->GetResourceType() == ResourceType::Texture)
                    registry->ReloadAsset(guid);
            }
            graph.NotifyEvent(guid, metadata->GetResourceType(), event);
        }
    };
    if (changedGuids) {
        for (const auto &guid : *changedGuids)
            publish(guid);
        return;
    }
    for (const auto &[guid, metadata] : m_metas)
        if (metadata->HasKey("import_owner_guid"))
            publish(guid);
    if (previous)
        for (const auto &[guid, metadata] : previous->metas)
            if (metadata->HasKey("import_owner_guid") && m_metas.find(guid) == m_metas.end())
                publish(guid);
}

void AssetDatabase::UpdateModelSubAssets(const std::string &owner, const QuerySnapshot &previous,
                                         QuerySnapshot &snapshot, std::unordered_set<std::string> &changedGuids)
{
    std::unordered_map<std::string, std::shared_ptr<InxResourceMeta>> children;
    std::string sourcePath;
    if (const auto current = m_metas.find(owner); current != m_metas.end()) {
        sourcePath = ResolveFilesystemPath(m_guidToPath.at(owner));
        VisitModelSubAssets(*current->second, [&](const nlohmann::json &record) {
            auto metadata = ModelSubAssetMetadata(record, owner, sourcePath);
            const auto guid = metadata->GetGuid();
            const auto existing = m_metas.find(guid);
            if ((existing != m_metas.end() &&
                 (!existing->second->HasKey("import_owner_guid") ||
                  existing->second->GetDataAs<std::string>("import_owner_guid") != owner)) ||
                !children.emplace(guid, metadata).second)
                throw std::invalid_argument("model sub-asset identity collides with another asset: " + guid);
            if (existing != m_metas.end() && existing->second->SerializeDocument() == metadata->SerializeDocument())
                children.at(guid) = existing->second;
        });
    }
    if (const auto old = previous.metas.find(owner); old != previous.metas.end()) {
        VisitModelSubAssets(*old->second, [&](const nlohmann::json &record) {
            const auto guid = record.at("guid").get<std::string>();
            const auto key = IndexedAssetPathKey(previous.guidToPath.at(guid));
            if (const auto mapping = m_pathToGuid.find(key); mapping != m_pathToGuid.end() && mapping->second == guid) {
                m_pathToGuid.erase(mapping);
                m_fileStates.erase(key);
            }
            if (const auto mapping = snapshot.pathToGuid.find(key);
                mapping != snapshot.pathToGuid.end() && mapping->second == guid)
                snapshot.pathToGuid.erase(mapping);
            if (children.find(guid) == children.end()) {
                m_guidToPath.erase(guid);
                m_metas.erase(guid);
                m_importResults.erase(guid);
                snapshot.guidToPath.erase(guid);
                snapshot.metas.erase(guid);
            }
            changedGuids.insert(guid);
        });
    }
    if (children.empty())
        return;
    auto state = m_fileStates.at(IndexedAssetPathKey(sourcePath));
    state.readOnly = true;
    for (auto &[guid, metadata] : children) {
        const auto path = metadata->GetDataAs<std::string>("file_path");
        const auto key = IndexedAssetPathKey(path);
        m_guidToPath[guid] = path;
        m_pathToGuid[key] = guid;
        m_metas[guid] = metadata;
        m_fileStates[key] = state;
        if (const auto result = m_importResults.find(owner); result != m_importResults.end())
            m_importResults[guid] = result->second;
        snapshot.guidToPath[guid] = path;
        snapshot.pathToGuid[key] = guid;
        snapshot.metas[guid] = metadata;
        changedGuids.insert(guid);
    }
}

void AssetDatabase::PublishRefreshAssetEvents(const WorkingSet &previous)
{
    struct Change
    {
        std::string guid;
        ResourceType type;
        AssetEvent event;
        bool moved = false;
    };
    std::vector<Change> changes;
    std::vector<std::string> unavailable;
    for (const auto &[guid, metadata] : previous.metas) {
        if (!metadata->HasKey("import_owner_guid") && m_metas.find(guid) == m_metas.end())
            changes.push_back({guid, metadata->GetResourceType(), AssetEvent::Deleted});
    }
    for (const auto &[guid, metadata] : m_metas) {
        if (metadata->HasKey("import_owner_guid"))
            continue; // Model-owned resources have their own publication below.
        const auto result = m_importResults.find(guid);
        if (result != m_importResults.end() && !result->second.succeeded) {
            const auto oldResult = previous.importResults.find(guid);
            if (oldResult == previous.importResults.end() || oldResult->second.succeeded ||
                oldResult->second.error != result->second.error)
                unavailable.push_back(guid);
            continue;
        }
        const auto old = previous.metas.find(guid);
        if (old == previous.metas.end()) {
            changes.push_back({guid, metadata->GetResourceType(), AssetEvent::Modified});
            continue;
        }
        const auto &path = m_guidToPath.at(guid);
        const auto &oldPath = previous.guidToPath.at(guid);
        const bool moved = path != oldPath;
        const auto oldFile = previous.fileStates.find(FilesystemPathKey(oldPath));
        const auto file = m_fileStates.find(FilesystemPathKey(path));
        const auto oldResult = previous.importResults.find(guid);
        bool modified = oldFile == previous.fileStates.end() || file == m_fileStates.end() ||
                        oldFile->second.source != file->second.source ||
                        (oldResult != previous.importResults.end() && !oldResult->second.succeeded);
        if (!modified && old->second != metadata) {
            // Source observations live in the local index; only authored settings
            // can change the runtime contract without a source change. A path-only
            // move must retain the payload and its published runtime version.
            auto oldSettings = old->second->SerializeDocumentPortable(m_projectRoot);
            auto settings = metadata->SerializeDocumentPortable(m_projectRoot);
            oldSettings["metadata"].erase("file_path");
            settings["metadata"].erase("file_path");
            modified = oldSettings != settings;
        }
        if (modified || moved)
            changes.push_back(
                {guid, metadata->GetResourceType(), modified ? AssetEvent::Modified : AssetEvent::Moved, moved});
    }
    std::sort(changes.begin(), changes.end(),
              [](const Change &left, const Change &right) { return left.guid < right.guid; });
    auto *registry = BoundRegistry();
    const auto shaderAuthor = [&](const Change &change) {
        return change.type == ResourceType::Shader &&
               asset_formats::FindShaderSourceKind(change.event == AssetEvent::Deleted
                                                       ? previous.guidToPath.at(change.guid)
                                                       : m_guidToPath.at(change.guid));
    };
    // Install every CPU cache change before notifying consumers, which may load
    // other changed assets through the already-published catalog.
    if (registry) {
        for (const auto &change : changes) {
            if (change.event == AssetEvent::Deleted) {
                registry->RemoveAsset(change.guid);
                continue;
            }
            if (shaderAuthor(change)) {
                // The grouped program publication owns shader and linked-material versions.
                registry->NotifySourceImported(change.guid, change.type);
                continue;
            }
            if (change.moved)
                registry->UpdateLoadedAssetPath(change.guid, m_guidToPath.at(change.guid));
            if (change.event == AssetEvent::Modified && change.type != ResourceType::Mesh) {
                const bool loaded = registry->IsLoaded(change.guid);
                if (!registry->ReloadAsset(change.guid) && loaded && GetImportError(change.guid).empty())
                    ReportRuntimeLoadFailure(change.guid, "Could not publish refreshed runtime asset: " + change.guid);
            }
        }
    }
    for (const auto &guid : unavailable)
        PublishUnavailableAssetBindings(*this, registry, guid);
    auto &graph = *m_dependencyGraph;
    for (const auto &change : changes) {
        if (change.event == AssetEvent::Modified && !GetImportError(change.guid).empty())
            continue;
        if (shaderAuthor(change)) {
            if (change.event == AssetEvent::Deleted) {
                graph.NotifyEvent(change.guid, change.type, change.event);
                graph.RemoveAsset(change.guid);
                m_refreshedShaderSources.push_back({change.guid, {}, previous.guidToPath.at(change.guid)});
            } else {
                graph.PublishContentChange(change.guid);
                const auto &path = m_guidToPath.at(change.guid);
                const auto old = previous.guidToPath.find(change.guid);
                // First catalog construction and newly staged built-in sources are loaded by scene preparation.
                if (old != previous.guidToPath.end() ||
                    (!previous.metas.empty() && !IsReadOnlyPath(FilesystemPathKey(path))))
                    m_refreshedShaderSources.push_back({change.guid, path, change.moved ? old->second : std::string{}});
            }
            continue;
        }
        if (registry && change.event == AssetEvent::Modified && change.type == ResourceType::Mesh &&
            registry->NotifySourceImported(change.guid, change.type))
            continue;
        graph.NotifyEvent(change.guid, change.type, change.event);
        if (change.event == AssetEvent::Deleted)
            graph.RemoveAsset(change.guid);
    }
}

std::vector<RefreshedShaderSource> AssetDatabase::TakeRefreshedShaderSources()
{
    AssertMutationThread("TakeRefreshedShaderSources");
    return std::exchange(m_refreshedShaderSources, {});
}

bool AssetDatabase::HasEditorRefreshWork() const
{
    return IsRefreshPending() || !m_refreshedShaderSources.empty();
}

std::unordered_set<std::string> AssetDatabase::PublishQuerySnapshotForPaths(const std::vector<std::string> &paths)
{
    const auto previous = LoadQuerySnapshot();
    if (!previous || !previous->catalog || paths.empty()) {
        PublishQuerySnapshot();
        std::unordered_set<std::string> changed;
        for (const auto &[guid, metadata] : m_metas)
            if (metadata->HasKey("import_owner_guid"))
                changed.insert(guid);
        if (previous)
            for (const auto &[guid, metadata] : previous->metas)
                if (metadata->HasKey("import_owner_guid"))
                    changed.insert(guid);
        return changed;
    }

    auto snapshot = std::make_shared<QuerySnapshot>(*previous);
    snapshot->generation = m_queryGeneration + 1;
    auto catalog = std::make_shared<AssetCatalogSnapshot>(*previous->catalog);
    catalog->m_generation = snapshot->generation;

    std::unordered_set<std::string> touchedDirectories;
    std::unordered_set<std::string> touchedPaths;
    std::unordered_set<std::string> touchedGuids;
    std::unordered_set<std::string> modelOwners;
    touchedPaths.reserve(paths.size());
    for (const std::string &path : paths) {
        const std::string normalizedPath = FilesystemPathKey(path);
        if (normalizedPath.empty() || !touchedPaths.insert(normalizedPath).second)
            continue;

        const size_t separator = normalizedPath.find_last_of('/');
        touchedDirectories.insert(separator == std::string::npos ? std::string{} : normalizedPath.substr(0, separator));

        const auto oldMapping = snapshot->pathToGuid.find(normalizedPath);
        if (oldMapping != snapshot->pathToGuid.end()) {
            const std::string oldGuid = oldMapping->second;
            touchedGuids.insert(oldGuid);
            const auto &oldMetadata = snapshot->metas.at(oldGuid);
            if (oldMetadata->HasKey("model_textures") || oldMetadata->HasKey("model_animations"))
                modelOwners.insert(oldGuid);
            snapshot->pathToGuid.erase(oldMapping);
            if (m_guidToPath.find(oldGuid) == m_guidToPath.end()) {
                snapshot->guidToPath.erase(oldGuid);
                snapshot->metas.erase(oldGuid);
                snapshot->importErrors.erase(oldGuid);
            }
        }

        const auto currentMapping = m_pathToGuid.find(normalizedPath);
        if (currentMapping == m_pathToGuid.end())
            continue;
        const std::string &guid = currentMapping->second;
        touchedGuids.insert(guid);
        const auto currentPath = m_guidToPath.find(guid);
        const auto metadata = m_metas.find(guid);
        if (currentPath == m_guidToPath.end() || metadata == m_metas.end() || !metadata->second)
            throw std::logic_error("Incremental query publication found an incomplete asset mapping");
        snapshot->pathToGuid[normalizedPath] = guid;
        snapshot->guidToPath[guid] = currentPath->second;
        snapshot->metas[guid] = metadata->second;
        snapshot->importErrors.erase(guid);
        const auto importResult = m_importResults.find(guid);
        if (importResult != m_importResults.end() && !importResult->second.succeeded)
            snapshot->importErrors[guid] = importResult->second.error;
        if (metadata->second->HasKey("model_textures") || metadata->second->HasKey("model_animations"))
            modelOwners.insert(guid);
    }

    std::unordered_set<std::string> changedSubAssets;
    for (const auto &owner : modelOwners)
        UpdateModelSubAssets(owner, *previous, *snapshot, changedSubAssets);

    auto &raySources = catalog->m_raySurfaceSources;
    raySources.erase(std::remove_if(raySources.begin(), raySources.end(),
                                    [&touchedGuids](const auto &source) { return touchedGuids.count(source.first); }),
                     raySources.end());
    for (const auto &guid : touchedGuids) {
        const auto metadata = snapshot->metas.find(guid);
        if (metadata != snapshot->metas.end() && IsRaySurfaceCandidate(*metadata->second))
            raySources.emplace_back(guid, snapshot->guidToPath.at(guid));
    }
    std::sort(raySources.begin(), raySources.end());

    for (const std::string &directory : touchedDirectories) {
        auto &entries = catalog->m_directories[directory];
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [&touchedGuids](const AssetCatalogEntry &entry) {
                                         return touchedGuids.find(entry.guid) != touchedGuids.end();
                                     }),
                      entries.end());
    }

    for (const std::string &normalizedPath : touchedPaths) {
        const auto mapping = m_pathToGuid.find(normalizedPath);
        if (mapping == m_pathToGuid.end())
            continue;
        const std::string &guid = mapping->second;
        const auto currentPath = m_guidToPath.find(guid);
        const auto metadata = m_metas.find(guid);
        const auto fileState = m_fileStates.find(normalizedPath);
        if (currentPath == m_guidToPath.end() || metadata == m_metas.end() || !metadata->second ||
            fileState == m_fileStates.end())
            throw std::logic_error("Incremental catalog publication found an incomplete asset mapping");

        AssetCatalogEntry entry;
        entry.guid = guid;
        entry.path = currentPath->second;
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
        touchedDirectories.insert(parent);
    }

    for (const std::string &directory : touchedDirectories) {
        auto found = catalog->m_directories.find(directory);
        if (found == catalog->m_directories.end())
            continue;
        auto &entries = found->second;
        if (entries.empty()) {
            catalog->m_directories.erase(found);
            continue;
        }
        std::sort(entries.begin(), entries.end(), [](const AssetCatalogEntry &left, const AssetCatalogEntry &right) {
            if (left.sortKey != right.sortKey)
                return left.sortKey < right.sortKey;
            return left.path < right.path;
        });
    }

    snapshot->catalog = std::move(catalog);
    BuildShaderIdIndex(*snapshot);
    InstallQuerySnapshot(std::move(snapshot));
    return changedSubAssets;
}

void AssetDatabase::InstallQuerySnapshot(std::shared_ptr<QuerySnapshot> snapshot) noexcept
{
    if (m_cookedRuntimeCatalogInstalled && !snapshot->runtimeArtifactRoots) {
        const auto previous = LoadQuerySnapshot();
        snapshot->runtimeArtifactRoots = previous->runtimeArtifactRoots;
        snapshot->runtimeContentMounts = previous->runtimeContentMounts;
    }
    m_queryGeneration = snapshot->generation;
    std::atomic_store_explicit(&m_querySnapshot, std::shared_ptr<const QuerySnapshot>(std::move(snapshot)),
                               std::memory_order_release);
}

void AssetDatabase::ConfigureBlenderImport(const std::string &executable, const std::string &exportScript)
{
    if (m_initialized) {
        AssertMutationThread("ConfigureBlenderImport");
        AssertNoPendingCommit("ConfigureBlenderImport");
    }
    if (executable.empty() != exportScript.empty())
        throw std::invalid_argument("Blender import requires both an executable and an export script");
    for (const auto &path : {executable, exportScript})
        if (!path.empty() && !ToFsPath(path).is_absolute())
            throw std::invalid_argument("Blender import tool requires an absolute path: " + path);
    m_blenderExecutable = executable;
    m_blenderExportScript = exportScript;
}

void AssetDatabase::Initialize(const std::string &projectRoot)
{
    if (m_initialized)
        throw std::logic_error("AssetDatabase::Initialize may only be called once");
    m_projectRoot = ResolveFilesystemPath(projectRoot);
    if (m_projectRoot.empty())
        throw std::invalid_argument("AssetDatabase project root cannot be empty");
    const std::filesystem::path assetsPath = ToFsPath(m_projectRoot) / "Assets";
    std::error_code directoryError;
    std::filesystem::create_directories(assetsPath, directoryError);
    if (directoryError)
        throw std::runtime_error("Failed to create project Assets directory: " + directoryError.message());
    m_assetsRoot = FromFsPath(assetsPath);
    m_assetIndexPath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetIndex.json");
    m_assetStartupCachePath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetIndex.startup-cache.json");
    m_assetTransactionJournalPath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetRefresh.transaction");
    if (DocumentTransaction::Recover(m_projectRoot, m_assetTransactionJournalPath))
        INXLOG_WARN("AssetDatabase recovered an interrupted metadata transaction");

    // Cooked Player hosts never import mutable authoring sources.
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    m_importerRegistry.Register(std::make_unique<TextureImporter>());
    m_importerRegistry.Register(std::make_unique<ShaderImporter>());
    m_importerRegistry.Register(std::make_unique<MaterialImporter>());
    m_importerRegistry.Register(std::make_unique<PhysicMaterialImporter>());
    m_importerRegistry.Register(std::make_unique<RenderEffectImporter>());
    m_importerRegistry.Register(std::make_unique<ParticleGraphImporter>());
    m_importerRegistry.Register(std::make_unique<DataAssetImporter>());
    m_importerRegistry.Register(std::make_unique<RenderTextureImporter>());
    m_importerRegistry.Register(std::make_unique<ScriptImporter>());
    m_importerRegistry.Register(std::make_unique<AudioImporter>());
    m_importerRegistry.Register(std::make_unique<ModelImporter>());
    m_importerRegistry.Register(std::make_unique<PrefabImporter>());
    m_importerRegistry.Register(std::make_unique<SceneImporter>());
#endif

    m_ownerThread = std::this_thread::get_id();
    m_initialized = true;
    PublishQuerySnapshot();
}

void AssetDatabase::InitializeRuntime(const std::string &projectRoot)
{
    if (m_initialized)
        throw std::logic_error("AssetDatabase::InitializeRuntime may only be called once");
    m_projectRoot = ResolveFilesystemPath(projectRoot);
    if (m_projectRoot.empty())
        throw std::invalid_argument("AssetDatabase runtime project root cannot be empty");
    m_assetsRoot = FromFsPath(ToFsPath(m_projectRoot) / "Assets");
    m_assetIndexPath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetIndex.json");
    m_assetStartupCachePath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetIndex.startup-cache.json");
    m_assetTransactionJournalPath = FromFsPath(ToFsPath(m_projectRoot) / "Library" / "AssetRefresh.transaction");
    m_ownerThread = std::this_thread::get_id();
    m_initialized = true;
    InstallQuerySnapshot(BuildQuerySnapshotArtifact(m_guidToPath, m_pathToGuid, m_metas, m_fileStates, m_importResults,
                                                    m_queryGeneration + 1, false));
}

void AssetDatabase::AddScanRoot(const std::string &path)
{
    AssertMutationThread("AddScanRoot");
    AssertNoPendingCommit("AddScanRoot");
    if (m_pendingAssetScan)
        throw std::logic_error("AssetDatabase scan roots cannot change during an asynchronous refresh");
    auto norm = ResolveFilesystemPath(path);
    for (const auto &existing : m_extraScanRoots) {
        if (existing == norm)
            return;
    }
    m_extraScanRoots.push_back(std::move(norm));
}

void AssetDatabase::AddReadOnlyScanRoot(const std::string &path)
{
    AssertMutationThread("AddReadOnlyScanRoot");
    AddScanRoot(path);
    m_readOnlyScanRoots.insert(ResolveFilesystemPath(path));
}

bool AssetDatabase::RestoreCachedCatalog()
{
    AssertMutationThread("RestoreCachedCatalog");
    AssertNoPendingCommit("RestoreCachedCatalog");
    if (m_pendingAssetScan)
        throw std::logic_error("AssetDatabase cached catalog cannot be restored during an asynchronous refresh");

    const bool profileStartup = [] {
        const char *value = std::getenv("INFERNUX_PROFILE_STARTUP");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    const auto restoreStarted = std::chrono::steady_clock::now();
    auto previousPhase = restoreStarted;
    auto reportPhase = [&](const char *name) {
        if (!profileStartup)
            return;
        const auto now = std::chrono::steady_clock::now();
        INXLOG_INFO("AssetDatabase cached restore ", name, "=",
                    std::chrono::duration<double, std::milli>(now - previousPhase).count(), "ms");
        previousPhase = now;
    };

    const auto rootKey = FilesystemPathKey(m_projectRoot);
    const auto rootKeyPath = ToFsPath(rootKey);
    AssetIndex cached;
    try {
        if (!cached.Load(m_assetStartupCachePath, rootKey)) {
            INXLOG_INFO("AssetDatabase: no committed startup catalog is available");
            return false;
        }
        if (cached.ScanRoots() != CaptureScanRootIdentity())
            return false;
    } catch (const std::exception &exception) {
        INXLOG_WARN("AssetDatabase: discarded cached startup catalog: ", exception.what());
        return false;
    }
    reportPhase("load_index");

    WorkingSet restored;
    const size_t entryCount = cached.Size();
    restored.guidToPath.reserve(entryCount);
    restored.pathToGuid.reserve(entryCount);
    restored.metas.reserve(entryCount);
    restored.importResults.reserve(entryCount);
    restored.fileStates.reserve(cached.Size());
    std::unordered_map<std::string, std::vector<std::string>> dependencies;
    dependencies.reserve(cached.Size());

    for (const auto &[normalizedPath, entry] : cached.Entries()) {
        if (entry.guid.empty() || normalizedPath.empty())
            return false;

        std::string path = normalizedPath;
        if (entry.metadata.HasKey("file_path")) {
            try {
                const std::string indexedPath = entry.metadata.GetDataAs<std::string>("file_path");
                if (!indexedPath.empty())
                    path = indexedPath;
            } catch (const std::exception &) {
                return false;
            }
        }
        if (!HasCurrentBuiltinTextureMetadata(entry.metadata, path, entry.readOnly) ||
            !HasCurrentIndexedPluginPageTextureMetadata(entry.metadata, normalizedPath, rootKeyPath))
            return false;
        const auto extension = asset_formats::SourceExtension(path);
        if (entry.importSucceeded && (extension == ".scene" || extension == ".prefab") &&
            !HasReusableRuntimeArtifact(entry, entry.resourceType, ToFsPath(m_projectRoot)))
            return false;

        restored.guidToPath.emplace(entry.guid, path);
        restored.pathToGuid.emplace(normalizedPath, entry.guid);
        restored.metas.emplace(entry.guid, std::make_shared<InxResourceMeta>(entry.metadata));
        restored.fileStates.emplace(normalizedPath, CachedFileState{entry.source, entry.meta, entry.readOnly});
        restored.importResults.emplace(entry.guid, ImportResultState{entry.importSucceeded, entry.importError});
        dependencies.emplace(entry.guid, entry.dependencies);
    }
    reportPhase("rebuild_working_set");
    restored.assetIndex = std::move(cached);

    const uint64_t queryGeneration = m_queryGeneration + 1;
    auto query = BuildQuerySnapshotArtifact(restored.guidToPath, restored.pathToGuid, restored.metas,
                                            restored.fileStates, restored.importResults, queryGeneration);
    reportPhase("build_query_snapshot");
    const uint64_t dependencyGeneration = m_dependencyGraph->GetAssetGeneration() + 1;
    auto dependencySnapshot = AssetDependencyGraph::BuildAssetSnapshot(dependencies, dependencyGeneration);
    reportPhase("build_dependency_snapshot");

    (void)TakeWorkingSet();
    InstallWorkingSet(std::move(restored));
    m_dependencyGraph->InstallAssetSnapshot(std::move(dependencySnapshot));
    InstallQuerySnapshot(std::move(query));
    reportPhase("publish");
    m_assetIndexDirty = false;
    INXLOG_INFO("AssetDatabase: restored ", entryCount, " cached editor asset identities from ",
                m_assetStartupCachePath);
    return true;
}

void AssetDatabase::InstallRuntimeAssetCatalog(const std::string &catalogPath, bool trustedPackage)
{
    AssertMutationThread("InstallRuntimeAssetCatalog");
    AssertNoPendingCommit("InstallRuntimeAssetCatalog");

    const bool profileStartup = [] {
        const char *value = std::getenv("INFERNUX_PROFILE_STARTUP");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    auto previousPhase = std::chrono::steady_clock::now();
    auto reportPhase = [&](const char *name) {
        if (!profileStartup)
            return;
        const auto now = std::chrono::steady_clock::now();
        INXLOG_INFO("AssetDatabase runtime catalog ", name, "=",
                    std::chrono::duration<double, std::milli>(now - previousPhase).count(), "ms");
        previousPhase = now;
    };

    RuntimeCatalogPreparation preparation{CaptureRuntimeWorkingSet(), {}, m_queryGeneration, {}, {}};
    const auto document = ReadRuntimeCatalogDocument(ToFsPath(catalogPath));
    reportPhase("parse");
    const auto entryCount = PrepareRuntimeCatalog(preparation, document, m_projectRoot, m_readOnlyScanRoots,
                                                  trustedPackage, nullptr, reportPhase);
    InstallPreparedRuntimeCatalog(preparation);
    m_cookedRuntimeCatalogInstalled = trustedPackage;
    reportPhase("publish_snapshot");
    INXLOG_INFO("AssetDatabase: installed ", entryCount, " cooked Player asset identities");
}

AssetDatabase::WorkingSet AssetDatabase::CaptureRuntimeWorkingSet() const
{
    return {m_guidToPath, m_pathToGuid, m_metas, m_fileStates, m_importResults, {}, false};
}

size_t AssetDatabase::PrepareRuntimeCatalog(RuntimeCatalogPreparation &preparation, const nlohmann::json &document,
                                            const std::string &contentRoot,
                                            const std::unordered_set<std::string> &builtinRoots, bool trustedPackage,
                                            const std::unordered_set<std::string> *newGuids,
                                            const std::function<void(const char *)> &reportPhase)
{
    if (document.value("$schema", std::string{}) != "infernux.runtime_asset_records")
        throw std::runtime_error("runtime asset catalog has an unsupported schema");
    const auto entries = document.find("entries");
    if (entries == document.end() || !entries->is_array())
        throw std::runtime_error("runtime asset catalog has no entry array");

    auto &working = preparation.workingSet;
    auto &guidToPath = working.guidToPath;
    auto &pathToGuid = working.pathToGuid;
    auto &metas = working.metas;
    auto &fileStates = working.fileStates;
    auto &importResults = working.importResults;
    const size_t count = newGuids ? newGuids->size() : entries->size();
    const size_t expectedIdentityCount = guidToPath.size() + count;
    guidToPath.reserve(expectedIdentityCount);
    pathToGuid.reserve(pathToGuid.size() + count);
    metas.reserve(metas.size() + count);
    importResults.reserve(importResults.size() + count);
    fileStates.reserve(fileStates.size() + count);

    const auto contentBase = ToFsPath(contentRoot);
    size_t prepared = 0;
    for (const auto &entry : *entries) {
        if (!entry.is_object())
            throw std::runtime_error("runtime asset catalog entry is not an object");
        const std::string guid = entry.value("guid", std::string{});
        if (newGuids && !newGuids->count(guid))
            continue;
        const std::string relativePath = entry.value("runtime_path", std::string{});
        const auto metadataDocument = entry.find("metadata");
        if (guid.empty() || relativePath.empty() || metadataDocument == entry.end() || !metadataDocument->is_object())
            throw std::runtime_error("runtime asset catalog entry identity is incomplete");

        const std::filesystem::path relative = std::filesystem::u8path(relativePath);
        if (relative.is_absolute() || relative.empty())
            throw std::runtime_error("runtime asset catalog path must be project-relative: " + relativePath);
        for (const auto &part : relative) {
            if (part == "..")
                throw std::runtime_error("runtime asset catalog path escapes the project: " + relativePath);
        }

        std::filesystem::path resolvedAssetPath = contentBase / relative;
        const auto runtimeArtifacts = entry.find("runtime_artifacts");
        if (runtimeArtifacts != entry.end() && runtimeArtifacts->is_array()) {
            const std::string primaryArtifactId = entry.value("primary_runtime_artifact_id", std::string{});
            constexpr std::string_view builtinPrefix = "infernux/resources/";
            bool resolvedPrimaryArtifact = false;
            for (const auto &artifact : *runtimeArtifacts) {
                if (!artifact.is_object())
                    continue;
                const std::string artifactId = artifact.value("runtime_artifact_id", std::string{});
                if (!primaryArtifactId.empty() && artifactId != primaryArtifactId)
                    continue;
                const std::string package = artifact.value("package", std::string{});
                const std::string runtimePath = artifact.value("runtime_path", std::string{});
                if (package == "Content.inxpkg") {
                    const std::filesystem::path contentRelative = std::filesystem::u8path(runtimePath);
                    if (contentRelative.empty() || contentRelative.is_absolute())
                        throw std::runtime_error("runtime Content asset path is invalid: " + runtimePath);
                    for (const auto &part : contentRelative) {
                        if (part == "..")
                            throw std::runtime_error("runtime Content asset path escapes the project: " + runtimePath);
                    }
                    const std::filesystem::path candidate = contentBase / contentRelative;
                    if (!trustedPackage) {
                        if (!InputFileExists(candidate))
                            throw std::runtime_error("runtime Content asset is unavailable below the project root: " +
                                                     runtimePath);
                    }
                    resolvedAssetPath = candidate;
                    resolvedPrimaryArtifact = true;
                    break;
                }
                if (package != "Runtime.inxrt" || runtimePath.rfind(builtinPrefix, 0) != 0)
                    continue;

                const std::filesystem::path builtinRelative =
                    std::filesystem::u8path(runtimePath.substr(builtinPrefix.size()));
                if (builtinRelative.empty() || builtinRelative.is_absolute())
                    throw std::runtime_error("runtime built-in asset path is invalid: " + runtimePath);
                for (const auto &part : builtinRelative) {
                    if (part == "..")
                        throw std::runtime_error("runtime built-in asset path escapes its resource root: " +
                                                 runtimePath);
                }

                bool found = false;
                for (const auto &root : builtinRoots) {
                    const std::filesystem::path candidate = ToFsPath(root) / builtinRelative;
                    if (!trustedPackage) {
                        std::error_code fileError;
                        if (!std::filesystem::is_regular_file(candidate, fileError) || fileError)
                            continue;
                    }
                    resolvedAssetPath = candidate;
                    found = true;
                    break;
                }
                if (!found) {
                    throw std::runtime_error("runtime built-in asset was not extracted below a read-only resource "
                                             "root: " +
                                             runtimePath);
                }
                resolvedPrimaryArtifact = true;
                break;
            }
            if (!primaryArtifactId.empty() && !resolvedPrimaryArtifact)
                throw std::runtime_error("runtime asset catalog primary artifact is unavailable: " + primaryArtifactId);
        }

        const std::string path = FromFsPath(resolvedAssetPath.lexically_normal());
        // Cooked files are regular entries below already-resolved package
        // roots. Installing their identities requires no per-file disk probe.
        const std::string normalizedPath = trustedPackage ? LexicalFilesystemPathKey(path) : FilesystemPathKey(path);
        InxResourceMeta metadata;
        metadata.DeserializeDocument(*metadataDocument);
        if (metadata.GetGuid() != guid)
            throw std::runtime_error("runtime asset catalog metadata GUID mismatch: " + guid);
        if (trustedPackage)
            metadata.AddMetadata("file_path", path);
        else
            metadata.UpdateFilePath(path);
        metadata.AddMetadata("read_only", true);

        const auto oldPathGuid = pathToGuid.find(normalizedPath);
        const auto oldGuidPath = guidToPath.find(guid);
        if (newGuids && (oldPathGuid != pathToGuid.end() || oldGuidPath != guidToPath.end()))
            throw std::runtime_error("runtime content conflicts with a published asset identity: " + guid);
        if (oldPathGuid != pathToGuid.end() && oldPathGuid->second != guid) {
            guidToPath.erase(oldPathGuid->second);
            metas.erase(oldPathGuid->second);
            importResults.erase(oldPathGuid->second);
        }
        if (oldGuidPath != guidToPath.end()) {
            const std::string oldKey =
                trustedPackage ? LexicalFilesystemPathKey(oldGuidPath->second) : FilesystemPathKey(oldGuidPath->second);
            pathToGuid.erase(oldKey);
            fileStates.erase(oldKey);
        }

        guidToPath[guid] = path;
        pathToGuid[normalizedPath] = guid;
        metas[guid] = std::make_shared<InxResourceMeta>(std::move(metadata));
        importResults[guid] = {true, {}};

        CachedFileState fileState;
        fileState.readOnly = true;
        // The Player launcher validates the immutable package hash before it
        // exposes the extraction root. Re-statting and hashing every cooked
        // file here made startup proportional to project size and duplicated
        // that trust decision. Editor/test callers retain strict validation.
        if (!trustedPackage)
            (void)ReadFingerprint(ToFsPath(path), fileState.source);
        fileStates[normalizedPath] = fileState;
        ++prepared;
    }
    if (prepared != count)
        throw std::runtime_error("runtime content catalog is missing selected asset identities");
    if (reportPhase)
        reportPhase("prepare_entries");

    // Player has no Project/FileManager panel. Keep GUID/path/metadata queries,
    // but do not expand source-model children over cooked artifact identities.
    preparation.query = BuildQuerySnapshotArtifact(guidToPath, pathToGuid, metas, fileStates, importResults,
                                                   preparation.baseGeneration + 1, false);
    return prepared;
}

void AssetDatabase::InstallPreparedRuntimeCatalog(RuntimeCatalogPreparation &preparation) noexcept
{
    auto &working = preparation.workingSet;
    m_guidToPath.swap(working.guidToPath);
    m_pathToGuid.swap(working.pathToGuid);
    m_metas.swap(working.metas);
    m_importResults.swap(working.importResults);
    m_fileStates.swap(working.fileStates);
    InstallQuerySnapshot(std::move(preparation.query));
}

void AssetDatabase::BeginRuntimeAssetCatalog(const std::string &packageRoot, const std::string &contentRoot,
                                             const std::vector<std::string> &allowedRoots)
{
    AssertMutationThread("BeginRuntimeAssetCatalog");
    AssertNoPendingCommit("BeginRuntimeAssetCatalog");
    ObserveCatalogWork(m_runtimeCatalogWork);
    if (!m_cookedRuntimeCatalogInstalled || !m_frameWork || m_runtimeCatalog || !m_runtimeCatalogWork.Complete())
        throw std::logic_error("runtime content preparation requires an idle cooked Player catalog and a host");
    if (!ToFsPath(packageRoot).is_absolute() || !ToFsPath(contentRoot).is_absolute())
        throw std::invalid_argument("runtime content requires resolved package and output directories");

    auto preparation = std::make_shared<RuntimeCatalogPreparation>();
    preparation->workingSet = CaptureRuntimeWorkingSet();
    preparation->baseGeneration = m_queryGeneration;
    QueueCatalogJob(
        m_runtimeCatalogWork, CatalogIoStage::RuntimeCatalog,
        [preparation, packageRoot, contentRoot, allowedRoots, builtinRoots = m_readOnlyScanRoots,
         previous = LoadQuerySnapshot()] {
            try {
                const auto package = ToFsPath(packageRoot);
                const auto destination = ToFsPath(contentRoot);
                inxpack::Reader catalog(package / "AssetCatalog.inxcat");
                preparation->documents["catalog"] = nlohmann::json::parse(catalog.Read("RuntimeAssetCatalog.json"));
                std::string packageIndex;
                if (!ReadFileText(package / "PackageIndex.inxmanifest", packageIndex))
                    throw std::runtime_error("runtime catalog document cannot be opened: " +
                                             FromFsPath(package / "PackageIndex.inxmanifest"));
                preparation->documents["package_index"] = std::move(packageIndex);
                // Additional cooked content uses the same mounted input path
                // as cold Player startup, without materializing asset files.
                inxpack::Reader contentArchive(package / "Content.inxpkg");
                const auto content = contentArchive.GetManifest();
                for (const auto &entry : content.entries) {
                    const auto separator = entry.path.find('/');
                    const auto root = entry.path.substr(0, separator);
                    if (!allowedRoots.empty() &&
                        std::find(allowedRoots.begin(), allowedRoots.end(), root) == allowedRoots.end())
                        throw std::runtime_error("runtime Content entry has a forbidden root: " + entry.path);
                }
                // This preparation owns the mount until validation succeeds.
                // A unique id preserves an installed mount when another
                // package at the same logical root is rejected.
                auto mount = std::make_shared<RuntimeContentMount>();
                mount->mountId =
                    vfs::VfsRegistry::Instance().MountInxPack(contentRoot, package / "Content.inxpkg", 100, true);
                const auto catalogManifest = catalog.GetManifest();
                preparation->documents["content_identity"] = {inxpack::HashToHex(content.archiveHash),
                                                              content.archiveBytes};
                preparation->documents["catalog_identity"] = {inxpack::HashToHex(catalogManifest.archiveHash),
                                                              catalogManifest.archiveBytes};
                auto files = nlohmann::json::object();
                for (const auto &entry : content.entries)
                    files[entry.path] = entry.rawBytes;
                preparation->documents["content_files"] = std::move(files);
                auto &records = preparation->documents["records"];
                records = ReadRuntimeCatalogDocument(destination / "Library" / "RuntimeAssetRecords.json");
                preparation->documents["types"] =
                    ReadRuntimeCatalogDocument(destination / "Library" / "RuntimeTypeRegistry.json");
                std::unordered_set<std::string> newGuids;
                for (const auto &entry : records.at("entries")) {
                    const auto guid = entry.at("guid").get<std::string>();
                    if (!previous->guidToPath.count(guid))
                        newGuids.insert(guid);
                }
                PrepareRuntimeCatalog(*preparation, records, contentRoot, builtinRoots, true, &newGuids);
                auto roots = previous->runtimeArtifactRoots
                                 ? std::make_shared<RuntimeArtifactRoots>(*previous->runtimeArtifactRoots)
                                 : std::make_shared<RuntimeArtifactRoots>();
                auto shaderGuids = previous->shaderGuids;
                for (const auto &guid : newGuids) {
                    roots->emplace(guid, contentRoot);
                    const auto &metadata = *preparation->workingSet.metas.at(guid);
                    if (metadata.HasKey("inline_mesh_artifacts")) {
                        const auto meshes =
                            nlohmann::json::parse(metadata.GetDataAs<std::string>("inline_mesh_artifacts"));
                        for (const auto &[key, value] : meshes.items())
                            roots->emplace("cached-mesh:" + key, contentRoot);
                    }
                    auto key = ShaderPathIndexKey(metadata);
                    if (!key.empty() && !shaderGuids.try_emplace(key, guid).second)
                        throw std::runtime_error("runtime content conflicts with a published shader: " + key);
                }
                preparation->query->runtimeArtifactRoots = std::move(roots);
                preparation->query->shaderGuids = std::move(shaderGuids);
                preparation->documents["asset_guids"] = std::move(newGuids);
                auto mounts = previous->runtimeContentMounts
                                  ? std::make_shared<RuntimeContentMounts>(*previous->runtimeContentMounts)
                                  : std::make_shared<RuntimeContentMounts>();
                mounts->push_back(std::move(mount));
                // Discard may already have dropped the owner's preparation;
                // the worker capture retains this snapshot until it finishes.
                preparation->query->runtimeContentMounts = std::move(mounts);
            } catch (...) {
                preparation->failure = std::current_exception();
            }
        });
    m_runtimeCatalog = std::move(preparation);
}

bool AssetDatabase::IsRuntimeAssetCatalogReady()
{
    AssertMutationThread("IsRuntimeAssetCatalogReady");
    ObserveCatalogWork(m_runtimeCatalogWork);
    if (!m_runtimeCatalog || !m_runtimeCatalogWork.Complete())
        return false;
    if (m_runtimeCatalog->failure)
        std::rethrow_exception(m_runtimeCatalog->failure);
    AssertNoPendingCommit("IsRuntimeAssetCatalogReady");
    if (m_runtimeCatalog->baseGeneration != m_queryGeneration)
        throw std::runtime_error("runtime asset catalog changed while new content was being prepared");
    return true;
}

const nlohmann::json *AssetDatabase::GetPreparedRuntimeCatalogDocuments()
{
    return IsRuntimeAssetCatalogReady() ? &m_runtimeCatalog->documents : nullptr;
}

void AssetDatabase::PublishRuntimeAssetCatalog()
{
    if (!IsRuntimeAssetCatalogReady())
        throw std::logic_error("runtime content has not finished preparing");
    InstallPreparedRuntimeCatalog(*m_runtimeCatalog);
    m_runtimeCatalog.reset();
}

void AssetDatabase::DiscardRuntimeAssetCatalog()
{
    AssertMutationThread("DiscardRuntimeAssetCatalog");
    m_runtimeCatalogWork.DropUnsubmitted();
    m_runtimeCatalog.reset();
}

bool AssetDatabase::ContainsGuid(const std::string &guid) const
{
    if (CanReadWorkingSet())
        return m_guidToPath.find(guid) != m_guidToPath.end();
    const auto snapshot = LoadQuerySnapshot();
    return snapshot->guidToPath.find(guid) != snapshot->guidToPath.end();
}

bool AssetDatabase::ContainsPath(const std::string &path) const
{
    std::string norm = AssetPathKey(path);
    if (CanReadWorkingSet())
        return m_pathToGuid.find(norm) != m_pathToGuid.end();
    const auto snapshot = LoadQuerySnapshot();
    return snapshot->pathToGuid.find(norm) != snapshot->pathToGuid.end();
}

std::string AssetDatabase::GetGuidFromPath(const std::string &path) const
{
    const std::string normalized = AssetPathKey(path);
    if (CanReadWorkingSet()) {
        const auto it = m_pathToGuid.find(normalized);
        return it != m_pathToGuid.end() ? it->second : "";
    }
    const auto snapshot = LoadQuerySnapshot();
    const auto it = snapshot->pathToGuid.find(normalized);
    return it != snapshot->pathToGuid.end() ? it->second : "";
}

std::string AssetDatabase::GetGuidFromCatalogPath(const std::string &path) const
{
    const size_t suffix = path.find("::");
    std::string normalized = LexicalFilesystemPathKey(path.substr(0, suffix));
    if (suffix != std::string::npos)
        normalized += path.substr(suffix);
    const auto snapshot = LoadQuerySnapshot();
    const auto found = snapshot->pathToGuid.find(normalized);
    return found != snapshot->pathToGuid.end() ? found->second : "";
}

std::string AssetDatabase::GetPackagedResourceGuid(const std::string &relativePath) const
{
    for (const auto &root : m_extraScanRoots) {
        if (!m_readOnlyScanRoots.count(root))
            continue;
        const auto guid = GetGuidFromCatalogPath(JoinPath({root, relativePath}));
        if (!guid.empty())
            return guid;
    }
    return {};
}

std::string AssetDatabase::GetPathFromGuid(const std::string &guid) const
{
    if (CanReadWorkingSet()) {
        const auto it = m_guidToPath.find(guid);
        return it != m_guidToPath.end() ? it->second : "";
    }
    const auto snapshot = LoadQuerySnapshot();
    const auto it = snapshot->guidToPath.find(guid);
    return it != snapshot->guidToPath.end() ? it->second : "";
}

std::shared_ptr<const InxResourceMeta> AssetDatabase::GetMetaByGuid(const std::string &guid) const
{
    if (CanReadWorkingSet()) {
        const auto it = m_metas.find(guid);
        return it != m_metas.end() ? it->second : nullptr;
    }
    const auto snapshot = LoadQuerySnapshot();
    const auto it = snapshot->metas.find(guid);
    return it != snapshot->metas.end() ? it->second : nullptr;
}

std::shared_ptr<const InxResourceMeta> AssetDatabase::GetMetaByPath(const std::string &path) const
{
    if (path.empty())
        return nullptr;

    const std::string normalized = AssetPathKey(path);
    if (CanReadWorkingSet()) {
        const auto pathIt = m_pathToGuid.find(normalized);
        if (pathIt == m_pathToGuid.end())
            return nullptr;
        const auto metaIt = m_metas.find(pathIt->second);
        return metaIt != m_metas.end() ? metaIt->second : nullptr;
    }
    const auto snapshot = LoadQuerySnapshot();
    const auto pathIt = snapshot->pathToGuid.find(normalized);
    if (pathIt == snapshot->pathToGuid.end())
        return nullptr;
    const auto metaIt = snapshot->metas.find(pathIt->second);
    return metaIt != snapshot->metas.end() ? metaIt->second : nullptr;
}

std::vector<std::string> AssetDatabase::GetAllGuids() const
{
    std::vector<std::string> result;
    if (CanReadWorkingSet()) {
        result.reserve(m_guidToPath.size());
        for (const auto &[guid, path] : m_guidToPath) {
            (void)path;
            result.push_back(guid);
        }
        return result;
    }
    const auto snapshot = LoadQuerySnapshot();
    result.reserve(snapshot->guidToPath.size());
    for (const auto &pair : snapshot->guidToPath) {
        result.push_back(pair.first);
    }
    return result;
}

std::vector<std::pair<std::string, std::string>> AssetDatabase::GetScriptGuidPaths() const
{
    const auto snapshot = LoadQuerySnapshot();
    std::vector<std::pair<std::string, std::string>> result;
    for (const auto &[guid, meta] : snapshot->metas) {
        const auto path = snapshot->guidToPath.find(guid);
        if (!meta || path == snapshot->guidToPath.end())
            continue;
        // Source typing is published by the importer. Standalone bytecode can
        // also be a managed file rather than an imported source Script.
        if (meta->GetResourceType() == ResourceType::Script || asset_formats::SourceExtension(path->second) == ".pyc")
            result.emplace_back(guid, path->second);
    }
    return result;
}

std::vector<std::string> AssetDatabase::GetAllAssetPaths() const
{
    std::vector<std::string> result;
    if (CanReadWorkingSet()) {
        result.reserve(m_guidToPath.size());
        for (const auto &[guid, path] : m_guidToPath) {
            (void)guid;
            result.push_back(path);
        }
        return result;
    }
    const auto snapshot = LoadQuerySnapshot();
    result.reserve(snapshot->guidToPath.size());
    for (const auto &[guid, path] : snapshot->guidToPath) {
        (void)guid;
        result.push_back(path);
    }
    return result;
}

std::shared_ptr<const AssetCatalogSnapshot> AssetDatabase::GetCatalogSnapshot() const
{
    return LoadQuerySnapshot()->catalog;
}

std::vector<AssetCatalogEntry> AssetDatabase::GetDirectoryCatalog(const std::string &directory) const
{
    const auto catalog = GetCatalogSnapshot();
    if (!catalog)
        return {};
    return catalog->GetDirectory(LexicalFilesystemPathKey(directory));
}

std::string AssetDatabase::GetImportError(const std::string &guid) const
{
    const auto snapshot = LoadQuerySnapshot();
    const auto found = snapshot->importErrors.find(guid);
    return found == snapshot->importErrors.end() ? std::string{} : found->second;
}

std::vector<AssetCatalogEntry> AssetDatabase::GetImportFailures() const
{
    const auto snapshot = LoadQuerySnapshot();
    std::vector<AssetCatalogEntry> failures;
    if (snapshot->importErrors.empty())
        return failures;
    for (const auto &[directory, entries] : snapshot->catalog->GetDirectories()) {
        (void)directory;
        for (const auto &entry : entries)
            if (!entry.importError.empty())
                failures.push_back(entry);
    }
    std::sort(failures.begin(), failures.end(),
              [](const auto &left, const auto &right) { return left.path < right.path; });
    return failures;
}

void AssetDatabase::ReportAssetLoadFailure(const std::string &guid, const std::string &error)
{
    AssertMutationThread("ReportAssetLoadFailure");
    if (RecordAssetLoadFailure(guid, error))
        PublishUnavailableAssetBindings(*this, BoundRegistry(), guid);
}

bool AssetDatabase::RecordAssetLoadFailure(const std::string &guid, const std::string &error)
{
    const auto path = m_guidToPath.find(guid);
    if (path == m_guidToPath.end() || error.empty() || GetImportError(guid) == error)
        return false;
    if (const auto runtime = m_runtimeLoadFailures.find(guid);
        runtime != m_runtimeLoadFailures.end() && runtime->second != error)
        m_runtimeLoadFailures.erase(runtime);
    m_importResults[guid] = {false, error};
    if (const auto indexed = m_assetIndex.Find(FilesystemPathKey(path->second))) {
        auto entry = *indexed;
        entry.importSucceeded = false;
        entry.importError = error;
        m_assetIndex.Upsert(std::move(entry));
        m_assetIndexDirty = true;
    }
    PublishQuerySnapshot();
    return true;
}

void AssetDatabase::ReportRuntimeLoadFailure(const std::string &guid, const std::string &error)
{
    ReportRuntimeAssetFailure(guid, error, false);
}

void AssetDatabase::ReportRuntimeAssetFailure(const std::string &guid, const std::string &error, bool keepPublished)
{
    AssertMutationThread("ReportRuntimeAssetFailure");
    m_runtimeLoadFailures[guid] = error;
    if (RecordAssetLoadFailure(guid, error) && !keepPublished)
        PublishUnavailableAssetBindings(*this, BoundRegistry(), guid);
    if (error.empty() || GetImportError(guid) != error)
        m_runtimeLoadFailures.erase(guid);
}

bool AssetDatabase::ClearRuntimeLoadFailure(const std::string &guid)
{
    AssertMutationThread("ClearRuntimeLoadFailure");
    const auto failure = m_runtimeLoadFailures.find(guid);
    if (failure == m_runtimeLoadFailures.end())
        return false;
    const bool matches = GetImportError(guid) == failure->second;
    m_runtimeLoadFailures.erase(failure);
    if (!matches)
        return false;
    m_importResults[guid] = {true, {}};
    if (const auto path = m_guidToPath.find(guid); path != m_guidToPath.end())
        if (const auto indexed = m_assetIndex.Find(FilesystemPathKey(path->second))) {
            auto entry = *indexed;
            entry.importSucceeded = true;
            entry.importError.clear();
            m_assetIndex.Upsert(std::move(entry));
            m_assetIndexDirty = true;
        }
    PublishQuerySnapshot();
    return true;
}

void AssetDatabase::ClearRuntimeLoadFailuresForDependents(const std::string &guid)
{
    AssertMutationThread("ClearRuntimeLoadFailuresForDependents");
    std::vector<std::string> pending{guid};
    std::unordered_set<std::string> visited{guid};
    while (!pending.empty()) {
        auto current = std::move(pending.back());
        pending.pop_back();
        for (const auto &dependent : m_dependencyGraph->GetDependents(current)) {
            if (!visited.insert(dependent).second)
                continue;
            ClearRuntimeLoadFailure(dependent);
            pending.push_back(dependent);
        }
    }
}

uint64_t AssetDatabase::GetQueryGeneration() const
{
    return LoadQuerySnapshot()->generation;
}

size_t AssetDatabase::GetAssetCount() const
{
    return LoadQuerySnapshot()->guidToPath.size();
}

bool AssetDatabase::IsAssetPath(const std::string &path) const
{
    return !m_assetsRoot.empty() && IsFilesystemPathWithin(path, m_assetsRoot);
}

bool AssetDatabase::IsIgnoredImportPath(const std::filesystem::path &path)
{
    if (IsAtomicTemporaryPath(path))
        return true;
    // Ignore rules match ASCII tool filenames independently of host path identity.
    const auto importName = [](const std::filesystem::path &part) {
        std::string name = FromFsPath(part);
        for (char &c : name)
            if (c >= 'a' && c <= 'z')
                c = static_cast<char>(c - 'a' + 'A');
        return name;
    };
    for (const auto &component : path) {
        const std::string name = importName(component);
        if (name == "__PYCACHE__" || name == ".GIT" || name == ".HG" || name == ".SVN")
            return true;
    }

    const std::string extension = importName(path.extension());
    if (extension == ".PYC" || extension == ".PYO")
        return true;

    const std::string filename = importName(path.filename());
    if (filename == ".GITIGNORE" || filename == ".GITATTRIBUTES" || filename == ".GITMODULES" || filename == ".GITKEEP")
        return true;

    // Blender's normal save flow keeps numbered copies beside the source
    // (Model.blend1, Model.blend2, ...). They are file-history generations,
    // not importable assets. Registering one can move the live model GUID to
    // the backup when Blender atomically replaces Model.blend.
    const size_t marker = filename.rfind(".BLEND");
    if (marker != std::string::npos && marker + 6 < filename.size() &&
        std::all_of(filename.begin() + static_cast<std::ptrdiff_t>(marker + 6), filename.end(),
                    [](unsigned char character) { return std::isdigit(character) != 0; }))
        return true;
    return false;
}

bool AssetDatabase::IsMetaFile(const std::filesystem::path &path) const
{
    return FromFsPath(path.extension()) == ".meta";
}

void AssetDatabase::UpdateMapping(const std::string &guid, const std::string &path)
{
    if (guid.empty() || path.empty())
        return;

    const std::string resolvedPath = ResolveFilesystemPath(path);
    std::string norm = FilesystemPathKey(resolvedPath);

    const auto previousPath = m_guidToPath.find(guid);
    if (previousPath != m_guidToPath.end()) {
        for (auto it = m_pathToGuid.begin(); it != m_pathToGuid.end();) {
            if (it->second == guid && it->first != norm)
                it = m_pathToGuid.erase(it);
            else
                ++it;
        }
    }

    const auto previousGuid = m_pathToGuid.find(norm);
    if (previousGuid != m_pathToGuid.end() && previousGuid->second != guid) {
        const auto reverse = m_guidToPath.find(previousGuid->second);
        if (reverse != m_guidToPath.end() && FilesystemPathKey(reverse->second) == norm)
            m_guidToPath.erase(reverse);
    }

    m_guidToPath[guid] = resolvedPath;
    m_pathToGuid[norm] = guid;
}

void AssetDatabase::RemoveMappingByGuid(const std::string &guid)
{
    for (auto it = m_pathToGuid.begin(); it != m_pathToGuid.end();) {
        if (it->second == guid)
            it = m_pathToGuid.erase(it);
        else
            ++it;
    }
    m_guidToPath.erase(guid);
}

void AssetDatabase::RemoveMappingByPath(const std::string &path)
{
    std::string norm = FilesystemPathKey(path);
    auto it = m_pathToGuid.find(norm);
    if (it != m_pathToGuid.end()) {
        m_pathToGuid.erase(it);
    }
}

void AssetDatabase::UpdateCachedFileState(const std::string &path, bool readOnly)
{
    CachedFileState state;
    if (!ReadFingerprint(ToFsPath(path), state.source)) {
        m_fileStates.erase(FilesystemPathKey(path));
        return;
    }
    state.readOnly = readOnly;
    if (!readOnly)
        ReadFingerprint(ToFsPath(InxResourceMeta::GetMetaFilePath(path)), state.meta);
    m_fileStates[FilesystemPathKey(path)] = state;
}

// ============================================================================
// Resource management
// ============================================================================

bool AssetDatabase::ReadFile(const std::string &filePath, std::vector<char> &content)
{
    try {
        FileInput file(ToFsPath(filePath));
        const auto size = file.Size();
        if (size > content.max_size())
            throw std::length_error("File does not fit in a memory buffer");
        content.resize(static_cast<size_t>(size));
        file.Read(content.data(), content.size());
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("Exception while reading file: ", filePath, " - ", e.what());
        content.clear();
        return false;
    }
}

ResourceType AssetDatabase::GetResourcesType(const std::string &extensionName) const
{
    std::string ext = extensionName;
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (asset_formats::FindShaderSourceKind(ext)) {
        return ResourceType::Shader;
    }
    if (ext == ".mat") {
        return ResourceType::Material;
    }
    if (ext == ".physicmaterial") {
        return ResourceType::PhysicMaterial;
    }
    if (ext == ".effect" || ext == ".effectgroup") {
        return ResourceType::RenderEffect;
    }
    if (ext == ".particlegraph") {
        return ResourceType::ParticleGraph;
    }
    if (ext == ".inxdata") {
        return ResourceType::DataAsset;
    }
    if (ext == ".rendertexture") {
        return ResourceType::RenderTexture;
    }
    if (ext == ".meta") {
        return ResourceType::Meta;
    }
    if (ext == ".py") {
        return ResourceType::Script;
    }
    if (asset_formats::Contains(asset_formats::kTextureExtensions, ext)) {
        return ResourceType::Texture;
    }
    if (asset_formats::Contains(asset_formats::kAudioExtensions, ext)) {
        return ResourceType::Audio;
    }
    if (asset_formats::Contains(asset_formats::kMeshExtensions, ext)) {
        return ResourceType::Mesh;
    }
    if (asset_formats::Contains(asset_formats::kBinaryExtensions, ext)) {
        return ResourceType::DefaultBinary;
    }
    return ResourceType::DefaultText;
}

ResourceType AssetDatabase::GetResourceTypeForPath(const std::string &filePath) const
{
    return GetResourcesType(asset_formats::SourceExtension(filePath));
}

std::string AssetDatabase::CreateOrLoadMetadata(AssetMutationResult &result, bool readOnly,
                                                const std::string &identityKey,
                                                std::optional<AtomicFileState> *expectedMetadata,
                                                const PathWriteScope &writeScope, TextureSourceSnapshot *textureSource)
{
    const auto &filePath = result.path;
    const auto type = result.resourceType;
    if (filePath.empty()) {
        INXLOG_ERROR("Received empty filePath!");
        return "";
    }

    auto loader = m_loaders.find(type);
    if (loader == m_loaders.end()) {
        INXLOG_ERROR("Resource type not supported: ", static_cast<int>(type));
        return "";
    }

    WorkerMetadataPrepare candidate;
    candidate.writeScope = writeScope;
    candidate.file.path = filePath;
    candidate.file.normalizedPath = FilesystemPathKey(filePath);
    candidate.file.identityKey = identityKey;
    candidate.file.readOnly = readOnly;
    candidate.resourceType = type;
    candidate.loader = loader->second;
    candidate.fallbackGuid = GetGuidFromPath(filePath);
    if (!ReadFingerprint(ToFsPath(filePath), candidate.file.source)) {
        result.error = "Metadata preparation could not inspect source: " + filePath;
        INXLOG_ERROR("Failed to inspect source for resource registration: ", filePath);
        return "";
    }
    {
        const auto metadataStorage = ReserveMetadataRead(candidate);
        PrepareMetadata(candidate, textureSource);
    }
    if (!candidate.error.empty()) {
        result.error = "Metadata preparation failed: " + candidate.error;
        result.shaderDiagnostics = std::move(candidate.shaderDiagnostics);
        if (result.shaderDiagnostics.empty())
            INXLOG_ERROR("Failed to prepare resource metadata: ", filePath, ": ", candidate.error);
        return "";
    }
    const std::string &preservedGuid = candidate.fallbackGuid;
    const auto validateIdentity = [&](const std::string &guid) {
        const auto registered = m_guidToPath.find(guid);
        if (registered != m_guidToPath.end() && FilesystemPathKey(registered->second) != FilesystemPathKey(filePath))
            throw std::runtime_error("Asset GUID is already registered at another path: " + guid + " ('" +
                                     registered->second + "', '" + filePath + "')");
        if (!preservedGuid.empty() && guid != preservedGuid)
            throw std::runtime_error("Asset metadata changed the registered GUID at path: " + filePath);
    };
    validateIdentity(candidate.metadata->GetGuid());
    if (textureSource && !textureSource->Reserve(m_frameWork))
        return "";
    if (!readOnly) {
        PublishMissingMetadata(candidate, m_projectRoot, textureSource);
        if (candidate.adoptingSidecar) {
            if (textureSource)
                textureSource->storage.reset();
            const auto metadataStorage = ReserveMetadataRead(candidate);
            FinishMetadataAdoption(candidate, textureSource);
        }
        if (!candidate.error.empty()) {
            result.error = "Metadata publication failed: " + candidate.error;
            result.shaderDiagnostics = std::move(candidate.shaderDiagnostics);
            if (result.shaderDiagnostics.empty())
                INXLOG_ERROR("Failed to publish resource metadata: ", filePath, ": ", candidate.error);
            return "";
        }
        if (textureSource && !textureSource->Reserve(m_frameWork))
            return "";
    }
    const auto &metaFile = *candidate.metadata;
    const std::string guid = metaFile.GetGuid();
    validateIdentity(guid);
    const std::string metaFilePath = InxResourceMeta::GetMetaFilePath(filePath);
    AtomicFileState metadataState = candidate.expectedMetadata.value_or(AtomicFileState{});

    // Validate ownership before the first durable write or live catalog edit.
    if (!readOnly) {
        auto content = metaFile.SerializeDocumentPortable(m_projectRoot).dump(4) + "\n";
        if (!MatchesConsumedDocument(content, metadataState)) {
            DocumentWriteOptions options;
            options.expectedFileState = metadataState;
            options.writeScope = writeScope;
            const auto ticket = DocumentStore::Instance().Submit(metaFilePath, std::move(content), options);
            ticket->Wait();
            metadataState = ticket->GetCommittedFileState().value();
        }
    }
    if (expectedMetadata && !readOnly)
        *expectedMetadata = metadataState;
    m_metas[guid] = candidate.metadata;
    UpdateMapping(guid, filePath);

    return guid;
}

void AssetDatabase::DeleteMetadata(const std::string &path)
{
    namespace fs = std::filesystem;

    std::string metaPath = InxResourceMeta::GetMetaFilePath(path);
    auto metaFsPath = ToFsPath(metaPath);
    if (fs::exists(metaFsPath)) {
        fs::remove(metaFsPath);
    }
    const auto pathIt = m_pathToGuid.find(FilesystemPathKey(path));
    if (pathIt != m_pathToGuid.end())
        m_metas.erase(pathIt->second);
}

void AssetDatabase::MoveMetadata(const std::string &oldPath, const std::string &newPath,
                                 const PathWriteScope &writeScope, const InxResourceMeta *replacement)
{
    namespace fs = std::filesystem;
    const auto guid = m_pathToGuid.at(FilesystemPathKey(oldPath));
    const auto current = m_metas.at(guid);
    const std::string oldMetaPath = InxResourceMeta::GetMetaFilePath(oldPath);
    const std::string newMetaPath = InxResourceMeta::GetMetaFilePath(newPath);
    const bool sameMetadata = FilesystemPathKey(oldMetaPath) == FilesystemPathKey(newMetaPath);
    const bool oldExists = fs::exists(ToFsPath(oldMetaPath));
    const bool newExists = !oldExists && fs::exists(ToFsPath(newMetaPath));
    AtomicFileState destinationState;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    const auto reserve = [&](uint64_t bytes) {
        if (!m_frameWork)
            return;
        const bool admitted = storage ? m_frameWork->TryGrowCpuStorage(*storage, bytes)
                                      : bool(storage = m_frameWork->TryReserveCpuStorage(bytes));
        if (!admitted)
            throw std::runtime_error("asset relocation requires " + std::to_string(bytes) + " CPU bytes for metadata");
    };
    std::optional<InxResourceMeta> authored;
    if (oldExists || newExists) {
        const auto &path = oldExists ? oldMetaPath : newMetaPath;
        std::optional<FileInput::Revision> revision;
        uint64_t bytes = 0;
        if (m_frameWork) {
            MetadataScan scan;
            bytes = PlanMetadataDocument(path, revision, scan, 0).value();
            reserve(bytes);
        }
        AtomicFileState consumed;
        authored.emplace(LoadMetadataDocument(path, &consumed, revision ? &*revision : nullptr, bytes));
        if (authored->GetGuid() != guid || authored->GetResourceType() != current->GetResourceType())
            throw std::runtime_error("asset relocation metadata has a different identity: " + path);
        if (newExists || sameMetadata)
            destinationState = consumed;
    }
    if (oldExists && !sameMetadata && fs::exists(ToFsPath(newMetaPath)))
        throw std::runtime_error("asset relocation destination metadata already exists: " + newPath);
    if (replacement)
        authored.reset();
    const auto &published = replacement ? *replacement : *current;
    if (m_frameWork)
        reserve(EstimateMetadataDocumentWorkspace(published) +
                (authored ? EstimateMetadataDocumentWorkspace(*authored) : 0) + 64u * 1024u + 32 * newPath.size());
    // Keep derived catalog fields even when the portable sidecar omits them.
    auto movedMeta = std::make_shared<InxResourceMeta>(published);
    movedMeta->UpdateFilePath(newPath);
    if (authored)
        authored->UpdateFilePath(newPath);
    const auto &sidecar = authored ? *authored : *movedMeta;
    if (oldExists && sameMetadata && ToFsPath(oldMetaPath).filename() != ToFsPath(newMetaPath).filename()) {
        fs::rename(ToFsPath(oldMetaPath), ToFsPath(newMetaPath));
        // A case-only rename can advance the change time. Accept only that
        // change on the same file and keep the atomic check for later edits.
        const auto renamed = CaptureAtomicFileState(newMetaPath);
        if (destinationState.revision && renamed.revision)
            destinationState.revision->changed = renamed.revision->changed;
        if (!(renamed == destinationState))
            throw std::runtime_error("asset metadata changed during case-only rename: " + newMetaPath);
    }
    DocumentWriteOptions options;
    options.expectedFileState = destinationState;
    options.writeScope = writeScope;
    DocumentStore::Instance().WriteStreamAndWait(
        newMetaPath,
        [&](std::ostream &stream) {
            stream << std::setw(4) << sidecar.SerializeDocumentPortable(m_projectRoot) << '\n';
        },
        options);
    if (oldExists && !sameMetadata) {
        std::error_code error;
        if (!fs::remove(ToFsPath(oldMetaPath), error) || error) {
            std::error_code cleanupError;
            fs::remove(ToFsPath(newMetaPath), cleanupError);
            throw std::runtime_error("Failed to remove old asset metadata: " + oldMetaPath);
        }
    }
    m_metas[guid] = std::move(movedMeta);
}

std::string AssetDatabase::FindShaderPathById(const std::string &shaderId, const std::string &shaderType) const
{
    const auto snapshot = LoadQuerySnapshot();
    const auto guid = FindShaderGuidInCatalog(*snapshot, shaderId, shaderType);
    const auto path = snapshot->guidToPath.find(guid);
    return path == snapshot->guidToPath.end() ? std::string{} : path->second;
}

AssetDatabase::ShaderCatalog AssetDatabase::CaptureShaderCatalog() const
{
    return {m_projectRoot, LoadQuerySnapshot()};
}

std::string AssetDatabase::ShaderCatalog::GetGuidFromPath(const std::string &path) const
{
    const auto it = m_query->pathToGuid.find(AssetPathKey(path));
    return it == m_query->pathToGuid.end() ? std::string{} : it->second;
}

std::string AssetDatabase::ShaderCatalog::GetPathFromGuid(const std::string &guid) const
{
    const auto it = m_query->guidToPath.find(guid);
    return it == m_query->guidToPath.end() ? std::string{} : it->second;
}

std::string AssetDatabase::ShaderCatalog::FindShaderPathById(const std::string &id, const std::string &stage) const
{
    return GetPathFromGuid(FindShaderGuidInCatalog(*m_query, id, stage));
}

std::shared_ptr<const AssetCatalogSnapshot> AssetDatabase::ShaderCatalog::GetCatalogSnapshot() const
{
    return m_query->catalog;
}

uint64_t AssetDatabase::ShaderCatalog::GetGeneration() const noexcept
{
    return m_query->generation;
}

std::vector<ShaderSourceMetadata> AssetDatabase::ShaderCatalog::GetSourceMetadata() const
{
    std::vector<ShaderSourceMetadata> result;
    for (const auto &[guid, meta] : m_query->metas) {
        const auto path = m_query->guidToPath.find(guid);
        if (!meta || path == m_query->guidToPath.end() || !asset_formats::FindShaderSourceKind(path->second) ||
            ShaderPathIndexKey(*meta).empty())
            continue;
        const auto id = meta->GetDataAs<std::string>("shader_id");
        // Incomplete declarations still participate in the native ID conflict
        // rule, but cannot become choices until their picker metadata publishes.
        if (!id.empty())
            result.push_back({guid, path->second, id, meta->GetDataAs<std::string>("type"),
                              meta->HasKey("shader_domain") ? meta->GetDataAs<std::string>("shader_domain") : "",
                              !meta->HasKey("shader_hidden") || !meta->HasKey("shader_domain") ||
                                  meta->GetDataAs<bool>("shader_hidden")});
    }
    return result;
}

std::string AssetDatabase::FindShaderGuidById(const std::string &shaderId, const std::string &shaderType) const
{
    return FindShaderGuidInCatalog(*LoadQuerySnapshot(), shaderId, shaderType);
}

std::string AssetDatabase::FindShaderGuidInCatalog(const QuerySnapshot &snapshot, const std::string &shaderId,
                                                   const std::string &shaderType)
{
    if (shaderType.empty()) {
        std::string path;
        for (const auto &kind : asset_formats::kShaderSourceKinds) {
            const auto candidate = FindShaderGuidInCatalog(snapshot, shaderId, std::string(kind.stage));
            if (candidate.empty())
                continue;
            if (!path.empty() && path != candidate)
                throw std::invalid_argument("Shader ID is ambiguous across source kinds: " + shaderId);
            path = candidate;
        }
        return path;
    }
    std::string stage;
    if (shaderType == "vertex" || shaderType == ".vert" || shaderType == "vert") {
        stage = "vertex";
    } else if (shaderType == "fragment" || shaderType == ".frag" || shaderType == "frag") {
        stage = "fragment";
    } else {
        stage = shaderType;
    }

    const auto found = snapshot.shaderGuids.find(stage + ":" + shaderId);
    if (found == snapshot.shaderGuids.end())
        return {};
    if (found->second.empty())
        throw std::invalid_argument("Shader ID is ambiguous: " + shaderId + "; use an asset GUID or path");
    return found->second;
}

void AssetDatabase::BuildShaderIdIndex(QuerySnapshot &snapshot)
{
    snapshot.shaderGuids.clear();
    for (const auto &[guid, meta] : snapshot.metas) {
        if (!meta)
            continue;
        auto key = ShaderPathIndexKey(*meta);
        if (key.empty())
            continue;
        const auto path = snapshot.guidToPath.find(guid);
        if (path != snapshot.guidToPath.end()) {
            const auto [found, inserted] = snapshot.shaderGuids.try_emplace(std::move(key), guid);
            if (!inserted && found->second != guid)
                found->second.clear();
        }
    }
}

} // namespace infernux
