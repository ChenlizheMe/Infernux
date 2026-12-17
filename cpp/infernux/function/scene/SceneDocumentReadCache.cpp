#include "SceneDocumentReadCache.h"

#include <list>
#include <mutex>
#include <platform/filesystem/InxPath.h>

namespace infernux
{
struct CachedSceneReadDocument
{
    std::string sourceKey;
    std::string importedMeshes;
    SceneDocumentReadCache::Snapshot snapshot;
    uint64_t storageBytes = 0;
};

namespace
{
constexpr uint64_t MaximumSourceBytes = 64ull * 1024 * 1024;
constexpr uint64_t MaximumStorageBytes = 64ull * 1024 * 1024;
constexpr size_t MaximumEntries = 2;

struct CacheStorage
{
    std::mutex mutex;
    std::list<std::shared_ptr<const CachedSceneReadDocument>> entries;
    uint64_t bytes = 0;
    uint64_t epoch = 0;
};

CacheStorage &Storage()
{
    static CacheStorage storage;
    return storage;
}

uint64_t DocumentStorage(const nlohmann::json &value)
{
    uint64_t bytes = sizeof(value);
    if (value.is_string()) {
        bytes += sizeof(std::string) + value.get_ref<const std::string &>().capacity() + 17;
    } else if (value.is_object()) {
        const auto &object = value.get_ref<const nlohmann::json::object_t &>();
        // Include tree links, allocator overhead and key capacity. Counting
        // small-string storage twice conservatively bounds the retained DOM.
        bytes += sizeof(object) + object.size() * (sizeof(nlohmann::json::object_t::value_type) + 4 * sizeof(void *) + 16);
        for (const auto &[key, child] : object)
            bytes += key.capacity() + 17 + DocumentStorage(child) - sizeof(child);
    } else if (value.is_array()) {
        const auto &array = value.get_ref<const nlohmann::json::array_t &>();
        bytes += sizeof(array) + array.capacity() * sizeof(nlohmann::json);
        for (const auto &child : array)
            bytes += DocumentStorage(child) - sizeof(child);
    } else if (value.is_binary()) {
        bytes += sizeof(nlohmann::json::binary_t) + value.get_binary().capacity() + 16;
    }
    return bytes;
}
} // namespace

SceneDocumentReadCache::SceneDocumentReadCache(std::string sourceKey, FileInput &source, std::string importedMeshes)
    : m_sourceKey(std::move(sourceKey)), m_source(source), m_revision(source.InspectRevision()),
      m_importedMeshes(std::move(importedMeshes))
{
    if (m_revision.data.size > MaximumSourceBytes)
        m_sourceKey.clear();
    auto &storage = Storage();
    std::lock_guard lock(storage.mutex);
    m_epoch = storage.epoch;
}

std::optional<SceneDocumentReadCache::Snapshot> SceneDocumentReadCache::Load()
{
    if (m_sourceKey.empty())
        return std::nullopt;
    std::shared_ptr<const CachedSceneReadDocument> found;
    auto &storage = Storage();
    {
        std::lock_guard lock(storage.mutex);
        if (m_epoch != storage.epoch)
            return std::nullopt;
        for (auto it = storage.entries.begin(); it != storage.entries.end(); ++it) {
            const auto &entry = *it;
            if (entry->sourceKey == m_sourceKey && entry->snapshot.fileState.revision == m_revision &&
                entry->importedMeshes == m_importedMeshes) {
                found = entry;
                storage.entries.splice(storage.entries.begin(), storage.entries, it);
                break;
            }
        }
    }
    if (!found)
        return std::nullopt;
    // Each consumer mutates its own identity projection. No live World, mesh
    // or Python object is retained, and copying does not hold the cache lock.
    auto result = found->snapshot;
    if (!(m_source.InspectRevision() == m_revision))
        return std::nullopt;
    return result;
}

void SceneDocumentReadCache::Prepare(const nlohmann::json &document, const AtomicFileState &sourceState,
                                     const std::vector<std::string> &meshArtifactKeys)
{
    if (m_sourceKey.empty() || !sourceState.revision)
        return;
    uint64_t bytes = DocumentStorage(document) + sizeof(CachedSceneReadDocument) +
                     m_sourceKey.capacity() + m_importedMeshes.capacity() + 64 +
                     meshArtifactKeys.capacity() * sizeof(std::string);
    for (const auto &key : meshArtifactKeys)
        bytes += key.capacity() + 17;
    if (bytes > MaximumStorageBytes)
        return;
    m_pending = std::make_shared<CachedSceneReadDocument>(
        CachedSceneReadDocument{m_sourceKey, m_importedMeshes, {document, sourceState, meshArtifactKeys}, bytes});
}

void SceneDocumentReadCache::Publish()
{
    if (!m_pending)
        return;
    auto &storage = Storage();
    std::lock_guard lock(storage.mutex);
    if (m_epoch != storage.epoch)
        return;
    for (auto it = storage.entries.begin(); it != storage.entries.end();) {
        if ((*it)->sourceKey == m_sourceKey) {
            storage.bytes -= (*it)->storageBytes;
            it = storage.entries.erase(it);
        } else {
            ++it;
        }
    }
    while (!storage.entries.empty() && (storage.entries.size() >= MaximumEntries ||
                                        storage.bytes + m_pending->storageBytes > MaximumStorageBytes)) {
        storage.bytes -= storage.entries.back()->storageBytes;
        storage.entries.pop_back();
    }
    storage.bytes += m_pending->storageBytes;
    storage.entries.push_front(std::move(m_pending));
}

void SceneDocumentReadCache::Clear()
{
    auto &storage = Storage();
    std::lock_guard lock(storage.mutex);
    storage.entries.clear();
    storage.bytes = 0;
    ++storage.epoch;
}
} // namespace infernux
