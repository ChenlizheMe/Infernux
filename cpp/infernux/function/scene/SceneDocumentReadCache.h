#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <platform/filesystem/AtomicFile.h>
#include <string>
#include <vector>

namespace infernux
{
class FileInput;
struct CachedSceneReadDocument;

/// A derived, compact source projection, before per-load identity decoding.
/// No World, asset residency or Python preflight results enter this cache.
/// Retention is bounded by memory and entry count, and ends with the engine.
class SceneDocumentReadCache final
{
  public:
    struct Snapshot
    {
        nlohmann::json document;
        AtomicFileState fileState;
        std::vector<std::string> meshArtifactKeys;
    };

    SceneDocumentReadCache(std::string sourceKey, FileInput &source, std::string importedMeshes);
    [[nodiscard]] std::optional<Snapshot> Load();
    void Prepare(const nlohmann::json &document, const AtomicFileState &sourceState,
                 const std::vector<std::string> &meshArtifactKeys);
    /// Called only after normal structural validation and mesh preparation.
    void Publish();
    static void Clear();

  private:
    std::string m_sourceKey;
    FileInput &m_source;
    FileRevision m_revision;
    std::string m_importedMeshes;
    uint64_t m_epoch = 0;
    std::shared_ptr<const CachedSceneReadDocument> m_pending;
};
} // namespace infernux
