#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{
class InxMesh;
struct ImportArtifact;

// Author documents retain their editable inline geometry. Import cooks the
// immutable streams into Library; only the runtime projection uses these keys.
class SceneMeshArtifacts final
{
  public:
    using ComponentMap = std::unordered_map<std::string, std::string>;
    struct PreloadPlan
    {
        std::vector<std::string> artifactKeys;
        bool hasUnpreparedInlineGeometry = false;
    };

    static void CookAndApply(nlohmann::json &document, ImportArtifact &artifact);
    [[nodiscard]] static std::string CaptureSerialized(const std::string &sourcePath);
    [[nodiscard]] static ComponentMap ParseSerialized(const std::string &serialized);
    [[nodiscard]] static ComponentMap Capture(const std::string &sourcePath);
    static void Apply(nlohmann::json &document, const ComponentMap &components);
    [[nodiscard]] static PreloadPlan InspectForPreload(const nlohmann::json &document);
    [[nodiscard]] static std::shared_ptr<InxMesh> Load(const std::string &key);
    [[nodiscard]] static std::vector<std::shared_ptr<InxMesh>> Preload(const nlohmann::json &document);
    [[nodiscard]] static std::vector<std::shared_ptr<InxMesh>>
    PreloadKeys(const std::vector<std::string> &artifactKeys);
    [[nodiscard]] static std::string RelativePath(const std::string &key);

    // A Play snapshot is an in-process runtime document, not an author file.
    // It references already prepared geometry instead of copying vertex JSON.
    class SnapshotScope final
    {
      public:
        explicit SnapshotScope(bool snapshot = true);
        ~SnapshotScope();

      private:
        bool m_previous;
    };
    [[nodiscard]] static bool IsSnapshot();
};
} // namespace infernux
