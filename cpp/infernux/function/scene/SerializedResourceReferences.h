#pragma once

#include <core/types/InxFwdType.h>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernux
{

struct DirectSceneResourceReference
{
    std::string guid;
    ResourceType expectedType = ResourceType::Meta;
    std::string location;
};

// Direct authored references only: no catalog access, resource loading or
// graph mutation. Import workers and owner-side Scene preflight share rules.
using SerializedAssetVisitor =
    std::function<void(const std::string &guid, ResourceType type, const std::string &location)>;

void VisitSceneResourceReferences(const nlohmann::json &document, const SerializedAssetVisitor &visit);
void VisitPrefabResourceReferences(const nlohmann::json &document, const SerializedAssetVisitor &visit);
[[nodiscard]] std::vector<DirectSceneResourceReference>
CollectDirectSceneResourceReferences(const nlohmann::json &document);

// A compact import product. The fingerprint is the existing AtomicFileState
// fingerprint of the exact source bytes, so unobserved external edits cannot
// reuse references from the previous import.
[[nodiscard]] std::string
SerializeSceneResourceReferenceIndex(const std::vector<DirectSceneResourceReference> &references,
                                     uint64_t sourceFingerprint);
[[nodiscard]] std::optional<std::vector<DirectSceneResourceReference>>
ReadSceneResourceReferenceIndex(const std::string &serialized, uint64_t sourceFingerprint);

struct CookedSceneDocumentArtifact
{
    std::string bytes;
    std::string resourceReferences;
};

// Input is the resolved runtime JSON after mesh cooking and path rewriting.
// The reference index describes the exact compact bytes shipped to the reader.
[[nodiscard]] CookedSceneDocumentArtifact PrepareCookedSceneDocumentArtifact(std::string_view source);

} // namespace infernux
