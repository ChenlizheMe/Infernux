#pragma once

#include "SceneAuthoringIdentity.h"
#include "SerializedResourceReferences.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <platform/filesystem/AtomicFile.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{
class InxMesh;

struct PrebuiltPythonComponentDescriptor
{
    uint64_t objectId = 0;
    std::string documentPath;
    nlohmann::json component;
};

struct ScenePrebuiltObjectIndex
{
    std::unordered_set<uint64_t> objectIds;
    std::unordered_map<uint64_t, std::vector<std::string>> nativeTypesByObject;
    std::vector<PrebuiltPythonComponentDescriptor> pythonDescriptors;
    std::vector<size_t> modelCandidateRootIndices;
    uint64_t highestObjectId = 0;
    uint64_t highestComponentId = 0;
    bool hasModelReconciliationCandidates = false;
};

struct SceneDocumentReadPayload
{
    nlohmann::json document;
    SceneAuthoringIdentity identities;
    std::vector<std::shared_ptr<InxMesh>> meshAssets;
    std::vector<DirectSceneResourceReference> directResourceReferences;
    ScenePrebuiltObjectIndex objectIndex;
};

class SceneDocumentReadTicket
{
  public:
    enum class Status : uint8_t
    {
        Pending,
        Ready,
        Failed,
        Cancelled,
        Consumed,
    };

    SceneDocumentReadTicket() = default;

    [[nodiscard]] bool IsComplete() const noexcept;
    [[nodiscard]] bool IsReady() const noexcept;
    [[nodiscard]] bool RanOnWorker() const noexcept;
    [[nodiscard]] bool WasCacheHit() const;
    [[nodiscard]] bool UsedResourceReferenceIndex() const;
    [[nodiscard]] std::string GetStatusName() const;
    [[nodiscard]] std::string GetError() const;
    [[nodiscard]] std::optional<AtomicFileState> GetFileState() const;
    bool Cancel();
    nlohmann::json TakeDocument();
    SceneDocumentReadPayload TakePayload();

  private:
    struct State
    {
        std::atomic<Status> status{Status::Pending};
        std::atomic<bool> cancelRequested{false};
        std::atomic<uint64_t> callerThread{0};
        std::atomic<uint64_t> workerThread{0};
        mutable std::mutex mutex;
        nlohmann::json document;
        SceneAuthoringIdentity identities;
        std::vector<std::shared_ptr<InxMesh>> meshAssets;
        std::vector<DirectSceneResourceReference> directResourceReferences;
        ScenePrebuiltObjectIndex objectIndex;
        std::optional<AtomicFileState> fileState;
        bool cacheHit = false;
        bool resourceReferenceIndexHit = false;
        std::string error;
    };

    explicit SceneDocumentReadTicket(std::shared_ptr<State> state) : m_state(std::move(state))
    {
    }

    std::shared_ptr<State> m_state;

    friend SceneDocumentReadTicket ScheduleSceneDocumentRead(const std::string &path);
};

SceneDocumentReadTicket ScheduleSceneDocumentRead(const std::string &path);

// Shared by Scene file reads and cook after authored identities/Prefabs resolve.
// Validates the in-memory document without allocating or changing a live World.
void ValidateResolvedSceneDocument(const nlohmann::json &document);

} // namespace infernux
