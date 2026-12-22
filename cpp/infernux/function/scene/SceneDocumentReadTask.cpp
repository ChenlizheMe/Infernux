#include "SceneDocumentReadTask.h"
#include "SceneDocumentReadCache.h"

#include <algorithm>
#include <chrono>
#include <core/log/InxLog.h>
#include <core/threading/JobSystem.h>
#include <cstdlib>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetImporter/SceneDocumentArtifact.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMesh/SceneMeshArtifacts.h>
#include <function/scene/ComponentFactory.h>
#include <function/scene/ComponentRecord.h>
#include <function/scene/GameObject.h>
#include <function/scene/SceneAuthoringIdentity.h>
#include <functional>
#include <platform/filesystem/AssetDocument.h>
#include <platform/filesystem/InxPath.h>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace infernux
{
namespace
{

using json = nlohmann::json;

uint64_t CurrentThreadId() noexcept
{
    return static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

void RequireExactFields(const json &document, const std::unordered_set<std::string> &allowed, const std::string &path)
{
    if (!document.is_object())
        throw std::invalid_argument(path + " must be an object");
    for (const auto &[key, value] : document.items()) {
        (void)value;
        if (allowed.find(key) == allowed.end())
            throw std::invalid_argument(path + " contains unknown field '" + key + "'");
    }
}

uint64_t RequirePositiveId(const json &document, const char *field, const std::string &path)
{
    if (!document.contains(field) || !document[field].is_number_unsigned())
        throw std::invalid_argument(path + "." + field + " must be an unsigned integer");
    const uint64_t value = document[field].get<uint64_t>();
    if (value == 0)
        throw std::invalid_argument(path + "." + field + " must be non-zero");
    return value;
}

void ValidateNativeComponentRecord(const json &component, const std::string &path,
                                   std::unordered_set<uint64_t> &componentIds,
                                   std::unordered_map<uint64_t, std::string> &componentTypes)
{
    if (!component.is_object() || !component.contains("type") || !component["type"].is_string() ||
        component["type"].get_ref<const std::string &>().empty() || !component.contains("enabled") ||
        !component["enabled"].is_boolean() || !component.contains("execution_order") ||
        !component["execution_order"].is_number_integer()) {
        throw std::invalid_argument(path + " has invalid common component fields");
    }
    const std::string type = component["type"].get<std::string>();
    if (!ComponentFactory::IsRegistered(type))
        throw std::invalid_argument(path + " references unregistered native component type '" + type + "'");
    try {
        ComponentFactory::ValidateDocument(type, component);
    } catch (const std::exception &error) {
        throw std::invalid_argument(path + ": " + error.what());
    }

    const uint64_t id = RequirePositiveId(component, "component_id", path);
    if (!componentIds.insert(id).second)
        throw std::invalid_argument(path + " duplicates component_id " + std::to_string(id));
    componentTypes.emplace(id, type);
}

std::string ValidateUnifiedComponentRecord(const json &component, const std::function<std::string()> &makePath,
                                           std::unordered_set<uint64_t> &componentIds,
                                           std::unordered_map<uint64_t, std::string> &componentTypes)
{
    DecodedComponentRecord record;
    try {
        record = DecodeComponentRecord(component);
    } catch (const std::exception &error) {
        throw std::invalid_argument(makePath() + ": " + error.what());
    }
    if (!componentIds.insert(record.componentId).second)
        throw std::invalid_argument(makePath() + " duplicates component_id " + std::to_string(record.componentId));
    if (record.kind == ComponentRecordKind::Python)
        return {};
    if (!ComponentFactory::IsRegistered(record.nativeTypeName)) {
        throw std::invalid_argument(makePath() + " references unregistered native component type '" +
                                    record.nativeTypeName + "'");
    }
    try {
        ComponentFactory::ValidateDocument(record.nativeTypeName, BuildNativeComponentDocument(record));
    } catch (const std::exception &error) {
        throw std::invalid_argument(makePath() + ": " + error.what());
    }
    componentTypes.emplace(record.componentId, record.nativeTypeName);
    return record.nativeTypeName;
}

void ValidateObject(const json &object, const std::function<std::string()> &makePath,
                    std::unordered_set<uint64_t> &objectIds, std::unordered_set<uint64_t> &componentIds,
                    std::unordered_map<uint64_t, std::string> &componentTypes)
{
    static const std::unordered_set<std::string> allowed = {
        "name",      "id",          "active",      "is_static",        "tag",
        "layer",     "prefab_guid", "prefab_root", "prefab_source_id", "prefab_source",
        "transform", "components",  "children",    "model_source",
    };
    if (!object.is_object())
        throw std::invalid_argument(makePath() + " must be an object");
    for (const auto &[key, value] : object.items()) {
        (void)value;
        if (allowed.find(key) == allowed.end())
            throw std::invalid_argument(makePath() + " contains unknown field '" + key + "'");
    }
    if (!object.contains("name") || !object["name"].is_string() || !object.contains("active") ||
        !object["active"].is_boolean() || !object.contains("is_static") || !object["is_static"].is_boolean() ||
        !object.contains("tag") || !object["tag"].is_string() || !object.contains("layer") ||
        !object["layer"].is_number_integer() || !object.contains("transform") || !object.contains("components") ||
        !object["components"].is_array() || !object.contains("children") || !object["children"].is_array()) {
        throw std::invalid_argument(makePath() + " has invalid GameObject fields");
    }
    const int layer = object["layer"].get<int>();
    if (object.contains("model_source"))
        GameObject::ValidateModelSourceDocument(object["model_source"]);
    if (layer < 0 || layer >= 32)
        throw std::invalid_argument(makePath() + ".layer must be in [0, 31]");
    if (object.contains("prefab_guid") && !object["prefab_guid"].is_string())
        throw std::invalid_argument(makePath() + ".prefab_guid must be a string");
    if (object.contains("prefab_root") && !object["prefab_root"].is_boolean())
        throw std::invalid_argument(makePath() + ".prefab_root must be boolean");
    if (object.contains("prefab_source_id"))
        RequirePositiveId(object, "prefab_source_id", makePath());
    if (object.contains("prefab_source") &&
        (!object["prefab_source"].is_object() || !object.value("prefab_root", false) ||
         object.value("prefab_guid", std::string{}).empty()))
        throw std::invalid_argument(makePath() + ".prefab_source requires a linked prefab root and an object document");

    if (!object.contains("id") || !object["id"].is_number_unsigned())
        throw std::invalid_argument(makePath() + ".id must be an unsigned integer");
    const uint64_t objectId = object["id"].get<uint64_t>();
    if (objectId == 0)
        throw std::invalid_argument(makePath() + ".id must be non-zero");
    if (!objectIds.insert(objectId).second)
        throw std::invalid_argument(makePath() + " duplicates GameObject id " + std::to_string(objectId));

    const auto &transform = object["transform"];
    if (!transform.is_object() || !transform.contains("type") || !transform["type"].is_string() ||
        transform["type"].get_ref<const std::string &>() != "Transform" || !transform.contains("enabled") ||
        !transform["enabled"].is_boolean() || !transform.contains("execution_order") ||
        !transform["execution_order"].is_number_integer()) {
        ValidateNativeComponentRecord(transform, makePath() + ".transform", componentIds, componentTypes);
        throw std::invalid_argument(makePath() + ".transform must have type Transform");
    }
    try {
        ComponentFactory::ValidateDocument("Transform", transform);
    } catch (const std::exception &error) {
        throw std::invalid_argument(makePath() + ".transform: " + error.what());
    }
    if (!transform.contains("component_id") || !transform["component_id"].is_number_unsigned() ||
        transform["component_id"].get<uint64_t>() == 0) {
        (void)RequirePositiveId(transform, "component_id", makePath() + ".transform");
    }
    const uint64_t transformId = transform["component_id"].get<uint64_t>();
    if (!componentIds.insert(transformId).second)
        throw std::invalid_argument(makePath() + ".transform duplicates component_id " + std::to_string(transformId));
    componentTypes.emplace(transformId, "Transform");

    const auto &components = object["components"];
    std::vector<std::string> attachedNativeTypes;
    attachedNativeTypes.reserve(components.size());
    for (size_t index = 0; index < components.size(); ++index) {
        const auto componentPath = [&makePath, index]() {
            return makePath() + ".components[" + std::to_string(index) + "]";
        };
        std::string nativeType =
            ValidateUnifiedComponentRecord(components[index], componentPath, componentIds, componentTypes);
        if (nativeType.empty())
            continue;
        const auto blockers = ComponentFactory::GetAttachmentBlockers(nativeType, attachedNativeTypes);
        if (!blockers.empty()) {
            throw std::invalid_argument(componentPath() + " rejects component '" + nativeType +
                                        "': " + blockers.front());
        }
        attachedNativeTypes.push_back(std::move(nativeType));
    }

    const auto &children = object["children"];
    for (size_t index = 0; index < children.size(); ++index) {
        ValidateObject(
            children[index], [&makePath, index]() { return makePath() + ".children[" + std::to_string(index) + "]"; },
            objectIds, componentIds, componentTypes);
    }
}

} // namespace

void ValidateResolvedSceneDocument(const nlohmann::json &document)
{
    static const std::unordered_set<std::string> allowed = {
        "name",
        "isPlaying",
        "objects",
        "mainCameraComponentId",
        "environment",
        "nextObjectId",
        "nextComponentId",
        "authoring_identity",
        "physics_backend",
    };
    RequireExactFields(document, allowed, "Scene");
    if (!document.contains("name") || !document["name"].is_string() || !document.contains("isPlaying") ||
        !document["isPlaying"].is_boolean() || !document.contains("objects") || !document["objects"].is_array()) {
        throw std::invalid_argument("Scene has invalid required fields");
    }
    if (document.contains("physics_backend") &&
        (!document["physics_backend"].is_string() ||
         (document["physics_backend"] != "cpu" && document["physics_backend"] != "gpu")))
        throw std::invalid_argument("Scene.physics_backend must be 'cpu' or 'gpu'");

    const size_t rootCount = document["objects"].size();
    std::unordered_set<uint64_t> objectIds;
    std::unordered_set<uint64_t> componentIds;
    std::unordered_map<uint64_t, std::string> componentTypes;
    objectIds.reserve(rootCount * 2u);
    componentIds.reserve(rootCount * 4u);
    componentTypes.reserve(rootCount * 4u);
    for (size_t index = 0; index < rootCount; ++index) {
        ValidateObject(
            document["objects"][index], [index]() { return "Scene.objects[" + std::to_string(index) + "]"; }, objectIds,
            componentIds, componentTypes);
    }

    for (const auto &[key, identities] :
         {std::pair<const char *, const std::unordered_set<uint64_t> &>{"nextObjectId", objectIds},
          {"nextComponentId", componentIds}}) {
        if (!document.contains(key))
            continue;
        const uint64_t next = RequirePositiveId(document, key, "Scene");
        for (const uint64_t id : identities)
            if (id >= next)
                throw std::invalid_argument(std::string("Scene.") + key + " must exceed all document identities");
    }

    if (document.contains("mainCameraComponentId")) {
        const uint64_t cameraId = RequirePositiveId(document, "mainCameraComponentId", "Scene");
        const auto camera = componentTypes.find(cameraId);
        if (camera == componentTypes.end() || camera->second != "Camera")
            throw std::invalid_argument("Scene.mainCameraComponentId must reference a native Camera");
    }
}

bool SceneDocumentReadTicket::IsComplete() const noexcept
{
    if (!m_state)
        return true;
    return m_state->status.load(std::memory_order_acquire) != Status::Pending;
}

bool SceneDocumentReadTicket::IsReady() const noexcept
{
    return m_state && m_state->status.load(std::memory_order_acquire) == Status::Ready;
}

bool SceneDocumentReadTicket::RanOnWorker() const noexcept
{
    if (!m_state)
        return false;
    const uint64_t workerThread = m_state->workerThread.load(std::memory_order_acquire);
    return workerThread != 0 && workerThread != m_state->callerThread.load(std::memory_order_acquire);
}

bool SceneDocumentReadTicket::WasCacheHit() const
{
    if (!m_state)
        return false;
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->cacheHit;
}

bool SceneDocumentReadTicket::UsedResourceReferenceIndex() const
{
    if (!m_state)
        return false;
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->resourceReferenceIndexHit;
}

std::string SceneDocumentReadTicket::GetStatusName() const
{
    if (!m_state)
        return "invalid";
    switch (m_state->status.load(std::memory_order_acquire)) {
    case Status::Pending:
        return "pending";
    case Status::Ready:
        return "ready";
    case Status::Failed:
        return "failed";
    case Status::Cancelled:
        return "cancelled";
    case Status::Consumed:
        return "consumed";
    }
    return "invalid";
}

std::string SceneDocumentReadTicket::GetError() const
{
    if (!m_state)
        return "invalid scene document ticket";
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->error;
}

std::optional<AtomicFileState> SceneDocumentReadTicket::GetFileState() const
{
    if (!m_state)
        return std::nullopt;
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->fileState;
}

bool SceneDocumentReadTicket::Cancel()
{
    if (!m_state)
        return false;
    std::lock_guard<std::mutex> lock(m_state->mutex);
    const Status status = m_state->status.load(std::memory_order_acquire);
    if (status == Status::Pending) {
        m_state->cancelRequested.store(true, std::memory_order_release);
        return true;
    }
    if (status == Status::Ready) {
        m_state->document = json();
        m_state->identities = {};
        m_state->meshAssets.clear();
        m_state->directResourceReferences.clear();
        m_state->objectIndex = {};
        m_state->fileState.reset();
        m_state->status.store(Status::Cancelled, std::memory_order_release);
        return true;
    }
    return false;
}

SceneDocumentReadPayload SceneDocumentReadTicket::TakePayload()
{
    if (!m_state)
        throw std::logic_error("invalid scene document ticket");
    std::lock_guard<std::mutex> lock(m_state->mutex);
    if (m_state->status.load(std::memory_order_acquire) != Status::Ready)
        throw std::logic_error("scene document ticket is not ready");
    SceneDocumentReadPayload payload{std::move(m_state->document), std::move(m_state->identities),
                                     std::move(m_state->meshAssets), std::move(m_state->directResourceReferences),
                                     std::move(m_state->objectIndex)};
    m_state->status.store(Status::Consumed, std::memory_order_release);
    return payload;
}

nlohmann::json SceneDocumentReadTicket::TakeDocument()
{
    SceneDocumentReadPayload payload = TakePayload();
    if (!payload.document.contains("authoring_identity"))
        payload.document["authoring_identity"] = SerializeSceneAuthoringIdentity(payload.identities);
    return std::move(payload.document);
}

namespace
{
ScenePrebuiltObjectIndex BuildPrebuiltObjectIndex(const nlohmann::json &document)
{
    ScenePrebuiltObjectIndex index;
    const auto objectsIt = document.find("objects");
    if (objectsIt == document.end() || !objectsIt->is_array())
        return index;

    static constexpr std::string_view kNativeTypePrefix = "native:infernux.";
    index.objectIds.reserve(objectsIt->size() * 2u);
    index.nativeTypesByObject.reserve(objectsIt->size() * 2u);

    const auto tryParseUint64 = [](const nlohmann::json &val, uint64_t &out) noexcept -> bool {
        if (val.is_number_unsigned()) {
            out = val.get<uint64_t>();
            return true;
        }
        if (val.is_number_integer()) {
            const int64_t signedVal = val.get<int64_t>();
            if (signedVal >= 0) {
                out = static_cast<uint64_t>(signedVal);
                return true;
            }
        }
        return false;
    };

    const auto visit = [&](const auto &self, const nlohmann::json &object) -> bool {
        if (!object.is_object())
            return false;
        const auto idIt = object.find("id");
        uint64_t objectId = 0;
        const bool hasValidObjectId = (idIt != object.end() && tryParseUint64(*idIt, objectId));
        if (hasValidObjectId) {
            index.objectIds.insert(objectId);
            index.highestObjectId = std::max(index.highestObjectId, objectId);
        }

        uint64_t parsedCid = 0;
        const auto transformIt = object.find("transform");
        if (transformIt != object.end() && transformIt->is_object()) {
            const auto cidIt = transformIt->find("component_id");
            if (cidIt != transformIt->end() && tryParseUint64(*cidIt, parsedCid))
                index.highestComponentId = std::max(index.highestComponentId, parsedCid);
        }

        bool subtreeHasCandidate = object.contains("model_source");
        const auto componentsIt = object.find("components");
        if (componentsIt != object.end() && componentsIt->is_array()) {
            std::vector<std::string> *vecPtr = nullptr;
            if (hasValidObjectId) {
                auto &vec = index.nativeTypesByObject[objectId];
                vec.reserve(componentsIt->size() + 1u);
                if (transformIt != object.end() && transformIt->is_object()) {
                    const auto typeIt = transformIt->find("type");
                    if (typeIt != transformIt->end() && typeIt->is_string())
                        vec.push_back(typeIt->get_ref<const std::string &>());
                }
                vecPtr = &vec;
            }
            size_t componentIndex = 0;
            for (const auto &component : *componentsIt) {
                if (component.is_object()) {
                    if (const auto cidIt = component.find("component_id");
                        cidIt != component.end() && tryParseUint64(*cidIt, parsedCid))
                        index.highestComponentId = std::max(index.highestComponentId, parsedCid);
                }
                const auto typeIt = component.is_object() ? component.find("type_id") : component.end();
                if (typeIt != component.end() && typeIt->is_string()) {
                    const std::string &typeId = typeIt->get_ref<const std::string &>();
                    if (typeId.rfind(kNativeTypePrefix, 0) == 0) {
                        const std::string_view nativeType = std::string_view(typeId).substr(kNativeTypePrefix.size());
                        if (vecPtr)
                            vecPtr->emplace_back(nativeType);
                        if (!subtreeHasCandidate &&
                            (nativeType == "MeshRenderer" || nativeType == "SkinnedMeshRenderer")) {
                            const auto dataIt = component.find("data");
                            if (dataIt != component.end() && dataIt->is_object()) {
                                const auto checkPath = [&](const char *key) {
                                    const auto it = dataIt->find(key);
                                    if (it == dataIt->end())
                                        return false;
                                    if (it->is_string())
                                        return !it->get_ref<const std::string &>().empty();
                                    return it->is_array() && !it->empty();
                                };
                                if (checkPath("modelNodePath") || checkPath("model_node_path") ||
                                    checkPath("modelSubresourceId"))
                                    subtreeHasCandidate = true;
                            }
                        }
                    } else if (hasValidObjectId && typeId.rfind("python:", 0) == 0) {
                        index.pythonDescriptors.push_back({objectId,
                                                           "snapshot.objects[id=" + std::to_string(objectId) +
                                                               "].components[" + std::to_string(componentIndex) + "]",
                                                           component});
                    }
                }
                ++componentIndex;
            }
        }

        const auto childrenIt = object.find("children");
        if (childrenIt != object.end() && childrenIt->is_array()) {
            for (const auto &child : *childrenIt) {
                if (self(self, child))
                    subtreeHasCandidate = true;
            }
        }
        return subtreeHasCandidate;
    };

    for (size_t i = 0; i < objectsIt->size(); ++i) {
        if (visit(visit, (*objectsIt)[i])) {
            index.modelCandidateRootIndices.push_back(i);
            index.hasModelReconciliationCandidates = true;
        }
    }
    return index;
}
} // namespace

SceneDocumentReadTicket ScheduleSceneDocumentRead(const std::string &path)
{
    if (path.empty())
        throw std::invalid_argument("scene document path must be non-empty");
    if (!JobSystem::IsAvailable())
        throw std::logic_error("scene document read requires the engine JobSystem");

    auto state = std::make_shared<SceneDocumentReadTicket::State>();
    state->callerThread = CurrentThreadId();
    JobSystem::Get().Schedule([state, path] {
        state->workerThread = CurrentThreadId();
        const char *profileSetting = std::getenv("INFERNUX_PROFILE_STARTUP");
        const bool profile = profileSetting && std::string_view(profileSetting) == "1";
        auto phaseStart = std::chrono::steady_clock::now();
        std::ostringstream phases;
        const auto measure = [&](const char *name) {
            if (!profile)
                return;
            const auto now = std::chrono::steady_clock::now();
            phases << name << '=' << std::chrono::duration<double, std::milli>(now - phaseStart).count() << "ms ";
            phaseStart = now;
        };
        try {
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                state->status.store(SceneDocumentReadTicket::Status::Cancelled, std::memory_order_release);
                return;
            }
            FileInput source(ToFsPath(path));
            std::string serializedMeshes;
            std::string serializedReferences;
            std::filesystem::path projectionPath;
            if (const auto *database = AssetRegistry::Instance().GetAssetDatabase()) {
                const auto metadata = database->GetMetaByPath(path);
                if (metadata) {
                    if (metadata->HasKey("inline_mesh_artifacts"))
                        serializedMeshes = metadata->GetDataAs<std::string>("inline_mesh_artifacts");
                    if (metadata->HasKey("scene_resource_references")) {
                        serializedReferences = metadata->GetDataAs<std::string>("scene_resource_references");
                        if (!source.IsVirtual() && !IsCookedAssetDocument(path))
                            projectionPath = ToFsPath(database->GetProjectRoot()) /
                                             ToFsPath(scene_document_artifact::RelativePath(metadata->GetGuid()));
                    }
                }
            }
            SceneDocumentReadCache cache(path, source, serializedMeshes);
            auto cached = cache.Load();
            measure("cache_lookup");
            AtomicFileState fileState;
            json document;
            std::vector<std::string> meshArtifactKeys;
            if (cached) {
                document = std::move(cached->document);
                fileState = cached->fileState;
                meshArtifactKeys = std::move(cached->meshArtifactKeys);
            } else {
                auto snapshot = ReadTextFileSnapshot(path);
                fileState = snapshot.state;
                measure("source_read");
                std::string bytes;
                if (!projectionPath.empty() && ReadFileText(projectionPath, bytes) &&
                    scene_document_artifact::Matches(bytes, fileState.contentHash)) {
                    document = DecodeAssetDocument(std::string_view(bytes).substr(scene_document_artifact::HeaderSize));
                    measure("imported_projection");
                } else {
                    document = ParseAssetDocument(path, snapshot.content);
                    SceneMeshArtifacts::Apply(document, SceneMeshArtifacts::ParseSerialized(serializedMeshes));
                }
                measure("parse_projection");
                auto meshPlan = SceneMeshArtifacts::InspectForPreload(document);
                meshArtifactKeys = std::move(meshPlan.artifactKeys);
                if (!meshPlan.hasUnpreparedInlineGeometry)
                    cache.Prepare(document, fileState, meshArtifactKeys);
                measure("cache_prepare");
            }
            // Import produced these binary streams before the scene is made
            // visible. Keep the runtime projection compact across the bridge.
            auto meshAssets = SceneMeshArtifacts::PreloadKeys(meshArtifactKeys);
            measure("mesh_preload");
            // These are two explicit file contracts, never a legacy numeric
            // fallback. Editor assets and cooked Player artifacts share the
            // runtime staging/preflight path after this boundary.
            SceneAuthoringIdentity identities;
            if (document.value("identity_format", json{}) == "runtime-v1") {
                document = DecodeSceneRuntimeArtifactForRuntime(std::move(document), identities);
            } else {
                document = DecodeSceneAuthoringDocumentForRuntime(std::move(document), identities);
            }
            measure("identity_decode");
            // A memory entry is published only after structural validation in this process.
            if (!cached)
                ValidateResolvedSceneDocument(document);
            measure("validation");
            auto importedReferences = ReadSceneResourceReferenceIndex(serializedReferences, fileState.contentHash);
            auto rawDirectRefs =
                importedReferences ? std::move(*importedReferences) : CollectDirectSceneResourceReferences(document);
            std::vector<DirectSceneResourceReference> directRefs;
            directRefs.reserve(std::min<size_t>(rawDirectRefs.size(), 128u));
            std::unordered_set<std::string> seenRefKeys;
            seenRefKeys.reserve(directRefs.capacity());
            for (auto &ref : rawDirectRefs) {
                std::string key = ref.guid;
                key.push_back('#');
                key.append(std::to_string(static_cast<uint32_t>(ref.expectedType)));
                if (seenRefKeys.insert(std::move(key)).second)
                    directRefs.push_back(std::move(ref));
            }
            measure("references");
            auto objectIndex = BuildPrebuiltObjectIndex(document);
            measure("references_index");
            if (!state->cancelRequested.load(std::memory_order_acquire))
                cache.Publish();
            measure("cache_publish");
            if (profile)
                INXLOG_DIAGNOSTIC("Scene document read ", path, " cache_hit=", cached.has_value(),
                                  " reference_index_hit=", importedReferences.has_value(), " ", phases.str());
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                state->status.store(SceneDocumentReadTicket::Status::Cancelled, std::memory_order_release);
                return;
            }
            state->document = std::move(document);
            state->identities = std::move(identities);
            state->meshAssets = std::move(meshAssets);
            state->directResourceReferences = std::move(directRefs);
            state->objectIndex = std::move(objectIndex);
            state->fileState = fileState;
            state->cacheHit = cached.has_value();
            state->resourceReferenceIndexHit = importedReferences.has_value();
            state->status.store(SceneDocumentReadTicket::Status::Ready, std::memory_order_release);
        } catch (const std::exception &error) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                state->status.store(SceneDocumentReadTicket::Status::Cancelled, std::memory_order_release);
                return;
            }
            state->error = error.what();
            state->status.store(SceneDocumentReadTicket::Status::Failed, std::memory_order_release);
        }
    });
    return SceneDocumentReadTicket(std::move(state));
}

} // namespace infernux
