#include "SceneDocumentReadTask.h"

#include <core/threading/JobSystem.h>
#include <function/resources/InxMesh/SceneMeshArtifacts.h>
#include <function/scene/ComponentFactory.h>
#include <function/scene/ComponentRecord.h>
#include <function/scene/GameObject.h>
#include <function/scene/SceneAuthoringIdentity.h>
#include <functional>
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
            children[index],
            [&makePath, index]() { return makePath() + ".children[" + std::to_string(index) + "]"; }, objectIds,
            componentIds, componentTypes);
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
                                     std::move(m_state->meshAssets)};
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

SceneDocumentReadTicket ScheduleSceneDocumentRead(const std::string &path)
{
    if (path.empty())
        throw std::invalid_argument("scene document path must be non-empty");
    if (!JobSystem::IsAvailable())
        throw std::logic_error("scene document read requires the engine JobSystem");

    auto state = std::make_shared<SceneDocumentReadTicket::State>();
    state->callerThread = CurrentThreadId();
    const auto meshes = SceneMeshArtifacts::Capture(path);
    JobSystem::Get().Schedule([state, path, meshes] {
        state->workerThread = CurrentThreadId();
        try {
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                state->status.store(SceneDocumentReadTicket::Status::Cancelled, std::memory_order_release);
                return;
            }
            const auto snapshot = ReadTextFileSnapshot(path);
            json document = json::parse(snapshot.content);
            // Import produced these binary streams before the scene is made
            // visible. Keep the runtime projection compact across the bridge.
            SceneMeshArtifacts::Apply(document, meshes);
            auto meshAssets = SceneMeshArtifacts::Preload(document);
            // These are two explicit file contracts, never a legacy numeric
            // fallback. Editor assets and cooked Player artifacts share the
            // runtime staging/preflight path after this boundary.
            SceneAuthoringIdentity identities;
            if (document.value("identity_format", json{}) == "runtime-v1") {
                document = DecodeSceneRuntimeArtifactForRuntime(std::move(document), identities);
            } else {
                document = DecodeSceneAuthoringDocumentForRuntime(std::move(document), identities);
            }
            ValidateResolvedSceneDocument(document);
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                state->status.store(SceneDocumentReadTicket::Status::Cancelled, std::memory_order_release);
                return;
            }
            state->document = std::move(document);
            state->identities = std::move(identities);
            state->meshAssets = std::move(meshAssets);
            state->fileState = snapshot.state;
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
