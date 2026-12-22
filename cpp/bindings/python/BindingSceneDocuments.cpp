#include "BindingSceneInternal.h"
#include "JsonPyBridge.h"
#include "core/threading/JobSystem.h"
#include "function/resources/AssetDatabase/AssetDatabase.h"
#include "function/resources/AssetImporter/AssetImporter.h"
#include "function/resources/AssetRegistry/AssetRegistry.h"
#include "function/resources/InxMesh/InxMesh.h"
#include "function/resources/InxMesh/SceneMeshArtifacts.h"
#include "function/scene/ComponentFactory.h"
#include "function/scene/GameObject.h"
#include "function/scene/Scene.h"
#include "function/scene/SceneAssetSavePreparation.h"
#include "function/scene/SceneDocumentReadTask.h"
#include "function/scene/SceneResourceDependencyPreflight.h"
#include "function/scene/SerializedResourceReferences.h"
#include "function/scene/physics/PhysicsWorld.h"
#include "function/scene/physics/inxphygpu/InxPhyGpuModel.h"
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace py = pybind11;

namespace infernux
{

class ScenePlayModeSnapshot
{
  public:
    explicit ScenePlayModeSnapshot(nlohmann::json document, SceneAuthoringIdentity identities = {},
                                   bool hasExplicitIdentities = false, bool prevalidatedSchema = false,
                                   std::optional<std::vector<std::shared_ptr<InxMesh>>> meshAssets = std::nullopt,
                                   std::optional<std::vector<DirectSceneResourceReference>> directRefs = std::nullopt,
                                   std::optional<ScenePrebuiltObjectIndex> prebuiltIndex = std::nullopt)
        : m_document(std::move(document)), m_identities(std::move(identities)),
          m_hasExplicitIdentities(hasExplicitIdentities), m_prevalidatedSchema(prevalidatedSchema),
          m_meshAssets(meshAssets ? std::move(*meshAssets) : SceneMeshArtifacts::Preload(m_document)),
          m_directResourceReferences(std::move(directRefs))
    {
        if (prebuiltIndex) {
            m_objectIds = std::move(prebuiltIndex->objectIds);
            m_nativeTypesByObject = std::move(prebuiltIndex->nativeTypesByObject);
            m_prebuiltPythonDescriptors = std::move(prebuiltIndex->pythonDescriptors);
            m_modelCandidateRootIndices = std::move(prebuiltIndex->modelCandidateRootIndices);
            m_highestObjectId = prebuiltIndex->highestObjectId;
            m_highestComponentId = prebuiltIndex->highestComponentId;
            m_hasModelCandidates = prebuiltIndex->hasModelReconciliationCandidates;
            m_prebuiltModelCandidatesValid = true;
            m_indexBuilt = true;
        }
    }

    [[nodiscard]] py::object ToPythonDict() const
    {
        if (m_hasExplicitIdentities && !m_document.contains("authoring_identity")) {
            nlohmann::json copy = m_document;
            copy["authoring_identity"] = SerializeSceneAuthoringIdentity(m_identities);
            return JsonToPython(copy);
        }
        return JsonToPython(m_document);
    }

    [[nodiscard]] bool HasModelReconciliationCandidates() const
    {
        if (m_hasModelCandidates)
            return *m_hasModelCandidates;
        const auto hasCandidate = [&](const auto &self, const nlohmann::json &object) -> bool {
            if (!object.is_object())
                return false;
            if (object.contains("model_source"))
                return true;
            const auto componentsIt = object.find("components");
            if (componentsIt != object.end() && componentsIt->is_array()) {
                for (const auto &component : *componentsIt) {
                    const auto typeIt = component.find("type_id");
                    if (typeIt == component.end() || !typeIt->is_string())
                        continue;
                    const std::string &typeId = typeIt->get_ref<const std::string &>();
                    if (typeId != "native:infernux.MeshRenderer" && typeId != "native:infernux.SkinnedMeshRenderer")
                        continue;
                    const auto dataIt = component.find("data");
                    if (dataIt == component.end() || !dataIt->is_object())
                        continue;
                    const auto nodePathIt = dataIt->find("modelNodePath");
                    if (nodePathIt != dataIt->end() && nodePathIt->is_string() &&
                        !nodePathIt->get_ref<const std::string &>().empty())
                        return true;
                    if (nodePathIt != dataIt->end() && nodePathIt->is_array() && !nodePathIt->empty())
                        return true;
                    const auto snakePathIt = dataIt->find("model_node_path");
                    if (snakePathIt != dataIt->end() && snakePathIt->is_string() &&
                        !snakePathIt->get_ref<const std::string &>().empty())
                        return true;
                    if (snakePathIt != dataIt->end() && snakePathIt->is_array() && !snakePathIt->empty())
                        return true;
                    const auto subIdIt = dataIt->find("modelSubresourceId");
                    if (subIdIt != dataIt->end() && subIdIt->is_string() &&
                        !subIdIt->get_ref<const std::string &>().empty())
                        return true;
                }
            }
            const auto childrenIt = object.find("children");
            if (childrenIt != object.end() && childrenIt->is_array()) {
                for (const auto &child : *childrenIt)
                    if (self(self, child))
                        return true;
            }
            return false;
        };

        bool found = false;
        const auto objectsIt = m_document.find("objects");
        if (objectsIt != m_document.end() && objectsIt->is_array()) {
            for (const auto &object : *objectsIt) {
                if (hasCandidate(hasCandidate, object)) {
                    found = true;
                    break;
                }
            }
        }
        m_hasModelCandidates = found;
        return found;
    }

    struct ModelCacheEntry
    {
        bool identityLoaded = false;
        bool hasIdentityMap = false;
        std::vector<std::vector<std::string>> identityPaths;
        std::unordered_map<std::string, uint32_t> identityToIndex;
        bool sourceGraphLoaded = false;
        uint32_t nodeCount = 0;
        std::vector<uint32_t> nodeParentId;
        std::vector<std::unordered_map<std::string, uint32_t>> childrenByParent;
        std::vector<uint32_t> identityExpectedNodeId;
    };

    [[nodiscard]] bool IsModelReconciliationUpToDate(AssetDatabase *assetDatabase) const
    {
        py::gil_scoped_release release;
        return IsModelReconciliationUpToDateNoGil(assetDatabase);
    }

    [[nodiscard]] bool IsModelReconciliationUpToDateNoGil(AssetDatabase *assetDatabase) const
    {
        if (!assetDatabase || !m_document.is_object())
            return false;
        if (!HasModelReconciliationCandidates())
            return true;
        const auto objectsIt = m_document.find("objects");
        if (objectsIt == m_document.end() || !objectsIt->is_array())
            return true;
        std::unordered_map<std::string, ModelCacheEntry> modelCache;
        if (m_prebuiltModelCandidatesValid) {
            return CheckModelReconciliationRootsNoGil(assetDatabase, *objectsIt, m_modelCandidateRootIndices.data(),
                                                      m_modelCandidateRootIndices.size(), true, m_highestObjectId,
                                                      m_highestComponentId, modelCache);
        }
        return CheckModelReconciliationRootsNoGil(assetDatabase, *objectsIt, nullptr, 0, true, 0, 0, modelCache);
    }

    [[nodiscard]] bool
    CheckModelReconciliationRootsNoGil(AssetDatabase *assetDatabase, const nlohmann::json &objectsArray,
                                       const size_t *subsetIndices, size_t subsetCount, bool validateDocumentNextIds,
                                       uint64_t initialHighestObject, uint64_t initialHighestComponent,
                                       std::unordered_map<std::string, ModelCacheEntry> &modelCache) const
    {
        auto &registry = AssetRegistry::Instance();

        const auto parseStringPath = [](const nlohmann::json &arr, std::vector<std::string> &out) -> bool {
            out.clear();
            if (!arr.is_array())
                return false;
            out.reserve(arr.size());
            for (const auto &part : arr) {
                if (!part.is_string())
                    return false;
                out.push_back(part.get_ref<const std::string &>());
            }
            return true;
        };

        const auto serializedNodePathMatches = [](const nlohmann::json &dataObj,
                                                  const std::vector<std::string> &expected) -> bool {
            const auto npIt = dataObj.find("modelNodePath");
            if (npIt == dataObj.end() || npIt->is_null())
                return expected.empty();
            if (!npIt->is_array() || npIt->size() != expected.size())
                return false;
            for (size_t i = 0; i < expected.size(); ++i) {
                const auto &part = (*npIt)[i];
                if (!part.is_string() || part.get_ref<const std::string &>() != expected[i])
                    return false;
            }
            return true;
        };

        const auto readSourceBindingView = [](const nlohmann::json &node, const std::string *&outGuid,
                                              const nlohmann::json *&outPathArr, size_t &outValidPathLen) noexcept {
            outGuid = nullptr;
            outPathArr = nullptr;
            outValidPathLen = 0;
            const auto srcIt = node.find("model_source");
            if (srcIt == node.end() || !srcIt->is_object())
                return;
            const auto guidIt = srcIt->find("guid");
            if (guidIt != srcIt->end() && guidIt->is_string()) {
                const std::string &g = guidIt->get_ref<const std::string &>();
                if (!g.empty())
                    outGuid = &g;
            }
            const auto pathIt = srcIt->find("path");
            if (pathIt != srcIt->end() && pathIt->is_array()) {
                outPathArr = &*pathIt;
                for (const auto &part : *pathIt) {
                    if (part.is_string())
                        ++outValidPathLen;
                    else
                        break;
                }
            }
        };

        const auto resolvePathNodeId = [](const ModelCacheEntry &entry, const nlohmann::json *pathArr,
                                          size_t validLen) -> uint32_t {
            if (!pathArr || validLen == 0)
                return UINT32_MAX;
            uint32_t cur = 0;
            for (size_t i = 0; i < validLen; ++i) {
                const std::string &part = (*pathArr)[i].get_ref<const std::string &>();
                const auto &children = entry.childrenByParent[cur];
                const auto found = children.find(part);
                if (found == children.end())
                    return UINT32_MAX;
                cur = found->second;
            }
            return cur;
        };

        const auto tryGetUint64 = [](const nlohmann::json &val, uint64_t &out) noexcept -> bool {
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

        const auto loadIdentityMap = [&](const std::string &guid, ModelCacheEntry &entry) -> bool {
            if (entry.identityLoaded)
                return true;
            const auto mesh = registry.GetAsset<InxMesh>(guid);
            const auto meta =
                (mesh && mesh->GetImportMetadata()) ? mesh->GetImportMetadata() : assetDatabase->GetMetaByGuid(guid);
            if (!meta || !meta->HasKey("model_meshes")) {
                entry.identityLoaded = true;
                entry.hasIdentityMap = false;
                return true;
            }
            nlohmann::json manifest;
            try {
                manifest = nlohmann::json::parse(meta->GetDataAs<std::string>("model_meshes"));
            } catch (...) {
                return false;
            }
            if (!manifest.is_array())
                return false;
            std::set<std::vector<std::string>> seenPaths;
            entry.identityToIndex.reserve(manifest.size());
            entry.identityPaths.reserve(manifest.size());
            for (const auto &item : manifest) {
                if (!item.is_object())
                    return false;
                const auto idIt = item.find("subresource_id");
                const auto pathIt = item.find("path");
                if (idIt == item.end() || !idIt->is_string() || idIt->get_ref<const std::string &>().empty() ||
                    pathIt == item.end() || !pathIt->is_array() || pathIt->empty())
                    return false;
                std::vector<std::string> currentPath;
                if (!parseStringPath(*pathIt, currentPath))
                    return false;
                for (const auto &part : currentPath)
                    if (part.empty())
                        return false;
                if (!seenPaths.insert(currentPath).second)
                    return false;
                const uint32_t idIdx = static_cast<uint32_t>(entry.identityPaths.size());
                if (!entry.identityToIndex.emplace(idIt->get_ref<const std::string &>(), idIdx).second)
                    return false;
                entry.identityPaths.push_back(std::move(currentPath));
            }
            entry.identityLoaded = true;
            entry.hasIdentityMap = true;
            return true;
        };

        const auto loadSourceGraph = [&](const std::string &guid, ModelCacheEntry &entry) -> bool {
            if (entry.sourceGraphLoaded)
                return true;
            if (!loadIdentityMap(guid, entry) || !entry.hasIdentityMap)
                return false;
            auto mesh = registry.LoadAsset<InxMesh>(guid, ResourceType::Mesh);
            if (!mesh)
                return false;
            const auto meta =
                mesh->GetImportMetadata() ? mesh->GetImportMetadata() : assetDatabase->GetMetaByGuid(guid);
            if (!meta)
                return false;
            const auto &nodes = mesh->GetModelNodes();
            if (nodes.empty())
                return false;
            entry.nodeCount = static_cast<uint32_t>(nodes.size());
            entry.nodeParentId.assign(nodes.size() + 1, 0u);
            entry.childrenByParent.assign(nodes.size() + 1, {});
            for (size_t i = 0; i < nodes.size(); ++i) {
                const auto &raw = nodes[i];
                if (raw.name.empty() || raw.parentIndex < -1 || raw.parentIndex >= static_cast<int32_t>(i))
                    return false;
                const uint32_t parentId = raw.parentIndex >= 0 ? static_cast<uint32_t>(raw.parentIndex + 1) : 0u;
                const uint32_t myId = static_cast<uint32_t>(i + 1);
                if (!entry.childrenByParent[parentId].emplace(raw.name, myId).second)
                    return false;
                entry.nodeParentId[myId] = parentId;
            }
            entry.identityExpectedNodeId.assign(entry.identityPaths.size(), UINT32_MAX);
            for (size_t idx = 0; idx < entry.identityPaths.size(); ++idx) {
                uint32_t cur = 0;
                for (const auto &part : entry.identityPaths[idx]) {
                    const auto &children = entry.childrenByParent[cur];
                    const auto found = children.find(part);
                    if (found == children.end()) {
                        cur = UINT32_MAX;
                        break;
                    }
                    cur = found->second;
                }
                entry.identityExpectedNodeId[idx] = cur;
            }
            entry.sourceGraphLoaded = true;
            return true;
        };

        const auto isModelRenderer = [](const nlohmann::json &comp) -> bool {
            if (!comp.is_object())
                return false;
            const auto typeIt = comp.find("type_id");
            if (typeIt == comp.end() || !typeIt->is_string())
                return false;
            const std::string &typeId = typeIt->get_ref<const std::string &>();
            return typeId == "native:infernux.MeshRenderer" || typeId == "native:infernux.SkinnedMeshRenderer";
        };

        std::vector<std::pair<const nlohmann::json *, const std::string *>> instanceRoots;
        uint64_t highestObject = initialHighestObject;
        uint64_t highestComponent = initialHighestComponent;

        const auto checkInstances = [&](const auto &self, const nlohmann::json &node,
                                        const std::string *ownerGuid) -> bool {
            if (!node.is_object())
                return true;
            uint64_t parsedId = 0;
            if (validateDocumentNextIds) {
                if (const auto idIt = node.find("id"); idIt != node.end() && tryGetUint64(*idIt, parsedId))
                    highestObject = std::max(highestObject, parsedId);
                if (const auto trIt = node.find("transform"); trIt != node.end() && trIt->is_object()) {
                    if (const auto cidIt = trIt->find("component_id");
                        cidIt != trIt->end() && tryGetUint64(*cidIt, parsedId))
                        highestComponent = std::max(highestComponent, parsedId);
                }
            }

            const std::string *sourceGuid = nullptr;
            const nlohmann::json *sourcePathArr = nullptr;
            size_t sourcePathLen = 0;
            readSourceBindingView(node, sourceGuid, sourcePathArr, sourcePathLen);
            if (sourceGuid && sourcePathLen == 0)
                instanceRoots.emplace_back(&node, sourceGuid);

            const auto childrenIt = node.find("children");
            if (childrenIt != node.end() && childrenIt->is_array()) {
                const std::string *childOwner = (sourceGuid && sourcePathLen == 0) ? sourceGuid : ownerGuid;
                for (const auto &child : *childrenIt)
                    if (!self(self, child, childOwner))
                        return false;
            }

            const auto componentsIt = node.find("components");
            if (componentsIt != node.end() && componentsIt->is_array()) {
                for (const auto &component : *componentsIt) {
                    if (!component.is_object())
                        continue;
                    if (validateDocumentNextIds) {
                        if (const auto cidIt = component.find("component_id");
                            cidIt != component.end() && tryGetUint64(*cidIt, parsedId))
                            highestComponent = std::max(highestComponent, parsedId);
                    }
                    if (!isModelRenderer(component))
                        continue;
                    const auto dataIt = component.find("data");
                    if (dataIt == component.end() || !dataIt->is_object())
                        continue;
                    const auto guidIt = dataIt->find("meshAssetGuid");
                    const auto subIt = dataIt->find("modelSubresourceId");
                    if (guidIt == dataIt->end() || !guidIt->is_string() || subIt == dataIt->end() ||
                        !subIt->is_string())
                        continue;
                    const std::string &guid = guidIt->get_ref<const std::string &>();
                    const std::string &identifier = subIt->get_ref<const std::string &>();
                    if (guid.empty() || identifier.empty())
                        continue;
                    auto &entry = modelCache[guid];
                    if (!loadIdentityMap(guid, entry))
                        return false;
                    if (!entry.hasIdentityMap)
                        continue;
                    const auto currentIt = entry.identityToIndex.find(identifier);
                    if (currentIt == entry.identityToIndex.end()) {
                        if (sourcePathLen > 0 && sourceGuid && ownerGuid && guid == *sourceGuid &&
                            *sourceGuid == *ownerGuid)
                            return false;
                        continue;
                    }
                    if (!serializedNodePathMatches(*dataIt, entry.identityPaths[currentIt->second]))
                        return false;
                }
            }
            return true;
        };

        if (subsetIndices) {
            for (size_t i = 0; i < subsetCount; ++i) {
                const size_t idx = subsetIndices[i];
                if (idx < objectsArray.size() && !checkInstances(checkInstances, objectsArray[idx], nullptr))
                    return false;
            }
        } else {
            for (const auto &root : objectsArray)
                if (!checkInstances(checkInstances, root, nullptr))
                    return false;
        }

        if (instanceRoots.empty())
            return true;

        if (validateDocumentNextIds) {
            for (const auto &[key, highest] :
                 {std::pair{"nextObjectId", highestObject}, std::pair{"nextComponentId", highestComponent}}) {
                if (const auto it = m_document.find(key); it != m_document.end()) {
                    uint64_t nextId = 0;
                    if (!tryGetUint64(*it, nextId) || nextId <= highest)
                        return false;
                }
            }
        }

        struct SourceNodeRef
        {
            const nlohmann::json *node = nullptr;
            const nlohmann::json *parent = nullptr;
            const nlohmann::json *pathArr = nullptr;
            size_t validPathLen = 0;
            int32_t parentSourceIdx = -1;
            uint32_t resolvedNodeId = 0;
        };

        std::vector<SourceNodeRef> sourceNodes;
        std::vector<uint32_t> nodeStamp;
        std::vector<const nlohmann::json *> currentByNodeId;
        std::vector<uint32_t> seenIdentityStamp;
        std::unordered_set<std::string_view> extraIdentities;
        uint32_t stamp = 0;

        for (const auto &[root, guidPtr] : instanceRoots) {
            const std::string &guid = *guidPtr;
            auto &entry = modelCache[guid];
            if (!loadSourceGraph(guid, entry))
                return false;

            sourceNodes.clear();
            const auto collectSourceNodes = [&](const auto &self, const nlohmann::json &parent,
                                                int32_t parentIdx) -> void {
                const auto chIt = parent.find("children");
                if (chIt == parent.end() || !chIt->is_array())
                    return;
                for (const auto &child : *chIt) {
                    if (!child.is_object())
                        continue;
                    const std::string *childGuid = nullptr;
                    const nlohmann::json *childPathArr = nullptr;
                    size_t childPathLen = 0;
                    readSourceBindingView(child, childGuid, childPathArr, childPathLen);
                    if (childGuid && childPathLen == 0)
                        continue;
                    int32_t mySourceIdx = -1;
                    if (childGuid && *childGuid == guid) {
                        mySourceIdx = static_cast<int32_t>(sourceNodes.size());
                        sourceNodes.push_back({&child, &parent, childPathArr, childPathLen, parentIdx, 0u});
                    }
                    self(self, child, mySourceIdx);
                }
            };
            collectSourceNodes(collectSourceNodes, *root, -1);

            ++stamp;
            if (stamp == 0) {
                std::fill(nodeStamp.begin(), nodeStamp.end(), 0u);
                std::fill(seenIdentityStamp.begin(), seenIdentityStamp.end(), 0u);
                stamp = 1;
            }
            const size_t neededNodes = static_cast<size_t>(entry.nodeCount) + 1;
            if (nodeStamp.size() < neededNodes) {
                nodeStamp.resize(neededNodes, 0u);
                currentByNodeId.resize(neededNodes, nullptr);
            }
            if (seenIdentityStamp.size() < entry.identityPaths.size())
                seenIdentityStamp.resize(entry.identityPaths.size(), 0u);
            if (!extraIdentities.empty())
                extraIdentities.clear();

            nodeStamp[0] = stamp;
            currentByNodeId[0] = root;
            uint32_t matchedNodes = 0;

            for (auto &item : sourceNodes) {
                const uint32_t nodeId = resolvePathNodeId(entry, item.pathArr, item.validPathLen);
                const nlohmann::json *renderer = nullptr;
                if (const auto compIt = item.node->find("components");
                    compIt != item.node->end() && compIt->is_array()) {
                    for (const auto &comp : *compIt) {
                        if (isModelRenderer(comp)) {
                            renderer = &comp;
                            break;
                        }
                    }
                }
                const std::string *identifierPtr = nullptr;
                const nlohmann::json *rendererData = nullptr;
                if (renderer) {
                    if (const auto dIt = renderer->find("data"); dIt != renderer->end() && dIt->is_object()) {
                        rendererData = &*dIt;
                        if (const auto sIt = dIt->find("modelSubresourceId"); sIt != dIt->end() && sIt->is_string()) {
                            const std::string &s = sIt->get_ref<const std::string &>();
                            if (!s.empty())
                                identifierPtr = &s;
                        }
                    }
                }
                if (identifierPtr) {
                    const auto idIt = entry.identityToIndex.find(*identifierPtr);
                    if (idIt != entry.identityToIndex.end()) {
                        const uint32_t idIdx = idIt->second;
                        if (seenIdentityStamp[idIdx] == stamp)
                            return false;
                        seenIdentityStamp[idIdx] = stamp;
                        if (nodeId == UINT32_MAX || nodeId != entry.identityExpectedNodeId[idIdx])
                            return false;
                        if (!rendererData || !serializedNodePathMatches(*rendererData, entry.identityPaths[idIdx]))
                            return false;
                    } else {
                        if (!extraIdentities.insert(*identifierPtr).second)
                            return false;
                        if (nodeId == UINT32_MAX)
                            return false;
                    }
                } else if (nodeId == UINT32_MAX) {
                    return false;
                }
                if (nodeStamp[nodeId] == stamp)
                    return false;
                nodeStamp[nodeId] = stamp;
                currentByNodeId[nodeId] = item.node;
                item.resolvedNodeId = nodeId;
                ++matchedNodes;
            }

            if (matchedNodes != entry.nodeCount)
                return false;

            for (const auto &item : sourceNodes) {
                const uint32_t expectedParentId = entry.nodeParentId[item.resolvedNodeId];
                const uint32_t oldParentId = item.parentSourceIdx >= 0
                                                 ? sourceNodes[static_cast<size_t>(item.parentSourceIdx)].resolvedNodeId
                                                 : 0u;
                if (oldParentId != expectedParentId)
                    continue;
                if (nodeStamp[expectedParentId] != stamp || item.parent != currentByNodeId[expectedParentId])
                    return false;
            }
        }
        return true;
    }

    [[nodiscard]] py::object FilterUnreconciledModelCandidateRoots(AssetDatabase *assetDatabase) const
    {
        if (!assetDatabase || !m_document.is_object())
            return py::none();
        const auto objectsIt = m_document.find("objects");
        if (objectsIt == m_document.end() || !objectsIt->is_array())
            return py::list();
        if (!HasModelReconciliationCandidates())
            return py::list();

        std::vector<size_t> unreconciled;
        bool validIds = true;
        {
            py::gil_scoped_release release;
            std::vector<size_t> candidateIndices;
            uint64_t highestObject = 0;
            uint64_t highestComponent = 0;
            if (m_prebuiltModelCandidatesValid) {
                candidateIndices = m_modelCandidateRootIndices;
                highestObject = m_highestObjectId;
                highestComponent = m_highestComponentId;
            } else {
                const auto scanIds = [&](const auto &self, const nlohmann::json &object) -> bool {
                    if (!object.is_object())
                        return false;
                    uint64_t parsedId = 0;
                    if (const auto idIt = object.find("id"); idIt != object.end() && TryParseUint64(*idIt, parsedId))
                        highestObject = std::max(highestObject, parsedId);
                    if (const auto trIt = object.find("transform"); trIt != object.end() && trIt->is_object()) {
                        if (const auto cidIt = trIt->find("component_id");
                            cidIt != trIt->end() && TryParseUint64(*cidIt, parsedId))
                            highestComponent = std::max(highestComponent, parsedId);
                    }
                    bool hasCandidate = object.contains("model_source");
                    if (const auto compIt = object.find("components"); compIt != object.end() && compIt->is_array()) {
                        for (const auto &comp : *compIt) {
                            if (!comp.is_object())
                                continue;
                            if (const auto cidIt = comp.find("component_id");
                                cidIt != comp.end() && TryParseUint64(*cidIt, parsedId))
                                highestComponent = std::max(highestComponent, parsedId);
                            if (!hasCandidate) {
                                const auto typeIt = comp.find("type_id");
                                if (typeIt != comp.end() && typeIt->is_string()) {
                                    const std::string &typeId = typeIt->get_ref<const std::string &>();
                                    if (typeId == "native:infernux.MeshRenderer" ||
                                        typeId == "native:infernux.SkinnedMeshRenderer") {
                                        if (const auto dataIt = comp.find("data");
                                            dataIt != comp.end() && dataIt->is_object()) {
                                            for (const char *key :
                                                 {"modelNodePath", "model_node_path", "modelSubresourceId"}) {
                                                const auto it = dataIt->find(key);
                                                if (it != dataIt->end() &&
                                                    ((it->is_string() && !it->get_ref<const std::string &>().empty()) ||
                                                     (it->is_array() && !it->empty()))) {
                                                    hasCandidate = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (const auto chIt = object.find("children"); chIt != object.end() && chIt->is_array()) {
                        for (const auto &ch : *chIt)
                            if (self(self, ch))
                                hasCandidate = true;
                    }
                    return hasCandidate;
                };
                for (size_t i = 0; i < objectsIt->size(); ++i)
                    if (scanIds(scanIds, (*objectsIt)[i]))
                        candidateIndices.push_back(i);
            }
            for (const auto &[key, highest] :
                 {std::pair{"nextObjectId", highestObject}, std::pair{"nextComponentId", highestComponent}}) {
                if (const auto it = m_document.find(key); it != m_document.end()) {
                    uint64_t nextId = 0;
                    if (!TryParseUint64(*it, nextId) || nextId <= highest)
                        validIds = false;
                }
            }
            if (validIds && !candidateIndices.empty()) {
                std::unordered_map<std::string, ModelCacheEntry> modelCache;
                for (const size_t idx : candidateIndices) {
                    if (idx >= objectsIt->size())
                        continue;
                    if (!CheckModelReconciliationRootsNoGil(assetDatabase, *objectsIt, &idx, 1, false, 0, 0,
                                                            modelCache))
                        unreconciled.push_back(idx);
                }
            }
        }
        if (!validIds)
            return py::none();
        return py::cast(unreconciled);
    }

    [[nodiscard]] py::object ExtractModelCandidateDocumentSubset(const std::vector<size_t> &requestedIndices) const
    {
        if (!m_document.is_object())
            return py::none();
        const auto objectsIt = m_document.find("objects");
        if (objectsIt == m_document.end() || !objectsIt->is_array())
            return py::make_tuple(py::list(), py::dict());
        if (requestedIndices.empty())
            return py::make_tuple(py::list(), py::dict());

        uint64_t highestObject = 0;
        uint64_t highestComponent = 0;
        uint64_t nextObjectId = 1;
        uint64_t nextComponentId = 1;
        bool validIds = true;
        {
            py::gil_scoped_release release;
            if (m_prebuiltModelCandidatesValid) {
                highestObject = m_highestObjectId;
                highestComponent = m_highestComponentId;
            } else {
                const auto scanMaxIds = [&](const auto &self, const nlohmann::json &object) -> void {
                    if (!object.is_object())
                        return;
                    uint64_t parsedId = 0;
                    if (const auto idIt = object.find("id"); idIt != object.end() && TryParseUint64(*idIt, parsedId))
                        highestObject = std::max(highestObject, parsedId);
                    if (const auto trIt = object.find("transform"); trIt != object.end() && trIt->is_object()) {
                        if (const auto cidIt = trIt->find("component_id");
                            cidIt != trIt->end() && TryParseUint64(*cidIt, parsedId))
                            highestComponent = std::max(highestComponent, parsedId);
                    }
                    if (const auto compIt = object.find("components"); compIt != object.end() && compIt->is_array()) {
                        for (const auto &comp : *compIt) {
                            if (comp.is_object()) {
                                if (const auto cidIt = comp.find("component_id");
                                    cidIt != comp.end() && TryParseUint64(*cidIt, parsedId))
                                    highestComponent = std::max(highestComponent, parsedId);
                            }
                        }
                    }
                    if (const auto chIt = object.find("children"); chIt != object.end() && chIt->is_array()) {
                        for (const auto &ch : *chIt)
                            self(self, ch);
                    }
                };
                for (const auto &obj : *objectsIt)
                    scanMaxIds(scanMaxIds, obj);
            }
            nextObjectId = highestObject + 1;
            nextComponentId = highestComponent + 1;
            if (const auto it = m_document.find("nextObjectId"); it != m_document.end()) {
                if (!TryParseUint64(*it, nextObjectId) || nextObjectId <= highestObject)
                    validIds = false;
            }
            if (const auto it = m_document.find("nextComponentId"); it != m_document.end()) {
                if (!TryParseUint64(*it, nextComponentId) || nextComponentId <= highestComponent)
                    validIds = false;
            }
            for (const size_t idx : requestedIndices) {
                if (idx >= objectsIt->size())
                    validIds = false;
            }
        }
        if (!validIds)
            return py::none();

        py::dict partialDoc;
        partialDoc["nextObjectId"] = py::int_(nextObjectId);
        partialDoc["nextComponentId"] = py::int_(nextComponentId);
        partialDoc["_initialNextObjectId"] = py::int_(nextObjectId);
        partialDoc["_initialNextComponentId"] = py::int_(nextComponentId);
        if (m_hasExplicitIdentities || m_document.contains("authoring_identity")) {
            py::dict authId;
            authId["objects"] = py::dict();
            authId["components"] = py::dict();
            partialDoc["authoring_identity"] = std::move(authId);
        }
        py::list roots;
        for (const size_t idx : requestedIndices)
            roots.append(JsonToPython((*objectsIt)[idx]));
        partialDoc["objects"] = std::move(roots);
        return py::make_tuple(py::cast(requestedIndices), std::move(partialDoc));
    }

    [[nodiscard]] py::object ExtractModelCandidateDocument() const
    {
        if (!m_document.is_object())
            return py::none();
        const auto objectsIt = m_document.find("objects");
        if (objectsIt == m_document.end() || !objectsIt->is_array())
            return py::make_tuple(py::list(), py::dict());
        if (!HasModelReconciliationCandidates())
            return py::make_tuple(py::list(), py::dict());

        std::vector<size_t> candidateIndices;
        uint64_t highestObject = 0;
        uint64_t highestComponent = 0;
        uint64_t nextObjectId = 1;
        uint64_t nextComponentId = 1;
        bool validIds = true;
        {
            py::gil_scoped_release release;
            const auto scanNode = [&](const auto &self, const nlohmann::json &object) -> bool {
                if (!object.is_object())
                    return false;
                uint64_t parsedId = 0;
                if (const auto idIt = object.find("id"); idIt != object.end() && TryParseUint64(*idIt, parsedId))
                    highestObject = std::max(highestObject, parsedId);
                if (const auto trIt = object.find("transform"); trIt != object.end() && trIt->is_object()) {
                    if (const auto cidIt = trIt->find("component_id");
                        cidIt != trIt->end() && TryParseUint64(*cidIt, parsedId))
                        highestComponent = std::max(highestComponent, parsedId);
                }
                bool hasCandidate = object.contains("model_source");
                if (const auto compIt = object.find("components"); compIt != object.end() && compIt->is_array()) {
                    for (const auto &comp : *compIt) {
                        if (!comp.is_object())
                            continue;
                        if (const auto cidIt = comp.find("component_id");
                            cidIt != comp.end() && TryParseUint64(*cidIt, parsedId))
                            highestComponent = std::max(highestComponent, parsedId);
                        if (hasCandidate)
                            continue;
                        const auto typeIt = comp.find("type_id");
                        if (typeIt == comp.end() || !typeIt->is_string())
                            continue;
                        const std::string &typeId = typeIt->get_ref<const std::string &>();
                        if (typeId != "native:infernux.MeshRenderer" && typeId != "native:infernux.SkinnedMeshRenderer")
                            continue;
                        const auto dataIt = comp.find("data");
                        if (dataIt == comp.end() || !dataIt->is_object())
                            continue;
                        const auto hasField = [&](const char *key) {
                            const auto it = dataIt->find(key);
                            if (it == dataIt->end())
                                return false;
                            if (it->is_string())
                                return !it->get_ref<const std::string &>().empty();
                            return it->is_array() && !it->empty();
                        };
                        if (hasField("modelNodePath") || hasField("model_node_path") || hasField("modelSubresourceId"))
                            hasCandidate = true;
                    }
                }
                if (const auto childrenIt = object.find("children");
                    childrenIt != object.end() && childrenIt->is_array()) {
                    for (const auto &child : *childrenIt) {
                        if (self(self, child))
                            hasCandidate = true;
                    }
                }
                return hasCandidate;
            };

            if (m_prebuiltModelCandidatesValid) {
                candidateIndices = m_modelCandidateRootIndices;
                highestObject = m_highestObjectId;
                highestComponent = m_highestComponentId;
            } else {
                for (size_t i = 0; i < objectsIt->size(); ++i) {
                    if (scanNode(scanNode, (*objectsIt)[i]))
                        candidateIndices.push_back(i);
                }
            }
            nextObjectId = highestObject + 1;
            nextComponentId = highestComponent + 1;
            if (const auto it = m_document.find("nextObjectId"); it != m_document.end()) {
                if (!TryParseUint64(*it, nextObjectId) || nextObjectId <= highestObject)
                    validIds = false;
            }
            if (const auto it = m_document.find("nextComponentId"); it != m_document.end()) {
                if (!TryParseUint64(*it, nextComponentId) || nextComponentId <= highestComponent)
                    validIds = false;
            }
        }
        if (!validIds)
            return py::none();
        if (candidateIndices.empty())
            return py::make_tuple(py::list(), py::dict());

        py::dict partialDoc;
        partialDoc["nextObjectId"] = py::int_(nextObjectId);
        partialDoc["nextComponentId"] = py::int_(nextComponentId);
        partialDoc["_initialNextObjectId"] = py::int_(nextObjectId);
        partialDoc["_initialNextComponentId"] = py::int_(nextComponentId);
        if (m_hasExplicitIdentities || m_document.contains("authoring_identity")) {
            py::dict authId;
            authId["objects"] = py::dict();
            authId["components"] = py::dict();
            partialDoc["authoring_identity"] = std::move(authId);
        }
        py::list roots;
        for (const size_t idx : candidateIndices)
            roots.append(JsonToPython((*objectsIt)[idx]));
        partialDoc["objects"] = std::move(roots);
        return py::make_tuple(py::cast(candidateIndices), std::move(partialDoc));
    }

    [[nodiscard]] std::shared_ptr<ScenePlayModeSnapshot>
    WithReconciledModelCandidates(const std::vector<size_t> &indices, py::dict partialDoc) const
    {
        const nlohmann::json reconciledRoots = PythonToJson(partialDoc["objects"]);
        if (!reconciledRoots.is_array() || reconciledRoots.size() != indices.size())
            throw std::invalid_argument("Reconciled model candidate root count mismatch");
        const uint64_t nextObjectId = partialDoc["nextObjectId"].cast<uint64_t>();
        const uint64_t nextComponentId = partialDoc["nextComponentId"].cast<uint64_t>();
        const uint64_t initialNextObjectId = partialDoc["_initialNextObjectId"].cast<uint64_t>();
        const uint64_t initialNextComponentId = partialDoc["_initialNextComponentId"].cast<uint64_t>();
        nlohmann::json deltaIdentity = partialDoc.contains("authoring_identity")
                                           ? PythonToJson(partialDoc["authoring_identity"])
                                           : nlohmann::json();

        py::gil_scoped_release release;
        nlohmann::json newDocument = m_document;
        auto &objects = newDocument["objects"];
        for (size_t k = 0; k < indices.size(); ++k)
            objects[indices[k]] = reconciledRoots[k];
        if (newDocument.contains("nextObjectId") || nextObjectId != initialNextObjectId)
            newDocument["nextObjectId"] = nextObjectId;
        if (newDocument.contains("nextComponentId") || nextComponentId != initialNextComponentId)
            newDocument["nextComponentId"] = nextComponentId;

        SceneAuthoringIdentity newIdentities = m_identities;
        if (deltaIdentity.is_object()) {
            if (m_hasExplicitIdentities && !newDocument.contains("authoring_identity")) {
                if (const auto objIt = deltaIdentity.find("objects");
                    objIt != deltaIdentity.end() && objIt->is_object()) {
                    for (const auto &[k, v] : objIt->items()) {
                        uint64_t id = std::stoull(k);
                        newIdentities.objects[id] = v.get<std::string>();
                    }
                }
                if (const auto compIt = deltaIdentity.find("components");
                    compIt != deltaIdentity.end() && compIt->is_object()) {
                    for (const auto &[k, v] : compIt->items()) {
                        uint64_t id = std::stoull(k);
                        newIdentities.components[id] = v.get<std::string>();
                    }
                }
            } else if (newDocument.contains("authoring_identity") && newDocument["authoring_identity"].is_object()) {
                auto &dstAuth = newDocument["authoring_identity"];
                for (const char *table : {"objects", "components"}) {
                    if (const auto srcIt = deltaIdentity.find(table);
                        srcIt != deltaIdentity.end() && srcIt->is_object()) {
                        auto &dstTable = dstAuth[table];
                        for (const auto &[k, v] : srcIt->items())
                            dstTable[k] = v;
                    }
                }
            }
        }

        std::vector<std::shared_ptr<InxMesh>> newMeshAssets = m_meshAssets;
        auto extraMeshes = SceneMeshArtifacts::Preload(nlohmann::json{{"objects", reconciledRoots}});
        for (auto &mesh : extraMeshes)
            newMeshAssets.push_back(std::move(mesh));

        return std::make_shared<ScenePlayModeSnapshot>(std::move(newDocument), std::move(newIdentities),
                                                       m_hasExplicitIdentities, m_prevalidatedSchema,
                                                       std::move(newMeshAssets));
    }

    [[nodiscard]] bool HasObjectId(uint64_t objectId) const
    {
        EnsureObjectTypeIndex();
        return m_objectIds.find(objectId) != m_objectIds.end();
    }

    [[nodiscard]] bool HasNativeType(uint64_t objectId, const std::string &typeName) const
    {
        EnsureObjectTypeIndex();
        const auto it = m_nativeTypesByObject.find(objectId);
        if (it == m_nativeTypesByObject.end())
            return false;
        const auto &vec = it->second;
        return std::find(vec.begin(), vec.end(), typeName) != vec.end();
    }

    [[nodiscard]] size_t GetPythonOnlyDescriptorCount() const
    {
        EnsureObjectTypeIndex();
        return m_prebuiltPythonDescriptors.size();
    }

    [[nodiscard]] py::tuple GetPythonOnlyDescriptorAt(size_t index) const
    {
        EnsureObjectTypeIndex();
        if (index >= m_prebuiltPythonDescriptors.size())
            throw py::index_error("Python component descriptor index out of range");
        const auto &entry = m_prebuiltPythonDescriptors[index];
        return py::make_tuple(entry.objectId, entry.documentPath, JsonToPython(entry.component));
    }

    [[nodiscard]] py::list GetPythonOnlyDescriptors() const
    {
        EnsureObjectTypeIndex();
        py::list descriptors;
        for (const auto &entry : m_prebuiltPythonDescriptors)
            descriptors.append(py::make_tuple(entry.objectId, entry.documentPath, JsonToPython(entry.component)));
        return descriptors;
    }

    [[nodiscard]] py::tuple GetPythonComponentRecords() const
    {
        static constexpr std::string_view kNativeTypePrefix = "native:infernux.";
        py::set objectIds;
        py::set nativeTypes;
        py::list descriptors;

        const auto visit = [&](const auto &self, const nlohmann::json &object) -> void {
            if (!object.is_object())
                return;

            const auto idIt = object.find("id");
            uint64_t objectId = 0;
            if (idIt == object.end() || !TryParseUint64(*idIt, objectId))
                return;
            objectIds.add(py::int_(objectId));

            const auto componentsIt = object.find("components");
            // Component references may target objects with no Python script.
            // Keep their native identities while extracting only Python data.
            if (componentsIt != object.end() && componentsIt->is_array()) {
                const auto transformIt = object.find("transform");
                if (transformIt != object.end() && transformIt->is_object()) {
                    const auto typeIt = transformIt->find("type");
                    if (typeIt != transformIt->end() && typeIt->is_string()) {
                        nativeTypes.add(py::make_tuple(objectId, typeIt->get<std::string>()));
                    }
                }

                size_t componentIndex = 0;
                for (const auto &component : *componentsIt) {
                    const auto typeIt = component.find("type_id");
                    if (typeIt != component.end() && typeIt->is_string()) {
                        const std::string &typeId = typeIt->get_ref<const std::string &>();
                        if (typeId.rfind(kNativeTypePrefix, 0) == 0) {
                            nativeTypes.add(py::make_tuple(objectId, typeId.substr(kNativeTypePrefix.size())));
                        } else if (typeId.rfind("python:", 0) == 0) {
                            descriptors.append(py::make_tuple(objectId,
                                                              "snapshot.objects[id=" + std::to_string(objectId) +
                                                                  "].components[" + std::to_string(componentIndex) +
                                                                  "]",
                                                              JsonToPython(component)));
                        }
                    }
                    ++componentIndex;
                }
            }

            const auto childrenIt = object.find("children");
            if (childrenIt != object.end() && childrenIt->is_array()) {
                for (const auto &child : *childrenIt)
                    self(self, child);
            }
        };

        const auto objectsIt = m_document.find("objects");
        if (objectsIt != m_document.end() && objectsIt->is_array()) {
            for (const auto &object : *objectsIt)
                visit(visit, object);
        }
        return py::make_tuple(std::move(objectIds), std::move(nativeTypes), std::move(descriptors));
    }

    [[nodiscard]] std::pair<uint32_t, std::shared_ptr<rhi::PreparedComputeBatch>> PreparePhysicsCorePrograms() const
    {
        if (m_document.value("physics_backend", std::string("cpu")) != "gpu")
            return {0, {}};
        bool hasCollider = false;
        bool hasDynamicBody = false;
        bool hasArticulation = false;
        bool sceneDynamics = false;
        bool triangleMeshes = false;
        uint64_t dynamicBodies = 0;
        const auto inspect = [&](const auto &self, const nlohmann::json &objects) -> void {
            for (const auto &object : objects) {
                if (!object.at("active").get<bool>())
                    continue;
                for (const auto &component : object.at("components")) {
                    if (!component.at("enabled").get<bool>())
                        continue;
                    const auto &type = component.at("type_id").get_ref<const std::string &>();
                    constexpr std::string_view prefix = "native:infernux.";
                    if (type.compare(0, prefix.size(), prefix) == 0) {
                        const auto &types =
                            ComponentFactory::GetTypeConstraints(type.substr(prefix.size())).satisfiedTypes;
                        if (std::find(types.begin(), types.end(), "Collider") != types.end())
                            hasCollider = true;
                        if (type == "native:infernux.HeightfieldCollider" ||
                            (type == "native:infernux.MeshCollider" && !component.at("data").value("convex", false)))
                            triangleMeshes = true;
                        if (std::find(types.begin(), types.end(), "PhysicsBody") != types.end()) {
                            // Articulated/generalized-coordinate recipes need the cooked model.
                            if (type != "native:infernux.Rigidbody") {
                                hasArticulation = true;
                                continue;
                            }
                            const auto &data = component.at("data");
                            const bool objectDynamic = !data.at("is_kinematic").get<bool>();
                            hasDynamicBody |= objectDynamic;
                            dynamicBodies += objectDynamic;
                            physics::inxphygpu::ModelRigidMotion motion;
                            motion.linearDamping = data.at("drag").get<float>();
                            motion.angularDamping = data.at("angular_drag").get<float>();
                            motion.maxLinearVelocity = data.at("max_linear_velocity").get<float>();
                            motion.maxAngularVelocity = data.at("max_angular_velocity").get<float>();
                            sceneDynamics |=
                                motion.HasSettings() || ((data.at("constraints").get<uint32_t>() >> 1) & 63u) != 0;
                        }
                    }
                }
                self(self, object.at("children"));
            }
        };
        inspect(inspect, m_document.at("objects"));
        // Build only fuses the undamped variant for at most 512 velocity DOFs.
        // Collider-backed free rigid bodies have six each; damping removes that limit.
        const bool independentDynamics =
            hasDynamicBody && !hasArticulation && (sceneDynamics || dynamicBodies <= 512u / 6u);
        return hasCollider
                   ? PhysicsWorld::Instance().PrepareCoreScenePrograms(
                         independentDynamics, sceneDynamics, (hasDynamicBody || hasArticulation) && triangleMeshes)
                   : std::pair<uint32_t, std::shared_ptr<rhi::PreparedComputeBatch>>{0, {}};
    }

    void PreflightResourceDependencies() const
    {
        (void)ValidateDirectSceneResourceReferences(EnsureDirectResourceReferences());
    }

    [[nodiscard]] std::vector<std::pair<std::string, std::string>> ResourceDependencies() const
    {
        return ValidateDirectSceneResourceReferences(EnsureDirectResourceReferences());
    }

    [[nodiscard]] std::shared_ptr<SceneCommitToken> CommitRetainingWorld(Scene &scene, bool newInstanceIds) const
    {
        return scene.CommitDocumentRetainingCurrentWorld(
            m_document, newInstanceIds, m_hasExplicitIdentities ? &m_identities : nullptr, m_prevalidatedSchema);
    }

    void PrebuildObjectTypeIndex() const
    {
        EnsureObjectTypeIndex();
    }

  private:
    const std::vector<DirectSceneResourceReference> &EnsureDirectResourceReferences() const
    {
        if (!m_directResourceReferences)
            m_directResourceReferences = CollectDirectSceneResourceReferences(m_document);
        return *m_directResourceReferences;
    }

    static bool TryParseUint64(const nlohmann::json &val, uint64_t &out) noexcept
    {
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
    }

    void EnsureObjectTypeIndex() const
    {
        if (m_indexBuilt)
            return;
        py::gil_scoped_release release;
        static constexpr std::string_view kNativeTypePrefix = "native:infernux.";
        const auto visit = [&](const auto &self, const nlohmann::json &object) -> void {
            if (!object.is_object())
                return;
            const auto idIt = object.find("id");
            uint64_t objectId = 0;
            if (idIt == object.end() || !TryParseUint64(*idIt, objectId))
                return;
            m_objectIds.insert(objectId);

            const auto componentsIt = object.find("components");
            if (componentsIt != object.end() && componentsIt->is_array()) {
                auto &vec = m_nativeTypesByObject[objectId];
                const auto transformIt = object.find("transform");
                if (transformIt != object.end() && transformIt->is_object()) {
                    const auto typeIt = transformIt->find("type");
                    if (typeIt != transformIt->end() && typeIt->is_string())
                        vec.push_back(typeIt->get_ref<const std::string &>());
                }
                size_t componentIndex = 0;
                for (const auto &component : *componentsIt) {
                    const auto typeIt = component.find("type_id");
                    if (typeIt != component.end() && typeIt->is_string()) {
                        const std::string &typeId = typeIt->get_ref<const std::string &>();
                        if (typeId.rfind(kNativeTypePrefix, 0) == 0) {
                            vec.push_back(typeId.substr(kNativeTypePrefix.size()));
                        } else if (typeId.rfind("python:", 0) == 0) {
                            m_prebuiltPythonDescriptors.push_back({objectId,
                                                                   "snapshot.objects[id=" + std::to_string(objectId) +
                                                                       "].components[" +
                                                                       std::to_string(componentIndex) + "]",
                                                                   component});
                        }
                    }
                    ++componentIndex;
                }
            }

            const auto childrenIt = object.find("children");
            if (childrenIt != object.end() && childrenIt->is_array()) {
                for (const auto &child : *childrenIt)
                    self(self, child);
            }
        };

        const auto objectsIt = m_document.find("objects");
        if (objectsIt != m_document.end() && objectsIt->is_array()) {
            m_objectIds.reserve(objectsIt->size());
            m_nativeTypesByObject.reserve(objectsIt->size());
            for (const auto &object : *objectsIt)
                visit(visit, object);
        }
        m_indexBuilt = true;
    }

    nlohmann::json m_document;
    SceneAuthoringIdentity m_identities;
    bool m_hasExplicitIdentities = false;
    bool m_prevalidatedSchema = false;
    std::vector<std::shared_ptr<InxMesh>> m_meshAssets;
    mutable std::optional<std::vector<DirectSceneResourceReference>> m_directResourceReferences;
    mutable bool m_indexBuilt = false;
    mutable bool m_prebuiltModelCandidatesValid = false;
    mutable std::unordered_set<uint64_t> m_objectIds;
    mutable std::unordered_map<uint64_t, std::vector<std::string>> m_nativeTypesByObject;
    mutable std::vector<PrebuiltPythonComponentDescriptor> m_prebuiltPythonDescriptors;
    mutable std::vector<size_t> m_modelCandidateRootIndices;
    mutable uint64_t m_highestObjectId = 0;
    mutable uint64_t m_highestComponentId = 0;
    mutable std::optional<bool> m_hasModelCandidates;
};

namespace scene_binding
{

void BindSceneDocumentTypes(py::module_ &m)
{
    py::class_<Scene::PendingPyComponent>(m, "PendingPyComponent")
        .def_readonly("game_object_id", &Scene::PendingPyComponent::gameObjectId)
        .def_readonly("type_name", &Scene::PendingPyComponent::typeName)
        .def_readonly("script_guid", &Scene::PendingPyComponent::scriptGuid)
        .def_readonly("type_guid", &Scene::PendingPyComponent::typeGuid)
        .def_property_readonly(
            "fields_document",
            [](const Scene::PendingPyComponent &pending) { return JsonToPython(pending.fieldsDocument); })
        .def_readonly("enabled", &Scene::PendingPyComponent::enabled)
        .def_readonly("execution_order", &Scene::PendingPyComponent::executionOrder)
        .def_readonly("component_index", &Scene::PendingPyComponent::componentIndex);

    py::class_<SceneDocumentReadTicket>(m, "_SceneDocumentReadTicket")
        .def_property_readonly("is_complete", &SceneDocumentReadTicket::IsComplete)
        .def_property_readonly("is_ready", &SceneDocumentReadTicket::IsReady)
        .def_property_readonly("status", &SceneDocumentReadTicket::GetStatusName)
        .def_property_readonly("ran_on_worker", &SceneDocumentReadTicket::RanOnWorker)
        .def_property_readonly("cache_hit", &SceneDocumentReadTicket::WasCacheHit)
        .def_property_readonly("resource_reference_index_hit", &SceneDocumentReadTicket::UsedResourceReferenceIndex)
        .def_property_readonly("error", &SceneDocumentReadTicket::GetError)
        .def_property_readonly("file_state", &SceneDocumentReadTicket::GetFileState)
        .def("cancel", &SceneDocumentReadTicket::Cancel)
        .def(
            "_take_document", [](SceneDocumentReadTicket &ticket) { return JsonToPython(ticket.TakeDocument()); },
            "Consume and return the validated scene document")
        .def(
            "_take_snapshot",
            [](SceneDocumentReadTicket &ticket) {
                py::gil_scoped_release release;
                auto payload = ticket.TakePayload();
                return std::make_shared<ScenePlayModeSnapshot>(
                    std::move(payload.document), std::move(payload.identities), /*hasExplicitIdentities=*/true,
                    /*prevalidatedSchema=*/true,
                    std::optional<std::vector<std::shared_ptr<InxMesh>>>{std::move(payload.meshAssets)},
                    std::move(payload.directResourceReferences), std::move(payload.objectIndex));
            },
            "Consume and return an opaque native scene snapshot without crossing the Python JSON bridge");
    m.def("_schedule_scene_document_read", &ScheduleSceneDocumentRead, py::arg("path"),
          "Schedule scene file IO and structural validation on the native JobSystem");
    m.def(
        "_resolve_imported_scene_meshes",
        [](const std::string &path, py::handle document) {
            auto projection = PythonToJson(document);
            SceneMeshArtifacts::Apply(projection, SceneMeshArtifacts::Capture(path));
            return JsonToPython(projection);
        },
        py::arg("path"), py::arg("document"));
    m.def(
        "_cook_scene_mesh_artifacts",
        [](py::handle document) {
            auto projection = PythonToJson(document);
            ImportArtifact artifact{InxResourceMeta{}};
            {
                py::gil_scoped_release release;
                SceneMeshArtifacts::CookAndApply(projection, artifact);
            }
            py::dict products;
            for (const auto &mesh : artifact.runtimeCpuArtifacts)
                products[py::str(SceneMeshArtifacts::RelativePath(mesh.guid))] = py::bytes(mesh.bytes);
            return py::make_tuple(JsonToPython(projection), std::move(products));
        },
        py::arg("document"), "Cook resolved scene/prefab geometry with the same importer used by Library");
    m.def(
        "_validate_resolved_scene_document",
        [](py::handle document) { ValidateResolvedSceneDocument(PythonToJson(document)); }, py::arg("document"),
        "Validate a resolved Scene before publishing its cooked artifact");
    m.def(
        "_cook_scene_document_artifact",
        [](const py::bytes &value) {
            const std::string source = value;
            CookedSceneDocumentArtifact cooked;
            {
                py::gil_scoped_release release;
                cooked = PrepareCookedSceneDocumentArtifact(source);
            }
            return py::make_tuple(py::bytes(cooked.bytes), std::move(cooked.resourceReferences));
        },
        py::arg("source"), "Compact resolved runtime scene JSON and index its exact serialized resource references");
    m.def(
        "_encode_scene_authoring_document",
        [](py::handle document) {
            const auto snapshot = PythonToJson(document);
            const auto identities = DeserializeSceneAuthoringIdentity(snapshot.at("authoring_identity"));
            return JsonToPython(EncodeSceneAuthoringDocument(snapshot, identities));
        },
        py::arg("document"), "Encode a runtime snapshot as a GUID authoring asset");
    m.def(
        "_decode_scene_authoring_document",
        [](py::handle document) {
            SceneAuthoringIdentity identities;
            return JsonToPython(DecodeSceneAuthoringDocument(PythonToJson(document), identities));
        },
        py::arg("document"), "Decode a GUID authoring asset to a runtime snapshot");
    m.def(
        "_pump_inline_jobs",
        [](uint32_t maxJobs) {
            if (!JobSystem::IsAvailable() || !JobSystem::Get().IsInline())
                return 0u;
            return JobSystem::Get().RunPendingJobs(maxJobs);
        },
        py::arg("max_jobs") = 64, "Run queued native jobs only when the JobSystem uses its owner-thread executor");
    m.def(
        "_preflight_scene_resource_dependencies",
        [](py::handle document) { PreflightSceneResourceDependencies(PythonToJson(document)); }, py::arg("document"),
        "Validate native Scene resource GUIDs and embedded resource documents on the owner thread");
    m.def(
        "_collect_scene_resource_dependencies",
        [](py::handle document) { return CollectSceneResourceDependencies(PythonToJson(document)); },
        py::arg("document"), "Return the typed transitive resource dependencies of a Scene document");

    // Scene binding
    py::class_<SceneCommitToken, std::shared_ptr<SceneCommitToken>>(m, "_SceneCommitToken")
        .def_property_readonly("is_active", [](const SceneCommitToken &token) { return token.IsActive(); })
        .def_property_readonly("object_id_remap", &SceneCommitToken::GetObjectIdRemap)
        .def_property_readonly("component_id_remap", &SceneCommitToken::GetComponentIdRemap)
        .def("rollback", &SceneCommitToken::Rollback)
        .def("try_prepare_physics", &SceneCommitToken::TryPreparePhysics)
        .def("finalize", &SceneCommitToken::Finalize);

    py::class_<ScenePlayModeSnapshot, std::shared_ptr<ScenePlayModeSnapshot>>(m, "_ScenePlayModeSnapshot")
        .def("_python_component_records", &ScenePlayModeSnapshot::GetPythonComponentRecords)
        .def("_python_only_descriptors", &ScenePlayModeSnapshot::GetPythonOnlyDescriptors)
        .def("_python_only_descriptor_count", &ScenePlayModeSnapshot::GetPythonOnlyDescriptorCount)
        .def("_python_only_descriptor_at", &ScenePlayModeSnapshot::GetPythonOnlyDescriptorAt)
        .def("_has_object_id", &ScenePlayModeSnapshot::HasObjectId)
        .def("_has_native_type", &ScenePlayModeSnapshot::HasNativeType)
        .def("_preflight_resource_dependencies", &ScenePlayModeSnapshot::PreflightResourceDependencies)
        .def("_resource_dependencies", &ScenePlayModeSnapshot::ResourceDependencies)
        .def("_prepare_physics_core_programs", &ScenePlayModeSnapshot::PreparePhysicsCorePrograms)
        .def("_to_dict", &ScenePlayModeSnapshot::ToPythonDict)
        .def("_has_model_reconciliation_candidates", &ScenePlayModeSnapshot::HasModelReconciliationCandidates)
        .def("_is_model_reconciliation_up_to_date", &ScenePlayModeSnapshot::IsModelReconciliationUpToDate)
        .def("_unreconciled_model_candidate_root_indices",
             &ScenePlayModeSnapshot::FilterUnreconciledModelCandidateRoots)
        .def("_extract_model_candidate_document", &ScenePlayModeSnapshot::ExtractModelCandidateDocument)
        .def("_extract_model_candidate_document_subset", &ScenePlayModeSnapshot::ExtractModelCandidateDocumentSubset)
        .def("_with_reconciled_model_candidates", &ScenePlayModeSnapshot::WithReconciledModelCandidates);
}

void BindSceneDocuments(NativeClass<Scene> &cls)
{
    cls.def("serialize", &Scene::Serialize, "Serialize scene to JSON string")
        .def("serialize_asset", &Scene::SerializeAuthoring, "Serialize a GUID Scene authoring file")
        .def(
            "serialize_asset_document",
            [](const Scene &scene) { return JsonToPython(scene.SerializeAuthoringDocument()); },
            "Serialize a GUID Scene authoring document without runtime allocation state")
        .def(
            "serialize_document", [](const Scene &scene) { return JsonToPython(scene.SerializeDocument(true)); },
            "Serialize scene to a Python document")
        .def(
            "_capture_play_mode_snapshot",
            [](const Scene &scene) {
                const SceneMeshArtifacts::SnapshotScope geometry;
                return std::make_shared<ScenePlayModeSnapshot>(
                    scene.SerializeDocument(/*includeAuthoringIdentity=*/false), scene.GetAuthoringIdentity(),
                    /*hasExplicitIdentities=*/true, /*prevalidatedSchema=*/true);
            },
            "Capture an opaque native scene document for Play Mode and history restoration")
        .def(
            "_commit_document",
            [](Scene &scene, const PythonDocument &document) { return scene.DeserializeDocument(document.value); },
            py::arg("document"), "Internal native staging commit; Python callers must preflight first")
        .def(
            "_commit_document_retaining_world",
            [](Scene &scene, const PythonDocument &document) {
                return scene.CommitDocumentRetainingCurrentWorld(document.value);
            },
            py::arg("document"), "Commit a candidate and retain the previous native world until finalized")
        .def(
            "_commit_play_mode_snapshot_retaining_world",
            [](Scene &scene, const std::shared_ptr<ScenePlayModeSnapshot> &snapshot, bool newInstanceIds) {
                if (!snapshot)
                    return std::shared_ptr<SceneCommitToken>{};
                return snapshot->CommitRetainingWorld(scene, newInstanceIds);
            },
            py::arg("snapshot"), py::arg("new_instance_ids") = false,
            "Commit an opaque Play Mode snapshot without crossing the Python JSON bridge")
        .def("save_to_file", &Scene::SaveToFile, py::arg("path"), "Save scene to a JSON file")
        .def("_prepare_asset_references_for_save", &PrepareSceneAssetReferencesForSave)
        .def("has_pending_py_components", &Scene::HasPendingPyComponents,
             "Check if there are pending Python components to restore")
        .def("get_pending_py_components", &Scene::GetPendingPyComponents,
             "Get a read-only snapshot of pending Python component descriptors")
        .def("take_pending_py_components", &Scene::TakePendingPyComponents,
             "Get and clear pending Python components for restoration");
}

} // namespace scene_binding

} // namespace infernux
