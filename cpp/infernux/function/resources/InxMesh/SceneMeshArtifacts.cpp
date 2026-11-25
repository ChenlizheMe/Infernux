#include "SceneMeshArtifacts.h"
#include "InxMesh.h"
#include "MeshArtifact.h"

#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetImporter/AssetImporter.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/PrimitiveMeshes.h>
#include <platform/filesystem/FileFingerprint.h>
#include <platform/filesystem/InxPath.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <unordered_set>

namespace infernux
{
namespace
{
thread_local bool snapshotDocument = false;

template <typename Document, typename Visitor> void VisitMeshes(Document &document, const Visitor &visit)
{
    const auto object = [&](const auto &self, auto &node) -> void {
        if (auto components = node.find("components"); components != node.end()) {
            for (auto &component : *components) {
                if (component.value("type_id", std::string{}) != "native:infernux.MeshRenderer")
                    continue;
                auto &data = component.at("data");
                if (data.value("useInlineMesh", false))
                    visit(component, data);
            }
        }
        if (auto children = node.find("children"); children != node.end())
            for (auto &child : *children)
                self(self, child);
    };
    if (auto roots = document.find("objects"); roots != document.end())
        for (auto &root : *roots)
            object(object, root);
    if (auto root = document.find("root_object"); root != document.end())
        object(object, *root);
}

std::string MeshKey(const nlohmann::json &data)
{
    if (const auto artifact = data.find("inlineMeshArtifact"); artifact != data.end())
        return artifact->get<std::string>();
    const auto payload = data.value("inlineMeshBuiltin", false)
                             ? nlohmann::json{{"builtin", data.at("inlineMeshName")}}
                             : nlohmann::json{{"vertices", data.at("inlineVertices")},
                                              {"indices", data.at("inlineIndices")}};
    const auto bytes = payload.dump();
    // Content addressing is cache identity, not a per-frame integrity check.
    std::ostringstream key;
    key << std::hex << std::setfill('0') << std::setw(16) << detail::FileFingerprint::Of(bytes)
        << std::setw(16) << XXH64(bytes.data(), bytes.size(), 1);
    return key.str();
}

std::shared_ptr<InxMesh> BuildMesh(const nlohmann::json &data)
{
    if (const auto artifact = data.find("inlineMeshArtifact"); artifact != data.end())
        return SceneMeshArtifacts::Load(artifact->get<std::string>());
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    if (data.value("inlineMeshBuiltin", false)) {
        const std::vector<Vertex> *sourceVertices;
        const std::vector<uint32_t> *sourceIndices;
        if (!GetBuiltinPrimitiveMeshData(data.at("inlineMeshName"), sourceVertices, sourceIndices))
            throw std::invalid_argument("Unknown built-in scene mesh");
        vertices = *sourceVertices;
        indices = *sourceIndices;
    } else {
        const auto &source = data.at("inlineVertices");
        vertices.reserve(source.size());
        for (const auto &value : source) {
            Vertex vertex{};
            const auto vec3 = [&](const char *name) {
                const auto &v = value.at(name);
                return glm::vec3(v.at(0).template get<float>(), v.at(1).template get<float>(),
                                 v.at(2).template get<float>());
            };
            vertex.pos = vec3("pos");
            vertex.normal = vec3("normal");
            vertex.color = vec3("color");
            const auto &t = value.at("tangent");
            vertex.tangent = glm::vec4(t.at(0).get<float>(), t.at(1).get<float>(), t.at(2).get<float>(),
                                        t.at(3).get<float>());
            const auto &uv = value.at("texCoord");
            vertex.texCoord = glm::vec2(uv.at(0).get<float>(), uv.at(1).get<float>());
            vertices.push_back(vertex);
        }
        indices = data.at("inlineIndices").get<std::vector<uint32_t>>();
    }
    auto mesh = std::make_shared<InxMesh>();
    mesh->SetName("Scene geometry");
    SubMesh submesh;
    submesh.vertexCount = static_cast<uint32_t>(vertices.size());
    submesh.indexCount = static_cast<uint32_t>(indices.size());
    if (!vertices.empty()) {
        submesh.boundsMin = submesh.boundsMax = vertices.front().pos;
        for (const auto &v : vertices) {
            submesh.boundsMin = glm::min(submesh.boundsMin, v.pos);
            submesh.boundsMax = glm::max(submesh.boundsMax, v.pos);
        }
    }
    mesh->SetData(std::move(vertices), std::move(indices), {submesh});
    return mesh;
}
} // namespace

std::string SceneMeshArtifacts::RelativePath(const std::string &key)
{
    return "Library/Artifacts/Mesh/Inline/" + key + ".inxmesh";
}

void SceneMeshArtifacts::Cook(const nlohmann::json &document, ImportArtifact &artifact)
{
    nlohmann::json components = nlohmann::json::object();
    std::unordered_set<std::string> cooked;
    VisitMeshes(document, [&](const auto &component, const auto &data) {
        const auto key = MeshKey(data);
        components[key] = key;
        if (cooked.insert(key).second) {
            const auto mesh = BuildMesh(data);
            artifact.runtimeCpuArtifacts.push_back({ImportArtifact::RuntimeArtifactKind::Primary, ResourceType::Mesh,
                                                    MeshArtifact::Serialize(*mesh, key), key});
        }
    });
    artifact.metadata.AddMetadata("inline_mesh_artifacts", components.dump());
}

SceneMeshArtifacts::ComponentMap SceneMeshArtifacts::Capture(const std::string &sourcePath)
{
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    if (!database)
        return {};
    const auto metadata = database->GetMetaByPath(sourcePath);
    if (!metadata || !metadata->HasKey("inline_mesh_artifacts"))
        return {};
    return nlohmann::json::parse(metadata->GetDataAs<std::string>("inline_mesh_artifacts")).get<ComponentMap>();
}

void SceneMeshArtifacts::Apply(nlohmann::json &document, const ComponentMap &components)
{
    if (components.empty())
        return;
    VisitMeshes(document, [&](const auto &component, auto &data) {
        const auto key = MeshKey(data);
        if (const auto found = components.find(key); found != components.end()) {
            data["inlineMeshArtifact"] = found->second;
            data.erase("inlineVertices");
            data.erase("inlineIndices");
        }
    });
}

std::shared_ptr<InxMesh> SceneMeshArtifacts::Load(const std::string &key)
{
    if (key.size() != 32 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("Invalid scene mesh cache key");
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    const auto path = ToFsPath(database->GetSceneMeshArtifactPath(key));
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<InxMesh>> cache;
    const auto identity = FromFsPath(path);
    std::lock_guard lock(mutex);
    auto &entry = cache[identity];
    if (auto loaded = entry.lock())
        return loaded;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Imported scene mesh is missing: " + identity);
    const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto mesh = MeshArtifact::Deserialize(bytes, key);
    entry = mesh;
    return mesh;
}

std::vector<std::shared_ptr<InxMesh>> SceneMeshArtifacts::Preload(const nlohmann::json &document)
{
    std::vector<std::shared_ptr<InxMesh>> owners;
    std::unordered_set<std::string> loaded;
    VisitMeshes(document, [&](const auto &, const auto &data) {
        if (const auto reference = data.find("inlineMeshArtifact"); reference != data.end()) {
            const auto key = reference->template get<std::string>();
            if (loaded.insert(key).second)
                owners.push_back(Load(key));
        }
    });
    return owners;
}

SceneMeshArtifacts::SnapshotScope::SnapshotScope() : m_previous(snapshotDocument)
{
    snapshotDocument = true;
}
SceneMeshArtifacts::SnapshotScope::~SnapshotScope()
{
    snapshotDocument = m_previous;
}
bool SceneMeshArtifacts::IsSnapshot()
{
    return snapshotDocument;
}
} // namespace infernux
