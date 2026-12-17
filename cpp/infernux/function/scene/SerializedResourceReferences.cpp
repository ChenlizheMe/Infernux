#include "SerializedResourceReferences.h"

#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMaterial/MaterialDocumentValidation.h>
#include <function/scene/ComponentRecord.h>
#include <function/scene/SceneEnvironment.h>
#include <optional>
#include <platform/filesystem/FileFingerprint.h>
#include <stdexcept>
#include <unordered_map>

namespace infernux
{
namespace
{
bool IsBuiltinTexture(const std::string &guid)
{
    return guid == "white" || guid == "black" || guid == "normal";
}

std::optional<ResourceType> ResourceTypeFromName(const std::string &name)
{
    static const std::unordered_map<std::string, ResourceType> types = {
        {"Shader", ResourceType::Shader},
        {"Texture", ResourceType::Texture},
        {"Mesh", ResourceType::Mesh},
        {"Material", ResourceType::Material},
        {"Script", ResourceType::Script},
        {"Audio", ResourceType::Audio},
        {"PhysicMaterial", ResourceType::PhysicMaterial},
        {"RenderEffect", ResourceType::RenderEffect},
        {"ParticleGraph", ResourceType::ParticleGraph},
        {"DataAsset", ResourceType::DataAsset},
        {"RenderTexture", ResourceType::RenderTexture},
    };
    const auto found = types.find(name);
    return found == types.end() ? std::nullopt : std::optional<ResourceType>(found->second);
}

class DirectResourceReferences
{
  public:
    explicit DirectResourceReferences(const SerializedAssetVisitor &visit) : m_visit(visit)
    {
        m_segments.reserve(32);
    }

    void Scene(const nlohmann::json &document)
    {
        const auto &objects = document.at("objects");
        m_root = "Scene";
        m_segments.clear();
        PushKey("objects");
        for (size_t index = 0; index < objects.size(); ++index) {
            PushIndex(index);
            ValidateObject(objects[index], false);
            PopSegment();
        }
        PopSegment();

        CollectSerializedAssetRefs(document);
        if (const auto environment = document.find("environment");
            environment != document.end() && environment->is_object()) {
            const auto skybox = environment->find(SceneEnvironmentSettings::SkyboxMaterialGuidKey);
            if (skybox != environment->end() && skybox->is_string() && !skybox->get_ref<const std::string &>().empty())
                m_visit(skybox->get_ref<const std::string &>(), ResourceType::Material,
                        std::string("Scene.environment.") + SceneEnvironmentSettings::SkyboxMaterialGuidKey);
        }
    }

    void Prefab(const nlohmann::json &document)
    {
        m_root = "Prefab.root_object";
        m_segments.clear();
        ValidateObject(document.at("root_object"), true);
        if (const auto variant = document.find("variant"); variant != document.end())
            m_visit(variant->at("guid").get<std::string>(), ResourceType::DefaultText, "Prefab.variant.guid");
    }

  private:
    struct PathSegment
    {
        const char *literal = nullptr;
        const std::string *dynamicKey = nullptr;
        size_t index = 0;
        bool isIndex = false;
    };

    void PushKey(const char *key)
    {
        m_segments.push_back({key, nullptr, 0, false});
    }

    void PushDynamicKey(const std::string &key)
    {
        m_segments.push_back({nullptr, &key, 0, false});
    }

    void PushIndex(size_t index)
    {
        m_segments.push_back({nullptr, nullptr, index, true});
    }

    void PopSegment()
    {
        m_segments.pop_back();
    }

    [[nodiscard]] std::string FormatPath(const char *suffix = nullptr) const
    {
        std::string result(m_root);
        result.reserve(64);
        for (const auto &seg : m_segments) {
            if (seg.isIndex) {
                result.push_back('[');
                result += std::to_string(seg.index);
                result.push_back(']');
            } else {
                result.push_back('.');
                if (seg.literal)
                    result += seg.literal;
                else if (seg.dynamicKey)
                    result += *seg.dynamicKey;
            }
        }
        if (suffix)
            result += suffix;
        return result;
    }

    void RequireAsset(const std::string &guid, ResourceType type, const char *suffix = nullptr)
    {
        m_visit(guid, type, FormatPath(suffix));
    }

    void CollectSerializedAssetRefs(const nlohmann::json &value)
    {
        if (value.is_array()) {
            for (size_t index = 0; index < value.size(); ++index) {
                const auto &element = value[index];
                if (!element.is_object() && !element.is_array())
                    continue;
                PushIndex(index);
                CollectSerializedAssetRefs(element);
                PopSegment();
            }
            return;
        }
        if (!value.is_object())
            return;

        const auto marker = value.find("$type");
        if (marker != value.end() && marker->is_string() && marker->get_ref<const std::string &>() == "asset_ref") {
            const auto typeName = value.find("asset_type");
            const auto guid = value.find("guid");
            if (typeName != value.end() && typeName->is_string() && guid != value.end() && guid->is_string() &&
                !guid->get_ref<const std::string &>().empty()) {
                if (const auto type = ResourceTypeFromName(typeName->get_ref<const std::string &>()); type.has_value())
                    RequireAsset(guid->get_ref<const std::string &>(), *type, ".guid");
            }
        }
        for (const auto &[name, child] : value.items()) {
            if (!child.is_object() && !child.is_array())
                continue;
            PushDynamicKey(name);
            CollectSerializedAssetRefs(child);
            PopSegment();
        }
    }

    void ValidateEmbeddedMaterial(const nlohmann::json &document)
    {
        const std::string path = FormatPath();
        material_document_validation::ValidateMaterialDocument(document, path);
        if (document.contains("properties") && document["properties"].is_object()) {
            for (const auto &[name, property] : document["properties"].items()) {
                if (!property.is_object() || !property.contains("type") || !property["type"].is_number_integer())
                    continue;
                if (property["type"].get<int>() != static_cast<int>(MaterialPropertyType::Texture2D))
                    continue;
                if (!property.contains("guid") || !property["guid"].is_string())
                    throw std::invalid_argument(path + ".properties." + name + ".guid must be a string");
                const std::string &guid = property["guid"].get_ref<const std::string &>();
                if (!guid.empty() && !IsBuiltinTexture(guid))
                    m_visit(guid, ResourceType::Texture, path + ".properties." + name + ".guid");
            }
        }
    }

    static bool ValidateNativeComponentRecordFast(const nlohmann::json &component, std::string_view &outNativeType,
                                                  const nlohmann::json *&outData)
    {
        constexpr std::string_view kNativePrefix = "native:infernux.";
        constexpr std::string_view kPythonPrefix = "python:";
        if (!component.is_object())
            return false;
        const auto cid = component.find("component_id");
        const auto tid = component.find("type_id");
        const auto en = component.find("enabled");
        const auto ord = component.find("execution_order");
        const auto dat = component.find("data");
        if (cid == component.end() || !cid->is_number_unsigned() || cid->get<uint64_t>() == 0 ||
            tid == component.end() || !tid->is_string() || en == component.end() || !en->is_boolean() ||
            ord == component.end() || !ord->is_number_integer() || dat == component.end() || !dat->is_object()) {
            return false;
        }
        size_t expectedCount = 5;
        if (const auto psid = component.find("prefab_source_id"); psid != component.end()) {
            if (!psid->is_number_unsigned() || psid->get<uint64_t>() == 0)
                return false;
            ++expectedCount;
            if (const auto pguid = component.find("prefab_source_guid"); pguid != component.end()) {
                if (!pguid->is_string() || pguid->get_ref<const std::string &>().empty())
                    return false;
                ++expectedCount;
            }
        } else if (component.contains("prefab_source_guid")) {
            return false;
        }
        if (component.size() != expectedCount)
            return false;
        const std::string_view typeId = tid->get_ref<const std::string &>();
        if (typeId.substr(0, kPythonPrefix.size()) == kPythonPrefix) {
            size_t colons = 0;
            size_t prev = kPythonPrefix.size();
            for (size_t i = prev; i < typeId.size(); ++i) {
                if (typeId[i] == ':') {
                    if (i == prev)
                        return false;
                    ++colons;
                    prev = i + 1;
                }
            }
            if (colons != 3 || prev >= typeId.size() || dat->contains("__type_name__") ||
                dat->contains("__component_id__"))
                return false;
            outNativeType = {};
            outData = &*dat;
            return true;
        }
        if (typeId.substr(0, kNativePrefix.size()) != kNativePrefix || typeId.size() <= kNativePrefix.size())
            return false;
        if (dat->contains("type") || dat->contains("component_id") || dat->contains("prefab_source_id") ||
            dat->contains("prefab_source_guid") || dat->contains("enabled") || dat->contains("execution_order"))
            return false;
        outNativeType = typeId.substr(kNativePrefix.size());
        outData = &*dat;
        return true;
    }

    void ValidateComponent(const nlohmann::json &component)
    {
        std::string_view type;
        const nlohmann::json *dataPtr = nullptr;
        nlohmann::json fallbackData;
        std::string fallbackType;
        if (!ValidateNativeComponentRecordFast(component, type, dataPtr)) {
            const DecodedComponentRecord record = DecodeComponentRecord(component);
            if (record.kind == ComponentRecordKind::Python)
                return;
            fallbackType = record.nativeTypeName;
            fallbackData = BuildNativeComponentDocument(record);
            type = fallbackType;
            dataPtr = &fallbackData;
        } else if (type.empty()) {
            return;
        }
        const nlohmann::json &data = *dataPtr;
        if (type == "SkeletonInstance") {
            const std::string &guid = data.at("source_model_guid").get_ref<const std::string &>();
            if (!guid.empty())
                RequireAsset(guid, ResourceType::Mesh, ".source_model_guid");
            return;
        }
        if (type == "Camera") {
            if (const auto tex = data.find("targetTextureGuid"); tex != data.end() && tex->is_string()) {
                const std::string &guid = tex->get_ref<const std::string &>();
                if (!guid.empty())
                    RequireAsset(guid, ResourceType::RenderTexture, ".targetTextureGuid");
            }
            return;
        }
        if (type == "BoxCollider" || type == "SphereCollider" || type == "CapsuleCollider" ||
            type == "CylinderCollider" || type == "MeshCollider" || type == "HeightfieldCollider") {
            const std::string &guid = data.at("physic_material_guid").get_ref<const std::string &>();
            if (!guid.empty())
                RequireAsset(guid, ResourceType::PhysicMaterial, ".physic_material_guid");
            return;
        }

        if (type == "AudioSource") {
            const auto &tracks = data.at("tracks");
            PushKey("tracks");
            for (size_t index = 0; index < tracks.size(); ++index) {
                if (!tracks[index].contains("clip_guid"))
                    continue;
                PushIndex(index);
                RequireAsset(tracks[index]["clip_guid"].get_ref<const std::string &>(), ResourceType::Audio,
                             ".clip_guid");
                PopSegment();
            }
            PopSegment();
            return;
        }

        if (type != "MeshRenderer" && type != "SkinnedMeshRenderer" && type != "SpriteRenderer" &&
            type != "LineRenderer" && type != "TrailRenderer")
            return;

        if (const auto meshGuid = data.find("meshAssetGuid"); meshGuid != data.end())
            RequireAsset(meshGuid->get<std::string>(), ResourceType::Mesh, ".meshAssetGuid");
        const auto &materials = data.at("materials");
        PushKey("materials");
        for (size_t index = 0; index < materials.size(); ++index) {
            const auto &slot = materials[index];
            PushIndex(index);
            if (slot.is_string()) {
                RequireAsset(slot.get_ref<const std::string &>(), ResourceType::Material);
            } else if (slot.is_object()) {
                PushKey("material");
                ValidateEmbeddedMaterial(slot.at("material"));
                PopSegment();
            }
            PopSegment();
        }
        PopSegment();
        if (type == "SpriteRenderer" && data.contains("spriteGuid"))
            RequireAsset(data["spriteGuid"].get<std::string>(), ResourceType::Texture, ".spriteGuid");
    }

    void ValidateObject(const nlohmann::json &object, bool prefab = false)
    {
        if (const auto source = object.find("model_source"); source != object.end()) {
            if (!source->is_object() || !source->contains("guid") || !(*source)["guid"].is_string())
                throw std::invalid_argument(FormatPath(".model_source.guid must be a string"));
            RequireAsset((*source)["guid"].get_ref<const std::string &>(), ResourceType::Mesh, ".model_source.guid");
        }
        const auto &components = object.at("components");
        PushKey("components");
        for (size_t index = 0; index < components.size(); ++index) {
            PushIndex(index);
            ValidateComponent(components[index]);
            if (prefab) {
                PushKey("data");
                CollectSerializedAssetRefs(components[index].at("data"));
                PopSegment();
            }
            PopSegment();
        }
        PopSegment();
        if (prefab) {
            if (const auto nested = object.find("nested_prefab"); nested != object.end())
                RequireAsset(nested->at("guid").get<std::string>(), ResourceType::DefaultText, ".nested_prefab.guid");
        }
        const auto &children = object.at("children");
        PushKey("children");
        for (size_t index = 0; index < children.size(); ++index) {
            PushIndex(index);
            ValidateObject(children[index], prefab);
            PopSegment();
        }
        PopSegment();
    }

    const char *m_root = "Scene";
    std::vector<PathSegment> m_segments;
    const SerializedAssetVisitor &m_visit;
};
} // namespace

void VisitSceneResourceReferences(const nlohmann::json &document, const SerializedAssetVisitor &visit)
{
    DirectResourceReferences{visit}.Scene(document);
}

void VisitPrefabResourceReferences(const nlohmann::json &document, const SerializedAssetVisitor &visit)
{
    DirectResourceReferences{visit}.Prefab(document);
}

std::vector<DirectSceneResourceReference> CollectDirectSceneResourceReferences(const nlohmann::json &document)
{
    std::vector<DirectSceneResourceReference> references;
    std::unordered_map<std::string, ResourceType> seenTypes;
    references.reserve(32);
    seenTypes.reserve(32);
    VisitSceneResourceReferences(document, [&](const std::string &guid, ResourceType type, const std::string &path) {
        if (guid.empty()) {
            references.push_back({guid, type, path});
            return;
        }
        const auto [it, inserted] = seenTypes.emplace(guid, type);
        if (inserted || it->second != type)
            references.push_back({guid, type, path});
    });
    return references;
}

std::string SerializeSceneResourceReferenceIndex(const std::vector<DirectSceneResourceReference> &references,
                                                 uint64_t sourceFingerprint)
{
    auto entries = nlohmann::json::array();
    for (const auto &reference : references)
        entries.push_back({reference.guid, static_cast<int>(reference.expectedType), reference.location});
    return nlohmann::json{{"version", 1}, {"source_fingerprint", sourceFingerprint}, {"references", std::move(entries)}}
        .dump();
}

std::optional<std::vector<DirectSceneResourceReference>> ReadSceneResourceReferenceIndex(const std::string &serialized,
                                                                                         uint64_t sourceFingerprint)
{
    if (serialized.empty())
        return std::nullopt;
    const auto index = nlohmann::json::parse(serialized);
    if (index.at("version") != 1 || index.at("source_fingerprint").get<uint64_t>() != sourceFingerprint)
        return std::nullopt;
    std::vector<DirectSceneResourceReference> references;
    const auto &entries = index.at("references");
    if (!entries.is_array())
        throw std::invalid_argument("Scene resource reference index requires a references array");
    references.reserve(entries.size());
    for (const auto &entry : entries) {
        if (!entry.is_array() || entry.size() != 3 || !entry[0].is_string() || !entry[1].is_number_integer() ||
            !entry[2].is_string())
            throw std::invalid_argument("Scene resource reference index has an invalid reference");
        const auto type = entry[1].get<int>();
        if (type < static_cast<int>(ResourceType::Shader) || type > static_cast<int>(ResourceType::RenderTexture))
            throw std::invalid_argument("Scene resource reference index has an invalid resource type");
        references.push_back(
            {entry[0].get<std::string>(), static_cast<ResourceType>(type), entry[2].get<std::string>()});
    }
    return references;
}

CookedSceneDocumentArtifact PrepareCookedSceneDocumentArtifact(std::string_view source)
{
    const auto document = nlohmann::json::parse(source);
    auto bytes = document.dump();
    auto references = SerializeSceneResourceReferenceIndex(CollectDirectSceneResourceReferences(document),
                                                           detail::FileFingerprint::Of(bytes));
    return {std::move(bytes), std::move(references)};
}
} // namespace infernux
