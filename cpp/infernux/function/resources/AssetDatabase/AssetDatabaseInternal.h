#pragma once
/**
 * @file AssetDatabaseInternal.h
 * @brief Shared internal cursors, snapshots, and metadata/artifact helpers for AssetDatabase.
 */

#include "AssetDatabase.h"
#include "BuiltinSceneIconMetadata.h"

#include <function/resources/AssetFormatRegistry.h>

#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetImporter/ConcreteImporters.h>
#include <function/resources/AssetImporter/PluginPageTextureMetadata.h>
#include <function/resources/AssetImporter/SceneDocumentArtifact.h>
#include <function/resources/AssetRegistry/ArtifactFileReader.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxMesh/MeshArtifact.h>
#include <function/resources/InxMesh/MeshImportSettings.h>
#include <function/resources/InxMesh/SceneMeshArtifacts.h>
#include <function/resources/InxSkinnedMesh/SkinnedMeshArtifact.h>
#include <function/resources/InxTexture/TextureArtifact.h>
#include <function/resources/InxTexture/TextureDecoder.h>
#include <function/resources/InxTexture/TextureLoader.h>
#include <function/resources/RenderTexture/RenderTextureArtifact.h>

#include <core/log/InxLog.h>
#include <platform/filesystem/DocumentStore.h>
#include <platform/filesystem/FileFingerprint.h>
#include <platform/filesystem/InxPack.h>
#include <platform/filesystem/InxPath.h>
#include <platform/filesystem/IoAffinity.h>
#include <platform/filesystem/IoStep.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace infernux
{
namespace asset_db_internal
{

constexpr size_t kOwnerMergeEntryBudget = 256;
constexpr auto kOwnerMergeTimeBudget = std::chrono::milliseconds(2);
constexpr uint64_t kMetadataPlanRange = 8u * 1024u * 1024u;

inline std::string Utf8Diagnostic(const char *message)
{
    // Parser errors can quote binary source bytes; diagnostics must remain valid JSON and Python text.
    const auto encoded = nlohmann::json(message).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return nlohmann::json::parse(encoded).get<std::string>();
}

inline void ApplyDocumentationTextureMovePolicy(AssetDatabase &database, AssetMutationResult &result,
                                                const PathWriteScope &writeScope)
{
    if (result.resourceType != ResourceType::Texture)
        return;
    const auto metadata = database.GetMetaByGuid(result.guid);
    if (!metadata || HasCurrentPluginPageTextureMetadata(*metadata, result.path, database.GetProjectRoot()))
        return;
    // Relocation keeps the GUID, but entering a documentation directory
    // changes the import policy even when the source bytes are unchanged.
    const auto imported = database.ReimportAsset(result.path, nullptr, writeScope);
    if (!imported.succeeded) {
        result.succeeded = false;
        result.errorCode = AssetMutationErrorCode::RuntimeApplyFailed;
        result.error = imported.error;
    }
    result.queryGeneration = database.GetQueryGeneration();
}

inline bool IsCanonicalAssetGuid(std::string_view value)
{
    return value.size() == 32 && std::all_of(value.begin(), value.end(), [](unsigned char character) {
               return std::isdigit(character) != 0 || (character >= 'a' && character <= 'f');
           });
}

template <typename Snapshot>
std::function<std::string(const std::string &, bool)> ModelTextureResolver(std::shared_ptr<Snapshot> snapshot)
{
    return [snapshot = std::move(snapshot)](const std::string &path, bool linear) -> std::string {
        const auto found = snapshot->pathToGuid.find(FilesystemPathKey(path));
        if (found == snapshot->pathToGuid.end())
            throw std::invalid_argument("model texture is not a registered project asset: " + path);
        const auto metadata = snapshot->metas.find(found->second);
        if (metadata == snapshot->metas.end() || metadata->second->GetResourceType() != ResourceType::Texture)
            throw std::invalid_argument("model texture path does not identify a Texture asset: " + path);
        if (linear && (!metadata->second->HasKey("srgb") || metadata->second->template GetDataAs<bool>("srgb")))
            throw std::invalid_argument(
                "model data texture requires linear sampling; disable sRGB in its import settings: " + path);
        return found->second;
    };
}

inline nlohmann::json ImportSettingEntries(ResourceType type, const nlohmann::json &settings)
{
    if (!settings.is_object())
        throw std::invalid_argument("import settings must be an object");
    InxResourceMeta defaults;
    if (type == ResourceType::Texture)
        TextureImporter::ApplyDefaultSettings(defaults);
    else
        AudioImporter::ApplyDefaultSettings(defaults);
    const auto &fields = defaults.GetMetadata();
    auto entries = nlohmann::json::object();
    for (const auto &[key, value] : settings.items()) {
        if (type == ResourceType::Texture && key == "sprite_frames") {
            if (!value.is_array())
                throw std::invalid_argument("sprite_frames must be an array");
            entries[key] = {{"type", "json_array"}, {"value", value}};
            continue;
        }
        const auto field = fields.find(key);
        if (field == fields.end())
            throw std::invalid_argument("unknown import setting: " + key);
        const auto &tag = field->second.first;
        if ((tag == "string" && !value.is_string()) || (tag == "bool" && !value.is_boolean()) ||
            (tag == "int" && !value.is_number_integer()) || (tag == "float" && !value.is_number()))
            throw std::invalid_argument("invalid import setting type: " + key);
        entries[key] = {{"type", tag}, {"value", value}};
    }
    return entries;
}

inline void ValidateTextureSettingsPatch(const nlohmann::json &settings)
{
    const auto requireEnum = [&](const char *key, std::initializer_list<std::string_view> values) {
        const auto field = settings.find(key);
        if (field != settings.end()) {
            const auto &value = field->get_ref<const std::string &>();
            if (std::find(values.begin(), values.end(), value) == values.end())
                throw std::invalid_argument(std::string("unsupported ") + key + ": " + value);
        }
    };
    requireEnum("texture_type", {"default", "normal_map", "ui", "sprite", "data", "vector_field", "sdf"});
    requireEnum("wrap_mode", {"repeat", "clamp", "mirror"});
    requireEnum("filter_mode", {"point", "linear", "trilinear"});
    requireEnum("texture_format", {"auto", "rgba8", "rgba4444", "rgba16_unorm", "rgba16_float", "rgba32_float"});
    requireEnum("texture_compression", {"none", "auto", "bc1", "bc3", "bc4", "bc5"});
    requireEnum("texture_compression_quality", {"fast", "normal", "high"});
    if (const auto level = settings.find("aniso_level"); level != settings.end() && (*level < -1 || *level > 16))
        throw std::invalid_argument("texture aniso_level must be in [-1, 16]");
    if (const auto size = settings.find("max_size"); size != settings.end() && (*size < 0 || *size > 65'536))
        throw std::invalid_argument("texture max_size must be in [0, 65536]");

    const auto frames = settings.find("sprite_frames");
    if (frames == settings.end())
        return;
    if (!frames->is_array())
        throw std::invalid_argument("sprite_frames must be an array");
    std::unordered_set<std::string> ids;
    for (const auto &frame : *frames) {
        if (!frame.is_object() || frame.size() != 8 || !frame.at("name").is_string() ||
            !frame.at("stable_id").is_string())
            throw std::invalid_argument("sprite frames require the complete field set");
        const auto &id = frame.at("stable_id").get_ref<const std::string &>();
        if (!IsCanonicalAssetGuid(id) || !ids.insert(id).second)
            throw std::invalid_argument("sprite frame stable_id must be canonical and unique");
        for (const auto *key : {"x", "y", "w", "h"})
            if (!frame.at(key).is_number_integer())
                throw std::invalid_argument("sprite frame coordinates and dimensions must be integers");
        if (frame.at("w") < 0 || frame.at("h") < 0)
            throw std::invalid_argument("sprite frame dimensions must be non-negative");
        for (const auto *key : {"pivot_x", "pivot_y"})
            if (!frame.at(key).is_number() || !std::isfinite(frame.at(key).get<double>()))
                throw std::invalid_argument("sprite frame pivots must be finite numbers");
    }
}

inline void ApplySourceImportSettings(InxResourceMeta &metadata, ResourceType type, const nlohmann::json &settings)
{
    if (type == ResourceType::Texture)
        ValidateTextureSettingsPatch(settings);
    InxResourceMeta patch;
    patch.DeserializeDocument({{"metadata", ImportSettingEntries(type, settings)}});
    if (type == ResourceType::Audio) {
        if (patch.HasKey("quality")) {
            const auto quality = settings.at("quality").get<double>();
            if (quality < 0.0f || quality > 1.0f)
                throw std::invalid_argument("audio quality must be in [0, 1]");
        }
        if (patch.HasKey("load_type")) {
            const auto mode = patch.GetDataAs<std::string>("load_type");
            if (mode != "decompress_on_load" && mode != "streaming")
                throw std::invalid_argument("audio load_type must be decompress_on_load or streaming");
        }
        if (patch.HasKey("compression_format")) {
            const auto format = patch.GetDataAs<std::string>("compression_format");
            if (format != "pcm" && format != "vorbis" && format != "adpcm")
                throw std::invalid_argument("unsupported audio compression_format: " + format);
        }
    }
    metadata.ApplySettings(std::move(patch));
    if (type == ResourceType::Texture && metadata.HasKey("texture_type") &&
        metadata.GetDataAs<std::string>("texture_type") == "sprite" &&
        (!metadata.HasKey("sprite_frames") || metadata.GetJsonData("sprite_frames").empty()))
        throw std::invalid_argument("sprite textures must persist at least one sprite frame");
}

// A model sidecar is the sole authority for its imported Texture identities.
inline void ApplyModelTextureSettings(InxResourceMeta &model, const std::string &guid, const nlohmann::json &settings)
{
#if defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    (void)model;
    (void)guid;
    (void)settings;
    throw std::logic_error("Model Texture authoring is unavailable in a minimal Player host");
#else
    auto records = nlohmann::json::parse(model.GetDataAs<std::string>("model_textures"));
    for (auto &record : records) {
        if (record.at("guid") != guid)
            continue;
        InxResourceMeta texture;
        texture.DeserializeDocument(record.at("metadata"));
        ApplySourceImportSettings(texture, ResourceType::Texture, settings);
        record.at("metadata") = texture.SerializeDocument();
        model.AddMetadata("model_textures", records.dump());
        return;
    }
    throw std::invalid_argument("model no longer owns Texture: " + guid);
#endif
}

// Stored catalog paths already have canonical backing paths. Virtual suffixes
// are identities, not filenames to probe or case-fold on the filesystem.
inline std::string IndexedAssetPathKey(const std::string &path)
{
    const auto suffix = path.find("::");
    return suffix == std::string::npos ? FoldFilesystemPathCase(path)
                                       : FoldFilesystemPathCase(path.substr(0, suffix)) + path.substr(suffix);
}

template <typename Visit> void VisitModelSubAssets(const InxResourceMeta &owner, Visit visit)
{
    for (const auto *table : {"model_textures", "model_animations"}) {
        if (!owner.HasKey(table))
            continue;
        const auto records = nlohmann::json::parse(owner.GetDataAs<std::string>(table));
        for (const auto &record : records)
            visit(record);
    }
}

// A failed current source must stop serving the last good runtime payload.
// Retained instances keep their own lease, but new requests resolve nothing
// until the source imports successfully again.
inline void PublishUnavailableAssetBindings(AssetDatabase &database, AssetRegistry *registry, const std::string &guid)
{
    std::vector<std::pair<std::string, ResourceType>> unavailable;
    const auto metadata = database.GetMetaByGuid(guid);
    if (!metadata)
        return;
    unavailable.emplace_back(guid, metadata->GetResourceType());
    VisitModelSubAssets(*metadata, [&](const nlohmann::json &record) {
        const auto child = record.at("guid").get<std::string>();
        if (const auto childMetadata = database.GetMetaByGuid(child))
            unavailable.emplace_back(child, childMetadata->GetResourceType());
    });
    for (const auto &[identity, type] : unavailable)
        if (registry)
            registry->InvalidateAsset(identity);
    for (const auto &[identity, type] : unavailable) {
        try {
            database.GetDependencyGraph()->NotifyEvent(identity, type, AssetEvent::Deleted);
        } catch (const std::exception &error) {
            INXLOG_ERROR("Asset unavailable notification failed for '", database.GetPathFromGuid(identity),
                         "': ", error.what());
        }
    }
}

inline std::shared_ptr<InxResourceMeta> ModelSubAssetMetadata(const nlohmann::json &record, const std::string &owner,
                                                              const std::string &sourcePath)
{
    auto metadata = std::make_shared<InxResourceMeta>();
    metadata->DeserializeDocument(record.at("metadata"));
    const auto guid = metadata->GetGuid();
    if (!IsCanonicalAssetGuid(guid) || guid == owner)
        throw std::invalid_argument("invalid model sub-asset identity: " + guid);
    const auto suffix =
        metadata->HasKey("import_document") ? "::subanim:" + record.at("id").get<std::string>() : "::subtex:" + guid;
    metadata->AddMetadata("file_path", sourcePath + suffix);
    metadata->AddMetadata("import_owner_guid", owner);
    return metadata;
}

// Full scans rebuild all derived entries once; individual imports update only
// their owner through UpdateModelSubAssets.
template <typename Paths, typename Metas, typename States, typename Results>
void ExpandModelSubAssets(Paths &guidToPath, Paths &pathToGuid, Metas &metas, States &fileStates, Results &results)
{
    std::vector<std::string> owners;
    for (auto it = metas.begin(); it != metas.end();) {
        if (it->second->HasKey("import_owner_guid")) {
            const auto path = guidToPath.find(it->first);
            if (path != guidToPath.end()) {
                const auto key = IndexedAssetPathKey(path->second);
                pathToGuid.erase(key);
                fileStates.erase(key);
                guidToPath.erase(path);
            }
            results.erase(it->first);
            it = metas.erase(it);
        } else {
            if (it->second->HasKey("model_textures") || it->second->HasKey("model_animations"))
                owners.push_back(it->first);
            ++it;
        }
    }
    for (const auto &owner : owners) {
        const auto sourcePath = ResolveFilesystemPath(guidToPath.at(owner));
        const auto sourceState = fileStates.at(IndexedAssetPathKey(sourcePath));
        VisitModelSubAssets(*metas.at(owner), [&](const nlohmann::json &record) {
            auto metadata = ModelSubAssetMetadata(record, owner, sourcePath);
            const auto guid = metadata->GetGuid();
            const auto path = metadata->template GetDataAs<std::string>("file_path");
            const auto key = IndexedAssetPathKey(path);
            if (metas.find(guid) != metas.end())
                throw std::invalid_argument("model sub-asset identity collides with another asset: " + guid);
            guidToPath.emplace(guid, path);
            pathToGuid.emplace(key, guid);
            metas.emplace(guid, std::move(metadata));
            auto childState = sourceState;
            childState.readOnly = true;
            fileStates.emplace(key, childState);
            if (const auto result = results.find(owner); result != results.end())
                results.emplace(guid, result->second);
        });
    }
}

inline void ValidateImportedDependencyIdentities(const ImportArtifact &artifact, const std::string &sourcePath)
{
    if (!artifact.dependenciesAuthoritative)
        return;

    // This is the publication boundary for the durable dependency graph.
    // Asset identity is GUID-only: paths and path_hint values are mutable
    // presentation metadata and must never be accepted as graph identities.
    for (const auto &dependency : artifact.dependencies) {
        if (dependency == artifact.metadata.GetGuid()) {
            throw std::runtime_error("Importer for '" + sourcePath + "' produced a self-dependency");
        }
        if (!IsCanonicalAssetGuid(dependency)) {
            throw std::runtime_error("Importer for '" + sourcePath + "' produced a non-GUID dependency identity '" +
                                     dependency + "'");
        }
    }
}

inline void ResolveImportedDependencyPathHints(ImportArtifact &artifact,
                                               const std::unordered_map<std::string, std::string> &pathToGuid,
                                               const std::string &sourcePath)
{
    for (const auto &[path, guid] : artifact.resolvedTextureSources) {
        const auto found = pathToGuid.find(FilesystemPathKey(path));
        if (found == pathToGuid.end() || found->second != guid)
            throw std::runtime_error("model texture identity changed during import: " + path);
    }
    if (artifact.dependencyPathHints.empty())
        return;

    std::unordered_set<std::string> dependencies(artifact.dependencies.begin(), artifact.dependencies.end());
    for (const auto &path : artifact.dependencyPathHints) {
        const auto it = pathToGuid.find(FilesystemPathKey(path));
        if (it == pathToGuid.end() || !IsCanonicalAssetGuid(it->second))
            throw std::runtime_error("Importer for '" + sourcePath + "' could not resolve model dependency path '" +
                                     path + "' to a project asset GUID");
        dependencies.insert(it->second);
    }

    artifact.dependencies.assign(dependencies.begin(), dependencies.end());
    std::sort(artifact.dependencies.begin(), artifact.dependencies.end());
    artifact.dependenciesAuthoritative = true;
    artifact.dependencyPathHints.clear();
}

template <typename Resolve> void ValidateModelMaterialTargets(const ImportArtifact &artifact, Resolve resolve)
{
    if (artifact.metadata.GetResourceType() != ResourceType::Mesh)
        return;
    const auto settings = MeshImportSettings::Read(artifact.metadata);
    if (settings.materialImportMode == "none")
        return;
    for (const auto &[sourceId, guid] : settings.materialRemaps.items()) {
        const auto material = resolve(guid.get<std::string>());
        if (!material || material->GetResourceType() != ResourceType::Material)
            throw std::invalid_argument("model material remap requires a registered Material: " + sourceId);
    }
}

inline bool IsFileRevisionCurrent(const std::filesystem::path &path, const FileInput::Revision &expected);

inline bool IsJsonSpace(char ch)
{
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

struct MetadataJsonShape
{
    void Add(char ch)
    {
        ++bytes;
        if (quoted) {
            if (escaped)
                escaped = false;
            else if (ch == '"') {
                quoted = false;
                return;
            } else if (ch == '\\') {
                escaped = true;
            }
            ++quotedBytes;
            return;
        }
        const bool wasAtom = atom;
        atom = false;
        switch (ch) {
        case '"':
            quoted = true;
            ++strings;
            break;
        case '{':
        case '[':
            // Nested authored values are serialized by the metadata codec.
            if (++depth > 256)
                throw std::invalid_argument("metadata JSON exceeds 256 nesting levels");
            objects += ch == '{';
            arrays += ch == '[';
            break;
        case '}':
        case ']':
            if (depth)
                --depth;
            break;
        case ':':
            ++members;
            entries += depth == 2;
            break;
        case ',':
            break;
        default:
            atom = !IsJsonSpace(ch);
            atoms += atom && !wasAtom;
            break;
        }
    }

    uint64_t Workspace() const
    {
        using Json = nlohmann::json;
        constexpr auto objectNode = sizeof(Json::object_t::value_type) + 5 * sizeof(void *);
        constexpr auto metaNode = sizeof(InxResourceMeta::MetadataMap::value_type) + 5 * sizeof(void *);
        const auto tokens = objects + arrays + strings + atoms;
        const auto containers = objects + arrays;
        // Bound each token as a possible vector entry so the estimate also
        // bounds a prefix before its key or delimiter has been parsed.
        const auto tree = objects * (sizeof(Json::object_t) + objectNode) + members * objectNode +
                          arrays * sizeof(Json::array_t) + tokens * 3 * sizeof(Json) + strings * sizeof(std::string) +
                          2 * quotedBytes;
        // Lexer history, decoded tokens, parse diagnostics, and parser and
        // destruction stacks. Whitespace runs count as a single separator.
        const auto parseScratch = 12 * bytes + containers * (3 * sizeof(Json *) + 4) + 3 * tokens * sizeof(Json);
        // The typed map is built while the DOM exists. A nested value can
        // contain numeric tokens that expand during compact serialization.
        const auto typed = 2 * entries * metaNode + 4 * (bytes + atoms * 24);
        return tree + parseScratch + typed;
    }

    uint64_t bytes = 0, objects = 0, arrays = 0, strings = 0, quotedBytes = 0, members = 0, entries = 0, atoms = 0;
    uint64_t depth = 0;
    bool quoted = false, escaped = false, atom = false;
};

struct MetadataScan
{
    std::string_view Normalize(char *data, size_t count)
    {
        offset += count;
        size_t output = 0;
        for (size_t index = 0; index < count; ++index) {
            char ch = data[index];
            if (ch == '\0')
                throw std::invalid_argument("unescaped null byte in metadata JSON");
            const bool space = !shape.quoted && IsJsonSpace(ch);
            if (space && previousSpace)
                continue;
            previousSpace = space;
            if (space)
                ch = ' ';
            data[output++] = ch;
            shape.Add(ch);
        }
        if (shape.bytes > std::numeric_limits<uint64_t>::max() / 1024)
            throw std::length_error("metadata document exceeds addressable workspace");
        return {data, output};
    }

    uint64_t offset = 0;
    MetadataJsonShape shape;
    bool previousSpace = false;
};

// Keep the original bytes for file identity, while letting the JSON lexer
// see at most one separator in a run of whitespace outside a string.
class MetadataInput final : public std::streambuf
{
  public:
    MetadataInput(FileInput &file, uint64_t bytes, detail::FileFingerprint *fingerprint = nullptr,
                  uint64_t admittedBytes = 0)
        : m_file(file), m_remaining(bytes), m_fingerprint(fingerprint), m_admittedBytes(admittedBytes)
    {
    }

    uint64_t Workspace() const
    {
        return sizeof(*this) + m_scan.shape.Workspace();
    }

  private:
    std::string_view NextBlock()
    {
        while (m_remaining) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(m_remaining, m_bytes.size()));
            m_file.Read(m_bytes.data(), count);
            m_remaining -= count;
            if (m_fingerprint)
                m_fingerprint->Append({m_bytes.data(), count});
            const auto block = m_scan.Normalize(m_bytes.data(), count);
            if (block.empty())
                continue;
            if (m_admittedBytes && Workspace() > m_admittedBytes)
                throw std::runtime_error("metadata content changed beyond its admitted workspace");
            return block;
        }
        return {};
    }

    int_type underflow() override
    {
        const auto block = NextBlock();
        if (block.empty())
            return traits_type::eof();
        setg(m_bytes.data(), m_bytes.data(), m_bytes.data() + block.size());
        return traits_type::to_int_type(*gptr());
    }

    FileInput &m_file;
    uint64_t m_remaining;
    detail::FileFingerprint *m_fingerprint;
    uint64_t m_admittedBytes;
    std::array<char, 4096> m_bytes;
    MetadataScan m_scan;
};

inline std::optional<uint64_t> PlanMetadataDocument(const std::string &path,
                                                    std::optional<FileInput::Revision> &expected, MetadataScan &scan,
                                                    uint64_t limit)
{
    const auto target = NativeFilePath(ToFsPath(path));
    FileInput input(target, FileInput::Sharing::Snapshot);
    const auto revision = input.InspectRevision();
    if (expected && !(revision == *expected))
        throw std::runtime_error("metadata source changed during planning: " + path);
    expected = revision;
    input.Seek(scan.offset);
    auto remaining = revision.data.size - scan.offset;
    if (limit)
        remaining = std::min(remaining, limit);
    std::array<char, 4096> scratch;
    while (remaining) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(remaining, scratch.size()));
        input.Read(scratch.data(), count);
        scan.Normalize(scratch.data(), count);
        remaining -= count;
    }
    if (!(input.InspectRevision() == revision) || !IsFileRevisionCurrent(target, revision))
        throw std::runtime_error("metadata source changed during planning: " + path);
    if (scan.offset != revision.data.size)
        return std::nullopt;
    return sizeof(MetadataInput) + scan.shape.Workspace();
}

inline uint64_t EstimateMetadataDocumentWorkspace(const InxResourceMeta &metadata)
{
    MetadataJsonShape layout;
    layout.objects = 2;
    layout.members = 1;
    layout.strings = 1;
    layout.bytes = 16;
    uint64_t compoundBytes = 0;
    for (const auto &[key, field] : metadata.GetMetadata()) {
        ++layout.objects;
        layout.members += 3;
        ++layout.entries;
        layout.strings += 4;
        layout.bytes += key.size() + field.first.size() + 36;
        if (const auto *value = std::get_if<std::string>(&field.second)) {
            layout.bytes += value->size();
            layout.quotedBytes += value->size();
            if (field.first == "json_array" || field.first == "json_object" || key == "model_textures" ||
                key == "model_animations") {
                MetadataJsonShape compound;
                for (const auto ch : *value)
                    compound.Add(ch);
                compoundBytes += compound.Workspace();
            }
        }
    }
    return layout.Workspace() + compoundBytes;
}

class MetadataOutput final : public std::streambuf
{
  public:
    explicit MetadataOutput(std::string *destination = nullptr) : m_destination(destination)
    {
    }

    void Encode(const nlohmann::json &document)
    {
        std::ostream stream(this);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.fill(' ');
        stream << std::setw(4) << document << '\n';
    }

    [[nodiscard]] size_t Size() const noexcept
    {
        return m_size;
    }

    [[nodiscard]] uint64_t Fingerprint() const
    {
        return m_fingerprint.Value();
    }

  private:
    std::streamsize xsputn(const char *data, std::streamsize length) override
    {
        const auto bytes = static_cast<size_t>(length);
        if (m_destination) {
            if (bytes > m_destination->size() - m_size)
                throw std::logic_error("metadata output exceeded its measured size");
            std::copy_n(data, bytes, m_destination->data() + m_size);
        } else {
            m_fingerprint.Append({data, bytes});
        }
        m_size += bytes;
        return length;
    }

    int_type overflow(int_type value) override
    {
        if (!traits_type::eq_int_type(value, traits_type::eof())) {
            const char ch = traits_type::to_char_type(value);
            xsputn(&ch, 1);
        }
        return traits_type::not_eof(value);
    }

    std::string *m_destination;
    size_t m_size = 0;
    detail::FileFingerprint m_fingerprint;
};

struct MetadataMatch
{
    const InxResourceMeta &published;
    const std::string &projectRoot;
    bool equal = false;
};

inline bool SameMetadataValue(const nlohmann::json &left, const nlohmann::json &right)
{
    if (left.is_number_integer() && right.is_number_integer() &&
        left.is_number_unsigned() != right.is_number_unsigned()) {
        const auto &signedValue = left.is_number_unsigned() ? right : left;
        const auto &unsignedValue = left.is_number_unsigned() ? left : right;
        const auto number = signedValue.get<int64_t>();
        return number >= 0 && static_cast<uint64_t>(number) == unsignedValue.get<uint64_t>();
    }
    if (left.is_number_integer() && right.is_number_float()) {
        const double number = right.get<double>();
        if (std::trunc(number) != number)
            return false;
        if (number < 0)
            return !left.is_number_unsigned() && number >= -0x1p63 &&
                   static_cast<int64_t>(number) == left.get<int64_t>();
        return number < 0x1p64 && (left.is_number_unsigned() || left.get<int64_t>() >= 0) &&
               static_cast<uint64_t>(number) == left.get<uint64_t>();
    }
    if (left.is_number_float() && right.is_number_integer())
        return SameMetadataValue(right, left);
    if (left.type() != right.type())
        return false;
    if (!left.is_structured())
        return left == right;
    if (left.size() != right.size())
        return false;
    auto rightItem = right.begin();
    for (auto leftItem = left.begin(); leftItem != left.end(); ++leftItem, ++rightItem) {
        if ((left.is_object() && leftItem.key() != rightItem.key()) || !SameMetadataValue(*leftItem, *rightItem))
            return false;
    }
    return true;
}

inline InxResourceMeta DecodeMetadataDocument(const nlohmann::json &document, const std::string &path,
                                              MetadataMatch *match)
{
    if (document.is_discarded())
        throw std::invalid_argument("metadata JSON parse error: " + path);
    InxResourceMeta metadata;
    metadata.DeserializeDocument(document);
    if (match)
        match->equal = SameMetadataValue(document, match->published.SerializeDocumentPortable(match->projectRoot));
    return metadata;
}

inline InxResourceMeta LoadMetadataDocument(const std::string &path, AtomicFileState *consumedState = nullptr,
                                            const FileInput::Revision *expected = nullptr, uint64_t admittedBytes = 0,
                                            MetadataMatch *match = nullptr)
{
    const auto target = NativeFilePath(ToFsPath(path));
    FileInput input(target, FileInput::Sharing::Snapshot);
    const auto revision = input.InspectRevision();
    if (expected && !(revision == *expected))
        throw std::runtime_error("metadata source changed before reading: " + path);
    detail::FileFingerprint fingerprint;
    MetadataInput buffer(input, revision.data.size, &fingerprint, admittedBytes);
    std::istream stream(&buffer);
    stream.exceptions(std::ios::badbit);
    auto metadata = DecodeMetadataDocument(nlohmann::json::parse(stream, nullptr, false), path, match);
    const auto modified = std::filesystem::last_write_time(target).time_since_epoch().count();
    if (!(input.InspectRevision() == revision) || !IsFileRevisionCurrent(target, revision))
        throw std::runtime_error("metadata source changed while reading: " + path);
    if (consumedState)
        *consumedState = {true, revision.data.size, static_cast<int64_t>(modified), fingerprint.Value(), revision};
    return metadata;
}

inline bool MatchesConsumedDocument(std::string_view content, const AtomicFileState &state)
{
    return state.exists && state.size == content.size() && state.contentHash == detail::FileFingerprint::Of(content);
}

inline std::string CopiedSkeletonOwner(const ImportRequest &request)
{
    if (request.resourceType != ResourceType::Mesh)
        return {};
    const auto settings = MeshImportSettings::Read(request.metadata);
    if (settings.skeletonDefinitionMode != "copy")
        return {};
    if (!IsCanonicalAssetGuid(settings.skeletonDefinitionGuid) || settings.skeletonDefinitionGuid == request.guid)
        throw std::invalid_argument("copied skeleton definition must reference another mesh asset GUID");
    return settings.skeletonDefinitionGuid;
}

inline std::string SkeletonSourceHash(const InxResourceMeta *metadata)
{
    if (!metadata || metadata->GetResourceType() != ResourceType::Mesh || !metadata->HasKey("content_hash"))
        throw std::invalid_argument("copied skeleton definition asset is unavailable");
    return metadata->GetDataAs<std::string>("content_hash");
}

// A single Apply pins the selected file across other catalog commits. A refresh
// owns its catalog transaction, so shared inputs can open on first worker use.
class SkeletonDefinitionCapture
{
  public:
    SkeletonDefinitionCapture(std::string sourceHash, const std::string &artifactPath, bool pinFile)
        : m_path(ToFsPath(artifactPath)), m_sourceHash(std::move(sourceHash))
    {
        if (pinFile)
            m_input = std::make_unique<FileInput>(m_path);
    }

    std::shared_ptr<const InxSkinnedMesh> Read()
    {
        std::call_once(m_once, [this] {
            auto input = std::move(m_input);
            try {
                if (!input)
                    input = std::make_unique<FileInput>(m_path);
                const auto workspace = SkinnedMeshArtifact::ReadWorkspace(*input);
                const auto bytes = (std::min<uint64_t>)(input->Size(), ArtifactFileReader::BlockBytes);
                std::vector<char> block(static_cast<size_t>(bytes));
                m_mesh = SkinnedMeshArtifact::Read(*input, m_sourceHash, block, workspace);
            } catch (...) {
                m_failure = std::current_exception();
            }
        });
        if (m_failure)
            std::rethrow_exception(m_failure);
        return m_mesh;
    }

  private:
    std::filesystem::path m_path;
    std::unique_ptr<FileInput> m_input;
    std::string m_sourceHash;
    std::once_flag m_once;
    std::shared_ptr<const InxSkinnedMesh> m_mesh;
    std::exception_ptr m_failure;
};

inline ImportRequest::SkeletonDefinitionReader CaptureSkeletonDefinition(std::string sourceHash,
                                                                         const std::string &artifactPath, bool pinFile)
{
    auto capture = std::make_shared<SkeletonDefinitionCapture>(std::move(sourceHash), artifactPath, pinFile);
    return [capture = std::move(capture)] { return capture->Read(); };
}

inline std::string
RuntimeArtifactRelativePath(const std::string &guid, ResourceType type,
                            ImportArtifact::RuntimeArtifactKind kind = ImportArtifact::RuntimeArtifactKind::Primary)
{
    if (kind == ImportArtifact::RuntimeArtifactKind::SceneDocument) {
        if (type != ResourceType::DefaultText || !IsCanonicalAssetGuid(guid))
            throw std::invalid_argument("Invalid imported scene document identity");
        return scene_document_artifact::RelativePath(guid);
    }
    if (type != ResourceType::Mesh && type != ResourceType::Texture && type != ResourceType::ParticleGraph &&
        type != ResourceType::RenderTexture)
        return {};
    if (guid.empty() || !std::all_of(guid.begin(), guid.end(), [](unsigned char character) {
            return std::isalnum(character) != 0 || character == '-' || character == '_';
        }))
        throw std::invalid_argument("runtime artifact GUID contains invalid path characters");
    if (type == ResourceType::Mesh) {
        if (kind == ImportArtifact::RuntimeArtifactKind::Primary)
            return "Library/Artifacts/Mesh/" + guid + ".inxmesh";
        if (kind == ImportArtifact::RuntimeArtifactKind::SkinnedMesh)
            return "Library/Artifacts/SkinnedMesh/" + guid + ".inxskin";
        throw std::invalid_argument("unsupported Mesh runtime artifact kind");
    }
    if (kind != ImportArtifact::RuntimeArtifactKind::Primary)
        throw std::invalid_argument("non-Mesh assets only support a primary runtime artifact");
    if (type == ResourceType::Texture)
        return "Library/Artifacts/Texture/" + guid + ".inxtex";
    if (type == ResourceType::ParticleGraph)
        return "Library/Artifacts/Particle/" + guid + ".inxparticle";
    if (type == ResourceType::RenderTexture)
        return "Library/Artifacts/RenderTexture/" + guid + ".inxrtex";
    return {};
}

inline bool RequiresRuntimeCpuArtifact(ResourceType type)
{
    return type == ResourceType::Mesh || type == ResourceType::Texture || type == ResourceType::RenderTexture;
}

inline std::string ShaderPathIndexKey(const InxResourceMeta &metadata)
{
    if (!metadata.HasKey("type") || !metadata.HasKey("shader_id"))
        return {};
    const auto type = metadata.GetDataAs<std::string>("type");
    if (std::none_of(asset_formats::kShaderSourceKinds.begin(), asset_formats::kShaderSourceKinds.end(),
                     [&](const auto &kind) { return kind.stage == type; }))
        return {};
    return type + ":" + metadata.GetDataAs<std::string>("shader_id");
}

inline bool HasCurrentShaderSourceMetadata(const InxResourceMeta &metadata, const std::string &path)
{
    const auto *kind = asset_formats::FindShaderSourceKind(path);
    return !kind || (metadata.HasKey("shader_domain") &&
                     (kind->stage != "fragment" || metadata.HasKey("shader_surface")));
}

inline bool IsRaySurfaceCandidate(const InxResourceMeta &metadata)
{
    return metadata.HasKey("shader_surface") && metadata.GetDataAs<bool>("shader_surface") &&
           metadata.GetDataAs<std::string>("shader_surface_type") == "opaque";
}

inline nlohmann::json ReadRuntimeCatalogDocument(const std::filesystem::path &path)
{
    std::string content;
    if (!ReadFileText(path, content))
        throw std::runtime_error("runtime catalog document cannot be opened: " + FromFsPath(path));
    return nlohmann::json::parse(content);
}

inline bool HasCurrentRuntimeArtifactHeader(const std::filesystem::path &path, ResourceType type,
                                            ImportArtifact::RuntimeArtifactKind kind)
{
    char buffer[32]{};
    size_t got = 0;
    if (!ReadFilePrefix(path, buffer, sizeof(buffer), got))
        return false;
    const std::string_view header(buffer, got);
    if (type == ResourceType::RenderTexture)
        return kind == ImportArtifact::RuntimeArtifactKind::Primary && RenderTextureArtifact::HasCurrentHeader(header);
    if (type == ResourceType::Texture)
        return kind == ImportArtifact::RuntimeArtifactKind::Primary && TextureArtifact::HasCurrentHeader(header);
    if (type == ResourceType::Mesh)
        return kind == ImportArtifact::RuntimeArtifactKind::Primary ? MeshArtifact::HasCurrentHeader(header)
                                                                    : SkinnedMeshArtifact::HasCurrentHeader(header);
    return false;
}

inline bool HasReusableRuntimeArtifact(const AssetIndexEntry &entry, ResourceType type,
                                       const std::filesystem::path &projectRoot)
{
    if (entry.contentHash.empty())
        return false;
    const auto extension = asset_formats::SourceExtension(entry.normalizedPath);
    if (extension == ".scene" || extension == ".prefab") {
        if (extension == ".scene") {
            if (!entry.metadata.HasKey("scene_resource_references") || !entry.metadata.HasKey("scene_physics_backend"))
                return false;
            char header[scene_document_artifact::HeaderSize];
            size_t got = 0;
            const auto path = projectRoot / ToFsPath(scene_document_artifact::RelativePath(entry.guid));
            if (!ReadFilePrefix(path, header, sizeof(header), got) ||
                !scene_document_artifact::HasHeader(std::string_view(header, got)))
                return false;
        }
        if (!entry.metadata.HasKey("inline_mesh_artifacts"))
            return false;
        const auto meshes = nlohmann::json::parse(entry.metadata.GetDataAs<std::string>("inline_mesh_artifacts"));
        std::unordered_set<std::string> checked;
        for (const auto &key : meshes) {
            const auto identity = key.get<std::string>();
            if (checked.insert(identity).second &&
                !HasCurrentRuntimeArtifactHeader(projectRoot / ToFsPath(SceneMeshArtifacts::RelativePath(identity)),
                                                 ResourceType::Mesh, ImportArtifact::RuntimeArtifactKind::Primary))
                return false;
        }
    }
    const std::string expected = RuntimeArtifactRelativePath(entry.guid, type);
    if (expected.empty())
        return entry.artifactPath.empty();
    if (type == ResourceType::ParticleGraph) {
        // Python publishes the GUID-addressed AOT after import. Native refresh
        // stays reusable before that file exists, then requires the current
        // path once AssetIndex records it.
        if (entry.artifactPath.empty())
            return true;
        if (entry.artifactPath != expected)
            return false;
        std::error_code error;
        const auto primaryPath = projectRoot / std::filesystem::u8path(expected);
        return std::filesystem::is_regular_file(primaryPath, error) && !error;
    }
    if (entry.artifactPath != expected)
        return false;
    std::error_code error;
    const auto primaryPath = projectRoot / std::filesystem::u8path(expected);
    if (!std::filesystem::is_regular_file(primaryPath, error) || error ||
        !HasCurrentRuntimeArtifactHeader(primaryPath, type, ImportArtifact::RuntimeArtifactKind::Primary))
        return false;
    if (type != ResourceType::Mesh)
        return true;
    const std::string skinned =
        RuntimeArtifactRelativePath(entry.guid, ResourceType::Mesh, ImportArtifact::RuntimeArtifactKind::SkinnedMesh);
    error.clear();
    const auto skinnedPath = projectRoot / std::filesystem::u8path(skinned);
    if (!std::filesystem::is_regular_file(skinnedPath, error) || error ||
        !HasCurrentRuntimeArtifactHeader(skinnedPath, type, ImportArtifact::RuntimeArtifactKind::SkinnedMesh))
        return false;
    // Embedded textures have no source file to scan. Their owner is the only
    // importer capable of rebuilding a missing or obsolete child artifact.
    if (entry.metadata.HasKey("model_textures")) {
        const auto textures = nlohmann::json::parse(entry.metadata.GetDataAs<std::string>("model_textures"));
        for (const auto &texture : textures) {
            const auto path = projectRoot / std::filesystem::u8path(RuntimeArtifactRelativePath(
                                                texture.at("guid").get<std::string>(), ResourceType::Texture));
            if (!HasCurrentRuntimeArtifactHeader(path, ResourceType::Texture,
                                                 ImportArtifact::RuntimeArtifactKind::Primary))
                return false;
        }
    }
    return true;
}

inline size_t CountSourceAssets(const AssetIndex &index)
{
    return static_cast<size_t>(std::count_if(index.Entries().begin(), index.Entries().end(), [](const auto &item) {
        return !item.second.metadata.HasKey("import_owner_guid");
    }));
}

inline std::vector<DocumentTransactionEntry>
TakeRuntimeArtifactWrites(std::vector<ImportArtifact::RuntimeCpuArtifact> &artifacts, const std::string &guid,
                          ResourceType requestedType, const std::string &projectRoot)
{
    bool hasPrimary = false;
    bool hasSkinnedMesh = false;
    std::unordered_set<std::string> ownedTextures;
    std::vector<DocumentTransactionEntry> writes;
    writes.reserve(artifacts.size());
    for (auto &artifact : artifacts) {
        if (!artifact.guid.empty()) {
            const bool embeddedTexture =
                requestedType == ResourceType::Mesh && artifact.resourceType == ResourceType::Texture;
            const bool sceneMesh =
                requestedType == ResourceType::DefaultText && artifact.resourceType == ResourceType::Mesh;
            if ((!embeddedTexture && !sceneMesh) || artifact.kind != ImportArtifact::RuntimeArtifactKind::Primary ||
                artifact.bytes.empty() || !IsCanonicalAssetGuid(artifact.guid) || artifact.guid == guid ||
                !ownedTextures.insert(artifact.guid).second)
                throw std::logic_error("Importer produced an invalid owned runtime artifact");
            const auto relativePath = sceneMesh ? SceneMeshArtifacts::RelativePath(artifact.guid)
                                                : RuntimeArtifactRelativePath(artifact.guid, artifact.resourceType);
            writes.push_back(
                {FromFsPath(ToFsPath(projectRoot) / std::filesystem::u8path(relativePath)), std::move(artifact.bytes)});
            continue;
        }
        if (artifact.resourceType != requestedType || artifact.bytes.empty())
            throw std::logic_error("Importer produced an invalid runtime CPU artifact");
        switch (artifact.kind) {
        case ImportArtifact::RuntimeArtifactKind::Primary:
        case ImportArtifact::RuntimeArtifactKind::SceneDocument:
            if (hasPrimary)
                throw std::logic_error("Importer produced duplicate primary runtime CPU artifacts");
            hasPrimary = true;
            break;
        case ImportArtifact::RuntimeArtifactKind::SkinnedMesh:
            if (requestedType != ResourceType::Mesh || hasSkinnedMesh)
                throw std::logic_error("Importer produced an invalid duplicate skinned Mesh artifact");
            hasSkinnedMesh = true;
            break;
        }
        const std::string relative = RuntimeArtifactRelativePath(guid, requestedType, artifact.kind);
        writes.push_back(
            {FromFsPath(ToFsPath(projectRoot) / std::filesystem::u8path(relative)), std::move(artifact.bytes)});
    }
    if (RequiresRuntimeCpuArtifact(requestedType) && !hasPrimary)
        throw std::logic_error("Importer completed without its required primary runtime CPU artifact");
    if (requestedType == ResourceType::Mesh && !hasSkinnedMesh)
        throw std::logic_error("Mesh importer completed without its required skinned companion artifact");
    return writes;
}

inline void ClaimImportWrites(std::vector<DocumentTransactionEntry> &writes, bool hasMetadata,
                              const std::shared_ptr<FrameCpuStorageClaim> &storage)
{
    if (!storage)
        return;
    uint64_t remaining = storage->Bytes();
    // The sidecar, when present, is first and keeps its normal document accounting.
    for (auto it = writes.begin() + hasMetadata; it != writes.end(); ++it) {
        auto &write = *it;
        if (write.content.capacity() > remaining)
            throw std::logic_error("texture import output exceeded its admitted CPU storage");
        remaining -= write.content.capacity();
        write.preclaimedStorage = storage;
    }
}

inline bool HasOwnerMergeBudget(const FrameWorkOwner *owner, const std::chrono::steady_clock::time_point started,
                                size_t processed)
{
    return processed < kOwnerMergeEntryBudget &&
           (processed == 0 || (std::chrono::steady_clock::now() - started < kOwnerMergeTimeBudget &&
                               (!owner || !owner->IsActive() || owner->Remaining(true) > 0)));
}

template <typename Callback> class ScopeExit final
{
  public:
    explicit ScopeExit(Callback callback) : m_callback(std::move(callback))
    {
    }
    ScopeExit(const ScopeExit &) = delete;
    ScopeExit &operator=(const ScopeExit &) = delete;
    ~ScopeExit()
    {
        if (m_active)
            m_callback();
    }
    void Release() noexcept
    {
        m_active = false;
    }

  private:
    Callback m_callback;
    bool m_active = true;
};

template <typename Callback> ScopeExit<Callback> MakeScopeExit(Callback callback)
{
    return ScopeExit<Callback>(std::move(callback));
}

inline uint64_t Fnv1a64(const std::string &value, uint64_t seed)
{
    uint64_t hash = seed;
    for (unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline std::string MakeReadOnlyGuid(const std::string &identityKey)
{
    const std::string namespaced = "infernux-builtin:" + identityKey;
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16) << Fnv1a64(namespaced, 14695981039346656037ULL)
           << std::setw(16) << Fnv1a64(namespaced, 1099511628211ULL);
    return stream.str();
}

inline bool ReadFingerprint(const std::filesystem::path &path, AssetFileFingerprint &out)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error)
        return false;
    const uintmax_t size = std::filesystem::file_size(path, error);
    if (error || size > std::numeric_limits<uint64_t>::max())
        return false;
    const auto modified = std::filesystem::last_write_time(path, error);
    if (error)
        return false;
    out.size = static_cast<uint64_t>(size);
    out.modifiedNs = static_cast<int64_t>(modified.time_since_epoch().count());
    return true;
}

inline bool ReadFingerprint(const std::filesystem::directory_entry &entry, AssetFileFingerprint &out)
{
    std::error_code error;
    const uintmax_t size = entry.file_size(error);
    if (error || size > std::numeric_limits<uint64_t>::max())
        return false;
    const auto modified = entry.last_write_time(error);
    if (error)
        return false;
    out.size = static_cast<uint64_t>(size);
    out.modifiedNs = static_cast<int64_t>(modified.time_since_epoch().count());
    return true;
}

class AssetSourceChanged final : public std::runtime_error
{
  public:
    explicit AssetSourceChanged(const std::string &path)
        : std::runtime_error("asset source changed during asynchronous refresh: " + path)
    {
    }
};

inline void RequireUnchangedFingerprint(const std::string &path, const AssetFileFingerprint &expected)
{
    AssetFileFingerprint current;
    const auto source = ToFsPath(path);
    if (!ReadFingerprint(source, current)) {
        std::error_code error;
        if (std::filesystem::exists(source, error) || error)
            throw std::runtime_error("cannot inspect asset source during asynchronous refresh: " + path);
        throw AssetSourceChanged(path);
    }
    if (current != expected)
        throw AssetSourceChanged(path);
}

inline bool IsFileRevisionCurrent(const std::filesystem::path &path, const FileInput::Revision &expected)
{
    try {
        return FileInput(path).InspectRevision() == expected;
    } catch (const std::system_error &) {
        return false;
    }
}

inline void RequireFileRevisionCurrent(const std::string &path, const FileInput::Revision &expected)
{
    if (!IsFileRevisionCurrent(ToFsPath(path), expected))
        throw std::runtime_error("asset source changed during import: " + path);
}

inline std::optional<FileInput::Revision> ReadMetadataRevision(const std::string &path)
{
    const auto metaPath = ToFsPath(InxResourceMeta::GetMetaFilePath(path));
    if (!std::filesystem::is_regular_file(metaPath))
        return std::nullopt;
    return FileInput(metaPath).InspectRevision();
}

} // namespace asset_db_internal

using namespace asset_db_internal;

struct AssetDatabase::MetadataPlanCursor
{
    MetadataScan scan;
};

struct AssetDatabase::MetadataReadCursor
{
    explicit MetadataReadCursor(uint64_t bytes) : normalizedBytes(bytes)
    {
    }

    void Capture(const std::string &path, const FileInput::Revision &revision, uint64_t bytes)
    {
        const auto started = detail::IoClock::now();
        const auto target = NativeFilePath(ToFsPath(path));
        FileInput input(target, FileInput::Sharing::Snapshot);
        if (!(input.InspectRevision() == revision))
            throw std::runtime_error("metadata source changed before reading: " + path);
        if (!normalized)
            normalized.reset(new char[static_cast<size_t>(normalizedBytes)]);
        input.Seek(scan.offset);
        std::array<char, 4096> scratch;
        for (auto remaining = bytes; remaining;) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(remaining, scratch.size()));
            input.Read(scratch.data(), count);
            fingerprint.Append({scratch.data(), count});
            const auto block = scan.Normalize(scratch.data(), count);
            if (block.size() > normalizedBytes - written)
                throw std::runtime_error("metadata content changed beyond its admitted workspace: " + path);
            std::copy(block.begin(), block.end(), normalized.get() + written);
            written += block.size();
            remaining -= count;
        }
        const bool complete = scan.offset == revision.data.size;
        if (complete) {
            if (written != normalizedBytes)
                throw std::runtime_error("metadata content changed since planning: " + path);
            const auto modified = std::filesystem::last_write_time(target).time_since_epoch().count();
            state = {true, revision.data.size, static_cast<int64_t>(modified), fingerprint.Value(), revision};
        }
        if (!(input.InspectRevision() == revision) || !IsFileRevisionCurrent(target, revision))
            throw std::runtime_error("metadata source changed while reading: " + path);
        detail::ObserveFileIoWindow(bytesPerNanosecond, bytes, detail::IoElapsedNs(started));
    }

    uint64_t normalizedBytes;
    uint64_t written = 0;
    MetadataScan scan;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::unique_ptr<char[]> normalized;
    detail::FileFingerprint fingerprint;
    AtomicFileState state;
    double bytesPerNanosecond = 0;
};

struct AssetDatabase::TextureSourceSnapshot
{
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::optional<FileInput::Revision> revision;
    std::unique_ptr<AssetSource> source;
    const std::string *boundedProjectRoot = nullptr;
    uint64_t workingBytes = 0;
    std::string error;
    std::string planningError;

    bool Reserve(FrameWorkOwner *owner)
    {
        if (!workingBytes)
            return true;
        if (workingBytes > owner->CpuStorageLimit()) {
            error = "texture import requires " + std::to_string(workingBytes) +
                    " CPU bytes, exceeding the configured capacity of " + std::to_string(owner->CpuStorageLimit());
            return false;
        }
        if (!storage)
            storage = owner->TryReserveCpuStorage(workingBytes);
        if (storage && owner->TryGrowCpuStorage(*storage, workingBytes))
            return true;
        error = "texture import is waiting for " + std::to_string(workingBytes) +
                " CPU bytes; retry when capacity is available";
        return false;
    }

    void Capture(const std::string &path, const FileInput::Revision *expected = nullptr,
                 const InxResourceMeta *settings = nullptr, uint64_t admittedBytes = 0)
    {
        revision.reset();
        workingBytes = admittedBytes;
        planningError.clear();
        source = std::make_unique<AssetSource>(path);
        auto &input = *source->OpenedFile();
        revision = input.InspectRevision();
        if (expected && !(*revision == *expected))
            throw std::runtime_error("texture source changed before cook: " + path);
        if (revision->data.size != source->Size() ||
            revision->data.size > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("texture source exceeds decoder limits: " + path);
        if (!workingBytes && settings && boundedProjectRoot && TextureDecoder::IsRasterSource(path)) {
            try {
                auto options = *settings;
                options.AddMetadata("resource_type", ResourceType::Texture);
                TextureImporter::ApplyDefaultSettings(options);
                ApplyPluginPageTextureMetadata(options, path, *boundedProjectRoot);
                workingBytes = TextureDecoder::PlanSourceStorage(*source, options);
            } catch (const std::invalid_argument &exception) {
                planningError = Utf8Diagnostic(exception.what());
            }
        }
        if (planningError.empty()) {
            if (workingBytes)
                source->BeginSequentialRead(workingBytes);
            else if (!storage)
                (void)source->Bytes();
            else
                throw std::runtime_error("texture import options changed after storage admission");
        }
        if (!(input.InspectRevision() == *revision))
            throw std::runtime_error("texture source changed during capture: " + path);
        if (!workingBytes && planningError.empty())
            source->CloseFile();
    }

    void OpenForCook(const std::string &path)
    {
        if (!planningError.empty())
            throw std::invalid_argument(planningError);
        if (workingBytes) {
            source->OpenSequentialRead();
            if (!(source->OpenedFile()->InspectRevision() == revision.value()))
                throw std::runtime_error("texture source changed before cook: " + path);
        } else {
            RequireCurrent(path);
        }
    }

    void RequireCurrent(const std::string &path) const
    {
        if (source && source->OpenedFile() && !(source->OpenedFile()->InspectRevision() == revision.value()))
            throw std::runtime_error("texture source changed during capture: " + path);
        RequireFileRevisionCurrent(path, revision.value());
    }
};

struct AssetDatabase::PendingWatcherImport
{
    TextureSourceSnapshot textureSource;
    WorkerMetadataPrepare metadata;
    WorkerImport worker;
    std::shared_ptr<const QuerySnapshot> snapshot;
    AssetMutationResult result;
    std::optional<AtomicFileState> committedMetadata;
    CachedFileState committedFiles;
    PathWriteScope writeScope;
    WatcherImportReady ready;
    WatcherImportFinished finished;
    std::unordered_set<std::string> artifactGuids;
    std::string outcome;
    bool writing = false;
    bool preparing = false;
    bool persisted = false;
    bool retrySourceFailure = false;
};

} // namespace infernux
