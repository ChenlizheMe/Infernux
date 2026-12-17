#include "ShaderAuthorProgramCache.h"
#include "SlangCompiler.h"
#include <algorithm>
#include <core/serialization/BinaryCodec.h>
#include <function/renderer/shader/ShaderTargetArchive.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetFormatRegistry.h>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <nlohmann/json.hpp>
#include <platform/filesystem/InxPath.h>
#include <system_error>
#include <unordered_map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace infernux
{
namespace
{
using namespace shader_target_archive;
constexpr std::string_view AuthorProgramMagic = "INXSAUTH2";

std::optional<std::string> ReadAuthorInput(const std::string &path)
{
    try {
        FileInput file(ToFsPath(path));
        const auto size = file.Size();
        std::string text;
        if (size > text.max_size())
            throw std::length_error("Shader source does not fit in a memory buffer: " + path);
        text.resize(static_cast<size_t>(size));
        file.Read(text.data(), text.size());
        return text;
    } catch (const std::system_error &error) {
        // A removed import is an observed absence and gets its diagnostic at the use site.
        if (error.code() == std::errc::no_such_file_or_directory)
            return std::nullopt;
        throw;
    }
}

std::optional<uint64_t> ReadAuthorInputRevision(const std::string &path)
{
    struct CachedRevision
    {
        uint64_t fileSize = 0;
        uint64_t writeStamp = 0;
        uint64_t revision = 0;
        bool virtualFile = false;
    };
    static std::mutex s_mutex;
    static std::unordered_map<std::string, CachedRevision> s_cache;

    const auto fsPath = ToFsPath(path);
    bool cacheable = false;
    bool fastStatDone = false;
    uint64_t fileSize = 0;
    uint64_t writeStamp = 0;
    std::optional<vfs::VfsOpenedFile> virtualFile;
    try {
        auto opened = vfs::VfsRegistry::Instance().Open(FromFsPath(fsPath.lexically_normal()));
        if (opened && std::dynamic_pointer_cast<const vfs::InxPackVfsMount>(opened->mount)) {
            virtualFile = std::move(opened);
            fileSize = virtualFile->stat.rawBytes;
            writeStamp = virtualFile->generation;
            cacheable = true;
            fastStatDone = true;
        }
    } catch (const std::invalid_argument &) {
        // Match FileInput's handling of ordinary host paths outside the VFS namespace.
    }
#ifdef _WIN32
    if (!fastStatDone) {
        WIN32_FILE_ATTRIBUTE_DATA attrData{};
        if (GetFileAttributesExW(fsPath.c_str(), GetFileExInfoStandard, &attrData)) {
            if ((attrData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
                return std::nullopt;
            if ((attrData.dwFileAttributes & (FILE_ATTRIBUTE_DEVICE | FILE_ATTRIBUTE_REPARSE_POINT)) == 0) {
                fileSize = (static_cast<uint64_t>(attrData.nFileSizeHigh) << 32) |
                           static_cast<uint64_t>(attrData.nFileSizeLow);
                writeStamp = (static_cast<uint64_t>(attrData.ftLastWriteTime.dwHighDateTime) << 32) |
                             static_cast<uint64_t>(attrData.ftLastWriteTime.dwLowDateTime);
                FILETIME nowFt{};
                GetSystemTimeAsFileTime(&nowFt);
                const uint64_t nowStamp =
                    (static_cast<uint64_t>(nowFt.dwHighDateTime) << 32) | static_cast<uint64_t>(nowFt.dwLowDateTime);
                cacheable = nowStamp > writeStamp && (nowStamp - writeStamp) > 500000ULL;
                fastStatDone = true;
            }
        } else {
            const DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND || err == ERROR_INVALID_NAME)
                return std::nullopt;
        }
    }
#endif
    if (!fastStatDone) {
        std::error_code ec;
        const auto status = std::filesystem::status(fsPath, ec);
        if (ec == std::errc::no_such_file_or_directory ||
            (std::filesystem::status_known(status) && !std::filesystem::exists(status)))
            return std::nullopt;
        if (!ec && std::filesystem::is_regular_file(status)) {
            const auto sz = std::filesystem::file_size(fsPath, ec);
            if (!ec) {
                const auto writeTime = std::filesystem::last_write_time(fsPath, ec);
                if (!ec) {
                    fileSize = static_cast<uint64_t>(sz);
                    writeStamp = static_cast<uint64_t>(writeTime.time_since_epoch().count());
                    const auto now = std::filesystem::file_time_type::clock::now();
                    cacheable = now > writeTime && (now - writeTime) > std::chrono::milliseconds(50);
                }
            }
        }
    }
    if (cacheable) {
        const std::lock_guard lock(s_mutex);
        const auto found = s_cache.find(path);
        if (found != s_cache.end() && found->second.fileSize == fileSize && found->second.writeStamp == writeStamp &&
            found->second.virtualFile == virtualFile.has_value())
            return found->second.revision;
    }
    // FileInput gives immutable package entries precedence over host files.
    // Validate that same opened mount generation; an OS stat cannot observe it.
    const auto source = [&]() -> std::optional<std::string> {
        if (!virtualFile)
            return ReadAuthorInput(path);
        std::string text;
        if (fileSize > text.max_size())
            throw std::length_error("Shader source does not fit in a memory buffer: " + path);
        text.resize(static_cast<size_t>(fileSize));
        if (virtualFile->ReadRange(0, reinterpret_cast<uint8_t *>(text.data()), text.size()) != text.size())
            throw std::runtime_error("Shader source ended before the requested range: " + path);
        return text;
    }();
    if (!source)
        return std::nullopt;
    const uint64_t revision = binary_codec::Fnv1a64(*source);
    if (cacheable) {
        const std::lock_guard lock(s_mutex);
        if (s_cache.size() >= 4096)
            s_cache.clear();
        s_cache[path] = {fileSize, writeStamp, revision, virtualFile.has_value()};
    }
    return revision;
}

const ShaderCacheInput *PathInput(const std::string &path, const std::vector<ShaderCacheInput> &inputs)
{
    if (path.empty())
        return nullptr;
    const auto key = LexicalFilesystemPathKey(NormalizePortablePath(path));
    const auto found = std::find_if(inputs.begin(), inputs.end(), [&](const auto &input) {
        return !input.path.empty() && LexicalFilesystemPathKey(NormalizePortablePath(input.path)) == key;
    });
    return found == inputs.end() ? nullptr : &*found;
}

using InputPaths = std::unordered_map<std::string, std::string>;

std::string RestoredPath(const std::string &id, const InputPaths &paths)
{
    const auto found = paths.find(id);
    if (found == paths.end() || found->second.empty())
        throw std::invalid_argument("shader author cache source identity is unavailable");
    return found->second;
}

std::string StoredSchema(const std::string &schema, const std::vector<ShaderCacheInput> &inputs)
{
    auto value = nlohmann::json::parse(schema);
    const auto vertex = value.find("vertex_source");
    if (vertex != value.end() && vertex->is_string())
        if (const auto *input = PathInput(vertex->get<std::string>(), inputs))
            *vertex = nlohmann::json{{"shader_cache_input", input->id}};
    return value.dump();
}

std::string RestoredSchema(const std::string &schema, const InputPaths &paths)
{
    auto value = nlohmann::json::parse(schema);
    const auto vertex = value.find("vertex_source");
    if (vertex != value.end() && vertex->is_object() && vertex->size() == 1 && vertex->contains("shader_cache_input"))
        *vertex = RestoredPath(vertex->at("shader_cache_input").get<std::string>(), paths);
    return value.dump();
}

void AppendDiagnostic(std::string &out, const ShaderDiagnostic &diagnostic, const std::vector<ShaderCacheInput> &inputs)
{
    AppendString(out, diagnostic.code);
    AppendString(out, diagnostic.severity);
    const auto *input = PathInput(diagnostic.path, inputs);
    binary_codec::AppendUnsigned(out, static_cast<uint8_t>(input != nullptr));
    AppendString(out, input ? input->id : diagnostic.path);
    AppendU32(out, diagnostic.line);
    AppendU32(out, diagnostic.column);
    AppendU32(out, diagnostic.endLine);
    AppendU32(out, diagnostic.endColumn);
    AppendString(out, diagnostic.message);
    AppendString(out, diagnostic.phase);
    AppendString(out, diagnostic.target);
}

ShaderDiagnostic ReadDiagnostic(Reader &in, const InputPaths &paths)
{
    ShaderDiagnostic diagnostic;
    diagnostic.code = in.ReadString();
    diagnostic.severity = in.ReadString();
    const auto sourceReference = in.ReadUnsigned<uint8_t>();
    if (sourceReference > 1)
        throw std::invalid_argument("shader author cache has an invalid source reference");
    diagnostic.path = in.ReadString();
    if (sourceReference)
        diagnostic.path = RestoredPath(diagnostic.path, paths);
    diagnostic.line = in.ReadU32();
    diagnostic.column = in.ReadU32();
    diagnostic.endLine = in.ReadU32();
    diagnostic.endColumn = in.ReadU32();
    diagnostic.message = in.ReadString();
    diagnostic.phase = in.ReadString();
    diagnostic.target = in.ReadString();
    return diagnostic;
}

std::optional<ShaderAuthorProgramRecord> DecodeProgram(const std::string &bytes, const InputPaths &paths)
{
    try {
        Reader in(bytes);
        // Older author payloads embedded cooker-machine paths. They must be
        // rebuilt; the shared cache envelope and target archive stay unchanged.
        if (in.ReadString(false) != AuthorProgramMagic)
            return std::nullopt;
        ShaderAuthorProgramRecord record;
        record.schema = RestoredSchema(in.ReadString(false), paths);
        record.dependencies = ReadVector<std::string>(in, [](Reader &source) { return source.ReadString(false); });
        auto compiled = std::make_shared<ShaderCompilation>();
        compiled->diagnostics =
            ReadVector<ShaderDiagnostic>(in, [&paths](Reader &source) { return ReadDiagnostic(source, paths); });
        compiled->targets = ReadVector<ShaderTargetCode>(
            in, [](Reader &source) { return DecodeShaderTarget(source.ReadString(false)); });
        if (!in.AtEnd() || compiled->targets.empty())
            return std::nullopt;
        record.compilation = std::move(compiled);
        return record;
    } catch (const std::invalid_argument &) {
        return std::nullopt;
    } catch (const nlohmann::json::exception &) {
        return std::nullopt;
    }
}
} // namespace

ShaderCodeTarget RuntimeShaderAuthorTarget() noexcept
{
#ifdef __EMSCRIPTEN__
    return ShaderCodeTarget::Wgsl;
#else
    return ShaderCodeTarget::SpirV;
#endif
}

namespace
{
ShaderAuthorSurfaceReader ProjectSurfaces(const AssetDatabase::ShaderCatalog &catalog)
{
    return [catalog,
            sources =
                std::shared_ptr<const ShaderAuthorSurfaceSources>{}]() mutable -> const ShaderAuthorSurfaceSources & {
        if (sources)
            return *sources;
        // The database already owns a stable, immutable asset index. Rebuild this
        // shader-only view once per index, shared by all actual ray consumers.
        struct Entry
        {
            std::weak_ptr<const AssetCatalogSnapshot> snapshot;
            std::shared_ptr<const ShaderAuthorSurfaceSources> sources;
        };
        static std::mutex mutex;
        static std::vector<Entry> cache;
        const auto snapshot = catalog.GetCatalogSnapshot();
        const std::lock_guard lock(mutex);
        cache.erase(
            std::remove_if(cache.begin(), cache.end(), [](const auto &entry) { return entry.snapshot.expired(); }),
            cache.end());
        for (const auto &entry : cache)
            if (entry.snapshot.lock() == snapshot) {
                sources = entry.sources;
                return *sources;
            }
        auto result = std::make_shared<ShaderAuthorSurfaceSources>();
        for (const auto &[guid, path] : snapshot->GetRaySurfaceSources()) {
            std::string relative;
            if (!TryMakeRelativeFilesystemPath(path, catalog.GetProjectRoot(), relative))
                continue;
            constexpr std::string_view cookedPrefix = "Library/Artifacts/Blob/";
            if (relative.compare(0, cookedPrefix.size(), cookedPrefix) == 0)
                relative.erase(0, cookedPrefix.size());
            if (relative.compare(0, 7, "Assets/") == 0 || relative.compare(0, 9, "Packages/") == 0)
                result->emplace_back(guid, path);
        }
        std::sort(result->begin(), result->end());
        sources = std::move(result);
        cache.push_back({snapshot, sources});
        return *sources;
    };
}
} // namespace

ShaderAuthorSurfaceReader ShaderProjectSurfaceReader(const AssetDatabase &database)
{
    return ProjectSurfaces(database.CaptureShaderCatalog());
}

void ShaderAuthorObservations::AddInputs(const std::vector<ShaderCacheInput> &inputs)
{
    for (const auto &input : inputs)
        files.emplace_back(input.path, input.revision);
}

void ShaderAuthorObservations::Append(const ShaderAuthorObservations &other)
{
    files.insert(files.end(), other.files.begin(), other.files.end());
    ids.insert(ids.end(), other.ids.begin(), other.ids.end());
    if (other.surfaces)
        surfaces = other.surfaces;
}

ShaderAuthorObservationValidator::ShaderAuthorObservationValidator(const AssetDatabase &database)
    : ShaderAuthorObservationValidator(database.CaptureShaderCatalog())
{
}

ShaderAuthorObservationValidator::ShaderAuthorObservationValidator(AssetDatabase::ShaderCatalog catalog)
    : m_catalog(std::move(catalog)), m_surfaces(ProjectSurfaces(m_catalog))
{
}

bool ShaderAuthorObservationValidator::IsCurrent(const ShaderAuthorObservations &observed)
{
    for (const auto &[path, revision] : observed.files) {
        const auto [found, inserted] = m_files.try_emplace(path);
        if (inserted)
            found->second = ReadAuthorInputRevision(path);
        if (found->second != revision)
            return false;
    }
    if (observed.surfaces && m_surfaces() != *observed.surfaces)
        return false;
    for (const auto &[id, stage, expectedPath] : observed.ids) {
        std::optional<std::string> path;
        try {
            path = m_catalog.FindShaderPathById(id, stage);
        } catch (const std::invalid_argument &) {
            // An ambiguous registration is distinct from an unregistered ID.
        }
        if (path != expectedPath)
            return false;
    }
    return true;
}

std::string ShaderAuthorProgramSelection(std::string_view authorGuid, std::string_view vertexGuid,
                                         ShaderCodeTarget target)
{
    std::string selection(SlangCompiler::GetAuthorContract());
    shader_target_archive::AppendString(selection, authorGuid);
    shader_target_archive::AppendString(selection, vertexGuid);
    shader_target_archive::AppendEnum(selection, target);
    return selection;
}

namespace
{
std::string ShaderAuthorInputId(const AssetDatabase::ShaderCatalog &database, const std::string &path)
{
    const auto guid = database.GetGuidFromPath(path);
    std::string relative;
    if (TryMakeRelativeFilesystemPath(path, database.GetProjectRoot(), relative)) {
        if (guid.empty())
            return "path:" + relative;
        // GameBuilder retains authored namespaces below the cooked blob directory.
        constexpr std::string_view cookedPrefix = "Library/Artifacts/Blob/";
        if (relative.compare(0, cookedPrefix.size(), cookedPrefix) == 0)
            relative.erase(0, cookedPrefix.size());
        // Moving an author with the same GUID can change its relative imports.
        // Project and package paths survive the cook. Engine built-ins instead
        // have a different installation directory on each platform.
        if (relative.compare(0, 7, "Assets/") == 0 || relative.compare(0, 9, "Packages/") == 0)
            return guid + "@" + relative;
    }
    return guid;
}

std::vector<std::string> ShaderAuthorDependencies(const AssetDatabase::ShaderCatalog &database,
                                                  const std::vector<ShaderCacheInput> &inputs)
{
    // Several authored files can contribute to one generated Slang module.
    // The first recorded input owns the program and cannot be its own dependency.
    std::vector<std::string> dependencies;
    for (size_t i = 1; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        if (input.id != inputs.front().id && asset_formats::FindShaderSourceKind(input.path)) {
            auto guid = database.GetGuidFromPath(input.path);
            if (!guid.empty())
                dependencies.push_back(std::move(guid));
        }
    }
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
    return dependencies;
}

std::optional<ShaderAuthorProgramRecord>
FindProgram(const AssetDatabase::ShaderCatalog &database, std::string_view selection,
                        const ShaderAuthorSurfaceReader &surfaces, const std::vector<ShaderCacheInput> &loadedInputs,
                        std::vector<ShaderCacheInput> *matchedInputs, const std::string &buildCache)
{
    const auto &project = database.GetProjectRoot();
    if (project.empty())
        return std::nullopt;
    std::unordered_map<std::string, std::optional<uint64_t>> revisions;
    InputPaths paths;
    for (const auto &input : loadedInputs) {
        revisions.emplace(input.id, input.revision);
        if (!input.path.empty())
            paths.emplace(input.id, input.path);
    }
    std::vector<ShaderCacheInput> verified;
    const auto revision = [&](const std::string &id) -> std::optional<uint64_t> {
        auto [it, inserted] = revisions.try_emplace(id);
        if (inserted || paths.find(id) == paths.end()) {
            const auto location = id.find('@');
            const bool byPath = id.compare(0, 5, "path:") == 0;
            std::string relative;
            if (byPath && !TryNormalizePortableRelativePath(id.substr(5), relative))
                return std::nullopt;
            const auto path = byPath ? FromFsPath(ToFsPath(project) / ToFsPath(relative))
                                     : database.GetPathFromGuid(id.substr(0, location));
            if (!byPath && location != std::string::npos && (path.empty() || ShaderAuthorInputId(database, path) != id))
                return std::nullopt;
            if (!path.empty()) {
                paths.emplace(id, path);
                if (inserted)
                    it->second = ReadAuthorInputRevision(path);
            }
        }
        if (it->second)
            verified.push_back({id, *it->second, paths[id]});
        return it->second;
    };
    for (const auto &root : {buildCache.empty() ? ProjectCacheDirectory(project) : buildCache,
                             FromFsPath(ToFsPath(project) / "Library")}) {
        verified.clear();
        auto bytes = ReadShaderProgramCache(root, selection, revision);
        if (bytes) {
            // Only dependencies proven by this exact envelope can restore a
            // source reference, including inputs needed only by diagnostics.
            InputPaths verifiedPaths;
            for (const auto &input : verified)
                verifiedPaths.emplace(input.id, input.path);
            if (auto record = DecodeProgram(*bytes, verifiedPaths)) {
                const auto schema = nlohmann::json::parse(record->schema);
                const auto catalog = schema.find("ray_surface_catalog");
                if (catalog != schema.end() && catalog->is_array()) {
                    const auto &current = surfaces();
                    bool same = catalog->size() == current.size();
                    for (size_t i = 0; same && i < current.size(); ++i)
                        same = catalog->at(i).get<std::string>() == current[i].first;
                    if (!same)
                        continue;
                }

                if (matchedInputs)
                    *matchedInputs = std::move(verified);
                return record;
            }
        }
    }
    return std::nullopt;
}

FrozenShaderAuthorProgram PrepareProgram(const AssetDatabase::ShaderCatalog &database,
                                         const ShaderSourceModule &source, const ShaderSourceModule &vertex,
                                         ShaderCodeTarget target, const std::string &buildCache,
                                         ShaderAuthorObservations *observed)
{
    FrozenShaderAuthorProgram program;
    program.target = target;
    const auto catalogSurfaces = ProjectSurfaces(database);
    const auto surfaces = [&]() -> const ShaderAuthorSurfaceSources & {
        const auto &sources = catalogSurfaces();
        if (observed && !observed->surfaces)
            observed->surfaces = sources;
        return sources;
    };
    const auto vertexGuid = vertex.path.empty() ? std::string{} : database.GetGuidFromPath(vertex.path);
    program.selection = ShaderAuthorProgramSelection(database.GetGuidFromPath(source.path), vertexGuid, target);
    const auto capture = [&](const std::string &path, const std::string &text) {
        program.inputs.push_back(MakeShaderCacheInput(ShaderAuthorInputId(database, path), text, path));
    };
    capture(source.path, source.source);
    if (!vertex.path.empty())
        capture(vertex.path, vertex.source);
    if (auto cached = FindProgram(database, program.selection, surfaces, program.inputs, &program.inputs, buildCache)) {
        program.record = std::move(*cached);
        return program;
    }
    const auto read = [&](const std::string &path) -> std::optional<std::string> {
        auto text = ReadAuthorInput(path);
        if (!text) {
            if (observed)
                observed->files.emplace_back(path, std::nullopt);
            return std::nullopt;
        }
        capture(path, *text);
        if (observed)
            observed->files.emplace_back(path, program.inputs.back().revision);
        return text;
    };
    const auto resolveId = [&](const std::string &id, const std::string &stage) {
        std::string path;
        try {
            path = database.FindShaderPathById(id, stage);
        } catch (const std::invalid_argument &) {
            if (observed)
                observed->ids.emplace_back(id, stage, std::nullopt);
            throw;
        }
        if (observed)
            observed->ids.emplace_back(id, stage, path);
        return path;
    };
    program.generated = SlangCompiler::Get().PrepareAuthorSource(source, read, ShaderAuthorPhase::Program, vertex,
                                                                 surfaces, resolveId);
    program.record.schema = program.generated.schema;
    program.record.dependencies = ShaderAuthorDependencies(database, program.inputs);
    return program;
}
} // namespace

std::optional<ShaderAuthorProgramRecord>
FindShaderAuthorProgram(const AssetDatabase &database, std::string_view selection,
                        const ShaderAuthorSurfaceReader &surfaces, const std::vector<ShaderCacheInput> &loadedInputs,
                        std::vector<ShaderCacheInput> *matchedInputs, const std::string &buildCache)
{
    return FindProgram(database.CaptureShaderCatalog(), selection, surfaces, loadedInputs, matchedInputs, buildCache);
}

FrozenShaderAuthorProgram FreezeShaderAuthorProgram(const AssetDatabase &database, const ShaderSourceModule &source,
                                                    const ShaderSourceModule &vertex, ShaderCodeTarget target,
                                                    const std::string &buildCache)
{
    return PrepareProgram(database.CaptureShaderCatalog(), source, vertex, target, buildCache, nullptr);
}

FrozenShaderAuthorProgram FreezeShaderAuthorProgram(const AssetDatabase::ShaderCatalog &catalog,
                                                    const ShaderSourceModule &source, const ShaderSourceModule &vertex,
                                                    ShaderAuthorObservations &observed)
{
    return PrepareProgram(catalog, source, vertex, RuntimeShaderAuthorTarget(), {}, &observed);
}

bool FrozenShaderAuthorProgram::Compile()
{
    if (record.compilation)
        return false;
    record.compilation =
        std::make_shared<const ShaderCompilation>(SlangCompiler::Get().CompileAuthorProgram(generated, {target}));
    return true;
}

bool FrozenShaderAuthorProgram::Store(const std::string &directory) const
{
    return StoreShaderAuthorProgram(directory, selection, inputs, record);
}

bool StoreShaderAuthorProgram(const std::string &cacheDirectory, std::string_view selection,
                              const std::vector<ShaderCacheInput> &inputs, const ShaderAuthorProgramRecord &record)
{
    using namespace shader_target_archive;
    if (inputs.empty() || std::any_of(inputs.begin(), inputs.end(), [](const auto &input) { return input.id.empty(); }))
        return false;
    std::string out;
    AppendString(out, AuthorProgramMagic);
    AppendString(out, StoredSchema(record.schema, inputs));
    AppendVector(out, record.dependencies, [](auto &bytes, const auto &id) { AppendString(bytes, id); });
    AppendVector(out, record.compilation->diagnostics,
                 [&inputs](auto &bytes, const auto &diagnostic) { AppendDiagnostic(bytes, diagnostic, inputs); });
    AppendVector(out, record.compilation->targets,
                 [](auto &bytes, const auto &target) { AppendString(bytes, EncodeShaderTarget(target)); });
    return WriteShaderProgramCache(cacheDirectory, selection, inputs, out);
}
} // namespace infernux
