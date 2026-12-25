#include "Infernux.h"

#include <core/serialization/BinaryCodec.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/resources/ShaderAsset/ShaderAuthorMaterial.h>
#include <function/resources/ShaderAsset/ShaderAuthorMetadata.h>
#include <function/resources/ShaderAsset/ShaderAuthorProgramCache.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <filesystem>
#include <mutex>
#include <platform/filesystem/InxPath.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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
struct AuthorFileStat
{
    bool exists = false;
    bool cacheable = false;
    bool virtualFile = false;
    uint64_t fileSize = 0;
    uint64_t writeStamp = 0;
};

struct CachedAuthorText
{
    uint64_t fileSize = 0;
    uint64_t writeStamp = 0;
    bool virtualFile = false;
    std::string text;
};

std::mutex &AuthorTextCacheMutex()
{
    static std::mutex s_mutex;
    return s_mutex;
}

std::unordered_map<std::string, CachedAuthorText> &AuthorTextCache()
{
    static std::unordered_map<std::string, CachedAuthorText> s_cache;
    return s_cache;
}

AuthorFileStat StatAuthorFile(const std::string &path)
{
    AuthorFileStat result{};
    if (path.empty())
        return result;
    const auto fsPath = ToFsPath(path);
    try {
        const auto opened = vfs::VfsRegistry::Instance().Open(FromFsPath(fsPath.lexically_normal()));
        if (opened && std::dynamic_pointer_cast<const vfs::InxPackVfsMount>(opened->mount)) {
            result.exists = true;
            result.cacheable = opened->stat.rawBytes <= (512u * 1024u);
            result.virtualFile = true;
            result.fileSize = opened->stat.rawBytes;
            result.writeStamp = opened->generation;
            return result;
        }
    } catch (const std::invalid_argument &) {
        // FileInput also permits ordinary host filenames outside the VFS namespace.
    }
    bool fastStatDone = false;
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA attrData{};
    if (GetFileAttributesExW(fsPath.c_str(), GetFileExInfoStandard, &attrData)) {
        if ((attrData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
            return result;
        if ((attrData.dwFileAttributes & (FILE_ATTRIBUTE_DEVICE | FILE_ATTRIBUTE_REPARSE_POINT)) == 0) {
            result.exists = true;
            result.fileSize =
                (static_cast<uint64_t>(attrData.nFileSizeHigh) << 32) | static_cast<uint64_t>(attrData.nFileSizeLow);
            result.writeStamp = (static_cast<uint64_t>(attrData.ftLastWriteTime.dwHighDateTime) << 32) |
                                static_cast<uint64_t>(attrData.ftLastWriteTime.dwLowDateTime);
            if (result.fileSize <= (512u * 1024u)) {
                FILETIME nowFt{};
                GetSystemTimeAsFileTime(&nowFt);
                const uint64_t nowStamp =
                    (static_cast<uint64_t>(nowFt.dwHighDateTime) << 32) | static_cast<uint64_t>(nowFt.dwLowDateTime);
                result.cacheable = nowStamp > result.writeStamp && (nowStamp - result.writeStamp) > 500000ULL;
            }
            fastStatDone = true;
        }
    } else {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND || err == ERROR_INVALID_NAME)
            return result;
    }
#endif
    if (!fastStatDone) {
        std::error_code ec;
        const auto status = std::filesystem::status(fsPath, ec);
        if (!ec && std::filesystem::is_regular_file(status)) {
            result.exists = true;
            const auto sz = std::filesystem::file_size(fsPath, ec);
            if (!ec && sz <= (512u * 1024u)) {
                const auto writeTime = std::filesystem::last_write_time(fsPath, ec);
                if (!ec) {
                    result.fileSize = static_cast<uint64_t>(sz);
                    result.writeStamp = static_cast<uint64_t>(writeTime.time_since_epoch().count());
                    const auto now = std::filesystem::file_time_type::clock::now();
                    result.cacheable = now > writeTime && (now - writeTime) > std::chrono::milliseconds(50);
                }
            }
        }
    }
    return result;
}

std::optional<std::string> TryReadCachedAuthorText(const std::string &path, const AuthorFileStat &stat)
{
    if (!stat.exists || !stat.cacheable)
        return std::nullopt;
    const std::lock_guard lock(AuthorTextCacheMutex());
    auto &cache = AuthorTextCache();
    const auto found = cache.find(path);
    if (found != cache.end() && found->second.fileSize == stat.fileSize &&
        found->second.writeStamp == stat.writeStamp && found->second.virtualFile == stat.virtualFile)
        return found->second.text;
    return std::nullopt;
}

std::optional<std::string> ReadAuthorTextWithStat(const std::string &path, const AuthorFileStat &stat)
{
    if (auto cached = TryReadCachedAuthorText(path, stat))
        return cached;
    std::vector<char> bytes;
    if (!AssetDatabase::ReadFile(path, bytes))
        return std::nullopt;
    std::string text(bytes.begin(), bytes.end());
    if (stat.cacheable) {
        const std::lock_guard lock(AuthorTextCacheMutex());
        auto &cache = AuthorTextCache();
        if (cache.size() >= 1024)
            cache.clear();
        cache[path] = {stat.fileSize, stat.writeStamp, stat.virtualFile, text};
    }
    return text;
}

std::optional<std::string> ReadAuthorText(const std::string &path)
{
    const auto stat = StatAuthorFile(path);
    if (!stat.exists && !path.empty()) {
        std::vector<char> bytes;
        if (!AssetDatabase::ReadFile(path, bytes))
            return std::nullopt;
        return std::string(bytes.begin(), bytes.end());
    }
    return ReadAuthorTextWithStat(path, stat);
}

} // namespace

struct LinkedShaderProgramLoadTicket::SourceIdentity
{
    struct Input
    {
        std::string guid;
        std::string path;
        std::shared_ptr<const InxResourceMeta> metadata;

        bool operator==(const Input &other) const noexcept
        {
            return guid == other.guid && path == other.path && metadata == other.metadata;
        }
    };

    mutable uint64_t sourceStamp = binary_codec::Fnv1a64Basis;
    uint64_t statStamp = binary_codec::Fnv1a64Basis;
    mutable bool stampResolved = true;
    std::array<Input, 2> inputs;
    mutable std::vector<std::weak_ptr<State>> pending;
    mutable std::shared_ptr<const ShaderAuthorObservations> accepted;
    mutable bool acceptedUi = false;

    void Track(const std::shared_ptr<State> &state) const;
    void Retire() const;

    bool operator==(const SourceIdentity &other) const noexcept
    {
        if (inputs != other.inputs)
            return false;
        if (stampResolved && other.stampResolved)
            return sourceStamp == other.sourceStamp;
        return statStamp == other.statStamp;
    }
};

struct LinkedShaderProgramLoadTicket::State
{
    struct Asset
    {
        std::string guid;
        std::string stageName;
        AuthorFileStat fileStat;
        bool needsDiskRead = false;
        ShaderSourceModule source;
        std::once_flag prepareOnce;
        std::once_flag compileOnce;
        std::optional<FrozenShaderAuthorProgram> author;
        ShaderAuthorObservations observed;
        std::shared_ptr<ShaderAsset> compiled;
        bool published = false;
    };
    struct Work
    {
        ShaderStagePair stages;
        std::shared_ptr<Asset> fragment;
        std::shared_ptr<Asset> vertex;
        ShaderRenderMeta renderMeta;
        std::shared_ptr<const SourceIdentity> identity;
        ShaderAuthorObservations observed;
        ShaderProgramArtifact program;
        std::shared_ptr<void> preparedDeviceProgram;
        std::exception_ptr failure;
        bool ui = false;
        bool prepareMaterialDefaults = false;
    };
    struct MaterialBinding
    {
        std::string guid;
        ShaderAssetReference vertex;
        ShaderAssetReference fragment;
        std::shared_ptr<AssetLoadTicket> ticket;
        std::optional<PreparedMaterialLoad> prepared;
    };
    std::vector<Work> work;
    std::vector<std::shared_ptr<Asset>> assets;
    std::vector<std::shared_ptr<const ShaderAuthorObservations>> cached;
    std::vector<std::pair<ShaderStagePair, std::shared_ptr<const SourceIdentity>>> sources;
    std::vector<MaterialBinding> materials;
    std::string cacheDirectory;
    const Infernux *owner = nullptr;
    InxRenderer *renderer = nullptr;
    const AssetDatabase *database = nullptr;
    std::optional<AssetDatabase::ShaderCatalog> catalog;
    ShaderAuthorObservations sourceReads;
    uint64_t checkedAssetGeneration = 0;
    size_t commitCursor = 0;
    bool completeObservationsValidated = false;
    JobHandle job;
    std::exception_ptr failure;
    std::thread::id ownerThread;
    std::thread::id producerThread;
    std::atomic<bool> cancelRequested{false};
    bool committed = false;
    bool superseded = false;

    [[nodiscard]] bool Canceled() const noexcept
    {
        return cancelRequested.load(std::memory_order_acquire);
    }

    FrozenShaderAuthorProgram &PrepareAsset(Asset &asset);
    void CompileAsset(Asset &asset);
    void CompileMaterial(Work &item);
    void Compile();

    void Supersede()
    {
        superseded = true;
        cancelRequested.store(true, std::memory_order_release);
        job.Cancel();
    }
};

FrozenShaderAuthorProgram &LinkedShaderProgramLoadTicket::State::PrepareAsset(Asset &asset)
{
    std::call_once(asset.prepareOnce, [&] {
        asset.author = FreezeShaderAuthorProgram(*catalog, asset.source, {}, asset.observed);
        asset.observed.AddInputs(asset.author->inputs);
    });
    return *asset.author;
}

void LinkedShaderProgramLoadTicket::State::CompileAsset(Asset &asset)
{
    std::call_once(asset.compileOnce, [&] {
        auto &author = PrepareAsset(asset);
        if (Canceled())
            return;
        const bool compiled = author.Compile();
        asset.compiled = ShaderLoader::RestoreAuthorAsset(asset.source, asset.guid, author.record);
        if (compiled)
            author.Store(cacheDirectory);
    });
}

void LinkedShaderProgramLoadTicket::State::CompileMaterial(Work &item)
{
    if (item.failure)
        std::rethrow_exception(item.failure);
    std::optional<FrozenShaderAuthorProgram> pair;
    if (item.vertex) {
        auto source = item.fragment->source;
        auto vertex = item.vertex->source;
        source.name = "material_" + item.stages.fragmentKey;
        vertex.name = "vertex_" + item.stages.vertexKey;
        pair = FreezeShaderAuthorProgram(*catalog, source, vertex, item.observed);
        item.observed.AddInputs(pair->inputs);
    }
    auto &author = pair ? *pair : PrepareAsset(*item.fragment);
    const auto schema = nlohmann::json::parse(author.record.schema);
    const auto domain = schema.at("domain").get<std::string>();
    item.ui = domain == "screen_ui" || domain == "world_ui";
    if (item.ui) {
        if (item.prepareMaterialDefaults) {
            CompileAsset(*item.fragment);
            if (Canceled())
                return;
            item.fragment->compiled->materialPrograms->entries[item.stages.vertexKey] =
                ShaderLoader::LinkAuthorMaterial(*item.fragment->compiled, nullptr, item.stages);
        }
        // UI owns its separate pipeline publication. Keep the source receipt
        // so a scene that contains it need not lower it again on Play.
        item.observed.Append(item.fragment->observed);
        return;
    }
    if (domain != "mesh" && domain != "particle")
        throw std::invalid_argument("Material fragment must declare a mesh or particle shader: " +
                                    item.fragment->source.path);
    if (domain == "particle" && !item.stages.vertexKey.empty())
        throw std::invalid_argument(
            "Particle geometry is provided by its output; remove the material vertex selection: " +
            item.fragment->source.path);
    item.renderMeta = ReadShaderAuthorRenderMeta(schema.at("info"));
    if (Canceled())
        return;
    CompileAsset(*item.fragment);
    if (Canceled())
        return;
    item.observed.Append(item.fragment->observed);
    auto preparation = std::make_shared<ShaderMaterialPreparation>();
    if (pair) {
        CompileAsset(*item.vertex);
        if (Canceled())
            return;
        item.observed.Append(item.vertex->observed);
        const bool compiled = pair->Compile();
        const auto linked = ShaderLoader::LinkAuthorMaterial(*item.fragment->compiled, item.vertex->compiled.get(),
                                                             item.stages, &pair->record);
        if (compiled)
            pair->Store(cacheDirectory);
        item.program = *linked->program;
        preparation->vertex = linked->vertex;
    } else {
        item.program = *item.fragment->compiled->materialProgram;
        item.program.key.stages = item.stages;
    }
    preparation->program = std::make_shared<const ShaderProgramArtifact>(item.program);
    item.fragment->compiled->materialPrograms->entries[item.stages.vertexKey] = std::move(preparation);
    if (!Canceled() && renderer)
        item.preparedDeviceProgram = renderer->PrepareShaderProgramOnWorker(item.program);
}

void LinkedShaderProgramLoadTicket::State::Compile()
{
    producerThread = std::this_thread::get_id();
    try {
        for (const auto &asset : assets) {
            if (Canceled())
                return;
            if (asset && asset->needsDiskRead) {
                auto text = ReadAuthorTextWithStat(asset->source.path, asset->fileStat);
                if (!text) {
                    asset->observed.files.emplace_back(asset->source.path, std::nullopt);
                    throw std::invalid_argument(std::string("Material ") + asset->stageName +
                                                " source is unavailable: " + asset->source.path);
                }
                const auto revision = binary_codec::Fnv1a64(*text);
                asset->source.source = std::move(*text);
                asset->observed.files.emplace_back(asset->source.path, revision);
                asset->needsDiskRead = false;
            }
        }
        // A fragment owns its mutable vertex-pair cache. Keep its selections
        // ordered, while unrelated fragments use the existing compiler workers.
        // Vertex assets can be shared across these groups; the Asset guards
        // prepare and compile each snapshot once before owner publication.
        std::vector<std::vector<size_t>> groups;
        std::unordered_map<const Asset *, size_t> fragments;
        for (size_t index = 0; index < work.size(); ++index) {
            const auto [entry, inserted] = fragments.try_emplace(work[index].fragment.get(), groups.size());
            if (inserted)
                groups.emplace_back();
            groups[entry->second].push_back(index);
        }
        const auto compileGroup = [&](const std::vector<size_t> &indices) {
            for (const auto index : indices) {
                if (Canceled())
                    return;
                try {
                    CompileMaterial(work[index]);
                } catch (...) {
                    work[index].failure = std::current_exception();
                    return;
                }
            }
        };
        if (groups.size() > 1 && JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
            auto &jobs = JobSystem::Get();
            std::vector<JobHandle> pending;
            pending.reserve(groups.size());
            try {
                for (const auto &group : groups)
                    pending.push_back(jobs.Schedule([&, indices = &group] { compileGroup(*indices); }, JobDomain::Asset,
                                                    JobPriority::Normal, JobAffinity::WorkerOnly));
            } catch (...) {
                failure = std::current_exception();
            }
            // Help only these dependencies and release the parent's domain
            // permit. Even a pool occupied by scene tickets can run their
            // compiler groups, and cancellation cannot leave a child using us.
            for (const auto &pendingGroup : pending)
                jobs.WaitDependency(pendingGroup);
        } else {
            for (const auto &group : groups)
                compileGroup(group);
        }
        for (const auto &item : work)
            if (item.failure)
                std::rethrow_exception(item.failure);
    } catch (...) {
        failure = std::current_exception();
    }
}

void LinkedShaderProgramLoadTicket::SourceIdentity::Track(const std::shared_ptr<State> &state) const
{
    pending.erase(std::remove_if(pending.begin(), pending.end(),
                                 [](const auto &ticket) {
                                     const auto owner = ticket.lock();
                                     return !owner || owner->job.IsComplete();
                                 }),
                  pending.end());
    pending.push_back(state);
}

void LinkedShaderProgramLoadTicket::SourceIdentity::Retire() const
{
    for (const auto &ticket : pending)
        if (auto state = ticket.lock(); state && !state->committed)
            state->Supersede();
    pending.clear();
}

bool LinkedShaderProgramLoadTicket::IsComplete() const noexcept
{
    return !m_state || !m_state->job.IsValid() || m_state->job.IsComplete();
}

bool LinkedShaderProgramLoadTicket::IsCommitted() const noexcept
{
    return m_state && m_state->committed;
}

bool LinkedShaderProgramLoadTicket::IsSuperseded() const noexcept
{
    return m_state && m_state->superseded;
}

bool LinkedShaderProgramLoadTicket::WasProducedOnWorker() const noexcept
{
    return IsComplete() && m_state && m_state->producerThread != std::thread::id{} &&
           m_state->producerThread != m_state->ownerThread;
}

bool LinkedShaderProgramLoadTicket::Cancel() noexcept
{
    if (!m_state)
        return false;
    m_state->cancelRequested.store(true, std::memory_order_release);
    return !m_state->job.IsValid() || m_state->job.Cancel();
}

void Infernux::DrainShaderPreparations()
{
    for (auto &[stages, identity] : m_linkedShaderPreparations) {
        if (!identity)
            continue;
        for (const auto &weakState : identity->pending) {
            if (auto state = weakState.lock()) {
                state->Supersede();
                if (state->job.IsValid() && JobSystem::IsAvailable())
                    JobSystem::Get().WaitPassiveCompletion(state->job);
                for (auto &item : state->work)
                    item.preparedDeviceProgram.reset();
            }
        }
        identity->pending.clear();
    }
    m_linkedShaderPreparations.clear();
}

void Infernux::RetireShaderPreparations(const std::vector<std::string> &sourcePaths)
{
    const std::unordered_set<std::string> changed(sourcePaths.begin(), sourcePaths.end());
    for (auto entry = m_linkedShaderPreparations.begin(); entry != m_linkedShaderPreparations.end();) {
        const auto &inputs = entry->second->inputs;
        const auto matchesInput = [&](const auto &input) { return changed.count(input.path); };
        const auto matchesFile = [&](const auto &file) { return changed.count(file.first); };
        const auto &accepted = entry->second->accepted;
        if (std::any_of(inputs.begin(), inputs.end(), matchesInput) ||
            (accepted && std::any_of(accepted->files.begin(), accepted->files.end(), matchesFile))) {
            entry->second->Retire();
            entry = m_linkedShaderPreparations.erase(entry);
        } else {
            ++entry;
        }
    }
}

std::shared_ptr<LinkedShaderProgramLoadTicket>
Infernux::BeginPrepareLinkedShaderPrograms(const std::vector<std::string> &materialGuids,
                                           const std::vector<std::shared_ptr<AssetLoadTicket>> &materialTickets,
                                           const std::vector<std::pair<std::string, std::string>> &shaderPairs)
{
    auto ticket = std::make_shared<LinkedShaderProgramLoadTicket>();
    ticket->m_state = std::make_shared<LinkedShaderProgramLoadTicket::State>();
    auto state = ticket->m_state;
    state->ownerThread = std::this_thread::get_id();
    state->owner = this;
    state->renderer = m_renderer.get();
    auto *database = GetAssetDatabase();
    state->database = database;
    if (!m_renderer || !database)
        return ticket;
    state->checkedAssetGeneration = database->GetQueryGeneration();
    state->cacheDirectory = ProjectCacheDirectory(database->GetProjectRoot());
    state->catalog = database->CaptureShaderCatalog();
    ShaderAuthorObservationValidator validate(*state->catalog);

    // A catalog GUID is already an exact identity. Resolving its virtual path
    // through the host filesystem again costs a directory walk per lookup.
    using Input = LinkedShaderProgramLoadTicket::SourceIdentity::Input;
    const auto resolveStage = [&](const ShaderAssetReference &reference, const char *stage) {
        Input input;
        if (!reference.guid.empty()) {
            input.guid = reference.guid;
            input.path = state->catalog->GetPathFromGuid(input.guid);
        } else if (reference.pathHint.empty()) {
            try {
                input.path = state->catalog->FindShaderPathById(reference.shaderId, stage);
            } catch (const std::invalid_argument &) {
                state->sourceReads.ids.emplace_back(reference.shaderId, stage, std::nullopt);
                throw;
            }
            state->sourceReads.ids.emplace_back(reference.shaderId, stage, input.path);
            if (!input.path.empty())
                input.guid = state->catalog->GetGuidFromPath(input.path);
        }
        if (!input.guid.empty())
            input.metadata = database->GetMetaByGuid(input.guid);
        return input;
    };
    std::unordered_map<std::string, std::shared_ptr<LinkedShaderProgramLoadTicket::State::Asset>> snapshots;
    const auto freeze = [&](const Input &input, const char *stage) {
        const auto &path = input.path;
        const auto found = snapshots.find(path);
        if (found != snapshots.end())
            return found->second;
        if (path.empty())
            throw std::invalid_argument(std::string("Material ") + stage + " source is unavailable: " + path);
        const auto stat = StatAuthorFile(path);
        if (stat.exists && stat.cacheable) {
            if (auto cachedText = TryReadCachedAuthorText(path, stat)) {
                auto asset = std::make_shared<LinkedShaderProgramLoadTicket::State::Asset>();
                asset->guid = input.guid;
                asset->stageName = stage;
                asset->fileStat = stat;
                const auto revision = binary_codec::Fnv1a64(*cachedText);
                asset->source = {"asset_" + asset->guid, path, std::move(*cachedText)};
                state->sourceReads.files.emplace_back(path, revision);
                snapshots.emplace(path, asset);
                state->assets.push_back(asset);
                return asset;
            }
            auto asset = std::make_shared<LinkedShaderProgramLoadTicket::State::Asset>();
            asset->guid = input.guid;
            asset->stageName = stage;
            asset->fileStat = stat;
            asset->needsDiskRead = true;
            asset->source = {"asset_" + asset->guid, path, {}};
            snapshots.emplace(path, asset);
            state->assets.push_back(asset);
            return asset;
        }
        auto text = ReadAuthorTextWithStat(path, stat);
        if (!text) {
            state->sourceReads.files.emplace_back(path, std::nullopt);
            throw std::invalid_argument(std::string("Material ") + stage + " source is unavailable: " + path);
        }
        auto asset = std::make_shared<LinkedShaderProgramLoadTicket::State::Asset>();
        asset->guid = input.guid;
        asset->stageName = stage;
        asset->fileStat = stat;
        const auto revision = binary_codec::Fnv1a64(*text);
        asset->source = {"asset_" + asset->guid, path, std::move(*text)};
        state->sourceReads.files.emplace_back(path, revision);
        snapshots.emplace(path, asset);
        state->assets.push_back(asset);
        return asset;
    };
    std::unordered_set<ShaderStagePair, ShaderStagePairHash> scheduled;
    auto &registry = AssetRegistry::Instance();
    std::unordered_set<std::string> preparedGuids;
    std::unordered_set<ShaderStagePair, ShaderStagePairHash> preparedStages;
    for (const auto &load : materialTickets) {
        auto prepared = registry.GetPreparedMaterial(load);
        const auto &material = prepared.material;
        if (!preparedGuids.insert(load->GetGuid()).second)
            continue;
        preparedStages.insert(material->GetShaderStages());
        state->materials.push_back({load->GetGuid(), material->GetVertShaderReference(),
                                    material->GetFragShaderReference(), load, std::move(prepared)});
    }
    for (const auto &guid : materialGuids) {
        if (preparedGuids.count(guid))
            continue;
        const auto material = registry.GetAsset<InxMaterial>(guid);
        if (!material)
            continue;
        state->materials.push_back(
            {guid, material->GetVertShaderReference(), material->GetFragShaderReference(), {}, {}});
    }
    // Runtime-created materials have no Material asset. Share stage identity,
    // source validation and publication with the serialized material path.
    const auto schedule = [&](const ShaderAssetReference &vertex, const ShaderAssetReference &fragment) {
        const ShaderStagePair stages{vertex.StableKey(), fragment.StableKey()};
        if (!stages.IsValid() || !scheduled.insert(stages).second)
            return;
        LinkedShaderProgramLoadTicket::State::Work work;
        work.stages = stages;
        work.prepareMaterialDefaults = preparedStages.count(stages) != 0;
        LinkedShaderProgramLoadTicket::SourceIdentity identity;
        try {
            auto &[fragmentInput, vertexInput] = identity.inputs;
            fragmentInput = resolveStage(fragment, "fragment");
            if (!stages.vertexKey.empty())
                vertexInput = resolveStage(vertex, "vertex");
            work.fragment = freeze(fragmentInput, "fragment");
            const auto &vertexMetadata = vertexInput.metadata;
            const bool standardVertex =
                stages.vertexKey == kStandardVertexShaderId ||
                (vertexMetadata && vertexMetadata->GetDataAs<std::string>("shader_id") == kStandardVertexShaderId);
            if (!vertexInput.path.empty() && !standardVertex) {
                work.vertex = freeze(vertexInput, "vertex");
            }
            const auto hashWord = [](uint64_t word, uint64_t seed) {
                return binary_codec::Fnv1a64(std::string_view(reinterpret_cast<const char *>(&word), sizeof(uint64_t)),
                                             seed);
            };
            // Preserve the same file receipt before and after deferred bytes
            // become available. Resolving a source must not supersede another
            // ticket for that unchanged receipt.
            identity.statStamp = binary_codec::Fnv1a64(work.fragment->source.path);
            identity.statStamp = hashWord(work.fragment->fileStat.fileSize, identity.statStamp);
            identity.statStamp = hashWord(work.fragment->fileStat.writeStamp, identity.statStamp);
            identity.statStamp = hashWord(work.fragment->fileStat.virtualFile, identity.statStamp);
            if (work.vertex) {
                identity.statStamp = binary_codec::Fnv1a64(work.vertex->source.path, identity.statStamp);
                identity.statStamp = hashWord(work.vertex->fileStat.fileSize, identity.statStamp);
                identity.statStamp = hashWord(work.vertex->fileStat.writeStamp, identity.statStamp);
                identity.statStamp = hashWord(work.vertex->fileStat.virtualFile, identity.statStamp);
            }
            if (work.fragment->needsDiskRead || (work.vertex && work.vertex->needsDiskRead)) {
                identity.stampResolved = false;
            } else {
                identity.sourceStamp = binary_codec::Fnv1a64(work.fragment->source.source);
                if (work.vertex)
                    identity.sourceStamp = binary_codec::Fnv1a64(work.vertex->source.source, identity.sourceStamp);
            }
        } catch (...) {
            work.failure = std::current_exception();
        }
        auto &current = m_linkedShaderPreparations[stages];
        if (!current || !(*current == identity) || (current->accepted && !validate.IsCurrent(*current->accepted))) {
            if (current)
                current->Retire();
            current = std::make_shared<const LinkedShaderProgramLoadTicket::SourceIdentity>(std::move(identity));
        }
        work.identity = current;
        // Cached programs still participate in publication freshness. A later
        // edit must supersede a ticket even when it needed no compiler work.
        state->sources.emplace_back(stages, current);
        const auto cached = m_linkedShaderProgramCache.find(stages);
        const bool programReady = current->stampResolved && cached != m_linkedShaderProgramCache.end() &&
                                  cached->second.sourceStamp == current->sourceStamp &&
                                  m_renderer->HasShaderProgramArtifact(cached->second.programKey);
        // A renderer artifact alone does not retain the ShaderAsset pair cache
        // consumed by a candidate's later Material publication.
        if (!work.failure && !work.prepareMaterialDefaults && current->accepted &&
            (current->acceptedUi || programReady)) {
            state->cached.push_back(current->accepted);
            return;
        }
        state->work.push_back(std::move(work));
    };
    for (const auto &binding : state->materials)
        schedule(binding.vertex, binding.fragment);
    for (const auto &[fragment, vertex] : shaderPairs) {
        if (fragment.empty() || vertex.empty())
            throw std::invalid_argument("Linked shader pairs require both fragment and vertex asset GUIDs");
        schedule({vertex, {}, {}}, {fragment, {}, {}});
    }
    if (state->work.empty())
        return ticket;
    if (JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
        state->job = JobSystem::Get().Schedule([state] { state->Compile(); }, JobDomain::Asset, JobPriority::Normal,
                                               JobAffinity::WorkerOnly);
        if (!state->job.IsComplete())
            for (const auto &source : state->sources)
                source.second->Track(state);
    } else {
        state->Compile();
    }
    return ticket;
}

bool Infernux::TryCommitLinkedShaderPrograms(const std::shared_ptr<LinkedShaderProgramLoadTicket> &ticket,
                                             size_t maxPrograms)
{
    if (!ticket || !ticket->m_state)
        return false;
    auto &state = *ticket->m_state;
    if (std::this_thread::get_id() != state.ownerThread)
        throw std::logic_error("Shader program publication must run on its ticket owner thread");
    if (state.committed)
        return true;
    if (state.cancelRequested.load(std::memory_order_acquire))
        return false;
    auto *database = GetAssetDatabase();
    const bool complete = ticket->IsComplete();
    bool current = state.owner == this && state.database == database && !m_isCleaningUp && !m_isCleanedUp;
    if (!current) {
        state.Supersede();
        return false;
    }
    auto &registry = AssetRegistry::Instance();
    std::vector<std::shared_ptr<InxMaterial>> materials;
    materials.reserve(state.materials.size());
    for (const auto &binding : state.materials) {
        std::shared_ptr<InxMaterial> material;
        try {
            if (binding.ticket) {
                const auto prepared = registry.GetPreparedMaterial(binding.ticket);
                current = current && prepared.material == binding.prepared->material &&
                          prepared.contentGeneration == binding.prepared->contentGeneration &&
                          prepared.mutationGeneration == binding.prepared->mutationGeneration;
                material = prepared.material;
            } else {
                material = registry.GetAsset<InxMaterial>(binding.guid);
            }
        } catch (const AssetLoadSuperseded &) {
            state.Supersede();
            return false;
        }
        current = current && material && material->GetVertShaderReference() == binding.vertex &&
                  material->GetFragShaderReference() == binding.fragment;
        materials.push_back(std::move(material));
    }
    const auto generation = database ? database->GetQueryGeneration() : 0;
    const bool generationChanged = generation != state.checkedAssetGeneration;
    if ((complete && !state.completeObservationsValidated) || generationChanged) {
        for (const auto &[stages, identity] : state.sources) {
            const auto prepared = m_linkedShaderPreparations.find(stages);
            current =
                current && database && prepared != m_linkedShaderPreparations.end() && prepared->second == identity;
            for (const auto &input : identity->inputs) {
                if (!input.guid.empty())
                    current = current && database->GetPathFromGuid(input.guid) == input.path &&
                              database->GetMetaByGuid(input.guid) == input.metadata;
            }
        }
        state.checkedAssetGeneration = generation;
    }
    if (complete && current && database &&
        (maxPrograms == 0 || !state.completeObservationsValidated || generationChanged)) {
        ShaderAuthorObservationValidator validate(*database);
        current = validate.IsCurrent(state.sourceReads);
        for (const auto &accepted : state.cached)
            current = current && validate.IsCurrent(*accepted);
        for (const auto &asset : state.assets)
            current = current && validate.IsCurrent(asset->observed);
        for (size_t index = state.commitCursor; index < state.work.size(); ++index)
            current = current && validate.IsCurrent(state.work[index].observed);
        if (current)
            state.completeObservationsValidated = true;
    }
    if (!current) {
        state.Supersede();
        return false;
    }
    if (!complete)
        return false;
    if (state.failure)
        std::rethrow_exception(state.failure);

    if (maxPrograms > 0) {
        auto publishAsset = [&](const std::shared_ptr<LinkedShaderProgramLoadTicket::State::Asset> &asset) {
            if (asset && asset->compiled && !asset->published) {
                registry.PublishShader(asset->guid, asset->compiled);
                asset->published = true;
            }
        };
        size_t publishedPrograms = 0;
        while (state.commitCursor < state.work.size()) {
            auto &work = state.work[state.commitCursor];
            publishAsset(work.fragment);
            publishAsset(work.vertex);
            if (!work.identity->stampResolved && work.fragment) {
                uint64_t resolvedStamp = binary_codec::Fnv1a64(work.fragment->source.source);
                if (work.vertex)
                    resolvedStamp = binary_codec::Fnv1a64(work.vertex->source.source, resolvedStamp);
                work.identity->sourceStamp = resolvedStamp;
                work.identity->stampResolved = true;
            }
            if (!work.ui) {
                if (!m_renderer->PublishPreparedShaderProgramArtifact(work.program, work.preparedDeviceProgram))
                    throw std::runtime_error("Renderer rejected the prepared shader program batch");
                work.preparedDeviceProgram.reset();
                for (const auto &material : materials) {
                    if (material->GetShaderStages() == work.stages)
                        material->SynchronizeShaderPropertyDefaults(work.program);
                }
                auto &entry = m_linkedShaderProgramCache[work.stages];
                entry.sourceStamp = work.identity->sourceStamp;
                entry.programKey = work.program.key;
                entry.lastError.clear();
                const auto &meta = work.renderMeta;
                m_renderer->StoreShaderRenderMeta(work.stages.fragmentKey, meta.cullMode, meta.depthWrite,
                                                  meta.depthTest, meta.blend, meta.queue, meta.passTag, meta.stencil,
                                                  meta.alphaClip);
                ++publishedPrograms;
            }
            work.identity->accepted = std::make_shared<const ShaderAuthorObservations>(std::move(work.observed));
            work.identity->acceptedUi = work.ui;
            ++state.commitCursor;
            if (publishedPrograms >= maxPrograms && state.commitCursor < state.work.size())
                return false;
        }
        for (const auto &asset : state.assets)
            publishAsset(asset);
        state.committed = true;
        return true;
    }

    std::vector<ShaderProgramArtifact> programs;
    std::unordered_map<ShaderStagePair, const ShaderProgramArtifact *, ShaderStagePairHash> publications;
    bool allHavePreparedDevice = true;
    for (const auto &work : state.work) {
        if (work.ui)
            continue;
        programs.push_back(work.program);
        if (!publications.emplace(work.stages, &work.program).second || !work.program.IsValid())
            throw std::runtime_error("Renderer rejected the prepared shader program batch");
        allHavePreparedDevice = allHavePreparedDevice && static_cast<bool>(work.preparedDeviceProgram);
    }
    if (!programs.empty()) {
        if (allHavePreparedDevice) {
            for (auto &work : state.work) {
                if (work.ui)
                    continue;
                if (!m_renderer->PublishPreparedShaderProgramArtifact(work.program, work.preparedDeviceProgram))
                    throw std::runtime_error("Renderer rejected the prepared shader program batch");
                work.preparedDeviceProgram.reset();
            }
        } else if (!m_renderer->PublishShaderProgramArtifacts(programs)) {
            throw std::runtime_error("Renderer rejected the prepared shader program batch");
        }
    }
    for (const auto &asset : state.assets)
        if (asset->compiled && !asset->published) {
            registry.PublishShader(asset->guid, asset->compiled);
            asset->published = true;
        }
    for (const auto &material : materials) {
        const auto program = publications.find(material->GetShaderStages());
        if (program != publications.end())
            material->SynchronizeShaderPropertyDefaults(*program->second);
    }
    for (auto &work : state.work) {
        if (!work.identity->stampResolved && work.fragment) {
            uint64_t resolvedStamp = binary_codec::Fnv1a64(work.fragment->source.source);
            if (work.vertex)
                resolvedStamp = binary_codec::Fnv1a64(work.vertex->source.source, resolvedStamp);
            work.identity->sourceStamp = resolvedStamp;
            work.identity->stampResolved = true;
        }
        work.identity->accepted = std::make_shared<const ShaderAuthorObservations>(std::move(work.observed));
        work.identity->acceptedUi = work.ui;
        if (work.ui)
            continue;
        auto &entry = m_linkedShaderProgramCache[work.stages];
        entry.sourceStamp = work.identity->sourceStamp;
        entry.programKey = work.program.key;
        entry.lastError.clear();
        const auto &meta = work.renderMeta;
        m_renderer->StoreShaderRenderMeta(work.stages.fragmentKey, meta.cullMode, meta.depthWrite, meta.depthTest,
                                          meta.blend, meta.queue, meta.passTag, meta.stencil, meta.alphaClip);
    }
    state.commitCursor = state.work.size();
    state.committed = true;
    return true;
}

} // namespace infernux
