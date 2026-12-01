#include "Infernux.h"

#include <function/renderer/InxRenderer.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetFormatRegistry.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/resources/ShaderAsset/ShaderAuthorProgramCache.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace infernux
{

Infernux::MaterialShaderPreparation Infernux::EnsureShaderAuthorMaterial(const ShaderStagePair &stages,
                                                                         const std::string &vertexGuid,
                                                                         const std::string &fragmentGuid)
{
    auto &registry = AssetRegistry::Instance();
    auto *database = GetAssetDatabase();
    const auto asset = registry.LoadAsset<ShaderAsset>(fragmentGuid, ResourceType::Shader);
    if (!asset)
        return {false, "Material fragment author is unavailable: " + fragmentGuid};
    const auto vertex =
        vertexGuid.empty() ? nullptr : registry.LoadAsset<ShaderAsset>(vertexGuid, ResourceType::Shader);
    const auto prepared = ShaderLoader::PrepareMaterialProgram(asset, vertex, stages, database);
    auto &entry = m_linkedShaderProgramCache[stages];
    if (!prepared->program) {
        entry.lastError = prepared->error;
        return {false, prepared->error};
    }
    const auto &program = *prepared->program;
    if (!m_renderer->HasShaderProgramArtifact(program.key)) {
        if (!m_renderer->PublishShaderProgramArtifact(program))
            return {false, "Material author program could not be published"};
        const auto &meta = asset->renderMeta;
        m_renderer->StoreShaderRenderMeta(program.key.stages.fragmentKey, meta.cullMode, meta.depthWrite,
                                          meta.depthTest, meta.blend, meta.queue, meta.passTag, meta.stencil,
                                          meta.alphaClip);
    }
    entry.programKey = program.key;
    entry.lastError.clear();
    return {true, {}};
}

namespace
{
std::vector<std::string> ReloadRoots(const AssetRegistry &registry, const AssetDatabase &database,
                                     const std::string &guid, bool removedSurface)
{
    const auto dependents = database.GetDependencyGraph()->GetDependents(guid);
    std::vector<std::string> roots;
    if (removedSurface) {
        for (const auto &dependent : dependents) {
            if (!asset_formats::FindShaderSourceKind(database.GetPathFromGuid(dependent)))
                continue;
            if (const auto asset = registry.GetAsset<ShaderAsset>(dependent); asset && asset->usesRaySurfaceCatalog)
                roots.push_back(dependent);
        }
        std::sort(roots.begin(), roots.end());
        return roots;
    }
    roots.push_back(guid);
    for (const auto &dependent : dependents)
        if (asset_formats::FindShaderSourceKind(database.GetPathFromGuid(dependent)))
            roots.push_back(dependent);
    const auto catalog = database.CaptureShaderCatalog().GetCatalogSnapshot();
    const auto &surfaces = catalog->GetRaySurfaceSources();
    const auto surface = std::lower_bound(surfaces.begin(), surfaces.end(), guid,
                                          [](const auto &source, const auto &id) { return source.first < id; });
    if (surface != surfaces.end() && surface->first == guid) {
        // A newly eligible Surface had no source edge in resident ray programs.
        for (const auto &version : registry.GetAllPublishedAssetVersions()) {
            if (version.type != ResourceType::Shader || version.guid == guid || dependents.count(version.guid))
                continue;
            if (const auto asset = registry.GetAsset<ShaderAsset>(version.guid); asset && asset->usesRaySurfaceCatalog)
                roots.push_back(version.guid);
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    return roots;
}

using MaterialBindings = std::map<std::shared_ptr<InxMaterial>, ShaderStagePair>;
MaterialBindings ReloadBindings(AssetRegistry &registry, const AssetDatabase &database,
                                 const std::vector<std::string> &roots)
{
    MaterialBindings bindings;
    for (const auto &material : registry.GetAllMaterials()) {
        auto stages = material->GetShaderStages();
        const bool affected = std::binary_search(roots.begin(), roots.end(), stages.vertexKey) ||
                              std::binary_search(roots.begin(), roots.end(), stages.fragmentKey);
        if (affected && asset_formats::FindShaderSourceKind(database.GetPathFromGuid(stages.fragmentKey)))
            bindings.emplace(material, std::move(stages));
    }
    return bindings;
}

bool ReadShaderText(const std::string &path, std::string &result)
{
    std::vector<char> bytes;
    if (!AssetDatabase::ReadFile(path, bytes))
        return false;
    result.assign(bytes.begin(), bytes.end());
    return true;
}

struct ReloadAsset
{
    std::string guid;
    ShaderSourceModule source;
    std::shared_ptr<const InxResourceMeta> metadata;
    std::shared_ptr<ShaderAsset> asset;
    std::exception_ptr failure;
    bool publish = true;
};

struct ReloadMaterial
{
    ShaderStagePair stages;
    ReloadAsset *fragment = nullptr;
    ReloadAsset *vertex = nullptr;
    std::shared_ptr<const ShaderMaterialPreparation> prepared;
};
} // namespace

struct ShaderAuthorReloadTicket::State
{
    Infernux *owner = nullptr;
    AssetDatabase *database = nullptr;
    std::thread::id ownerThread;
    JobHandle job;
    std::atomic<bool> superseded{false};
    std::optional<std::string> receipt;
    std::exception_ptr failure;
    std::string guid;
    std::string path;
    std::string cacheDirectory;
    std::vector<std::string> refreshedSources;
    std::vector<std::string> roots;
    std::vector<std::string> sourcePaths;
    std::vector<std::string> reportedSources;
    MaterialBindings bindings;
    std::map<std::string, ReloadAsset> assets;
    std::unordered_map<ShaderStagePair, ReloadMaterial, ShaderStagePairHash> materials;
    std::map<std::string, std::optional<uint64_t>> inputs;
    std::map<std::string, uint64_t> residentVersions;
    std::set<std::string> residentPaths;
    bool removedSurface = false;
    std::optional<AssetDatabase::ShaderCatalog> catalog;
    ShaderAuthorObservations observed;
    bool consistent = true;

    bool Canceled() const noexcept
    {
        return superseded.load(std::memory_order_acquire);
    }

    std::vector<std::string> ResolveRoots(const AssetRegistry &registry) const
    {
        auto resolved = ReloadRoots(registry, *database, guid, removedSurface);
        for (const auto &source : refreshedSources) {
            if (source == guid || database->GetPathFromGuid(source).empty())
                continue;
            const auto related = ReloadRoots(registry, *database, source, false);
            resolved.insert(resolved.end(), related.begin(), related.end());
        }
        std::sort(resolved.begin(), resolved.end());
        resolved.erase(std::unique(resolved.begin(), resolved.end()), resolved.end());
        return resolved;
    }

    void Remember(const std::string &file, std::optional<uint64_t> revision)
    {
        const auto [found, inserted] = inputs.emplace(file, revision);
        consistent = consistent && (inserted || found->second == revision);
    }

    void Remember(const FrozenShaderAuthorProgram &program)
    {
        for (const auto &input : program.inputs)
            if (!residentPaths.count(input.path))
                Remember(input.path, input.revision);
    }

    ReloadAsset &Freeze(AssetRegistry &registry, const std::string &key, bool replace)
    {
        const auto [position, inserted] = assets.try_emplace(key);
        auto &stage = position->second;
        if (!inserted)
            return stage;
        stage.guid = key;
        stage.metadata = database->GetMetaByGuid(key);
        try {
            if (!replace) {
                if (const auto published = registry.GetAsset<ShaderAsset>(key)) {
                    stage.publish = false;
                    stage.asset = std::make_shared<ShaderAsset>(*published);
                    stage.source = {"asset_" + key, published->filePath, published->authorSourceText};
                    residentPaths.insert(published->filePath);
                    residentVersions.emplace(key, registry.GetAssetVersion(key));
                    return stage;
                }
            }
            stage.source = {"asset_" + key, database->GetPathFromGuid(key), {}};
            if (!ReadShaderText(stage.source.path, stage.source.source)) {
                Remember(stage.source.path, std::nullopt);
                throw std::runtime_error("GPU author source could not be read: " + stage.source.path);
            }
            Remember(stage.source.path, MakeShaderCacheInput({}, stage.source.source).revision);
        } catch (...) {
            stage.failure = std::current_exception();
        }
        return stage;
    }

    void CompileStage(ReloadAsset &stage)
    {
        if (stage.failure)
            std::rethrow_exception(stage.failure);
        if (stage.asset)
            return;
        auto program = FreezeShaderAuthorProgram(*catalog, stage.source, {}, observed);
        if (Canceled())
            return;
        Remember(program);
        const bool compiled = program.Compile();
        stage.asset = ShaderLoader::RestoreAuthorAsset(stage.source, stage.guid, program.record);
        if (compiled)
            program.Store(cacheDirectory);
    }

    void CompileMaterial(ReloadMaterial &pair)
    {
        const auto &fragment = *pair.fragment->asset;
        const auto *vertex = pair.vertex ? pair.vertex->asset.get() : nullptr;
        std::optional<FrozenShaderAuthorProgram> linked;
        if (fragment.programDomain == ShaderProgramDomain::Mesh && vertex && vertex->shaderType == "vertex" &&
            pair.stages.vertexKey != kStandardVertexShaderId && vertex->shaderId != kStandardVertexShaderId) {
            auto fragmentSource = pair.fragment->source;
            auto vertexSource = pair.vertex->source;
            fragmentSource.name = "material_" + pair.stages.fragmentKey;
            vertexSource.name = "vertex_" + pair.stages.vertexKey;
            linked = FreezeShaderAuthorProgram(*catalog, fragmentSource, vertexSource, observed);
            if (Canceled())
                return;
            Remember(*linked);
        }
        const bool compiled = linked && linked->Compile();
        pair.prepared = ShaderLoader::LinkAuthorMaterial(fragment, vertex, pair.stages, linked ? &linked->record : nullptr);
        if (compiled)
            linked->Store(cacheDirectory);
    }

    void Compile()
    {
        try {
            if (Canceled())
                return;
            if (!removedSurface) {
                auto &changed = assets.at(guid);
                CompileStage(changed);
                if (Canceled())
                    return;
                if (roots.size() > 1 &&
                    (changed.asset->shaderType == "library" || changed.asset->shaderType == "shadingmodel")) {
                    reportedSources.erase(std::remove(reportedSources.begin(), reportedSources.end(), path),
                                          reportedSources.end());
                }
            }
            for (auto &[key, stage] : assets) {
                if (Canceled())
                    return;
                if (key != guid)
                    CompileStage(stage);
            }
            for (auto &[ignored, material] : materials) {
                if (Canceled())
                    return;
                CompileMaterial(material);
            }
            reportedSources = sourcePaths;
        } catch (...) {
            failure = std::current_exception();
        }
        for (const auto &[file, revision] : observed.files)
            Remember(file, revision);
    }

    bool IsCurrent(AssetRegistry &registry) const
    {
        if (!consistent)
            return false;
        if (!guid.empty()) {
            const bool sourceCurrent = removedSurface ? database->GetPathFromGuid(guid).empty()
                                                      : database->GetGuidFromPath(path) == guid;
            if (!sourceCurrent || ResolveRoots(registry) != roots ||
                ReloadBindings(registry, *database, roots) != bindings)
                return false;
        }
        for (const auto &[key, version] : residentVersions)
            if (registry.GetAssetVersion(key) != version)
                return false;
        for (const auto &[key, stage] : assets)
            if (database->GetPathFromGuid(key) != stage.source.path || database->GetMetaByGuid(key) != stage.metadata)
                return false;
        auto validation = observed;
        validation.files.assign(inputs.begin(), inputs.end());
        return ShaderAuthorObservationValidator(*database).IsCurrent(validation);
    }
};

void ShaderAuthorReloadTicket::Cancel() noexcept
{
    if (!m_state->superseded.exchange(true, std::memory_order_acq_rel))
        m_state->job.Cancel();
}

bool ShaderAuthorReloadTicket::IsSuperseded() const noexcept
{
    return m_state->superseded.load(std::memory_order_acquire);
}

std::vector<std::vector<std::string>>
Infernux::GroupRefreshedShaderSources(const std::vector<std::string> &guids) const
{
    auto &registry = AssetRegistry::Instance();
    const auto &database = *registry.GetAssetDatabase();
    struct Group
    {
        std::vector<std::string> sources;
        std::set<std::string> consumers;
        std::unordered_set<ShaderStagePair, ShaderStagePairHash> pairs;
    };
    std::vector<Group> groups;
    for (const auto &guid : guids) {
        const auto roots = ReloadRoots(registry, database, guid, false);
        Group group{{guid}, {roots.begin(), roots.end()}, {}};
        for (const auto &[material, pair] : ReloadBindings(registry, database, roots))
            group.pairs.insert(pair);
        for (auto other = groups.begin(); other != groups.end();) {
            if (std::none_of(other->consumers.begin(), other->consumers.end(),
                             [&](const auto &consumer) { return group.consumers.count(consumer); }) &&
                std::none_of(other->pairs.begin(), other->pairs.end(),
                             [&](const auto &pair) { return group.pairs.count(pair); })) {
                ++other;
                continue;
            }
            group.sources.insert(group.sources.end(), other->sources.begin(), other->sources.end());
            group.consumers.merge(other->consumers);
            group.pairs.merge(other->pairs);
            other = groups.erase(other);
        }
        std::sort(group.sources.begin(), group.sources.end());
        groups.push_back(std::move(group));
    }
    std::vector<std::vector<std::string>> result;
    for (auto &group : groups)
        result.push_back(std::move(group.sources));
    return result;
}

std::shared_ptr<ShaderAuthorReloadTicket> Infernux::BeginShaderAuthorReload(const std::string &path,
                                                                          const std::string &removedSurface,
                                                                          const std::vector<std::string> &refreshedSources)
{
    auto ticket = std::make_shared<ShaderAuthorReloadTicket>();
    auto state = std::make_shared<ShaderAuthorReloadTicket::State>();
    ticket->m_state = state;
    auto &registry = AssetRegistry::Instance();
    state->owner = this;
    state->ownerThread = std::this_thread::get_id();
    state->database = registry.GetAssetDatabase();
    state->path = path;
    state->reportedSources = {path};
    try {
        if (!state->database || !CheckEngineValid("reload shader"))
            throw std::runtime_error("Engine invalid");
        const auto &database = *state->database;
        state->removedSurface = !removedSurface.empty();
        state->guid = state->removedSurface ? removedSurface : database.GetGuidFromPath(path);
        if (state->guid.empty())
            throw std::invalid_argument("GPU author source is not imported: " + path);
        if (!state->removedSurface)
            state->path = database.GetPathFromGuid(state->guid);
        state->refreshedSources = refreshedSources;
        state->roots = state->ResolveRoots(registry);
        state->cacheDirectory = ProjectCacheDirectory(database.GetProjectRoot());
        for (const auto &key : state->roots)
            state->sourcePaths.push_back(database.GetPathFromGuid(key));
        state->reportedSources = state->sourcePaths;
        state->catalog = database.CaptureShaderCatalog();
        RetireShaderPreparations(state->sourcePaths);

        for (const auto &key : state->roots)
            state->Freeze(registry, key, true);
        state->bindings = ReloadBindings(registry, database, state->roots);
        for (const auto &[material, stages] : state->bindings) {
            const auto [position, inserted] = state->materials.try_emplace(stages);
            if (!inserted)
                continue;
            auto &pair = position->second;
            pair.stages = stages;
            pair.fragment = &state->Freeze(registry, stages.fragmentKey, false);
            if (!material->GetVertShaderReference().guid.empty())
                pair.vertex = &state->Freeze(registry, stages.vertexKey, false);
        }
        if (JobSystem::IsAvailable() && !JobSystem::Get().IsInline())
            state->job = JobSystem::Get().Schedule([state] { state->Compile(); }, JobDomain::Asset,
                                                  JobPriority::Normal, JobAffinity::WorkerOnly);
        else
            state->Compile();
    } catch (...) {
        state->failure = std::current_exception();
    }
    return ticket;
}

std::optional<std::string>
Infernux::TryCommitShaderAuthorReload(const std::shared_ptr<ShaderAuthorReloadTicket> &ticket, bool wait)
{
    if (!ticket)
        throw std::invalid_argument("Shader reload ticket is required");
    auto &state = *ticket->m_state;
    if (state.owner != this || state.ownerThread != std::this_thread::get_id())
        throw std::logic_error("Shader reload must publish on its engine owner thread");
    if (state.receipt)
        return state.receipt;
    if (ticket->IsSuperseded())
        return std::string{};
    if (wait && state.job.IsValid())
        JobSystem::Get().WaitPassive(state.job);
    if (!state.job.IsComplete())
        return std::nullopt;
    auto &registry = AssetRegistry::Instance();
    if (state.database != registry.GetAssetDatabase() || m_isCleaningUp || m_isCleanedUp || !state.IsCurrent(registry)) {
        ticket->Cancel();
        return std::string{};
    }

    m_shaderReloadSources = state.reportedSources;
    m_shaderReloadDiagnostics.clear();
    try {
        if (state.failure)
            std::rethrow_exception(state.failure);
        std::vector<ShaderProgramArtifact> programs;
        for (const auto &key : state.roots)
            if (const auto &program = state.assets.at(key).asset->materialProgram)
                programs.push_back(*program);
        for (const auto &[stages, pair] : state.materials)
            if (std::none_of(programs.begin(), programs.end(), [&](const auto &program) { return program.key.stages == stages; }))
                programs.push_back(*pair.prepared->program);
        if (m_renderer && !programs.empty() && !m_renderer->PublishShaderProgramArtifacts(programs))
            throw std::runtime_error("Mesh author candidate programs could not be published");

        // Stage the linked author on the candidate before PublishShader transfers its contents.
        for (const auto &[stages, pair] : state.materials) {
            auto &cache = *pair.fragment->asset->materialPrograms;
            std::lock_guard lock(cache.mutex);
            cache.entries[stages.vertexKey] = pair.prepared;
        }
        for (auto &[key, stage] : state.assets) {
            if (!stage.publish)
                continue;
            const bool fullscreen = stage.asset->programDomain == ShaderProgramDomain::Fullscreen;
            if (m_renderer && stage.asset->materialProgram) {
                const auto &meta = stage.asset->renderMeta;
                m_renderer->StoreShaderRenderMeta(stage.asset->materialProgram->key.stages.fragmentKey,
                                                  meta.cullMode, meta.depthWrite, meta.depthTest, meta.blend,
                                                  meta.queue, meta.passTag, meta.stencil, meta.alphaClip);
            }
            registry.PublishShader(key, std::move(stage.asset));
            if (m_renderer && fullscreen)
                m_renderer->InvalidateShaderCache(key);
        }
        for (const auto &[material, stages] : state.bindings) {
            material->SynchronizeShaderPropertyDefaults(*state.materials.at(stages).prepared->program);
            m_linkedShaderProgramCache.erase(stages);
        }
        state.receipt.emplace();
    } catch (const ShaderCompilationError &error) {
        m_shaderReloadDiagnostics = error.diagnostics;
        state.receipt = error.what();
    } catch (const std::exception &error) {
        state.receipt = error.what();
    }
    return state.receipt;
}

std::string Infernux::ReloadShaderAuthorSource(const std::string &shaderPath)
{
    const auto ticket = BeginShaderAuthorReload(shaderPath);
    auto result = TryCommitShaderAuthorReload(ticket, true);
    if (ticket->IsSuperseded())
        return "Source changed while preparing shader: " + shaderPath;
    return std::move(result).value();
}

} // namespace infernux
