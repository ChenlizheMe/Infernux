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
#include <exception>
#include <thread>
#include <unordered_set>

namespace infernux
{
namespace
{
std::optional<std::string> ReadAuthorText(const std::string &path)
{
    std::vector<char> bytes;
    if (!AssetDatabase::ReadFile(path, bytes))
        return std::nullopt;
    return std::string(bytes.begin(), bytes.end());
}

} // namespace

struct LinkedShaderProgramLoadTicket::SourceIdentity
{
    uint64_t sourceStamp = binary_codec::Fnv1a64Basis;
    std::vector<std::pair<std::string, std::shared_ptr<const InxResourceMeta>>> inputs;
    mutable std::vector<std::weak_ptr<State>> pending;
    mutable std::shared_ptr<const ShaderAuthorObservations> accepted;
    mutable bool acceptedUi = false;

    void Track(const std::shared_ptr<State> &state) const;
    void Retire() const;

    bool operator==(const SourceIdentity &other) const noexcept
    {
        return sourceStamp == other.sourceStamp && inputs == other.inputs;
    }
};

struct LinkedShaderProgramLoadTicket::State
{
    struct Asset
    {
        std::string guid;
        ShaderSourceModule source;
        std::optional<FrozenShaderAuthorProgram> author;
        ShaderAuthorObservations observed;
        std::shared_ptr<ShaderAsset> compiled;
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
    const AssetDatabase *database = nullptr;
    std::optional<AssetDatabase::ShaderCatalog> catalog;
    ShaderAuthorObservations sourceReads;
    std::vector<std::pair<std::string, std::string>> sourcePaths;
    uint64_t checkedAssetGeneration = 0;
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
    if (!asset.author) {
        asset.author = FreezeShaderAuthorProgram(*catalog, asset.source, {}, asset.observed);
        asset.observed.AddInputs(asset.author->inputs);
    }
    return *asset.author;
}

void LinkedShaderProgramLoadTicket::State::CompileAsset(Asset &asset)
{
    if (asset.compiled)
        return;
    auto &author = PrepareAsset(asset);
    if (Canceled())
        return;
    const bool compiled = author.Compile();
    asset.compiled = ShaderLoader::RestoreAuthorAsset(asset.source, asset.guid, author.record);
    if (compiled)
        author.Store(cacheDirectory);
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
        throw std::invalid_argument("Particle geometry is provided by its output; remove the material vertex selection: " +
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
}

void LinkedShaderProgramLoadTicket::State::Compile()
{
    producerThread = std::this_thread::get_id();
    try {
        for (auto &item : work) {
            if (Canceled())
                return;
            CompileMaterial(item);
        }
    } catch (...) {
        failure = std::current_exception();
    }
}

void LinkedShaderProgramLoadTicket::SourceIdentity::Track(const std::shared_ptr<State> &state) const
{
    pending.erase(std::remove_if(pending.begin(), pending.end(), [](const auto &ticket) {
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

void Infernux::RetireShaderPreparations(const std::vector<std::string> &sourcePaths)
{
    const std::unordered_set<std::string> changed(sourcePaths.begin(), sourcePaths.end());
    for (auto entry = m_linkedShaderPreparations.begin(); entry != m_linkedShaderPreparations.end();) {
        const auto &inputs = entry->second->inputs;
        const auto matches = [&](const auto &input) { return changed.count(input.first); };
        const auto &accepted = entry->second->accepted;
        if (std::any_of(inputs.begin(), inputs.end(), matches) ||
            (accepted && std::any_of(accepted->files.begin(), accepted->files.end(), matches))) {
            entry->second->Retire();
            entry = m_linkedShaderPreparations.erase(entry);
        } else {
            ++entry;
        }
    }
}

std::shared_ptr<LinkedShaderProgramLoadTicket>
Infernux::BeginPrepareLinkedShaderPrograms(
    const std::vector<std::string> &materialGuids,
    const std::vector<std::shared_ptr<AssetLoadTicket>> &materialTickets)
{
    auto ticket = std::make_shared<LinkedShaderProgramLoadTicket>();
    ticket->m_state = std::make_shared<LinkedShaderProgramLoadTicket::State>();
    auto state = ticket->m_state;
    state->ownerThread = std::this_thread::get_id();
    state->owner = this;
    auto *database = GetAssetDatabase();
    state->database = database;
    if (!m_renderer || !database)
        return ticket;
    state->checkedAssetGeneration = database->GetQueryGeneration();
    state->cacheDirectory = ProjectCacheDirectory(database->GetProjectRoot());
    state->catalog = database->CaptureShaderCatalog();
    ShaderAuthorObservationValidator validate(*database);

    const auto pathFor = [&](const ShaderAssetReference &reference, const char *stage) {
        if (!reference.guid.empty()) {
            auto path = state->catalog->GetPathFromGuid(reference.guid);
            state->sourcePaths.emplace_back(reference.guid, path);
            return path;
        }
        if (!reference.pathHint.empty())
            return std::string{};
        std::string path;
        try {
            path = state->catalog->FindShaderPathById(reference.shaderId, stage);
        } catch (const std::invalid_argument &) {
            state->sourceReads.ids.emplace_back(reference.shaderId, stage, std::nullopt);
            throw;
        }
        state->sourceReads.ids.emplace_back(reference.shaderId, stage, path);
        return path;
    };
    std::unordered_map<std::string, std::shared_ptr<LinkedShaderProgramLoadTicket::State::Asset>> snapshots;
    const auto freeze = [&](const std::string &path, const char *stage) {
        const auto found = snapshots.find(path);
        if (found != snapshots.end())
            return found->second;
        auto text = path.empty() ? std::nullopt : ReadAuthorText(path);
        if (!text) {
            if (!path.empty())
                state->sourceReads.files.emplace_back(path, std::nullopt);
            throw std::invalid_argument(std::string("Material ") + stage + " source is unavailable: " + path);
        }
        auto asset = std::make_shared<LinkedShaderProgramLoadTicket::State::Asset>();
        asset->guid = state->catalog->GetGuidFromPath(path);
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
        state->materials.push_back({guid, material->GetVertShaderReference(), material->GetFragShaderReference(), {}, {}});
    }
    for (const auto &binding : state->materials) {
        const auto material = binding.prepared ? binding.prepared->material : registry.GetAsset<InxMaterial>(binding.guid);
        const auto stages = material->GetShaderStages();
        if (!stages.IsValid() || !scheduled.insert(stages).second)
            continue;
        LinkedShaderProgramLoadTicket::State::Work work;
        work.stages = stages;
        work.prepareMaterialDefaults = preparedStages.count(stages) != 0;
        LinkedShaderProgramLoadTicket::SourceIdentity identity;
        const auto remember = [&](const std::string &path) {
            if (!path.empty())
                identity.inputs.emplace_back(path, database->GetMetaByPath(path));
        };
        try {
            const auto fragmentPath = pathFor(material->GetFragShaderReference(), "fragment");
            const auto vertexPath =
                stages.vertexKey.empty() ? std::string{} : pathFor(material->GetVertShaderReference(), "vertex");
            remember(fragmentPath);
            remember(vertexPath);
            work.fragment = freeze(fragmentPath, "fragment");
            const auto vertexMetadata = vertexPath.empty() ? nullptr : database->GetMetaByPath(vertexPath);
            const bool standardVertex =
                stages.vertexKey == kStandardVertexShaderId ||
                (vertexMetadata && vertexMetadata->GetDataAs<std::string>("shader_id") == kStandardVertexShaderId);
            if (!vertexPath.empty() && !standardVertex) {
                work.vertex = freeze(vertexPath, "vertex");
            }
            identity.sourceStamp = binary_codec::Fnv1a64(work.fragment->source.source);
            if (work.vertex)
                identity.sourceStamp = binary_codec::Fnv1a64(work.vertex->source.source, identity.sourceStamp);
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
        const bool programReady = cached != m_linkedShaderProgramCache.end() &&
                                  cached->second.sourceStamp == current->sourceStamp &&
                                  m_renderer->HasShaderProgramArtifact(cached->second.programKey);
        // A renderer artifact alone does not retain the ShaderAsset pair cache
        // consumed by a candidate's later Material publication.
        if (!work.failure && !work.prepareMaterialDefaults && current->accepted &&
            (current->acceptedUi || programReady)) {
            state->cached.push_back(current->accepted);
            continue;
        }
        state->work.push_back(std::move(work));
    }
    if (state->work.empty())
        return ticket;
    if (JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
        state->job = JobSystem::Get().Schedule([state] { state->Compile(); }, JobDomain::Asset,
                                              JobPriority::Normal, JobAffinity::WorkerOnly);
        if (!state->job.IsComplete())
            for (const auto &source : state->sources)
                source.second->Track(state);
    } else {
        state->Compile();
    }
    return ticket;
}

bool Infernux::TryCommitLinkedShaderPrograms(const std::shared_ptr<LinkedShaderProgramLoadTicket> &ticket)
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
    if (complete || generation != state.checkedAssetGeneration) {
        for (const auto &[guid, path] : state.sourcePaths)
            current = current && database && database->GetPathFromGuid(guid) == path;
        for (const auto &[stages, identity] : state.sources) {
            const auto prepared = m_linkedShaderPreparations.find(stages);
            current = current && database && prepared != m_linkedShaderPreparations.end() && prepared->second == identity;
            for (const auto &[path, metadata] : identity->inputs)
                current = current && database->GetMetaByPath(path) == metadata;
        }
        state.checkedAssetGeneration = generation;
    }
    if (complete && current && database) {
        ShaderAuthorObservationValidator validate(*database);
        current = validate.IsCurrent(state.sourceReads);
        for (const auto &accepted : state.cached)
            current = current && validate.IsCurrent(*accepted);
        for (const auto &asset : state.assets)
            current = current && validate.IsCurrent(asset->observed);
        for (const auto &work : state.work)
            current = current && validate.IsCurrent(work.observed);
    }
    if (!current) {
        state.Supersede();
        return false;
    }
    if (!complete)
        return false;
    if (state.failure)
        std::rethrow_exception(state.failure);
    std::vector<ShaderProgramArtifact> programs;
    std::unordered_map<ShaderStagePair, const ShaderProgramArtifact *, ShaderStagePairHash> publications;
    for (const auto &work : state.work) {
        if (work.ui)
            continue;
        programs.push_back(work.program);
        publications.emplace(work.stages, &work.program);
    }
    if (!programs.empty() && !m_renderer->PublishShaderProgramArtifacts(programs))
        throw std::runtime_error("Renderer rejected the prepared shader program batch");
    for (const auto &asset : state.assets)
        if (asset->compiled)
            registry.PublishShader(asset->guid, asset->compiled);
    for (const auto &material : materials) {
        const auto program = publications.find(material->GetShaderStages());
        if (program != publications.end())
            material->SynchronizeShaderPropertyDefaults(*program->second);
    }
    for (auto &work : state.work) {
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
    state.committed = true;
    return true;
}

} // namespace infernux
