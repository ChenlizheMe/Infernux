#include "AssetDependencyGraph.h"

#include <core/log/InxLog.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <stdexcept>

namespace infernux
{

namespace
{
void RequireEdge(const std::string &userGuid, const std::string &dependencyGuid)
{
    if (userGuid.empty() || dependencyGuid.empty())
        throw std::invalid_argument("Dependency edges require non-empty GUIDs");
    if (userGuid == dependencyGuid)
        throw std::invalid_argument("An object cannot depend on itself");
}

std::shared_ptr<AssetDependencyGraph> &CurrentGraph()
{
    static auto graph = std::make_shared<AssetDependencyGraph>();
    return graph;
}
} // namespace

AssetDependencyGraph::AssetDependencyGraph() : m_assetSnapshot(std::make_shared<const AssetDependencySnapshot>())
{
}

AssetDependencyGraph &AssetDependencyGraph::Instance()
{
    return *Current();
}

std::shared_ptr<AssetDependencyGraph> AssetDependencyGraph::Current()
{
    return std::atomic_load_explicit(&CurrentGraph(), std::memory_order_acquire);
}

void AssetDependencyGraph::SetCurrent(std::shared_ptr<AssetDependencyGraph> graph)
{
    if (!graph)
        graph = std::make_shared<AssetDependencyGraph>();
    std::atomic_store_explicit(&CurrentGraph(), std::move(graph), std::memory_order_release);
}

std::shared_ptr<const AssetDependencySnapshot> AssetDependencyGraph::GetAssetSnapshot() const
{
    return std::atomic_load_explicit(&m_assetSnapshot, std::memory_order_acquire);
}

uint64_t AssetDependencyGraph::GetAssetGeneration() const
{
    return GetAssetSnapshot()->GetGeneration();
}

void AssetDependencyGraph::AddEdge(AssetDependencySnapshot &snapshot, const std::string &userGuid,
                                   const std::string &dependencyGuid)
{
    RequireEdge(userGuid, dependencyGuid);
    if (snapshot.m_dependencies[userGuid].insert(dependencyGuid).second)
        snapshot.m_dependents[dependencyGuid].insert(userGuid);
}

void AssetDependencyGraph::RemoveEdge(AssetDependencySnapshot &snapshot, const std::string &userGuid,
                                      const std::string &dependencyGuid)
{
    const auto forward = snapshot.m_dependencies.find(userGuid);
    if (forward != snapshot.m_dependencies.end()) {
        forward->second.erase(dependencyGuid);
        if (forward->second.empty())
            snapshot.m_dependencies.erase(forward);
    }
    const auto reverse = snapshot.m_dependents.find(dependencyGuid);
    if (reverse != snapshot.m_dependents.end()) {
        reverse->second.erase(userGuid);
        if (reverse->second.empty())
            snapshot.m_dependents.erase(reverse);
    }
}

void AssetDependencyGraph::ClearEdgesOf(AssetDependencySnapshot &snapshot, const std::string &userGuid)
{
    const auto forward = snapshot.m_dependencies.find(userGuid);
    if (forward == snapshot.m_dependencies.end())
        return;
    for (const auto &dependencyGuid : forward->second) {
        const auto reverse = snapshot.m_dependents.find(dependencyGuid);
        if (reverse == snapshot.m_dependents.end())
            continue;
        reverse->second.erase(userGuid);
        if (reverse->second.empty())
            snapshot.m_dependents.erase(reverse);
    }
    snapshot.m_dependencies.erase(forward);
}

void AssetDependencyGraph::RebuildStatistics(AssetDependencySnapshot &snapshot)
{
    snapshot.m_edgeCount = 0;
    snapshot.m_nodes.clear();
    for (const auto &[userGuid, dependencies] : snapshot.m_dependencies) {
        snapshot.m_nodes.insert(userGuid);
        snapshot.m_edgeCount += dependencies.size();
        snapshot.m_nodes.insert(dependencies.begin(), dependencies.end());
    }
}

void AssetDependencyGraph::PublishAssetMutation(const std::function<void(AssetDependencySnapshot &)> &mutation)
{
    std::lock_guard<std::mutex> lock(m_assetWriteMutex);
    const auto current = GetAssetSnapshot();
    auto next = std::make_shared<AssetDependencySnapshot>(*current);
    mutation(*next);
    next->m_generation = current->m_generation + 1;
    RebuildStatistics(*next);
    std::atomic_store_explicit(&m_assetSnapshot, std::shared_ptr<const AssetDependencySnapshot>(std::move(next)),
                               std::memory_order_release);
}

void AssetDependencyGraph::AddAssetDependency(const std::string &assetGuid, const std::string &dependencyGuid)
{
    PublishAssetMutation([&](AssetDependencySnapshot &snapshot) { AddEdge(snapshot, assetGuid, dependencyGuid); });
}

void AssetDependencyGraph::RemoveAssetDependency(const std::string &assetGuid, const std::string &dependencyGuid)
{
    PublishAssetMutation([&](AssetDependencySnapshot &snapshot) { RemoveEdge(snapshot, assetGuid, dependencyGuid); });
}

void AssetDependencyGraph::ClearAssetDependenciesOf(const std::string &assetGuid)
{
    if (assetGuid.empty())
        throw std::invalid_argument("Asset GUID cannot be empty");
    PublishAssetMutation([&](AssetDependencySnapshot &snapshot) { ClearEdgesOf(snapshot, assetGuid); });
}

void AssetDependencyGraph::SetAssetDependencies(const std::string &assetGuid,
                                                const std::unordered_set<std::string> &dependencyGuids)
{
    if (assetGuid.empty())
        throw std::invalid_argument("Asset GUID cannot be empty");
    PublishAssetMutation([&](AssetDependencySnapshot &snapshot) {
        ClearEdgesOf(snapshot, assetGuid);
        for (const auto &dependencyGuid : dependencyGuids)
            AddEdge(snapshot, assetGuid, dependencyGuid);
    });
}

std::shared_ptr<const AssetDependencySnapshot> AssetDependencyGraph::BuildAssetSnapshot(
    const std::unordered_map<std::string, std::vector<std::string>> &dependenciesByAsset, uint64_t generation)
{
    if (generation == 0)
        throw std::invalid_argument("Asset dependency snapshot generation must be positive");
    auto snapshot = std::make_shared<AssetDependencySnapshot>();
    snapshot->m_generation = generation;
    snapshot->m_dependencies.reserve(dependenciesByAsset.size());
    for (const auto &[assetGuid, dependencies] : dependenciesByAsset) {
        if (assetGuid.empty())
            throw std::invalid_argument("Asset dependency snapshot contains an empty asset GUID");
        for (const auto &dependencyGuid : dependencies)
            AddEdge(*snapshot, assetGuid, dependencyGuid);
    }
    RebuildStatistics(*snapshot);
    return snapshot;
}

void AssetDependencyGraph::InstallAssetSnapshot(std::shared_ptr<const AssetDependencySnapshot> snapshot)
{
    if (!snapshot)
        throw std::invalid_argument("Asset dependency snapshot cannot be null");
    std::lock_guard<std::mutex> lock(m_assetWriteMutex);
    const auto current = GetAssetSnapshot();
    if (snapshot->GetGeneration() != current->GetGeneration() + 1)
        throw std::logic_error("Asset dependency snapshot generation is stale");
    std::atomic_store_explicit(&m_assetSnapshot, std::move(snapshot), std::memory_order_release);
}

void AssetDependencyGraph::AddRuntimeDependency(const std::string &objectGuid, const std::string &assetGuid)
{
    RequireEdge(objectGuid, assetGuid);
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    if (m_runtimeDependencies[objectGuid].insert(assetGuid).second)
        m_runtimeDependents[assetGuid].insert(objectGuid);
}

void AssetDependencyGraph::SetRuntimeDependencies(const std::string &objectGuid,
                                                  const std::unordered_set<std::string> &assetGuids)
{
    if (assetGuids.empty()) {
        ClearRuntimeDependenciesOf(objectGuid);
        return;
    }
    for (const auto &asset : assetGuids)
        RequireEdge(objectGuid, asset);

    const auto snapshot = GetAssetSnapshot();
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    if (snapshot->m_nodes.count(objectGuid) == 0)
        m_contentRevisions.erase(objectGuid);
    auto &current = m_runtimeDependencies[objectGuid];
    // Keep both indexes consistent for content changes arriving during extraction.
    for (auto it = current.begin(); it != current.end();) {
        if (assetGuids.count(*it)) {
            ++it;
            continue;
        }
        const auto reverse = m_runtimeDependents.find(*it);
        if (reverse != m_runtimeDependents.end()) {
            reverse->second.erase(objectGuid);
            if (reverse->second.empty())
                m_runtimeDependents.erase(reverse);
        }
        it = current.erase(it);
    }
    if (current.size() == assetGuids.size())
        return;
    for (const auto &asset : assetGuids)
        if (current.insert(asset).second)
            m_runtimeDependents[asset].insert(objectGuid);
}

void AssetDependencyGraph::RemoveRuntimeDependency(const std::string &objectGuid, const std::string &assetGuid)
{
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto forward = m_runtimeDependencies.find(objectGuid);
    if (forward != m_runtimeDependencies.end()) {
        forward->second.erase(assetGuid);
        if (forward->second.empty())
            m_runtimeDependencies.erase(forward);
    }
    const auto reverse = m_runtimeDependents.find(assetGuid);
    if (reverse != m_runtimeDependents.end()) {
        reverse->second.erase(objectGuid);
        if (reverse->second.empty())
            m_runtimeDependents.erase(reverse);
    }
}

void AssetDependencyGraph::ClearRuntimeDependenciesOf(const std::string &objectGuid)
{
    const auto snapshot = GetAssetSnapshot();
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    if (snapshot->m_nodes.count(objectGuid) == 0)
        m_contentRevisions.erase(objectGuid);
    const auto forward = m_runtimeDependencies.find(objectGuid);
    if (forward == m_runtimeDependencies.end())
        return;
    for (const auto &assetGuid : forward->second) {
        const auto reverse = m_runtimeDependents.find(assetGuid);
        if (reverse == m_runtimeDependents.end())
            continue;
        reverse->second.erase(objectGuid);
        if (reverse->second.empty())
            m_runtimeDependents.erase(reverse);
    }
    m_runtimeDependencies.erase(forward);
}

void AssetDependencyGraph::RekeyRuntimeDependencies(const std::string &oldOwner, const std::string &newOwner)
{
    if (oldOwner == newOwner)
        return;
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto source = m_runtimeDependencies.find(oldOwner);
    if (source == m_runtimeDependencies.end())
        return;
    auto destination =
        m_runtimeDependencies.count(newOwner) ? m_runtimeDependencies.at(newOwner) : std::unordered_set<std::string>{};
    destination.reserve(destination.size() + source->second.size());

    std::vector<std::unordered_set<std::string> *> reverseSets;
    std::vector<std::unordered_set<std::string> *> newlyInserted;
    reverseSets.reserve(source->second.size());
    newlyInserted.reserve(source->second.size());
    try {
        for (const auto &asset : source->second) {
            destination.insert(asset);
            auto &dependents = m_runtimeDependents.at(asset);
            reverseSets.push_back(&dependents);
            if (dependents.insert(newOwner).second)
                newlyInserted.push_back(&dependents);
        }
        m_runtimeDependencies.insert_or_assign(newOwner, std::move(destination));
    } catch (...) {
        for (auto *dependents : newlyInserted)
            dependents->erase(newOwner);
        throw;
    }

    for (auto *dependents : reverseSets)
        dependents->erase(oldOwner);
    m_runtimeDependencies.erase(source);
}

void AssetDependencyGraph::RemoveAsset(const std::string &guid)
{
    if (guid.empty())
        throw std::invalid_argument("Asset GUID cannot be empty");
    PublishAssetMutation([&](AssetDependencySnapshot &snapshot) { ClearEdgesOf(snapshot, guid); });
    const auto snapshot = GetAssetSnapshot();

    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    if (snapshot->m_nodes.count(guid) == 0)
        m_contentRevisions.erase(guid);
    const auto outgoing = m_runtimeDependencies.find(guid);
    if (outgoing != m_runtimeDependencies.end()) {
        for (const auto &assetGuid : outgoing->second) {
            const auto reverse = m_runtimeDependents.find(assetGuid);
            if (reverse == m_runtimeDependents.end())
                continue;
            reverse->second.erase(guid);
            if (reverse->second.empty())
                m_runtimeDependents.erase(reverse);
        }
        m_runtimeDependencies.erase(outgoing);
    }
}

std::unordered_set<std::string> AssetDependencyGraph::GetDependencies(const std::string &guid) const
{
    std::unordered_set<std::string> result;
    const auto snapshot = GetAssetSnapshot();
    const auto asset = snapshot->m_dependencies.find(guid);
    if (asset != snapshot->m_dependencies.end())
        result = asset->second;
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto runtime = m_runtimeDependencies.find(guid);
    if (runtime != m_runtimeDependencies.end())
        result.insert(runtime->second.begin(), runtime->second.end());
    return result;
}

std::unordered_map<std::string, std::unordered_set<std::string>>
AssetDependencyGraph::GetDependenciesBatch(const std::vector<std::string> &guids) const
{
    std::unordered_map<std::string, std::unordered_set<std::string>> result;
    result.reserve(guids.size());
    const auto snapshot = GetAssetSnapshot();
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    for (const auto &guid : guids) {
        auto &dependencies = result[guid];
        const auto asset = snapshot->m_dependencies.find(guid);
        if (asset != snapshot->m_dependencies.end())
            dependencies.insert(asset->second.begin(), asset->second.end());
        const auto runtime = m_runtimeDependencies.find(guid);
        if (runtime != m_runtimeDependencies.end())
            dependencies.insert(runtime->second.begin(), runtime->second.end());
        if (dependencies.empty())
            result.erase(guid);
    }
    return result;
}

std::unordered_set<std::string> AssetDependencyGraph::GetDependents(const std::string &guid) const
{
    std::unordered_set<std::string> result;
    const auto snapshot = GetAssetSnapshot();
    const auto asset = snapshot->m_dependents.find(guid);
    if (asset != snapshot->m_dependents.end())
        result = asset->second;
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto runtime = m_runtimeDependents.find(guid);
    if (runtime != m_runtimeDependents.end())
        result.insert(runtime->second.begin(), runtime->second.end());
    return result;
}

bool AssetDependencyGraph::HasRuntimeDependents(const std::string &guid) const
{
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto dependents = m_runtimeDependents.find(guid);
    return dependents != m_runtimeDependents.end() && !dependents->second.empty();
}

bool AssetDependencyGraph::HasDependency(const std::string &userGuid, const std::string &dependencyGuid) const
{
    const auto snapshot = GetAssetSnapshot();
    const auto asset = snapshot->m_dependencies.find(userGuid);
    if (asset != snapshot->m_dependencies.end() && asset->second.count(dependencyGuid) != 0)
        return true;
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto runtime = m_runtimeDependencies.find(userGuid);
    return runtime != m_runtimeDependencies.end() && runtime->second.count(dependencyGuid) != 0;
}

void AssetDependencyGraph::RegisterCallback(ResourceType type, AssetEventCallback callback)
{
    if (!callback)
        throw std::invalid_argument("Asset dependency callback cannot be empty");
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    m_callbacks[type].push_back(std::move(callback));
}

void AssetDependencyGraph::NotifyEvent(const std::string &guid, ResourceType type, AssetEvent event)
{
    PublishContentChange(guid);
    std::unordered_set<std::string> dependents;
    const auto snapshot = GetAssetSnapshot();
    const auto asset = snapshot->m_dependents.find(guid);
    if (event != AssetEvent::RuntimeModified && asset != snapshot->m_dependents.end())
        dependents = asset->second;

    std::vector<AssetEventCallback> callbacks;
    {
        std::lock_guard<std::mutex> lock(m_runtimeMutex);
        const auto runtime = m_runtimeDependents.find(guid);
        if (runtime != m_runtimeDependents.end())
            dependents.insert(runtime->second.begin(), runtime->second.end());
        const auto registered = m_callbacks.find(type);
        if (registered != m_callbacks.end())
            callbacks = registered->second;
    }

    if (dependents.empty() || callbacks.empty())
        return;
    // Every consumer observes a published asset, even if one instance cannot
    // accept it. Report the failure after broadcasting; never hide it.
    std::exception_ptr failure;
    for (const auto &dependentGuid : dependents)
        for (const auto &callback : callbacks) {
            try {
                callback(dependentGuid, guid, event);
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
    if (failure)
        std::rethrow_exception(failure);
}

void AssetDependencyGraph::SetRuntimeContentCallback(const std::string &owner, std::function<void()> callback)
{
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    if (callback)
        m_runtimeContentCallbacks[owner] = std::move(callback);
    else
        m_runtimeContentCallbacks.erase(owner);
}

void AssetDependencyGraph::PublishContentChange(const std::string &guid)
{
    if (guid.empty())
        throw std::invalid_argument("Asset content publication requires a GUID");
    const auto snapshot = GetAssetSnapshot();
    std::vector<std::function<void()>> notifications;
    {
        std::lock_guard<std::mutex> lock(m_runtimeMutex);
        if (m_contentSerial == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("Asset content revision exhausted");
        const auto revision = ++m_contentSerial;
        std::vector<std::string> pending{guid};
        std::unordered_set<std::string> visited;
        while (!pending.empty()) {
            auto current = std::move(pending.back());
            pending.pop_back();
            if (!visited.insert(current).second)
                continue;
            // Runtime consumers still receive the event. Only published content and
            // assets in the dependency snapshot own a persistent content revision.
            if (current == guid || snapshot->m_nodes.count(current))
                m_contentRevisions[current] = revision;
            const auto found = snapshot->m_dependents.find(current);
            if (found != snapshot->m_dependents.end())
                pending.insert(pending.end(), found->second.begin(), found->second.end());
            const auto runtime = m_runtimeDependents.find(current);
            if (runtime != m_runtimeDependents.end())
                pending.insert(pending.end(), runtime->second.begin(), runtime->second.end());
            const auto observer = m_runtimeContentCallbacks.find(current);
            if (observer != m_runtimeContentCallbacks.end())
                notifications.push_back(observer->second);
        }
    }
    // Match the existing publication callback boundary; never call scene users under the graph lock.
    for (const auto &notify : notifications)
        notify();
}

uint64_t AssetDependencyGraph::GetContentRevision(const std::string &guid) const
{
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    const auto found = m_contentRevisions.find(guid);
    return found == m_contentRevisions.end() ? 1 : found->second;
}

size_t AssetDependencyGraph::GetEdgeCount() const
{
    size_t count = GetAssetSnapshot()->GetEdgeCount();
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    for (const auto &[objectGuid, dependencies] : m_runtimeDependencies) {
        (void)objectGuid;
        count += dependencies.size();
    }
    return count;
}

size_t AssetDependencyGraph::GetNodeCount() const
{
    auto nodes = GetAssetSnapshot()->m_nodes;
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    for (const auto &[objectGuid, dependencies] : m_runtimeDependencies) {
        nodes.insert(objectGuid);
        nodes.insert(dependencies.begin(), dependencies.end());
    }
    return nodes.size();
}

void AssetDependencyGraph::Clear()
{
    {
        std::lock_guard<std::mutex> lock(m_assetWriteMutex);
        std::atomic_store_explicit(&m_assetSnapshot, std::make_shared<const AssetDependencySnapshot>(),
                                   std::memory_order_release);
    }
    std::lock_guard<std::mutex> lock(m_runtimeMutex);
    m_runtimeDependencies.clear();
    m_runtimeDependents.clear();
    m_callbacks.clear();
    m_contentRevisions.clear();
    m_runtimeContentCallbacks.clear();
    m_contentSerial = 1;
}

} // namespace infernux
