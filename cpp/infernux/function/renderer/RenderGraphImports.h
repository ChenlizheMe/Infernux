#pragma once

#include "RenderGraphIdentity.h"
#include "rhi/RhiDescriptors.h"
#include "rhi/RhiHandles.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace infernux
{

template <typename Tag> [[nodiscard]] constexpr uint64_t GraphStorageIdentity(rhi::Handle<Tag> handle) noexcept
{
    return handle.IsValid() ? static_cast<uint64_t>(handle.generation) << 32 | handle.index : 0;
}

[[nodiscard]] inline bool SameGraphBufferImportLayout(const rhi::BufferDesc &a, const rhi::BufferDesc &b) noexcept
{
    return a.byteSize == b.byteSize && a.usage == b.usage && a.memory == b.memory && a.queueAccess == b.queueAccess;
}

/// Maps physical storage to one versioned graph resource for the declaration epoch.
class GraphResourceImports
{
  public:
    struct Rebind
    {
        uint32_t resource;
        uint64_t before;
        uint64_t after;
        uint32_t bindings = 1;
    };

    [[nodiscard]] uint32_t Find(uint64_t storage) const noexcept
    {
        const auto found = m_resources.find(storage);
        return found == m_resources.end() ? GraphResourceHandle::InvalidId : found->second.resource;
    }

    void Bind(uint64_t storage, uint32_t id)
    {
        if (!storage)
            return;
        const auto [entry, inserted] = m_resources.try_emplace(storage, Import{id});
        if (!inserted && entry->second.resource == id)
            ++entry->second.bindings;
    }

    void Clear() noexcept
    {
        m_resources.clear();
    }

    /// Stage an exchange of physical storage without changing logical versions.
    /// Moving only part of an alias group or merging two resources requires recompilation.
    [[nodiscard]] bool PrepareRebind(std::vector<Rebind> changes, GraphResourceImports &prepared) const
    {
        std::sort(changes.begin(), changes.end(), [](const auto &a, const auto &b) { return a.resource < b.resource; });
        auto end = changes.begin();
        for (const auto &change : changes) {
            if (!change.after || !change.bindings)
                return false;
            if (end != changes.begin() && (end - 1)->resource == change.resource) {
                auto &replacement = *(end - 1);
                if (replacement.before != change.before || replacement.after != change.after)
                    return false;
                replacement.bindings += change.bindings;
            } else {
                *end++ = change;
            }
        }
        changes.erase(end, changes.end());
        auto resources = m_resources;
        for (const auto &change : changes) {
            if (!change.before)
                continue;
            const auto existing = resources.find(change.before);
            if (existing == resources.end() || existing->second.resource != change.resource ||
                existing->second.bindings != change.bindings)
                return false;
            resources.erase(existing);
        }
        // Remove every previous allocation before installing the destinations so swaps are atomic.
        for (const auto &change : changes)
            if (!resources.try_emplace(change.after, Import{change.resource, change.bindings}).second)
                return false;
        prepared.m_resources = std::move(resources);
        return true;
    }

  private:
    struct Import
    {
        uint32_t resource;
        uint32_t bindings = 1;
    };
    std::unordered_map<uint64_t, Import> m_resources;
};

} // namespace infernux
