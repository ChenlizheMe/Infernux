// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace infernux::physics::inxphygpu
{
/// Shared programs belong to compute services, never to process teardown.
class InxPhyGpuKernelCache
{
    struct BindingIndex
    {
        size_t declaration;
        size_t resource;
    };

  public:
    struct Entry
    {
        ShaderCodeTarget target;
        std::shared_ptr<rhi::ComputeKernel> kernel;
        std::vector<rhi::ComputeBufferBinding> descriptors;
        std::vector<BindingIndex> indices;

        // The archive is published once. Retain positions, not pointers into the
        // reflection vectors, and check the complete layout in dispatch order.
        template <class Bindings, class Projection>
        bool Matches(const ShaderTargetCode &program, const ShaderEntryPointCode &entry, const Bindings &bindings,
                     Projection bindingOf) const
        {
            if (indices.size() != bindings.size() || descriptors.size() != bindings.size() ||
                entry.bindings.size() != bindings.size())
                return false;
            size_t i = 0;
            for (const auto &use : bindings) {
                const auto &expected = descriptors[i];
                const auto index = indices[i++];
                if (bindingOf(use) != expected.slot || index.resource >= program.resources.size() ||
                    entry.bindings[index.declaration] != std::array<uint32_t, 2>{0, expected.slot})
                    return false;
                const auto &resource = program.resources[index.resource];
                if (resource.set != 0 || resource.binding.binding != expected.slot ||
                    resource.binding.type != expected.type ||
                    resource.binding.readOnlyStorage != expected.readOnlyStorage)
                    return false;
            }
            return true;
        }
    };

    static std::shared_ptr<rhi::ComputeKernel> Acquire(rhi::ComputeHost &host, ShaderCodeTarget target,
                                                       const ShaderEntryPointCode &entry,
                                                       std::vector<rhi::ComputeBufferBinding> descriptors)
    {
        return AcquireLayout(host, target, entry, std::move(descriptors), {})->kernel;
    }

    template <class Bindings, class Projection>
    static std::shared_ptr<const Entry>
    AcquireReflected(rhi::ComputeHost &host, ShaderCodeTarget target, const ShaderTargetCode &program,
                     const ShaderEntryPointCode &entry, const Bindings &bindings, Projection bindingOf)
    {
        if (entry.bindings.size() != bindings.size())
            throw std::logic_error("inxphygpu step resource count for " + entry.name + ": shader declares " +
                                   std::to_string(entry.bindings.size()) + ", step binds " +
                                   std::to_string(bindings.size()));
        if (auto found = Find(host, target, entry,
                              [&](const Entry &item) { return item.Matches(program, entry, bindings, bindingOf); }))
            return found;

        std::vector<rhi::ComputeBufferBinding> descriptors;
        std::vector<BindingIndex> indices;
        descriptors.reserve(bindings.size());
        indices.reserve(bindings.size());
        for (const auto &use : bindings) {
            const auto binding = bindingOf(use);
            const std::array<uint32_t, 2> key{0, binding};
            const auto declaration = std::find(entry.bindings.begin(), entry.bindings.end(), key);
            if (declaration == entry.bindings.end())
                throw std::logic_error("inxphygpu step resource is absent from " + entry.name);
            const auto resource = std::find_if(program.resources.begin(), program.resources.end(), [&](const auto &r) {
                return r.set == key[0] && r.binding.binding == key[1];
            });
            if (resource == program.resources.end())
                throw std::logic_error("inxphygpu step resource has no layout in " + entry.name);
            descriptors.push_back({binding, resource->binding.type, resource->binding.readOnlyStorage});
            indices.push_back({static_cast<size_t>(declaration - entry.bindings.begin()),
                               static_cast<size_t>(resource - program.resources.begin())});
        }
        return AcquireLayout(host, target, entry, std::move(descriptors), std::move(indices));
    }

    static void Clear(const rhi::ComputeHost &host)
    {
        auto &cache = Instance();
        std::vector<std::unique_ptr<Owner>> retired;
        std::lock_guard lock(cache.mutex);
        cache.Retire(retired, [&](const auto &owner) { return owner.host.SharesServicesWith(host); });
    }

  private:
    struct Owner
    {
        explicit Owner(const rhi::ComputeHost &host) : host(host)
        {
        }
        rhi::ComputeHost host;
        std::unordered_map<const ShaderEntryPointCode *, std::vector<std::shared_ptr<Entry>>> entries;
    };
    struct Cache
    {
        std::mutex mutex;
        std::vector<std::unique_ptr<Owner>> owners;

        template <class Predicate> void Retire(std::vector<std::unique_ptr<Owner>> &retired, Predicate remove)
        {
            owners.erase(std::remove_if(owners.begin(), owners.end(),
                                        [&](auto &owner) {
                                            if (!remove(*owner))
                                                return false;
                                            retired.push_back(std::move(owner));
                                            return true;
                                        }),
                         owners.end());
        }
    };
    static Cache &Instance()
    {
        static Cache cache;
        return cache;
    }

    template <class Predicate>
    static std::shared_ptr<const Entry> Find(rhi::ComputeHost &host, ShaderCodeTarget target,
                                             const ShaderEntryPointCode &entry, Predicate matches,
                                             const std::shared_ptr<Entry> &created = {})
    {
        auto &cache = Instance();
        // Declare before the lock so native resources always retire after unlock.
        std::vector<std::unique_ptr<Owner>> retired;
        std::lock_guard lock(cache.mutex);
        cache.Retire(retired, [](const auto &owner) { return !owner.host.IsAlive(); });
        Owner *destination = nullptr;
        for (const auto &owner : cache.owners) {
            if (!owner->host.SharesServicesWith(host))
                continue;
            const auto found = owner->entries.find(&entry);
            if (found != owner->entries.end()) {
                for (const auto &item : found->second)
                    if (item->target == target && matches(*item))
                        return item;
            }
            // A permutation retains the canonical pipeline's service view.
            // Queue aliases can share a hit, but may retire independently.
            if (created && owner->host.GetServices() == created->kernel->GetHost().GetServices())
                destination = owner.get();
        }
        if (created && created->kernel->GetHost().SharesServicesWith(host)) {
            if (!destination) {
                cache.owners.push_back(std::make_unique<Owner>(created->kernel->GetHost()));
                destination = cache.owners.back().get();
            }
            destination->entries[&entry].push_back(created);
        }
        return created;
    }

    static std::shared_ptr<const Entry> AcquireLayout(rhi::ComputeHost &host, ShaderCodeTarget target,
                                                      const ShaderEntryPointCode &entry,
                                                      std::vector<rhi::ComputeBufferBinding> descriptors,
                                                      std::vector<BindingIndex> indices)
    {
        const auto matches = [](Entry &item, const auto &requested, auto &positions) {
            if (!SameBindings(item.descriptors, requested))
                return false;
            // Startup preparation can populate a kernel before its first reflected
            // use. Publish the indices once under the mutex, then never mutate them.
            if (item.indices.empty() && !positions.empty())
                item.indices = std::move(positions);
            return true;
        };
        if (auto found = Find(host, target, entry, [&](Entry &item) { return matches(item, descriptors, indices); }))
            return found;

        const auto bySlot = [](const auto &a, const auto &b) { return a.slot < b.slot; };
        std::shared_ptr<rhi::ComputeKernel> created;
        if (std::is_sorted(descriptors.begin(), descriptors.end(), bySlot)) {
            const rhi::ShaderModuleDesc shader{target == ShaderCodeTarget::SpirV ? rhi::ShaderSourceLanguage::SpirV
                                                                                 : rhi::ShaderSourceLanguage::Wgsl,
                                               entry.code.data(), entry.code.size()};
            created = std::make_shared<rhi::ComputeKernel>(host, shader, entry.name, descriptors, 0,
                                                           rhi::ComputeKernel::PipelineCreation::FirstDispatch);
        } else {
            auto sorted = descriptors;
            std::sort(sorted.begin(), sorted.end(), bySlot);
            created =
                std::make_shared<rhi::ComputeKernel>(Acquire(host, target, entry, std::move(sorted)), descriptors);
        }
        auto candidate =
            std::make_shared<Entry>(Entry{target, std::move(created), std::move(descriptors), std::move(indices)});
        return Find(
            host, target, entry, [&](Entry &item) { return matches(item, candidate->descriptors, candidate->indices); },
            candidate);
    }

    static bool SameBindings(const std::vector<rhi::ComputeBufferBinding> &first,
                             const std::vector<rhi::ComputeBufferBinding> &second)
    {
        return first.size() == second.size() &&
               std::equal(first.begin(), first.end(), second.begin(), [](const auto &a, const auto &b) {
                   return a.slot == b.slot && a.type == b.type && a.readOnlyStorage == b.readOnlyStorage;
               });
    }
};
} // namespace infernux::physics::inxphygpu
