// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <mutex>

namespace infernux::physics::inxphygpu
{
/// Shared programs belong to compute services, never to process teardown.
class InxPhyGpuKernelCache
{
  public:
    static std::shared_ptr<rhi::ComputeKernel> Acquire(rhi::ComputeHost &host, ShaderCodeTarget target,
                                                       const ShaderEntryPointCode &entry,
                                                       std::vector<rhi::ComputeBufferBinding> descriptors)
    {
        auto &cache = Instance();
        std::vector<std::unique_ptr<Entry>> expired;
        const auto matches = [&](const Entry &item) {
            return item.entry == &entry && item.target == target && item.host.SharesServicesWith(host) &&
                   SameBindings(item.descriptors, descriptors);
        };
        {
            std::lock_guard lock(cache.mutex);
            cache.entries.erase(std::remove_if(cache.entries.begin(), cache.entries.end(),
                                               [&](auto &item) {
                                                   if (item->host.IsAlive())
                                                       return false;
                                                   expired.push_back(std::move(item));
                                                   return true;
                                               }),
                                cache.entries.end());
            for (const auto &item : cache.entries)
                if (matches(*item))
                    return item->kernel;
        }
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
        {
            std::lock_guard lock(cache.mutex);
            for (const auto &item : cache.entries)
                if (matches(*item))
                    return item->kernel;
            if (host.IsAlive())
                cache.entries.push_back(
                    std::make_unique<Entry>(Entry{host, &entry, target, std::move(descriptors), created}));
        }
        return created;
    }

    static void Clear(const rhi::ComputeHost &host)
    {
        auto &cache = Instance();
        std::vector<std::unique_ptr<Entry>> retired;
        {
            std::lock_guard lock(cache.mutex);
            cache.entries.erase(std::remove_if(cache.entries.begin(), cache.entries.end(),
                                               [&](auto &item) {
                                                   if (!item->host.SharesServicesWith(host))
                                                       return false;
                                                   retired.push_back(std::move(item));
                                                   return true;
                                               }),
                                cache.entries.end());
        }
        // Driver/native owners can release resources outside the cache mutex.
    }

  private:
    struct Entry
    {
        rhi::ComputeHost host;
        const ShaderEntryPointCode *entry;
        ShaderCodeTarget target;
        std::vector<rhi::ComputeBufferBinding> descriptors;
        std::shared_ptr<rhi::ComputeKernel> kernel;
    };
    struct Cache
    {
        std::mutex mutex;
        std::vector<std::unique_ptr<Entry>> entries;
    };
    static Cache &Instance()
    {
        static Cache cache;
        return cache;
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
