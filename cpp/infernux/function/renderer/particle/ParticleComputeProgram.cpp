#include "ParticleComputePipeline.h"
#include "ParticleGpuRuntime.h"

#include <function/renderer/shader/ShaderTargetArchive.h>

#include <string_view>
#include <tuple>

namespace infernux::particle
{
namespace
{

auto BindingKey(const rhi::BindingLayoutEntry &entry)
{
    return std::tie(entry.binding, entry.type, entry.visibility, entry.count, entry.depthRead, entry.readOnlyStorage,
                    entry.viewDimension, entry.sampleType, entry.multisampled, entry.storageFormat,
                    entry.storageAccess, entry.samplerType, entry.minBufferBindingSize);
}

bool SameComputeCode(const ShaderTargetCode &left, const ShaderTargetCode &right)
{
    const auto &a = left.entries.front();
    const auto &b = right.entries.front();
    return left.target == right.target && a.name == b.name && a.stage == b.stage &&
           a.sampleRateShading == b.sampleRateShading && a.rootConstants == b.rootConstants &&
           a.bindings == b.bindings && a.code == b.code &&
           std::equal(left.resources.begin(), left.resources.end(), right.resources.begin(), right.resources.end(),
                      [](const auto &x, const auto &y) {
                          return x.name == y.name && x.set == y.set && BindingKey(x.binding) == BindingKey(y.binding) &&
                                 x.elementStride == y.elementStride && x.value == y.value;
                      });
}

} // namespace

ShaderTargetCode DecodeParticleComputeStage(std::string_view archive, ShaderCodeTarget expectedTarget, const char *stage)
{
    auto target = DecodeShaderTarget(archive);
    if (target.target != expectedTarget || target.entries.size() != 1 ||
        target.entries.front().stage != rhi::ShaderStage::Compute || target.entries.front().code.empty())
        throw std::invalid_argument(std::string("Invalid particle compute stage archive: ") + stage);
    return target;
}

std::shared_ptr<const ParticleComputeProgram>
ParticleComputeProgramCache::Acquire(const ShaderTargetCode &code,
                                     const std::vector<rhi::BindingLayoutHandle> &publishedLayouts)
{
    const auto &binary = code.entries.front().code;
    const auto hash = std::hash<std::string_view>{}({binary.data(), binary.size()});
    const auto [first, last] = m_reflected.equal_range(hash);
    for (auto it = first; it != last; ++it) {
        auto &entry = it->second;
        if (entry.layouts == publishedLayouts && SameComputeCode(entry.code, code)) {
            entry.lastUse = ++m_sequence;
            return entry.program;
        }
    }

    auto program = std::make_shared<const ParticleComputeProgram>(m_device, code, publishedLayouts);
    // Retain recent code across Stop and Play. In-use programs can also be
    // removed from the cache once the runtime releases its own reference.
    constexpr size_t retainedProgramCount = 256;
    if (m_reflected.size() >= retainedProgramCount) {
        auto oldest = m_reflected.end();
        for (auto it = m_reflected.begin(); it != m_reflected.end(); ++it) {
            if (it->second.program.use_count() == 1 &&
                (oldest == m_reflected.end() || it->second.lastUse < oldest->second.lastUse))
                oldest = it;
        }
        if (oldest != m_reflected.end())
            m_reflected.erase(oldest);
    }
    m_reflected.emplace(hash, ReflectedProgram{code, publishedLayouts, program, ++m_sequence});
    return program;
}

rhi::BindingLayoutHandle ParticleComputeProgramCache::AcquireStorageLayout(uint32_t bindingCount)
{
    auto &layout = m_storageLayouts.at(bindingCount);
    if (!layout.IsValid()) {
        rhi::BindingLayoutDesc description;
        description.entryCount = bindingCount;
        for (uint32_t binding = 0; binding < bindingCount; ++binding)
            description.entries[binding] = {binding, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute, 1};
        layout = m_device.CreateBindingLayout(description);
    }
    return layout;
}

ParticleComputeProgramCache::~ParticleComputeProgramCache()
{
    m_reflected.clear();
    for (const auto layout : m_storageLayouts)
        m_device.Release(layout);
}

} // namespace infernux::particle
