#include "DeviceShaderProgram.h"

#include <function/renderer/rhi/RhiDevice.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace infernux
{

struct DeviceShaderProgram::Impl
{
    struct Entry
    {
        std::string name;
        rhi::ShaderStage stage;
        rhi::ShaderModuleHandle module;
    };
    rhi::Device &device;
    std::vector<Entry> entries;
    std::vector<ShaderResourceLayout> resources;
    std::vector<rhi::BindingLayoutHandle> layouts;
    std::vector<rhi::BindingLayoutHandle> ownedLayouts;
    uint32_t rootConstantBytes = 0;

    explicit Impl(rhi::Device &owner) : device(owner)
    {
    }
    ~Impl()
    {
        for (const auto &entry : entries)
            device.Release(entry.module);
        for (const auto layout : ownedLayouts)
            device.Release(layout);
    }
};

namespace
{
auto ResourceBindingKey(const rhi::BindingLayoutEntry &value)
{
    return std::tie(value.binding, value.type, value.count, value.depthRead, value.viewDimension, value.sampleType,
                    value.multisampled, value.storageFormat, value.storageAccess, value.samplerType,
                    value.minBufferBindingSize);
}

std::vector<ShaderStageSelection> SelectEntries(const ShaderTargetCode &program, const std::vector<uint32_t> &entries)
{
    std::vector<ShaderStageSelection> result;
    result.reserve(entries.size());
    for (const auto index : entries)
        result.push_back({program, index});
    return result;
}

std::vector<char> BuildEarlyFragmentTestsSpirv(const std::vector<char> &spirv, std::string_view entryPointName)
{
    if (spirv.size() < 20 || (spirv.size() % 4) != 0)
        return {};
    const auto *words = reinterpret_cast<const uint32_t *>(spirv.data());
    const size_t wordCount = spirv.size() / 4;
    if (words[0] != 0x07230203u)
        return {};

    uint32_t targetEntryPointId = 0;
    size_t lastEntryPointEnd = 0;
    for (size_t offset = 5; offset < wordCount;) {
        const uint16_t instWords = static_cast<uint16_t>(words[offset] >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(words[offset] & 0xFFFFu);
        if (instWords == 0 || offset + instWords > wordCount)
            return {};

        if (opcode == 15u) { // OpEntryPoint
            lastEntryPointEnd = offset + instWords;
            if (instWords >= 4 && words[offset + 1] == 4u) { // ExecutionModel::Fragment == 4
                const char *nameStart = reinterpret_cast<const char *>(&words[offset + 3]);
                const size_t maxBytes = (static_cast<size_t>(instWords) - 3u) * 4u;
                const void *nulPos = std::memchr(nameStart, '\0', maxBytes);
                if (nulPos) {
                    const std::string_view foundName(nameStart, static_cast<const char *>(nulPos) - nameStart);
                    if (foundName == entryPointName)
                        targetEntryPointId = words[offset + 2];
                }
            }
        } else if (opcode == 16u || opcode == 331u) { // OpExecutionMode / OpExecutionModeId
            if (instWords >= 3 && targetEntryPointId != 0 && words[offset + 1] == targetEntryPointId) {
                const uint32_t mode = words[offset + 2];
                // 9=EarlyFragmentTests, 12=DepthReplacing, 14=DepthGreater, 15=DepthLess,
                // 16=DepthUnchanged, 4446=PostDepthCoverage, 5027=StencilRefReplacingEXT
                if (mode == 9u || mode == 12u || mode == 14u || mode == 15u || mode == 16u || mode == 4446u ||
                    mode == 5027u) {
                    return {};
                }
            }
        } else if (opcode != 17u && opcode != 10u && opcode != 11u && opcode != 14u) {
            break;
        }
        offset += instWords;
    }

    if (targetEntryPointId == 0 || lastEntryPointEnd == 0)
        return {};

    std::vector<char> patched((wordCount + 3u) * 4u);
    auto *dst = reinterpret_cast<uint32_t *>(patched.data());
    std::memcpy(dst, words, lastEntryPointEnd * 4u);
    dst[lastEntryPointEnd + 0] = (3u << 16u) | 16u; // OpExecutionMode
    dst[lastEntryPointEnd + 1] = targetEntryPointId;
    dst[lastEntryPointEnd + 2] = 9u; // ExecutionMode::EarlyFragmentTests
    std::memcpy(dst + lastEntryPointEnd + 3u, words + lastEntryPointEnd, (wordCount - lastEntryPointEnd) * 4u);
    return patched;
}

} // namespace

std::vector<rhi::BindingLayoutDesc> DescribeShaderBindingLayouts(const ShaderStageLayout &linked)
{
    std::vector<rhi::BindingLayoutDesc> descriptions;
    for (const auto &resource : linked.resources) {
        if (resource.set >= rhi::GraphicsPipelineDesc::MaxBindingLayouts)
            throw std::invalid_argument("Shader exceeds the device program binding-set capacity: " + resource.name);
        descriptions.resize(std::max(descriptions.size(), static_cast<size_t>(resource.set) + 1));
        auto &set = descriptions[resource.set];
        if (set.entryCount == set.entries.size())
            throw std::invalid_argument("Shader binding set " + std::to_string(resource.set) + " exceeds " +
                                        std::to_string(set.entries.size()) + " entries at resource '" + resource.name +
                                        "'");
        set.entries[set.entryCount++] = resource.binding;
    }
    return descriptions;
}

std::vector<ShaderStageSelection> SelectGraphicsShaderEntries(const ShaderTargetCode &code)
{
    std::vector<ShaderStageSelection> result;
    for (uint32_t index = 0; index < code.entries.size(); ++index)
        if (code.entries[index].stage != rhi::ShaderStage::Compute)
            result.push_back({code, index});
    return result;
}

void ValidateDeviceShaderBindings(const std::vector<ShaderStageSelection> &entries)
{
    (void)DescribeShaderBindingLayouts(LinkShaderStages(entries));
}

ShaderStageLayout LinkShaderStages(const std::vector<ShaderStageSelection> &entries)
{
    ShaderStageLayout result;
    const ShaderEntryPointCode *vertex = nullptr;
    const ShaderEntryPointCode *fragment = nullptr;
    for (const auto &selection : entries) {
        const auto &code = selection.program;
        const auto &entry = code.entries.at(selection.entry);
        if (entry.stage == rhi::ShaderStage::Vertex)
            vertex = &entry;
        if (entry.stage == rhi::ShaderStage::Fragment)
            fragment = &entry;
        if (entry.rootConstants) {
            if (result.rootConstants && !(*result.rootConstants == *entry.rootConstants))
                throw std::invalid_argument("Shader stages disagree on per-execution values: " + entry.name);
            result.rootConstants = entry.rootConstants;
        }
        for (const auto &resource : code.resources) {
            const std::array<uint32_t, 2> key{resource.set, resource.binding.binding};
            if (std::find(entry.bindings.begin(), entry.bindings.end(), key) == entry.bindings.end())
                continue;
            const auto existing =
                std::find_if(result.resources.begin(), result.resources.end(), [&](const auto &value) {
                    return value.set == resource.set && value.binding.binding == resource.binding.binding;
                });
            if (existing == result.resources.end()) {
                result.resources.push_back(resource);
                result.resources.back().binding.visibility = entry.stage;
                continue;
            }
            if (ResourceBindingKey(existing->binding) != ResourceBindingKey(resource.binding) ||
                existing->name != resource.name ||
                (resource.binding.type == rhi::BindingType::UniformBuffer && !(existing->value == resource.value)))
                throw std::invalid_argument("Shader stages disagree on resource binding " +
                                            std::to_string(resource.set) + "/" +
                                            std::to_string(resource.binding.binding) + ": " + resource.name);
            existing->binding.visibility = existing->binding.visibility | entry.stage;
            existing->binding.readOnlyStorage &= resource.binding.readOnlyStorage;
        }
    }
    if (vertex && fragment) {
        for (const auto &input : fragment->inputs) {
            const auto output = std::find_if(vertex->outputs.begin(), vertex->outputs.end(),
                                             [&](const auto &value) { return value.location == input.location; });
            const auto context = "Fragment input '" + input.name + "' at location " + std::to_string(input.location);
            if (output == vertex->outputs.end())
                throw std::invalid_argument(context + " has no matching vertex output (" + vertex->name + " -> " +
                                            fragment->name + ")");
            if (output->scalar != input.scalar || output->components != input.components)
                throw std::invalid_argument(context + " does not match vertex output '" + output->name +
                                            "': scalar type or component count differs");
        }
    }
    std::sort(result.resources.begin(), result.resources.end(), [](const auto &first, const auto &second) {
        return std::tie(first.set, first.binding.binding) < std::tie(second.set, second.binding.binding);
    });
    return result;
}

std::vector<ShaderStageSelection> SelectMaterialShaderEntries(const ShaderProgramArtifact &program,
                                                              ShaderCompileTarget pass, ShaderCodeTarget target,
                                                              bool visibleInstances, bool includeFragment,
                                                              bool alphaClipEnabled, bool rigidGeometry)
{
    const auto *code = program.FindPassCode(pass, target);
    if (!code)
        throw std::invalid_argument("Material has no compiled pass for this device: " + program.key.ToString());
    std::vector<ShaderStageSelection> result;
    result.reserve(code->vertex ? 2 : 1);
    const auto indexOf = [&](const ShaderEntryPointCode *entry) {
        return static_cast<uint32_t>(entry - code->module->entries.data());
    };
    if (const auto *vertex = SelectMaterialVertexEntry(*code, visibleInstances, alphaClipEnabled, rigidGeometry))
        result.push_back({*code->module, indexOf(vertex)});
    if (includeFragment && code->fragment) {
        const ShaderEntryPointCode *fragment = code->fragment;
        if (!alphaClipEnabled) {
            const auto opaqueName = fragment->name + "_opaque";
            const auto &entries = code->module->entries;
            const auto found = std::find_if(entries.begin(), entries.end(), [&](const auto &entry) {
                return entry.stage == rhi::ShaderStage::Fragment && entry.name == opaqueName;
            });
            if (found != entries.end())
                fragment = &*found;
        }
        result.push_back({*code->module, indexOf(fragment)});
    }
    return result;
}

const ShaderEntryPointCode *SelectMaterialVertexEntry(const ShaderProgramArtifact::PassCode &pass,
                                                      bool visibleInstances, bool alphaClipEnabled,
                                                      bool rigidGeometry)
{
    if (!pass.vertex)
        return nullptr;
    const auto &entries = pass.module->entries;
    const ShaderEntryPointCode *base = pass.vertex;
    if (!alphaClipEnabled) {
        const auto opaqueName = base->name + "_opaque";
        const auto opaqueFound = std::find_if(entries.begin(), entries.end(), [&](const auto &entry) {
            return entry.stage == rhi::ShaderStage::Vertex && entry.name == opaqueName;
        });
        if (opaqueFound != entries.end())
            base = &*opaqueFound;
    }
    if (rigidGeometry && !visibleInstances) {
        const auto rigidName = base->name + "_rigid";
        const auto rigidFound = std::find_if(entries.begin(), entries.end(), [&](const auto &entry) {
            return entry.stage == rhi::ShaderStage::Vertex && entry.name == rigidName;
        });
        if (rigidFound != entries.end())
            base = &*rigidFound;
    }
    if (!visibleInstances)
        return base;
    const auto name = base->name + "_visible";
    const auto found = std::find_if(entries.begin(), entries.end(), [&](const auto &entry) {
        return entry.stage == rhi::ShaderStage::Vertex && entry.name == name;
    });
    if (found == entries.end())
        throw ShaderProgramSelectionError("Missing scene instance input entry: " + name);
    return &*found;
}

DeviceShaderProgram::DeviceShaderProgram(rhi::Device &device, const ShaderTargetCode &code,
                                         const std::vector<uint32_t> &entries,
                                         const std::vector<rhi::BindingLayoutHandle> &sharedLayouts)
    : DeviceShaderProgram(device, SelectEntries(code, entries), sharedLayouts)
{
}

DeviceShaderProgram::DeviceShaderProgram(rhi::Device &device, const std::vector<ShaderStageSelection> &entries,
                                         const std::vector<rhi::BindingLayoutHandle> &sharedLayouts,
                                         bool forceEarlyFragmentTests)
    : m_impl(std::make_unique<Impl>(device))
{
    auto linked = LinkShaderStages(entries);
    const auto descriptions = DescribeShaderBindingLayouts(linked);
    m_impl->resources = std::move(linked.resources);
    m_impl->rootConstantBytes = linked.rootConstants ? static_cast<uint32_t>(linked.rootConstants->byteSize) : 0;
    for (const auto &selection : entries) {
        const auto &code = selection.program;
        const auto &entry = code.entries.at(selection.entry);
        if (entry.sampleRateShading && !device.GetCapabilities().features.sampleRateShading)
            throw std::runtime_error("Device does not support per-sample fragment inputs: " + entry.name);
        const auto language =
            code.target == ShaderCodeTarget::SpirV ? rhi::ShaderSourceLanguage::SpirV : rhi::ShaderSourceLanguage::Wgsl;
        std::vector<char> patchedCode;
        if (forceEarlyFragmentTests && entry.stage == rhi::ShaderStage::Fragment &&
            code.target == ShaderCodeTarget::SpirV) {
            patchedCode = BuildEarlyFragmentTestsSpirv(entry.code, entry.name);
        }
        const auto *moduleData = patchedCode.empty() ? entry.code.data() : patchedCode.data();
        const size_t moduleBytes = patchedCode.empty() ? entry.code.size() : patchedCode.size();
        const auto module = device.CreateShaderModule({language, moduleData, moduleBytes});
        if (!module.IsValid())
            throw std::runtime_error("Device shader module creation failed: " + entry.name);
        m_impl->entries.push_back({entry.name, entry.stage, module});
    }
    for (size_t index = 0; index < descriptions.size(); ++index) {
        const bool shared = index < sharedLayouts.size() && sharedLayouts[index].IsValid();
        const auto layout = shared ? sharedLayouts[index] : device.CreateBindingLayout(descriptions[index]);
        if (!layout.IsValid())
            throw std::runtime_error("Device shader binding layout creation failed");
        m_impl->layouts.push_back(layout);
        if (!shared)
            m_impl->ownedLayouts.push_back(layout);
    }
}

DeviceShaderProgram::~DeviceShaderProgram() = default;

void DeviceShaderProgram::Apply(rhi::GraphicsPipelineDesc &pipeline) const
{
    for (const auto &entry : m_impl->entries) {
        if (m_impl->rootConstantBytes != 0)
            pipeline.pushConstantStages = pipeline.pushConstantStages | entry.stage;
        if (entry.stage == rhi::ShaderStage::Vertex) {
            pipeline.vertexShader = entry.module;
            pipeline.vertexEntryPoint = entry.name.c_str();
        } else if (entry.stage == rhi::ShaderStage::Fragment) {
            pipeline.fragmentShader = entry.module;
            pipeline.fragmentEntryPoint = entry.name.c_str();
        } else {
            throw std::logic_error("A graphics pipeline cannot contain a Compute entry");
        }
    }
    pipeline.bindingLayoutCount = static_cast<uint32_t>(m_impl->layouts.size());
    pipeline.pushConstantBytes = m_impl->rootConstantBytes;
    std::copy(m_impl->layouts.begin(), m_impl->layouts.end(), pipeline.bindingLayouts.begin());
}

void DeviceShaderProgram::Apply(rhi::ComputePipelineDesc &pipeline) const
{
    if (m_impl->entries.size() != 1 || m_impl->entries[0].stage != rhi::ShaderStage::Compute)
        throw std::logic_error("A Compute pipeline selects exactly one Compute entry");
    pipeline.computeShader = m_impl->entries[0].module;
    pipeline.entryPoint = m_impl->entries[0].name.c_str();
    pipeline.bindingLayoutCount = static_cast<uint32_t>(m_impl->layouts.size());
    pipeline.pushConstantBytes = m_impl->rootConstantBytes;
    std::copy(m_impl->layouts.begin(), m_impl->layouts.end(), pipeline.bindingLayouts.begin());
}

const std::vector<ShaderResourceLayout> &DeviceShaderProgram::GetResources() const noexcept
{
    return m_impl->resources;
}

const std::vector<rhi::BindingLayoutHandle> &DeviceShaderProgram::GetBindingLayouts() const noexcept
{
    return m_impl->layouts;
}

} // namespace infernux
