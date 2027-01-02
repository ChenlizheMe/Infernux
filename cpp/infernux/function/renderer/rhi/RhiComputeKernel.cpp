#include "RhiComputeKernel.h"
#include "RhiUpload.h"
#include <core/log/InxLog.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace infernux::rhi
{

struct ComputeReplayCache
{
    std::vector<std::shared_ptr<ComputeBufferAllocation>> allocations;
    std::vector<std::shared_ptr<ComputeKernel>> kernels;
    std::vector<std::shared_ptr<const void>> bindingGroups;
    std::shared_ptr<RecordedComputeCommands> commands;
    bool indirectBarrier = false;
};

struct ComputeKernel::RetainedBindingGroup
{
    ComputeHost host;
    BindGroupDesc description;
    BindGroupHandle group;
    std::vector<std::shared_ptr<ComputeBufferAllocation>> allocations;
    std::shared_ptr<const ComputeGraphReads> reads;

    RetainedBindingGroup(ComputeHost &owner, BindGroupDesc bindings,
                         std::vector<std::shared_ptr<ComputeBufferAllocation>> storage,
                         std::shared_ptr<const ComputeGraphReads> publications)
        : host(owner), description(std::move(bindings)), allocations(std::move(storage)), reads(std::move(publications))
    {
        group = host.device.CreateBindGroup(description);
        if (!group.IsValid())
            throw std::runtime_error("Failed to create compute shader resource bindings");
    }

    ~RetainedBindingGroup()
    {
        if (host.IsAlive())
            host.device.Release(group);
    }

    [[nodiscard]] bool Matches(const BindGroupDesc &value) const noexcept
    {
        if (description.bufferCount != value.bufferCount || description.textureCount != value.textureCount)
            return false;
        for (size_t i = 0; i < value.bufferCount; ++i) {
            const auto &a = description.buffers[i], &b = value.buffers[i];
            if (a.binding != b.binding || a.type != b.type || a.buffer != b.buffer || a.offset != b.offset ||
                a.byteSize != b.byteSize)
                return false;
        }
        for (size_t i = 0; i < value.textureCount; ++i) {
            const auto &a = description.textures[i], &b = value.textures[i];
            if (a.binding != b.binding || a.type != b.type || a.texture != b.texture || a.sampler != b.sampler ||
                a.depthRead != b.depthRead)
                return false;
        }
        return true;
    }
};

namespace
{

std::vector<ComputeBufferSlice> WorkBufferSlices(const std::vector<ComputeWorkBinding> &bindings)
{
    std::vector<ComputeBufferSlice> slices;
    for (size_t index = 0; index < bindings.size(); ++index) {
        const auto &binding = bindings[index];
        if (binding.bindSlice) {
            if (slices.empty())
                slices.resize(bindings.size());
            slices[index] = {binding.range.offset, binding.range.byteSize};
        }
    }
    return slices;
}
bool Writes(ComputeBufferAccess access) noexcept
{
    return (static_cast<uint8_t>(access) & static_cast<uint8_t>(ComputeBufferAccess::Write)) != 0;
}

bool Reads(ComputeBufferAccess access) noexcept
{
    return (static_cast<uint8_t>(access) & static_cast<uint8_t>(ComputeBufferAccess::Read)) != 0;
}

bool ReadsPrefix(const std::optional<ComputePrefixAccess> &prefix, uint32_t binding) noexcept
{
    return prefix && prefix->access == ComputeBufferAccess::Read && prefix->payload.binding == binding;
}

template <typename DescribeBuffer>
void ValidatePrefixAccess(const ComputePrefixAccess &prefix, const std::vector<ComputeBufferAccess> &accesses,
                          const std::vector<ComputeBufferAccess> &shaderAccesses, DescribeBuffer describe,
                          std::array<uint32_t, 3> groups, bool indirect, bool hasCompleteWrites)
{
    const auto &[width, height, depth] = prefix.workgroupSize;
    if (indirect || hasCompleteWrites || !width || height != 1 || depth != 1 || groups[1] != 1 || groups[2] != 1)
        throw std::invalid_argument("Counted compute work requires a direct row dispatch with conditional writes");
    const auto count = prefix.count.binding;
    const auto payload = prefix.payload.binding;
    if (count >= accesses.size() || payload >= accesses.size() || count == payload ||
        accesses[count] != ComputeBufferAccess::Read || shaderAccesses[count] != ComputeBufferAccess::Read ||
        (prefix.access != ComputeBufferAccess::Read && prefix.access != ComputeBufferAccess::Write) ||
        accesses[payload] != prefix.access ||
        Reads(prefix.access) != (shaderAccesses[payload] == ComputeBufferAccess::Read))
        throw std::invalid_argument("Counted compute access requires separate count and payload binding roles");
    const auto &countDesc = describe(count);
    if (countDesc.scalarType != ComputeScalarType::UInt32 || countDesc.lanes != 1 ||
        prefix.count.byteSize != sizeof(uint32_t) || prefix.count.offset % sizeof(uint32_t))
        throw std::invalid_argument("Counted compute work requires one aligned uint32 count");
    const auto stride = describe(payload).GetElementStride();
    if (!stride || prefix.payload.offset % stride || !prefix.payload.byteSize || prefix.payload.byteSize % stride ||
        prefix.payload.byteSize / stride > (std::numeric_limits<uint32_t>::max)())
        throw std::invalid_argument("Counted compute payload requires aligned rows with uint32 capacity");
    if (uint64_t{groups[0]} * width < prefix.payload.byteSize / stride)
        throw std::invalid_argument("Counted compute invocation range does not cover the payload capacity");
}

template <typename Storage> struct PrefixValue
{
    Storage count;
    Storage payload;
    uint64_t countOffset;
    uint64_t payloadOffset;
    uint64_t capacityBytes;
    uint32_t stride;

    bool operator==(const PrefixValue &other) const noexcept
    {
        return count == other.count && payload == other.payload && countOffset == other.countOffset &&
               payloadOffset == other.payloadOffset && capacityBytes == other.capacityBytes && stride == other.stride;
    }
};

template <typename Storage>
void RequirePrefix(const std::vector<PrefixValue<Storage>> &values, const PrefixValue<Storage> &wanted)
{
    if (std::find(values.begin(), values.end(), wanted) == values.end())
        throw std::invalid_argument("Counted compute read requires a matching current count and payload writer");
}

template <typename Storage> void InvalidatePrefixes(std::vector<PrefixValue<Storage>> &values, Storage written)
{
    values.erase(std::remove_if(values.begin(), values.end(),
                                [&](const auto &value) { return value.count == written || value.payload == written; }),
                 values.end());
}

void ValidateIndirectRange(const ComputeBufferDesc &desc, uint64_t offset)
{
    if (!HasBufferUsage(desc.usage, BufferUsageFlags::Indirect))
        throw std::invalid_argument("Indirect arguments require an allocation with Indirect usage");
    const auto capacity = desc.GetByteSize();
    if (offset % sizeof(uint32_t) || offset > capacity || ComputeIndirectArguments::ByteSize > capacity - offset)
        throw std::out_of_range("Indirect arguments require twelve aligned bytes within their allocation");
}

std::vector<uint32_t> SequentialBindings(uint32_t count)
{
    std::vector<uint32_t> result(count);
    for (uint32_t index = 0; index < count; ++index)
        result[index] = index;
    return result;
}

std::vector<ComputeBufferBinding> StorageBindings(std::vector<uint32_t> slots)
{
    std::vector<ComputeBufferBinding> result;
    result.reserve(slots.size());
    for (const auto slot : slots)
        result.push_back({slot, BindingType::StorageBuffer});
    return result;
}
} // namespace

ComputeKernel::ComputeKernel(ComputeHost &host, const uint32_t *spirvWords, size_t wordCount,
                             uint32_t bufferBindingCount, uint32_t pushConstantBytes)
    : ComputeKernel(host, spirvWords, wordCount, SequentialBindings(bufferBindingCount), pushConstantBytes)
{
}

ComputeKernel::ComputeKernel(ComputeHost &host, const uint32_t *spirvWords, size_t wordCount,
                             std::vector<uint32_t> bufferBindings, uint32_t pushConstantBytes)
    : ComputeKernel(host, spirvWords, wordCount, StorageBindings(std::move(bufferBindings)), pushConstantBytes)
{
}

ComputeKernel::ComputeKernel(ComputeHost &host, const uint32_t *spirvWords, size_t wordCount,
                             std::vector<ComputeBufferBinding> bufferBindings, uint32_t pushConstantBytes)
    : ComputeKernel(host, ShaderModuleDesc::FromSpirV(spirvWords, wordCount), "main", std::move(bufferBindings),
                    pushConstantBytes)
{
}

ComputeKernel::ComputeKernel(ComputeHost &host, const ShaderModuleDesc &shaderDesc, const std::string &entryPoint,
                             std::vector<ComputeBufferBinding> bufferBindings, uint32_t pushConstantBytes,
                             PipelineCreation creation, std::shared_ptr<const ShaderTargetCode> graphProgram)
    : m_host(host), m_graphProgram(std::move(graphProgram)), m_entryPoint(entryPoint),
      m_pushConstantBytes(pushConstantBytes)
{
    if (!m_host.IsAlive())
        throw std::runtime_error("Compute kernel device is retired");
    if (bufferBindings.size() > BindingLayoutDesc::MaxEntries)
        throw std::invalid_argument("Compute kernel has too many buffer bindings");
    m_bufferBindings.reserve(bufferBindings.size());
    m_bufferBindingTypes.reserve(bufferBindings.size());
    m_defaultBufferAccesses.reserve(bufferBindings.size());
    // Reflected binding labels are independent of the descriptor-entry capacity.
    for (size_t index = 0; index < bufferBindings.size(); ++index) {
        const auto binding = bufferBindings[index];
        for (size_t previous = 0; previous < index; ++previous)
            if (bufferBindings[previous].slot == binding.slot)
                throw std::invalid_argument("Compute kernel buffer bindings must be unique");
        if (binding.type != BindingType::StorageBuffer && binding.type != BindingType::UniformBuffer)
            throw std::invalid_argument("Compute kernel accepts only storage or uniform buffers");
        m_bufferBindings.push_back(binding.slot);
        m_bufferBindingTypes.push_back(binding.type);
        m_defaultBufferAccesses.push_back(binding.type == BindingType::UniformBuffer || binding.readOnlyStorage
                                              ? ComputeBufferAccess::Read
                                              : ComputeBufferAccess::ReadWrite);
    }

    BindingLayoutDesc layoutDesc;
    for (size_t index = 0; index < m_bufferBindings.size(); ++index) {
        layoutDesc.entries[index] = {m_bufferBindings[index], m_bufferBindingTypes[index], ShaderStage::Compute, 1};
        layoutDesc.entries[index].readOnlyStorage = bufferBindings[index].readOnlyStorage;
    }
    layoutDesc.entryCount = static_cast<uint32_t>(m_bufferBindings.size());
    if (m_graphProgram) {
        const auto entry = std::find_if(m_graphProgram->entries.begin(), m_graphProgram->entries.end(),
                                        [&](const auto &value) { return value.name == entryPoint; });
        if (entry == m_graphProgram->entries.end())
            throw std::invalid_argument("Graph compute metadata is missing its entry: " + entryPoint);
        m_graphWorkgroupSize = entry->workgroupSize;
        for (const auto &address : entry->bindings) {
            if (address[0] == 0 &&
                std::find(m_bufferBindings.begin(), m_bufferBindings.end(), address[1]) != m_bufferBindings.end())
                continue;
            const auto resource = std::find_if(
                m_graphProgram->resources.begin(), m_graphProgram->resources.end(),
                [&](const auto &value) { return value.set == address[0] && value.binding.binding == address[1]; });
            if (resource == m_graphProgram->resources.end() || resource->set != 0)
                throw std::invalid_argument("Graph compute reads must use reflected descriptors in group 0");
            const auto &binding = resource->binding;
            if ((binding.type != BindingType::StorageBuffer || !binding.readOnlyStorage) &&
                binding.type != BindingType::SampledTexture && binding.type != BindingType::StorageTexture &&
                binding.type != BindingType::Sampler)
                throw std::invalid_argument("Graph compute binding must be a read-only buffer, image or sampler: " +
                                            resource->name);
            if (layoutDesc.entryCount == BindingLayoutDesc::MaxEntries)
                throw std::invalid_argument("Graph compute exceeds the descriptor layout capacity");
            layoutDesc.entries[layoutDesc.entryCount++] = binding;
            m_graphReadBindings.push_back(*resource);
        }
    }
    if (std::count_if(m_graphReadBindings.begin(), m_graphReadBindings.end(), [](const auto &resource) {
            return resource.binding.type != BindingType::StorageBuffer;
        }) > BindGroupDesc::MaxTextureBindings)
        throw std::invalid_argument("Graph compute exceeds the sampled descriptor capacity");
    const auto &deviceCaps = host.device.GetCapabilities();
    const uint32_t storageBufferCount =
        static_cast<uint32_t>(
            std::count(m_bufferBindingTypes.begin(), m_bufferBindingTypes.end(), BindingType::StorageBuffer)) +
        static_cast<uint32_t>(
            std::count_if(m_graphReadBindings.begin(), m_graphReadBindings.end(),
                          [](const auto &resource) { return resource.binding.type == BindingType::StorageBuffer; }));
    if (deviceCaps.limits.maxStorageBuffersPerStage > 0 &&
        storageBufferCount > deviceCaps.limits.maxStorageBuffersPerStage) {
        throw std::runtime_error("Compute kernel storage buffer bindings (" + std::to_string(storageBufferCount) +
                                 ") exceed device stage limit (" +
                                 std::to_string(deviceCaps.limits.maxStorageBuffersPerStage) + ")");
    }
    if (m_pushConstantBytes > 0 && deviceCaps.limits.maxPushConstantBytes > 0 &&
        m_pushConstantBytes > deviceCaps.limits.maxPushConstantBytes) {
        throw std::runtime_error("Compute kernel push-constant bytes (" + std::to_string(m_pushConstantBytes) +
                                 ") exceed device limit (" + std::to_string(deviceCaps.limits.maxPushConstantBytes) +
                                 ")");
    }
    if (creation == PipelineCreation::FirstDispatch) {
        if (!shaderDesc.code || !shaderDesc.byteSize)
            throw std::invalid_argument("Compute kernel requires shader code");
        const auto words = shaderDesc.byteSize / sizeof(uint32_t) + (shaderDesc.byteSize % sizeof(uint32_t) != 0);
        m_deferredPipeline.emplace(
            DeferredPipeline{std::vector<uint32_t>(words), shaderDesc.byteSize, shaderDesc.language, entryPoint});
        std::memcpy(m_deferredPipeline->code.data(), shaderDesc.code, shaderDesc.byteSize);
    }
    m_layout = host.device.CreateBindingLayout(layoutDesc);
    if (!m_layout.IsValid())
        throw std::runtime_error("Failed to create compute kernel binding layout");
    if (!m_deferredPipeline && !BuildPipeline(shaderDesc, entryPoint)) {
        host.device.Release(m_layout);
        m_layout = {};
        throw std::runtime_error("Failed to create compute kernel pipeline");
    }
}

ComputeKernel::ComputeKernel(std::shared_ptr<ComputeKernel> pipeline,
                             const std::vector<ComputeBufferBinding> &bufferBindings)
    : m_host(pipeline->m_host),
      m_sharedPipeline(pipeline->m_sharedPipeline ? pipeline->m_sharedPipeline : std::move(pipeline)),
      m_entryPoint(m_sharedPipeline->m_entryPoint), m_pushConstantBytes(m_sharedPipeline->m_pushConstantBytes)
{
    const auto &owner = *m_sharedPipeline;
    if (owner.m_graphProgram || bufferBindings.size() != owner.m_bufferBindings.size())
        throw std::invalid_argument("Shared compute pipeline requires the same buffer layout");
    for (const auto &binding : bufferBindings) {
        const auto found = std::find(owner.m_bufferBindings.begin(), owner.m_bufferBindings.end(), binding.slot);
        if (found == owner.m_bufferBindings.end() ||
            std::find(m_bufferBindings.begin(), m_bufferBindings.end(), binding.slot) != m_bufferBindings.end())
            throw std::invalid_argument("Shared compute pipeline requires a permutation of its buffer slots");
        const auto index = static_cast<size_t>(found - owner.m_bufferBindings.begin());
        m_bufferBindings.push_back(binding.slot);
        m_bufferBindingTypes.push_back(owner.m_bufferBindingTypes[index]);
        m_defaultBufferAccesses.push_back(owner.m_defaultBufferAccesses[index]);
    }
}

ComputePipelineDesc ComputeKernel::DescribePipeline(ShaderModuleHandle shader, const std::string &entryPoint) const
{
    ComputePipelineDesc desc;
    desc.computeShader = shader;
    desc.entryPoint = entryPoint.c_str();
    desc.bindingLayouts[0] = m_layout;
    desc.bindingLayoutCount = 1;
    desc.pushConstantBytes = m_pushConstantBytes;
    return desc;
}

bool ComputeKernel::BuildPipeline(const ShaderModuleDesc &shaderDesc, const std::string &entryPoint)
{
    const auto shader = m_host.device.CreateShaderModule(shaderDesc);
    if (shader.IsValid())
        m_pipeline = m_host.device.CreateComputePipeline(DescribePipeline(shader, entryPoint));
    m_host.device.Release(shader);
    return m_pipeline.IsValid();
}

bool ComputeKernel::TryPreparePipeline()
{
    m_host.RequireAlive();
    return PreparePipeline(false);
}

void ComputeKernel::WaitForPipeline()
{
    m_host.RequireAlive();
    (void)PreparePipeline(true);
}

bool ComputeKernel::PreparePipeline(bool wait)
{
    if (m_sharedPipeline)
        return m_sharedPipeline->PreparePipeline(wait);
    if (!m_deferredPipeline)
        return true;
    const auto &source = *m_deferredPipeline;
    const ShaderModuleDesc shaderDesc{source.language, source.code.data(), source.byteSize};
    if (!wait && !m_pendingPipeline) {
        auto &pending = m_pendingPipeline.emplace();
        pending.shader = m_host.device.CreateShaderModule(shaderDesc);
        if (pending.shader.IsValid())
            pending.preparation =
                m_host.device.PrepareComputePipeline(DescribePipeline(pending.shader, source.entryPoint));
    }
    if (m_pendingPipeline) {
        auto &pending = *m_pendingPipeline;
        if (!pending.preparation.IsReady()) {
            if (!wait)
                return false;
            if (pending.preparation.wait)
                pending.preparation.wait();
            else
                JobSystem::Get().WaitPassiveCompletion(pending.preparation.completion);
        }
        auto finished = std::move(pending.preparation);
        m_host.device.Release(pending.shader);
        m_pendingPipeline.reset();
        if (finished.publish)
            m_pipeline = finished.publish();
    } else {
        (void)BuildPipeline(shaderDesc, source.entryPoint);
    }
    if (!m_pipeline.IsValid())
        throw std::runtime_error("Failed to create compute kernel pipeline: " + source.entryPoint);
    m_deferredPipeline.reset();
    return true;
}

ComputeKernel::~ComputeKernel()
{
    Destroy();
}

uint32_t ComputeKernel::GetBufferBindingCount() const noexcept
{
    return static_cast<uint32_t>(m_bufferBindings.size());
}

const std::vector<uint32_t> &ComputeKernel::GetBufferBindings() const noexcept
{
    return m_bufferBindings;
}

uint32_t ComputeKernel::GetPushConstantBytes() const noexcept
{
    return m_pushConstantBytes;
}

void ComputeKernel::Dispatch(std::vector<std::shared_ptr<ComputeBuffer>> buffers, const void *pushConstants,
                             uint32_t pushConstantBytes, uint32_t groupCountX, uint32_t groupCountY,
                             uint32_t groupCountZ)
{
    if (pushConstantBytes > 0 && !pushConstants)
        throw std::invalid_argument("Compute kernel push constants cannot be null");
    std::vector<uint8_t> constants(pushConstantBytes);
    if (pushConstantBytes > 0)
        std::memcpy(constants.data(), pushConstants, pushConstantBytes);
    SubmitComputeBatch(m_host, {{shared_from_this(), std::move(buffers), m_defaultBufferAccesses, std::move(constants),
                                 groupCountX, groupCountY, groupCountZ}});
}

ComputeKernel::PreparedDispatch ComputeKernel::PrepareDispatch(
    std::vector<std::shared_ptr<ComputeBuffer>> buffers, std::vector<ComputeBufferAccess> bufferAccesses,
    std::vector<uint8_t> pushConstants, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
    std::optional<ComputeDispatchProof> proof, std::optional<ComputeIndirectArguments> indirectArguments,
    std::shared_ptr<const ComputeGraphReads> graphReads, std::vector<ComputeBufferSlice> bufferSlices)
{
    auto result = CaptureDispatch(std::move(buffers), std::move(bufferAccesses), std::move(pushConstants), groupCountX,
                                  groupCountY, groupCountZ, std::move(proof), std::move(indirectArguments), graphReads,
                                  std::move(bufferSlices));
    if (!result.pipeline.IsValid()) {
        (void)PreparePipeline(true);
        result.pipeline = PipelineHandle();
        BindDispatchStorage(result, std::move(graphReads));
    }
    return result;
}

ComputeKernel::PreparedDispatch ComputeKernel::CaptureDispatch(
    std::vector<std::shared_ptr<ComputeBuffer>> buffers, std::vector<ComputeBufferAccess> bufferAccesses,
    std::vector<uint8_t> pushConstants, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
    std::optional<ComputeDispatchProof> proof, std::optional<ComputeIndirectArguments> indirectArguments,
    std::shared_ptr<const ComputeGraphReads> graphReads, std::vector<ComputeBufferSlice> bufferSlices)
{
    if (!m_graphReadBindings.empty() && !graphReads)
        throw std::invalid_argument("This compute kernel reads graph resources; record its Work in a RenderGraph");
    if (bufferAccesses.size() != buffers.size())
        throw std::invalid_argument("Compute kernel buffer access count does not match its resource bindings");
    ValidateDispatch(bufferAccesses, pushConstants.size(), groupCountX, groupCountY, groupCountZ,
                     indirectArguments.has_value());
    for (const auto &buffer : buffers)
        if (!buffer || !buffer->GetHost().SharesServicesWith(m_host))
            throw std::invalid_argument("Compute kernel buffers must belong to its host");
    if (!bufferSlices.empty()) {
        if (bufferSlices.size() != buffers.size())
            throw std::invalid_argument("Compute buffer slices must match the shader buffer bindings");
        const auto &capabilities = m_host.device.GetCapabilities();
        for (size_t index = 0; index < bufferSlices.size(); ++index) {
            const auto &slice = bufferSlices[index];
            if (!slice.byteSize)
                continue;
            if (m_bufferBindingTypes[index] != BindingType::StorageBuffer ||
                !capabilities.IsStorageBufferRangeValid(slice.offset, slice.byteSize))
                throw std::invalid_argument("Compute storage view at byte offset " + std::to_string(slice.offset) +
                                            " with size " + std::to_string(slice.byteSize) + " requires alignment " +
                                            std::to_string(capabilities.limits.minStorageBufferOffsetAlignment) +
                                            " and a size at most " +
                                            std::to_string(capabilities.portable.maxStorageBufferBinding));
            buffers[index]->ValidateRange(slice.offset, slice.byteSize);
        }
    }
    if (proof) {
        const auto validate = [&](const auto &ranges, ComputeBufferAccess required) {
            for (const auto &range : ranges) {
                if (range.binding >= buffers.size() ||
                    (static_cast<uint8_t>(bufferAccesses[range.binding]) & static_cast<uint8_t>(required)) == 0)
                    throw std::invalid_argument("Compute proof range must name a binding with matching access");
                buffers[range.binding]->ValidateRange(range.offset, range.byteSize);
            }
        };
        validate(proof->reads, ComputeBufferAccess::Read);
        validate(proof->writes, ComputeBufferAccess::Write);
        if (proof->prefix) {
            const auto &prefix = *proof->prefix;
            ValidatePrefixAccess(
                prefix, bufferAccesses, m_defaultBufferAccesses,
                [&](uint32_t index) -> const ComputeBufferDesc & { return buffers[index]->GetDesc(); },
                {groupCountX, groupCountY, groupCountZ}, indirectArguments.has_value(), !proof->writes.empty());
            buffers[prefix.count.binding]->ValidateRange(prefix.count.offset, prefix.count.byteSize);
            buffers[prefix.payload.binding]->ValidateRange(prefix.payload.offset, prefix.payload.byteSize);
        }
    }
    PreparedDispatch result;
    result.kernel = shared_from_this();
    result.bufferSlices = std::move(bufferSlices);
    // An indirect argument occupies one additional entry in both arrays.
    const size_t storageCount = buffers.size() + indirectArguments.has_value();
    result.allocations.reserve(storageCount);
    result.states.reserve(storageCount);
    for (size_t index = 0; index < buffers.size(); ++index) {
        const auto &buffer = buffers[index];
        if (buffer->IsFrozen() &&
            (static_cast<uint8_t>(bufferAccesses[index]) & static_cast<uint8_t>(ComputeBufferAccess::Write)))
            throw std::invalid_argument("A frozen compute value cannot be written");
        result.allocations.push_back(buffer->GetAllocation());
        result.states.push_back(buffer->m_state);
    }
    if (proof && proof->prefix) {
        const auto &prefix = *proof->prefix;
        const auto &count = result.allocations[prefix.count.binding];
        const auto &payload = result.allocations[prefix.payload.binding];
        if (count == payload)
            throw std::invalid_argument("Counted compute count and payload require distinct allocations");
        for (size_t index = 0; index < result.allocations.size(); ++index) {
            if ((Writes(bufferAccesses[index]) && result.allocations[index] == count) ||
                (index != prefix.payload.binding && result.allocations[index] == payload &&
                 (Writes(bufferAccesses[index]) || Writes(prefix.access))))
                throw std::invalid_argument("Counted compute bindings alias writable count or payload storage");
        }
    }
    if (const auto pipeline = PipelineHandle(); pipeline.IsValid()) {
        result.pipeline = pipeline;
        BindDispatchStorage(result, std::move(graphReads));
    }
    result.bufferAccesses = std::move(bufferAccesses);
    result.pushConstants = std::move(pushConstants);
    result.groupCountX = groupCountX;
    result.groupCountY = groupCountY;
    result.groupCountZ = groupCountZ;
    result.proof = std::move(proof);
    if (indirectArguments) {
        const auto &arguments = *indirectArguments;
        if (!arguments.buffer || !arguments.buffer->GetHost().SharesServicesWith(m_host))
            throw std::invalid_argument("Indirect arguments must belong to the kernel host");
        ValidateIndirectRange(arguments.buffer->GetDesc(), arguments.offset);
        const auto allocation = arguments.buffer->GetAllocation();
        for (size_t index = 0; index < result.allocations.size(); ++index)
            if (result.allocations[index] == allocation &&
                (m_defaultBufferAccesses[index] != ComputeBufferAccess::Read ||
                 result.bufferAccesses[index] != ComputeBufferAccess::Read))
                throw std::invalid_argument("Indirect arguments cannot alias writable shader storage");
        if (!result.proof)
            result.proof.emplace();
        result.proof->reads.push_back(
            {static_cast<uint32_t>(result.allocations.size()), arguments.offset, ComputeIndirectArguments::ByteSize});
        result.allocations.push_back(allocation);
        result.states.push_back(arguments.buffer->m_state);
        result.bufferAccesses.push_back(ComputeBufferAccess::Read);
        result.indirectOffset = arguments.offset;
    }
    return result;
}

void ComputeKernel::ValidateDispatch(const std::vector<ComputeBufferAccess> &bufferAccesses, size_t pushConstantBytes,
                                     uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
                                     bool indirect) const
{
    if (!m_host.IsAlive())
        throw std::runtime_error("Compute kernel device is retired");
    if (!LayoutHandle().IsValid())
        throw std::runtime_error("Compute kernel is closed");
    if (bufferAccesses.size() != m_bufferBindings.size())
        throw std::invalid_argument("Compute kernel buffer binding count does not match its compiled layout");
    if (pushConstantBytes != m_pushConstantBytes)
        throw std::invalid_argument("Compute kernel push constants do not match its compiled layout");
    if (!indirect && (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0))
        throw std::invalid_argument("Compute kernel dispatch dimensions must be positive");
    const uint32_t groups[] = {groupCountX, groupCountY, groupCountZ};
    const auto &limits = m_host.device.GetCapabilities().limits;
    for (size_t axis = 0; axis < 3; ++axis) {
        if (groups[axis] > limits.maxComputeWorkgroupCount[axis])
            throw std::invalid_argument("Compute kernel dispatch group count " + std::string(1, "XYZ"[axis]) + "=" +
                                        std::to_string(groups[axis]) + " exceeds device limit " +
                                        std::to_string(limits.maxComputeWorkgroupCount[axis]));
    }
    for (const auto access : bufferAccesses)
        if (access < ComputeBufferAccess::Read || access > ComputeBufferAccess::ReadWrite)
            throw std::invalid_argument("Compute buffer access declaration is invalid");
}

bool ComputeKernel::PreparedDispatch::RecordOne(const ComputeCommandEncoder &encoder) const
{
    if (!kernel || !kernel->GetHost().IsAlive() || !encoder.CanRecord(pipeline, group))
        return false;
    encoder.BindPipeline(pipeline);
    encoder.BindGroup(pipeline, 0, group);
    if (!pushConstants.empty())
        encoder.PushConstants(pipeline, static_cast<uint32_t>(pushConstants.size()), pushConstants.data());
    if (indirectOffset)
        encoder.DispatchIndirect(allocations.back()->GetBuffer(), *indirectOffset);
    else
        encoder.Dispatch(groupCountX, groupCountY, groupCountZ);
    return true;
}

const std::vector<BindingType> &ComputeKernel::PreparedDispatch::GetBufferBindingTypes() const noexcept
{
    return kernel->m_bufferBindingTypes;
}

void ComputeKernel::Attach(SubmissionTicket ticket)
{
    for (const auto &pending : m_pending)
        if (pending.ticket.device == ticket.device && pending.ticket.queue == ticket.queue &&
            pending.ticket.serial == ticket.serial)
            return;
    m_pending.push_back({ticket});
}

SubmissionTicket SubmitComputeBatch(ComputeHost &host, std::vector<ComputeDispatchDesc> dispatches)
{
    return SubmitComputeBatch(host, {}, std::move(dispatches));
}

struct ComputeValueTransfer
{
    using Allocation = const ComputeBufferAllocation *;
    using Prefix = PrefixValue<Allocation>;

    enum Requirement : size_t
    {
        Input,
        Count,
        IndirectWrite,
        RequirementCount
    };

    struct Effect
    {
        Allocation allocation;
        std::array<intervals::Set, RequirementCount> required;
        intervals::Set initialized;
        bool written = false;
    };

    struct Binding
    {
        std::shared_ptr<ComputeBufferState> state;
        Allocation allocation;
        bool writes;
    };

    std::vector<Effect> buffers;
    std::vector<Binding> bindings;
    std::vector<Prefix> requiredPrefixes, producedPrefixes;
    bool missingPrefix = false;
    bool pendingPipeline = false;

    static void Check(const intervals::Set &known, uint64_t first, uint64_t end, Requirement kind)
    {
        if (intervals::Contains(known, first, end))
            return;
        constexpr const char *messages[]{
            "Compute input range lacks a prior accepted complete writer",
            "Counted compute work requires an initialized count",
            "Indirect work cannot establish an unconditional complete-write range",
        };
        throw std::invalid_argument(messages[kind]);
    }

    // Use the same ordered value operations for both individual dispatches
    // and compiled blocks. Indirect work can leave every byte untouched.
    template <class Require, class Initialize, class ReadPrefix, class Write, class PublishPrefix>
    static void Visit(const ComputeKernel::PreparedDispatch &work, Require &&require, Initialize &&initialize,
                      ReadPrefix &&readPrefix, Write &&write, PublishPrefix &&publishPrefix)
    {
        std::optional<Prefix> produced;
        if (work.proof) {
            for (const auto &read : work.proof->reads)
                require(work.allocations[read.binding].get(), read.offset, read.offset + read.byteSize, Input);
            if (work.proof->prefix) {
                const auto &prefix = *work.proof->prefix;
                const auto *count = work.allocations[prefix.count.binding].get();
                const auto *payload = work.allocations[prefix.payload.binding].get();
                require(count, prefix.count.offset, prefix.count.offset + prefix.count.byteSize, Count);
                const auto stride = work.states[prefix.payload.binding]->GetDesc().GetElementStride();
                const Prefix value{count, payload, prefix.count.offset, prefix.payload.offset, prefix.payload.byteSize,
                                   stride};
                if (prefix.access == ComputeBufferAccess::Read)
                    readPrefix(value);
                else
                    produced = value;
            }
            for (const auto &range : work.proof->writes) {
                const auto *allocation = work.allocations[range.binding].get();
                if (work.IsIndirect())
                    require(allocation, range.offset, range.offset + range.byteSize, IndirectWrite);
                else
                    initialize(allocation, range.offset, range.offset + range.byteSize);
            }
        }
        for (size_t i = 0; i < work.allocations.size(); ++i)
            if (Writes(work.bufferAccesses[i]))
                write(work.allocations[i].get());
        if (produced)
            publishPrefix(*produced);
    }

    static std::shared_ptr<const ComputeValueTransfer>
    Compile(const std::vector<ComputeKernel::BatchDispatch> &dispatches, size_t first, size_t count)
    {
        auto transfer = std::make_shared<ComputeValueTransfer>();
        std::unordered_map<Allocation, size_t> slots;
        const auto effect = [&](Allocation allocation) -> Effect & {
            auto [slot, added] = slots.try_emplace(allocation, transfer->buffers.size());
            if (added)
                transfer->buffers.push_back({allocation, {}, {}, false});
            return transfer->buffers[slot->second];
        };
        const auto require = [&](Allocation allocation, uint64_t begin, uint64_t end, Requirement kind) {
            auto &buffer = effect(allocation);
            if (intervals::Contains(buffer.initialized, begin, end))
                return;
            intervals::Set missing{{begin, end}};
            intervals::Remove(missing, buffer.initialized);
            intervals::Add(buffer.required[kind], missing);
        };
        const auto initialize = [&](Allocation allocation, uint64_t begin, uint64_t end) {
            intervals::Add(effect(allocation).initialized, begin, end);
        };
        const auto readPrefix = [&](const Prefix &wanted) {
            auto &produced = transfer->producedPrefixes;
            if (std::find(produced.begin(), produced.end(), wanted) != produced.end())
                return;
            const auto overwritten = [&](Allocation allocation) {
                const auto found = slots.find(allocation);
                return found != slots.end() && transfer->buffers[found->second].written;
            };
            if (overwritten(wanted.count) || overwritten(wanted.payload)) {
                transfer->missingPrefix = true;
                return;
            }
            auto &required = transfer->requiredPrefixes;
            if (std::find(required.begin(), required.end(), wanted) == required.end())
                required.push_back(wanted);
        };
        const auto write = [&](Allocation allocation) {
            effect(allocation).written = true;
            InvalidatePrefixes(transfer->producedPrefixes, allocation);
        };
        const auto publishPrefix = [&](const Prefix &prefix) { transfer->producedPrefixes.push_back(prefix); };
        std::unordered_map<const ComputeBufferState *, size_t> bound;
        for (size_t i = first; i < first + count; ++i) {
            const auto &work = *dispatches[i].work;
            transfer->pendingPipeline |= !work.pipeline.IsValid();
            for (size_t j = 0; j < work.states.size(); ++j) {
                const auto &state = work.states[j];
                const auto *allocation = work.allocations[j].get();
                auto [entry, added] = bound.try_emplace(state.get(), transfer->bindings.size());
                const bool writes = Writes(work.bufferAccesses[j]);
                // Keep different bindings of the same endpoint visible to preflight.
                if (added || transfer->bindings[entry->second].allocation != allocation)
                    transfer->bindings.push_back({state, allocation, writes});
                else
                    transfer->bindings[entry->second].writes |= writes;
            }
            Visit(work, require, initialize, readPrefix, write, publishPrefix);
        }
        return transfer;
    }
};

class ComputeDispatchBlock final
{
  public:
    ComputeDispatchBlock(ComputeHost &host, std::vector<ComputeDispatchDesc> dispatches)
        : m_host(host), m_descriptions(std::move(dispatches))
    {
        if (m_descriptions.empty())
            throw std::invalid_argument("A compute dispatch block requires work");
        Refresh();
    }

  private:
    friend class ComputeKernel;

    void Refresh()
    {
        if (!m_plan.dispatches.empty() &&
            std::equal(m_plan.kernels.begin(), m_plan.kernels.end(), m_pipelines.begin(),
                       [](const auto &kernel, auto pipeline) { return kernel->PipelineHandle() == pipeline; }) &&
            std::all_of(m_transfer->bindings.begin(), m_transfer->bindings.end(),
                        [](const auto &binding) { return binding.state->GetAllocation().get() == binding.allocation; }))
            return;
        auto plan = ComputeKernel::PrepareBatch(m_host, {}, m_descriptions);
        std::vector<ComputePipelineHandle> pipelines;
        pipelines.reserve(plan.kernels.size());
        for (const auto &kernel : plan.kernels)
            pipelines.push_back(kernel->PipelineHandle());
        auto transfer = ComputeValueTransfer::Compile(plan.dispatches, 0, plan.dispatches.size());
        m_plan = std::move(plan);
        m_pipelines = std::move(pipelines);
        m_transfer = std::move(transfer);
        m_replay = std::make_shared<ComputeReplayCache>();
    }

    ComputeHost m_host;
    std::vector<ComputeDispatchDesc> m_descriptions;
    ComputeKernel::PreparedBatch m_plan;
    std::vector<ComputePipelineHandle> m_pipelines;
    std::shared_ptr<const ComputeValueTransfer> m_transfer;
    std::shared_ptr<ComputeReplayCache> m_replay;
};

std::shared_ptr<ComputeDispatchBlock> PrepareComputeDispatchBlock(ComputeHost &host,
                                                                  std::vector<ComputeDispatchDesc> dispatches)
{
    return std::make_shared<ComputeDispatchBlock>(host, std::move(dispatches));
}

ComputeKernel::PreparedBatch ComputeKernel::PrepareBatch(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                                         std::vector<ComputeDispatchDesc> dispatches,
                                                         std::vector<ComputeBufferCopy> copies,
                                                         const std::vector<ComputeDispatchBlockUse> &blocks)
{
    host.RequireAlive();
    PreparedBatch result;
    std::unordered_map<ComputeBufferAllocation *, intervals::Set> updateRanges;
    result.updatedBuffers.reserve(updates.size());
    result.updates.reserve(updates.size());
    for (auto &update : updates) {
        if (!update.buffer)
            throw std::invalid_argument("Compute batch update buffer cannot be null");
        if (!update.buffer->GetHost().SharesServicesWith(host))
            throw std::invalid_argument("Compute batch update buffers must belong to its host");
        if (update.buffer->IsFrozen())
            throw std::invalid_argument("A frozen compute value cannot be updated");
        const auto allocation = update.buffer->GetAllocation();
        update.buffer->ValidateRange(update.offset, update.data.size());
        auto [entry, first] = updateRanges.try_emplace(allocation.get());
        if (first)
            result.updatedBuffers.push_back(allocation);
        entry->second.emplace_back(update.offset, update.offset + update.data.size());
        result.updates.push_back({allocation, update.buffer->m_state, update.offset, std::move(update.data)});
    }
    // Disjoint patches share one writer and one submission. They need no
    // transfer-to-transfer barrier; overlapping updates have no batch meaning.
    for (auto &[allocation, ranges] : updateRanges) {
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i - 1].second)
                throw std::invalid_argument("Compute batch update ranges must not overlap");
    }

    std::unordered_set<ComputeKernel *> uniqueKernels;
    // Many kernels in a block share one previous queue ticket.
    std::vector<std::pair<SubmissionTicket, bool>> observed;
    const auto isRetired = [&](const PendingDispatch &pending) {
        const auto found = std::find_if(observed.begin(), observed.end(),
                                        [&](const auto &entry) { return entry.first == pending.ticket; });
        if (found != observed.end())
            return found->second;
        const bool complete = host.Queue().IsComplete(pending.ticket);
        observed.emplace_back(pending.ticket, complete);
        return complete;
    };
    const auto useKernel = [&](const auto &kernel) {
        if (uniqueKernels.insert(kernel.get()).second) {
            if (result.kernels.empty())
                host.Queue().Collect();
            auto &pending = kernel->m_pending;
            pending.erase(std::remove_if(pending.begin(), pending.end(), isRetired), pending.end());
            kernel->CollectBindingGroups();
            result.kernels.push_back(kernel);
        }
    };
    size_t dispatchCount = dispatches.size();
    size_t previousPosition = 0;
    for (const auto &[block, repetitions, beforeDispatch] : blocks) {
        if (!block || !repetitions || !block->m_host.SharesServicesWith(host))
            throw std::invalid_argument("Compute blocks require their original host and positive repetitions");
        if (beforeDispatch < previousPosition || beforeDispatch > dispatches.size())
            throw std::invalid_argument("Compute blocks must follow inline dispatch order");
        previousPosition = beforeDispatch;
        block->Refresh();
        dispatchCount += block->m_plan.dispatches.size();
    }
    result.dispatches.reserve(dispatchCount);
    result.kernels.reserve(dispatchCount);
    // Keep one record for each distinct allocation across the batch. A compute
    // barrier and an indirect argument barrier release different dependencies.
    struct AllocationUse
    {
        size_t computeEpoch = 0, indirectEpoch = 0;
        uint8_t pending = 0;
        bool written = false;
    };
    size_t computeEpoch = 1, indirectEpoch = 1;
    std::unordered_map<ComputeBufferAllocation *, AllocationUse> uses;
    const auto markDispatchAllocation = [&](const auto &allocation) -> AllocationUse & {
        auto [it, inserted] = uses.try_emplace(allocation.get());
        if (inserted)
            result.dispatchAllocations.push_back(allocation);
        return it->second;
    };
    const auto markWriter = [&](const auto &allocation, AllocationUse &use) {
        if (!std::exchange(use.written, true))
            result.writtenBuffers.push_back(allocation);
        use.indirectEpoch = indirectEpoch;
    };
    size_t maxBindings = 0;
    for (const auto &dispatch : dispatches) {
        if (!dispatch.kernel || !dispatch.kernel->m_host.SharesServicesWith(host))
            throw std::invalid_argument("Compute batch kernels must belong to its host");
        maxBindings = std::max(maxBindings, dispatch.buffers.size() + dispatch.indirectArguments.has_value());
        useKernel(dispatch.kernel);
    }

    std::vector<AllocationUse *> bindings;
    bindings.reserve(maxBindings);
    bool followsBlock = false;
    const auto appendInline = [&](ComputeDispatchDesc &dispatch) {
        auto prepared = dispatch.kernel->CaptureDispatch(
            std::move(dispatch.buffers), std::move(dispatch.bufferAccesses), std::move(dispatch.pushConstants),
            dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ, std::move(dispatch.proof),
            std::move(dispatch.indirectArguments), {}, std::move(dispatch.bufferSlices));
        result.hasIndirect |= prepared.IsIndirect();
        const bool afterBlock = std::exchange(followsBlock, false);
        bool barrierBefore = afterBlock;
        bool indirectBarrier = afterBlock && prepared.IsIndirect();
        constexpr auto write = static_cast<uint8_t>(ComputeBufferAccess::Write);
        // Check every binding against earlier dispatches before recording this
        // one. Aliased slots within the same dispatch must not self-synchronize.
        bindings.clear();
        for (size_t index = 0; index < prepared.allocations.size(); ++index) {
            auto &use = markDispatchAllocation(prepared.allocations[index]);
            bindings.push_back(&use);
            if (!dispatch.concurrentWithPrevious && use.computeEpoch == computeEpoch &&
                ((use.pending | static_cast<uint8_t>(prepared.bufferAccesses[index])) & write))
                barrierBefore = true;
        }
        if (prepared.IsIndirect() && !bindings.empty() && bindings.back()->indirectEpoch == indirectEpoch) {
            barrierBefore = true;
            indirectBarrier = true;
        }
        if (barrierBefore)
            ++computeEpoch;
        if (indirectBarrier)
            ++indirectEpoch;
        for (size_t index = 0; index < bindings.size(); ++index) {
            auto &use = *bindings[index];
            const auto access = static_cast<uint8_t>(prepared.bufferAccesses[index]);
            if (use.computeEpoch != computeEpoch) {
                use.computeEpoch = computeEpoch;
                use.pending = 0;
            }
            use.pending |= access;
            if (access & write)
                markWriter(prepared.allocations[index], use);
        }
        result.dispatches.push_back(
            {std::make_shared<PreparedDispatch>(std::move(prepared)), barrierBefore, indirectBarrier});
    };
    size_t next = 0;
    for (const auto &[block, repetitions, beforeDispatch] : blocks) {
        for (; next < beforeDispatch; ++next)
            appendInline(dispatches[next]);
        const auto &plan = block->m_plan;
        const auto first = result.dispatches.size();
        result.valueBlocks.push_back({first, plan.dispatches.size(), repetitions, block->m_transfer, block->m_replay});
        result.hasIndirect |= plan.hasIndirect;
        for (const auto &kernel : plan.kernels)
            useKernel(kernel);
        for (const auto &allocation : plan.dispatchAllocations)
            markDispatchAllocation(allocation);
        for (const auto &dispatch : plan.dispatches) {
            const bool entersBlock = result.dispatches.size() == first && first != 0;
            const bool needsIndirect = dispatch.indirectBarrier || (entersBlock && plan.hasIndirect);
            if (needsIndirect)
                ++indirectEpoch;
            result.dispatches.push_back({dispatch.work, dispatch.barrierBefore || entersBlock, needsIndirect});
        }
        // A recorded block reports writes for the entire block. An indirect
        // barrier at entry or inside it cannot release writes that follow it.
        for (const auto &allocation : plan.writtenBuffers)
            markWriter(allocation, uses.at(allocation.get()));
        ++computeEpoch;
        followsBlock = true;
    }
    for (; next < dispatches.size(); ++next)
        appendInline(dispatches[next]);
    for (const auto &copy : copies) {
        if (!copy.source || !copy.destination || !copy.source->GetHost().SharesServicesWith(host) ||
            !copy.destination->GetHost().SharesServicesWith(host))
            throw std::invalid_argument("Compute copy buffers must belong to their host");
        const auto &region = copy.region;
        copy.source->ValidateRange(region.sourceOffset, region.byteSize);
        copy.destination->ValidateRange(region.destinationOffset, region.byteSize);
        if (copy.destination->IsFrozen())
            throw std::invalid_argument("A frozen compute value cannot be a copy destination");
        if (!region.byteSize || region.sourceOffset % 4 || region.destinationOffset % 4 || region.byteSize % 4)
            throw std::invalid_argument("Compute copies require nonempty four-byte-aligned ranges");
        if (copy.source->GetBuffer() == copy.destination->GetBuffer() &&
            region.sourceOffset < region.destinationOffset + region.byteSize &&
            region.destinationOffset < region.sourceOffset + region.byteSize)
            throw std::invalid_argument("Compute copies cannot overlap within one allocation");
        const auto source = copy.source->GetAllocation(), destination = copy.destination->GetAllocation();
        markWriter(destination, uses[destination.get()]);
        result.copies.push_back({source, destination, copy.source->m_state, copy.destination->m_state, region});
    }
    return result;
}

void ComputeKernel::PrepareValues(const PreparedBatch &batch, std::vector<BufferValueState> &values)
{
    using Transfer = ComputeValueTransfer;
    using Allocation = Transfer::Allocation;
    const auto find = [&](Allocation allocation) {
        return std::find_if(values.begin(), values.end(),
                            [allocation](const auto &item) { return item.allocation.get() == allocation; });
    };
    const auto include = [&](const auto &allocation) {
        // Submission only unions ranges. A fully covered allocation cannot
        // change either set, even across batches submitted together.
        const auto size = allocation->GetByteSize();
        if (intervals::Contains(allocation->m_initialized, 0, size) &&
            intervals::Contains(allocation->m_written, 0, size))
            return;
        if (find(allocation.get()) != values.end())
            return;
        if (values.empty())
            values.reserve(batch.updatedBuffers.size() + batch.writtenBuffers.size());
        values.push_back({allocation, allocation->m_initialized, allocation->m_written});
    };
    for (const auto &buffer : batch.updatedBuffers)
        include(buffer);
    for (const auto &buffer : batch.writtenBuffers)
        include(buffer);
    const auto known = [&](Allocation allocation) -> const intervals::Set & {
        const auto value = find(allocation);
        return value == values.end() ? allocation->m_initialized : value->initialized;
    };
    const auto applyCopy = [&](const PreparedBatch::Copy &copy) {
        const auto &region = copy.region;
        const auto &source = known(copy.source.get());
        if (!copy.preserveInitialization &&
            !intervals::Contains(source, region.sourceOffset, region.sourceOffset + region.byteSize))
            throw std::invalid_argument("Compute copy source lacks a prior accepted complete writer");
        const auto destination = find(copy.destination.get());
        if (destination == values.end())
            return;
        auto &target = *destination;
        if (copy.preserveInitialization) {
            const auto proven =
                intervals::Intersect(source, {{region.sourceOffset, region.sourceOffset + region.byteSize}});
            for (const auto &[begin, end] : proven)
                intervals::Add(target.initialized, region.destinationOffset + begin - region.sourceOffset,
                               region.destinationOffset + end - region.sourceOffset);
        } else {
            intervals::Add(target.initialized, region.destinationOffset, region.destinationOffset + region.byteSize);
        }
        intervals::Add(target.written, region.destinationOffset, region.destinationOffset + region.byteSize);
    };
    for (const auto &copy : batch.preservation)
        applyCopy(copy);
    for (const auto &update : batch.updates) {
        if (const auto target = find(update.allocation.get()); target != values.end()) {
            intervals::Add(target->initialized, update.offset, update.offset + update.data.size());
            intervals::Add(target->written, update.offset, update.offset + update.data.size());
        }
    }
    std::vector<Transfer::Prefix> prefixes;
    const auto require = [&](Allocation allocation, uint64_t begin, uint64_t end, Transfer::Requirement kind) {
        Transfer::Check(known(allocation), begin, end, kind);
    };
    const auto initialize = [&](Allocation allocation, uint64_t begin, uint64_t end) {
        if (const auto target = find(allocation); target != values.end())
            intervals::Add(target->initialized, begin, end);
    };
    const auto readPrefix = [&](const auto &wanted) { RequirePrefix(prefixes, wanted); };
    const auto write = [&](Allocation allocation) {
        if (const auto target = find(allocation); target != values.end())
            intervals::Add(target->written, 0, allocation->GetByteSize());
        InvalidatePrefixes(prefixes, allocation);
    };
    const auto publishPrefix = [&](const auto &prefix) { prefixes.push_back(prefix); };
    const auto prepareDispatch = [&](size_t dispatchIndex) {
        Transfer::Visit(*batch.dispatches[dispatchIndex].work, require, initialize, readPrefix, write, publishPrefix);
    };
    const auto prepareBlock = [&](const Transfer &transfer, uint32_t repetitions) {
        for (const auto &buffer : transfer.buffers) {
            for (size_t kind = 0; kind < Transfer::RequirementCount; ++kind) {
                if (buffer.required[kind].empty())
                    continue;
                const auto &initialized = known(buffer.allocation);
                for (const auto &[begin, end] : buffer.required[kind])
                    Transfer::Check(initialized, begin, end, static_cast<Transfer::Requirement>(kind));
            }
        }
        for (const auto &prefix : transfer.requiredPrefixes)
            readPrefix(prefix);
        if (transfer.missingPrefix)
            throw std::invalid_argument("Counted compute read requires a matching current count and payload writer");
        for (const auto &buffer : transfer.buffers) {
            if (!buffer.written)
                continue;
            if (const auto target = find(buffer.allocation); target != values.end()) {
                intervals::Add(target->initialized, buffer.initialized);
                intervals::Add(target->written, 0, buffer.allocation->GetByteSize());
            }
            InvalidatePrefixes(prefixes, buffer.allocation);
        }
        prefixes.insert(prefixes.end(), transfer.producedPrefixes.begin(), transfer.producedPrefixes.end());
        // Block effects are idempotent. Repeats need only verify that the
        // first execution left the incoming counted values required by the next.
        if (repetitions > 1)
            for (const auto &prefix : transfer.requiredPrefixes)
                readPrefix(prefix);
    };
    size_t next = 0;
    for (const auto &block : batch.valueBlocks) {
        for (; next < block.first; ++next)
            prepareDispatch(next);
        prepareBlock(*block.transfer, block.repetitions);
        next = block.first + block.count;
    }
    for (; next < batch.dispatches.size(); ++next)
        prepareDispatch(next);
    for (const auto &copy : batch.copies)
        applyCopy(copy);
}

bool ComputeKernel::RecordBatch(ComputeRecordingContext &context, PreparedBatch &batch,
                                const std::vector<std::shared_ptr<ComputeReadback>> &reads)
{
    const auto &updates = batch.updates;
    const auto &prepared = batch.dispatches;
    const auto &preservation = batch.preservation;
    const bool hasTransferPrefix = !updates.empty() || !preservation.empty();
    const bool hasReads =
        std::any_of(reads.begin(), reads.end(), [](const auto &read) { return !read->IsCancelled(); });
    for (const auto &update : updates)
        context.Require(update.allocation->GetLastWriteSubmission());
    for (const auto &allocation : batch.dispatchAllocations)
        context.Require(allocation->GetLastWriteSubmission());
    const auto requireCopy = [&](const PreparedBatch::Copy &copy) {
        context.Require(copy.source->GetLastWriteSubmission());
        context.Require(copy.destination->GetLastWriteSubmission());
    };
    for (const auto &copy : preservation)
        requireCopy(copy);
    for (const auto &copy : batch.copies)
        requireCopy(copy);
    if (hasTransferPrefix)
        context.PipelineBarrier(
            PipelineStage::AllCommands, Access::MemoryRead | Access::MemoryWrite, PipelineStage::Transfer,
            preservation.empty() ? Access::TransferWrite : Access::TransferRead | Access::TransferWrite);
    if (!preservation.empty()) {
        const auto encoder = context.Transfer();
        for (const auto &copy : preservation)
            encoder.CopyBuffer(copy.source->GetBuffer(), copy.destination->GetBuffer(), copy.region);
        if (!updates.empty())
            context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::Transfer,
                                    Access::TransferWrite);
    }
    for (const auto &update : updates)
        update.allocation->RecordUpload(context, update.offset, update.data.data(), update.data.size());
    if (!prepared.empty()) {
        // Compiler arguments are uniform buffers; ShaderRead only covers
        // storage/image reads and does not make uploaded uniforms visible.
        const auto computeStageOnly = PipelineStage::ComputeShader;
        const auto computeAccessOnly = Access::UniformRead | Access::ShaderRead | Access::ShaderWrite;
        auto destinationStage = computeStageOnly;
        auto computeAccess = computeAccessOnly;
        if (batch.hasIndirect) {
            destinationStage = destinationStage | PipelineStage::DrawIndirect;
            computeAccess = computeAccess | Access::IndirectRead;
        }
        if (hasTransferPrefix)
            context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, destinationStage, computeAccess);
        context.PipelineBarrier(PipelineStage::AllCommands, Access::MemoryWrite, destinationStage, computeAccess);
        const auto barrier = [&](ComputeRecordingContext &recorder, bool withIndirect) {
            recorder.PipelineBarrier(PipelineStage::ComputeShader, Access::ShaderWrite,
                                     withIndirect ? destinationStage : computeStageOnly,
                                     withIndirect ? computeAccess : computeAccessOnly);
        };
        const auto repeatBarrier = [&] {
            context.PipelineBarrier(destinationStage, Access::ShaderWrite, destinationStage, computeAccess);
        };
        const auto recordDispatches = [&](ComputeRecordingContext &recorder, size_t first, size_t end,
                                          bool enteredRange) {
            const auto encoder = recorder.Compute();
            for (size_t index = first; index < end; ++index) {
                const auto &dispatch = prepared[index];
                if (dispatch.barrierBefore && (!enteredRange || index != first))
                    barrier(recorder, dispatch.indirectBarrier);
                if (!dispatch.work->RecordOne(encoder))
                    return false;
                recorder.AfterDispatch(dispatch.work->kernel->GetEntryPoint());
            }
            return true;
        };
        size_t first = 0;
        batch.replayOwners.clear();
        if (context.SupportsComputeReplay()) {
            for (const auto &range : batch.valueBlocks) {
                if (!recordDispatches(context, first, range.first, false))
                    return false;
                if (prepared[range.first].barrierBefore)
                    barrier(context, prepared[range.first].indirectBarrier);
                const auto end = range.first + range.count;
                auto &cache = *range.replay;
                // The block carries the recording for its compiled bindings.
                // Only the surrounding packet can change the barrier stages.
                auto commands = cache.indirectBarrier == batch.hasIndirect ? cache.commands : nullptr;
                const auto recordRange = [&](ComputeRecordingContext &recorder) {
                    return recordDispatches(recorder, range.first, end, true);
                };
                if (!context.ExecuteComputeCommands(commands, recordRange))
                    return false;
                if (cache.commands != commands) {
                    std::unordered_set<ComputeBufferAllocation *> allocations;
                    std::unordered_set<ComputeKernel *> kernels;
                    std::vector<std::shared_ptr<ComputeBufferAllocation>> retainedAllocations;
                    std::vector<std::shared_ptr<ComputeKernel>> retainedKernels;
                    std::vector<std::shared_ptr<const void>> retainedBindings;
                    for (size_t i = range.first; i < end; ++i) {
                        const auto &work = *prepared[i].work;
                        if (kernels.insert(work.kernel.get()).second)
                            retainedKernels.push_back(work.kernel);
                        if (work.retainedGroup)
                            retainedBindings.push_back(work.retainedGroup);
                        for (const auto &allocation : work.allocations)
                            if (allocations.insert(allocation.get()).second)
                                retainedAllocations.push_back(allocation);
                    }
                    cache.commands = commands;
                    cache.indirectBarrier = batch.hasIndirect;
                    cache.allocations = std::move(retainedAllocations);
                    cache.kernels = std::move(retainedKernels);
                    cache.bindingGroups = std::move(retainedBindings);
                }
                for (uint32_t repetition = 1; repetition < range.repetitions; ++repetition) {
                    repeatBarrier();
                    if (!context.ExecuteComputeCommands(commands, recordRange))
                        return false;
                }
                batch.replayOwners.push_back(std::move(commands));
                first = end;
            }
        } else {
            for (const auto &range : batch.valueBlocks) {
                if (range.repetitions == 1)
                    continue;
                const size_t end = range.first + range.count;
                if (!recordDispatches(context, first, end, false))
                    return false;
                for (uint32_t repetition = 1; repetition < range.repetitions; ++repetition) {
                    repeatBarrier();
                    if (!recordDispatches(context, range.first, end, true))
                        return false;
                }
                first = end;
            }
        }
        if (!recordDispatches(context, first, prepared.size(), false))
            return false;
        if (!hasReads)
            context.PipelineBarrier(PipelineStage::ComputeShader, Access::ShaderWrite, PipelineStage::AllCommands,
                                    Access::MemoryRead | Access::MemoryWrite);
        else
            context.PipelineBarrier(PipelineStage::ComputeShader, Access::ShaderWrite, PipelineStage::AllCommands,
                                    Access::TransferRead | Access::MemoryRead | Access::MemoryWrite);
    } else if (hasTransferPrefix) {
        if (!hasReads)
            context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::AllCommands,
                                    Access::MemoryRead | Access::MemoryWrite);
        else
            context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::AllCommands,
                                    Access::TransferRead | Access::MemoryRead | Access::MemoryWrite);
    } else if (hasReads) {
        context.PipelineBarrier(PipelineStage::AllCommands, Access::MemoryWrite, PipelineStage::Transfer,
                                Access::TransferRead);
    }
    if (!batch.copies.empty()) {
        context.PipelineBarrier(PipelineStage::AllCommands, Access::MemoryRead | Access::MemoryWrite,
                                PipelineStage::Transfer, Access::TransferRead | Access::TransferWrite);
        const auto encoder = context.Transfer();
        for (size_t index = 0; index < batch.copies.size(); ++index) {
            if (index)
                context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::Transfer,
                                        Access::TransferRead | Access::TransferWrite);
            const auto &copy = batch.copies[index];
            encoder.CopyBuffer(copy.source->GetBuffer(), copy.destination->GetBuffer(), copy.region);
        }
        context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::AllCommands,
                                Access::TransferRead | Access::MemoryRead | Access::MemoryWrite);
    }
    if (hasReads) {
        for (const auto &read : reads)
            read->Record(context);
        context.PipelineBarrier(PipelineStage::Transfer, Access::TransferWrite, PipelineStage::Host, Access::HostRead);
    }
    return true;
}

bool ComputeCompletion::IsComplete()
{
    return Observe(m_host, m_ticket, *m_receipt, false);
}

void ComputeCompletion::Wait()
{
    (void)Observe(m_host, m_ticket, *m_receipt, true);
}

bool ComputeCompletion::Observe(const ComputeHost &host, SubmissionTicket ticket,
                                const ComputeExecutionReceipt &receipt, bool wait)
{
    if (!receipt.IsSettled()) {
        // Queue retirement can release resources that acquire the lifetime gate.
        auto &queue = host.Queue();
        if (wait)
            queue.Wait(ticket);
        else
            (void)queue.IsComplete(ticket);
    }
    if (receipt.Failed())
        throw std::runtime_error("Compute submission failed");
    return receipt.Succeeded();
}

void ComputeKernel::AppendDispatchSignature(const PreparedDispatch &work, std::vector<uint64_t> &signature)
{
    // Use the layout identity while a deferred pipeline is still compiling.
    const auto layout = work.kernel->LayoutHandle();
    signature.insert(signature.end(), {layout.index, layout.generation, work.groupCountX, work.groupCountY,
                                       work.groupCountZ, work.allocations.size(), work.IsIndirect(),
                                       work.indirectOffset.value_or(0), work.bufferSlices.size()});
    const auto &slots = work.kernel->GetBufferBindings();
    signature.insert(signature.end(), slots.begin(), slots.end());
    for (size_t index = 0; index < work.allocations.size(); ++index) {
        signature.push_back(work.allocations[index]->GetByteSize());
        signature.push_back(static_cast<uint64_t>(work.bufferAccesses[index]));
    }
    for (const auto &slice : work.bufferSlices) {
        signature.push_back(slice.offset);
        signature.push_back(slice.byteSize);
    }
}

PreparedComputeBatch::PreparedComputeBatch(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                           std::vector<ComputeDispatchDesc> dispatches,
                                           std::vector<ComputeBufferRead> reads, std::vector<ComputeBufferCopy> copies,
                                           const std::vector<ComputeDispatchBlockUse> &blocks,
                                           ComputeBatchSignature signature)
    : m_host(host)
{
    for (const auto &read : reads) {
        if (!read.buffer || !read.buffer->GetHost().SharesServicesWith(host))
            throw std::invalid_argument("Compute readback sources must belong to their host");
        read.buffer->ValidateRange(read.offset, read.byteSize);
    }
    m_batch = std::make_shared<ComputeKernel::PreparedBatch>(
        ComputeKernel::PrepareBatch(host, std::move(updates), std::move(dispatches), std::move(copies), blocks));
    m_batch->readOwners.resize(reads.size());
    m_readbacks.reserve(reads.size());
    for (auto &read : reads)
        m_readbacks.emplace_back(new ComputeReadback(host, std::move(read.buffer), read.offset, read.byteSize));
    m_dispatchCount = static_cast<uint64_t>(m_batch->dispatches.size());
    for (const auto &block : m_batch->valueBlocks)
        m_dispatchCount += static_cast<uint64_t>(block.count) * (block.repetitions - 1);
    m_batch->replayOwners.reserve(m_batch->valueBlocks.size());
    for (const auto &update : m_batch->updates) {
        const auto bytes = static_cast<uint64_t>(update.data.size());
        m_uploadBytes += bytes;
        if (bytes > InlineBufferUpdateBytes)
            m_uploadStagingBytes += bytes;
    }
    m_uploadStagingBytes = UploadStagingClass(m_uploadStagingBytes);
    for (const auto &copy : m_batch->copies)
        m_copyBytes += copy.region.byteSize;

    if (signature == ComputeBatchSignature::Capture) {
        m_executionSignature = {m_dispatchCount, m_batch->updates.size(), m_batch->copies.size(), m_readbacks.size()};
        for (const auto &update : m_batch->updates)
            m_executionSignature.push_back(update.data.size());
        for (const auto &copy : m_batch->copies)
            m_executionSignature.push_back(copy.region.byteSize);
        for (const auto &dispatch : m_batch->dispatches)
            ComputeKernel::AppendDispatchSignature(*dispatch.work, m_executionSignature);
    }
}

PreparedComputeBatch::~PreparedComputeBatch()
{
    Cancel();
}

std::shared_ptr<PreparedComputeBatch>
PreparedComputeBatch::CreatePipelinePreparation(ComputeHost &host,
                                                const std::vector<std::shared_ptr<ComputeKernel>> &kernels)
{
    auto result = std::shared_ptr<PreparedComputeBatch>(
        new PreparedComputeBatch(host, {}, {}, {}, {}, {}, ComputeBatchSignature::Omit));
    result->RequirePipelines(kernels);
    return result;
}

std::shared_ptr<PreparedComputeBatch> PrepareComputeBatch(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                                          std::vector<ComputeDispatchDesc> dispatches,
                                                          std::vector<ComputeBufferRead> reads,
                                                          std::vector<ComputeBufferCopy> copies,
                                                          const std::vector<ComputeDispatchBlockUse> &blocks)
{
    return PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads), std::move(copies),
                               blocks, ComputeBatchSignature::Capture);
}

std::shared_ptr<PreparedComputeBatch> PrepareComputeBatch(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                                          std::vector<ComputeDispatchDesc> dispatches,
                                                          std::vector<ComputeBufferRead> reads,
                                                          std::vector<ComputeBufferCopy> copies,
                                                          const std::vector<ComputeDispatchBlockUse> &blocks,
                                                          ComputeBatchSignature signature)
{
    if (updates.empty() && dispatches.empty() && reads.empty() && copies.empty() && blocks.empty())
        throw std::invalid_argument("Compute batch must contain an update, dispatch, copy or readback");
    return std::shared_ptr<PreparedComputeBatch>(new PreparedComputeBatch(
        host, std::move(updates), std::move(dispatches), std::move(reads), std::move(copies), blocks, signature));
}

bool PreparedComputeBatch::HasWork() const noexcept
{
    return m_batch && !m_ticket.IsValid() &&
           (!m_batch->updates.empty() || !m_batch->dispatches.empty() || !m_batch->copies.empty() ||
            std::any_of(m_readbacks.begin(), m_readbacks.end(), [](const auto &read) { return !read->IsCancelled(); }));
}

template <typename Visitor> bool PreparedComputeBatch::VisitWriters(Visitor &&visitor) const
{
    if (!m_batch)
        return false;
    for (const auto &update : m_batch->updates)
        if (visitor(update.state))
            return true;
    const auto visitDispatch = [&](size_t index) {
        const auto &work = *m_batch->dispatches[index].work;
        for (size_t i = 0; i < work.states.size(); ++i)
            if (Writes(work.bufferAccesses[i]) && visitor(work.states[i]))
                return true;
        return false;
    };
    size_t next = 0;
    for (const auto &block : m_batch->valueBlocks) {
        for (; next < block.first; ++next)
            if (visitDispatch(next))
                return true;
        for (const auto &binding : block.transfer->bindings)
            if (binding.writes && visitor(binding.state))
                return true;
        next = block.first + block.count;
    }
    for (; next < m_batch->dispatches.size(); ++next)
        if (visitDispatch(next))
            return true;
    return std::any_of(m_batch->copies.begin(), m_batch->copies.end(),
                       [&](const auto &copy) { return visitor(copy.destinationState); });
}

bool PreparedComputeBatch::HasPendingWrite(const ComputeBuffer &buffer) const noexcept
{
    return !m_ticket.IsValid() &&
           VisitWriters([&](const auto &state) { return state.get() == buffer.GetWriterStateIdentity(); });
}

void PreparedComputeBatch::AppendPendingWriterStates(WriterStateSet &states) const
{
    if (m_ticket.IsValid())
        return;
    VisitWriters([&](const auto &state) {
        states.insert(state.get());
        return false;
    });
}

bool PreparedComputeBatch::RequiresPreparation() const
{
    if (!m_batch)
        return false;
    if (m_pipelinePrerequisitesPending)
        return true;
    for (const auto &version : m_writeVersions)
        if (version.target->m_allocation != version.base)
            return true;
    const auto changed = [&](const ComputeBufferState &state, const ComputeBufferAllocation *allocation, bool write) {
        for (const auto &version : m_writeVersions)
            if (version.target.get() == &state)
                return allocation != version.candidate->m_state->m_allocation.get();
        const auto *current = state.m_allocation.get();
        return current != allocation || (write && current->m_readers != 0 && !state.m_disjointRingReuse);
    };
    for (const auto &update : m_batch->updates)
        if (changed(*update.state, update.allocation.get(), true))
            return true;
    const auto dispatchChanged = [&](size_t index) {
        const auto &work = *m_batch->dispatches[index].work;
        if (!work.pipeline.IsValid())
            return true;
        for (size_t i = 0; i < work.states.size(); ++i)
            if (changed(*work.states[i], work.allocations[i].get(), Writes(work.bufferAccesses[i])))
                return true;
        return false;
    };
    // Compiled blocks summarize their logical endpoints. Rebinding a block
    // rebuilds this summary together with the ordered value effects.
    size_t next = 0;
    for (const auto &block : m_batch->valueBlocks) {
        for (; next < block.first; ++next)
            if (dispatchChanged(next))
                return true;
        if (block.transfer->pendingPipeline)
            return true;
        for (const auto &binding : block.transfer->bindings)
            if (changed(*binding.state, binding.allocation, binding.writes))
                return true;
        next = block.first + block.count;
    }
    for (; next < m_batch->dispatches.size(); ++next)
        if (dispatchChanged(next))
            return true;
    for (const auto &copy : m_batch->copies)
        if (changed(*copy.sourceState, copy.source.get(), false) ||
            changed(*copy.destinationState, copy.destination.get(), true))
            return true;
    for (const auto &read : m_readbacks)
        if (!read->IsCancelled() && changed(*read->m_source, read->m_storage->source.get(), false))
            return true;
    return false;
}

bool PreparedComputeBatch::PreparePipelines()
{
    return PreparePipelineWindow(std::numeric_limits<size_t>::max());
}

bool PreparedComputeBatch::PreparePipelineWindow(size_t slots)
{
    m_host.RequireAlive();
    if (!slots)
        throw std::invalid_argument("A pipeline preparation window needs at least one slot");
    bool ready = true;
    if (m_batch) {
        for (const auto &kernel : m_batch->kernels) {
            const auto &owner = kernel->PipelineOwner();
            if (!owner.m_deferredPipeline)
                continue;
            if (!slots)
                return false;
            const bool started = !owner.m_pendingPipeline;
            const bool complete = kernel->TryPreparePipeline();
            if (started || !complete)
                --slots;
            ready &= complete;
        }
    }
    if (ready)
        m_pipelinePrerequisitesPending = false;
    return ready;
}

bool PreparedComputeBatch::IsPipelinePreparationBlocked() const
{
    if (!m_batch)
        return false;
    bool pending = false;
    for (const auto &kernel : m_batch->kernels) {
        const auto &pipeline = kernel->PipelineOwner();
        if (!pipeline.m_deferredPipeline)
            continue;
        if (!pipeline.m_pendingPipeline || pipeline.m_pendingPipeline->preparation.IsReady())
            return false;
        pending = true;
    }
    return pending;
}

void PreparedComputeBatch::RequirePipelines(const std::vector<std::shared_ptr<ComputeKernel>> &kernels)
{
    for (const auto &kernel : kernels) {
        if (!kernel || !kernel->PipelineOwner().m_deferredPipeline)
            continue;
        auto &preparation = m_batch->kernels;
        if (std::find(preparation.begin(), preparation.end(), kernel) == preparation.end())
            preparation.push_back(kernel);
        m_pipelinePrerequisitesPending = true;
    }
}

std::optional<bool> PreparedComputeBatch::WaitForPreparation(uint64_t maxWaitNanoseconds)
{
    m_host.RequireAlive();
    if (!m_batch)
        return std::nullopt;
    for (const auto &kernel : m_batch->kernels) {
        const auto &pending = kernel->PipelineOwner().m_pendingPipeline;
        if (!pending)
            continue;
        if (pending->preparation.wait)
            return kernel->PreparePipeline(true);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(maxWaitNanoseconds);
        const auto &completion = pending->preparation.completion;
        if (!completion.WaitUntil(deadline))
            return false;
        return kernel->TryPreparePipeline();
    }
    return std::nullopt;
}

bool PreparedComputeBatch::OverwritesBeforeRead(const ComputeBufferState &state) const
{
    intervals::Set covered;
    const auto full = [&] { return intervals::Contains(covered, 0, state.GetDesc().GetByteSize()); };
    for (const auto &update : m_batch->updates)
        if (update.state.get() == &state)
            intervals::Add(covered, update.offset, update.offset + update.data.size());
    if (full())
        return true;
    for (const auto &dispatch : m_batch->dispatches) {
        const auto &work = *dispatch.work;
        for (size_t index = 0; index < work.states.size(); ++index)
            if (work.states[index].get() == &state &&
                (static_cast<uint8_t>(work.bufferAccesses[index]) & static_cast<uint8_t>(ComputeBufferAccess::Read)))
                return false;
        if (work.proof && !work.IsIndirect())
            for (const auto &write : work.proof->writes)
                if (work.states[write.binding].get() == &state)
                    intervals::Add(covered, write.offset, write.offset + write.byteSize);
        if (full())
            return true;
    }
    for (const auto &copy : m_batch->copies) {
        if (copy.sourceState.get() == &state &&
            !intervals::Contains(covered, copy.region.sourceOffset, copy.region.sourceOffset + copy.region.byteSize))
            return false;
        if (copy.destinationState.get() == &state)
            intervals::Add(covered, copy.region.destinationOffset,
                           copy.region.destinationOffset + copy.region.byteSize);
        if (full())
            return true;
    }
    return false;
}

std::vector<std::shared_ptr<ComputeBufferState>> PreparedComputeBatch::WriterStates() const
{
    std::vector<std::shared_ptr<ComputeBufferState>> writers;
    VisitWriters([&](const auto &state) {
        if (std::find(writers.begin(), writers.end(), state) == writers.end())
            writers.push_back(state);
        return false;
    });
    return writers;
}

uint64_t PreparedComputeBatch::GetPreparationBytes() const
{
    uint64_t bytes = 0;
    for (const auto &state : WriterStates()) {
        const auto current = state->GetAllocation();
        const bool hasReusableSpare = state->m_reuseOverwrites && OverwritesBeforeRead(*state) &&
                                      std::any_of(state->m_overwriteSpares.begin(), state->m_overwriteSpares.end(),
                                                  [](const auto &spare) { return spare && spare.use_count() == 1; });
        if (current->m_readers && !state->m_disjointRingReuse && !hasReusableSpare &&
            std::none_of(m_writeVersions.begin(), m_writeVersions.end(),
                         [&](const auto &version) { return version.target == state; }))
            bytes += current->GetByteSize();
    }
    return bytes;
}

bool PreparedComputeBatch::ResolveStorage(bool managed)
{
    if (!RequiresPreparation())
        return true;
    bool pipelinesReady = true;
    for (const auto &kernel : m_batch->kernels)
        pipelinesReady &= kernel->PreparePipeline(!managed);
    if (!pipelinesReady)
        return false;
    m_pipelinePrerequisitesPending = false;
    std::vector<WriteVersion> resolved;
    std::vector<std::shared_ptr<ComputeBufferAllocation>> invalidated;
    for (const auto &state : WriterStates()) {
        const auto base = state->GetAllocation();
        if (!base->m_readers || state->m_disjointRingReuse)
            continue;
        const auto previous = std::find_if(m_writeVersions.begin(), m_writeVersions.end(),
                                           [&](const auto &version) { return version.target == state; });
        if (previous != m_writeVersions.end() && previous->base == base) {
            resolved.push_back(*previous);
            continue;
        }
        const bool overwrites = OverwritesBeforeRead(*state);
        auto candidate = previous != m_writeVersions.end() ? previous->candidate : nullptr;
        if (!candidate) {
            std::shared_ptr<ComputeBufferAllocation> allocation;
            // Any queued consumer or frozen view still owns its physical allocation.
            auto &spares = state->m_overwriteSpares;
            const auto reusable = (overwrites && state->m_reuseOverwrites)
                                      ? std::find_if(spares.begin(), spares.end(),
                                                     [](const auto &spare) { return spare && spare.use_count() == 1; })
                                      : spares.end();
            if (reusable != spares.end()) {
                allocation = std::move(*reusable);
                allocation->m_initialized.clear();
                allocation->m_written.clear();
            } else {
                allocation = ComputeBufferAllocation::CreatePrivate(m_host.device, base->GetStorageDesc(),
                                                                    base->IsGraphWritable(), managed);
            }
            if (!allocation)
                return false;
            candidate = std::shared_ptr<ComputeBuffer>(new ComputeBuffer(
                m_host, std::make_shared<ComputeBufferState>(state->GetDesc(), std::move(allocation), false)));
        } else {
            invalidated.push_back(candidate->GetAllocation());
        }
        auto source = std::shared_ptr<ComputeBuffer>(
            new ComputeBuffer(m_host, std::make_shared<ComputeBufferState>(state->GetDesc(), base, true)));
        intervals::Set preserve;
        if (!overwrites) {
            preserve = base->m_written;
            intervals::Add(preserve, base->m_initialized);
        }
        const auto offset = preserve.empty() ? 0 : preserve.front().first;
        resolved.push_back({state, base, std::move(source), std::move(candidate), std::move(preserve), 0, offset});
    }
    // Commit the new binding only after all new allocations fit. Keep the
    // current copy and cursor if their source version is still the same.
    if (m_preservation) {
        const auto &old = m_writeVersions[m_preservationVersion];
        const auto current = std::find_if(resolved.begin(), resolved.end(), [&](const auto &version) {
            return version.target == old.target && version.base == old.base;
        });
        if (current == resolved.end()) {
            m_preservation->Cancel();
            m_preservation.reset();
        } else {
            m_preservationVersion = static_cast<size_t>(current - resolved.begin());
        }
    }
    for (const auto &allocation : invalidated) {
        // Any earlier copies into this still private candidate precede the
        // new preservation copies on the same compute queue.
        allocation->m_initialized.clear();
        allocation->m_written.clear();
    }
    m_writeVersions.swap(resolved);
    m_batch->preservation.clear();
    m_batch->preservationBytes = 0;
    const auto resolve = [&](const auto &state) {
        for (const auto &version : m_writeVersions)
            if (version.target == state)
                return version.candidate->GetAllocation();
        return state->GetAllocation();
    };
    m_batch->updatedBuffers.clear();
    m_batch->writtenBuffers.clear();
    const auto include = [](auto &values, const auto &allocation) {
        if (std::find(values.begin(), values.end(), allocation) == values.end())
            values.push_back(allocation);
    };
    for (auto &update : m_batch->updates) {
        update.allocation = resolve(update.state);
        include(m_batch->updatedBuffers, update.allocation);
    }
    bool dispatchAllocationsChanged = false;
    const auto rebind = [&](size_t dispatchIndex) {
        auto &entry = m_batch->dispatches[dispatchIndex].work;
        const auto &work = *entry;
        std::shared_ptr<ComputeKernel::PreparedDispatch> rebound;
        for (size_t index = 0; index < work.states.size(); ++index) {
            const auto allocation = resolve(work.states[index]);
            if (work.allocations[index] != allocation) {
                if (!rebound)
                    rebound = std::make_shared<ComputeKernel::PreparedDispatch>(ComputeKernel::PreparedDispatch(work));
                rebound->allocations[index] = allocation;
                dispatchAllocationsChanged = true;
            }
            if (static_cast<uint8_t>(work.bufferAccesses[index]) & static_cast<uint8_t>(ComputeBufferAccess::Write))
                include(m_batch->writtenBuffers, allocation);
        }
        if (!rebound && work.pipeline == work.kernel->PipelineHandle() && work.group.IsValid())
            return false;
        if (!rebound)
            rebound = std::make_shared<ComputeKernel::PreparedDispatch>(ComputeKernel::PreparedDispatch(work));
        rebound->pipeline = work.kernel->PipelineHandle();
        work.kernel->BindDispatchStorage(*rebound);
        entry = std::move(rebound);
        return true;
    };
    size_t next = 0;
    for (auto &block : m_batch->valueBlocks) {
        for (; next < block.first; ++next)
            rebind(next);
        const size_t end = block.first + block.count;
        // An inline output can rotate without changing the compute block.
        // Check the compiled endpoints before walking individual dispatches.
        const auto &bindings = block.transfer->bindings;
        if (!block.transfer->pendingPipeline && std::all_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
                return resolve(binding.state).get() == binding.allocation;
            })) {
            for (const auto &binding : bindings)
                if (binding.writes)
                    include(m_batch->writtenBuffers, resolve(binding.state));
            next = end;
            continue;
        }
        bool changed = false;
        for (; next < end; ++next)
            changed |= rebind(next);
        if (changed) {
            block.transfer = ComputeValueTransfer::Compile(m_batch->dispatches, block.first, block.count);
            block.replay = std::make_shared<ComputeReplayCache>();
        }
    }
    for (; next < m_batch->dispatches.size(); ++next)
        rebind(next);
    if (dispatchAllocationsChanged) {
        // Frozen outputs may move a writer to a fresh allocation. Record the
        // producer of the allocation actually bound for this submission.
        m_batch->dispatchAllocations.clear();
        std::unordered_set<ComputeBufferAllocation *> seen;
        for (const auto &dispatch : m_batch->dispatches)
            for (const auto &allocation : dispatch.work->allocations)
                if (seen.insert(allocation.get()).second)
                    m_batch->dispatchAllocations.push_back(allocation);
    }
    for (auto &copy : m_batch->copies) {
        copy.source = resolve(copy.sourceState);
        copy.destination = resolve(copy.destinationState);
        include(m_batch->writtenBuffers, copy.destination);
    }
    for (const auto &read : m_readbacks)
        if (!read->IsCancelled())
            read->Rebind(resolve(read->m_source));
    return true;
}

bool PreparedComputeBatch::HasPreservationWork() const noexcept
{
    return m_batch && m_batch->preservation.empty() &&
           std::any_of(m_writeVersions.begin(), m_writeVersions.end(),
                       [](const auto &version) { return version.region < version.preserve.size(); });
}

bool PreparedComputeBatch::InlinePreservation(uint64_t maxBytes)
{
    const auto writerBytes = GetTransferBytes();
    if (writerBytes > maxBytes)
        return false;
    auto remaining = maxBytes - writerBytes;
    for (const auto &version : m_writeVersions) {
        for (size_t index = version.region; index < version.preserve.size(); ++index) {
            const auto [begin, end] = version.preserve[index];
            const auto length = end - (index == version.region ? version.offset : begin);
            if (length > remaining)
                return false;
            remaining -= length;
        }
    }
    std::vector<ComputeKernel::PreparedBatch::Copy> prefix;
    for (const auto &version : m_writeVersions) {
        for (size_t index = version.region; index < version.preserve.size(); ++index) {
            const auto [begin, end] = version.preserve[index];
            const auto offset = index == version.region ? version.offset : begin;
            prefix.push_back({version.base,
                              version.candidate->GetAllocation(),
                              version.source->m_state,
                              version.candidate->m_state,
                              {offset, offset, end - offset},
                              true});
        }
    }
    m_batch->preservation = std::move(prefix);
    m_batch->preservationBytes = maxBytes - writerBytes - remaining;
    return true;
}

PreparedComputeBatch::PreservationPreparation PreparedComputeBatch::PreparePreservation(uint64_t maxBytes, bool managed,
                                                                                        bool inlineIfFits)
{
    m_host.RequireAlive();
    if (!maxBytes)
        throw std::invalid_argument("Preservation needs a positive byte allowance");
    if (!ResolveStorage(managed))
        return {false, {}};
    maxBytes = std::max(uint64_t{4}, maxBytes - maxBytes % 4);
    if (m_preservation) {
        if (m_preservation->GetSubmission().IsValid()) {
            auto &version = m_writeVersions[m_preservationVersion];
            version.offset = m_preservationEnd;
            if (version.offset == version.preserve[version.region].second) {
                ++version.region;
                if (version.region < version.preserve.size())
                    version.offset = version.preserve[version.region].first;
            }
        } else {
            if (m_preservation->GetTransferBytes() <= maxBytes)
                return {true, m_preservation};
            // The writer still owns the original range. Replace only its
            // unsubmitted copy and keep the first unaccepted byte as the cursor.
            m_preservation->Cancel();
        }
        m_preservation.reset();
    }
    if (!HasPreservationWork() || (inlineIfFits && InlinePreservation(maxBytes)))
        return {true, {}};
    for (size_t index = 0; index < m_writeVersions.size(); ++index) {
        auto &version = m_writeVersions[index];
        if (version.region == version.preserve.size())
            continue;
        const auto bytes = std::min(maxBytes, version.preserve[version.region].second - version.offset);
        m_preservation = PrepareComputeBatch(
            m_host, {}, {}, {}, {{version.source, version.candidate, {version.offset, version.offset, bytes}}});
        m_preservation->m_batch->copies.front().preserveInitialization = true;
        m_preservationVersion = index;
        m_preservationEnd = version.offset + bytes;
        return {true, m_preservation};
    }
    return {true, {}};
}

void PreparedComputeBatch::AppendRetainedStorage(std::vector<ComputeStorageBlock> &blocks) const
{
    for (const auto &version : m_writeVersions) {
        version.source->AppendRetainedStorage(blocks);
        version.candidate->AppendRetainedStorage(blocks);
    }
    if (m_batch) {
        for (const auto &buffer : m_batch->updatedBuffers)
            buffer->AppendRetainedStorage(blocks);
        for (const auto &buffer : m_batch->dispatchAllocations)
            buffer->AppendRetainedStorage(blocks);
        for (const auto &dispatch : m_batch->dispatches) {
            for (const auto &state : dispatch.work->states)
                state->GetAllocation()->AppendRetainedStorage(blocks);
        }
        for (const auto &update : m_batch->updates)
            update.state->GetAllocation()->AppendRetainedStorage(blocks);
        for (const auto &copy : m_batch->copies) {
            copy.source->AppendRetainedStorage(blocks);
            copy.destination->AppendRetainedStorage(blocks);
            copy.sourceState->GetAllocation()->AppendRetainedStorage(blocks);
            copy.destinationState->GetAllocation()->AppendRetainedStorage(blocks);
        }
        for (const auto &read : m_batch->readOwners)
            if (read)
                read->AppendRetainedStorage(blocks);
    }
    for (const auto &read : m_readbacks)
        read->AppendRetainedStorage(blocks);
}

uint64_t PreparedComputeBatch::GetRetainedPayloadBytes() const noexcept
{
    uint64_t bytes = 0;
    if (m_batch) {
        for (const auto &update : m_batch->updates)
            bytes += update.data.capacity();
        for (const auto &dispatch : m_batch->dispatches)
            bytes += dispatch.work->pushConstants.capacity();
    }
    return bytes;
}

uint64_t PreparedComputeBatch::GetTransferBytes() const noexcept
{
    if (m_ticket.IsValid())
        return m_transferBytes;
    if (!m_batch)
        return 0;
    uint64_t bytes = m_uploadBytes + m_copyBytes + m_batch->preservationBytes;
    for (const auto &read : m_readbacks)
        if (!read->IsCancelled())
            bytes += read->GetByteSize();
    return bytes;
}

bool PreparedComputeBatch::Cancel() noexcept
{
    if (!m_batch || m_ticket.IsValid())
        return false;
    for (const auto &read : m_readbacks)
        read->Cancel();
    if (m_preservation)
        m_preservation->Cancel();
    m_preservation.reset();
    m_writeVersions.clear();
    m_batch.reset();
    return true;
}

std::shared_ptr<ComputeReadback> PreparedComputeBatch::Readback(size_t index) const
{
    return m_readbacks.at(index);
}

SubmissionTicket PreparedComputeBatch::Submit()
{
    m_host.RequireAlive();
    while (auto preservation = PreparePreservation(64 * 1024, false).copy)
        (void)preservation->Submit();
    return *SubmitInternal(true);
}

std::optional<SubmissionTicket> PreparedComputeBatch::TrySubmit()
{
    return SubmitInternal(false);
}

ComputeCompletion PreparedComputeBatch::GetCompletion() const
{
    if (!m_ticket.IsValid())
        throw std::logic_error("Compute completion requires an accepted submission");
    return ComputeCompletion(m_host, m_ticket, m_receipt);
}

uint64_t PreparedComputeBatch::GetPendingStagingBytes() const noexcept
{
    if (!m_batch || m_ticket.IsValid())
        return 0;
    uint64_t bytes = m_uploadStagingBytes;
    for (const auto &read : m_readbacks)
        if (!read->IsCancelled() && !read->m_storage->staging)
            bytes += read->GetByteSize();
    return bytes;
}

bool PreparedComputeBatch::PrepareReadbacks(bool managed)
{
    // Keep tentative storage local until the entire batch can record. A
    // capacity refusal must not pin some of its readbacks across retries.
    std::vector<std::pair<ComputeReadback *, std::shared_ptr<BufferResource>>> staging;
    for (const auto &read : m_readbacks) {
        if (read->IsCancelled() || read->m_storage->staging)
            continue;
        auto buffer = read->AllocateStaging(managed);
        if (!buffer)
            return false;
        staging.emplace_back(read.get(), std::move(buffer));
    }
    for (auto &[read, buffer] : staging)
        read->m_storage->staging = std::move(buffer);
    return true;
}

bool PreparedComputeBatch::Record(ComputeRecordingContext &context)
{
    // Graph writers need the contents, not just the allocation, protected
    // until this accepted read retires. Pure Compute FIFO keeps early release.
    m_batch->contentReadOwners.clear();
    const auto retain = [&](const auto &allocation, const auto &desc) {
        if (allocation->IsGraphWritable() &&
            std::none_of(m_batch->contentReadOwners.begin(), m_batch->contentReadOwners.end(),
                         [&](const auto &value) { return value->GetAllocation() == allocation; }))
            m_batch->contentReadOwners.push_back(std::make_shared<ComputeBufferState>(desc, allocation, true));
    };
    for (const auto &dispatch : m_batch->dispatches) {
        const auto &work = *dispatch.work;
        for (size_t index = 0; index < work.allocations.size(); ++index)
            if (static_cast<uint8_t>(work.bufferAccesses[index]) & static_cast<uint8_t>(ComputeBufferAccess::Read))
                retain(work.allocations[index], work.states[index]->GetDesc());
    }
    for (const auto &copy : m_batch->preservation)
        retain(copy.source, copy.sourceState->GetDesc());
    for (const auto &copy : m_batch->copies)
        retain(copy.source, copy.sourceState->GetDesc());
    for (const auto &read : m_readbacks)
        if (!read->IsCancelled())
            retain(read->m_storage->source, read->m_source->GetDesc());
    return ComputeKernel::RecordBatch(context, *m_batch, m_readbacks);
}

bool PreparedComputeBatch::CanShareSubmission() const
{
    return !m_ticket.IsValid() && HasWork() && m_readbacks.empty() && m_writeVersions.empty() && !RequiresPreparation();
}

bool PreparedComputeBatch::TrySubmitTogether(const std::vector<std::shared_ptr<PreparedComputeBatch>> &batches)
{
    if (batches.size() < 2)
        throw std::invalid_argument("A shared compute submission needs at least two packets");
    auto &host = batches.front()->m_host;
    host.RequireAlive();
    std::vector<ComputeKernel::BufferValueState> values;
    auto owners = std::make_shared<std::vector<std::shared_ptr<ComputeKernel::PreparedBatch>>>();
    owners->reserve(batches.size());
    auto receipt = std::make_shared<ComputeExecutionReceipt>();
    uint64_t staging = 0;
    for (const auto &batch : batches) {
        if (!batch->m_host.SharesServicesWith(host) || !batch->CanShareSubmission())
            throw std::logic_error("Shared compute submission requires ready device-only packets from one owner");
        if (std::find(owners->begin(), owners->end(), batch->m_batch) != owners->end())
            throw std::invalid_argument("A compute packet cannot appear twice in one submission");
        owners->push_back(batch->m_batch);
        staging += batch->m_uploadStagingBytes;
        // No allocation in kernel ticket attachment after this shared submit.
        for (const auto &kernel : batch->m_batch->kernels)
            kernel->m_pending.reserve(kernel->m_pending.size() + 1);
    }
    const auto record = [&](ComputeRecordingContext &context) {
        for (const auto &batch : batches)
            ComputeKernel::PrepareValues(*batch->m_batch, values);
        for (const auto &batch : batches)
            if (!batch->Record(context))
                return false;
        return true;
    };
    const auto ticket = host.Queue().TrySubmit(record, {std::move(owners), receipt, staging});
    if (!ticket)
        return false;
    if (!ticket->IsValid())
        throw std::runtime_error("Failed to submit shared compute batch");
    for (const auto &batch : batches) {
        batch->m_ticket = *ticket;
        batch->m_receipt = receipt;
    }
    for (auto &value : values) {
        value.allocation->m_initialized.swap(value.initialized);
        value.allocation->m_written.swap(value.written);
    }
    for (const auto &batch : batches)
        batch->Accepted(*ticket);
    return true;
}

std::optional<SubmissionTicket> PreparedComputeBatch::SubmitInternal(bool block)
{
    m_host.RequireAlive();
    if (m_ticket.IsValid())
        throw std::logic_error("Compute batch has already been submitted");
    if (!HasWork())
        throw std::logic_error("Compute batch has no remaining work");
    if (RequiresPreparation() || HasPreservationWork())
        throw std::logic_error("Prepare and accept preservation work before submitting the original compute batch");
    std::vector<ComputeKernel::BufferValueState> values;
    const auto record = [&](ComputeRecordingContext &context) {
        // Read the latest accepted prefix only once a slot is available. All
        // allocation and proof checks finish before recording real commands.
        ComputeKernel::PrepareValues(*m_batch, values);
        return Record(context);
    };
    const ComputeSubmissionResources owners{m_batch, m_receipt, m_uploadStagingBytes};
    if (block)
        (void)PrepareReadbacks(false);
    const auto ticket = block ? std::optional{m_host.Queue().Submit(record, owners)}
                              : m_host.Queue().TrySubmit(record, owners, [&] { return PrepareReadbacks(true); });
    if (!ticket)
        return std::nullopt;
    if (!ticket->IsValid())
        throw std::runtime_error("Failed to submit compute batch");
    // Acceptance is final even if later host bookkeeping reports an error.
    m_ticket = *ticket;
    for (auto &value : values) {
        value.allocation->m_initialized.swap(value.initialized);
        value.allocation->m_written.swap(value.written);
    }
    Accepted(*ticket);
    return ticket;
}

void PreparedComputeBatch::Accepted(SubmissionTicket ticket)
{
    m_transferBytes = m_uploadBytes + m_copyBytes + m_batch->preservationBytes;
    for (const auto &buffer : m_batch->updatedBuffers) {
        buffer->m_lastWriteSubmission = ticket;
        buffer->m_lastWriterQueue = ticket.queue;
    }
    for (const auto &buffer : m_batch->writtenBuffers) {
        buffer->m_lastWriteSubmission = ticket;
        buffer->m_lastWriterQueue = ticket.queue;
    }
    for (auto &version : m_writeVersions) {
        m_host.device.PublishPrivateBuffer(version.candidate->GetBuffer());
        version.target->m_allocation = version.candidate->GetAllocation();
        if (version.target->m_reuseOverwrites) {
            auto &spares = version.target->m_overwriteSpares;
            auto emptySlot = std::find_if(spares.begin(), spares.end(), [](const auto &s) { return !s; });
            if (emptySlot != spares.end()) {
                *emptySlot = version.base;
            } else {
                for (size_t s = spares.size() - 1; s > 0; --s)
                    spares[s] = std::move(spares[s - 1]);
                spares[0] = version.base;
            }
        }
    }
    uint64_t readbackBytes = 0;
    for (size_t index = 0; index < m_readbacks.size(); ++index) {
        // Stabilize each result ticket and its independent queue owner before
        // any kernel bookkeeping can throw after GPU acceptance.
        m_batch->readOwners[index] = m_readbacks[index]->Attach(ticket, m_receipt);
        if (m_batch->readOwners[index])
            readbackBytes += m_readbacks[index]->GetByteSize();
    }
    m_host.Queue().RecordDispatches(m_dispatchCount);
    m_transferBytes += readbackBytes;
    if (m_uploadBytes != 0)
        m_host.Queue().RecordUpload(m_uploadBytes);
    if (readbackBytes != 0)
        m_host.Queue().RecordReadback(readbackBytes);
    for (const auto &copy : m_batch->preservation)
        m_host.Queue().RecordCopy(copy.region.byteSize);
    for (const auto &copy : m_batch->copies)
        m_host.Queue().RecordCopy(copy.region.byteSize);
    for (const auto &kernel : m_batch->kernels)
        kernel->Attach(ticket);
    // Commands now contain the upload bytes/constants. Keep only GPU owners
    // in the queue's shared bundle, not another full CPU payload until retirement.
    m_batch->updates.clear();
    m_batch->writtenBuffers.clear();
    m_batch->valueBlocks.clear();
    m_batch->dispatches.clear();
    // Accepted compute reads are ordered before later writes on this queue.
    // Keep actual allocations to the fence, not mutable endpoint slots or an
    // extra content lease after their last unsubmitted read has been recorded.
    for (auto &copy : m_batch->preservation) {
        copy.sourceState.reset();
        copy.destinationState.reset();
    }
    for (auto &copy : m_batch->copies) {
        copy.sourceState.reset();
        copy.destinationState.reset();
    }
    m_batch.reset();
    m_preservation.reset();
    m_writeVersions.clear();
}

SubmissionTicket SubmitComputeBatch(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                    std::vector<ComputeDispatchDesc> dispatches)
{
    return PrepareComputeBatch(host, std::move(updates), std::move(dispatches))->Submit();
}

std::vector<std::vector<uint8_t>> SubmitComputeBatchAndRead(ComputeHost &host, std::vector<ComputeBufferUpdate> updates,
                                                            std::vector<ComputeDispatchDesc> dispatches,
                                                            std::vector<ComputeBufferRead> reads)
{
    if (updates.empty() && dispatches.empty() && reads.empty())
        return {};
    const auto readCount = reads.size();
    auto batch = PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads));
    (void)batch->Submit();
    batch->GetCompletion().Wait();
    std::vector<std::vector<uint8_t>> result;
    result.reserve(readCount);
    for (size_t index = 0; index < readCount; ++index)
        result.push_back(batch->Readback(index)->GetData());
    return result;
}

void ComputeKernel::BindDispatchStorage(PreparedDispatch &dispatch, std::shared_ptr<const ComputeGraphReads> reads)
{
    if (m_graphReadBindings.empty() && dispatch.bufferSlices.empty()) {
        dispatch.group = ResolveBindGroup(dispatch.allocations);
        return;
    }
    dispatch.retainedGroup = ResolveRetainedBindGroup(dispatch.allocations, std::move(reads), dispatch.bufferSlices);
    dispatch.group = dispatch.retainedGroup->group;
}

void ComputeKernel::SetBufferBindings(BindGroupDesc &description,
                                      const std::vector<std::shared_ptr<ComputeBufferAllocation>> &allocations,
                                      const std::vector<ComputeBufferSlice> &slices) const
{
    for (size_t index = 0; index < m_bufferBindings.size(); ++index) {
        const ComputeBufferSlice slice = slices.empty() ? ComputeBufferSlice{} : slices[index];
        description.buffers[description.bufferCount++] = {
            m_bufferBindings[index], m_bufferBindingTypes[index], allocations[index]->GetBuffer(),
            slice.byteSize ? slice.offset : 0, slice.byteSize ? slice.byteSize : allocations[index]->GetByteSize()};
    }
}

BindGroupHandle ComputeKernel::ResolveBindGroup(const std::vector<std::shared_ptr<ComputeBufferAllocation>> &buffers)
{
    CollectBindingGroups();
    for (const auto &entry : m_groups) {
        bool matches = m_bufferBindings.size() == entry.allocations.size();
        for (size_t index = 0; matches && index < m_bufferBindings.size(); ++index) {
            const auto cached = entry.allocations[index].lock();
            matches = cached && buffers[index].get() == cached.get();
        }
        if (matches)
            return entry.group;
    }

    BindGroupDesc groupDesc;
    groupDesc.layout = LayoutHandle();
    SetBufferBindings(groupDesc, buffers, {});
    const auto group = m_host.device.CreateBindGroup(groupDesc);
    if (!group.IsValid())
        throw std::runtime_error("Failed to create compute kernel bind group");
    std::vector<std::weak_ptr<ComputeBufferAllocation>> weakBuffers;
    weakBuffers.reserve(m_bufferBindings.size());
    for (size_t index = 0; index < m_bufferBindings.size(); ++index)
        weakBuffers.push_back(buffers[index]);
    m_groups.push_back({group, std::move(weakBuffers)});
    return group;
}

std::shared_ptr<const ComputeKernel::RetainedBindingGroup>
ComputeKernel::ResolveRetainedBindGroup(const std::vector<std::shared_ptr<ComputeBufferAllocation>> &buffers,
                                        std::shared_ptr<const ComputeGraphReads> reads,
                                        const std::vector<ComputeBufferSlice> &slices)
{
    BindGroupDesc description;
    description.layout = LayoutHandle();
    SetBufferBindings(description, buffers, slices);
    for (const auto &resource : m_graphReadBindings) {
        const auto &binding = resource.binding;
        if (binding.type == BindingType::StorageBuffer) {
            const auto &value = reads->buffers.at(resource.name);
            if (!value.owner)
                throw std::invalid_argument("Graph compute buffer has no retained publication: " + resource.name);
            description.buffers[description.bufferCount++] = {binding.binding, binding.type, value.handle, value.offset,
                                                              value.byteSize};
        } else {
            const auto &value = reads->textures.at(resource.name);
            if (!value.owner)
                throw std::invalid_argument("Graph compute texture has no retained publication: " + resource.name);
            description.textures[description.textureCount++] = {binding.binding, binding.type, value.view,
                                                                value.sampler, binding.depthRead};
        }
    }
    auto cached = m_retainedGroups.begin();
    while (cached != m_retainedGroups.end()) {
        const auto group = cached->lock();
        if (!group)
            cached = m_retainedGroups.erase(cached);
        else {
            if (group->Matches(description))
                return group;
            ++cached;
        }
    }
    auto group = std::make_shared<RetainedBindingGroup>(m_host, std::move(description), buffers, std::move(reads));
    m_retainedGroups.push_back(group);
    return group;
}

void ComputeKernel::CollectBindingGroups()
{
    auto entry = m_groups.begin();
    while (entry != m_groups.end()) {
        const bool expired =
            std::any_of(entry->allocations.begin(), entry->allocations.end(),
                        [](const std::weak_ptr<ComputeBufferAllocation> &buffer) { return buffer.expired(); });
        if (!expired) {
            ++entry;
            continue;
        }
        m_host.device.Release(entry->group);
        entry = m_groups.erase(entry);
    }
}

void ComputeKernel::Collect()
{
    m_host.Queue().Collect();
    auto pending = m_pending.begin();
    while (pending != m_pending.end()) {
        if (!m_host.Queue().IsComplete(pending->ticket)) {
            ++pending;
            continue;
        }
        pending = m_pending.erase(pending);
    }
    CollectBindingGroups();
}

void ComputeKernel::Wait()
{
    m_host.RequireAlive();
    for (const auto &pending : m_pending)
        m_host.Queue().Wait(pending.ticket);
    m_pending.clear();
    CollectBindingGroups();
}

void ComputeKernel::Destroy() noexcept
{
    if (m_pendingPipeline) {
        auto &preparation = m_pendingPipeline->preparation;
        if (preparation.completion.Cancel())
            JobSystem::Get().WaitPassiveCompletion(preparation.completion);
        preparation = {};
    }
    // Accepted compute batches retain the kernel until completion; frame
    // callers retain PreparedDispatch until their Graphics completion epoch.
    // Destruction must not wait on a queue or call a retired device.
    const auto release = [&] {
        for (const auto &entry : m_groups)
            m_host.device.Release(entry.group);
        if (m_pendingPipeline)
            m_host.device.Release(m_pendingPipeline->shader);
        m_host.device.Release(m_pipeline);
        m_host.device.Release(m_layout);
    };
    if (const auto &lifetime = m_host.GetLifetime(); lifetime) {
        std::shared_lock lock(lifetime->gate);
        if (lifetime->alive.load(std::memory_order_acquire))
            release();
    } else {
        release();
    }
    m_groups.clear();
    m_pending.clear();
    m_pipeline = {};
    m_layout = {};
    m_pendingPipeline.reset();
    m_deferredPipeline.reset();
}

namespace
{
bool Overlaps(const ComputeWorkRange &left, const ComputeWorkRange &right)
{
    return left.offset < right.offset + right.byteSize && right.offset < left.offset + left.byteSize;
}

uint64_t StorageIdentity(BufferHandle handle)
{
    return handle.IsValid() ? (uint64_t(handle.generation) << 32 | handle.index) : 0;
}

void ValidateWorkAliases(const ComputeWorkDispatch &dispatch, const std::vector<uint64_t> &identities)
{
    const auto sharesAllocation = [&](uint32_t left, uint32_t right) {
        return left == right || (identities[left] && identities[left] == identities[right]);
    };
    if (dispatch.prefix) {
        const auto &prefix = *dispatch.prefix;
        const auto count = dispatch.bindings[prefix.count.binding].range.slot;
        const auto payload = dispatch.bindings[prefix.payload.binding].range.slot;
        if (sharesAllocation(count, payload))
            throw std::invalid_argument("Counted compute count and payload require distinct allocations");
        for (size_t index = 0; index < dispatch.bindings.size(); ++index) {
            const auto &binding = dispatch.bindings[index];
            if ((Writes(binding.access) && sharesAllocation(binding.range.slot, count)) ||
                (index != prefix.payload.binding && sharesAllocation(binding.range.slot, payload) &&
                 (Writes(binding.access) || Writes(prefix.access))))
                throw std::invalid_argument("Counted compute bindings alias writable count or payload storage");
        }
    }
    for (size_t index = 0; index < dispatch.bindings.size(); ++index) {
        const auto &left = dispatch.bindings[index];
        if (dispatch.indirectArguments && sharesAllocation(left.range.slot, dispatch.indirectArguments->slot) &&
            Writes(left.access))
            throw std::invalid_argument("Indirect arguments cannot alias writable shader storage");
        for (size_t other = 0; other < index; ++other) {
            const auto &right = dispatch.bindings[other];
            if (sharesAllocation(left.range.slot, right.range.slot) && (Writes(left.access) || Writes(right.access)) &&
                Overlaps(left.range, right.range))
                throw std::invalid_argument("Compute work writable bindings overlap");
        }
    }
}

void ValidateWorkIsolation(const std::vector<ComputeWorkSlot> &slots, const std::vector<ComputeWorkPort> &ports,
                           const std::vector<ComputeWorkDispatch> &dispatches, const std::vector<uint64_t> &identities)
{
    struct AllocationUses
    {
        bool aliases = false, external = false;
        std::vector<ComputeWorkBinding> bindings;
        std::vector<const ComputeWorkRange *> ports;
    };
    // Most instances bind distinct allocations. Compare logical lifetimes only
    // within an allocation that is actually shared, not across the whole graph.
    std::unordered_map<uint64_t, AllocationUses> allocations;
    allocations.reserve(slots.size());
    for (size_t index = 0; index < slots.size(); ++index) {
        if (!identities[index])
            continue;
        auto [entry, inserted] = allocations.try_emplace(identities[index]);
        auto &uses = entry->second;
        uses.aliases |= !inserted;
        uses.external |= bool(slots[index].external);
    }
    for (const auto &dispatch : dispatches) {
        if (dispatch.prefix) {
            const auto &prefix = *dispatch.prefix;
            for (const auto &range : {prefix.count, prefix.payload}) {
                const auto identity = identities[dispatch.bindings[range.binding].range.slot];
                if (identity && allocations.at(identity).aliases)
                    throw std::invalid_argument("Counted compute storage cannot alias another logical slot");
            }
        }
        for (const auto &binding : dispatch.bindings) {
            const auto identity = identities[binding.range.slot];
            if (!identity)
                continue;
            auto &uses = allocations.at(identity);
            if (uses.aliases)
                uses.bindings.push_back(binding);
        }
        if (dispatch.indirectArguments) {
            const auto &range = *dispatch.indirectArguments;
            const auto identity = identities[range.slot];
            if (identity && allocations.at(identity).aliases)
                allocations.at(identity).bindings.push_back({range, ComputeBufferAccess::Read});
        }
    }
    for (const auto &port : ports) {
        const auto identity = identities[port.range.slot];
        if (identity) {
            auto &uses = allocations.at(identity);
            if (uses.aliases)
                uses.ports.push_back(&port.range);
        }
    }
    for (const auto &allocation : allocations) {
        const auto &uses = allocation.second;
        for (const auto &binding : uses.bindings) {
            if (!Writes(binding.access))
                continue;
            if (uses.external)
                throw std::invalid_argument("Compute work input binding aliases read-only external storage");
            const auto conflicts = [&](const ComputeWorkRange &other) {
                return other.slot != binding.range.slot && Overlaps(binding.range, other);
            };
            for (const auto &other : uses.bindings)
                if (conflicts(other.range))
                    throw std::invalid_argument("Compute work input bindings alias distinct logical slot lifetimes");
            for (const auto *other : uses.ports)
                if (conflicts(*other))
                    throw std::invalid_argument("Compute work input binding aliases another logical port");
        }
    }
}
} // namespace

void ComputeWorkRecipe::ValidateStorageAliases(const std::vector<uint64_t> &identities) const
{
    if (identities.size() != m_slots.size())
        throw std::invalid_argument("Compute work requires one storage identity per slot");
    // Construction already checked every same-slot conflict. Binding can
    // only introduce a new one when two slots share nonzero storage.
    auto storage = identities;
    std::sort(storage.begin(), storage.end());
    const auto bound = std::upper_bound(storage.begin(), storage.end(), uint64_t{0});
    if (std::adjacent_find(bound, storage.end()) == storage.end())
        return;
    for (const auto &dispatch : m_dispatches)
        ValidateWorkAliases(dispatch, identities);
    ValidateWorkIsolation(m_slots, m_ports, m_dispatches, identities);
}

ComputeWorkRecipe::ComputeWorkRecipe(ComputeHost &host, std::vector<ComputeWorkSlot> slots,
                                     std::vector<ComputeWorkPort> ports, std::vector<ComputeWorkDispatch> dispatches)
    : m_host(host), m_slots(std::move(slots)), m_ports(std::move(ports)), m_dispatches(std::move(dispatches))
{
    if (!m_host.IsAlive())
        throw std::runtime_error("Compute work device is retired");
    // A native composite step may own persistent storage even when its
    // current numerical stage contributes no dispatches.
    if (m_slots.empty() &&
        (m_dispatches.empty() || std::any_of(m_dispatches.begin(), m_dispatches.end(),
                                             [](const auto &dispatch) { return dispatch.textureDomain.empty(); })))
        throw std::invalid_argument("Compute work requires buffer storage or a graph texture domain");
    std::vector<intervals::Set> initialized(m_slots.size());
    std::vector<uint64_t> identities(m_slots.size());
    for (size_t index = 0; index < m_slots.size(); ++index) {
        const auto &slot = m_slots[index];
        const auto &desc = slot.allocation;
        if (desc.elementCount == 0 || desc.lanes == 0 || desc.lanes > 4 || desc.scalarType > ComputeScalarType::Int64 ||
            desc.elementCount > (std::numeric_limits<uint64_t>::max)() / desc.GetElementStride())
            throw std::invalid_argument("Compute work allocation layout is invalid");
        if (slot.external) {
            const auto ticket = slot.external->GetLastWriteSubmission();
            if (!slot.external->GetHost().SharesServicesWith(m_host) || !slot.Accepts(slot.external->GetDesc()) ||
                !slot.external->GetBuffer().IsValid() || !ticket.IsValid() ||
                ticket.device != host.device.GetDeviceId())
                throw std::invalid_argument("Compute work external storage needs a matching accepted compute producer");
            identities[index] = StorageIdentity(slot.external->GetBuffer());
        }
    }
    const auto validateRange = [&](const ComputeWorkRange &range) {
        if (range.slot >= m_slots.size() || range.byteSize == 0 || range.offset % 4 || range.byteSize % 4)
            throw std::invalid_argument("Compute work binding range is invalid");
        const auto capacity = m_slots[range.slot].allocation.GetByteSize();
        if (range.offset > capacity || range.byteSize > capacity - range.offset)
            throw std::out_of_range("Compute work binding range exceeds its allocation");
    };
    const auto requireRead = [&](const ComputeWorkRange &range, const ComputeKernel &reader) {
        if (const auto &external = m_slots[range.slot].external; external) {
            if (!external->HasInitializedRange(range.offset, range.byteSize))
                throw std::invalid_argument("Compute work external input lacks an initialized logical range");
            intervals::Add(initialized[range.slot], range.offset, range.offset + range.byteSize);
        }
        if (!intervals::Contains(initialized[range.slot], range.offset, range.offset + range.byteSize))
            throw std::invalid_argument("Compute work reads storage without a prior complete writer or input port: " +
                                        reader.GetEntryPoint() + ", slot " + std::to_string(range.slot));
    };
    m_portIndices.reserve(m_ports.size());
    for (size_t index = 0; index < m_ports.size(); ++index) {
        const auto &port = m_ports[index];
        validateRange(port.range);
        if (port.name.empty() || !m_portIndices.emplace(port.name, index).second)
            throw std::invalid_argument("Compute work port names must be nonempty and unique");
        if (port.input) {
            if (m_slots[port.range.slot].external)
                throw std::invalid_argument("Compute work input ports must name per-instance storage");
            // An explicit caller precondition. This does not initialize an
            // instance; its graph must supply the complete writer before use.
            intervals::Add(initialized[port.range.slot], port.range.offset, port.range.offset + port.range.byteSize);
        }
    }
    std::vector<PrefixValue<uint32_t>> prefixes;
    std::vector<ComputeBufferAccess> accesses;
    for (const auto &dispatch : m_dispatches) {
        if (!dispatch.kernel || !dispatch.kernel->GetHost().SharesServicesWith(m_host))
            throw std::invalid_argument("Compute work kernels must share its host");
        if (!dispatch.textureDomain.empty()) {
            const auto &resources = dispatch.kernel->GetGraphReadBindings();
            const auto texture = std::find_if(resources.begin(), resources.end(), [&](const auto &resource) {
                return resource.name == dispatch.textureDomain &&
                       (resource.binding.type == BindingType::SampledTexture ||
                        resource.binding.type == BindingType::StorageTexture) &&
                       (resource.binding.viewDimension == TextureViewDimension::Texture2D ||
                        resource.binding.viewDimension == TextureViewDimension::Texture3D);
            });
            if (texture == resources.end() || dispatch.indirectArguments || dispatch.prefix)
                throw std::invalid_argument("Compute texture domain requires a reflected 2D or 3D graph texture: " +
                                            dispatch.textureDomain);
        }
        accesses.clear();
        accesses.reserve(dispatch.bindings.size());
        for (const auto &binding : dispatch.bindings) {
            validateRange(binding.range);
            accesses.push_back(binding.access);
            if (m_slots[binding.range.slot].external && Writes(binding.access))
                throw std::invalid_argument("Compute work cannot write external storage");
        }
        dispatch.kernel->ValidateDispatch(accesses, dispatch.pushConstants.size(), dispatch.groupCountX,
                                          dispatch.groupCountY, dispatch.groupCountZ,
                                          dispatch.indirectArguments.has_value());
        if (dispatch.indirectArguments) {
            const auto &arguments = *dispatch.indirectArguments;
            validateRange(arguments);
            if (arguments.byteSize != ComputeIndirectArguments::ByteSize)
                throw std::invalid_argument("Compute work indirect input must contain exactly three uint32 values");
            ValidateIndirectRange(m_slots[arguments.slot].allocation, arguments.offset);
            requireRead(arguments, *dispatch.kernel);
        }
        std::optional<PrefixValue<uint32_t>> produced;
        if (dispatch.prefix) {
            const auto &prefix = *dispatch.prefix;
            const auto describe = [&](uint32_t index) -> const ComputeBufferDesc & {
                return m_slots[dispatch.bindings[index].range.slot].allocation;
            };
            ValidatePrefixAccess(prefix, accesses, dispatch.kernel->m_defaultBufferAccesses, describe,
                                 {dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ},
                                 dispatch.indirectArguments.has_value(), !dispatch.completeWrites.empty());
            const auto exactRange = [&](const ComputeBindingRange &fact) {
                const auto &range = dispatch.bindings[fact.binding].range;
                if (fact.offset != range.offset || fact.byteSize != range.byteSize)
                    throw std::invalid_argument("Counted compute proof must describe the exact logical binding range");
                return range;
            };
            const auto count = exactRange(prefix.count);
            const auto payload = exactRange(prefix.payload);
            const PrefixValue<uint32_t> value{count.slot,       payload.slot,
                                              count.offset,     payload.offset,
                                              payload.byteSize, describe(prefix.payload.binding).GetElementStride()};
            if (prefix.access == ComputeBufferAccess::Read)
                RequirePrefix(prefixes, value);
            else
                produced = value;
        }
        for (uint32_t index = 0; index < dispatch.bindings.size(); ++index) {
            const auto &binding = dispatch.bindings[index];
            if (dispatch.kernel->m_bufferBindingTypes[index] == BindingType::UniformBuffer && Writes(binding.access))
                throw std::invalid_argument("Compute work uniform bindings must be read-only");
            if (Reads(binding.access) && !ReadsPrefix(dispatch.prefix, index))
                requireRead(binding.range, *dispatch.kernel);
        }
        ValidateWorkAliases(dispatch, identities);
        for (const auto &fact : dispatch.completeWrites) {
            const auto index = fact.binding;
            if (index >= dispatch.bindings.size() || !Writes(dispatch.bindings[index].access))
                throw std::invalid_argument("Compute work complete-write facts must name writable bindings");
            const auto &binding = dispatch.bindings[index].range;
            validateRange({binding.slot, fact.offset, fact.byteSize});
            if (fact.offset < binding.offset || fact.offset - binding.offset > binding.byteSize ||
                fact.byteSize > binding.byteSize - (fact.offset - binding.offset))
                throw std::out_of_range("Compute work complete write exceeds its binding range");
            if (dispatch.indirectArguments &&
                !intervals::Contains(initialized[binding.slot], fact.offset, fact.offset + fact.byteSize))
                throw std::invalid_argument("Indirect work cannot establish an unconditional complete-write range");
            intervals::Add(initialized[binding.slot], fact.offset, fact.offset + fact.byteSize);
        }
        for (const auto &binding : dispatch.bindings)
            if (Writes(binding.access))
                InvalidatePrefixes(prefixes, binding.range.slot);
        if (produced)
            prefixes.push_back(*produced);
    }
    for (const auto &port : m_ports)
        if (!port.input && !intervals::Contains(initialized[port.range.slot], port.range.offset,
                                                port.range.offset + port.range.byteSize))
            throw std::invalid_argument("Compute work output lacks a complete writer for its entire port range");
    const auto include = [&](const ComputeWorkRange &range) {
        if (std::none_of(m_requiredInputs.begin(), m_requiredInputs.end(), [&](const ComputeWorkRange &other) {
                return other.slot == range.slot && other.offset == range.offset && other.byteSize == range.byteSize;
            }))
            m_requiredInputs.push_back(range);
    };
    for (const auto &port : m_ports)
        if (port.input)
            include(port.range);
    for (const auto &dispatch : m_dispatches) {
        for (const auto &binding : dispatch.bindings)
            if (m_slots[binding.range.slot].external && Reads(binding.access))
                include(binding.range);
        if (dispatch.indirectArguments && m_slots[dispatch.indirectArguments->slot].external)
            include(*dispatch.indirectArguments);
    }
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkRecipe::Instantiate(std::vector<ComputeWorkInput> inputs,
                               const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    return Bind(std::move(inputs), {}, externalInputs);
}

std::shared_ptr<ComputeWorkInstance> ComputeWorkRecipe::InstantiateIndexed(
    const std::vector<std::pair<uint32_t, std::shared_ptr<ComputeBuffer>>> &portInputs,
    const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    return BindIndexed(portInputs, {}, externalInputs);
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkRecipe::BindIndexed(const std::vector<std::pair<uint32_t, std::shared_ptr<ComputeBuffer>>> &portInputs,
                               const std::vector<std::shared_ptr<ComputeBuffer>> &retained,
                               const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    if (!m_host.IsAlive())
        throw std::runtime_error("Compute work device is retired");
    std::vector<std::shared_ptr<ComputeBuffer>> buffers;
    buffers.reserve(m_slots.size());
    for (size_t index = 0; index < m_slots.size(); ++index)
        buffers.push_back(externalInputs.empty() ? m_slots[index].external : externalInputs[index]);
    std::vector<bool> provided(m_ports.size(), false);
    for (const auto &[portIndex, buffer] : portInputs) {
        if (portIndex >= m_ports.size())
            throw std::out_of_range("Compute work indexed input exceeds declared port count");
        const auto &port = m_ports[portIndex];
        if (provided[portIndex] || !buffer || !buffer->GetHost().SharesServicesWith(m_host) ||
            !buffer->GetBuffer().IsValid() || !m_slots[port.range.slot].Accepts(buffer->GetDesc()))
            throw std::invalid_argument(
                "Compute work indexed input must bind one matching real owner to a declared port");
        provided[portIndex] = true;
        auto &target = buffers[port.range.slot];
        if (target && target->GetBuffer() != buffer->GetBuffer())
            throw std::invalid_argument("Compute work ports sharing one slot cannot bind different allocations");
        target = buffer;
    }
    for (size_t index = 0; index < retained.size(); ++index)
        if (!buffers[index] && !retained[index]->GetAllocation()->IsReadProtected())
            buffers[index] = retained[index];
    std::vector<uint64_t> identities;
    identities.reserve(buffers.size());
    for (const auto &buffer : buffers)
        identities.push_back(buffer ? StorageIdentity(buffer->GetBuffer()) : 0);
    ValidateStorageAliases(identities);
    auto host = m_host;
    for (size_t index = 0; index < buffers.size(); ++index) {
        if (buffers[index])
            continue;
        const auto &slot = m_slots[index];
        buffers[index] = slot.graphWritable ? ComputeBuffer::TryCreateGraphBuffer(host, slot.allocation)
                                            : ComputeBuffer::TryCreatePrivate(host, slot.allocation);
        if (!buffers[index])
            return {};
    }
    return std::shared_ptr<ComputeWorkInstance>(new ComputeWorkInstance(shared_from_this(), std::move(buffers)));
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkRecipe::Bind(std::vector<ComputeWorkInput> inputs,
                        const std::vector<std::shared_ptr<ComputeBuffer>> &retained,
                        const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    if (!m_host.IsAlive())
        throw std::runtime_error("Compute work device is retired");
    std::vector<std::shared_ptr<ComputeBuffer>> buffers;
    buffers.reserve(m_slots.size());
    for (size_t index = 0; index < m_slots.size(); ++index)
        buffers.push_back(externalInputs.empty() ? m_slots[index].external : externalInputs[index]);
    std::vector<bool> provided(m_ports.size());
    for (const auto &input : inputs) {
        const auto found = m_portIndices.find(input.port);
        if (found == m_portIndices.end())
            throw std::invalid_argument("Compute work input does not name a declared port");
        const auto &port = m_ports[found->second];
        if (provided[found->second] || !input.buffer || !input.buffer->GetHost().SharesServicesWith(m_host) ||
            !input.buffer->GetBuffer().IsValid() || !m_slots[port.range.slot].Accepts(input.buffer->GetDesc()))
            throw std::invalid_argument(
                "Compute work input must bind one matching real owner to a declared input port");
        provided[found->second] = true;
        auto &target = buffers[port.range.slot];
        if (target && target->GetBuffer() != input.buffer->GetBuffer())
            throw std::invalid_argument("Compute work ports sharing one slot cannot bind different allocations");
        target = input.buffer;
    }
    for (size_t index = 0; index < retained.size(); ++index)
        if (!buffers[index] && !retained[index]->GetAllocation()->IsReadProtected())
            buffers[index] = retained[index];
    std::vector<uint64_t> identities;
    identities.reserve(buffers.size());
    for (const auto &buffer : buffers)
        identities.push_back(buffer ? StorageIdentity(buffer->GetBuffer()) : 0);
    ValidateStorageAliases(identities);
    auto host = m_host;
    for (size_t index = 0; index < buffers.size(); ++index) {
        if (buffers[index])
            continue;
        const auto &slot = m_slots[index];
        buffers[index] = slot.graphWritable ? ComputeBuffer::TryCreateGraphBuffer(host, slot.allocation)
                                            : ComputeBuffer::TryCreatePrivate(host, slot.allocation);
        if (!buffers[index])
            return {};
    }
    return std::shared_ptr<ComputeWorkInstance>(new ComputeWorkInstance(shared_from_this(), std::move(buffers)));
}

const ComputeKernel::PreparedDispatch &ComputeWorkInstance::GetDispatch(uint32_t index) const
{
    if (m_dispatches.empty())
        m_dispatches.resize(m_recipe->GetDispatches().size());
    auto &prepared = m_dispatches[index];
    if (prepared)
        return *prepared;
    const auto &dispatch = m_recipe->GetDispatches()[index];
    std::vector<std::shared_ptr<ComputeBuffer>> resources;
    std::vector<ComputeBufferAccess> accesses;
    for (const auto &binding : dispatch.bindings) {
        resources.push_back(m_buffers[binding.range.slot]);
        accesses.push_back(binding.access);
    }
    std::optional<ComputeIndirectArguments> arguments;
    if (dispatch.indirectArguments)
        arguments =
            ComputeIndirectArguments{m_buffers[dispatch.indirectArguments->slot], dispatch.indirectArguments->offset};
    std::array groups{dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ};
    if (!dispatch.textureDomain.empty()) {
        if (!m_graphReads)
            throw std::invalid_argument("A graph texture domain requires recording Work in a RenderGraph pass");
        const auto &extent = m_graphReads->textures.at(dispatch.textureDomain).extent;
        const auto &workgroup = dispatch.kernel->GetGraphWorkgroupSize();
        for (size_t axis = 0; axis < groups.size(); ++axis)
            groups[axis] = extent[axis] / workgroup[axis] + (extent[axis] % workgroup[axis] != 0);
    }
    return prepared.emplace(dispatch.kernel->PrepareDispatch(
        std::move(resources), std::move(accesses), dispatch.pushConstants, groups[0], groups[1], groups[2], {},
        std::move(arguments), m_graphReads, WorkBufferSlices(dispatch.bindings)));
}

ComputeWorkInstance::ComputeWorkInstance(std::shared_ptr<const ComputeWorkRecipe> recipe,
                                         std::vector<std::shared_ptr<ComputeBuffer>> buffers,
                                         std::shared_ptr<const ComputeGraphReads> graphReads)
    : m_recipe(std::move(recipe)), m_buffers(std::move(buffers)), m_graphReads(std::move(graphReads))
{
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkInstance::Rebind(std::vector<ComputeWorkInput> inputs,
                            const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    return m_recipe->Bind(std::move(inputs), m_buffers, externalInputs);
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkInstance::RebindIndexed(const std::vector<std::pair<uint32_t, std::shared_ptr<ComputeBuffer>>> &portInputs,
                                   const std::vector<std::shared_ptr<ComputeBuffer>> &externalInputs) const
{
    return m_recipe->BindIndexed(portInputs, m_buffers, externalInputs);
}

std::shared_ptr<ComputeWorkInstance>
ComputeWorkInstance::WithGraphReads(std::shared_ptr<const ComputeGraphReads> reads) const
{
    return std::shared_ptr<ComputeWorkInstance>(new ComputeWorkInstance(m_recipe, m_buffers, std::move(reads)));
}

std::shared_ptr<PreparedComputeBatch> ComputeWorkInstance::PrepareBatch(std::vector<ComputeBufferUpdate> updates,
                                                                        std::vector<ComputeBufferRead> reads) const
{
    std::vector<ComputeDispatchDesc> dispatches;
    AppendDispatches(dispatches);
    auto host = m_recipe->m_host;
    return PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads));
}

void ComputeWorkInstance::AppendDispatches(std::vector<ComputeDispatchDesc> &dispatches) const
{
    dispatches.reserve(dispatches.size() + m_recipe->GetDispatches().size());
    for (const auto &operation : m_recipe->GetDispatches()) {
        if (!operation.textureDomain.empty())
            throw std::invalid_argument("A graph texture domain requires recording Work in a RenderGraph pass");
        ComputeDispatchDesc dispatch;
        dispatch.kernel = operation.kernel;
        dispatch.pushConstants = operation.pushConstants;
        dispatch.groupCountX = operation.groupCountX;
        dispatch.groupCountY = operation.groupCountY;
        dispatch.groupCountZ = operation.groupCountZ;
        dispatch.bufferSlices = WorkBufferSlices(operation.bindings);
        dispatch.concurrentWithPrevious = operation.concurrentWithPrevious;
        dispatch.proof.emplace();
        dispatch.proof->writes = operation.completeWrites;
        dispatch.proof->prefix = operation.prefix;
        if (operation.indirectArguments)
            dispatch.indirectArguments = ComputeIndirectArguments{m_buffers[operation.indirectArguments->slot],
                                                                  operation.indirectArguments->offset};
        const size_t storageCount = operation.bindings.size() + operation.indirectArguments.has_value();
        dispatch.buffers.reserve(operation.bindings.size());
        dispatch.bufferAccesses.reserve(storageCount);
        dispatch.proof->reads.reserve(storageCount);
        for (uint32_t index = 0; index < operation.bindings.size(); ++index) {
            const auto &binding = operation.bindings[index];
            dispatch.buffers.push_back(m_buffers[binding.range.slot]);
            dispatch.bufferAccesses.push_back(binding.access);
            if (Reads(binding.access) && !ReadsPrefix(operation.prefix, index))
                dispatch.proof->reads.push_back({index, binding.range.offset, binding.range.byteSize});
        }
        dispatches.push_back(std::move(dispatch));
    }
}

std::vector<ComputeWorkRange> ComputeWorkRecipe::GetRequiredInputs() const
{
    return m_requiredInputs;
}

std::vector<ComputeWorkRange> ComputeWorkInstance::GetRequiredInputs() const
{
    return m_recipe->GetRequiredInputs();
}

} // namespace infernux::rhi
