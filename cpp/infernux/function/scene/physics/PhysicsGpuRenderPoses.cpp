#include "PhysicsGpuRenderPoses.h"
#include "PhysicsGpuRenderBindings.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace infernux
{
namespace
{
using namespace physics::gpu_render;

enum Port : uint8_t
{
    Parameters,
    Nodes,
    States,
    NodeModels,
    NodeModelsRead,
    Bindings,
    Models,
    Bounds,
    MotionParameters,
    MotionRows,
    MotionValues,
    BoxValues,
    MotionReadback,
    MotionFixedStatus,
    PortCount
};

struct PortLayout
{
    std::string_view name;
    uint64_t stride;
    std::array<std::string_view, 12> fields;
    uint32_t integerFields;
    bool vector;
};

constexpr PortLayout Ports[] = {
    {"pose_params", sizeof(PoseParams), {"counts", "stateRows"}, 3, false},
    {"pose_nodes",
     sizeof(PoseNode),
     {"bodyParent", "localScale", "parentRotation", "parentLocalToAncestor0", "parentLocalToAncestor1",
      "parentLocalToAncestor2", "parentLocalToAncestor3", "parentAncestorToLocal0", "parentAncestorToLocal1",
      "parentAncestorToLocal2", "parentAncestorToLocal3"},
     1,
     false},
    {"body_states", sizeof(Float4), {}, 0, true},
    {"pose_node_models", sizeof(Float4), {}, 0, true},
    {"pose_node_models_read", sizeof(Float4), {}, 0, true},
    {"pose_bindings",
     sizeof(PoseBinding),
     {"nodeIndex", "objectLocal0", "objectLocal1", "objectLocal2", "objectLocal3", "drawPivot", "boundsCenter",
      "boundsExtent"},
     1,
     false},
    {"pose_models", sizeof(Float4), {}, 0, true},
    {"pose_bounds", sizeof(Float4), {}, 0, true},
    {"motion_params", 48, {"source", "target", "output"}, 7, false},
    {"motion_rows", sizeof(uint32_t), {}, 0, false},
    {"motion_values", sizeof(float), {}, 0, false},
    {"box_values", sizeof(uint32_t), {}, 0, false},
    {"motion_readback", sizeof(Float4), {}, 0, true},
    {"motion_fixed_status", sizeof(uint32_t), {}, 0, false},
};

bool Writer(uint8_t port)
{
    return port == NodeModels || port == Models || port == Bounds || port == MotionValues || port == BoxValues ||
           port == MotionReadback;
}

void ValidateVector(const ShaderValueLayout &value, ShaderScalarKind scalar)
{
    if (value.byteSize != 16 || value.kind != ShaderValueKind::Vector || value.scalar != scalar || value.rows != 1 ||
        value.columns != 4)
        throw std::invalid_argument("GPU render-pose target differs from its shared vector record");
}

void ValidateLayout(uint8_t port, const ShaderResourceLayout &resource)
{
    const auto &expected = Ports[port];
    const bool uniform = port == Parameters || port == MotionParameters;
    if (resource.binding.type != (uniform ? rhi::BindingType::UniformBuffer : rhi::BindingType::StorageBuffer) ||
        (uniform ? resource.value.byteSize : resource.elementStride) != expected.stride ||
        (!uniform && resource.binding.readOnlyStorage == Writer(port)))
        throw std::invalid_argument("GPU render-pose target differs from its shared port layout");
    if (port == MotionRows || port == MotionValues || port == BoxValues || port == MotionFixedStatus) {
        const auto scalar = port == MotionValues ? ShaderScalarKind::Float32 : ShaderScalarKind::UInt32;
        if (resource.value.kind != ShaderValueKind::Scalar || resource.value.scalar != scalar)
            throw std::invalid_argument("GPU body motion export differs from its scalar buffer layout");
        return;
    }
    if (expected.vector) {
        ValidateVector(resource.value, ShaderScalarKind::Float32);
        return;
    }
    if (resource.value.kind != ShaderValueKind::Struct ||
        resource.value.fields.size() != expected.stride / sizeof(Float4))
        throw std::invalid_argument("GPU render-pose target differs from its shared structured record");
    for (size_t field = 0; field < resource.value.fields.size(); ++field) {
        const auto &value = resource.value.fields[field];
        if (value.name != expected.fields[field] || value.offset != field * sizeof(Float4))
            throw std::invalid_argument("GPU render-pose target has a different field name or offset");
        ValidateVector(value,
                       expected.integerFields & (1u << field) ? ShaderScalarKind::UInt32 : ShaderScalarKind::Float32);
    }
}

} // namespace

PhysicsGpuRenderPoses::PhysicsGpuRenderPoses(rhi::ComputeHost &host, const ShaderTargetCode &target) : m_host(host)
{
    const auto build = [&](const char *name, uint32_t required) {
        const auto code = std::find_if(target.entries.begin(), target.entries.end(),
                                       [&](const auto &entry) { return entry.name == name; });
        if (code == target.entries.end() || code->stage != rhi::ShaderStage::Compute ||
            code->workgroupSize != std::array<uint32_t, 3>{64, 1, 1} ||
            std::count_if(target.entries.begin(), target.entries.end(),
                          [&](const auto &entry) { return entry.name == name; }) != 1)
            throw std::invalid_argument("GPU render-pose target is missing its unique compute entry");
        Entry entry;
        uint32_t actual = 0;
        std::vector<rhi::ComputeBufferBinding> bindings;
        for (const auto &resource : target.resources) {
            const std::array<uint32_t, 2> key{resource.set, resource.binding.binding};
            if (std::find(code->bindings.begin(), code->bindings.end(), key) == code->bindings.end())
                continue;
            const auto port = std::find_if(std::begin(Ports), std::end(Ports),
                                           [&](const auto &value) { return value.name == resource.name; });
            if (port == std::end(Ports) || resource.set != 0)
                throw std::invalid_argument("GPU render-pose entry contains an unknown resource");
            const auto index = static_cast<uint8_t>(port - std::begin(Ports));
            if (actual & (1u << index))
                throw std::invalid_argument("GPU render-pose entry repeats a resource");
            ValidateLayout(index, resource);
            bindings.push_back({resource.binding.binding, resource.binding.type, resource.binding.readOnlyStorage});
            entry.ports.push_back(index);
            actual |= 1u << index;
        }
        if (actual != required || code->bindings.size() != entry.ports.size())
            throw std::invalid_argument("GPU render-pose entry has an unexpected resource set");
        const rhi::ShaderModuleDesc module{target.target == ShaderCodeTarget::SpirV ? rhi::ShaderSourceLanguage::SpirV
                                                                                    : rhi::ShaderSourceLanguage::Wgsl,
                                           code->code.data(), code->code.size()};
        entry.kernel = std::make_shared<rhi::ComputeKernel>(m_host, module, code->name, std::move(bindings), 0,
                                                            rhi::ComputeKernel::PipelineCreation::Immediate);
        return entry;
    };
    m_nodes = build("export_body_pose_nodes", (1u << Parameters) | (1u << Nodes) | (1u << States) | (1u << NodeModels));
    m_meshes = build("export_render_poses",
                     (1u << Parameters) | (1u << Bindings) | (1u << NodeModelsRead) | (1u << Models) | (1u << Bounds));
    m_motion = build("export_body_motion",
                     (1u << MotionParameters) | (1u << States) | (1u << MotionRows) | (1u << MotionValues));
    m_box =
        build("export_body_boxes", (1u << MotionParameters) | (1u << MotionRows) | (1u << States) | (1u << BoxValues));
    constexpr uint32_t motionPack =
        (1u << MotionParameters) | (1u << MotionRows) | (1u << States) | (1u << MotionReadback);
    m_motionReadback = build("pack_body_motion_readback", motionPack);
    m_fixedMotionReadback = build("pack_fixed_motion_readback", motionPack | (1u << MotionFixedStatus));
}

void PhysicsGpuRenderPoses::InputCache::Set(const void *data, size_t byteSize)
{
    if (bytes.size() == byteSize && std::memcmp(bytes.data(), data, byteSize) == 0)
        return;
    bytes.resize(byteSize);
    std::memcpy(bytes.data(), data, byteSize);
    buffer.reset();
}

void PhysicsGpuRenderPoses::PrepareLayout(const std::vector<std::shared_ptr<const PhysicsGpuRenderPoseInputs>> &inputs,
                                          uint32_t bodyCount) const
{
    if (m_layout.bodyCount == bodyCount && m_layout.inputs.size() == inputs.size() &&
        std::equal(inputs.begin(), inputs.end(), m_layout.inputs.begin(),
                   [](const auto &input, const auto &cached) { return input == cached.lock(); }))
        return;

    Layout layout;
    layout.bodyCount = bodyCount;
    layout.inputs.reserve(inputs.size());
    for (const auto &input : inputs) {
        if (input->nodes.size() > UINT32_MAX / 8 - layout.nodeCount ||
            input->bindings.size() > UINT32_MAX / 4 - layout.bindingCount)
            throw std::length_error("GPU render-pose inputs exceed their node or mesh device index range");
        layout.nodeCount += static_cast<uint32_t>(input->nodes.size());
        layout.bindingCount += static_cast<uint32_t>(input->bindings.size());
        layout.inputs.emplace_back(input);
    }
    if (!layout.nodeCount)
        throw std::invalid_argument("GPU render-pose bindings require nodes");
    const auto &caps = m_host.device.GetCapabilities();
    const auto checkedBytes = [&](uint64_t count, uint64_t stride) {
        if (count > std::numeric_limits<size_t>::max() / stride ||
            count > std::numeric_limits<uint64_t>::max() / stride)
            throw std::invalid_argument("GPU render-pose storage exceeds the host/device byte range");
        const auto bytes = count * stride;
        if (caps.portable.maxStorageBufferBinding && bytes > caps.portable.maxStorageBufferBinding)
            throw std::invalid_argument("GPU render-pose storage exceeds the device binding range");
        return static_cast<size_t>(bytes);
    };
    const auto nodeInputBytes = checkedBytes(layout.nodeCount, sizeof(PoseNode));
    const auto bindingInputBytes = checkedBytes(layout.bindingCount, sizeof(PoseBinding));
    (void)checkedBytes(layout.nodeCount, 8 * sizeof(Float4));
    (void)checkedBytes(layout.bindingCount, 4 * sizeof(Float4));
    (void)checkedBytes(layout.bindingCount, 2 * sizeof(Float4));

    std::vector<PoseNode> batchNodes;
    std::vector<PoseBinding> batchBindings;
    if (inputs.size() != 1) {
        batchNodes.reserve(layout.nodeCount);
        batchBindings.reserve(layout.bindingCount);
        for (const auto &input : inputs) {
            const auto firstNode = static_cast<uint32_t>(batchNodes.size());
            for (auto node : input->nodes) {
                if (node.bodyParent.y != PoseNoParent) {
                    if (node.bodyParent.y >= input->nodes.size())
                        throw std::invalid_argument("GPU render-pose node addresses an absent parent");
                    node.bodyParent.y += firstNode;
                }
                batchNodes.push_back(node);
            }
            for (auto binding : input->bindings) {
                if (binding.nodeIndex.x >= input->nodes.size())
                    throw std::invalid_argument("GPU render-pose binding addresses an absent node");
                binding.nodeIndex.x += firstNode;
                batchBindings.push_back(binding);
            }
        }
    }
    const auto &nodes = inputs.size() == 1 ? inputs.front()->nodes : batchNodes;
    const auto &bindings = inputs.size() == 1 ? inputs.front()->bindings : batchBindings;

    // Every node has at most one physical parent. Stable breadth-first Kahn
    // ordering visits each edge once and makes each level a contiguous range.
    std::vector<uint32_t> children(nodes.size(), PoseNoParent), next(nodes.size(), PoseNoParent), order;
    order.reserve(nodes.size());
    for (const auto &node : nodes)
        if (node.bodyParent.x >= bodyCount || (node.bodyParent.y != PoseNoParent && node.bodyParent.y >= nodes.size()))
            throw std::invalid_argument("GPU render-pose node addresses an absent body or parent");
    for (uint32_t index = 0; index < nodes.size(); ++index)
        if (nodes[index].bodyParent.y == PoseNoParent)
            order.push_back(index);
    for (size_t index = nodes.size(); index-- > 0;) {
        const auto parent = nodes[index].bodyParent.y;
        if (parent != PoseNoParent) {
            next[index] = children[parent];
            children[parent] = static_cast<uint32_t>(index);
        }
    }
    uint32_t maxLevelCount = 0;
    for (size_t first = 0; first < order.size();) {
        const auto end = order.size();
        const auto count = static_cast<uint32_t>(end - first);
        layout.levels.push_back({static_cast<uint32_t>(first), count});
        maxLevelCount = std::max(maxLevelCount, count);
        for (size_t index = first; index < end; ++index)
            for (auto child = children[order[index]]; child != PoseNoParent; child = next[child])
                order.push_back(child);
        first = end;
    }
    if (order.size() != nodes.size())
        throw std::invalid_argument("GPU render-pose parent graph contains a cycle");
    const auto groups = [](uint32_t count) { return count / 64 + static_cast<uint32_t>(count % 64 != 0); };
    if (groups(maxLevelCount) > caps.limits.maxComputeWorkgroupCount[0] ||
        groups(static_cast<uint32_t>(bindings.size())) > caps.limits.maxComputeWorkgroupCount[0])
        throw std::invalid_argument("GPU render-pose dispatch exceeds the device workgroup range");
    for (const auto &binding : bindings)
        if (binding.nodeIndex.x >= nodes.size())
            throw std::invalid_argument("GPU render-pose binding addresses an absent node");

    std::vector<uint32_t> remap(nodes.size());
    for (uint32_t row = 0; row < order.size(); ++row)
        remap[order[row]] = row;
    std::vector<PoseNode> orderedNodes;
    orderedNodes.reserve(nodes.size());
    for (const auto old : order) {
        auto node = nodes[old];
        if (node.bodyParent.y != PoseNoParent)
            node.bodyParent.y = remap[node.bodyParent.y];
        orderedNodes.push_back(node);
    }
    auto orderedBindings = bindings;
    for (auto &binding : orderedBindings)
        binding.nodeIndex.x = remap[binding.nodeIndex.x];
    // A failed allocation must leave the layout ineligible for reuse.
    m_layout.inputs.clear();
    m_nodeInputs.Set(orderedNodes.data(), nodeInputBytes);
    m_bindingInputs.Set(orderedBindings.data(), bindingInputBytes);
    m_layout = std::move(layout);
}

PhysicsGpuRenderPoseBatch
PhysicsGpuRenderPoses::Prepare(const PhysicsGpuPoseSource &source,
                               const std::vector<std::shared_ptr<const PhysicsGpuRenderPoseInputs>> &inputs) const
{
    if (inputs.empty())
        return {};
    const auto &states = source.states;
    if (!states || !m_host.SharesServicesWith(states->GetHost()) || states->GetByteSize() % sizeof(Float4))
        throw std::invalid_argument("GPU render poses require body states on their compute device");
    constexpr auto bodyStride = PhysicsGpuPoseSource::RowBytes;
    const auto rows = states->GetByteSize() / bodyStride;
    if (source.firstRow > rows || source.bodyCount > rows - source.firstRow ||
        source.firstRow + source.bodyCount > UINT32_MAX / (bodyStride / sizeof(Float4)))
        throw std::invalid_argument("GPU render poses address outside the completed body state extent");
    const auto bindingLimit = m_host.device.GetCapabilities().portable.maxStorageBufferBinding;
    if (states->GetByteSize() > std::numeric_limits<size_t>::max() ||
        (bindingLimit && states->GetByteSize() > bindingLimit))
        throw std::invalid_argument("GPU render-pose storage exceeds the device binding range");
    PrepareLayout(inputs, source.bodyCount);
    const auto nodeCount = m_layout.nodeCount;
    const auto count = m_layout.bindingCount;
    const auto &levels = m_layout.levels;
    const uint64_t stateOffset = source.firstRow * bodyStride;
    const uint64_t stateBytes = uint64_t{source.bodyCount} * bodyStride;
    const UInt4 stateRows{static_cast<uint32_t>(source.firstRow), 0, 0, 0};

    rhi::ComputeHost host = m_host;
    std::array<std::shared_ptr<rhi::ComputeBuffer>, PortCount> buffers;
    std::vector<rhi::ComputeBufferUpdate> uploads;
    const auto bindInput = [&](Port port, InputCache &cache) {
        if (!cache.buffer || !cache.buffer->HasInitializedRange(0, cache.bytes.size())) {
            cache.buffer = std::make_shared<rhi::ComputeBuffer>(
                host, rhi::ComputeBufferDesc{cache.bytes.size() / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1});
            uploads.push_back({cache.buffer, 0, cache.bytes});
        }
        buffers[port] = cache.buffer;
    };
    const auto groups = [](uint32_t count) { return count / 64 + static_cast<uint32_t>(count % 64 != 0); };
    bindInput(Nodes, m_nodeInputs);
    bindInput(Bindings, m_bindingInputs);
    buffers[States] = states;
    // Sub-allocate disjoint output slices inside one persistent models/bounds
    // buffer pair so VkBuffer handles stay invariant across pipelined steps.
    const uint64_t maxRingRecords =
        bindingLimit ? bindingLimit / sizeof(Float4) : std::numeric_limits<uint64_t>::max() / sizeof(Float4);
    const uint64_t paddedSlotCount = (uint64_t(count) + 3ull) & ~3ull;
    const bool canUseSharedRing =
        paddedSlotCount <= UINT32_MAX / (kOutputRingSlots * 4u) &&
        paddedSlotCount * 4u * kOutputRingSlots <= maxRingRecords;
    OutputSlot *selectedSlot = nullptr;
    size_t selectedSlotIndex = 0;
    std::shared_ptr<const void> sliceLease;
    if (canUseSharedRing) {
        for (size_t probe = 0; probe < m_outputSlots.size(); ++probe) {
            const size_t idx = (m_nextOutputSlot + probe) % m_outputSlots.size();
            if (m_outputSlots[idx].sliceLease.expired()) {
                selectedSlot = &m_outputSlots[idx];
                selectedSlotIndex = idx;
                m_nextOutputSlot = (idx + 1) % m_outputSlots.size();
                sliceLease = std::make_shared<const uint8_t>(0);
                selectedSlot->sliceLease = sliceLease;
                break;
            }
        }
    }
    const auto outputBuffer = [&](std::shared_ptr<rhi::ComputeBuffer> *cache, uint64_t records, bool disjointRing) {
        if (!cache || !*cache || (*cache)->GetByteSize() != records * sizeof(Float4)) {
            auto fresh = std::make_shared<rhi::ComputeBuffer>(
                host, rhi::ComputeBufferDesc{records, rhi::ComputeScalarType::Float32, 4});
            if (disjointRing)
                fresh->EnableDisjointRingStorageReuse();
            else
                fresh->EnableOverwriteStorageReuse();
            if (!cache)
                return fresh;
            *cache = std::move(fresh);
        }
        return *cache;
    };
    const uint32_t slotFirstOutput =
        selectedSlot ? static_cast<uint32_t>(selectedSlotIndex * paddedSlotCount) : 0u;
    const uint64_t slotCapacity = selectedSlot ? paddedSlotCount : uint64_t(count);
    const uint64_t ringFactor = selectedSlot ? kOutputRingSlots : 1u;
    buffers[NodeModels] =
        outputBuffer(selectedSlot ? &selectedSlot->nodeModels : nullptr, uint64_t(nodeCount) * 8, false);
    buffers[NodeModelsRead] = buffers[NodeModels];
    buffers[Models] = outputBuffer(selectedSlot ? &m_models : nullptr, slotCapacity * 4 * ringFactor, selectedSlot != nullptr);
    buffers[Bounds] = outputBuffer(selectedSlot ? &m_bounds : nullptr, slotCapacity * 2 * ringFactor, selectedSlot != nullptr);

    const auto dispatch = [&](const Entry &entry, uint32_t workCount, uint32_t first, bool nodeLevel) {
        rhi::ComputeDispatchDesc result;
        result.kernel = entry.kernel;
        result.groupCountX = groups(workCount);
        rhi::ComputeDispatchProof proof;
        for (const auto port : entry.ports) {
            const auto binding = static_cast<uint32_t>(result.buffers.size());
            result.buffers.push_back(buffers[port]);
            if (nodeLevel && port == NodeModels) {
                result.bufferAccesses.push_back(rhi::ComputeBufferAccess::ReadWrite);
                const uint64_t prefix = uint64_t(first) * 8 * sizeof(Float4);
                if (prefix)
                    proof.reads.push_back({binding, 0, prefix});
                proof.writes.push_back({binding, prefix, uint64_t(workCount) * 8 * sizeof(Float4)});
            } else if (port == States) {
                result.bufferAccesses.push_back(rhi::ComputeBufferAccess::Read);
                proof.reads.push_back({binding, stateOffset, stateBytes});
            } else if (!nodeLevel && (port == Models || port == Bounds)) {
                result.bufferAccesses.push_back(rhi::ComputeBufferAccess::Write);
                const uint64_t vectorsPerMesh = port == Models ? 4u : 2u;
                proof.writes.push_back({binding, uint64_t(slotFirstOutput) * vectorsPerMesh * sizeof(Float4),
                                        uint64_t(count) * vectorsPerMesh * sizeof(Float4)});
            } else {
                result.bufferAccesses.push_back(Writer(port) ? rhi::ComputeBufferAccess::Write
                                                             : rhi::ComputeBufferAccess::Read);
                auto &ranges = Writer(port) ? proof.writes : proof.reads;
                ranges.push_back({binding, 0, buffers[port]->GetByteSize()});
            }
        }
        result.proof = std::move(proof);
        return result;
    };
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    dispatches.reserve(levels.size() + 1);
    m_levelParameters.resize(levels.size());
    for (size_t level = 0; level < levels.size(); ++level) {
        const auto [first, levelCount] = levels[level];
        const PoseParams parameters{{nodeCount, count, first, levelCount}, stateRows};
        m_levelParameters[level].Set(&parameters, sizeof(parameters));
        bindInput(Parameters, m_levelParameters[level]);
        dispatches.push_back(dispatch(m_nodes, levelCount, first, true));
    }
    const PoseParams parameters{{nodeCount, count, 0, 0}, {0, slotFirstOutput, 0, 0}};
    InputCache &meshParamsCache = selectedSlot ? selectedSlot->meshParameters : m_parameters;
    meshParamsCache.Set(&parameters, sizeof(parameters));
    bindInput(Parameters, meshParamsCache);
    dispatches.push_back(dispatch(m_meshes, count, 0, false));
    auto output = std::make_shared<PhysicsGpuRenderPoseOutput>(
        PhysicsGpuRenderPoseOutput{buffers[Models], buffers[Bounds], slotFirstOutput, std::move(sliceLease)});
    return {std::move(uploads), std::move(dispatches), std::move(output)};
}

std::shared_ptr<rhi::PreparedComputeBatch>
PhysicsGpuRenderPoses::PrepareMotion(const PhysicsGpuMotionExport &input,
                                     const std::vector<PhysicsDeviceQueryOutput> &outputs,
                                     const std::vector<size_t> &scatter) const
{
    if (outputs.empty() || input.bodies.empty())
        return {};
    const bool mapped = !scatter.empty();
    const bool needsAuthor = std::any_of(outputs.begin(), outputs.end(), [](const auto &output) {
        return output.field == PhysicsDeviceQueryField::MotionInverseMass ||
               output.field == PhysicsDeviceQueryField::MotionInverseInertia;
    });
    const uint32_t requestStride = needsAuthor ? 12 : (mapped ? 2 : 1);
    if (input.bodies.size() > UINT32_MAX / requestStride)
        throw std::length_error("GPU motion export exceeds its device index range");

    std::vector<uint32_t> packed(input.bodies.size() * requestStride);
    const auto word = [](float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(value));
        return bits;
    };
    for (size_t index = 0; index < input.bodies.size(); ++index) {
        const auto &entry = input.bodies[index];
        auto *row = packed.data() + index * requestStride;
        row[0] = entry.pose.row;
        if (needsAuthor) {
            row[2] = entry.frozenTranslation;
            row[3] = word(entry.inverseMass);
            for (glm::length_t axis = 0; axis < 3; ++axis)
                row[4 + axis] = word(entry.inverseInertia[axis]);
            row[7] = entry.frozenRotation;
            row[8] = word(entry.inertiaFrame.x);
            row[9] = word(entry.inertiaFrame.y);
            row[10] = word(entry.inertiaFrame.z);
            row[11] = word(entry.inertiaFrame.w);
        }
    }

    return PrepareFields(m_motion, input.poses, std::move(packed), requestStride, outputs, scatter);
}

std::shared_ptr<rhi::PreparedComputeBatch>
PhysicsGpuRenderPoses::PrepareBoxes(const PhysicsGpuBoxExport &input,
                                    const std::vector<PhysicsDeviceQueryOutput> &outputs,
                                    const std::vector<size_t> &scatter) const
{
    if (outputs.empty())
        return {};
    constexpr uint32_t stride = 16;
    if (input.boxes.size() > UINT32_MAX / stride)
        throw std::length_error("GPU box export exceeds its device index range");
    std::vector<uint32_t> packed(input.boxes.size() * stride);
    for (size_t index = 0; index < input.boxes.size(); ++index) {
        const auto &entry = input.boxes[index];
        const auto &box = entry.author;
        auto *row = packed.data() + index * stride;
        row[0] = entry.bodyRow;
        row[2] = entry.bodyIndex;
        const float values[]{
            box.centerOfMassOffset.x, box.centerOfMassOffset.y, box.centerOfMassOffset.z, box.friction,
            box.localRotation.x,      box.localRotation.y,      box.localRotation.z,      box.localRotation.w,
            box.halfExtents.x,        box.halfExtents.y,        box.halfExtents.z,        box.bounciness};
        std::memcpy(row + 4, values, sizeof(values));
    }
    return PrepareFields(m_box, input.poses, std::move(packed), stride, outputs, scatter);
}

void PhysicsGpuRenderPoses::AppendMotionReadback(const PhysicsGpuPoseSource &source, const std::vector<uint32_t> &rows,
                                                 uint32_t mask, uint32_t lanes,
                                                 std::vector<rhi::ComputeBufferUpdate> &updates,
                                                 std::vector<rhi::ComputeDispatchDesc> &dispatches,
                                                 std::vector<rhi::ComputeBufferRead> &reads,
                                                 const std::shared_ptr<rhi::ComputeBuffer> &fixedStatus) const
{
    auto host = m_host;
    const uint64_t laneCount = uint64_t{lanes} * rows.size();
    const uint64_t workgroups = (rows.size() + 63) / 64;
    if (laneCount > UINT32_MAX || workgroups > host.device.GetCapabilities().limits.maxComputeWorkgroupCount[0])
        throw std::length_error("GPU body motion readback exceeds its dispatch layout");
    const uint64_t storageLanes = laneCount + bool(fixedStatus);
    const uint64_t storageBytes = storageLanes * sizeof(Float4);
    const auto reserve = [&](rhi::ComputeBufferDesc desc) {
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, desc);
        if (!buffer)
            throw std::runtime_error("GPU body motion readback exceeded its managed device budget");
        return buffer;
    };
    const auto upload = [&](const auto &buffer, const void *data, size_t size) {
        auto &update = updates.emplace_back(rhi::ComputeBufferUpdate{buffer, 0, std::vector<uint8_t>(size)});
        std::memcpy(update.data.data(), data, size);
    };
    const auto rowsBytes = rows.size() * sizeof(uint32_t);
    auto &rowCache = m_motionReadbackRows;
    if (!rowCache.buffer || rowCache.bytes.size() != rowsBytes ||
        std::memcmp(rowCache.bytes.data(), rows.data(), rowsBytes) != 0 ||
        !rowCache.buffer->HasInitializedRange(0, rowsBytes)) {
        rowCache.buffer = reserve({rows.size(), rhi::ComputeScalarType::UInt32, 1});
        upload(rowCache.buffer, rows.data(), rowsBytes);
        rowCache.bytes = updates.back().data;
    }
    const std::array<uint32_t, 12> parameters{static_cast<uint32_t>(source.firstRow),
                                              0,
                                              0,
                                              0,
                                              0,
                                              static_cast<uint32_t>(rows.size()),
                                              0,
                                              0,
                                              lanes,
                                              0,
                                              mask,
                                              0};
    const auto uniform = reserve({parameters.size(), rhi::ComputeScalarType::UInt32, 1});
    upload(uniform, parameters.data(), sizeof(parameters));
    if (!m_packedMotion || m_packedMotion->GetByteSize() < storageBytes)
        m_packedMotion =
            reserve({storageLanes, rhi::ComputeScalarType::Float32, 4, rhi::BufferUsageFlags::TransferSource});

    const auto &entry = fixedStatus ? m_fixedMotionReadback : m_motionReadback;
    rhi::ComputeDispatchDesc dispatch;
    dispatch.kernel = entry.kernel;
    dispatch.groupCountX = static_cast<uint32_t>(workgroups);
    auto &proof = dispatch.proof.emplace();
    for (const auto port : entry.ports) {
        const auto slot = static_cast<uint32_t>(dispatch.buffers.size());
        const bool writing = port == MotionReadback;
        const auto &buffer = port == MotionParameters    ? uniform
                             : port == MotionRows        ? rowCache.buffer
                             : port == States            ? source.states
                             : port == MotionFixedStatus ? fixedStatus
                                                         : m_packedMotion;
        dispatch.buffers.push_back(buffer);
        dispatch.bufferAccesses.push_back(writing ? rhi::ComputeBufferAccess::Write : rhi::ComputeBufferAccess::Read);
        if (writing)
            proof.writes.push_back({slot, 0, storageBytes});
        else if (port == States)
            proof.reads.push_back({slot, source.firstRow * PhysicsGpuPoseSource::RowBytes,
                                   uint64_t{source.bodyCount} * PhysicsGpuPoseSource::RowBytes});
        else
            proof.reads.push_back({slot, 0, buffer->GetByteSize()});
    }
    dispatches.push_back(std::move(dispatch));
    reads.push_back({m_packedMotion, 0, laneCount * sizeof(Float4) + (fixedStatus ? 2 * sizeof(uint32_t) : 0)});
}

std::shared_ptr<rhi::PreparedComputeBatch> PhysicsGpuRenderPoses::PrepareFields(
    const Entry &entry, const PhysicsGpuPoseSource &source, std::vector<uint32_t> packed, uint32_t requestStride,
    const std::vector<PhysicsDeviceQueryOutput> &outputs, const std::vector<size_t> &scatter) const
{
    const auto &states = source.states;
    constexpr auto rowBytes = PhysicsGpuPoseSource::RowBytes;
    const bool mapped = !scatter.empty();
    const auto total = static_cast<uint32_t>(packed.size() / requestStride);
    if (!states || !states->IsFrozen() || !m_host.SharesServicesWith(states->GetHost()) ||
        (source.firstRow + source.bodyCount) > UINT32_MAX / PhysicsGpuPoseSource::RowWords ||
        (source.firstRow + source.bodyCount) > states->GetByteSize() / rowBytes || (mapped && scatter.size() != total))
        throw std::invalid_argument("GPU state export requires frozen body rows from its compute owner");
    for (uint32_t index = 0; index < total; ++index) {
        auto *row = packed.data() + index * requestStride;
        if (row[0] >= source.bodyCount ||
            (mapped && (scatter[index] > UINT32_MAX || (index != 0 && scatter[index] <= scatter[index - 1]))))
            throw std::invalid_argument("GPU state export has an invalid source or scatter row");
        if (mapped)
            row[1] = static_cast<uint32_t>(scatter[index]);
    }

    const bool boxes = &entry == &m_box;
    auto host = m_host;
    std::vector<rhi::ComputeBufferUpdate> updates;
    const auto upload = [&](const auto &values) {
        const auto count = values.size();
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, {count, rhi::ComputeScalarType::UInt32, 1});
        if (!buffer)
            throw std::runtime_error("GPU state export exceeded its managed device budget");
        std::vector<uint8_t> bytes(count * sizeof(uint32_t));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        updates.push_back({buffer, 0, std::move(bytes)});
        return buffer;
    };
    std::shared_ptr<rhi::ComputeBuffer> rows;
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    for (const auto &output : outputs) {
        const auto field = static_cast<uint32_t>(output.field);
        const auto &buffer = output.buffer;
        const auto first = output.recordFirst;
        const auto count = output.recordCount == UINT32_MAX ? total - std::min(first, total) : output.recordCount;
        if (field >= PhysicsDeviceQueryWidths.size() ||
            boxes != (output.field >= PhysicsDeviceQueryField::ShapeBodyIndex) || !buffer || buffer->IsFrozen() ||
            !host.SharesServicesWith(buffer->GetHost()) || buffer->GetAllocation() == states->GetAllocation() ||
            first > total || count > total - first || output.byteOffset % sizeof(float) != 0)
            throw std::invalid_argument("GPU state export has an invalid field, selection or destination");
        const auto width = PhysicsDeviceQueryWidths[field];
        const auto end = std::min(output.byteEnd, buffer->GetByteSize());
        const auto byteOffset = output.byteOffset;
        const uint64_t slots = mapped && count != 0 ? scatter[first + count - 1] + 1 : count;
        const auto scalar = output.field == PhysicsDeviceQueryField::ShapeBodyIndex ? rhi::ComputeScalarType::Int32
                                                                                    : rhi::ComputeScalarType::Float32;
        if (buffer->GetDesc().scalarType != scalar || buffer->GetDesc().lanes != (width == 9 ? 1u : width) ||
            byteOffset > end || slots * width * sizeof(float) > end - byteOffset ||
            byteOffset / sizeof(float) > UINT32_MAX || slots * width > UINT32_MAX - byteOffset / sizeof(float))
            throw std::invalid_argument("GPU state export destination type or prefix capacity is invalid");
        if (count == 0)
            continue;
        if (!rows)
            rows = upload(packed);
        const std::array<uint32_t, 12> parameters{static_cast<uint32_t>(source.firstRow),
                                                  requestStride,
                                                  0,
                                                  0,
                                                  first,
                                                  count,
                                                  static_cast<uint32_t>(byteOffset / sizeof(float)),
                                                  field,
                                                  width,
                                                  static_cast<uint32_t>(mapped),
                                                  0,
                                                  0};
        const auto uniform = upload(parameters);
        const std::array<std::shared_ptr<rhi::ComputeBuffer>, 4> inputs{uniform, rows, states, buffer};
        rhi::ComputeDispatchDesc dispatch;
        dispatch.kernel = entry.kernel;
        dispatch.groupCountX = (count - 1) / 64 + 1;
        if (dispatch.groupCountX > host.device.GetCapabilities().limits.maxComputeWorkgroupCount[0])
            throw std::length_error("GPU state export exceeds the device dispatch range");
        auto &proof = dispatch.proof.emplace();
        for (auto port : entry.ports) {
            const auto slot = static_cast<uint32_t>(dispatch.buffers.size());
            const auto inputIndex = port == MotionParameters ? 0 : port == MotionRows ? 1 : port == States ? 2 : 3;
            dispatch.buffers.push_back(inputs[inputIndex]);
            const bool writing = port == MotionValues || port == BoxValues;
            dispatch.bufferAccesses.push_back(writing ? rhi::ComputeBufferAccess::Write
                                                      : rhi::ComputeBufferAccess::Read);
            if (writing) {
                const auto stride = width * sizeof(float);
                for (uint32_t row = 0; row < count; ++row) {
                    const auto offset = byteOffset + (mapped ? scatter[first + row] : row) * stride;
                    if (proof.writes.empty() || proof.writes.back().offset + proof.writes.back().byteSize != offset)
                        proof.writes.push_back({slot, offset, stride});
                    else
                        proof.writes.back().byteSize += stride;
                }
            } else if (port == States) {
                proof.reads.push_back({slot, source.firstRow * rowBytes, uint64_t(source.bodyCount) * rowBytes});
            } else {
                proof.reads.push_back({slot, 0, inputs[inputIndex]->GetByteSize()});
            }
        }
        dispatches.push_back(std::move(dispatch));
    }
    return dispatches.empty() ? nullptr : rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches));
}

} // namespace infernux
