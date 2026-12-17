#include "SceneMeshVisibility.h"
#include "rhi/RhiComputePipelinePublication.h"

#include <function/resources/InxMaterial/InxMaterial.h>

#include "Frustum.h"
#include "MeshVertexLayout.h"
#include "RenderInstanceHistory.h"
#include "RenderPoseBuffer.h"
#include "rhi/RhiBuffer.h"
#include "shader/DeviceShaderProgram.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace infernux
{

using namespace visibility;
namespace
{
constexpr uint32_t TileSize = 64;
constexpr uint32_t PosePipeline = 3;
constexpr auto InstancePipeline = static_cast<size_t>(SceneVisibilityStage::InitializeInstances);
constexpr std::array<std::string_view, 5> EntryNames{"classify_tiles", "prepare_draws", "scatter_visible_sources",
                                                     "classify_pose_tiles", "initialize_instances"};
using BufferOwner = std::unique_ptr<rhi::BufferResource>;

constexpr std::array<std::string_view, BufferCount> BufferNames{"view",
                                                                "candidates",
                                                                "batches",
                                                                "tiles",
                                                                "candidate_ranks",
                                                                "tile_visibility",
                                                                "visible_sources",
                                                                "draw_arguments",
                                                                "pose_range",
                                                                "pose_bounds",
                                                                "instance_seeds",
                                                                "instance_models",
                                                                "instance_skins",
                                                                "instance_aux"};

constexpr uint32_t kPoseOffsetsEnabledBit = 0x80000000u;
constexpr uint32_t kPoseValidHistoryBit = 0x80000000u;

struct alignas(16) VisibilityView
{
    std::array<glm::vec4, 6> planes;
    uint32_t layerMask;
    uint32_t planeMask;
    uint32_t tileCount;
    uint32_t batchCount;
    uint32_t tileGroupsX;
    uint32_t batchGroupsX;
    uint32_t hasDeviceBounds = 0;
    uint32_t instanceCount = 0;
    uint32_t instanceGroupsX = 0;
    uint32_t poseFirstModel = 0;
    uint32_t posePreviousFirstModel = 0;
    uint32_t poseFirstBounds = 0;
};
static_assert(sizeof(VisibilityView) == 144);

void ApplyPoseOffsets(VisibilityView &view, const SceneVisibilityPoseOffsets &offsets) noexcept
{
    if (offsets.enabled) {
        view.poseFirstModel = offsets.firstModel;
        view.posePreviousFirstModel =
            (offsets.previousFirstModel & 0x7fffffffu) | (offsets.validHistory ? kPoseValidHistoryBit : 0u);
        view.poseFirstBounds = (offsets.firstBounds & 0x7fffffffu) | kPoseOffsetsEnabledBit;
    } else {
        view.poseFirstModel = 0;
        view.posePreviousFirstModel = 0;
        view.poseFirstBounds = 0;
    }
}

struct BatchRecord
{
    uint32_t firstTile;
    uint32_t tileCount;
    uint32_t firstVisible;
    uint32_t indexCount;
    uint32_t firstIndex;
    int32_t baseVertex;
};
static_assert(sizeof(BatchRecord) == 24);

using TileRecord = std::array<uint32_t, 2>;
static_assert(sizeof(TileRecord) == 8);

struct PoseTileRange
{
    uint32_t firstTile;
    uint32_t tileCount;
    std::shared_ptr<rhi::ComputeBuffer> bounds;
};

uint32_t CeilDivide(uint32_t value, uint32_t divisor)
{
    return value / divisor + uint32_t(value % divisor != 0);
}

std::array<uint32_t, 2> DispatchGrid(uint32_t groups, const rhi::DeviceCaps &caps)
{
    const auto x = std::min(groups, caps.limits.maxComputeWorkgroupCount[0]);
    if (!x || CeilDivide(groups, x) > caps.limits.maxComputeWorkgroupCount[1])
        throw std::length_error("Scene mesh visibility exceeds the device dispatch limit");
    return {x, CeilDivide(groups, x)};
}

struct Pipeline
{
    Pipeline(rhi::Device &owner, const ShaderTargetCode &code, std::string_view name)
    {
        const auto it = std::find_if(code.entries.begin(), code.entries.end(),
                                     [name](const auto &entry) { return entry.name == name; });
        if (it == code.entries.end() || it->stage != rhi::ShaderStage::Compute ||
            it->workgroupSize != std::array<uint32_t, 3>{TileSize, 1, 1})
            throw std::invalid_argument("Missing or invalid scene mesh visibility entry: " + std::string(name));
        shader = std::make_unique<DeviceShaderProgram>(owner, code,
                                                       std::vector<uint32_t>{uint32_t(it - code.entries.begin())});
        for (const auto &resource : shader->GetResources()) {
            const auto slot = resource.binding.binding;
            if (resource.set != 0 || slot >= BufferNames.size() || resource.name != BufferNames[slot] ||
                resource.binding.type !=
                    (slot == View ? rhi::BindingType::UniformBuffer : rhi::BindingType::StorageBuffer) ||
                (slot == View && resource.value.byteSize != sizeof(VisibilityView)))
                throw std::invalid_argument("Unexpected resource in scene mesh visibility entry: " + resource.name);
        }
        rhi::ComputePipelineDesc desc;
        shader->Apply(desc);
        publication.emplace(owner, desc);
    }

    std::unique_ptr<DeviceShaderProgram> shader;
    std::optional<rhi::ComputePipelinePublication> publication;
};
} // namespace

bool IsSceneMeshVisibilityMaterial(const InxMaterial &material) noexcept
{
    const auto &state = material.GetRenderState();
    return state.depthTestEnable && state.depthWriteEnable && !state.blendEnable && !state.stencilTestEnable &&
           material.GetRenderTextures().empty();
}

bool SceneMeshBatchKey::operator==(const SceneMeshBatchKey &other) const noexcept
{
    return std::tie(material, parameters, pose, vertices, indices, indexFormat, indexCount, firstIndex, baseVertex) ==
           std::tie(other.material, other.parameters, other.pose, other.vertices, other.indices, other.indexFormat,
                    other.indexCount, other.firstIndex, other.baseVertex);
}

void SceneMeshVisibilityPlan::Clear() noexcept
{
    candidates.clear();
    batches.clear();
    batchBounds.clear();
    BreakBatch();
}

void SceneMeshVisibilityPlan::BreakBatch() noexcept
{
    m_previous.reset();
}

SceneMeshVisibilityPlan::BatchLocation SceneMeshVisibilityPlan::Add(const DrawCall &draw, uint32_t instance,
                                                                    const SceneMeshBatchKey &key)
{
    const bool head = !m_previous || !(*m_previous == key);
    if (head) {
        m_previous = key;
        batches.push_back({0, key.indexCount, key.firstIndex, key.baseVertex});
        batchBounds.push_back(draw.devicePose.value ? draw.devicePose.value->bounds : nullptr);
    }
    ++batches.back().instanceCount;
    const auto &bounds = draw.worldBounds;
    const auto &pose = draw.devicePose;
    candidates.push_back({glm::vec4(bounds.min, 0.0f), glm::vec4(bounds.max, 0.0f), instance, draw.layerMask,
                          pose.value ? 2u : uint32_t(bounds.IsValid()),
                          pose.value ? pose.value->firstBounds + pose.element : 0u});
    return {static_cast<uint32_t>(batches.size() - 1), head};
}

SceneMeshInstanceSeed MakeSceneMeshInstanceSeedFromPrevious(const DrawCall &draw, const void *resolvedPreviousPose)
{
    const auto *previous = static_cast<const RenderInstanceHistory::Pose *>(resolvedPreviousPose);
    const auto pack = [](const glm::mat4 &matrix) {
        std::array<glm::vec4, 3> rows;
        for (size_t row = 0; row < rows.size(); ++row)
            rows[row] = {matrix[0][row], matrix[1][row], matrix[2][row], matrix[3][row]};
        return rows;
    };
    const auto id = PackGPUObjectId(draw.pickingObjectId ? draw.pickingObjectId : draw.objectId);
    GPUInstanceAuxData auxiliary{};
    auxiliary.flags = (previous ? kGPUInstanceAuxFlagValidHistory : 0u) |
                      (draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows);
    auxiliary.poseIndices.w = draw.surfaceId;
    ApplyDevicePose(auxiliary, draw.devicePose, previous ? &previous->devicePose : nullptr);
    return {pack(draw.worldMatrix),
            pack(previous ? previous->model : draw.worldMatrix),
            {id.x, id.y, auxiliary.flags, draw.layerMask},
            auxiliary.poseIndices};
}

SceneMeshInstanceSeed MakeSceneMeshInstanceSeed(const DrawCall &draw, const RenderInstanceHistory *history)
{
    const auto *previous = history ? history->Previous(draw.identity, draw.skinContinuity, draw.devicePose) : nullptr;
    return MakeSceneMeshInstanceSeedFromPrevious(draw, previous);
}

bool SceneMeshVisibilityPlan::FitsDevice(const rhi::DeviceCaps &caps) const noexcept
{
    const auto &limits = caps.limits;
    const auto bindingBytes = caps.portable.maxStorageBufferBinding;
    if (limits.maxComputeWorkgroupSize[0] < TileSize || limits.maxComputeWorkgroupInvocations < TileSize ||
        limits.maxStorageBuffersPerStage < 5 || candidates.size() > bindingBytes / sizeof(SceneMeshInstanceSeed) ||
        batches.size() > std::numeric_limits<uint32_t>::max() / SceneMeshVisibilityFrame::ArgumentStride)
        return false;

    uint64_t tileCount = 0;
    uint64_t poseRanges = 0;
    rhi::BufferHandle previousBounds;
    for (size_t index = 0; index < batches.size(); ++index) {
        const auto &bounds = batchBounds[index];
        tileCount += CeilDivide(batches[index].instanceCount, TileSize);
        if (bounds) {
            if (bounds->GetByteSize() > bindingBytes || limits.maxStorageBuffersPerStage < 6)
                return false;
            poseRanges += bounds->GetBuffer() != previousBounds;
        }
        previousBounds = bounds ? bounds->GetBuffer() : rhi::BufferHandle{};
    }
    const auto dispatchLimit = uint64_t(limits.maxComputeWorkgroupCount[0]) * limits.maxComputeWorkgroupCount[1];
    const auto poseStride = std::max<uint64_t>(16, limits.minStorageBufferOffsetAlignment);
    return tileCount <= dispatchLimit && poseRanges <= bindingBytes / poseStride;
}

struct SceneMeshVisibilityProgram::Impl
{
    explicit Impl(rhi::Device &owner, const ShaderTargetCode &code) : device(owner)
    {
        for (size_t i = 0; i < pipelines.size(); ++i)
            pipelines[i] = std::make_unique<Pipeline>(device, code, EntryNames[i]);
    }

    rhi::Device &device;
    std::array<std::unique_ptr<Pipeline>, EntryNames.size()> pipelines;
};

struct SceneMeshVisibilityFrame::Impl
{
    Impl(std::shared_ptr<const SceneMeshVisibilityProgram> value, std::shared_ptr<SceneMeshVisibilityCapacity> capacity)
        : program(std::move(value)), viewCapacity(std::move(capacity))
    {
    }

    ~Impl()
    {
        ClearGroups();
    }

    void ClearGroups()
    {
        for (auto &group : groups) {
            program->m_impl->device.Release(group);
            group = {};
        }
        ClearPoseBindings();
    }

    void ClearPoseBindings()
    {
        for (const auto &binding : poseBindings)
            program->m_impl->device.Release(binding.group);
        poseBindings.clear();
        poseInputs.clear();
    }

    void Reserve(visibility::Buffer slot, uint64_t bytes, rhi::BufferUsageFlags usage, rhi::BufferMemory memory)
    {
        auto &buffer = buffers[slot];
        const auto reserved = viewCapacity ? viewCapacity->bytes[slot] : (buffer ? buffer->GetByteSize() : 0);
        if (buffer && buffer->GetByteSize() >= std::max(bytes, reserved))
            return;
        auto &device = program->m_impl->device;
        const uint64_t limit = device.GetCapabilities().portable.maxStorageBufferBinding;
        if (slot != View && bytes > limit)
            throw std::length_error("Scene mesh visibility buffer exceeds the device binding limit: " +
                                    std::string(BufferNames[slot]));
        // Keep spare capacity for changing scene populations. The bound
        // buffer size is fixed until the slot actually needs to grow again.
        // A slot catching up with its siblings must not double their capacity again.
        uint64_t capacity = reserved;
        if (bytes > reserved || !reserved)
            capacity = slot == View ? bytes : std::min(limit, std::max(bytes, reserved ? reserved * 2 : 256));
        const auto handle = device.CreateBuffer({capacity, usage, memory});
        if (!handle.IsValid())
            throw std::runtime_error("Could not allocate scene mesh visibility buffer: " +
                                     std::string(BufferNames[slot]));
        ClearGroups();
        buffer = std::make_unique<rhi::BufferResource>(device, handle, capacity);
        if (viewCapacity && capacity > reserved) {
            viewCapacity->bytes[slot] = capacity;
            ++viewCapacity->revision;
        }
    }

    void EnsureEmptyBuffers()
    {
        using Usage = rhi::BufferUsageFlags;
        using Memory = rhi::BufferMemory;
        constexpr auto Upload = Usage::TransferDestination;
        Reserve(View, sizeof(VisibilityView), Usage::Uniform | Upload, Memory::Upload);
        Reserve(Candidates, sizeof(SceneVisibilityCandidate), Usage::Storage | Upload, Memory::Upload);
        Reserve(Batches, sizeof(BatchRecord), Usage::Storage | Upload, Memory::Upload);
        Reserve(Tiles, sizeof(TileRecord), Usage::Storage | Upload, Memory::Upload);
        Reserve(Ranks, sizeof(uint32_t), Usage::Storage, Memory::DeviceLocal);
        Reserve(TileVisibility, sizeof(TileRecord), Usage::Storage, Memory::DeviceLocal);
        Reserve(Visible, sizeof(uint32_t), Usage::Storage | Usage::Vertex, Memory::DeviceLocal);
        Reserve(IndirectArguments, ArgumentStride, Usage::Storage | Usage::Indirect | Usage::TransferSource,
                Memory::DeviceLocal);
        Reserve(InstanceSeeds, sizeof(SceneMeshInstanceSeed), Usage::Storage | Upload, Memory::Upload);
        Reserve(InstanceModels, sizeof(glm::mat4), Usage::Storage, Memory::DeviceLocal);
        Reserve(InstanceSkins, sizeof(GPUSkinInstanceData), Usage::Storage, Memory::DeviceLocal);
        Reserve(InstanceAux, sizeof(GPUInstanceAuxData), Usage::Storage, Memory::DeviceLocal);
    }

    void Write(visibility::Buffer slot, const void *source, uint64_t bytes, uint64_t offset = 0)
    {
        if (!program->m_impl->device.WriteBuffer(buffers[slot]->GetBuffer(), offset, source, bytes))
            throw std::runtime_error("Could not upload scene mesh visibility buffer: " +
                                     std::string(BufferNames[slot]));
        uploadBytes += bytes;
    }

    rhi::BindGroupHandle Bind(const Pipeline &pipeline, const rhi::ComputeBuffer *bounds = nullptr,
                              uint64_t rangeOffset = 0) const
    {
        rhi::BindGroupDesc desc;
        const auto &shader = *pipeline.shader;
        desc.layout = shader.GetBindingLayouts()[0];
        for (const auto &resource : shader.GetResources()) {
            const auto slot = resource.binding.binding;
            const auto type = resource.binding.type;
            if (slot == PoseBounds) {
                desc.buffers[desc.bufferCount++] = {slot, type, bounds->GetBuffer(), 0, bounds->GetByteSize()};
                continue;
            }
            const auto &buffer = buffers[slot];
            const auto offset = slot == PoseRanges ? rangeOffset : 0;
            const auto size = slot == PoseRanges ? sizeof(std::array<uint32_t, 4>) : buffer->GetByteSize();
            desc.buffers[desc.bufferCount++] = {slot, type, buffer->GetBuffer(), offset, size};
        }
        const auto handle = program->m_impl->device.CreateBindGroup(desc);
        if (!handle.IsValid())
            throw std::runtime_error("Could not bind scene mesh visibility buffers");
        return handle;
    }

    void PrepareGroups()
    {
        const auto &owner = *program->m_impl;
        for (size_t index = 0; index < groups.size(); ++index) {
            if (groups[index].IsValid() || index == PosePipeline ||
                (index == InstancePipeline && !buffers[InstanceSeeds]))
                continue;
            groups[index] = Bind(*owner.pipelines[index]);
        }
    }

    void PreparePoseBindings(const std::vector<PoseTileRange> &ranges, const rhi::DeviceCaps &caps)
    {
        if (ranges.empty()) {
            ClearPoseBindings();
            return;
        }
        using Record = std::array<uint32_t, 4>;
        const auto stride = std::max<uint64_t>(sizeof(Record), caps.limits.minStorageBufferOffsetAlignment);
        Reserve(PoseRanges, stride * ranges.size(),
                rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferDestination, rhi::BufferMemory::Upload);
        bool canReuseBindings = poseBindings.size() == ranges.size();
        for (size_t index = 0; canReuseBindings && index < ranges.size(); ++index) {
            const auto &range = ranges[index];
            const auto &cached = poseBindings[index];
            canReuseBindings = cached.group.IsValid() && cached.boundsBuffer == range.bounds->GetBuffer() &&
                               cached.boundsByteSize == range.bounds->GetByteSize() &&
                               cached.rangeOffset == stride * index;
        }
        if (!canReuseBindings)
            ClearPoseBindings();
        else
            poseInputs.clear();
        const auto &pipeline = *program->m_impl->pipelines[PosePipeline];
        for (size_t index = 0; index < ranges.size(); ++index) {
            const auto &range = ranges[index];
            const auto grid = DispatchGrid(range.tileCount, caps);
            const Record record{range.firstTile, range.tileCount, grid[0], 0};
            const auto offset = stride * index;
            Write(PoseRanges, &record, sizeof(record), offset);
            if (canReuseBindings) {
                poseBindings[index].grid = grid;
            } else {
                poseBindings.push_back({Bind(pipeline, range.bounds.get(), offset), grid, range.bounds->GetBuffer(),
                                        range.bounds->GetByteSize(), offset});
            }
            if (std::none_of(poseInputs.begin(), poseInputs.end(),
                             [&](const auto &input) { return input->GetBuffer() == range.bounds->GetBuffer(); }))
                poseInputs.push_back(range.bounds);
        }
    }

    struct PoseBinding
    {
        rhi::BindGroupHandle group;
        std::array<uint32_t, 2> grid;
        rhi::BufferHandle boundsBuffer;
        uint64_t boundsByteSize = 0;
        uint64_t rangeOffset = 0;
    };
    std::shared_ptr<const SceneMeshVisibilityProgram> program;
    std::shared_ptr<SceneMeshVisibilityCapacity> viewCapacity;
    uint64_t capacityRevision = 0;
    uint64_t uploadBytes = 0;
    uint64_t inputRevision = 0;
    uint64_t topologyRevision = 0;
    size_t candidateCount = 0;
    size_t seedCount = 0;
    VisibilityView preparedView{};
    std::array<BufferOwner, BufferCount> buffers;
    std::array<rhi::BindGroupHandle, EntryNames.size()> groups{};
    std::vector<PoseBinding> poseBindings;
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> poseInputs;
    std::array<uint32_t, 2> tileGrid{};
    std::array<uint32_t, 2> batchGrid{};
    std::array<uint32_t, 2> instanceGrid{};
    bool hasStaticTiles = false;
    mutable bool instanceInitialized = false;
    std::vector<BatchRecord> batchRecords;
    std::vector<TileRecord> tileRecords;
};

SceneMeshVisibilityProgram::SceneMeshVisibilityProgram(rhi::Device &device, const ShaderTargetCode &code)
    : m_impl(std::make_unique<Impl>(device, code))
{
}

SceneMeshVisibilityProgram::~SceneMeshVisibilityProgram() = default;

bool SceneMeshVisibilityProgram::TryPublish()
{
    bool ready = true;
    for (const auto &entry : m_impl->pipelines)
        ready &= entry->publication->TryPublish();
    return ready;
}

SceneMeshVisibilityFrame::SceneMeshVisibilityFrame(std::shared_ptr<const SceneMeshVisibilityProgram> program,
                                                   std::shared_ptr<SceneMeshVisibilityCapacity> capacity)
    : m_impl(std::make_unique<Impl>(std::move(program), std::move(capacity)))
{
}

SceneMeshVisibilityFrame::~SceneMeshVisibilityFrame() = default;

void SceneMeshVisibilityFrame::Prepare(const std::vector<SceneVisibilityCandidate> &candidates,
                                       const std::vector<SceneVisibilityBatch> &batches, const Frustum &frustum,
                                       uint32_t layerMask, uint32_t planeMask,
                                       const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &batchBounds,
                                       const std::vector<SceneMeshInstanceSeed> &seeds, uint64_t inputRevision,
                                       SceneVisibilityPoseOffsets poseOffsets, uint64_t topologyRevision)
{
    auto &frame = *m_impl;
    frame.uploadBytes = 0;
    if (frame.viewCapacity && frame.capacityRevision != frame.viewCapacity->revision) {
        // Another slot grew. Recreate bindings and upload the inputs when
        // this slot is next safe to write, even for an unchanged publication.
        frame.inputRevision = 0;
        frame.topologyRevision = 0;
    }
    // Each object belongs to one fenced frame slot. Immutable inputs already
    // uploaded to this slot survive until their revision changes; the camera
    // still changes independently and GPU classification runs every execution.
    if (inputRevision != 0 && frame.inputRevision == inputRevision) {
        auto view = frame.preparedView;
        view.layerMask = layerMask;
        view.planeMask = planeMask;
        for (int index = 0; index < Frustum::PlaneIndex::Count; ++index) {
            const auto &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(index));
            view.planes[index] = {plane.normal, plane.distance};
        }
        ApplyPoseOffsets(view, poseOffsets);
        if (view.poseFirstModel != frame.preparedView.poseFirstModel ||
            view.posePreviousFirstModel != frame.preparedView.posePreviousFirstModel ||
            view.poseFirstBounds != frame.preparedView.poseFirstBounds) {
            frame.instanceInitialized = false;
        }
        frame.Write(View, &view, sizeof(view));
        frame.preparedView = view;
        return;
    }
    if (topologyRevision != 0 && frame.topologyRevision == topologyRevision && !candidates.empty() &&
        candidates.size() == frame.candidateCount && seeds.size() == frame.seedCount) {
        auto view = frame.preparedView;
        view.layerMask = layerMask;
        view.planeMask = planeMask;
        for (int index = 0; index < Frustum::PlaneIndex::Count; ++index) {
            const auto &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(index));
            view.planes[index] = {plane.normal, plane.distance};
        }
        ApplyPoseOffsets(view, poseOffsets);
        frame.instanceInitialized = false;
        if (!seeds.empty())
            frame.Write(InstanceSeeds, seeds.data(), seeds.size() * sizeof(SceneMeshInstanceSeed));
        frame.Write(View, &view, sizeof(view));
        frame.Write(Candidates, candidates.data(), candidates.size() * sizeof(candidates.front()));
        frame.preparedView = view;
        frame.inputRevision = inputRevision;
        return;
    }
    frame.inputRevision = 0;
    frame.topologyRevision = 0;
    frame.candidateCount = 0;
    frame.seedCount = 0;
    frame.instanceInitialized = false;
    frame.batchGrid = {};
    frame.instanceGrid = {};
    frame.tileGrid = {};
    frame.hasStaticTiles = false;
    if (candidates.empty()) {
        frame.EnsureEmptyBuffers();
        frame.ClearPoseBindings();
        return;
    }
    if (candidates.size() > std::numeric_limits<uint32_t>::max() ||
        batches.size() > std::numeric_limits<uint32_t>::max() / ArgumentStride)
        throw std::length_error("Scene mesh visibility input exceeds its GPU address range");
    if (!batchBounds.empty() && batchBounds.size() != batches.size())
        throw std::invalid_argument("Each mesh batch needs one bounds source");
    frame.batchRecords.clear();
    frame.tileRecords.clear();
    frame.batchRecords.reserve(batches.size());
    std::vector<PoseTileRange> poseRanges;
    uint32_t first = 0;
    for (size_t index = 0; index < batches.size(); ++index) {
        const auto &batch = batches[index];
        if (batch.instanceCount > candidates.size() - first)
            throw std::invalid_argument("Scene mesh visibility batch exceeds its candidate range");
        const auto firstTile = static_cast<uint32_t>(frame.tileRecords.size());
        const auto tileCount = CeilDivide(batch.instanceCount, TileSize);
        if (tileCount && index < batchBounds.size() && batchBounds[index]) {
            const auto &bounds = batchBounds[index];
            if (!poseRanges.empty() && poseRanges.back().bounds->GetBuffer() == bounds->GetBuffer() &&
                poseRanges.back().firstTile + poseRanges.back().tileCount == firstTile)
                poseRanges.back().tileCount += tileCount;
            else
                poseRanges.push_back({firstTile, tileCount, bounds});
        } else if (tileCount) {
            frame.hasStaticTiles = true;
        }
        frame.batchRecords.push_back(
            {firstTile, tileCount, first, batch.indexCount, batch.firstIndex, batch.baseVertex});
        for (uint32_t offset = 0; offset < batch.instanceCount;) {
            const uint32_t count = std::min(TileSize, batch.instanceCount - offset);
            frame.tileRecords.push_back({first + offset, count});
            offset += count;
        }
        first += batch.instanceCount;
    }
    if (first != candidates.size())
        throw std::invalid_argument("Scene mesh visibility batches must cover the candidate stream");

    const auto &caps = frame.program->m_impl->device.GetCapabilities();
    const auto tileCount = static_cast<uint32_t>(frame.tileRecords.size());
    const auto batchCount = static_cast<uint32_t>(batches.size());
    const auto tileGrid = DispatchGrid(tileCount, caps);
    const auto batchGrid = DispatchGrid(CeilDivide(batchCount, TileSize), caps);
    VisibilityView view{{}, layerMask, planeMask, tileCount, batchCount, tileGrid[0], batchGrid[0]};
    view.hasDeviceBounds = !poseRanges.empty();
    for (int index = 0; index < Frustum::PlaneIndex::Count; ++index) {
        const auto &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(index));
        view.planes[index] = {plane.normal, plane.distance};
    }

    using Usage = rhi::BufferUsageFlags;
    using Memory = rhi::BufferMemory;
    constexpr auto Upload = Usage::TransferDestination;
    frame.Reserve(View, sizeof(view), Usage::Uniform | Upload, Memory::Upload);
    frame.Reserve(Candidates, candidates.size() * sizeof(candidates.front()), Usage::Storage | Upload, Memory::Upload);
    frame.Reserve(Batches, frame.batchRecords.size() * sizeof(BatchRecord), Usage::Storage | Upload, Memory::Upload);
    frame.Reserve(Tiles, frame.tileRecords.size() * sizeof(TileRecord), Usage::Storage | Upload, Memory::Upload);
    frame.Reserve(Ranks, candidates.size() * sizeof(uint32_t), Usage::Storage, Memory::DeviceLocal);
    frame.Reserve(TileVisibility, frame.tileRecords.size() * sizeof(TileRecord), Usage::Storage, Memory::DeviceLocal);
    frame.Reserve(Visible, candidates.size() * sizeof(uint32_t), Usage::Storage | Usage::Vertex, Memory::DeviceLocal);
    frame.Reserve(IndirectArguments, batches.size() * ArgumentStride,
                  Usage::Storage | Usage::Indirect | Usage::TransferSource, Memory::DeviceLocal);
    const uint64_t count = seeds.size();
    frame.instanceGrid = count ? DispatchGrid(CeilDivide(static_cast<uint32_t>(count), TileSize), caps)
                               : std::array<uint32_t, 2>{};
    view.instanceCount = static_cast<uint32_t>(count);
    view.instanceGroupsX = frame.instanceGrid[0];
    if (count) {
        frame.Reserve(InstanceSeeds, count * sizeof(SceneMeshInstanceSeed), Usage::Storage | Upload, Memory::Upload);
        frame.Reserve(InstanceModels, count * sizeof(glm::mat4), Usage::Storage, Memory::DeviceLocal);
        frame.Reserve(InstanceSkins, count * sizeof(GPUSkinInstanceData), Usage::Storage, Memory::DeviceLocal);
        frame.Reserve(InstanceAux, count * sizeof(GPUInstanceAuxData), Usage::Storage, Memory::DeviceLocal);
        frame.Write(InstanceSeeds, seeds.data(), count * sizeof(SceneMeshInstanceSeed));
    }
    ApplyPoseOffsets(view, poseOffsets);
    frame.Write(View, &view, sizeof(view));
    frame.Write(Candidates, candidates.data(), candidates.size() * sizeof(candidates.front()));
    frame.Write(Batches, frame.batchRecords.data(), frame.batchRecords.size() * sizeof(BatchRecord));
    frame.Write(Tiles, frame.tileRecords.data(), frame.tileRecords.size() * sizeof(TileRecord));
    frame.PreparePoseBindings(poseRanges, caps);
    frame.PrepareGroups();
    frame.tileGrid = tileGrid;
    frame.batchGrid = batchGrid;
    frame.preparedView = view;
    frame.candidateCount = candidates.size();
    frame.seedCount = seeds.size();
    frame.inputRevision = inputRevision;
    frame.topologyRevision = topologyRevision;
    if (frame.viewCapacity)
        frame.capacityRevision = frame.viewCapacity->revision;
}

bool SceneMeshVisibilityFrame::HasWork(SceneVisibilityStage stage) const noexcept
{
    if (stage == SceneVisibilityStage::InitializeInstances)
        return !m_impl->instanceInitialized && m_impl->instanceGrid[0] != 0;
    return (stage == SceneVisibilityStage::PrepareDraws ? m_impl->batchGrid : m_impl->tileGrid)[0] != 0;
}

uint64_t SceneMeshVisibilityFrame::UploadBytes() const noexcept
{
    return m_impl->uploadBytes;
}

const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &SceneMeshVisibilityFrame::PoseInputs() const noexcept
{
    return m_impl->poseInputs;
}

rhi::BufferHandle SceneMeshVisibilityFrame::GetBuffer(visibility::Buffer slot) const noexcept
{
    if (slot == PoseRanges && m_impl->poseBindings.empty())
        return {};
    const auto &buffer = m_impl->buffers[slot];
    return buffer ? buffer->GetBuffer() : rhi::BufferHandle{};
}

uint64_t SceneMeshVisibilityFrame::GetBufferSize(visibility::Buffer slot) const noexcept
{
    const auto &buffer = m_impl->buffers[slot];
    return buffer ? buffer->GetByteSize() : 0;
}

void SceneMeshVisibilityFrame::Record(SceneVisibilityStage stage, const rhi::ComputeCommandEncoder &encoder) const
{
    const auto &frame = *m_impl;
    const auto &size = stage == SceneVisibilityStage::InitializeInstances ? frame.instanceGrid
                       : stage == SceneVisibilityStage::PrepareDraws      ? frame.batchGrid
                                                                          : frame.tileGrid;
    if (size[0] == 0)
        return;
    const auto index = static_cast<size_t>(stage);
    const auto pipeline = frame.program->m_impl->pipelines[index]->publication->Handle();
    if (stage != SceneVisibilityStage::Classify || frame.hasStaticTiles) {
        encoder.BindPipeline(pipeline);
        encoder.BindGroup(pipeline, 0, frame.groups[index]);
        encoder.Dispatch(size[0], size[1], 1);
        if (stage == SceneVisibilityStage::InitializeInstances)
            frame.instanceInitialized = true;
    }
    if (stage == SceneVisibilityStage::Classify && !frame.poseBindings.empty()) {
        const auto pose = frame.program->m_impl->pipelines[PosePipeline]->publication->Handle();
        encoder.BindPipeline(pose);
        for (const auto &binding : frame.poseBindings) {
            encoder.BindGroup(pose, 0, binding.group);
            encoder.Dispatch(binding.grid[0], binding.grid[1], 1);
        }
    }
}

rhi::BufferHandle SceneMeshVisibilityFrame::VisibleInstances() const noexcept
{
    return m_impl->tileGrid[0] ? m_impl->buffers[Visible]->GetBuffer() : rhi::BufferHandle{};
}

uint64_t SceneMeshVisibilityFrame::VisibleByteOffset(uint32_t batch) const noexcept
{
    return uint64_t(m_impl->batchRecords[batch].firstVisible) * sizeof(uint32_t);
}

void SceneMeshVisibilityFrame::DrawIndexed(uint32_t batch, const rhi::GraphicsCommandEncoder &encoder) const
{
    const auto &frame = *m_impl;
    const auto &range = frame.batchRecords[batch];
    if (range.tileCount == 0)
        return;
    const auto offset = VisibleByteOffset(batch);
    const auto &source = *frame.buffers[Visible];
    encoder.BindVertexBuffer(MeshVisibleInstanceBuffer, source.GetBuffer(), offset, source.GetByteSize() - offset);
    encoder.DrawIndexedIndirect(Arguments(), uint64_t(batch) * ArgumentStride);
}

rhi::BufferHandle SceneMeshVisibilityFrame::Arguments() const noexcept
{
    return m_impl->batchGrid[0] ? m_impl->buffers[IndirectArguments]->GetBuffer() : rhi::BufferHandle{};
}

} // namespace infernux
