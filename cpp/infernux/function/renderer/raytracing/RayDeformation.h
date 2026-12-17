#pragma once

#include "RayGeometry.h"

#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiComputePipelinePublication.h>
#include <function/renderer/rhi/RhiUpload.h>
#include <function/renderer/shader/DeviceShaderProgram.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace infernux::raytracing
{
static_assert(sizeof(Vertex) == 100 && offsetof(Vertex, normal) == 12 && offsetof(Vertex, tangent) == 24 &&
              offsetof(Vertex, color) == 40 && offsetof(Vertex, texCoord) == 52 && offsetof(Vertex, texCoord1) == 60 &&
              offsetof(Vertex, boneIndices) == 68 && offsetof(Vertex, boneWeights) == 84);
static_assert(sizeof(glm::mat4) == 4 * sizeof(glm::vec4));

struct RayRefitTopology
{
    std::vector<uint32_t> sources;
    std::vector<uint32_t> leaves;
    std::vector<std::vector<uint32_t>> levels;
};

struct RayDeformedMesh
{
    uint32_t surfaceId;
    uint32_t meshIndex;
    uint32_t root = 0;
    uint32_t vertexBase = 0;
    uint32_t nodeCount = 0;
    std::shared_ptr<const RayRefitTopology> topology;
};

struct RayRefitRange
{
    uint32_t offset;
    uint32_t count;
};

struct RayRefitMesh
{
    uint32_t surfaceId;
    uint32_t root;
    uint32_t vertexBase;
    uint32_t vertices;
    uint32_t nodes;
    uint32_t sources;
    RayRefitRange leaves;
    std::vector<RayRefitRange> levels;
    std::shared_ptr<const rhi::BufferResource> bindPoseVertices;
};

struct RayRefitPlan
{
    std::vector<RayRefitMesh> meshes;
    std::shared_ptr<const rhi::BufferResource> buffer;
};

inline RayRefitRange AppendRayRefitIndices(std::vector<uint32_t> &words, const std::vector<uint32_t> &indices)
{
    const auto start = static_cast<uint32_t>(words.size());
    words.insert(words.end(), indices.begin(), indices.end());
    return {start, static_cast<uint32_t>(indices.size())};
}

inline std::shared_ptr<rhi::BufferResource>
AllocateRayRefitBuffer(rhi::Device &device, uint64_t bytes, rhi::BufferMemory memory,
                       rhi::BufferUsageFlags extraUsage = rhi::BufferUsageFlags::None)
{
    rhi::BufferDesc desc;
    desc.byteSize = bytes;
    desc.usage = rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferDestination | extraUsage;
    desc.memory = memory;
    desc.queueAccess =
        rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute | rhi::QueueAccessFlags::Transfer;
    if (!device.GetCapabilities().IsStorageBufferRangeValid(0, bytes))
        throw std::length_error("Dynamic ray geometry exceeds the device storage range");
    const auto buffer = device.CreateBuffer(desc);
    if (!buffer.IsValid())
        throw std::runtime_error("Could not allocate dynamic ray geometry");
    return std::make_shared<rhi::BufferResource>(device, buffer, bytes);
}

inline std::shared_ptr<rhi::BufferResource> AllocateRayRefitOutput(rhi::Device &device, uint64_t bytes)
{
    // The render graph rebinds successive deformation outputs in place.
    // Full and pose-only refits share the same import layout.
    return AllocateRayRefitBuffer(device, bytes, rhi::BufferMemory::DeviceLocal, rhi::BufferUsageFlags::TransferSource);
}

inline RayRefitPlan UploadRayRefitPlan(rhi::Device &device, std::vector<RayDeformedMesh> meshes)
{
    RayRefitPlan plan;
    std::vector<uint32_t> indices;
    std::map<uint32_t, size_t> sourcePlans;
    plan.meshes.reserve(meshes.size());
    for (const auto &mesh : meshes) {
        const auto [found, first] = sourcePlans.try_emplace(mesh.meshIndex, plan.meshes.size());
        RayRefitMesh target{};
        if (first) {
            const auto &tree = *mesh.topology;
            target.root = mesh.root;
            target.vertexBase = mesh.vertexBase;
            target.vertices = static_cast<uint32_t>(tree.sources.size());
            target.nodes = mesh.nodeCount;
            target.sources = AppendRayRefitIndices(indices, tree.sources).offset;
            target.leaves = AppendRayRefitIndices(indices, tree.leaves);
            for (auto level = tree.levels.rbegin(); level != tree.levels.rend(); ++level)
                if (!level->empty())
                    target.levels.push_back(AppendRayRefitIndices(indices, *level));
        } else {
            target = plan.meshes[found->second];
        }
        target.surfaceId = mesh.surfaceId;
        plan.meshes.push_back(std::move(target));
    }
    if (!indices.empty()) {
        auto buffer = AllocateRayRefitBuffer(device, indices.size() * sizeof(uint32_t), rhi::BufferMemory::Upload);
        if (!device.WriteBuffer(buffer->GetBuffer(), 0, indices.data(), buffer->GetByteSize()))
            throw std::runtime_error("Could not publish the dynamic ray topology");
        plan.buffer = std::move(buffer);
    }
    return plan;
}

class RayDeformationProgram final
{
  public:
    RayDeformationProgram(rhi::Device &device, const ShaderTargetCode &code) : m_device(device)
    {
        m_shader = std::make_unique<DeviceShaderProgram>(device, code, std::vector<uint32_t>{0});
        for (const auto &resource : m_shader->GetResources()) {
            if (resource.name == "vertex_source")
                m_bindings[0] = resource.binding.binding;
            else if (resource.name == "deformation_plan")
                m_bindings[1] = resource.binding.binding;
            else if (resource.name == "mesh_page")
                m_bindings[2] = resource.binding.binding;
            else if (resource.name == "geometry_page")
                m_bindings[3] = resource.binding.binding;
            else if (resource.name == "skin_palette")
                m_bindings[4] = resource.binding.binding;
        }
        rhi::ComputePipelineDesc desc;
        m_shader->Apply(desc);
        m_pipeline.emplace(device, desc);
    }

    [[nodiscard]] bool CanPublish() const
    {
        return m_pipeline->CanPublish();
    }
    [[nodiscard]] bool TryPublish()
    {
        return m_pipeline->TryPublish();
    }

    struct Constants
    {
        glm::uvec4 work;
        glm::uvec4 destination;
        glm::uvec4 mesh;
    };
    static_assert(sizeof(Constants) == 48);

    rhi::BindGroupHandle Bind(rhi::BufferHandle vertices, rhi::BufferHandle plan, rhi::BufferHandle meshes,
                              rhi::BufferHandle output, rhi::BufferHandle palette, uint64_t verticesOffset = 0,
                              uint64_t verticesSize = 0) const
    {
        const rhi::BufferHandle buffers[]{vertices, plan, meshes, output, palette};
        rhi::BindGroupDesc desc;
        desc.layout = m_shader->GetBindingLayouts().front();
        desc.bufferCount = 5;
        for (uint32_t i = 0; i < desc.bufferCount; ++i)
            desc.buffers[i] = {m_bindings[i], rhi::BindingType::StorageBuffer, buffers[i], 0, 0};
        desc.buffers[0] = {m_bindings[0], rhi::BindingType::StorageBuffer, vertices, verticesOffset, verticesSize};
        const auto group = m_device.CreateBindGroup(desc);
        if (!group.IsValid())
            throw std::runtime_error("Could not bind the frozen ray deformation streams");
        return group;
    }

    uint64_t Record(const rhi::ComputeCommandEncoder &encoder, rhi::BindGroupHandle group,
                    const Constants &constants) const
    {
        const auto pipeline = m_pipeline->Handle();
        encoder.BindPipeline(pipeline);
        encoder.BindGroup(pipeline, 0, group);
        const uint64_t capacity = uint64_t{m_device.GetCapabilities().limits.maxComputeWorkgroupCount[0]} * 64u;
        uint64_t dispatches = 0;
        for (uint64_t begin = 0; begin < constants.work.y; begin += capacity) {
            auto packet = constants;
            packet.mesh.w = static_cast<uint32_t>(begin);
            const auto count = std::min<uint64_t>(constants.work.y - begin, capacity);
            encoder.PushConstants(pipeline, sizeof(Constants), &packet);
            encoder.Dispatch(static_cast<uint32_t>((count + 63u) / 64u));
            ++dispatches;
        }
        return dispatches;
    }

  private:
    rhi::Device &m_device;
    std::unique_ptr<DeviceShaderProgram> m_shader;
    std::optional<rhi::ComputePipelinePublication> m_pipeline;
    uint32_t m_bindings[5]{};
};

struct RayDevicePoseTemplate
{
    std::shared_ptr<RayDeformationProgram> program;
    std::shared_ptr<const rhi::BufferResource> meshes;
    std::shared_ptr<rhi::BufferResource> templateBuffer;
    std::shared_ptr<rhi::BufferResource> topPlan;
    std::shared_ptr<const void> sourceIdentity;
    std::array<RayGeometryWord, 3> headerWords{};
    uint64_t prefixBytes = 0;
    uint64_t shadowOffsetBytes = 0;
    uint64_t shadowStampBytes = 0;
    uint64_t outputBytes = 0;
    uint64_t alignment = 64;
    uint64_t windowBytes = 0;
    uint32_t maxElement = 0;
    uint32_t poseRowCount = 0;
    uint32_t poseRowOffset = 0;
    uint32_t tlasNodes = 0;
    uint32_t instanceOffset = 0;
    std::vector<RayRefitRange> ranges;
    mutable rhi::SubmissionTicket templateTicket{};
    struct PooledOutput
    {
        std::shared_ptr<rhi::BufferResource> buffer;
        rhi::SubmissionTicket ticket{};
    };
    mutable std::vector<PooledOutput> outputPool;
};

/// This candidate owns private output through its GPU receipt. The queue retains
/// it after acceptance, including when the requesting view is cancelled.
class RayDeformation final : public std::enable_shared_from_this<RayDeformation>
{
  public:
    RayDeformation(rhi::Device &device, rhi::ComputeQueue &queue,
                   std::shared_ptr<const RayDevicePoseTemplate> poseTemplate,
                   std::shared_ptr<const RenderPoseValue> poseValue, uint32_t visibilitySerial)
        : m_device(device), m_queue(queue), m_program(poseTemplate->program), m_meshes(poseTemplate->meshes),
          m_topPlan(poseTemplate->topPlan), m_poseTemplate(std::move(poseTemplate)), m_fastPoseRefresh(true),
          m_visibilitySerial(visibilitySerial)
    {
        const auto &tpl = *m_poseTemplate;
        if (poseValue->models->GetHost().GetDeviceId() != device.GetDeviceId())
            throw std::invalid_argument("Ray instance pose belongs to another device");
        m_poseValues.push_back(poseValue);

        for (auto it = tpl.outputPool.begin(); it != tpl.outputPool.end(); ++it) {
            if (it->buffer.use_count() == 1 && (!it->ticket.IsValid() || m_queue.IsComplete(it->ticket))) {
                m_output = std::move(it->buffer);
                tpl.outputPool.erase(it);
                break;
            }
        }
        if (!m_output)
            m_output = AllocateRayRefitOutput(device, tpl.outputBytes);

        const uint64_t minByte = uint64_t{poseValue->firstModel} * sizeof(glm::mat4);
        const uint64_t offset = minByte / tpl.windowBytes * tpl.windowBytes;
        const uint32_t windowFirstModel = static_cast<uint32_t>(offset / sizeof(glm::mat4));
        const auto &models = *poseValue->models;
        const uint64_t bytes = std::min<uint64_t>(tpl.windowBytes, models.GetByteSize() - offset);

        m_dispatchStages.resize(1u + tpl.ranges.size());
        m_dispatchStages[0].push_back({0u,
                                       {{6u, tpl.poseRowCount, 0u, tpl.poseRowOffset},
                                        {windowFirstModel, poseValue->firstModel, 0u, 0u},
                                        {0u, tpl.tlasNodes, tpl.instanceOffset, 0u}}});
        for (size_t i = 0; i < tpl.ranges.size(); ++i)
            m_dispatchStages[1u + i].push_back({UINT32_MAX,
                                                {{i == 0 ? 3u : 4u, tpl.ranges[i].count, 0u, tpl.ranges[i].offset},
                                                 {},
                                                 {0u, tpl.tlasNodes, tpl.instanceOffset, 0u}}});

        const auto topPlan = m_topPlan->GetBuffer();
        m_groups.reserve(2);
        try {
            m_groups.push_back(m_program->Bind(models.GetBuffer(), topPlan, m_meshes->GetBuffer(),
                                               m_output->GetBuffer(), topPlan, offset, bytes));
            m_groups.push_back(
                m_program->Bind(topPlan, topPlan, m_meshes->GetBuffer(), m_output->GetBuffer(), topPlan));
        } catch (...) {
            ReleaseGroups();
            throw;
        }
    }

    RayDeformation(rhi::Device &device, rhi::ComputeQueue &queue, std::shared_ptr<RayDeformationProgram> program,
                   const RayRefitPlan &plan, const RayInstancePage &instances, const std::vector<DrawCall> &draws,
                   const RayPageUpload &prefix, std::shared_ptr<const rhi::BufferResource> meshes)
        : m_device(device), m_queue(queue), m_program(std::move(program)), m_meshes(std::move(meshes)),
          m_plan(plan.buffer)
    {
        std::map<uint32_t, const DrawCall *> sources;
        for (const auto &draw : draws)
            if (draw.indexCount && (draw.meshVertexBuffer || draw.skinBoneMatrices || draw.devicePose.HasValue()))
                sources.emplace(draw.surfaceId, &draw);
        std::vector<rhi::BufferHandle> vertexBuffers;
        std::vector<glm::mat4> paletteData;
        std::vector<RayGeometryWord> templateWords(static_cast<size_t>(prefix.bytes / 16));
        size_t offset = 0;
        for (size_t i = 0; i < RayPageUpload::sectionCount; ++i) {
            const auto section = prefix.Section(i);
            if (section.bytes)
                std::memcpy(reinterpret_cast<char *>(templateWords.data()) + offset, section.data, section.bytes);
            offset += section.bytes;
        }
        templateWords[1][3] = 0u;
        const auto tlasNodes = templateWords[0][1];
        const auto instanceOffset = templateWords[0][2];
        std::map<uint32_t, uint32_t> roots;
        uint32_t nextWord = static_cast<uint32_t>(templateWords.size());
        m_dispatchStages.resize(plan.meshes.empty() ? 1u : 2u);
        for (const auto &mesh : plan.meshes) {
            const auto header = nextWord;
            const auto nodes = header + 1u;
            const auto positions = nodes + 2u * mesh.nodes;
            const auto attributes = positions + mesh.vertices;
            const auto end = attributes + 4u * mesh.vertices;
            if (end >= spatial::kBvhLeafBit)
                throw std::length_error("Dynamic ray geometry exceeds tagged addresses");
            m_headers.push_back({header, {nodes, positions, attributes, mesh.vertexBase}});
            nextWord = end;
            roots.emplace(mesh.surfaceId, header | spatial::kBvhLeafBit);
            const auto &draw = *sources.at(mesh.surfaceId);
            RayDeformationProgram::Constants constants{{0u, mesh.vertices, mesh.sources, 0u},
                                                       {nodes, positions, attributes, mesh.vertexBase},
                                                       {mesh.root, tlasNodes, instanceOffset, 0u}};
            const auto sourceIndex = static_cast<uint32_t>(vertexBuffers.size());
            if (mesh.bindPoseVertices) {
                if (draw.meshVertexBuffer || !draw.skinBoneMatrices || draw.skinBoneMatrices->empty())
                    throw std::logic_error("A skinned ray source requires its frozen bone palette");
                constants.work.x = 5u;
                constants.work.w = static_cast<uint32_t>(paletteData.size());
                constants.mesh.y = static_cast<uint32_t>(draw.skinBoneMatrices->size());
                paletteData.insert(paletteData.end(), draw.skinBoneMatrices->begin(), draw.skinBoneMatrices->end());
                vertexBuffers.push_back(mesh.bindPoseVertices->GetBuffer());
                m_bindPoseVertices.push_back(mesh.bindPoseVertices);
            } else {
                if (!draw.meshVertexBuffer || draw.skinBoneMatrices)
                    throw std::logic_error("A computed ray source requires its resident vertex buffer");
                vertexBuffers.push_back(draw.meshVertexBuffer->GetBuffer());
                m_sources.push_back(draw.meshVertexBuffer);
            }
            m_dispatchStages[0].push_back({sourceIndex, constants});
            constants.work = {1u, mesh.leaves.count, mesh.sources, mesh.leaves.offset};
            constants.mesh.y = tlasNodes;
            m_dispatchStages[1].push_back({sourceIndex, constants});
            if (m_dispatchStages.size() < mesh.levels.size() + 2)
                m_dispatchStages.resize(mesh.levels.size() + 2);
            for (size_t i = 0; i < mesh.levels.size(); ++i) {
                const auto &level = mesh.levels[i];
                constants.work = {2u, level.count, mesh.sources, level.offset};
                m_dispatchStages[i + 2].push_back({sourceIndex, constants});
            }
        }
        // RayInstancePage has already permuted the instances into TLAS leaf order.
        // Keep that index paired with the model row from the frozen draw.
        struct PoseGroup
        {
            const RenderPoseValue *value;
            uint32_t firstModel;
            uint32_t modelBias;
            std::vector<uint32_t> pairs;
        };
        std::map<const RenderPoseValue *, std::map<uint32_t, size_t>> poseGroupIndices;
        std::vector<PoseGroup> poseGroups;
        const auto &caps = device.GetCapabilities();
        const auto alignment =
            std::lcm<uint64_t>(std::max<uint64_t>(caps.limits.minStorageBufferOffsetAlignment, 1), sizeof(glm::mat4));
        // The shader indexes a descriptor with uint addresses measured in four-byte words.
        const auto addressableBytes = (uint64_t{UINT32_MAX} + 1u) * sizeof(uint32_t);
        const auto windowBytes =
            std::min<uint64_t>(caps.portable.maxStorageBufferBinding, addressableBytes) / alignment * alignment;
        const RenderPoseValue *uniformPoseValue = nullptr;
        bool canBuildPoseTemplate = plan.meshes.empty() && windowBytes > 0 && templateWords.size() >= 3u;
        uint32_t maxPoseElement = 0;
        for (size_t i = 0; i < instances.instances.size(); ++i) {
            const auto surfaceId = instances.instances[i].surfaceId;
            const auto source = sources.find(surfaceId);
            if (source == sources.end() || !source->second->devicePose.HasValue())
                continue;
            const auto *val = source->second->devicePose.value.get();
            if (!uniformPoseValue)
                uniformPoseValue = val;
            else if (uniformPoseValue != val)
                canBuildPoseTemplate = false;
            maxPoseElement = std::max(maxPoseElement, source->second->devicePose.element);
        }
        if (!uniformPoseValue || !uniformPoseValue->sourceIdentity)
            canBuildPoseTemplate = false;
        if (canBuildPoseTemplate) {
            const uint64_t minByte = uint64_t{uniformPoseValue->firstModel} * sizeof(glm::mat4);
            const uint64_t maxByte = (uint64_t{uniformPoseValue->firstModel} + maxPoseElement) * sizeof(glm::mat4);
            if ((minByte / windowBytes) != (maxByte / windowBytes))
                canBuildPoseTemplate = false;
        }
        for (size_t i = 0; i < instances.instances.size(); ++i) {
            const auto surfaceId = instances.instances[i].surfaceId;
            const auto found = roots.find(surfaceId);
            if (found != roots.end())
                templateWords[instanceOffset + kRayInstanceWords * i + 3u][0] = found->second;
            const auto source = sources.find(surfaceId);
            if (source == sources.end() || !source->second->devicePose.HasValue())
                continue;
            const auto &pose = source->second->devicePose;
            const auto [windows, firstValue] = poseGroupIndices.try_emplace(pose.value.get());
            if (firstValue) {
                if (pose.value->models->GetHost().GetDeviceId() != device.GetDeviceId())
                    throw std::invalid_argument("Ray instance pose belongs to another device");
                m_poseValues.push_back(pose.value);
            }
            const uint64_t model = uint64_t{pose.value->firstModel} + pose.element;
            if (model > UINT32_MAX || !windowBytes)
                throw std::length_error("Ray instance model exceeds the addressable pose range");
            const auto offset = model * sizeof(glm::mat4) / windowBytes * windowBytes;
            const auto firstModel = static_cast<uint32_t>(offset / sizeof(glm::mat4));
            const auto [group, firstWindow] = windows->second.try_emplace(firstModel, poseGroups.size());
            if (firstWindow)
                poseGroups.push_back(
                    {pose.value.get(), firstModel, canBuildPoseTemplate ? pose.value->firstModel : 0u, {}});
            auto &pairs = poseGroups[group->second].pairs;
            pairs.push_back(canBuildPoseTemplate ? pose.element : static_cast<uint32_t>(model));
            pairs.push_back(static_cast<uint32_t>(i));
        }
        // Keep the GPU-computed world bounds in the output, outside the uploaded prefix.
        const uint64_t boundsEnd = uint64_t{nextWord} + 2u * instances.instances.size();
        if (!poseGroups.empty() && boundsEnd < spatial::kBvhLeafBit &&
            caps.IsStorageBufferRangeValid(0, boundsEnd * sizeof(RayGeometryWord))) {
            templateWords[1][2] = nextWord;
            nextWord = static_cast<uint32_t>(boundsEnd);
        }
        std::vector<uint32_t> topIndices;
        std::vector<std::vector<uint32_t>> topLevels;
        std::vector<uint32_t> depths(instances.nodes.size());
        for (uint32_t i = 0; i < instances.nodes.size(); ++i)
            spatial::CollectBvhRefitNode(instances.nodes[i], i, depths, topIndices, topLevels);
        std::vector<RayRefitRange> ranges;
        ranges.push_back({0u, static_cast<uint32_t>(topIndices.size())});
        for (auto level = topLevels.rbegin(); level != topLevels.rend(); ++level)
            if (!level->empty())
                ranges.push_back(AppendRayRefitIndices(topIndices, *level));
        RayRefitRange singlePoseRows{};
        for (size_t i = 0; i < poseGroups.size(); ++i) {
            const auto &group = poseGroups[i];
            const auto &pairs = group.pairs;
            if (uint64_t{topIndices.size()} + pairs.size() > UINT32_MAX)
                throw std::length_error("Ray instance refit plan exceeds shader word addressing");
            const auto rows = AppendRayRefitIndices(topIndices, pairs);
            if (i == 0)
                singlePoseRows = rows;
            const auto source = static_cast<uint32_t>(vertexBuffers.size() + i);
            m_dispatchStages.front().push_back({source,
                                                {{6u, rows.count / 2u, 0u, rows.offset},
                                                 {group.firstModel, group.modelBias, 0u, 0u},
                                                 {0u, tlasNodes, instanceOffset, 0u}}});
        }
        m_topPlan = AllocateRayRefitBuffer(device, topIndices.size() * 4u, rhi::BufferMemory::Upload);
        if (!device.WriteBuffer(m_topPlan->GetBuffer(), 0, topIndices.data(), m_topPlan->GetByteSize()))
            throw std::runtime_error("Could not upload the ray instance refit order");
        for (size_t i = 0; i < ranges.size(); ++i)
            m_dispatchStages.push_back({{UINT32_MAX,
                                         {{i == 0 ? 3u : 4u, ranges[i].count, 0u, ranges[i].offset},
                                          {},
                                          {0u, tlasNodes, instanceOffset, 0u}}}});
        m_output = AllocateRayRefitOutput(device, uint64_t{nextWord} * 16u);
        if (canBuildPoseTemplate && poseGroups.size() == 1) {
            auto tpl = std::make_shared<RayDevicePoseTemplate>();
            tpl->program = m_program;
            tpl->meshes = m_meshes;
            tpl->templateBuffer =
                AllocateRayRefitBuffer(device, templateWords.size() * sizeof(RayGeometryWord),
                                       rhi::BufferMemory::DeviceLocal, rhi::BufferUsageFlags::TransferSource);
            tpl->topPlan = m_topPlan;
            tpl->sourceIdentity = uniformPoseValue->sourceIdentity;
            tpl->headerWords = {templateWords[0], templateWords[1], templateWords[2]};
            tpl->prefixBytes = templateWords.size() * sizeof(RayGeometryWord);
            tpl->shadowOffsetBytes = uint64_t{templateWords[1][0]} * sizeof(RayGeometryWord);
            const uint64_t emissiveOffsetBytes = uint64_t{templateWords[2][0]} * sizeof(RayGeometryWord);
            tpl->shadowStampBytes =
                emissiveOffsetBytes >= tpl->shadowOffsetBytes ? (emissiveOffsetBytes - tpl->shadowOffsetBytes) : 0u;
            tpl->outputBytes = uint64_t{nextWord} * 16u;
            tpl->alignment = alignment;
            tpl->windowBytes = windowBytes;
            tpl->maxElement = maxPoseElement;
            tpl->poseRowCount = singlePoseRows.count / 2u;
            tpl->poseRowOffset = singlePoseRows.offset;
            tpl->tlasNodes = tlasNodes;
            tpl->instanceOffset = instanceOffset;
            tpl->ranges = ranges;
            m_poseTemplate = std::move(tpl);
        }
        m_prefix = std::move(templateWords);
        if (!paletteData.empty()) {
            m_palette =
                AllocateRayRefitBuffer(device, paletteData.size() * sizeof(glm::mat4), rhi::BufferMemory::Upload);
            if (!device.WriteBuffer(m_palette->GetBuffer(), 0, paletteData.data(), m_palette->GetByteSize()))
                throw std::runtime_error("Could not upload the ray bone palettes");
        }
        const auto topPlan = m_topPlan->GetBuffer();
        const auto palette = m_palette ? m_palette->GetBuffer() : topPlan;
        m_groups.reserve(vertexBuffers.size() + poseGroups.size() + 1);
        try {
            for (auto vertices : vertexBuffers)
                m_groups.push_back(m_program->Bind(vertices, m_plan->GetBuffer(), m_meshes->GetBuffer(),
                                                   m_output->GetBuffer(), palette));
            for (const auto &group : poseGroups) {
                const auto &models = *group.value->models;
                const auto offset = uint64_t{group.firstModel} * sizeof(glm::mat4);
                const auto bytes = std::min<uint64_t>(windowBytes, models.GetByteSize() - offset);
                m_groups.push_back(m_program->Bind(models.GetBuffer(), topPlan, m_meshes->GetBuffer(),
                                                   m_output->GetBuffer(), palette, offset, bytes));
            }
            m_groups.push_back(
                m_program->Bind(topPlan, topPlan, m_meshes->GetBuffer(), m_output->GetBuffer(), palette));
        } catch (...) {
            ReleaseGroups();
            throw;
        }
    }

    ~RayDeformation()
    {
        ReleaseGroups();
    }

    bool Submit()
    {
        const uint64_t prefixBytes = m_fastPoseRefresh ? 48u : m_prefix.size() * sizeof(RayGeometryWord);
        rhi::ComputeSubmissionResources resources;
        resources.retained = shared_from_this();
        resources.receipt = m_receipt;
        // Large scene prefixes need staging owned by this submission.
        if (prefixBytes > rhi::InlineBufferUpdateBytes)
            resources.uploadStagingBytes = rhi::UploadStagingClass(prefixBytes);
        uint64_t dispatchCount = 0;
        const auto ticket = m_queue.TrySubmit(
            [this, prefixBytes, &dispatchCount](rhi::ComputeRecordingContext &context) {
                for (const auto &source : m_sources)
                    context.Require(source->GetLastWriteSubmission());
                for (const auto &pose : m_poseValues)
                    context.Require(pose->ModelsProducerTicket());
                if (m_fastPoseRefresh) {
                    const auto &tpl = *m_poseTemplate;
                    context.Require(tpl.templateTicket);
                    context.PipelineBarrier(rhi::PipelineStage::AllCommands,
                                            rhi::Access::MemoryRead | rhi::Access::MemoryWrite,
                                            rhi::PipelineStage::Transfer, rhi::Access::TransferWrite);
                    auto transfer = context.Transfer();
                    auto headerWords = tpl.headerWords;
                    headerWords[1][1] = m_visibilitySerial;
                    const auto outBuf = m_output->GetBuffer();
                    const auto tplBuf = tpl.templateBuffer->GetBuffer();
                    if (!transfer.UpdateBuffer(outBuf, 0, headerWords.data(), sizeof(headerWords)))
                        throw std::runtime_error("Could not update the fast ray instance header");
                    if (tpl.shadowOffsetBytes > sizeof(headerWords))
                        transfer.CopyBuffer(
                            tplBuf, outBuf,
                            {sizeof(headerWords), sizeof(headerWords), tpl.shadowOffsetBytes - sizeof(headerWords)});
                    if (tpl.shadowStampBytes > 0) {
                        if (!transfer.FillBuffer(outBuf, tpl.shadowOffsetBytes, tpl.shadowStampBytes,
                                                 m_visibilitySerial))
                            throw std::runtime_error("Could not reset the fast ray shadow stamps");
                    }
                    const uint64_t shadowEndBytes = tpl.shadowOffsetBytes + tpl.shadowStampBytes;
                    if (tpl.prefixBytes > shadowEndBytes)
                        transfer.CopyBuffer(tplBuf, outBuf,
                                            {shadowEndBytes, shadowEndBytes, tpl.prefixBytes - shadowEndBytes});
                } else {
                    auto transfer = context.Transfer();
                    if (!transfer.UpdateBuffer(m_output->GetBuffer(), 0, m_prefix.data(), prefixBytes))
                        throw std::runtime_error("Could not initialize the private ray instance prefix");
                    for (const auto &header : m_headers)
                        if (!transfer.UpdateBuffer(m_output->GetBuffer(), uint64_t{header.first} * 16u,
                                                   header.second.data(), 16u))
                            throw std::runtime_error("Could not initialize the dynamic ray addresses");
                    if (m_poseTemplate && m_poseTemplate->templateBuffer) {
                        context.PipelineBarrier(rhi::PipelineStage::Transfer, rhi::Access::TransferWrite,
                                                rhi::PipelineStage::Transfer,
                                                rhi::Access::TransferRead | rhi::Access::TransferWrite);
                        transfer.CopyBuffer(m_output->GetBuffer(), m_poseTemplate->templateBuffer->GetBuffer(),
                                            {0u, 0u, prefixBytes});
                    }
                }
                context.PipelineBarrier(rhi::PipelineStage::AllCommands, rhi::Access::MemoryWrite,
                                        rhi::PipelineStage::ComputeShader,
                                        rhi::Access::ShaderRead | rhi::Access::ShaderWrite);
                for (const auto &stage : m_dispatchStages) {
                    for (const auto &dispatch : stage) {
                        const auto group = dispatch.source == UINT32_MAX ? m_groups.back() : m_groups[dispatch.source];
                        dispatchCount += m_program->Record(context.Compute(), group, dispatch.constants);
                    }
                    context.PipelineBarrier(rhi::PipelineStage::ComputeShader, rhi::Access::ShaderWrite,
                                            rhi::PipelineStage::ComputeShader,
                                            rhi::Access::ShaderRead | rhi::Access::ShaderWrite);
                }
                context.PipelineBarrier(rhi::PipelineStage::ComputeShader, rhi::Access::ShaderWrite,
                                        rhi::PipelineStage::AllCommands, rhi::Access::MemoryRead);
                return true;
            },
            resources);
        if (!ticket)
            return false;
        if (!m_fastPoseRefresh && m_poseTemplate)
            m_poseTemplate->templateTicket = *ticket;
        if (m_poseTemplate && m_poseTemplate->outputPool.size() < 8u)
            m_poseTemplate->outputPool.push_back({m_output, *ticket});
        m_queue.RecordDispatches(dispatchCount);
        m_queue.RecordUpload(TransferBytes());
        m_submission = *ticket;
        return true;
    }

    bool IsComplete()
    {
        return m_submission.IsValid() && m_queue.IsComplete(m_submission);
    }
    uint64_t Elapsed() const noexcept
    {
        return m_receipt->deviceNanoseconds ? static_cast<uint64_t>(*m_receipt->deviceNanoseconds) : 0u;
    }
    uint64_t TransferBytes() const noexcept
    {
        if (m_fastPoseRefresh)
            return 48u;
        return m_prefix.size() * 16u + m_headers.size() * 16u + m_topPlan->GetByteSize() +
               (m_palette ? m_palette->GetByteSize() : 0u);
    }
    const auto &Output() const noexcept
    {
        return m_output;
    }
    const std::shared_ptr<const RayDevicePoseTemplate> &PoseTemplate() const noexcept
    {
        return m_poseTemplate;
    }
    rhi::SubmissionTicket Submission() const noexcept
    {
        return m_submission;
    }

  private:
    void ReleaseGroups() noexcept
    {
        for (auto group : m_groups)
            m_device.Release(group);
    }

    struct Dispatch
    {
        uint32_t source;
        RayDeformationProgram::Constants constants;
    };
    rhi::Device &m_device;
    rhi::ComputeQueue &m_queue;
    std::shared_ptr<RayDeformationProgram> m_program;
    std::shared_ptr<const rhi::BufferResource> m_meshes, m_plan;
    std::shared_ptr<rhi::BufferResource> m_topPlan, m_output, m_palette;
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> m_sources;
    std::vector<std::shared_ptr<const RenderPoseValue>> m_poseValues;
    std::vector<std::shared_ptr<const rhi::BufferResource>> m_bindPoseVertices;
    std::vector<rhi::BindGroupHandle> m_groups;
    std::vector<std::vector<Dispatch>> m_dispatchStages;
    std::vector<RayGeometryWord> m_prefix;
    std::vector<std::pair<uint32_t, RayGeometryWord>> m_headers;
    std::shared_ptr<const RayDevicePoseTemplate> m_poseTemplate;
    bool m_fastPoseRefresh = false;
    uint32_t m_visibilitySerial = 0;
    std::shared_ptr<rhi::ComputeExecutionReceipt> m_receipt = std::make_shared<rhi::ComputeExecutionReceipt>();
    rhi::SubmissionTicket m_submission;
};
} // namespace infernux::raytracing
