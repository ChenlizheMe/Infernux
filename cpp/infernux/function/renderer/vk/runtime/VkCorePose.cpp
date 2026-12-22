#include "InxVkCoreModular.h"
#include "SceneMeshVisibility.h"

namespace infernux
{

void InxVkCoreModular::CapturePoseRead(const std::shared_ptr<const RenderPoseValue> &value)
{
    if (!m_framePoseReads.insert(value.get()).second)
        return;
    if (value->models->GetHost().device.GetDeviceId() != m_backend.Device().GetDeviceId())
        throw std::invalid_argument("Renderer pose source belongs to another device");
    RegisterFrameBufferReadDependency(value->ModelsProducerTicket(), rhi::PipelineStage::VertexShader);
    RegisterFrameBufferReadDependency(value->BoundsProducerTicket(), rhi::PipelineStage::VertexShader);
    m_frameSubmission.Retain(std::const_pointer_cast<RenderPoseValue>(value));
    m_frameSubmission.Retain(value->models);
    m_frameSubmission.Retain(value->bounds);
}

void InxVkCoreModular::RetirePoseBindings()
{
    auto &descriptors = m_backend.Device().GetRhiDevice().GetDescriptorManager();
    for (const auto &binding : m_poseGlobalsBindings)
        descriptors.Retire(binding.lease);
    m_poseGlobalsBindings.clear();
    m_framePoseReads.clear();
}

VkDescriptorSet InxVkCoreModular::ResolvePoseGlobalsBinding(VkDescriptorSet base, const RenderPoseBinding &current,
                                                            const RenderPoseBinding &previous,
                                                            const SceneMeshVisibilityFrame *instances,
                                                            VkDeviceSize modelsByteOffset)
{
    if (!current.value && !instances)
        return base;
    const auto &history = previous.value ? previous : current;
    const auto pose = PoseAllocations(current, history);
    for (const auto &entry : m_poseGlobalsBindings)
        if (entry.base == base && entry.pose == pose && entry.instances == instances &&
            entry.modelsByteOffset == modelsByteOffset)
            return entry.lease.set;

    auto &device = m_backend.Device().GetRhiDevice();
    auto &descriptors = device.GetDescriptorManager();
    const auto lease = descriptors.Allocate(m_globalsDescSetLayout, vk::DescriptorArena::FrameTransient);
    if (!lease.IsValid())
        throw std::runtime_error("Failed to allocate resident geometry binding");

    std::array<rhi::BufferHandle, 7> buffers{};
    std::array<VkDeviceSize, 7> bufferByteSizes{};
    if (instances) {
        buffers[1] = instances->GetBuffer(visibility::InstanceModels);
        buffers[2] = instances->GetBuffer(visibility::InstanceSkins);
        buffers[4] = instances->GetBuffer(visibility::InstanceAux);
    }
    vk::SubmissionReads reads;
    VkDeviceSize currentModelsOffset = 0;
    VkDeviceSize historyModelsOffset = 0;
    if (current.value) {
        CapturePoseRead(current.value);
        CapturePoseRead(history.value);
        const auto bindPose = [&](uint32_t binding, const rhi::ComputeBuffer &buffer, rhi::SubmissionTicket ticket) {
            buffers[binding] = buffer.GetBuffer();
            bufferByteSizes[binding] = buffer.GetByteSize();
            reads.Add(ticket, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
        };
        bindPose(1, *current.value->models, current.value->ModelsProducerTicket());
        bindPose(5, *history.value->models, history.value->ModelsProducerTicket());
        bindPose(6, *current.value->bounds, current.value->BoundsProducerTicket());
        if (modelsByteOffset != 0) {
            if (modelsByteOffset >= bufferByteSizes[1])
                throw std::out_of_range("Renderer pose model byte offset exceeds buffer size");
            currentModelsOffset = modelsByteOffset;
            const VkDeviceSize candidateHistoryOffset =
                (history.value == current.value) ? modelsByteOffset
                                                 : static_cast<VkDeviceSize>(history.value->firstModel) * 64ull;
            const VkDeviceSize align =
                std::max<VkDeviceSize>(1, device.GetCapabilities().limits.minStorageBufferOffsetAlignment);
            if (candidateHistoryOffset < bufferByteSizes[5] && (candidateHistoryOffset % align) == 0)
                historyModelsOffset = candidateHistoryOffset;
        }
    }

    std::array<VkCopyDescriptorSet, 7> copies{};
    std::array<VkDescriptorBufferInfo, 7> infos{};
    std::array<VkWriteDescriptorSet, 7> writes{};
    uint32_t copyCount = 0;
    uint32_t writeCount = 0;
    for (uint32_t binding = 0; binding < buffers.size(); ++binding) {
        if (!buffers[binding].IsValid()) {
            auto &copy = copies[copyCount++];
            copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            copy.srcSet = base;
            copy.srcBinding = binding;
            copy.dstSet = lease.set;
            copy.dstBinding = binding;
            copy.descriptorCount = 1;
            continue;
        }
        const VkDeviceSize byteOffset = binding == 1 ? currentModelsOffset : (binding == 5 ? historyModelsOffset : 0);
        infos[binding] = {device.Resolve(buffers[binding]), byteOffset, VK_WHOLE_SIZE};
        auto &write = writes[writeCount++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = lease.set;
        write.dstBinding = binding;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.descriptorCount = 1;
        write.pBufferInfo = &infos[binding];
    }
    vkUpdateDescriptorSets(GetDevice(), writeCount, writes.data(), copyCount, copies.data());
    descriptors.SetUploadSources(lease, reads);
    m_poseGlobalsBindings.push_back({base, pose, instances, modelsByteOffset, lease});
    return lease.set;
}

} // namespace infernux
