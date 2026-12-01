/**
 * @file VkCoreGlobals.cpp
 * @brief InxVkCoreModular — Engine globals UBO (set 2, binding 0)
 *
 * Split from InxVkCoreModular.cpp for maintainability.
 * Owns frame time and shared instance descriptors. Camera UBOs belong to RenderViews.
 */

#include "InxError.h"
#include "InxVkCoreModular.h"

#include <function/renderer/vk/runtime/shader/ShaderProgram.h>

#include <cstring>

namespace infernux
{

// ============================================================================
// Public API
// ============================================================================

void InxVkCoreModular::StageGlobals(const EngineGlobalsUBO &globals)
{
    m_stagedGlobals = globals;
}

rhi::BindGroupHandle InxVkCoreModular::ResolveViewGlobalsBinding(vk::ViewGlobalsBinding &view)
{
    const uint32_t frameIndex = GetCurrentFrameSlot();
    const auto &source = m_globalsDescriptorLeases[frameIndex];
    if (view.instanceSourceLeaseId == source.id && view.group.IsValid())
        return view.group;

    auto &device = m_backend.Device().GetRhiDevice();
    auto &descriptors = device.GetDescriptorManager();
    const auto replacement = descriptors.Allocate(m_globalsDescSetLayout, vk::DescriptorArena::ViewPersistent);
    if (!replacement.IsValid())
        throw std::runtime_error("Failed to allocate camera-local globals descriptor");

    VkDescriptorBufferInfo buffer{device.Resolve(view.buffer), 0, sizeof(EngineGlobalsUBO)};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = replacement.set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &buffer;
    std::array<VkCopyDescriptorSet, 6> copies{};
    for (uint32_t index = 0; index < copies.size(); ++index) {
        auto &copy = copies[index];
        copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copy.srcSet = source.set;
        copy.srcBinding = index + 1;
        copy.dstSet = replacement.set;
        copy.dstBinding = index + 1;
        copy.descriptorCount = 1;
    }
    vkUpdateDescriptorSets(GetDevice(), 1, &write, static_cast<uint32_t>(copies.size()), copies.data());
    device.Release(view.group);
    descriptors.Retire(view.descriptor);
    view.descriptor = replacement;
    view.group = device.RegisterBindGroup(replacement.set);
    view.instanceSourceLeaseId = source.id;
    return view.group;
}

// ============================================================================
// Descriptor resources (layout + pool + sets)
// ============================================================================

bool InxVkCoreModular::CreateGlobalsDescriptorResources()
{
    VkDevice device = GetDevice();
    if (device == VK_NULL_HANDLE)
        return false;

    // One geometry ABI: globals, models, skin metadata/palettes, instance
    // identity, previous device models and final mesh bounds.
    std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
    for (uint32_t index = 0; index < bindings.size(); ++index) {
        bindings[index].binding = index;
        bindings[index].descriptorType =
            index == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[index].descriptorCount = 1;
        bindings[index].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | (index == 0 ? VK_SHADER_STAGE_FRAGMENT_BIT : 0u);
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_globalsDescSetLayout) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create globals descriptor set layout");
        return false;
    }

    // Publish to ShaderProgram so all pipelines pick up the shared layout at set 2
    ShaderProgram::SetGlobalsDescSetLayout(m_globalsDescSetLayout);
    m_globalsBindingLayout = m_backend.Device().GetRhiDevice().RegisterBindingLayout(m_globalsDescSetLayout);

    auto &descriptorManager = m_backend.Device().GetRhiDevice().GetDescriptorManager();
    m_globalsDescriptorLeases.resize(m_maxFramesInFlight);
    m_globalsDescSets.resize(m_maxFramesInFlight, VK_NULL_HANDLE);

    // These sets publish only the shared instance streams. Binding 0 is
    // supplied by each view when copying this revision into its own set.
    m_instanceBuffers.resize(m_maxFramesInFlight);
    m_skinInstanceBuffers.resize(m_maxFramesInFlight);
    m_skinPaletteBuffers.resize(m_maxFramesInFlight);
    m_instanceAuxBuffers.resize(m_maxFramesInFlight);
    for (size_t i = 0; i < m_maxFramesInFlight; ++i) {
        // Create initial instance buffer for this frame
        const VkDeviceSize initialBytes = INSTANCE_BUFFER_INITIAL_CAPACITY * sizeof(glm::mat4);
        m_instanceBuffers[i].buffer = m_resourceManager.CreateStorageBuffer(initialBytes, /*deviceLocal=*/false);
        m_instanceBuffers[i].capacity = INSTANCE_BUFFER_INITIAL_CAPACITY;

        const VkDeviceSize skinInstanceBytes = SKIN_INSTANCE_BUFFER_INITIAL_CAPACITY * sizeof(GPUSkinInstanceData);
        m_skinInstanceBuffers[i].buffer =
            m_resourceManager.CreateStorageBuffer(skinInstanceBytes, /*deviceLocal=*/false);
        m_skinInstanceBuffers[i].capacity = SKIN_INSTANCE_BUFFER_INITIAL_CAPACITY;

        const VkDeviceSize skinPaletteBytes = SKIN_PALETTE_BUFFER_INITIAL_CAPACITY * sizeof(glm::mat4);
        m_skinPaletteBuffers[i].buffer = m_resourceManager.CreateStorageBuffer(skinPaletteBytes, /*deviceLocal=*/false);
        m_skinPaletteBuffers[i].capacity = SKIN_PALETTE_BUFFER_INITIAL_CAPACITY;

        const VkDeviceSize instanceAuxBytes = INSTANCE_AUX_BUFFER_INITIAL_CAPACITY * sizeof(GPUInstanceAuxData);
        m_instanceAuxBuffers[i].buffer = m_resourceManager.CreateStorageBuffer(instanceAuxBytes, /*deviceLocal=*/false);
        m_instanceAuxBuffers[i].capacity = INSTANCE_AUX_BUFFER_INITIAL_CAPACITY;

        if (!m_instanceBuffers[i].buffer || !m_skinInstanceBuffers[i].buffer || !m_skinPaletteBuffers[i].buffer ||
            !m_instanceAuxBuffers[i].buffer) {
            INXLOG_ERROR("Failed to create globals SSBOs for frame ", i);
            return false;
        }

        m_instanceBuffers[i].mapped = m_instanceBuffers[i].buffer->Map();
        m_skinInstanceBuffers[i].mapped = m_skinInstanceBuffers[i].buffer->Map();
        m_skinPaletteBuffers[i].mapped = m_skinPaletteBuffers[i].buffer->Map();
        m_instanceAuxBuffers[i].mapped = m_instanceAuxBuffers[i].buffer->Map();

        if (!PublishGlobalsDescriptorRevision(static_cast<uint32_t>(i)))
            return false;
    }

    INXLOG_INFO("Created globals descriptor set layout, pool, and ", m_maxFramesInFlight,
                " sets (set 2) with instance, skinning, and optional auxiliary SSBOs");
    return true;
}

void InxVkCoreModular::DestroyGlobalsDescriptorResources()
{
    VkDevice device = GetDevice();
    if (device == VK_NULL_HANDLE)
        return;

    RetirePoseBindings();
    m_instanceBuffers.clear();
    m_skinInstanceBuffers.clear();
    m_skinPaletteBuffers.clear();
    m_instanceAuxBuffers.clear();
    m_globalsDescSets.clear();
    auto &descriptorManager = m_backend.Device().GetRhiDevice().GetDescriptorManager();
    for (const auto &lease : m_globalsDescriptorLeases)
        descriptorManager.Retire(lease);
    m_globalsDescriptorLeases.clear();
    if (m_globalsBindingLayout.IsValid() && m_backend.Device().HasRhiDevice()) {
        m_backend.Device().GetRhiDevice().Release(m_globalsBindingLayout);
    }
    m_globalsBindingLayout = {};
    if (m_globalsDescSetLayout != VK_NULL_HANDLE) {
        ShaderProgram::SetGlobalsDescSetLayout(VK_NULL_HANDLE);
        vkDestroyDescriptorSetLayout(device, m_globalsDescSetLayout, nullptr);
        m_globalsDescSetLayout = VK_NULL_HANDLE;
    }
}

// ============================================================================
// Instance buffer management
// ============================================================================

void InxVkCoreModular::EnsureInstanceBufferCapacity(uint32_t frameIndex, size_t instanceCount)
{
    if (frameIndex >= m_instanceBuffers.size())
        return;

    auto &frame = m_instanceBuffers[frameIndex];
    if (frame.capacity >= instanceCount && frame.buffer) {
        if (!frame.mapped) {
            frame.mapped = frame.buffer->Map();
        }
        return;
    }

    std::unique_ptr<vk::VkBufferHandle> oldBuffer = std::move(frame.buffer);
    void *oldMapped = frame.mapped;
    frame.mapped = nullptr;

    // Grow to next power-of-two that fits
    size_t newCapacity = frame.capacity > 0 ? frame.capacity : INSTANCE_BUFFER_INITIAL_CAPACITY;
    while (newCapacity < instanceCount)
        newCapacity *= 2;

    const VkDeviceSize newBytes = newCapacity * sizeof(glm::mat4);
    auto newBuffer = m_resourceManager.CreateStorageBuffer(newBytes, /*deviceLocal=*/false);
    if (!newBuffer) {
        INXLOG_ERROR("Failed to grow instance buffer to ", newCapacity, " instances (", newBytes, " bytes)");
        frame.buffer = std::move(oldBuffer);
        frame.mapped = oldMapped;
        return;
    }

    void *newMapped = newBuffer->Map();

    // Preserve existing data written earlier in this frame
    if (oldMapped && newMapped && m_instanceWriteOffset > 0) {
        std::memcpy(newMapped, oldMapped, m_instanceWriteOffset * sizeof(glm::mat4));
    }

    frame.buffer = std::move(newBuffer);
    frame.capacity = newCapacity;
    frame.mapped = newMapped;

    // Defer updating the instance descriptor set until recording is complete.
    // This function can run with the set already bound in a command buffer.
    // PreallocateInstances() publishes a descriptor revision only when the
    // backing buffer actually changes.

    // Old instance buffers may still be referenced by commands already
    // recorded earlier in this same command buffer. Defer final destruction
    // until the submission retirement queue says all in-flight use is complete.
    if (oldBuffer) {
        auto retiredBuffer = std::shared_ptr<vk::VkBufferHandle>(oldBuffer.release());
        m_deletionQueue.Retire([retiredBuffer]() mutable { retiredBuffer.reset(); });
    }
}

void InxVkCoreModular::EnsureSkinBuffersCapacity(uint32_t frameIndex, size_t skinInstanceCount, size_t boneMatrixCount)
{
    if (frameIndex >= m_skinInstanceBuffers.size() || frameIndex >= m_skinPaletteBuffers.size())
        return;

    auto growBuffer = [&](SkinBufferFrame &frame, size_t requiredCount, size_t initialCapacity, size_t elementSize,
                          const char *label) {
        if (frame.capacity >= requiredCount && frame.buffer) {
            if (!frame.mapped)
                frame.mapped = frame.buffer->Map();
            return;
        }

        std::unique_ptr<vk::VkBufferHandle> oldBuffer = std::move(frame.buffer);
        void *oldMapped = frame.mapped;
        frame.mapped = nullptr;

        size_t newCapacity = frame.capacity > 0 ? static_cast<size_t>(frame.capacity) : initialCapacity;
        while (newCapacity < requiredCount)
            newCapacity *= 2;

        auto newBuffer =
            m_resourceManager.CreateStorageBuffer(static_cast<VkDeviceSize>(newCapacity * elementSize), false);
        if (!newBuffer) {
            INXLOG_ERROR("Failed to grow ", label, " buffer to ", newCapacity, " elements");
            frame.buffer = std::move(oldBuffer);
            frame.mapped = oldMapped;
            return;
        }

        void *newMapped = newBuffer->Map();
        if (oldMapped && newMapped) {
            const size_t preserved =
                std::min(static_cast<size_t>(frame.capacity), requiredCount) * static_cast<size_t>(elementSize);
            std::memcpy(newMapped, oldMapped, preserved);
        }

        frame.buffer = std::move(newBuffer);
        frame.capacity = static_cast<VkDeviceSize>(newCapacity);
        frame.mapped = newMapped;

        if (oldBuffer) {
            auto retiredBuffer = std::shared_ptr<vk::VkBufferHandle>(oldBuffer.release());
            m_deletionQueue.Retire([retiredBuffer]() mutable { retiredBuffer.reset(); });
        }
    };

    growBuffer(m_skinInstanceBuffers[frameIndex], skinInstanceCount, SKIN_INSTANCE_BUFFER_INITIAL_CAPACITY,
               sizeof(GPUSkinInstanceData), "skin instance");
    growBuffer(m_skinPaletteBuffers[frameIndex], boneMatrixCount, SKIN_PALETTE_BUFFER_INITIAL_CAPACITY,
               sizeof(glm::mat4), "skin palette");
}

void InxVkCoreModular::EnsureInstanceAuxBufferCapacity(uint32_t frameIndex, size_t instanceCount)
{
    if (frameIndex >= m_instanceAuxBuffers.size())
        return;

    auto &frame = m_instanceAuxBuffers[frameIndex];
    if (frame.capacity >= instanceCount && frame.buffer) {
        if (!frame.mapped)
            frame.mapped = frame.buffer->Map();
        return;
    }

    std::unique_ptr<vk::VkBufferHandle> oldBuffer = std::move(frame.buffer);
    void *oldMapped = frame.mapped;
    frame.mapped = nullptr;
    size_t newCapacity =
        frame.capacity > 0 ? static_cast<size_t>(frame.capacity) : INSTANCE_AUX_BUFFER_INITIAL_CAPACITY;
    while (newCapacity < instanceCount)
        newCapacity *= 2;

    auto newBuffer =
        m_resourceManager.CreateStorageBuffer(newCapacity * sizeof(GPUInstanceAuxData), /*deviceLocal=*/false);
    if (!newBuffer) {
        INXLOG_ERROR("Failed to grow instance auxiliary buffer to ", newCapacity, " instances");
        frame.buffer = std::move(oldBuffer);
        frame.mapped = oldMapped;
        return;
    }

    void *newMapped = newBuffer->Map();
    if (oldMapped && newMapped && frame.capacity > 0)
        std::memcpy(newMapped, oldMapped, static_cast<size_t>(frame.capacity) * sizeof(GPUInstanceAuxData));

    frame.buffer = std::move(newBuffer);
    frame.capacity = static_cast<VkDeviceSize>(newCapacity);
    frame.mapped = newMapped;

    if (oldBuffer) {
        auto retiredBuffer = std::shared_ptr<vk::VkBufferHandle>(oldBuffer.release());
        m_deletionQueue.Retire([retiredBuffer]() mutable { retiredBuffer.reset(); });
    }
}

void InxVkCoreModular::ResetPerFrameGpuStreamOffsets()
{
    // m_currentFrame is only the reusable frame-slot index. Comparing against
    // it leaves offsets untouched whenever that slot comes around again,
    // causing model matrices from later frames to be appended indefinitely
    // and eventually read through the wrong instance range. The ensure frame
    // is monotonic and identifies the actual engine frame.
    if (m_lastInstanceFrame != m_ensureFrameCounter) {
        m_instanceWriteOffset = 0;
        m_skinPaletteWriteOffset = 0;
        m_skinPaletteFrameCache.clear();
        m_lastInstanceFrame = m_ensureFrameCounter;
    }
}

void InxVkCoreModular::PreallocateInstances(size_t requiredInstances)
{
    const uint32_t frameIndex = m_currentFrame % m_maxFramesInFlight;

    ResetPerFrameGpuStreamOffsets();

    if (requiredInstances == 0)
        return;

    const VkBuffer previousInstanceBuffer =
        m_instanceBuffers[frameIndex].buffer ? m_instanceBuffers[frameIndex].buffer->GetBuffer() : VK_NULL_HANDLE;
    const VkBuffer previousSkinInstanceBuffer = m_skinInstanceBuffers[frameIndex].buffer
                                                    ? m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()
                                                    : VK_NULL_HANDLE;
    const VkBuffer previousSkinPaletteBuffer =
        m_skinPaletteBuffers[frameIndex].buffer ? m_skinPaletteBuffers[frameIndex].buffer->GetBuffer() : VK_NULL_HANDLE;
    const VkBuffer previousInstanceAuxBuffer =
        m_instanceAuxBuffers[frameIndex].buffer ? m_instanceAuxBuffers[frameIndex].buffer->GetBuffer() : VK_NULL_HANDLE;

    EnsureInstanceBufferCapacity(frameIndex, requiredInstances);
    EnsureSkinBuffersCapacity(frameIndex, requiredInstances, SKIN_PALETTE_BUFFER_INITIAL_CAPACITY);
    EnsureInstanceAuxBufferCapacity(frameIndex, requiredInstances);

    // Descriptor sets may also be referenced by asynchronous preview command
    // buffers. Even rewriting an identical binding invalidates those recorded
    // commands, so only publish a descriptor revision when storage changed.
    const bool instanceChanged = m_instanceBuffers[frameIndex].buffer &&
                                 previousInstanceBuffer != m_instanceBuffers[frameIndex].buffer->GetBuffer();
    const bool skinChanged = (m_skinInstanceBuffers[frameIndex].buffer &&
                              previousSkinInstanceBuffer != m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()) ||
                             (m_skinPaletteBuffers[frameIndex].buffer &&
                              previousSkinPaletteBuffer != m_skinPaletteBuffers[frameIndex].buffer->GetBuffer());
    const bool instanceAuxChanged = m_instanceAuxBuffers[frameIndex].buffer &&
                                    previousInstanceAuxBuffer != m_instanceAuxBuffers[frameIndex].buffer->GetBuffer();
    if (instanceChanged || skinChanged || instanceAuxChanged)
        (void)PublishGlobalsDescriptorRevision(frameIndex);
}

void InxVkCoreModular::UpdateInstanceBufferDescriptor(uint32_t frameIndex)
{
    (void)PublishGlobalsDescriptorRevision(frameIndex);
}

bool InxVkCoreModular::PublishGlobalsDescriptorRevision(uint32_t frameIndex)
{
    VkDevice device = GetDevice();
    if (device == VK_NULL_HANDLE || m_globalsDescSetLayout == VK_NULL_HANDLE ||
        frameIndex >= m_globalsDescSets.size() || frameIndex >= m_globalsDescriptorLeases.size() ||
        frameIndex >= m_instanceBuffers.size() || frameIndex >= m_skinInstanceBuffers.size() ||
        frameIndex >= m_skinPaletteBuffers.size() || frameIndex >= m_instanceAuxBuffers.size())
        return false;

    const auto &instances = m_instanceBuffers[frameIndex];
    const auto &skinInstances = m_skinInstanceBuffers[frameIndex];
    const auto &skinPalette = m_skinPaletteBuffers[frameIndex];
    const auto &instanceAux = m_instanceAuxBuffers[frameIndex];
    if (!instances.buffer || !skinInstances.buffer || !skinPalette.buffer || !instanceAux.buffer)
        return false;

    auto &descriptorManager = m_backend.Device().GetRhiDevice().GetDescriptorManager();
    const auto replacement = descriptorManager.Allocate(m_globalsDescSetLayout, vk::DescriptorArena::Persistent);
    if (!replacement.IsValid()) {
        INXLOG_ERROR("Failed to allocate globals descriptor revision for frame ", frameIndex);
        return false;
    }

    const std::array<VkDescriptorBufferInfo, 6> bufferInfos{{{instances.buffer->GetBuffer(), 0, VK_WHOLE_SIZE},
                                                             {skinInstances.buffer->GetBuffer(), 0, VK_WHOLE_SIZE},
                                                             {skinPalette.buffer->GetBuffer(), 0, VK_WHOLE_SIZE},
                                                             {instanceAux.buffer->GetBuffer(), 0, VK_WHOLE_SIZE},
                                                             {instances.buffer->GetBuffer(), 0, VK_WHOLE_SIZE},
                                                             {instances.buffer->GetBuffer(), 0, VK_WHOLE_SIZE}}};
    std::array<VkWriteDescriptorSet, 6> writes{};
    for (uint32_t index = 0; index < writes.size(); ++index) {
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = replacement.set;
        writes[index].dstBinding = index + 1;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[index].descriptorCount = 1;
        writes[index].pBufferInfo = &bufferInfos[index];
    }
    vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    const auto retired = m_globalsDescriptorLeases[frameIndex];
    m_globalsDescriptorLeases[frameIndex] = replacement;
    m_globalsDescSets[frameIndex] = replacement.set;
    descriptorManager.Retire(retired);
    return true;
}

void InxVkCoreModular::UpdateInstanceAuxBufferDescriptor(uint32_t frameIndex)
{
    (void)PublishGlobalsDescriptorRevision(frameIndex);
}

void InxVkCoreModular::PrepareInstanceAuxiliary(size_t totalInstances)
{
    if (totalInstances == 0)
        return;

    const uint32_t frameIndex = m_currentFrame % m_maxFramesInFlight;

    const VkBuffer previousBuffer = frameIndex < m_instanceAuxBuffers.size() && m_instanceAuxBuffers[frameIndex].buffer
                                        ? m_instanceAuxBuffers[frameIndex].buffer->GetBuffer()
                                        : VK_NULL_HANDLE;
    EnsureInstanceAuxBufferCapacity(frameIndex, totalInstances);
    if (frameIndex < m_instanceAuxBuffers.size() && m_instanceAuxBuffers[frameIndex].buffer &&
        previousBuffer != m_instanceAuxBuffers[frameIndex].buffer->GetBuffer())
        UpdateInstanceAuxBufferDescriptor(frameIndex);
}

bool InxVkCoreModular::WriteInstanceAuxiliary(uint32_t frameIndex, uint32_t instanceIndex,
                                              const GPUInstanceAuxData &auxiliary)
{
    if (frameIndex >= m_instanceAuxBuffers.size())
        return false;

    auto &frame = m_instanceAuxBuffers[frameIndex];
    if (!frame.buffer || frame.capacity <= instanceIndex)
        return false;
    if (!frame.mapped)
        frame.mapped = frame.buffer->Map();
    if (!frame.mapped)
        return false;

    static_cast<GPUInstanceAuxData *>(frame.mapped)[instanceIndex] = auxiliary;
    return true;
}

} // namespace infernux
