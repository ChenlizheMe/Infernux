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

    m_globalsDescriptorLeases.resize(m_maxFramesInFlight);
    m_instanceStreams.resize(m_maxFramesInFlight);
    for (uint32_t i = 0; i < m_maxFramesInFlight; ++i) {
        RequireInstanceStreams(i, {INSTANCE_BUFFER_INITIAL_CAPACITY, SKIN_INSTANCE_BUFFER_INITIAL_CAPACITY,
                                   SKIN_PALETTE_BUFFER_INITIAL_CAPACITY, INSTANCE_AUX_BUFFER_INITIAL_CAPACITY});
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
    m_instanceStreams.clear();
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

void InxVkCoreModular::RequireInstanceStreams(uint32_t frameIndex, const InstanceStreams::Counts &counts)
{
    constexpr InstanceStreams::Counts strides{sizeof(glm::mat4), sizeof(GPUSkinInstanceData), sizeof(glm::mat4),
                                              sizeof(GPUInstanceAuxData)};
    // All per-instance streams use the draw's firstInstance. The bone
    // palette has its own cursor. Preallocation after a frame reset copies
    // nothing, while a later view keeps every range already staged.
    const InstanceStreams::Counts live{m_instanceWriteOffset, m_instanceWriteOffset, m_skinPaletteWriteOffset,
                                       m_instanceWriteOffset};
    m_instanceStreams[frameIndex].Require(
        counts, strides, live, [this](size_t bytes) { return m_resourceManager.CreateStorageBuffer(bytes, false); },
        [this, frameIndex](const auto &previous, const auto &next) {
            PublishGlobalsDescriptorRevision(frameIndex, previous, next);
        });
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

    RequireInstanceStreams(frameIndex, {requiredInstances, requiredInstances, 0, requiredInstances});
}

void InxVkCoreModular::PublishGlobalsDescriptorRevision(uint32_t frameIndex, const InstanceStreams::Streams &previous,
                                                        const InstanceStreams::Streams &streams)
{
    VkDevice device = GetDevice();
    const auto &instances = streams[InstanceStreams::Models];
    const auto &skinInstances = streams[InstanceStreams::SkinInstances];
    const auto &skinPalette = streams[InstanceStreams::SkinPalette];
    const auto &instanceAux = streams[InstanceStreams::Auxiliary];

    auto &descriptorManager = m_backend.Device().GetRhiDevice().GetDescriptorManager();
    const auto replacement = descriptorManager.Allocate(m_globalsDescSetLayout, vk::DescriptorArena::Persistent);
    if (!replacement.IsValid())
        throw std::runtime_error("Failed to allocate Vulkan instance stream descriptor revision");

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
    if (retired.IsValid()) {
        // Already recorded views keep the buffers referenced by their descriptor copies.
        try {
            m_deletionQueue.Retire([previous] {});
        } catch (...) {
            descriptorManager.Retire(replacement);
            throw;
        }
    }
    m_globalsDescriptorLeases[frameIndex] = replacement;
    descriptorManager.Retire(retired);
}

} // namespace infernux
