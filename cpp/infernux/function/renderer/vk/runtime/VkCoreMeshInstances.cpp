#include "InxVkCoreModular.h"

#include <algorithm>
#include <cstring>

namespace infernux
{

uint32_t InxVkCoreModular::PrepareMeshInstanceStream(const std::vector<SortableDrawCall> &eligibleDraws,
                                                     bool needsInstanceAuxiliary, RenderInstanceHistory *motionHistory,
                                                     uint64_t staticFilteredSequenceKey, uint64_t *uploadedBytes)
{
    ResetPerFrameGpuStreamOffsets();

    const uint32_t frameIndex = m_currentFrame % m_maxFramesInFlight;
    const size_t totalEligible = eligibleDraws.size();
    uint32_t writeBase = m_instanceWriteOffset;
    // InstanceAuxBuffer contents are just as immutable as model matrices for a
    // static, unskinned publication. Keep one uploaded copy in every
    // frame-in-flight buffer instead of excluding Forward/Forward+/GBuffer
    // from the static range cache merely because they consume object identity,
    // layer mask, or transform history.
    const bool staticUnskinnedSequence = staticFilteredSequenceKey != 0 && !motionHistory;
    bool reusedStaticRange = false;
    if (staticUnskinnedSequence) {
        for (const StaticInstanceRange &range : m_staticInstanceRanges) {
            if (range.drawListActivation != m_drawListActivation || range.sequenceKey != staticFilteredSequenceKey ||
                range.frameIndex != frameIndex || range.instanceCount != totalEligible)
                continue;
            const VkBuffer activeInstanceBuffer =
                frameIndex < m_instanceBuffers.size() && m_instanceBuffers[frameIndex].buffer
                    ? m_instanceBuffers[frameIndex].buffer->GetBuffer()
                    : VK_NULL_HANDLE;
            const VkBuffer activeSkinInstanceBuffer =
                frameIndex < m_skinInstanceBuffers.size() && m_skinInstanceBuffers[frameIndex].buffer
                    ? m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()
                    : VK_NULL_HANDLE;
            const VkBuffer activeInstanceAuxBuffer =
                frameIndex < m_instanceAuxBuffers.size() && m_instanceAuxBuffers[frameIndex].buffer
                    ? m_instanceAuxBuffers[frameIndex].buffer->GetBuffer()
                    : VK_NULL_HANDLE;
            if (range.instanceBuffer != activeInstanceBuffer || range.skinInstanceBuffer != activeSkinInstanceBuffer)
                continue;
            if (needsInstanceAuxiliary && range.instanceAuxBuffer != activeInstanceAuxBuffer)
                continue;
            writeBase = range.firstInstance;
            reusedStaticRange = true;
            break;
        }
    }

    if (needsInstanceAuxiliary)
        PrepareInstanceAuxiliary(writeBase + totalEligible);

    if (!reusedStaticRange && totalEligible > 0 && frameIndex < m_instanceBuffers.size()) {
        size_t requiredBoneMatrices = m_skinPaletteWriteOffset;
        if (motionHistory) {
            m_previousMotionScratch.clear();
            m_previousMotionScratch.reserve(totalEligible);
        }
        for (const auto &entry : eligibleDraws) {
            const auto *palette = entry.dc->skinBoneMatrices.get();
            const auto boneCount = palette ? palette->size() : 0;
            requiredBoneMatrices += boneCount;
            if (motionHistory) {
                const auto *previous =
                    motionHistory->Previous(entry.dc->identity, entry.dc->skinContinuity, entry.dc->devicePose);
                m_previousMotionScratch.push_back(previous);
                if (previous && previous->skin.get() != palette)
                    requiredBoneMatrices += boneCount;
            }
        }
        const VkBuffer previousInstanceBuffer =
            m_instanceBuffers[frameIndex].buffer ? m_instanceBuffers[frameIndex].buffer->GetBuffer() : VK_NULL_HANDLE;
        const VkBuffer previousSkinInstanceBuffer =
            frameIndex < m_skinInstanceBuffers.size() && m_skinInstanceBuffers[frameIndex].buffer
                ? m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()
                : VK_NULL_HANDLE;
        const VkBuffer previousSkinPaletteBuffer =
            frameIndex < m_skinPaletteBuffers.size() && m_skinPaletteBuffers[frameIndex].buffer
                ? m_skinPaletteBuffers[frameIndex].buffer->GetBuffer()
                : VK_NULL_HANDLE;

        EnsureInstanceBufferCapacity(frameIndex, writeBase + totalEligible);
        EnsureSkinBuffersCapacity(frameIndex, writeBase + totalEligible, requiredBoneMatrices);
        const bool instanceBufferChanged = m_instanceBuffers[frameIndex].buffer &&
                                           previousInstanceBuffer != m_instanceBuffers[frameIndex].buffer->GetBuffer();
        const bool skinBufferChanged =
            frameIndex < m_skinInstanceBuffers.size() && frameIndex < m_skinPaletteBuffers.size() &&
            ((m_skinInstanceBuffers[frameIndex].buffer &&
              previousSkinInstanceBuffer != m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()) ||
             (m_skinPaletteBuffers[frameIndex].buffer &&
              previousSkinPaletteBuffer != m_skinPaletteBuffers[frameIndex].buffer->GetBuffer()));
        if (instanceBufferChanged || skinBufferChanged)
            (void)PublishGlobalsDescriptorRevision(frameIndex);

        auto &instFrame = m_instanceBuffers[frameIndex];
        auto &skinInstFrame = m_skinInstanceBuffers[frameIndex];
        auto &skinPaletteFrame = m_skinPaletteBuffers[frameIndex];
        bool instanceMatricesWritten = false;
        if (instFrame.buffer) {
            void *mapped = instFrame.mapped;
            if (!mapped) {
                mapped = instFrame.buffer->Map();
                instFrame.mapped = mapped;
            }
            if (mapped) {
                glm::mat4 *matrices = static_cast<glm::mat4 *>(mapped);
                for (size_t i = 0; i < totalEligible; ++i) {
                    if (!eligibleDraws[i].dc->devicePose.value) {
                        matrices[writeBase + i] = eligibleDraws[i].dc->worldMatrix;
                        if (uploadedBytes)
                            *uploadedBytes += sizeof(glm::mat4);
                    }
                }
                instanceMatricesWritten = true;
            }
        }

        bool instanceAuxiliaryWritten = !needsInstanceAuxiliary;
        if (needsInstanceAuxiliary) {
            instanceAuxiliaryWritten = true;
            for (size_t i = 0; i < totalEligible; ++i) {
                const DrawCall &draw = *eligibleDraws[i].dc;
                const uint64_t pickingId = draw.pickingObjectId != 0 ? draw.pickingObjectId : draw.objectId;
                const auto *previous = motionHistory ? m_previousMotionScratch[i] : nullptr;
                GPUInstanceAuxData auxiliary{previous ? previous->model : draw.worldMatrix, PackGPUObjectId(pickingId),
                                             (previous ? kGPUInstanceAuxFlagValidHistory : 0u) |
                                                 (draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows),
                                             draw.layerMask};
                auxiliary.poseIndices.w = draw.surfaceId;
                ApplyDevicePose(auxiliary, draw.devicePose, previous ? &previous->devicePose : nullptr);
                const bool written =
                    WriteInstanceAuxiliary(frameIndex, writeBase + static_cast<uint32_t>(i), auxiliary);
                instanceAuxiliaryWritten &= written;
                if (uploadedBytes && written)
                    *uploadedBytes += sizeof(GPUInstanceAuxData);
            }
        }

        bool skinInstancesWritten = false;
        if (skinInstFrame.buffer && skinPaletteFrame.buffer) {
            auto *skinInstances = static_cast<GPUSkinInstanceData *>(skinInstFrame.mapped);
            if (!skinInstances) {
                skinInstances = static_cast<GPUSkinInstanceData *>(skinInstFrame.buffer->Map());
                skinInstFrame.mapped = skinInstances;
            }
            auto *skinBones = static_cast<glm::mat4 *>(skinPaletteFrame.mapped);
            if (!skinBones) {
                skinBones = static_cast<glm::mat4 *>(skinPaletteFrame.buffer->Map());
                skinPaletteFrame.mapped = skinBones;
            }
            if (skinInstances && skinBones) {
                auto appendPalette = [&](const std::vector<glm::mat4> *palette) {
                    const uint32_t offset = m_skinPaletteWriteOffset;
                    if (!palette || palette->empty())
                        return offset;
                    std::memcpy(&skinBones[offset], palette->data(), palette->size() * sizeof(glm::mat4));
                    if (uploadedBytes)
                        *uploadedBytes += palette->size() * sizeof(glm::mat4);
                    m_skinPaletteWriteOffset += static_cast<uint32_t>(palette->size());
                    return offset;
                };
                auto resolveSkinData = [&](size_t index) {
                    GPUSkinInstanceData skinData{};
                    const auto *palette = eligibleDraws[index].dc->skinBoneMatrices.get();
                    if (!palette || palette->empty())
                        return skinData;

                    skinData.boneCount = static_cast<uint32_t>(palette->size());
                    skinData.flags = kGPUSkinFlagEnabled;
                    if (!motionHistory) {
                        const void *key = static_cast<const void *>(palette);
                        auto cached = m_skinPaletteFrameCache.find(key);
                        if (cached != m_skinPaletteFrameCache.end())
                            return cached->second;
                        skinData.boneOffset = appendPalette(palette);
                        skinData.previousBoneOffset = skinData.boneOffset;
                        m_skinPaletteFrameCache[key] = skinData;
                        return skinData;
                    }

                    skinData.boneOffset = appendPalette(palette);
                    const auto *previous = m_previousMotionScratch[index];
                    skinData.previousBoneOffset = previous && previous->skin.get() != palette
                                                      ? appendPalette(previous->skin.get())
                                                      : skinData.boneOffset;
                    return skinData;
                };

                for (size_t i = 0; i < totalEligible; ++i) {
                    skinInstances[writeBase + i] = resolveSkinData(i);
                }
                if (uploadedBytes)
                    *uploadedBytes += totalEligible * sizeof(GPUSkinInstanceData);
                skinInstancesWritten = true;
            }
        }
        m_instanceWriteOffset += static_cast<uint32_t>(totalEligible);
        if (staticUnskinnedSequence && instanceMatricesWritten && skinInstancesWritten && instanceAuxiliaryWritten) {
            const auto staleRange = std::remove_if(
                m_staticInstanceRanges.begin(), m_staticInstanceRanges.end(), [&](const StaticInstanceRange &range) {
                    return range.drawListActivation == m_drawListActivation &&
                           range.sequenceKey == staticFilteredSequenceKey && range.frameIndex == frameIndex;
                });
            m_staticInstanceRanges.erase(staleRange, m_staticInstanceRanges.end());
            StaticInstanceRange range;
            range.drawListActivation = m_drawListActivation;
            range.sequenceKey = staticFilteredSequenceKey;
            range.frameIndex = frameIndex;
            range.firstInstance = writeBase;
            range.instanceCount = static_cast<uint32_t>(totalEligible);
            range.instanceBuffer = m_instanceBuffers[frameIndex].buffer
                                       ? m_instanceBuffers[frameIndex].buffer->GetBuffer()
                                       : VK_NULL_HANDLE;
            range.skinInstanceBuffer = m_skinInstanceBuffers[frameIndex].buffer
                                           ? m_skinInstanceBuffers[frameIndex].buffer->GetBuffer()
                                           : VK_NULL_HANDLE;
            range.instanceAuxBuffer = m_instanceAuxBuffers[frameIndex].buffer
                                          ? m_instanceAuxBuffers[frameIndex].buffer->GetBuffer()
                                          : VK_NULL_HANDLE;
            range.lastUsedFrame = m_ensureFrameCounter;
            m_staticInstanceRanges.push_back(std::move(range));
        }
    }
    if (reusedStaticRange)
        m_instanceWriteOffset =
            std::max<uint32_t>(m_instanceWriteOffset, writeBase + static_cast<uint32_t>(totalEligible));
    return writeBase;
}

} // namespace infernux
