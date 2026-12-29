#include "InxVkCoreModular.h"

#include <algorithm>
#include <cstring>

namespace infernux
{

namespace
{
bool HasPreviousSkinPalette(const RenderInstanceHistory::Pose *previous, const std::vector<glm::mat4> *palette)
{
    // The motion shader indexes both palettes using the current bone count.
    return previous && palette && previous->skin && previous->skin.get() != palette &&
           previous->skin->size() == palette->size();
}
} // namespace

uint32_t InxVkCoreModular::PrepareMeshInstanceStream(const std::vector<SortableDrawCall> &eligibleDraws,
                                                     bool needsInstanceAuxiliary, RenderInstanceHistory *motionHistory,
                                                     uint64_t staticFilteredSequenceKey, uint64_t *uploadedBytes)
{
    ResetPerFrameGpuStreamOffsets();

    const uint32_t frameIndex = m_currentFrame % m_maxFramesInFlight;
    const auto &streams = m_instanceStreams[frameIndex];
    // GPU visibility batches use a separate instance stream. Keep direct
    // draws at their sorted offsets, including gaps between direct batches.
    size_t totalEligible = eligibleDraws.size();
    while (totalEligible && eligibleDraws[totalEligible - 1].visibilityBatch != UINT32_MAX)
        --totalEligible;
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
            if (range.instanceBuffer != streams[InstanceStreams::Models].buffer->GetBuffer() ||
                range.skinInstanceBuffer != streams[InstanceStreams::SkinInstances].buffer->GetBuffer())
                continue;
            if (needsInstanceAuxiliary &&
                range.instanceAuxBuffer != streams[InstanceStreams::Auxiliary].buffer->GetBuffer())
                continue;
            writeBase = range.firstInstance;
            reusedStaticRange = true;
            break;
        }
    }

    if (totalEligible > UINT32_MAX - writeBase)
        throw std::length_error("Vulkan instance range exceeds the draw index range");
    const size_t requiredInstances = writeBase + totalEligible;
    if (!reusedStaticRange && totalEligible > 0) {
        size_t requiredBoneMatrices = m_skinPaletteWriteOffset;
        if (motionHistory)
            m_previousMotionScratch.resize(totalEligible);
        for (size_t i = 0; i < totalEligible; ++i) {
            const auto &entry = eligibleDraws[i];
            if (entry.visibilityBatch != UINT32_MAX)
                continue;
            const auto *palette = entry.dc->skinBoneMatrices.get();
            const auto boneCount = palette ? palette->size() : 0;
            size_t copies = 1;
            if (motionHistory) {
                const auto *previous =
                    motionHistory->Previous(entry.dc->identity, entry.dc->skinContinuity, entry.dc->devicePose);
                m_previousMotionScratch[i] = previous;
                if (HasPreviousSkinPalette(previous, palette))
                    ++copies;
            }
            if (boneCount > (UINT32_MAX - requiredBoneMatrices) / copies)
                throw std::length_error("Vulkan skin palette exceeds the bone index range");
            requiredBoneMatrices += copies * boneCount;
        }
        RequireInstanceStreams(frameIndex, {requiredInstances, requiredInstances, requiredBoneMatrices,
                                            needsInstanceAuxiliary ? requiredInstances : 0});

        auto *matrices = static_cast<glm::mat4 *>(streams[InstanceStreams::Models].mapped);
        for (size_t i = 0; i < totalEligible; ++i) {
            if (eligibleDraws[i].visibilityBatch == UINT32_MAX && !eligibleDraws[i].dc->devicePose.value) {
                matrices[writeBase + i] = eligibleDraws[i].dc->worldMatrix;
                if (uploadedBytes)
                    *uploadedBytes += sizeof(glm::mat4);
            }
        }

        if (needsInstanceAuxiliary) {
            auto *auxiliaryData = static_cast<GPUInstanceAuxData *>(streams[InstanceStreams::Auxiliary].mapped);
            for (size_t i = 0; i < totalEligible; ++i) {
                if (eligibleDraws[i].visibilityBatch != UINT32_MAX)
                    continue;
                const DrawCall &draw = *eligibleDraws[i].dc;
                const uint64_t pickingId = draw.pickingObjectId != 0 ? draw.pickingObjectId : draw.objectId;
                const auto *previous = motionHistory ? m_previousMotionScratch[i] : nullptr;
                GPUInstanceAuxData auxiliary{previous ? previous->model : draw.worldMatrix, PackGPUObjectId(pickingId),
                                             (previous ? kGPUInstanceAuxFlagValidHistory : 0u) |
                                                 (draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows),
                                             draw.layerMask};
                auxiliary.poseIndices.w = draw.surfaceId;
                ApplyDevicePose(auxiliary, draw.devicePose, previous ? &previous->devicePose : nullptr);
                auxiliaryData[writeBase + i] = auxiliary;
                if (uploadedBytes)
                    *uploadedBytes += sizeof(GPUInstanceAuxData);
            }
        }

        auto *skinInstances = static_cast<GPUSkinInstanceData *>(streams[InstanceStreams::SkinInstances].mapped);
        auto *skinBones = static_cast<glm::mat4 *>(streams[InstanceStreams::SkinPalette].mapped);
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
            skinData.previousBoneOffset =
                HasPreviousSkinPalette(previous, palette) ? appendPalette(previous->skin.get()) : skinData.boneOffset;
            return skinData;
        };

        for (size_t i = 0; i < totalEligible; ++i) {
            if (eligibleDraws[i].visibilityBatch != UINT32_MAX)
                continue;
            skinInstances[writeBase + i] = resolveSkinData(i);
            if (uploadedBytes)
                *uploadedBytes += sizeof(GPUSkinInstanceData);
        }
        m_instanceWriteOffset = static_cast<uint32_t>(requiredInstances);
        if (staticUnskinnedSequence) {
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
            range.instanceBuffer = streams[InstanceStreams::Models].buffer->GetBuffer();
            range.skinInstanceBuffer = streams[InstanceStreams::SkinInstances].buffer->GetBuffer();
            range.instanceAuxBuffer =
                needsInstanceAuxiliary ? streams[InstanceStreams::Auxiliary].buffer->GetBuffer() : VK_NULL_HANDLE;
            range.lastUsedFrame = m_ensureFrameCounter;
            m_staticInstanceRanges.push_back(std::move(range));
        }
    }
    if (reusedStaticRange)
        m_instanceWriteOffset = std::max(m_instanceWriteOffset, static_cast<uint32_t>(requiredInstances));
    return writeBase;
}

} // namespace infernux
