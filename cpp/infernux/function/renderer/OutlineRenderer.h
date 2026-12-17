/**
 * @file OutlineRenderer.h
 * @brief Post-process selection outline renderer (Blender/Unity style)
 *
 * Extracted from InxVkCoreModular during editor/renderer separation.
 * This class owns the pipelines and descriptor resources used by the
 * screen-space selection outline. RenderGraph
 * owns attachment contracts, image layouts and ordering.
 */

#pragma once

#include "FullscreenRenderer.h"
#include "InxRenderStruct.h"
#include "host/RendererBackendHost.h"
#include "rhi/RhiDescriptors.h"
#include "rhi/RhiHandles.h"
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <unordered_set>
#include <vector>

namespace infernux
{

class SceneRenderTarget;

class OutlineRenderer
{
  public:
    OutlineRenderer();
    ~OutlineRenderer();

    OutlineRenderer(const OutlineRenderer &) = delete;
    OutlineRenderer &operator=(const OutlineRenderer &) = delete;

    bool Initialize(rhi::RendererBackendHost *backend, SceneRenderTarget *sceneTarget);
    void Cleanup(bool waitForIdle = true);

    [[nodiscard]] bool IsReady() const noexcept
    {
        return m_resourcesReady;
    }

    void SetOutlineObjectIds(const std::vector<uint64_t> &objectIds)
    {
        m_outlineObjectIds.clear();
        m_outlineObjectIdSet.clear();
        for (uint64_t objectId : objectIds) {
            if (objectId == 0 || m_outlineObjectIdSet.count(objectId) != 0)
                continue;
            m_outlineObjectIds.push_back(objectId);
            m_outlineObjectIdSet.insert(objectId);
        }
    }

    [[nodiscard]] bool HasActiveOutline() const noexcept
    {
        return !m_outlineObjectIds.empty();
    }

    [[nodiscard]] bool IsOutlinedObject(uint64_t objectId) const noexcept
    {
        return objectId != 0 && m_outlineObjectIdSet.count(objectId) != 0;
    }

    void SetOutlineColor(float r, float g, float b, float a) noexcept
    {
        m_outlineColor = glm::vec4(r, g, b, a);
    }

    void SetOutlineColor(const glm::vec4 &color) noexcept
    {
        m_outlineColor = color;
    }

    void SetOutlinePixelWidth(float width) noexcept
    {
        m_outlinePixelWidth = width;
    }

    bool EnsureGraphPipelines(const rhi::GraphicsRenderingSignature &maskSignature,
                              const rhi::GraphicsRenderingSignature &compositeSignature);

    void RecordMaskDraws(rhi::CommandRecordingHandle command, const std::vector<DrawCall> &drawCalls,
                         rhi::BindGroupHandle perViewGroup, rhi::BufferHandle viewGlobalsBuffer);

    void RecordCompositeDraw(rhi::CommandRecordingHandle command, bool writesDisplayRgb);

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;

    std::vector<uint64_t> m_outlineObjectIds;
    std::unordered_set<uint64_t> m_outlineObjectIdSet;
    glm::vec4 m_outlineColor{1.0f, 0.5f, 0.0f, 1.0f};
    float m_outlinePixelWidth = 3.0f;
    bool m_resourcesReady = false;
    bool m_missingShadersReported = false;
};

} // namespace infernux

