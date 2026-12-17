#include "SceneRenderTarget.h"
#include "rhi/GpuRetirementQueue.h"
#include "host/RendererBackendHost.h"
#include "rhi/RhiRenderTexture.h"

#include <atomic>
#include <core/log/InxLog.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernux
{

SceneRenderTarget::SceneRenderTarget(rhi::RendererBackendHost *backend) : m_backend(backend)
{
}

SceneRenderTarget::~SceneRenderTarget()
{
    Cleanup();
}

bool SceneRenderTarget::Initialize(uint32_t width, uint32_t height, rhi::FilterMode filter)
{
    if (!m_backend || width == 0 || height == 0 || HasOwnedResources()) {
        INXLOG_ERROR("SceneRenderTarget requires a backend, an empty target, and positive dimensions");
        return false;
    }
    m_width = width;
    m_height = height;
    try {
        auto &device = m_backend->GetRhiDevice();
        static std::atomic<uint64_t> nextIdentity{1};
        const auto identity = "view-target/" + std::to_string(nextIdentity.fetch_add(1));
        rhi::RenderTextureDesc description;
        description.width = width;
        description.height = height;
        description.filter = filter;
        description.colorFormat = rhi::PixelFormat::RGBA16SFloat;
        const auto depthFormat = m_backend->FindSampledDepthFormat();
        if (depthFormat == rhi::PixelFormat::Undefined)
            throw std::runtime_error("No depth format supports attachment and sampled-image usage");
        description.depthFormat = depthFormat;
        description.sampledDepth = true;
        description.samples = m_msaaSamples;
        m_attachments = rhi::RenderTexture(device, identity, description).Acquire();

        rhi::RenderTextureDesc outline;
        outline.width = width;
        outline.height = height;
        m_outlineAttachments = rhi::RenderTexture(device, identity + "/outline", outline).Acquire();

        m_backend->InitializeSceneRenderTargetAttachments(*m_attachments, *m_outlineAttachments);
        m_imguiTextureId = m_backend->RegisterImGuiSceneTargetTexture(*m_attachments->sampledColor);
        if (m_imguiTextureId == 0)
            throw std::runtime_error("Failed to register ImGui descriptor for scene render target");
        m_isInitialized = true;
        return true;
    } catch (const std::exception &error) {
        INXLOG_ERROR("SceneRenderTarget initialization failed: ", error.what());
        CleanupResources();
        return false;
    }
}

void SceneRenderTarget::BindAttachments(std::shared_ptr<const rhi::RenderTextureGeneration> attachments)
{
    if (!m_backend || m_imguiTextureId != 0 || m_outlineAttachments || !attachments || !attachments->depth ||
        attachments->color->GetTexture().Device() != m_backend->GetDeviceId())
        throw std::invalid_argument("Camera output must be a depth-equipped RenderTexture on the view device");
    ClearBorrowedState();
    m_attachments = std::move(attachments);
    m_width = m_attachments->width;
    m_height = m_attachments->height;
    m_msaaSamples = m_attachments->description.samples;
    m_isInitialized = true;
}

rhi::PixelFormat SceneRenderTarget::GetColorFormat() const
{
    return m_attachments ? m_attachments->description.colorFormat : rhi::PixelFormat::RGBA16SFloat;
}

rhi::FilterMode SceneRenderTarget::GetFilterMode() const
{
    return m_attachments ? m_attachments->description.filter : rhi::FilterMode::Linear;
}

rhi::PixelFormat SceneRenderTarget::GetDepthFormat() const
{
    return m_attachments ? m_attachments->description.depthFormat
                         : (m_backend ? m_backend->FindSampledDepthFormat() : rhi::PixelFormat::D32SFloat);
}

uint64_t SceneRenderTarget::GetResidentBytes() const
{
    return (m_attachments ? m_attachments->GetResidentBytes() : 0) +
           (m_outlineAttachments ? m_outlineAttachments->GetResidentBytes() : 0);
}

uint64_t SceneRenderTarget::GetMsaaColorResidentBytes() const
{
    return m_attachments && m_attachments->multisampleColor ? m_attachments->multisampleColor->GetResidentBytes() : 0;
}

void SceneRenderTarget::SetDisplayEncoded(bool encoded)
{
    m_displayEncoded = encoded;
    SetRecordingDisplayEncoded(encoded);
}

void SceneRenderTarget::SetRecordingDisplayEncoded(bool encoded)
{
    if (m_backend && m_imguiTextureId != 0)
        m_backend->SetImGuiSceneTargetLinearColor(m_imguiTextureId, !encoded);
}

void SceneRenderTarget::RestoreDisplayEncoding()
{
    SetRecordingDisplayEncoded(m_displayEncoded);
}

void SceneRenderTarget::ClearBorrowedState()
{
    m_displayEncoded = false;
    m_imguiTextureId = 0;
    m_width = 0;
    m_height = 0;
    m_isInitialized = false;
}

void SceneRenderTarget::CleanupResources()
{
    if (m_backend && m_imguiTextureId != 0)
        m_backend->UnregisterImGuiSceneTargetTexture(m_imguiTextureId);
    m_outlineAttachments.reset();
    m_attachments.reset();
    ClearBorrowedState();
}

bool SceneRenderTarget::HasOwnedResources() const noexcept
{
    return m_imguiTextureId != 0 || m_attachments || m_outlineAttachments;
}

void SceneRenderTarget::RetireResourcesAfter(GpuRetirementQueue &retirementQueue,
                                             rhi::SubmissionSerial retirementSerial)
{
    if (HasOwnedResources()) {
        auto *backend = m_backend;
        retirementQueue.RetireAfter(retirementSerial,
                                    [backend, textureId = m_imguiTextureId, attachments = std::move(m_attachments),
                                     outline = std::move(m_outlineAttachments)]() mutable {
                                        if (backend && textureId != 0)
                                            backend->UnregisterImGuiSceneTargetTexture(textureId);
                                        outline.reset();
                                        attachments.reset();
                                    });
    }
    ClearBorrowedState();
}

void SceneRenderTarget::Cleanup()
{
    if (m_backend && m_backend->HasValidDevice() && HasOwnedResources()) {
        if (m_imguiTextureId != 0 && !m_backend->IsShuttingDown()) {
            m_backend->WaitForPresentation();
            m_backend->WaitDeviceIdle();
        }
        CleanupResources();
    }
}

} // namespace infernux

