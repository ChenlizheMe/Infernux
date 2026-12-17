/// Desktop backend entry point.
///
/// This translation unit is the only place where the engine's rhi::Backend
/// requests become Vulkan objects. The engine core includes none of the
/// headers used here; the Web Player provides the same rhi::CreateBackend
/// symbol from its WebGPU backend module.

#include <function/renderer/rhi/RhiBackend.h>
#include <function/renderer/host/NeutralRenderHost.h>
#include <function/renderer/vk/VkTypes.h>
#include <function/renderer/vk/VulkanBackendContext.h>
#include <function/renderer/vk/VulkanWindowExtensions.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include "InxVkCoreModular.h"
#include "VulkanGraphicsQueue.h"
#include "VulkanPresentation.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace infernux
{
namespace
{

/// Validation is a property of how the backend library was built, so the engine
/// does not pass a Vulkan-specific switch through the neutral backend contract.
[[nodiscard]] constexpr bool ValidationEnabled() noexcept
{
#if defined(INFERNUX_VULKAN_VALIDATION_LAYERS) && INFERNUX_VULKAN_VALIDATION_LAYERS
    return true;
#else
    return false;
#endif
}

class EngineVulkanBackend final : public rhi::Backend
{
  public:
    EngineVulkanBackend() : m_context(std::make_unique<vk::VulkanBackendContext>()) {}
    ~EngineVulkanBackend() override = default;

    [[nodiscard]] bool Initialize(const rhi::BackendInit &init) override
    {
        // DeviceConfig keeps raw pointers, so the strings must outlive the
        // instance/device creation and subsequent adapter refresh.
        m_applicationName = init.applicationName;
        m_engineName = init.engineName;
        m_pipelineCacheDirectory = init.pipelineCacheDirectory;

        vk::DeviceConfig config;
        config.presentation = init.nativeWindow != nullptr;
        config.pipelineCacheDirectory = m_pipelineCacheDirectory;
        config.appName = m_applicationName.c_str();
        config.engineName = m_engineName.c_str();
        config.enableValidationLayers = ValidationEnabled();
        if (config.presentation) {
            config.windowInstanceExtensions = vk::GetVulkanWindowInstanceExtensions();
            if (config.windowInstanceExtensions.empty()) {
                INXLOG_ERROR("Vulkan backend could not resolve the window instance extensions");
                return false;
            }
        }

        if (!m_context->InitializeInstance(config))
            return false;

        if (config.presentation) {
            if (!m_context->CreateWindowSurface(static_cast<SDL_Window *>(init.nativeWindow))) {
                INXLOG_ERROR("Vulkan backend could not create the presentation surface");
                return false;
            }
        }

        if (!m_context->InitializeDevice(config.presentation ? m_context->Device().GetSurface() : VK_NULL_HANDLE,
                                         init.framesInFlight))
            return false;

        if (config.presentation)
            m_context->Device().SetExternalSurface(m_context->Device().GetSurface());
        m_graphicsQueue = std::make_unique<vk::VulkanGraphicsQueue>(*m_context, std::max(1u, init.framesInFlight));
        if (!m_graphicsQueue->Initialize())
            return false;
        return true;
    }

    [[nodiscard]] bool RecreateSurface(void *nativeWindow) override
    {
        if (!nativeWindow || !m_context->Device().IsValid())
            return false;
        return m_context->RecreateWindowSurface(static_cast<SDL_Window *>(nativeWindow));
    }

    void ReleaseSurface() override
    {
        if (m_context)
            m_context->ReleaseWindowSurface();
    }

    [[nodiscard]] bool InitializeCompute(const rhi::ComputeBackendInit &init) override
    {
        rhi::BackendInit backendInit;
        backendInit.pipelineCacheDirectory = init.pipelineCacheDirectory;
        backendInit.framesInFlight = 0;
        return Initialize(backendInit);
    }

    [[nodiscard]] rhi::Device &GetDevice() override
    {
        return m_context->Device().GetRhiDevice();
    }

    [[nodiscard]] std::unique_ptr<rhi::RenderHost> CreateRenderHost(int framesInFlight) override
    {
        (void)framesInFlight;
        auto host = std::make_unique<NeutralRenderHost>(*this, [this] { m_context->Device().WaitIdle(); });
        if (!host->Initialize())
            return nullptr;
        return host;
    }

    [[nodiscard]] std::unique_ptr<rhi::Presentation> CreatePresentation() override
    {
        return std::make_unique<vk::VulkanPresentation>(*m_context);
    }

    [[nodiscard]] std::unique_ptr<rhi::RendererBackendHost> CreateEditorRenderHost(int framesInFlight) override
    {
        return std::make_unique<InxVkCoreModular>(*m_context, framesInFlight);
    }

    [[nodiscard]] bool IsInitialized() const noexcept override
    {
        return m_context->IsInitialized();
    }
    [[nodiscard]] GpuResidencySnapshot GetGpuResidencySnapshot() const override
    {
        return m_context->GetGpuResidencySnapshot();
    }
    [[nodiscard]] std::unique_ptr<rhi::ComputeHost> AcquireComputeHost() override
    {
        return m_context->AcquireComputeHost();
    }
    [[nodiscard]] size_t GetComputeHostLeaseCount() const noexcept override
    {
        return m_context->GetComputeHostLeaseCount();
    }
    void CollectComputeResources() override
    {
        m_context->CollectComputeResources();
    }
    void CollectFrameComputeCompletions() override
    {
        m_context->CollectFrameComputeCompletions();
    }
    [[nodiscard]] size_t GetPendingComputeSubmissionCount() const noexcept override
    {
        return m_context->GetPendingComputeSubmissionCount();
    }
    [[nodiscard]] rhi::GpuQueuePressure GetFramePressure() const override
    {
        return m_context->GetFramePressure();
    }
    [[nodiscard]] bool IsSubmissionCompleted(rhi::SubmissionTicket ticket) const noexcept override
    {
        return m_context->IsSubmissionCompleted(ticket);
    }
    void BeginShutdown() noexcept override
    {
        m_context->BeginShutdown();
    }
    void WaitIdle() override
    {
        m_context->Device().WaitIdle();
    }
    void ReleasePresentation() override
    {
        m_context->ReleasePresentation();
    }

    [[nodiscard]] rhi::SubmissionTicket SubmitGraphics(const rhi::Backend::GraphicsRecorder &record,
                                                       std::shared_ptr<void> retained = {},
                                                       std::shared_ptr<rhi::WorkCompletionReceipt> receipt = {}) override
    {
        return m_graphicsQueue ? m_graphicsQueue->Submit(record, std::move(retained), std::move(receipt))
                               : rhi::SubmissionTicket{};
    }

    [[nodiscard]] bool WaitSubmission(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds) override
    {
        return m_graphicsQueue && m_graphicsQueue->Wait(ticket, timeoutNanoseconds);
    }

  private:
    std::unique_ptr<vk::VulkanBackendContext> m_context;
    std::unique_ptr<vk::VulkanGraphicsQueue> m_graphicsQueue;
    std::string m_applicationName = "Infernux App";
    std::string m_engineName = "Infernux";
    std::string m_pipelineCacheDirectory;
};

} // namespace

namespace rhi
{

std::unique_ptr<Backend> CreateBackend()
{
    return std::make_unique<EngineVulkanBackend>();
}

} // namespace rhi
} // namespace infernux
