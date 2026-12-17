#include "NeutralRenderHost.h"

#include <function/renderer/FullscreenRenderer.h>
#include <function/renderer/RenderGraphDescription.h>
#include <function/renderer/RenderGraphWork.h>
#include <function/renderer/RenderViewSchedule.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/RhiSceneRenderer.h>
#include <function/renderer/ScriptableRenderContext.h>
#include <function/renderer/SceneDepthResolver.h>
#include <function/renderer/gui/RhiScreenUIRenderer.h>
#include <function/renderer/raytracing/RayWorldGeometry.h>
#include <function/renderer/rhi/RhiBackend.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/rhi/RhiUpload.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>

#include <core/log/InxLog.h>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace infernux
{

namespace
{

class NeutralFullscreenHost final : public FullscreenRendererHost
{
  public:
    explicit NeutralFullscreenHost(rhi::Device &device) : m_device(device) {}

    [[nodiscard]] rhi::Device &GetRhiDevice() noexcept override
    {
        return m_device;
    }
    [[nodiscard]] uint32_t GetFrameCount() const noexcept override
    {
        return 1;
    }
    [[nodiscard]] uint32_t GetCurrentFrame() const noexcept override
    {
        return 0;
    }
    [[nodiscard]] std::shared_ptr<const FullscreenProgram> AcquireProgram(const std::string &name) override
    {
        const auto target = m_device.GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::Wgsl
                                ? ShaderCodeTarget::Wgsl
                                : ShaderCodeTarget::SpirV;
        return LoadFullscreenProgram(name, target);
    }

  private:
    rhi::Device &m_device;
};

} // namespace

NeutralRenderHost::NeutralRenderHost(rhi::Backend &backend, std::function<void()> waitIdle)
    : m_backend(backend), m_device(backend.GetDevice()), m_waitIdle(std::move(waitIdle))
{
}

NeutralRenderHost::~NeutralRenderHost() = default;

bool NeutralRenderHost::Initialize()
{
    if (m_initialized)
        return true;
    m_fullscreenHost = std::make_shared<NeutralFullscreenHost>(m_device);
    m_presentRenderer = std::make_unique<FullscreenRenderer>();
    m_presentRenderer->Initialize(m_fullscreenHost);
    m_initialized = true;
    return true;
}

bool NeutralRenderHost::InitializeSceneRenderer(const RhiSceneTextureCallbacks &callbacks)
{
    if (!m_initialized)
        return false;
    if (m_sceneRenderer)
        return true;

    auto effective = callbacks;
    if (!effective.uploadTexture) {
        effective.uploadTexture = [this](const rhi::TextureUploadRequest &request) { return UploadTexture(request); };
    }

    auto renderer = std::make_unique<RhiSceneRenderer>();
    if (!renderer->Initialize(m_device, effective))
        return false;
    m_sceneRenderer = std::move(renderer);
    return true;
}

rhi::Device &NeutralRenderHost::GetRhiDevice()
{
    return m_device;
}

const rhi::Device &NeutralRenderHost::GetRhiDevice() const
{
    return m_device;
}

bool NeutralRenderHost::IsInitialized() const noexcept
{
    return m_initialized;
}

void NeutralRenderHost::WaitIdle()
{
    if (m_waitIdle)
        m_waitIdle();
}

void NeutralRenderHost::SetWindowSize(uint32_t width, uint32_t height)
{
    m_width = width;
    m_height = height;
}

bool NeutralRenderHost::RefreshPresentationSize()
{
    return m_width != 0 && m_height != 0;
}

void NeutralRenderHost::SuspendPresentation()
{
    // Presentation is owned by the platform host until the neutral frame loop
    // is migrated; there is nothing to suspend here yet.
}

std::shared_ptr<rhi::RenderTexture> NeutralRenderHost::CreateRenderTexture(const rhi::RenderTextureDesc &description)
{
    if (!m_initialized)
        return nullptr;
    const std::string sourceId = "neutral/render-target/" + std::to_string(++m_targetSequence);
    return std::make_shared<rhi::RenderTexture>(m_device, sourceId, description);
}

std::shared_ptr<rhi::TextureResource> NeutralRenderHost::UploadTexture(const rhi::TextureUploadRequest &request)
{
    if (!m_initialized || !request.subresources || request.subresourceCount == 0)
        return nullptr;

    auto textureDescription = request.texture;
    textureDescription.usage =
        textureDescription.usage | rhi::TextureUsageFlags::TransferDestination | rhi::TextureUsageFlags::Sampled;
    const auto texture = m_device.CreateTexture(textureDescription);
    if (!texture.IsValid())
        return nullptr;

    auto viewDescription = request.view;
    viewDescription.texture = texture;
    const auto view = m_device.CreateTextureView(viewDescription);
    const auto sampler = m_device.CreateSampler(request.sampler);
    if (!view.IsValid() || !sampler.IsValid()) {
        m_device.Release(view);
        m_device.Release(sampler);
        m_device.Release(texture);
        return nullptr;
    }

    std::vector<rhi::BufferHandle> buffers;
    std::vector<rhi::TextureBufferCopyRegion> copies;
    buffers.reserve(request.subresourceCount);
    copies.reserve(request.subresourceCount);
    uint64_t residentBytes = 0;
    for (uint32_t index = 0; index < request.subresourceCount; ++index) {
        const auto &subresource = request.subresources[index];
        if (!subresource.data || subresource.byteSize == 0) {
            for (const auto buffer : buffers)
                m_device.Release(buffer);
            m_device.Release(view);
            m_device.Release(sampler);
            m_device.Release(texture);
            return nullptr;
        }
        rhi::BufferDesc bufferDescription;
        bufferDescription.byteSize = subresource.byteSize;
        bufferDescription.usage = rhi::BufferUsageFlags::TransferSource;
        bufferDescription.memory = rhi::BufferMemory::Upload;
        const auto buffer = m_device.CreateBuffer(bufferDescription);
        if (!buffer.IsValid() || !m_device.WriteBuffer(buffer, 0, subresource.data, subresource.byteSize)) {
            if (buffer.IsValid())
                m_device.Release(buffer);
            for (const auto created : buffers)
                m_device.Release(created);
            m_device.Release(view);
            m_device.Release(sampler);
            m_device.Release(texture);
            return nullptr;
        }
        buffers.push_back(buffer);

        rhi::TextureBufferCopyRegion region;
        region.textureMip = subresource.mipLevel;
        region.textureLayer = subresource.baseLayer;
        region.width = subresource.width;
        region.height = subresource.height;
        region.bytesPerRow = static_cast<uint32_t>(subresource.rowPitch);
        region.bufferOffset = 0;
        copies.push_back(region);
        residentBytes += subresource.byteSize;
    }

    rhi::TextureBarrier before{};
    before.texture = texture;
    before.oldLayout = rhi::TextureLayout::Undefined;
    before.newLayout = rhi::TextureLayout::TransferDestination;
    before.srcStage = rhi::PipelineStage::Transfer;
    rhi::TextureBarrier after{};
    after.texture = texture;
    after.oldLayout = rhi::TextureLayout::TransferDestination;
    after.newLayout = rhi::TextureLayout::ShaderReadOnly;
    after.srcStage = rhi::PipelineStage::Transfer;

    bool recorded = false;
    const auto ticket = SubmitGraphics([&](const rhi::CommandEncoder &encoder) {
        encoder.TransitionTextures(&before, 1);
        encoder.Transfer([&](const rhi::TransferCommandEncoder &transfer) {
            for (size_t index = 0; index < buffers.size(); ++index)
                (void)transfer.CopyBufferToTexture(buffers[index], texture, copies[index]);
        });
        encoder.TransitionTextures(&after, 1);
        recorded = true;
    });
    const bool complete =
        recorded && ticket.IsValid() &&
        m_backend.WaitSubmission(ticket, std::numeric_limits<uint64_t>::max());
    for (const auto buffer : buffers)
        m_device.Release(buffer);
    if (!complete) {
        m_device.Release(view);
        m_device.Release(sampler);
        m_device.Release(texture);
        return nullptr;
    }
    return std::make_shared<rhi::TextureResource>(m_device, texture, view, sampler, (std::max)(uint64_t{1}, residentBytes),
                                                 textureDescription.format, viewDescription);
}

rhi::SubmissionTicket NeutralRenderHost::SubmitCompute(const rhi::ComputeQueue::Recorder &record,
                                                       rhi::ComputeSubmissionResources resources)
{
    auto host = m_backend.AcquireComputeHost();
    return host->Queue().Submit(record, std::move(resources));
}

void NeutralRenderHost::WaitCompute(rhi::SubmissionTicket ticket)
{
    auto host = m_backend.AcquireComputeHost();
    host->Queue().Wait(ticket);
}

rhi::SubmissionTicket NeutralRenderHost::SubmitGraphics(const std::function<void(const rhi::CommandEncoder &)> &record)
{
    return m_backend.SubmitGraphics(record);
}

bool NeutralRenderHost::ExecuteGraph(const RenderGraphDescription &description,
                                     const std::shared_ptr<rhi::RenderTexture> &output)
{
    return ExecuteFrame({{1, std::make_shared<RenderGraphDescription>(description), output}});
}

bool NeutralRenderHost::ExecuteFrame(const std::vector<FrameView> &views)
{
    if (!m_initialized)
        return false;

    struct PreparedView
    {
        uint64_t viewId = 0;
        RhiRenderGraph *graph = nullptr;
        rhi::RenderTextureInitializations initializations;
    };

    std::vector<PreparedView> prepared;
    std::vector<RenderViewAccess> accesses;
    prepared.reserve(views.size());
    accesses.reserve(views.size());

    for (const auto &frameView : views) {
        if (!frameView.graph || !frameView.output)
            return false;

        auto &graph = m_viewGraphs[frameView.viewId];
        if (!graph) {
            auto &depthPrograms = m_viewDepthPrograms[frameView.viewId];
            if (!depthPrograms)
                depthPrograms = std::make_unique<SceneDepthResolveCache>();
            graph = std::make_unique<RhiRenderGraph>(m_device, m_fullscreenHost,
                                                     *depthPrograms);
        }

        const auto generation = frameView.output->Acquire();
        if (!generation)
            return false;

        rhi::RenderViewContext view;
        view.id = frameView.viewId;
        view.device = m_device.GetDeviceId();
        view.width = generation->width;
        view.height = generation->height;
        view.colorFormat = generation->description.colorFormat;
        view.depthFormat = generation->description.depthFormat;

        // Apply returns false when the compiled program can be reused; that is
        // the steady state and still records with the existing program.
        (void)graph->Apply(frameView.graph, view, {}, {}, {});

        PreparedView entry;
        entry.viewId = frameView.viewId;
        entry.graph = graph.get();
        graph->CollectRenderTextureInitializations(entry.initializations);
        prepared.push_back(std::move(entry));

        RenderViewAccess access = graph->GetResourceAccess();
        access.viewId = frameView.viewId;
        access.admitted = true;
        accesses.push_back(std::move(access));
    }

    RenderViewSchedule schedule;
    try {
        schedule = RenderViewSchedule::Build(accesses);
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (!schedule.missingProducers.empty() || !schedule.cyclicInputs.empty())
        return false;

    m_lastViewOrder.clear();
    for (const auto index : schedule.order)
        m_lastViewOrder.push_back(views[index].viewId);

    bool recorded = false;
    const auto ticket = SubmitGraphics([&](const rhi::CommandEncoder &encoder) {
        for (const auto index : schedule.order) {
            const auto &entry = prepared[index];
            rhi::RecordRenderTextureInitializations(encoder, entry.initializations);
            entry.graph->Record(encoder, {}, raytracing::RayWorldGeometryBinding{}, nullptr,
                                [](const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                                   const rhi::RasterPassDescription &, const MaterialPassPipelineDescriptor &,
                                   const rhi::TextureResource *, const rhi::TextureResource *) {});
        }
        recorded = true;
    });
    if (!recorded || !ticket.IsValid()) {
        INXLOG_ERROR("NeutralRenderHost: frame submission failed");
        return false;
    }
    m_lastFrameTicket = ticket;
    m_pendingFrameTickets.push_back(ticket);
    return true;
}

bool NeutralRenderHost::WaitFrame(uint64_t timeoutNanoseconds)
{
    if (m_pendingFrameTickets.empty())
        return true;
    bool complete = true;
    for (const auto ticket : m_pendingFrameTickets)
        complete &= m_backend.WaitSubmission(ticket, timeoutNanoseconds);
    m_pendingFrameTickets.clear();
    return complete;
}

void NeutralRenderHost::SetSceneRecordHook(SceneRecordHook hook)
{
    m_sceneRecordHook = std::move(hook);
}

bool NeutralRenderHost::ExecuteSceneView(const RenderViewPlan &plan,
                                         const std::shared_ptr<rhi::RenderTexture> &output)
{
    if (!m_initialized || !m_sceneRenderer || !plan.view || !plan.world || !plan.graph || !output)
        return false;
    // A scene view without captured lighting would make the shared scene
    // renderer dereference an empty publication. Reject it at the host boundary.
    if (!plan.world->Lighting())
        return false;

    const uint64_t viewId = plan.view->cameraId;
    auto &graph = m_viewGraphs[viewId];
    if (!graph) {
        auto &depthPrograms = m_viewDepthPrograms[viewId];
        if (!depthPrograms)
            depthPrograms = std::make_unique<SceneDepthResolveCache>();
        graph = std::make_unique<RhiRenderGraph>(m_device, m_fullscreenHost, *depthPrograms);
    }

    const auto generation = output->Acquire();
    if (!generation)
        return false;

    rhi::RenderViewContext view;
    view.id = viewId;
    view.device = m_device.GetDeviceId();
    view.width = plan.view->pixelWidth;
    view.height = plan.view->pixelHeight;
    view.colorFormat = generation->description.colorFormat;
    view.depthFormat = generation->description.depthFormat;

    (void)graph->Apply(plan.graph, view, {}, {}, {});
    if (!m_sceneRenderer->Prepare(plan, *graph))
        return false;
    if (m_screenUI && !m_screenUI->PrepareViewPipelines(plan, *graph))
        return false;
    graph->UpdateParameters(plan.parameters);
    m_sceneRenderer->BeginRecording(plan, *graph);

    const auto resources = m_sceneRenderer->FullscreenView();
    graph->PrepareWorkReads(m_sceneRenderer->CaptureGraphWorkViewBuffers(), raytracing::RayWorldGeometryBinding{},
                            nullptr);

    rhi::RenderTextureInitializations initializations;
    graph->CollectRenderTextureInitializations(initializations);

    bool recorded = false;
    const auto ticket = SubmitGraphics([&](const rhi::CommandEncoder &encoder) {
        rhi::RecordRenderTextureInitializations(encoder, initializations);
        graph->Record(encoder, resources, raytracing::RayWorldGeometryBinding{}, nullptr,
                      [&](const rhi::GraphicsCommandEncoder &commands, const GraphCommandDesc &command,
                          const rhi::RasterPassDescription &raster, const MaterialPassPipelineDescriptor &target,
                          const rhi::TextureResource *, const rhi::TextureResource *sunShadowMask) {
                          switch (command.type) {
                          case GraphCommandType::DrawRenderers:
                          case GraphCommandType::DrawSkybox:
                          case GraphCommandType::DrawShadowCasters:
                              m_sceneRenderer->Record(commands, command, sunShadowMask);
                              break;
                          case GraphCommandType::DrawScreenUI:
                              if (m_screenUI)
                                  (void)m_screenUI->Render(plan.ui, commands, command.screenUIList, raster.width,
                                                           raster.height, target);
                              break;
                          case GraphCommandType::DrawWorldUI:
                              if (m_screenUI)
                                  (void)m_screenUI->RenderWorld(plan.worldUI, commands, *plan.view, raster.width,
                                                                raster.height, target, command.worldUILayerMask);
                              break;
                          default:
                              break;
                          }
                          if (m_sceneRecordHook)
                              m_sceneRecordHook(commands, command, raster, target, sunShadowMask);
                      });
        recorded = true;
    });
    if (!recorded || !ticket.IsValid())
        return false;
    m_lastFrameTicket = ticket;
    m_pendingFrameTickets.push_back(ticket);
    return true;
}
bool NeutralRenderHost::Composite(const std::shared_ptr<rhi::RenderTexture> &source,
                                  const std::shared_ptr<rhi::RenderTexture> &target,
                                  const FullscreenPipeline &pipeline, const FullscreenParameters &parameters,
                                  const FullscreenViewResources &resources)
{
    if (!m_initialized || !m_presentRenderer || !source || !target)
        return false;
    const auto sourceGeneration = source->Acquire();
    const auto targetGeneration = target->Acquire();
    if (!sourceGeneration || !targetGeneration || !sourceGeneration->color || !targetGeneration->color)
        return false;

    rhi::RasterPassDescription raster{};
    raster.width = targetGeneration->width;
    raster.height = targetGeneration->height;
    raster.colorCount = 1;
    raster.colors[0].view = targetGeneration->color->GetView();
    raster.colors[0].load = rhi::AttachmentLoad::Clear;
    raster.colors[0].store = rhi::AttachmentStore::Store;
    raster.colors[0].clear = {0.0f, 0.0f, 0.0f, 1.0f};

    FullscreenResourceInput input;
    input.view = sourceGeneration->color->GetView();
    input.format = sourceGeneration->color->GetFormat();
    input.sampler = sourceGeneration->color->GetSampler();

    m_presentRenderer->ResetPool();
    bool recorded = false;
    const auto ticket = SubmitGraphics([&](const rhi::CommandEncoder &encoder) {
        encoder.RasterPass(raster, "ScreenComposite",
                           [&](rhi::GraphicsCommandEncoder commands) {
                               commands.SetViewport(0.0f, 0.0f, static_cast<float>(raster.width),
                                                    static_cast<float>(raster.height));
                               commands.SetScissor(0, 0, static_cast<int32_t>(raster.width),
                                                   static_cast<int32_t>(raster.height));
                               m_presentRenderer->DrawProgram(commands, pipeline.Entry(), &input, parameters, nullptr,
                                                              resources);
                           });
        recorded = true;
    });
    if (!recorded || !ticket.IsValid())
        return false;
    m_lastFrameTicket = ticket;
    m_pendingFrameTickets.push_back(ticket);
    return true;
}

} // namespace infernux


