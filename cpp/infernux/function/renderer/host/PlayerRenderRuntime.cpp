#include "PlayerRenderRuntime.h"

#include "NeutralRenderHost.h"

#include <function/renderer/FullscreenRenderer.h>
#include <function/renderer/RenderViewCapture.h>
#include <function/renderer/RhiSceneRenderer.h>
#include <function/renderer/ScriptableRenderContext.h>
#include <function/renderer/gui/RhiScreenUIRenderer.h>
#include <function/renderer/rhi/RhiPresentation.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/scene/SceneRenderBridge.h>

#include <utility>

namespace infernux
{

PlayerRenderRuntime::PlayerRenderRuntime(NeutralRenderHost &host, rhi::Presentation *presentation)
    : m_host(host), m_presentation(presentation)
{
    if (const auto fullscreenHost = m_host.FullscreenHost()) {
        m_screenPipelineCache = std::make_shared<FullscreenPipelineCache>(fullscreenHost);
        m_capturePipelineCache = std::make_shared<FullscreenPipelineCache>(fullscreenHost);
    }
}

PlayerRenderRuntime::~PlayerRenderRuntime()
{
    m_host.SetScreenUIRenderer(nullptr);
    m_screenUI.reset();
}

bool PlayerRenderRuntime::Initialize(const RhiSceneTextureCallbacks &callbacks)
{
    if (!m_host.SceneRenderer() && !m_host.InitializeSceneRenderer(callbacks))
        return false;
    return InitializeScreenUI();
}

void PlayerRenderRuntime::SetSceneRecordHook(SceneRecordHook hook)
{
    m_host.SetSceneRecordHook(std::move(hook));
}

void PlayerRenderRuntime::SetScreenTarget(std::shared_ptr<rhi::RenderTexture> target)
{
    m_screenTarget = std::move(target);
}

bool PlayerRenderRuntime::EnsureScreenTarget()
{
    if (!m_presentation)
        return false;
    const auto info = m_presentation->GetInfo();
    if (!info.valid || info.format == rhi::PixelFormat::Undefined)
        return false;
    rhi::RenderTextureDesc description;
    description.width = info.width;
    description.height = info.height;
    description.colorFormat = info.format;
    auto target = m_host.CreateRenderTexture(description);
    if (!target)
        return false;
    m_screenTarget = std::move(target);
    return true;
}

bool PlayerRenderRuntime::EnsureSceneTarget()
{
    if (!m_presentation)
        return false;
    const auto info = m_presentation->GetInfo();
    if (!info.valid || info.format == rhi::PixelFormat::Undefined)
        return false;
    rhi::RenderTextureDesc description;
    description.width = info.width;
    description.height = info.height;
    description.colorFormat = info.format;
    auto target = m_host.CreateRenderTexture(description);
    if (!target)
        return false;
    m_sceneTarget = std::move(target);
    return true;
}

bool PlayerRenderRuntime::Resize(uint32_t width, uint32_t height)
{
    if (!m_presentation || width == 0 || height == 0)
        return false;
    if (!m_presentation->Resize(width, height))
        return false;
    m_screenTarget.reset();
    m_sceneTarget.reset();
    return EnsureScreenTarget() && EnsureSceneTarget();
}

void PlayerRenderRuntime::SetCaptureCallback(CaptureCallback capture)
{
    m_capture = std::move(capture);
}

bool PlayerRenderRuntime::CaptureFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                       RenderPipelineCallback &pipeline)
{
    auto *scene = m_host.SceneRenderer();
    if (!scene || !m_capturePipelineCache)
        return false;
    return scene->CaptureViews(publication, previous, pipeline, *m_capturePipelineCache);
}

bool PlayerRenderRuntime::RunFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                   RenderPipelineCallback &pipeline)
{
    if (!CaptureFrame(publication, previous, pipeline))
        return false;
    if (!SubmitFrame(publication, previous))
        return false;
    return Present();
}

bool PlayerRenderRuntime::RunPublishedFrame(uint64_t worldId, RenderPipelineCallback &pipeline)
{
    const auto publication = SceneRenderBridge::Instance().AcquireLatestDisplayPublication(worldId);
    if (!publication)
        return false;
    RenderWorldPublication frame = *publication;
    return RunFrame(frame, nullptr, pipeline);
}

bool PlayerRenderRuntime::SubmitFrame(RenderWorldPublication &publication, const RenderWorldPublication *previous)
{
    if (m_capture && !m_capture(publication, previous))
        return false;

    if (m_screenUI && m_screenTarget) {
        if (const auto generation = m_screenTarget->Acquire())
            m_screenUI->BeginFrame(generation->width, generation->height);
    }

    bool submitted = false;
    for (const auto &[cameraId, plan] : publication.plans) {
        (void)cameraId;
        if (!plan || plan->state == RenderViewPlanState::Skipped)
            continue;
        const std::shared_ptr<rhi::RenderTexture> output = plan->view && plan->view->outputTexture
                                                               ? plan->view->outputTexture
                                                               : (m_sceneTarget ? m_sceneTarget : m_screenTarget);
        if (!output)
            continue;
        submitted |= m_host.ExecuteSceneView(*plan, output);
    }
    if (submitted && m_sceneTarget && m_screenTarget && HasScreenComposition())
        submitted &= ComposeScreen(m_sceneTarget);
    return true;
}

bool PlayerRenderRuntime::WaitFrame(uint64_t timeoutNanoseconds)
{
    return m_host.WaitFrame(timeoutNanoseconds);
}

bool PlayerRenderRuntime::InitializeScreenUI()
{
    if (m_screenUI)
        return true;
    auto *scene = m_host.SceneRenderer();
    if (!scene)
        return false;
    m_screenUI = std::make_unique<RhiScreenUIRenderer>();
    m_screenUI->Initialize(m_host.GetRhiDevice(), *scene);
    m_host.SetScreenUIRenderer(m_screenUI.get());
    return true;
}

bool PlayerRenderRuntime::Present()
{
    if (!m_presentation || !m_screenTarget)
        return false;
    if (!WaitFrame())
        return false;
    return m_presentation->Present(m_screenTarget);
}

bool PlayerRenderRuntime::PrepareScreenComposition(std::shared_ptr<const FullscreenProgram> program,
                                                   rhi::PixelFormat targetFormat)
{
    if (!m_screenPipelineCache || !program || targetFormat == rhi::PixelFormat::Undefined)
        return false;

    FullscreenPipelineKey key;
    key.shaderName = program->shaderId;
    key.program = std::move(program);
    key.useDynamicRendering = true;
    key.colorFormats[0] = targetFormat;
    m_screenPipeline = m_screenPipelineCache->PreparePipeline(key);
    if (!m_screenPipeline)
        return false;
    m_screenParameters =
        std::make_unique<FullscreenParameters>(FullscreenRenderer::PrepareParameters(*key.program, {}));
    return true;
}

bool PlayerRenderRuntime::ComposeScreen(const std::shared_ptr<rhi::RenderTexture> &source)
{
    auto *scene = m_host.SceneRenderer();
    if (!scene)
        return false;
    return ComposeScreen(source, scene->FullscreenView());
}

bool PlayerRenderRuntime::ComposeScreen(const std::shared_ptr<rhi::RenderTexture> &source,
                                        const FullscreenViewResources &resources)
{
    if (!HasScreenComposition() || !m_screenTarget || !source)
        return false;
    return m_host.Composite(source, m_screenTarget, *m_screenPipeline, *m_screenParameters, resources);
}

} // namespace infernux
