/// Contract test for the unified RHI backend and the neutral Player render host.
///
/// Creates the backend through rhi::CreateBackend, initializes a window surface
/// and device through rhi::Backend::Initialize, then asks the backend for the
/// neutral Player host and exercises its lifecycle. This is the regression guard
/// for "the engine asks RHI for backends and hosts, never a concrete API".

#include <function/renderer/FullscreenRenderer.h>
#include <function/renderer/RenderGraphDescription.h>
#include <function/renderer/RhiSceneRenderer.h>
#include <function/renderer/ScriptableRenderContext.h>
#include <function/renderer/host/NeutralRenderHost.h>
#include <function/renderer/host/PlayerRenderRuntime.h>
#include <function/renderer/rhi/RhiBackend.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <function/scene/Camera.h>
#include <function/scene/GameObject.h>
#include <function/scene/RuntimeWorld.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/Transform.h>

#include <core/threading/JobSystem.h>
#include <function/renderer/rhi/RhiRenderHost.h>
#include <function/renderer/rhi/RhiRenderTexture.h>

#include <SDL3/SDL.h>

#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

using namespace infernux;

namespace
{

void Require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

class TestUISnapshot final : public CompletedUISnapshot
{
  public:
    explicit TestUISnapshot(std::shared_ptr<const RenderWorldFrame> world) : CompletedUISnapshot(std::move(world))
    {
    }
};

class ShimPipeline final : public RenderPipelineCallback
{
  public:
    explicit ShimPipeline(std::shared_ptr<const RenderWorldFrame> world) : m_world(std::move(world))
    {
    }
    void SetWorld(std::shared_ptr<const RenderWorldFrame> world)
    {
        m_world = std::move(world);
    }

    void Render(ScriptableRenderContext &context, const RenderViewData &) override
    {
        context.SetScreenUISnapshot(std::make_shared<TestUISnapshot>(m_world));
        RenderGraphDescription description;
        auto &color = description.textures.emplace_back();
        color.name = "color";
        color.role = GraphTextureRole::Transient;
        color.format = rhi::PixelFormat::RGBA8UNorm;
        color.samples = 1;
        auto &pass = description.passes.emplace_back();
        pass.name = "CapturedClear";
        pass.clearColor = true;
        pass.writeColors = {{0, "color"}};
        pass.commands.emplace_back();
        description.outputTexture = "color";
        context.ApplyGraph(description);
        CullingResults culling;
        context.SubmitCulling(culling);
    }

  private:
    std::shared_ptr<const RenderWorldFrame> m_world;
};

void Run()
{
    Require(SDL_Init(SDL_INIT_VIDEO), "SDL initialization failed");
    SDL_Window *window = SDL_CreateWindow("RHI render host contract", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    Require(window != nullptr, "SDL window creation failed");

    try {
        auto backend = rhi::CreateBackend();
        Require(backend != nullptr, "rhi::CreateBackend returned no backend");

        rhi::BackendInit init;
        init.nativeWindow = window;
        init.applicationName = "Infernux RHI contract";
        init.engineName = "Infernux";
        init.framesInFlight = 2;
        Require(backend->Initialize(init), "rhi::Backend::Initialize failed");
        Require(backend->IsInitialized(), "backend reports uninitialized after Initialize");
        Require(backend->GetDevice().GetApiVersion() != 0, "backend device API version is missing");

        auto presentation = backend->CreatePresentation();
        Require(presentation != nullptr, "backend did not create a presentation surface");
        const auto presentationInfo = presentation->GetInfo();
        Require(presentationInfo.valid && presentationInfo.width > 0 && presentationInfo.height > 0,
                "presentation surface has no extent");
        Require(presentationInfo.format != rhi::PixelFormat::Undefined, "presentation surface has no color format");
        Require(presentation->Resize(48, 48), "presentation surface resize failed");
        const auto resizedInfo = presentation->GetInfo();
        Require(resizedInfo.valid && resizedInfo.width > 0 && resizedInfo.height > 0,
                "presentation surface has no extent after resize");

        auto host = backend->CreateRenderHost(2);
        Require(host != nullptr, "rhi::Backend::CreateRenderHost returned no neutral host");
        Require(host->IsInitialized(), "neutral host reports uninitialized after creation");
        Require(&host->GetRhiDevice() == &backend->GetDevice(), "neutral host device differs from backend device");

        host->SetWindowSize(64, 64);
        Require(host->RefreshPresentationSize(), "neutral host rejected its window size");
        host->WaitIdle();

        auto *neutral = dynamic_cast<NeutralRenderHost *>(host.get());
        Require(neutral != nullptr, "backend did not create the neutral renderer host");
        auto runtime = std::make_unique<PlayerRenderRuntime>(*neutral, presentation.get());
        Require(!runtime->HasScreenComposition(), "runtime reports an unprepared screen composition");
        Require(!runtime->PrepareScreenComposition(nullptr, rhi::PixelFormat::RGBA8UNorm),
                "runtime accepted an empty fullscreen program");

        // No upload callback: the neutral host must upload the default scene
        // textures through RHI commands on its own backend. The runtime owns
        // scene + UI initialization in one entry point.
        RhiSceneTextureCallbacks callbacks;
        Require(runtime->Initialize(callbacks), "player runtime could not initialize scene and UI renderers");
        Require(neutral->SceneRenderer() != nullptr, "neutral host has no scene renderer after initialization");

        rhi::TextureDesc uploadDescription;
        uploadDescription.width = 2;
        uploadDescription.height = 2;
        uploadDescription.mipLevels = 2;
        uploadDescription.format = rhi::PixelFormat::RGBA8UNorm;
        uploadDescription.usage = rhi::TextureUsageFlags::Sampled;
        rhi::TextureViewDesc uploadView;
        uploadView.format = rhi::PixelFormat::RGBA8UNorm;
        uploadView.mipCount = 2;
        rhi::SamplerDesc uploadSampler;
        std::array<uint8_t, 16> mipZero{};
        std::array<uint8_t, 4> mipOne{};
        rhi::TextureSubresourceUpload subresources[2]{};
        subresources[0].data = mipZero.data();
        subresources[0].byteSize = mipZero.size();
        subresources[0].width = 2;
        subresources[0].height = 2;
        subresources[0].rowPitch = 8;
        subresources[0].slicePitch = mipZero.size();
        subresources[1].data = mipOne.data();
        subresources[1].byteSize = mipOne.size();
        subresources[1].mipLevel = 1;
        subresources[1].width = 1;
        subresources[1].height = 1;
        subresources[1].rowPitch = 4;
        subresources[1].slicePitch = mipOne.size();
        rhi::TextureUploadRequest uploadRequest;
        uploadRequest.texture = uploadDescription;
        uploadRequest.view = uploadView;
        uploadRequest.sampler = uploadSampler;
        uploadRequest.subresources = subresources;
        uploadRequest.subresourceCount = 2;
        auto uploaded = neutral->UploadTexture(uploadRequest);
        Require(uploaded != nullptr && uploaded->IsValid(), "neutral host could not upload a texture through RHI");
        Require(uploaded->GetTexture().IsValid() && uploaded->GetView().IsValid(),
                "neutral uploaded texture has no device handles");

        RenderWorldPublication emptyPublication;
        bool captureInvoked = false;
        runtime->SetCaptureCallback([&](RenderWorldPublication &, const RenderWorldPublication *) {
            captureInvoked = true;
            return true;
        });
        Require(runtime->SubmitFrame(emptyPublication, nullptr), "runtime rejected an empty captured frame");
        Require(captureInvoked, "runtime did not invoke the host capture callback");
        Require(runtime->WaitFrame(), "empty frame did not complete");

        rhi::RenderTextureDesc targetDescription;
        targetDescription.width = 64;
        targetDescription.height = 64;
        targetDescription.colorFormat = rhi::PixelFormat::RGBA8UNorm;
        auto target = host->CreateRenderTexture(targetDescription);
        Require(target != nullptr, "neutral host could not create an offscreen render texture");
        const auto generation = target->Acquire();
        Require(generation != nullptr, "neutral render texture has no generation");
        Require(generation->ColorAttachment().IsValid(), "neutral render texture color attachment is invalid");

        const auto ticket = neutral->SubmitCompute([](rhi::ComputeRecordingContext &) { return true; });
        Require(ticket.IsValid(), "neutral host could not submit a neutral compute recording");
        neutral->WaitCompute(ticket);

        const auto graphicsTicket = neutral->SubmitGraphics([](const rhi::CommandEncoder &) {});
        Require(graphicsTicket.IsValid(), "neutral host could not submit a neutral graphics recording");
        Require(backend->WaitSubmission(graphicsTicket, std::numeric_limits<uint64_t>::max()),
                "neutral graphics recording did not complete");
        Require(backend->IsSubmissionCompleted(graphicsTicket),
                "neutral graphics recording is not complete after waiting");

        // Force reuse of every native recording slot. Submission must keep the
        // dependencies alive until the accepted ticket completes.
        for (uint32_t i = 0; i < 8; ++i) {
            auto resource = std::make_shared<uint32_t>(i);
            std::weak_ptr<uint32_t> lease = resource;
            auto receipt = std::make_shared<rhi::WorkCompletionReceipt>();
            const auto work = backend->SubmitGraphics([](const rhi::CommandEncoder &) {}, std::move(resource), receipt);
            Require(work.IsValid() && receipt->submission == work, "graphics receipt lost its accepted ticket");
            Require(!lease.expired() && !receipt->IsSettled(), "graphics resources released before completion");
            Require(backend->WaitSubmission(work, std::numeric_limits<uint64_t>::max()), "graphics slot wait failed");
            Require(receipt->Succeeded() && lease.expired(), "graphics completion did not release the submission");
        }

        RenderGraphDescription clearGraph;
        auto &graphOutput = clearGraph.textures.emplace_back();
        graphOutput.name = "output";
        graphOutput.BindRenderTexture(target, GraphTextureAttachment::Color);
        auto &clearPass = clearGraph.passes.emplace_back();
        clearPass.name = "NeutralClear";
        clearPass.clearColor = true;
        clearPass.writeColors = {{0, "output"}};
        clearGraph.outputTexture = "output";
        Require(neutral->ExecuteGraph(clearGraph, target), "neutral host could not execute an authored graph");
        Require(neutral->WaitFrame(), "neutral authored graph did not complete");

        auto secondTarget = host->CreateRenderTexture(targetDescription);
        Require(secondTarget != nullptr, "neutral host could not create a second render target");
        auto secondGraph = std::make_shared<RenderGraphDescription>(clearGraph);
        secondGraph->textures[0].BindRenderTexture(secondTarget, GraphTextureAttachment::Color);
        std::vector<NeutralRenderHost::FrameView> frameViews{
            {1, std::make_shared<RenderGraphDescription>(clearGraph), target},
            {2, secondGraph, secondTarget},
        };
        Require(neutral->ExecuteFrame(frameViews), "neutral host could not execute a two-view frame");
        Require(neutral->WaitFrame(), "two-view frame did not complete");

        RenderGraphDescription dependentGraph;
        auto &dependentSource = dependentGraph.textures.emplace_back();
        dependentSource.name = "source";
        dependentSource.BindRenderTexture(target, GraphTextureAttachment::Color, true);
        auto &dependentOutput = dependentGraph.textures.emplace_back();
        dependentOutput.name = "output";
        dependentOutput.BindRenderTexture(secondTarget, GraphTextureAttachment::Color);
        auto &dependentPass = dependentGraph.passes.emplace_back();
        dependentPass.name = "ReadThenClear";
        dependentPass.clearColor = true;
        dependentPass.readTextures = {"source"};
        dependentPass.writeColors = {{0, "output"}};
        dependentGraph.outputTexture = "output";

        // Declare the consumer first; the shared view scheduler must move the
        // producer ahead of it.
        std::vector<NeutralRenderHost::FrameView> dependentViews{
            {3, std::make_shared<RenderGraphDescription>(dependentGraph), secondTarget},
            {1, std::make_shared<RenderGraphDescription>(clearGraph), target},
        };
        Require(neutral->ExecuteFrame(dependentViews), "neutral host could not execute a dependent two-view frame");
        Require(neutral->WaitFrame(), "dependent two-view frame did not complete");
        Require(neutral->LastViewOrder() == std::vector<uint64_t>{1, 3},
                "view scheduler did not order the producer before its consumer");

        Require(runtime->EnsureScreenTarget(), "runtime could not create the screen target from presentation info");
        auto screenTarget = runtime->ScreenTarget();
        Require(screenTarget != nullptr, "runtime has no screen target after EnsureScreenTarget");
        Require(runtime->EnsureSceneTarget(), "runtime could not create the scene target");
        Require(runtime->SceneTarget() != nullptr, "runtime has no scene target after EnsureSceneTarget");

        auto &sceneManager = SceneManager::Instance();
        sceneManager.Stop();
        sceneManager.UnloadAllScenes();
        auto &runtimeWorld = sceneManager.BeginRuntimeWorld();
        std::optional<WorldExecutionScope> worldScope(std::in_place, &runtimeWorld);
        Scene *neutralScene = sceneManager.CreateScene("NeutralRuntimeScene");
        sceneManager.SetActiveScene(neutralScene);
        GameObject *cameraObject = neutralScene->CreateGameObject("NeutralRuntimeCamera");
        Camera *camera = cameraObject->AddComponent<Camera>();
        Require(sceneManager.PublishRuntimeWorld(runtimeWorld.id), "could not publish the neutral runtime world");
        worldScope.reset();
        sceneManager.Play();
        auto previewFrame = SceneRenderBridge::Instance().CapturePreview(*camera);
        Require(previewFrame != nullptr && !previewFrame->Views().empty(),
                "could not capture a real runtime preview frame");

        RenderWorldPublication capturedPublication;
        capturedPublication.world = previewFrame;
        capturedPublication.worldUI = std::make_shared<TestUISnapshot>(previewFrame);
        ShimPipeline capturePipeline(previewFrame);
        Require(runtime->CaptureFrame(capturedPublication, nullptr, capturePipeline),
                "runtime could not capture view plans through the shared context");
        Require(!capturedPublication.plans.empty(), "shared capture produced no view plans");

        std::shared_ptr<const RenderWorldPublication> published;
        {
            WorldExecutionScope publishScope(&runtimeWorld);
            Require(SceneRenderBridge::Instance().PublishRuntimeFrame(
                        runtimeWorld,
                        [&](RenderWorldPublication &publication, const RenderWorldPublication *previous) {
                            capturePipeline.SetWorld(publication.world);
                            publication.worldUI = std::make_shared<TestUISnapshot>(publication.world);
                            return runtime->CaptureFrame(publication, previous, capturePipeline);
                        },
                        0, std::nullopt),
                    "bridge could not publish a runtime frame through shared capture");
            published = SceneRenderBridge::Instance().AcquireLatestDisplayPublication(runtimeWorld.id);
        }
        Require(published != nullptr && !published->plans.empty(), "bridge published no runtime frame with view plans");

        std::size_t sceneHookCount = 0;
        runtime->SetSceneRecordHook([&](const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                                        const rhi::RasterPassDescription &, const MaterialPassPipelineDescriptor &,
                                        const rhi::TextureResource *) { ++sceneHookCount; });
        Require(runtime->SubmitFrame(capturedPublication, nullptr),
                "runtime could not submit scene views captured through the shared context");
        Require(runtime->WaitFrame(), "real scene view did not complete");
        runtime->SetSceneRecordHook({});
        Require(sceneHookCount > 0, "scene record hook was not invoked for the real view");
        RenderGraphDescription screenGraph;
        auto &screenOutput = screenGraph.textures.emplace_back();
        screenOutput.name = "output";
        screenOutput.BindRenderTexture(screenTarget, GraphTextureAttachment::Color);
        auto &screenPass = screenGraph.passes.emplace_back();
        screenPass.name = "ScreenClear";
        screenPass.clearColor = true;
        screenPass.writeColors = {{0, "output"}};
        screenGraph.outputTexture = "output";
        Require(neutral->ExecuteGraph(screenGraph, screenTarget), "neutral host could not clear the screen target");
        Require(neutral->WaitFrame(), "screen target clear did not complete");
        runtime->SetScreenTarget(screenTarget);
        Require(runtime->Present(), "runtime could not present the cleared screen target");

        ShaderAuthorSource shaderSource;
        shaderSource.source = {"test_fullscreen", "<test fullscreen>", R"(
[shader("vertex")] float4 vertex_main(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0.5, 1.0);
}
[shader("fragment")] float4 fragment_main() : SV_Target0 {
    return float4(1.0, 0.0, 0.0, 1.0);
}
)"};
        shaderSource.schema = R"({"domain":"fullscreen","inputs":[],"parameters":[]})";
        auto compiled = SlangCompiler::Get().CompileAuthorProgram(shaderSource, {ShaderCodeTarget::SpirV});
        Require(!compiled.targets.empty(), "could not compile the test fullscreen shader");
        auto fullscreenCode = std::make_shared<ShaderTargetCode>(std::move(compiled.targets.front()));
        auto fullscreenProgram = std::make_shared<FullscreenProgram>();
        fullscreenProgram->shaderId = "test/fullscreen";
        fullscreenProgram->assetGuid = "test/fullscreen";
        fullscreenProgram->code = fullscreenCode;
        fullscreenProgram->SetSchema(shaderSource.schema);

        Require(runtime->PrepareScreenComposition(fullscreenProgram, resizedInfo.format),
                "runtime could not prepare the fullscreen composition pipeline");
        Require(runtime->RunPublishedFrame(runtimeWorld.id, capturePipeline),
                "runtime could not run the bridge-published one-call frame");

        Require(runtime->Resize(96, 96), "runtime could not resize its presentation targets");
        const auto resizedTargetInfo = presentation->GetInfo();
        const auto resizedScreen = runtime->ScreenTarget()->Acquire();
        const auto resizedScene = runtime->SceneTarget()->Acquire();
        Require(resizedScreen && resizedScreen->width == resizedTargetInfo.width &&
                    resizedScreen->height == resizedTargetInfo.height,
                "runtime screen target did not follow the presentation resize");
        Require(resizedScene && resizedScene->width == resizedTargetInfo.width &&
                    resizedScene->height == resizedTargetInfo.height,
                "runtime scene target did not follow the presentation resize");
        Require(runtime->RunPublishedFrame(runtimeWorld.id, capturePipeline),
                "runtime could not run a frame after resizing");

        // Pin both sides of the solver boundary here. The windowed test can
        // land on either side depending on how fast the device completes.
        {
            WorldExecutionScope scope(&runtimeWorld);
            auto &bridge = SceneRenderBridge::Instance();
            sceneManager.SetRuntimeFramePublicationCallbacks({}, {}, [&](RuntimeWorld &world) {
                return bridge.PublishPausedAuthorPresentation(
                    world,
                    [&](RenderWorldPublication &display, const RenderWorldPublication *retained) {
                        Require(retained == published.get(), "pending Fixed lost its completed view owner");
                        return runtime->CaptureFrame(display, retained, capturePipeline);
                    },
                    0, std::nullopt, capturePipeline);
            });
            sceneManager.Pause();
            const auto &source = published->world->Views().front();
            const auto fixed = runtimeWorld.simulation.publishedFixedStepIndex;
            for (auto phase : {RuntimeWorld::FixedPhase::Integration, RuntimeWorld::FixedPhase::Publication}) {
                runtimeWorld.simulation.fixedPhase = phase;
                cameraObject->GetTransform()->SetPosition(source.position + glm::vec3(4, 0, 0));
                sceneManager.RequestPausedAuthorPresentation();
                const auto serial = runtimeWorld.pausedAuthor.requested;
                sceneManager.Update(0.0f);
                const auto display = bridge.AcquireLatestDisplayPublication(runtimeWorld.id);
                Require(display && display != published && display->world->IsPausedAuthorPresentation() &&
                            display->world->PausedAuthor().revision == serial && !runtimeWorld.pausedAuthor.Pending(),
                        "paused view edit waited for the next simulation step");
                const auto *view = display->world->FindView(source.cameraId);
                Require(view && view->pausedAuthor.revision == serial && !view->completedWorldFrame &&
                            view->position == source.position && display->worldUI == published->worldUI &&
                            !display->world->IsSharedSceneView(),
                        "paused view exposed a live camera or lost the completed UI");
                Require(runtimeWorld.simulation.fixedPhase == phase &&
                            runtimeWorld.simulation.publishedFixedStepIndex == fixed &&
                            bridge.AcquireLatestRuntimePublication(runtimeWorld.id) == published,
                        "display edit published a partial Fixed or replaced the completed game frame");
            }
            runtimeWorld.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
            sceneManager.SetRuntimeFramePublicationCallbacks({}, {});
        }

        runtime.reset();
        host.reset();
        backend->ReleaseSurface();
        backend->WaitIdle();
        backend->ReleasePresentation();
        backend.reset();
    } catch (...) {
        SDL_DestroyWindow(window);
        SDL_Quit();
        throw;
    }
    SDL_DestroyWindow(window);
    SDL_Quit();
}

} // namespace

int main()
{
    infernux::JobSystem::Initialize(2);
    try {
        Run();
        infernux::JobSystem::Shutdown();
        std::printf("RHI render host contract: ok\n");
        return 0;
    } catch (const std::exception &error) {
        infernux::JobSystem::Shutdown();
        std::fprintf(stderr, "RHI render host contract failed: %s\n", error.what());
        return 1;
    }
}
