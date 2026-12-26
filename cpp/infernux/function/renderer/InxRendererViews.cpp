#include "CameraRenderOutput.h"
#include "GameScreenOutputs.h"
#include "InxRenderer.h"
#include "SceneRenderGraph.h"
#include "ScriptableRenderContext.h"
#include "gui/InxGUI.h"
#include "gui/InxScreenUIRenderer.h"
#include "host/RendererBackendHost.h"
#include "particle/ParticleGpuSystemManager.h"
#include "rhi/RhiRenderTexture.h"
#include <algorithm>
#include <core/types/ShaderTypes.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <function/scene/Camera.h>
#include <function/scene/GameObject.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <iterator>
#include <platform/window/InxView.h>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{
// ============================================================================
// Game Camera Render Target
// ============================================================================

Camera *InxRenderer::FindGameCamera()
{
    Scene *activeScene = SceneManager::Instance().GetActiveScene();
    if (!activeScene)
        return nullptr;

    Camera *editorCam = SceneManager::Instance().GetEditorCameraController().GetCamera();
    return activeScene->FindGameCamera(editorCam);
}

std::vector<Camera *> InxRenderer::FindGameCameras()
{
    Scene *activeScene = SceneManager::Instance().GetActiveScene();
    if (!activeScene)
        return {};
    Camera *editorCam = SceneManager::Instance().GetEditorCameraController().GetCamera();
    return activeScene->GetActiveGameCameras(editorCam);
}

void InxRenderer::PrepareWorldRenderInputs()
{
    for (Camera *camera : FindGameCameras()) {
        const auto output = GetCameraOutputTexture(*camera);
        const auto config = GameScreens().Config(SceneManager::Instance().CurrentWorld().id);
        const auto target = output ? output->Acquire() : nullptr;
        ConfigureCameraRenderExtent(*camera, target.get(), config.width, config.height);
    }
}

bool InxRenderer::PublishRuntimeRenderFrame(RuntimeWorld &world, bool pausedAuthor)
{
    if (!m_renderPipeline)
        return !pausedAuthor;
    const WorldExecutionScope ownerScope(&world);
    const auto output = GameScreens().Touch(world.id);
    const GameScreenSourceConfig raster{output->id, output->generation, output->config, output->samples};
    PrepareWorldRenderInputs();
    if (pausedAuthor)
        return SceneRenderBridge::Instance().PublishPausedAuthorPresentation(
            world,
            [this](auto &publication, const auto *previous) { return CaptureRuntimeViewPlans(publication, previous); },
            m_renderPolicyRevision, raster, *m_renderPipeline);
    return SceneRenderBridge::Instance().PublishRuntimeFrame(
        world,
        [this](auto &publication, const auto *previous) { return CaptureRuntimeViewPlans(publication, previous); },
        m_renderPolicyRevision, raster);
}

bool InxRenderer::PrepareInitialFullscreenShaders(uint64_t worldId, uint64_t cameraId,
                                                  const RenderGraphDescription &description)
{
    auto &registry = AssetRegistry::Instance();
    const auto world = m_initialFullscreenShaderLoads.find(worldId);
    const auto clearCamera = [&] {
        if (world == m_initialFullscreenShaderLoads.end())
            return;
        world->second.erase(cameraId);
        if (world->second.empty())
            m_initialFullscreenShaderLoads.erase(world);
    };
    const FullscreenShaderLoads *previous = nullptr;
    if (world != m_initialFullscreenShaderLoads.end()) {
        const auto camera = world->second.find(cameraId);
        if (camera != world->second.end())
            previous = &camera->second;
    }
    FullscreenShaderLoads pending;
    bool ready = true;
    for (const auto &pass : description.passes) {
        for (const auto &command : pass.commands) {
            if (command.type != GraphCommandType::FullscreenQuad)
                continue;
            const auto guid = ResolveFullscreenShaderGuid(command.shaderName);
            if (guid.empty() || registry.IsLoaded(guid) || pending.count(guid))
                continue;

            std::shared_ptr<AssetLoadTicket> ticket;
            if (previous) {
                const auto found = previous->find(guid);
                if (found != previous->end())
                    ticket = found->second;
            }
            try {
                if (!ticket)
                    ticket = registry.BeginLoadAsset(guid, ResourceType::Shader);
                if (!registry.TryCommitAssetLoad(ticket)) {
                    pending.emplace(guid, std::move(ticket));
                    ready = false;
                }
            } catch (const AssetLoadSuperseded &) {
                ready = false;
            } catch (const std::exception &error) {
                clearCamera();
                throw ShaderProgramSelectionError(error.what());
            }
        }
    }
    if (pending.empty())
        clearCamera();
    else
        m_initialFullscreenShaderLoads[worldId].insert_or_assign(cameraId, std::move(pending));
    if (!ready)
        RequestFullSpeedFrame();
    return ready;
}

bool InxRenderer::CaptureRuntimeViewPlans(RenderWorldPublication &publication, const RenderWorldPublication *previous)
{
    const auto &frame = publication.world;
    // Seal participation once, before any view-specific UI preparation. A
    // pending texture may yield repeatedly without rerunning selection.
    for (const auto &view : frame->Views()) {
        if (view.editorView || publication.plans.count(view.cameraId) ||
            publication.viewParticipation.count(view.cameraId))
            continue;
        std::optional<bool> participates;
        if (previous) {
            const auto retained = previous->plans.find(view.cameraId);
            if (retained != previous->plans.end())
                participates = retained->second->state != RenderViewPlanState::Skipped;
            else {
                const auto selected = previous->viewParticipation.find(view.cameraId);
                if (selected != previous->viewParticipation.end())
                    participates = selected->second;
            }
        }
        if (!participates.has_value()) {
            auto *source = SceneManager::Instance().FindRuntimeWorld(view.worldId);
            if (!source)
                throw std::logic_error("View participation requires its live source World");
            const WorldExecutionScope owner(source);
            participates = m_renderPipeline->ShouldRenderView(view);
        }
        publication.viewParticipation.emplace(view.cameraId, *participates);
        if (!*participates) {
            const auto existing = m_gameRenderGraphs.find(view.cameraId);
            auto *graph = existing == m_gameRenderGraphs.end() ? nullptr : existing->second.get();
            ScriptableRenderContext selection(m_vkCore.get(), graph, m_viewRequestSerial, {}, frame, view, true);
            selection.SkipView();
            publication.plans.emplace(view.cameraId, selection.CapturePlan());
        }
    }
    if (!publication.PrepareWorldUI(*m_renderPipeline, previous))
        return false;
    // Finish every view's engine UI/layout/readiness before any authored view delegate.
    if (frame->IsPausedAuthorPresentation()) {
        for (const auto &view : frame->Views()) {
            if (view.editorView || publication.plans.count(view.cameraId))
                continue;
            if (previous) {
                const auto retained = previous->plans.find(view.cameraId);
                if (retained != previous->plans.end()) {
                    if (retained->second->ui)
                        publication.preparedUI[view.cameraId] = retained->second->ui;
                    continue;
                }
            }
            const auto existing = m_gameRenderGraphs.find(view.cameraId);
            auto *graph = existing == m_gameRenderGraphs.end() ? nullptr : existing->second.get();
            ScriptableRenderContext prepare(m_vkCore.get(), graph, m_viewRequestSerial, {}, frame, view, true);
            if (!publication.PrepareViewUI(*m_renderPipeline, prepare))
                return false;
        }
    }
    for (const auto &view : frame->Views()) {
        if (view.editorView || publication.plans.find(view.cameraId) != publication.plans.end())
            continue;
        const auto existing = m_gameRenderGraphs.find(view.cameraId);
        auto *graph = existing == m_gameRenderGraphs.end() ? nullptr : existing->second.get();
        // The capture constructor selects the retained view's actual World
        // and assigns both scene and gizmo scene before invoking its delegate.
        ScriptableRenderContext context(m_vkCore.get(), graph, m_viewRequestSerial, {}, frame, view, true);
        if (!graph)
            context.SetInitialFullscreenPreparation(
                [this, worldId = view.worldId, cameraId = view.cameraId](const auto &description) {
                    return PrepareInitialFullscreenShaders(worldId, cameraId, description);
                });
        if (publication.worldUI)
            context.SetWorldUISnapshot(publication.worldUI);
        const auto ui = publication.preparedUI.find(view.cameraId);
        if (ui != publication.preparedUI.end())
            context.SetScreenUISnapshot(ui->second);
        std::shared_ptr<const RenderViewPlan> retained;
        if (previous) {
            const auto found = previous->plans.find(view.cameraId);
            if (found != previous->plans.end())
                retained = found->second;
        }
        // Participation was sealed before preparation, including retained
        // omissions. A retained participating view keeps its immutable UI.
        if (retained && retained->ui)
            context.SetScreenUISnapshot(retained->ui);
        m_renderPipeline->Render(context, context.GetView());
        const auto plan = context.CapturePlan();
        if (plan->state == RenderViewPlanState::Pending ||
            (plan->state == RenderViewPlanState::Submitted && !plan->HasCompletedScreenUI()))
            return false;
        publication.plans.emplace(view.cameraId, plan);
    }
    GameScreenColorContract screenColor;
    for (const auto &view : frame->Views()) {
        const auto plan = publication.plans.find(view.cameraId);
        if (view.editorView || view.renderToTexture || plan == publication.plans.end() ||
            plan->second->state != RenderViewPlanState::Submitted || !plan->second->graph)
            continue;
        screenColor.Append(plan->second->graph->outputDisplayEncoded,
                           PreservesCameraScreenColor(view.rect, view.clearFlags));
    }
    // Invalid presentation must not stall a completed simulation frame. The
    // sealed contract is diagnosed here and withheld at screen admission;
    // later logical frames can capture a corrected author without replaying F.
    (void)GameScreens().ValidateColorContract(frame->WorldId(), screenColor, false);
    publication.screenColor = screenColor;
    m_initialFullscreenShaderLoads.erase(frame->WorldId());
    return true;
}

void InxRenderer::RefreshRuntimeViewPlans()
{
    auto &manager = SceneManager::Instance();
    bool pending = false;
    if (m_renderPipeline && manager.IsRuntimeWorldManagementActive()) {
        auto &bridge = SceneRenderBridge::Instance();
        for (const auto worldId : manager.GetRuntimeWorldIds()) {
            const auto previous = bridge.AcquireLatestDisplayPublication(worldId);
            if (!previous || !previous->screenConfig)
                continue;
            const auto output = GameScreens().Touch(worldId);
            if (previous->renderPolicyRevision == m_renderPolicyRevision &&
                previous->screenConfig->samples == output->samples)
                continue;
            auto raster = *previous->screenConfig;
            raster.samples = output->samples;
            // Projection, viewport and UI layout still belong to the sealed F.
            // A simultaneous desired resize is adopted by a later real F.
            if (raster.config == output->config)
                raster.generation = output->generation;
            if (!bridge.RefreshRuntimeViewPlans(previous, m_renderPolicyRevision, raster,
                                                [this](auto &publication, const auto *retained) {
                                                    return CaptureRuntimeViewPlans(publication, retained);
                                                }))
                pending = true;
        }
    }
    m_runtimeViewPlansDirty = pending;
}

bool InxRenderer::IsStepScreenComplete(RuntimeWorld &world)
{
    if (!m_renderPipeline || !m_gameScreenOutputs || !m_gameScreenOutputs->Requested(world.id)) {
        m_stepScreenSamples.erase(world.id);
        return true;
    }
    const auto publication = SceneRenderBridge::Instance().AcquireLatestRuntimePublication(world.id);
    if (!publication || publication->world->WorldId() != world.id || publication->world->IsPausedAuthorPresentation() ||
        publication->world->SimulationEpoch() != world.simulation.simulationEpoch ||
        publication->world->CompletedWorldFrame() != world.simulation.frameTime.frameCount)
        return false;
    if (!publication->HasScreenViews())
        return true; // This exact completed Step has no participating screen view.
    auto &sample = m_stepScreenSamples[world.id];
    const bool sceneStartup = world.simulation.scenePresentation == RuntimeWorld::ScenePresentation::AwaitPixels;
    const auto matches = [&world, &publication, sceneStartup](const auto &value) {
        return value && value->source && !value->source->IsPausedAuthorPresentation() && value->worldId == world.id &&
               value->simulationEpoch == world.simulation.simulationEpoch &&
               value->completedWorldFrame == world.simulation.frameTime.frameCount &&
               (!sceneStartup || value->source == publication->world);
    };
    if (sample && !matches(sample))
        sample.reset();
    if (!sample) {
        const auto status = m_gameScreenOutputs->Status(world.id);
        // First actually accepted matching sample pins the Step's obligation.
        if (matches(status.accepted))
            sample = status.accepted;
        else if (matches(status.completed))
            sample = status.completed;
        if (!sample && !status.error.empty()) {
            m_stepScreenSamples.erase(world.id);
            // The producer reports the error. This gate resolves the Step request
            // without publishing a pixel sample.
            return true;
        }
    }
    if (!sample || !sample->receipt->IsSettled())
        return false;
    m_stepScreenSamples.erase(world.id);
    return true;
}

void InxRenderer::RetireUnrequestedScreenGraphs(uint64_t worldId)
{
    if (m_gameScreenOutputs && m_gameScreenOutputs->Requested(worldId))
        return;
    // A screen consumer going away does not change the last Game extent.
    // Keep the existing relative camera textures until an extent is requested.
    std::vector<uint64_t> cameras;
    for (const auto &[camera, owner] : m_gameGraphWorlds)
        if (owner == worldId && !m_gameRenderGraphs.at(camera)->HasOutputTexture())
            cameras.push_back(camera);
    for (const auto camera : cameras)
        RetireGameCameraGraph(camera);
}

void InxRenderer::DetachScheduledView(SceneRenderGraph *graph)
{
    const auto remove = [graph](auto &views) {
        views.erase(
            std::remove_if(views.begin(), views.end(), [graph](const auto &view) { return view.graph == graph; }),
            views.end());
    };
    remove(m_scheduledViews);
    remove(m_nextScheduledViews);
    // The next CollectRequestedViews/UpdateViewSchedule rebuilds the index DAG.
    // No removed raw pointer may survive in an old scheduled vector meanwhile.
    m_viewSchedule = {};
    m_viewScheduleDirty = true;
    if (m_vkCore && (m_vkCore->UsesDrawCalls(&graph->GetCachedDrawCalls()) ||
                     m_vkCore->UsesShadowDrawCalls(&graph->GetCachedShadowDrawCalls()))) {
        m_vkCore->SetDrawBufferBindings(nullptr);
        m_vkCore->ReleaseActiveDrawLists();
    }
}

void InxRenderer::RetireGameCameraGraph(uint64_t cameraId)
{
    if (const auto transition = m_gameLightingTransitions.find(cameraId);
        transition != m_gameLightingTransitions.end()) {
        RetireDetachedGameGraph(std::move(transition->second.graph));
        m_gameLightingTransitions.erase(transition);
    }
    const auto found = m_gameRenderGraphs.find(cameraId);
    if (found == m_gameRenderGraphs.end())
        return;
    auto *graph = found->second.get();
    if (m_gameRenderGraph == graph)
        m_gameRenderGraph = nullptr;
    DetachScheduledView(graph);
    auto retired = std::move(found->second);
    m_gameRenderGraphs.erase(found);
    m_gameGraphWorlds.erase(cameraId);
    m_cameraRenderRequests.erase(cameraId);
    RetireDetachedGameGraph(std::move(retired));
}

void InxRenderer::RetireDetachedGameGraph(std::unique_ptr<SceneRenderGraph> graph)
{
    if (!graph)
        return;
    std::shared_ptr<SceneRenderGraph> retired(std::move(graph));
    if (retired->HasAnyExternalQueueOwnershipReleases()) {
        m_retiringGameGraphs.push_back(std::move(retired));
        RequestFullSpeedFrame();
    } else {
        const auto epoch = m_vkCore->GetLastReservedCompletionEpoch();
        m_vkCore->GetRetirementQueue().RetireAfter(epoch, [retired = std::move(retired)] {});
    }
}

void InxRenderer::RetireRuntimeRenderFrame(uint64_t worldId, bool keepScreenConsumers)
{
    m_initialFullscreenShaderLoads.erase(worldId);
    std::vector<uint64_t> cameras;
    for (const auto &[camera, owner] : m_gameGraphWorlds)
        if (owner == worldId)
            cameras.push_back(camera);
    for (const auto camera : cameras)
        RetireGameCameraGraph(camera);
    SceneRenderBridge::Instance().RetireRuntimeWorld(worldId);
    m_stepScreenSamples.erase(worldId);
    if (m_gameScreenOutputs)
        m_gameScreenOutputs->Retire(worldId, keepScreenConsumers);
    m_cachedGameCameras.erase(std::remove_if(m_cachedGameCameras.begin(), m_cachedGameCameras.end(),
                                             [worldId](const auto *view) { return view->worldId == worldId; }),
                              m_cachedGameCameras.end());
    if (m_cachedGameCamera && m_cachedGameCamera->worldId == worldId)
        m_cachedGameCamera = nullptr;
    if (m_cachedGameFrame && m_cachedGameFrame->WorldId() == worldId)
        m_cachedGameFrame.reset();
    m_cachedGameFrames.erase(std::remove_if(m_cachedGameFrames.begin(), m_cachedGameFrames.end(),
                                            [worldId](const auto &frame) { return frame->WorldId() == worldId; }),
                             m_cachedGameFrames.end());
    m_gameCameraCacheValid = false;
    m_gameSources.erase(worldId);
    m_gamePublications.erase(worldId);
    m_pendingWorldMeshMaterialHints.erase(worldId);
    if (m_cameraPreviewFrame && m_cameraPreviewFrame->WorldId() == worldId) {
        m_cameraPreviewFrame.reset();
        const auto epoch = m_vkCore->GetLastReservedCompletionEpoch();
        auto &retirement = m_vkCore->GetRetirementQueue();
        auto target = std::move(m_sceneCameraPreviewTarget);
        if (m_sceneCameraPreviewGraph) {
            DetachScheduledView(m_sceneCameraPreviewGraph.get());
            std::shared_ptr<SceneRenderGraph> graph(m_sceneCameraPreviewGraph.release(),
                                                    [target = std::move(target)](SceneRenderGraph *view) mutable {
                                                        delete view;
                                                        target.reset();
                                                    });
            if (graph->HasAnyExternalQueueOwnershipReleases()) {
                m_retiringGameGraphs.push_back(std::move(graph));
                RequestFullSpeedFrame();
            } else {
                retirement.RetireAfter(epoch, [graph = std::move(graph)] {});
            }
        }
    }
    RefreshPrimaryScreenAliases();
}

std::shared_ptr<rhi::RenderTexture> InxRenderer::GetCameraOutputTexture(Camera &camera)
{
    return PrepareCameraRenderOutput(camera, m_vkCore->GetRhiDevice(),
                                     [this](const std::string &guid) { return LoadRenderTexture(guid); });
}

void InxRenderer::RequestCameraRender(Camera &camera)
{
    if (camera.GetRenderToTexture() && camera.GetRenderOnDemand()) {
        m_cameraRenderRequests[camera.GetComponentID()][m_cameraRequestSerial % 2] = m_cameraRequestSerial;
        RequestFullSpeedFrame();
    }
}

SceneRenderGraph *InxRenderer::EnsureGameRenderGraph(const RenderViewData *camera)
{
    if (!camera || !m_vkCore)
        return nullptr;
    auto *screen = GameScreens().Work(camera->worldId);
    if (!camera->outputGeneration && (camera->renderToTexture || !screen))
        return nullptr;
    auto found = m_gameRenderGraphs.find(camera->cameraId);
    if (found == m_gameRenderGraphs.end()) {
        auto graph = std::make_unique<SceneRenderGraph>();
        if (!graph->Initialize(m_vkCore.get(), screen, rhi::RenderViewKind::Game, camera->outputTexture,
                               camera->outputGeneration))
            return nullptr;
        graph->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());
        graph->SetEffectiveMsaaSamples(GetMsaaSamples());
        found = m_gameRenderGraphs.emplace(camera->cameraId, std::move(graph)).first;
        m_gameGraphWorlds[camera->cameraId] = camera->worldId;
    }
    if (m_gameGraphWorlds.at(camera->cameraId) != camera->worldId)
        throw std::logic_error("Game Camera graph changed its actual World owner");
    auto *graph = found->second.get();
    if (!camera->renderToTexture) {
        const auto admission = GameScreens().Admitted(camera->worldId);
        if (!admission || admission->source != m_gameSources.at(camera->worldId))
            throw std::logic_error("Screen graph requires its original immutable admission");
        graph->SetEffectiveMsaaSamples(static_cast<int>(admission->samples));
        graph->BindScreenOutput(screen, GameScreens().WorkOwner(camera->worldId), admission);
    }
    graph->SetOutputTextureGeneration(camera->outputTexture, camera->outputGeneration);
    if (!graph->SetCameraViewport(*camera))
        return nullptr;
    if (!camera->renderToTexture) {
        if (const auto pending = m_pendingWorldMeshMaterialHints.find(camera->worldId);
            pending != m_pendingWorldMeshMaterialHints.end()) {
            std::vector<std::shared_ptr<InxMaterial>> hinted;
            hinted.reserve(pending->second.size());
            for (const auto &weakMaterial : pending->second) {
                if (auto material = weakMaterial.lock())
                    hinted.push_back(std::move(material));
            }
            m_pendingWorldMeshMaterialHints.erase(pending);
            if (!hinted.empty())
                graph->QueueMeshMaterials(hinted);
        }
    }
    if (m_cachedGameCamera && m_cachedGameCamera->cameraId == camera->cameraId)
        m_gameRenderGraph = graph;
    RefreshPrimaryScreenAliases();
    return graph;
}

void InxRenderer::SubmitGameViewPlan(SceneRenderGraph &active, const RenderViewData &view,
                                     const EditorGizmosContext &content,
                                     const std::shared_ptr<const RenderViewPlan> &plan)
{
    const auto previous = active.GetAppliedPlan();
    const auto execute = [&](SceneRenderGraph &graph, const std::shared_ptr<const RenderViewPlan> &selected) {
        graph.SetBillboardViewMatrix(view.view);
        ScriptableRenderContext context(m_vkCore.get(), &graph, m_viewRequestSerial, content, *selected);
        return context.ExecutePlan(selected);
    };
    // A single independent camera can keep rendering the same World's new
    // snapshots while another lighting graph prepares its local resources.
    const bool switching =
        !view.renderToTexture && previous && previous->graph && plan->graph && active.HasExecutedCurrentGraph() &&
        previous->view->simulationEpoch == view.simulationEpoch &&
        !PreservesCameraScreenColor(view.rect, view.clearFlags) && previous->draws.empty() &&
        previous->commands.empty() && plan->draws.empty() && plan->commands.empty() &&
        IsLightingGraphTransition(*previous->graph, *plan->graph) &&
        std::count_if(m_cachedGameCameras.begin(), m_cachedGameCameras.end(), [&](const auto *camera) {
            return !camera->renderToTexture && camera->worldId == view.worldId;
        }) == 1;
    auto found = m_gameLightingTransitions.find(view.cameraId);
    if (found != m_gameLightingTransitions.end() &&
        (!switching || found->second.sourceRevision != plan->graph->sourceRevision)) {
        RetireDetachedGameGraph(std::move(found->second.graph));
        m_gameLightingTransitions.erase(found);
        found = m_gameLightingTransitions.end();
    }
    if (!switching) {
        (void)execute(active, plan);
        return;
    }

    const auto admission = GameScreens().Admitted(view.worldId);
    auto *target = GameScreens().Work(view.worldId);
    if (found == m_gameLightingTransitions.end()) {
        auto &transition = m_gameLightingTransitions[view.cameraId];
        transition.sourceRevision = plan->graph->sourceRevision;
        auto graph = std::make_unique<SceneRenderGraph>();
        if (graph->Initialize(m_vkCore.get(), target, rhi::RenderViewKind::Game, {}, {},
                              active.GetRenderViewContext().id)) {
            graph->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());
            graph->RetainPreparedRayGeometry(active);
            transition.graph = std::move(graph);
        }
        found = m_gameLightingTransitions.find(view.cameraId);
    }
    auto &candidate = found->second.graph;
    if (candidate) {
        candidate->SetEffectiveMsaaSamples(static_cast<int>(admission->samples));
        candidate->BindScreenOutput(target, GameScreens().WorkOwner(view.worldId), admission);
        candidate->SetScreenUIRenderer(m_screenUIRenderer.get());
        if (candidate->SetCameraViewport(view) && execute(*candidate, plan)) {
            if (plan->world->Lighting())
                candidate->StageCameraLighting(plan->world->Lighting(), view);
            candidate->EnsureGraphBuilt();
            const bool uiReady =
                candidate->PrepareUIPipelines(!SceneManager::Instance().IsRuntimeWorldManagementActive());
            if (uiReady && candidate->IsGraphBuilt() && !candidate->HasRejectedOutput() &&
                !candidate->HasPendingBufferInputs()) {
                const auto access = candidate->GetResourceAccess();
                if (access.admitted && access.pendingResults.empty() &&
                    std::none_of(access.reads.begin(), access.reads.end(),
                                 [](const auto &read) { return read.requiresProducer; })) {
                    DetachScheduledView(&active);
                    auto &committed = m_gameRenderGraphs.at(view.cameraId);
                    auto retired = std::move(committed);
                    committed = std::move(candidate);
                    if (m_gameRenderGraph == &active)
                        m_gameRenderGraph = committed.get();
                    m_gameLightingTransitions.erase(found);
                    RetireDetachedGameGraph(std::move(retired));
                    return;
                }
                RetireDetachedGameGraph(std::move(candidate));
            } else if (candidate->HasRejectedOutput()) {
                RetireDetachedGameGraph(std::move(candidate));
            } else {
                candidate->KeepGeometryResident();
                RequestFullSpeedFrame();
            }
        } else {
            RetireDetachedGameGraph(std::move(candidate));
        }
    }

    auto retained = std::make_shared<RenderViewPlan>(*plan);
    retained->graph = previous->graph;
    retained->parameters = previous->parameters;
    (void)execute(active, retained);
}

bool InxRenderer::HasAcceptedGameFrame(const RuntimeWorld &world) const
{
    // The editor's Game panel subscribes independently of the Player's
    // built-in screen. In both cases the actual output owns the render turn.
    if (!m_gameScreenOutputs || world.simulation.isPaused)
        return true;
    const auto output = m_gameScreenOutputs->Find(world.id);
    if (!output || !output->HasPresentationConsumer() || !output->error.empty())
        return true;
    const auto publication = SceneRenderBridge::Instance().AcquireLatestDisplayPublication(world.id);
    if (!publication || publication->world->IsPausedAuthorPresentation() ||
        publication->world->SimulationEpoch() != world.simulation.simulationEpoch || !publication->screenConfig ||
        publication->screenConfig->generation != output->generation || !publication->HasScreenViews())
        return true;
    return output->acceptedSource == publication->world || output->omittedSource.lock() == publication->world;
}

bool InxRenderer::HasPendingGameLightingTransition(uint64_t cameraId) const
{
    const auto found = m_gameLightingTransitions.find(cameraId);
    return found != m_gameLightingTransitions.end() && found->second.graph != nullptr;
}

bool InxRenderer::ShouldRenderGameCamera(const RenderViewData *camera, bool allowScreen) const
{
    if (SceneManager::Instance().IsRuntimeWorldManagementActive() &&
        !m_gamePublications.at(camera->worldId)->Participates(camera->cameraId))
        return false;
    if (camera->renderToTexture) {
        const auto request = m_cameraRenderRequests.find(camera->cameraId);
        return camera->outputGeneration && (!camera->renderOnDemand ||
                                            (request != m_cameraRenderRequests.end() && m_viewRequestSerial != 0 &&
                                             request->second[m_viewRequestSerial % 2] == m_viewRequestSerial) ||
                                            HasPendingCapture(CaptureSource::Camera, camera->cameraId));
    }
    const bool captureNeedsOutput =
        std::any_of(m_pendingCaptures.begin(), m_pendingCaptures.end(), [camera](const auto &capture) {
            return capture.source == CaptureSource::Game && capture.gameWorldId == camera->worldId &&
                   !capture.gameSample;
        });
    if ((!allowScreen && !captureNeedsOutput &&
         !(m_gameScreenOutputs && m_gameScreenOutputs->Required(camera->worldId))) ||
        !m_gameScreenOutputs || !m_gameScreenOutputs->Requested(camera->worldId))
        return false;
    return m_gameScreenOutputs->Due(camera->worldId, m_gameSources.at(camera->worldId),
                                    HasPendingGameLightingTransition(camera->cameraId));
}

std::vector<SceneRenderGraph *>
InxRenderer::CollectRequestedViews(bool sceneActive, bool gameActive,
                                   const std::vector<uint64_t> &skippedAuthorGameCameras)
{
    m_nextScheduledViews.clear();
    const auto add = [&](SceneRenderGraph *graph, bool scene) {
        if (!graph || !graph->IsViewRequested(m_viewRequestSerial))
            return false;
        m_nextScheduledViews.push_back({graph, graph->GetRenderViewContext().id, 0, scene});
        return true;
    };
    std::vector<SceneRenderGraph *> retainedScreenViews;
    if (sceneActive && !add(m_sceneRenderGraph.get(), true) && m_sceneRenderGraph && m_consumedSceneFrame.submitted)
        retainedScreenViews.push_back(m_sceneRenderGraph.get());
    for (const auto *camera : m_cachedGameCameras) {
        const auto view = m_gameRenderGraphs.find(camera->cameraId);
        if (view == m_gameRenderGraphs.end())
            continue;
        auto *graph = view->second.get();
        if (gameActive && add(graph, false))
            continue;
        if (camera->renderToTexture || !m_gameScreenOutputs || !m_gameScreenOutputs->Requested(camera->worldId) ||
            (!graph->HasCachedDrawCalls() && !graph->HasCachedShadowDrawCalls()))
            continue;
        const auto publication = m_gamePublications.find(camera->worldId);
        if ((publication != m_gamePublications.end() && !publication->second->Participates(camera->cameraId)) ||
            std::find(skippedAuthorGameCameras.begin(), skippedAuthorGameCameras.end(), camera->cameraId) !=
                skippedAuthorGameCameras.end())
            continue;
        // A desktop-only opportunity between Game samples still owns this screen's geometry bindings.
        retainedScreenViews.push_back(graph);
    }
    add(m_sceneCameraPreviewGraph.get(), false);
    return retainedScreenViews;
}

void InxRenderer::UpdateViewSchedule()
{
    auto &scenes = SceneManager::Instance();
    const auto authorWorld = scenes.AuthoringWorld().id;
    const bool authoring = !scenes.IsRuntimeWorldManagementActive();
    auto *authorParticleWarmup =
        authoring && !m_authoringParticlePrograms.empty() ? GetParticleGpuSystemManager() : nullptr;
    // The last admitted screen view composites the screen-space lists.
    // Prepare from the end to assign that owner before building each view.
    std::unordered_set<uint64_t> screenUIOwners;
    std::unordered_set<uint64_t> rejectedWorlds;
    for (auto entry = m_nextScheduledViews.rbegin(); entry != m_nextScheduledViews.rend(); ++entry) {
        auto &view = *entry;
        const bool game = view.graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game;
        const auto &camera = view.graph->GetCachedCameraView();
        const uint64_t owner = camera.worldId;
        const bool ownsScreenUI = game && !view.graph->HasOutputTexture() && !screenUIOwners.count(owner);
        if (game)
            view.graph->SetScreenUIRenderer(m_screenUIRenderer.get(), ownsScreenUI);
        view.graph->EnsureGraphBuilt();
        if (authorParticleWarmup && owner == authorWorld)
            view.graph->PrepareAuthoringParticlePipelines(*authorParticleWarmup, m_authoringParticlePrograms,
                                                          m_authoringParticleRevision);
        if (view.graph->HasRejectedOutput()) {
            view.admitted = false;
            view.waitingForResult = false;
            if (game && !camera.renderToTexture) {
                rejectedWorlds.insert(owner);
                if (const auto output = GameScreens().Find(owner)) {
                    const auto *error = view.graph->GetWorldRayMaterialError();
                    output->error = error ? "World ray material preparation failed: " + *error
                                          : "Scene render graph preparation failed. See Console.";
                    GameScreens().WaitForPublication(owner, {});
                }
            }
            continue;
        }
        if (view.graph->HasPendingPipelines())
            RequestFullSpeedFrame();
        const bool uiReady = view.graph->PrepareUIPipelines(authoring && owner == authorWorld);
        view.waitingForResult = !uiReady || view.graph->HasPendingBufferInputs();
        // An authored input can depend on a future script frame. An unavailable GPU slot or a pending
        // geometry upload, on the other hand, must keep precisely this World frame queued for drawing.
        if (view.waitingForResult && view.graph->HasPendingResultInputs()) {
            if (view.scene)
                m_consumedSceneFrame = {owner, camera.simulationEpoch, camera.completedWorldFrame};
            else if (game && !camera.renderToTexture) {
                const auto output = m_gameScreenOutputs->Find(owner);
                if (output && output->admission)
                    output->omittedSource = output->admission->source;
            }
        }
        view.admitted = !view.waitingForResult && view.graph->AdmitGraphEvents(m_graphEventInterests);
        view.accessRevision = view.graph->GetResourceAccessRevision();
        if (view.admitted && ownsScreenUI)
            screenUIOwners.insert(owner);
    }
    for (const auto world : rejectedWorlds)
        GameScreens().RejectUnsubmittedSource(world);
    std::unordered_map<uint64_t, GameScreenColorContract> screenColors;
    bool waitingForResults = false;
    for (auto &view : m_nextScheduledViews) {
        const auto &camera = view.graph->GetCachedCameraView();
        if (view.graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game && !camera.renderToTexture) {
            if (rejectedWorlds.count(camera.worldId)) {
                view.admitted = false;
                view.waitingForResult = false;
            } else {
                screenColors[camera.worldId].Append(view.graph->OutputDisplayEncoded(),
                                                    PreservesCameraScreenColor(camera.rect, camera.clearFlags));
            }
        }
        waitingForResults |= view.waitingForResult;
    }
    for (const auto &[world, color] : screenColors) {
        if (!GameScreens().ValidateColorContract(world, color))
            for (auto &view : m_nextScheduledViews)
                if (view.graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game &&
                    view.graph->GetCachedCameraView().worldId == world && !view.graph->HasOutputTexture())
                    view.admitted = false;
    }
    const bool changed = m_scheduledViews != m_nextScheduledViews;
    if (!waitingForResults && !changed && !m_viewScheduleDirty)
        return;
    m_viewScheduleDirty = false;
    m_scheduledViews.swap(m_nextScheduledViews);
    ++m_viewScheduleBuildCount;
    std::vector<RenderViewAccess> accesses;
    accesses.reserve(m_scheduledViews.size());
    try {
        for (const auto &view : m_scheduledViews) {
            accesses.push_back(view.graph->GetResourceAccess());
            accesses.back().admitted = view.admitted;
        }
        m_viewSchedule = RenderViewSchedule::Build(accesses);
        for (auto *input : m_viewSchedule.cyclicInputs)
            input->MarkResultCycle();
        if (changed) {
            for (const auto index : m_viewSchedule.missingProducers)
                INXLOG_WARN("Render view ", m_scheduledViews[index].viewId, " is waiting for a RenderTexture producer");
            for (const auto index : m_viewSchedule.feedbackViews)
                INXLOG_ERROR("Render view ", m_scheduledViews[index].viewId, " samples its own RenderTexture output");
        }
    } catch (const std::invalid_argument &error) {
        m_viewSchedule = {};
        if (changed)
            INXLOG_ERROR("Render view publication failed: ", error.what());
    }
}

const std::vector<const RenderViewData *> &InxRenderer::FindGameCamerasCached()
{
    auto &bridge = SceneRenderBridge::Instance();
    std::vector<std::shared_ptr<const RenderWorldFrame>> frames;
    m_gameSources.clear();
    m_gamePublications.clear();
    const bool runtimeManaged = SceneManager::Instance().IsRuntimeWorldManagementActive();
    if (runtimeManaged) {
        for (const auto &latest : bridge.AcquirePreparedRuntimePublications()) {
            const auto worldId = latest->world->WorldId();
            if (m_gameScreenOutputs) {
                m_gameScreenOutputs->ObserveScreenCamera(worldId, latest->HasScreenViews());
                const auto output = m_gameScreenOutputs->Find(worldId);
                // An admitted frame waiting for a future script result owns a
                // frozen input. A newer frame can supply the result.
                if (output && output->admission && output->admission->source != latest->world &&
                    output->omittedSource.lock() == output->admission->source && latest->screenConfig &&
                    latest->screenConfig->generation == output->generation)
                    m_gameScreenOutputs->RejectUnsubmittedSource(worldId);
            }
            const auto admitted = m_gameScreenOutputs ? m_gameScreenOutputs->Admitted(worldId) : nullptr;
            const auto publication = admitted ? admitted->publication : latest;
            if (!publication || (admitted && publication->world != admitted->source))
                throw std::logic_error("Admitted screen work lost its exact complete World publication");
            frames.push_back(publication->world);
            m_gameSources.emplace(worldId, publication->world);
            m_gamePublications.emplace(worldId, publication);
        }
    } else if (auto latest = bridge.AcquirePreparedGameFrame()) {
        if (m_gameScreenOutputs)
            m_gameScreenOutputs->ObserveAuthoringScene(latest->WorldId(), latest->ActiveSceneId());
        const auto admitted = m_gameScreenOutputs ? m_gameScreenOutputs->Admitted(latest->WorldId()) : nullptr;
        const auto frame = admitted ? admitted->source : latest;
        frames.push_back(frame);
        m_gameSources.emplace(frame->WorldId(), frame);
    }
    const auto selected = m_gameSources.find(PrimaryScreenWorldId());
    const auto primary = selected == m_gameSources.end() ? nullptr : selected->second;
    if (m_gameCameraCacheValid && frames == m_cachedGameFrames && primary == m_cachedGameFrame)
        return m_cachedGameCameras;
    m_cachedGameFrames = std::move(frames);
    m_cachedGameFrame = primary;
    m_cachedGameCameras.clear();
    m_cachedGameCamera = primary ? MainScreenCamera(*primary) : nullptr;
    std::unordered_set<uint64_t> retained;
    for (const auto &frame : m_cachedGameFrames) {
        bool hasScreenCamera = false;
        for (const auto &view : frame->Views()) {
            if (view.editorView)
                continue;
            m_cachedGameCameras.push_back(&view);
            retained.insert(view.cameraId);
            hasScreenCamera |= !view.renderToTexture;
        }
        if (m_gameScreenOutputs) {
            if (!runtimeManaged)
                m_gameScreenOutputs->ObserveScreenCamera(frame->WorldId(), hasScreenCamera);
            if (!hasScreenCamera)
                (void)m_gameScreenOutputs->ValidateColorContract(frame->WorldId(), {}, false);
        }
    }
    std::vector<uint64_t> removed;
    if (!runtimeManaged) {
        auto waiting = m_initialFullscreenShaderLoads.find(SceneManager::Instance().AuthoringWorld().id);
        if (waiting != m_initialFullscreenShaderLoads.end()) {
            auto &cameras = waiting->second;
            for (auto it = cameras.begin(); it != cameras.end();)
                it = retained.count(it->first) ? std::next(it) : cameras.erase(it);
        }
    }
    for (const auto &[camera, graph] : m_gameRenderGraphs)
        if (!retained.count(camera))
            removed.push_back(camera);
    for (const auto camera : removed)
        RetireGameCameraGraph(camera);
    m_gameCameraCacheValid = true;
    const auto main =
        m_cachedGameCamera ? m_gameRenderGraphs.find(m_cachedGameCamera->cameraId) : m_gameRenderGraphs.end();
    m_gameRenderGraph = main == m_gameRenderGraphs.end() ? nullptr : main->second.get();
    return m_cachedGameCameras;
}

const RenderViewData *InxRenderer::FindGameCameraCached()
{
    (void)FindGameCamerasCached();
    return m_cachedGameCamera;
}

} // namespace infernux
