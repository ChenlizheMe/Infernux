#include "InxRenderer.h"

#include "GameScreenOutputs.h"
#include "RenderWorld.h"
#include "ScenePickingService.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "ScriptableRenderContext.h"
#include "gui/InxGUI.h"
#include "host/RendererBackendHost.h"
#include "particle/ParticleGpuCollisionScene.h"
#include "particle/ParticleGpuSystemManager.h"
#include "rhi/RhiComputeKernel.h"

#include <algorithm>
#include <function/scene/Camera.h>
#include <memory>
#include <unordered_map>
#include <vector>

namespace infernux
{

void InxRenderer::ConfigureFrameSubmission()
{
    m_vkCore->SetFramePreSetupBuilder([this](rhi::FrameSubmissionHost &submission,
                                             std::vector<uint32_t> &extraSetupDependencies,
                                             bool particleComputeScheduled) {
        if (m_particleCollisionPendingDevice)
            for (const auto &buffer :
                 {m_particleCollisionPendingDevice->records, m_particleCollisionPendingDevice->header,
                  m_particleCollisionPendingDevice->gridOffsets, m_particleCollisionPendingDevice->gridRefs}) {
                m_vkCore->RegisterFrameBufferReadDependency(buffer->GetLastWriteSubmission(),
                                                            rhi::PipelineStage::Transfer);
                submission.Retain(buffer);
            }
        if (m_particleGpuSystemManager && m_frameWorkOwner) {
            rhi::ComputeHost host(m_vkCore->GetRhiDevice(), m_vkCore->PrepareComputeQueue());
            m_particleGpuSystemManager->PrepareStateCaptures(submission, host, *m_frameWorkOwner);
        }
        std::vector<SceneRenderGraph *> scheduledGraphs;
        scheduledGraphs.reserve(m_viewSchedule.order.size());
        for (const auto index : m_viewSchedule.order)
            scheduledGraphs.push_back(m_scheduledViews[index].graph);
        const uint32_t initializeImages =
            m_vkCore->AppendPersistentTextureInitializations(submission, *m_gui, scheduledGraphs);
        if (initializeImages != 0)
            extraSetupDependencies.push_back(initializeImages);
        const auto collectOwnershipReleases = [&](SceneRenderGraph *graph) {
            if (!graph || !graph->HasCompiledGraph())
                return;
            const auto &viewContext = graph->GetRenderViewContext();
            for (const rhi::QueueRole sourceQueue :
                 {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer}) {
                if (!graph->HasExternalQueueOwnershipReleases(sourceQueue))
                    continue;
                extraSetupDependencies.push_back(submission.AddWork(
                    viewContext.device, sourceQueue, rhi::SubmissionDomain::Frame, viewContext.id,
                    rhi::PipelineStage::AllCommands,
                    initializeImages ? std::vector<uint32_t>{initializeImages} : std::vector<uint32_t>{},
                    [graph, sourceQueue](rhi::CommandRecordingHandle command) {
                        return graph->RecordExternalQueueOwnershipReleases(sourceQueue, command);
                    },
                    "SceneGraph/OwnershipRelease"));
            }
        };
        if (particleComputeScheduled) {
            collectOwnershipReleases(m_sceneRenderGraph.get());
            collectOwnershipReleases(m_sceneCameraPreviewGraph.get());
            for (const auto &[cameraId, graph] : m_gameRenderGraphs) {
                (void)cameraId;
                collectOwnershipReleases(graph.get());
            }
        } else {
            for (const auto index : m_viewSchedule.order)
                collectOwnershipReleases(m_scheduledViews[index].graph);
        }
        for (const auto &graph : m_retiringGameGraphs) {
            collectOwnershipReleases(graph.get());
            submission.Retain(graph);
            submission.OnAccepted([this, graph](rhi::SubmissionTicket) {
                m_retiringGameGraphs.erase(std::remove(m_retiringGameGraphs.begin(), m_retiringGameGraphs.end(), graph),
                                           m_retiringGameGraphs.end());
            });
        }
        return true;
    });
    m_vkCore->SetFrameSubmissionBuilder([this](rhi::FrameSubmissionHost &submission,
                                               const std::vector<uint32_t> &frameDependencies,
                                               uint32_t particleComputeWorkItem,
                                               std::vector<uint32_t> &presentationDependencies) {
        m_guiTargetEncodings.clear();
        const bool sceneViewActive = ((m_sceneViewVisible || HasPendingCapture(CaptureSource::Scene) ||
                                       (m_scenePickingService && m_scenePickingService->HasPendingRecord())) &&
                                      m_sceneRenderTarget && m_sceneRenderTarget->IsReady() &&
                                      m_sceneRenderTarget->GetWidth() > 1 && m_sceneRenderTarget->GetHeight() > 1);
        const auto activateView = [this](SceneRenderGraph *graph) {
            if (!graph)
                return;
            m_vkCore->SetDrawBufferBindings(&graph->GetComputeBufferBindings());
            m_vkCore->SetDrawCalls(graph->HasCachedDrawCalls() ? &graph->GetCachedDrawCalls() : nullptr, false,
                                   graph->GetObjectBindingIdentity());
            m_vkCore->SetShadowDrawCalls(graph->HasCachedShadowDrawCalls() ? &graph->GetCachedShadowDrawCalls()
                                                                           : nullptr,
                                         false, graph->GetCachedShadowMeshIdentity());
        };

        const auto appendView = [&](SceneRenderGraph *graph, bool sceneView, const glm::mat4 &view,
                                    const std::vector<uint32_t> &predecessors,
                                    const std::vector<uint32_t> *earlierScreenCameras, uint32_t &finalWorkItem,
                                    const std::shared_ptr<GameScreenStatisticsCapture> &statistics) {
            if (!graph || !graph->HasCompiledGraph())
                return true;
            graph->SetDrawViewMatrix(view);
            const auto &appliedPlan = graph->GetAppliedPlan();
            if (appliedPlan && appliedPlan->world && appliedPlan->draws.empty() && appliedPlan->commands.empty()) {
                m_vkCore->CaptureResidentPoseValues(appliedPlan->world->DevicePoseValues(), graph->GetCachedDrawCalls(),
                                                    graph->GetCachedShadowDrawCalls());
            } else {
                m_vkCore->CaptureResidentGeometryReads(graph->GetCachedDrawCalls(), graph->GetCachedShadowDrawCalls());
            }
            const auto &viewContext = graph->GetRenderViewContext();
            submission.Retain(graph->AcquireComputeReadValues());
            if (const auto &materials = graph->GetWorldRayMaterialPublication())
                submission.Retain(std::const_pointer_cast<raytracing::RayWorldMaterialPublication>(materials));
            std::vector<uint32_t> graphDependencies = predecessors;
            if (particleComputeWorkItem != 0)
                graphDependencies.push_back(particleComputeWorkItem);
            const auto completeView = [this, graph, sceneView, statistics](rhi::CommandRecordingHandle command) {
                if (!graph->CompleteSubmissionExecution(command))
                    return false;
                if (statistics)
                    graph->RecordMeshStatistics(command, *statistics);
                if (auto *target = graph->GetOutputTarget(); target && target->GetImGuiTextureId())
                    m_guiTargetEncodings.emplace_back(target, graph->OutputDisplayEncoded());
                if (sceneView && m_scenePickingService && m_scenePickingService->HasPendingRecord() &&
                    m_sceneRenderTarget) {
                    m_scenePickingService->Record(command, m_sceneRenderTarget->GetWidth(),
                                                  m_sceneRenderTarget->GetHeight(), *graph, graph->GetCachedView());
                }
                return true;
            };
            const bool joinsScreenStack = earlierScreenCameras && !earlierScreenCameras->empty();
            const bool finishWithGraph = !joinsScreenStack && graph->HasSingleGraphicsBatch();
            auto range = submission.AppendSceneGraph(
                *graph, graphDependencies,
                [graph, activateView](uint32_t batchIndex, rhi::CommandRecordingHandle) {
                    activateView(graph);
                    return batchIndex != 0 || graph->PrepareSubmissionExecution();
                },
                finishWithGraph ? rhi::FrameSubmissionHost::GraphCompletionHook(completeView)
                                : rhi::FrameSubmissionHost::GraphCompletionHook{},
                statistics ? statistics->totals : nullptr);
            if (range.Empty())
                return false;
            if (statistics)
                ++statistics->totals->cameras;
            const uint64_t previewId = viewContext.kind == rhi::RenderViewKind::Preview ? m_sceneCameraPreviewId : 0;
            const auto publication = graph->PreparePublication(m_graphEventInterests);
            const auto &camera = graph->GetCachedCameraView();
            const SceneFrameStamp sceneFrame{camera.worldId, camera.simulationEpoch, camera.completedWorldFrame, true,
                                             camera.viewProjection};
            const auto sceneTargetGeneration = m_sceneRenderTargetGeneration;

            uint32_t finalize = range.workItems.back();
            if (!finishWithGraph) {
                if (joinsScreenStack)
                    range.terminals.insert(range.terminals.end(), earlierScreenCameras->begin(),
                                           earlierScreenCameras->end());
                finalize = submission.AddWork(
                    viewContext.device, rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame, viewContext.id,
                    rhi::PipelineStage::AllCommands, std::move(range.terminals),
                    [graph, activateView, completeView](rhi::CommandRecordingHandle command) {
                        activateView(graph);
                        return completeView(command);
                    },
                    "SceneGraph/Finalize");
            }
            submission.OnWorkAccepted(finalize, [this, graph, previewId, publication, sceneView, sceneFrame,
                                                 sceneTargetGeneration](rhi::SubmissionTicket ticket) {
                graph->CommitSubmissionExecution();
                if (sceneView) {
                    m_consumedSceneFrame = sceneFrame;
                    m_sceneRenderedWorldId = sceneFrame.world;
                    m_sceneRenderedTargetGeneration = sceneTargetGeneration;
                }
                if (previewId)
                    m_sceneCameraPreviewRenderedId = previewId;
                if (publication)
                    publication->Accept(ticket, m_graphEvents);
            });
            presentationDependencies.push_back(finalize);
            finalWorkItem = finalize;
            return true;
        };

        struct ScreenStack
        {
            uint32_t firstView = 0;
            uint32_t finalView = 0;
            uint32_t preserveWork = 0;
            std::vector<uint32_t> earlierCameras;
            std::vector<std::shared_ptr<const std::vector<std::string>>> cameraShaderGuids;
            std::shared_ptr<GameScreenStatisticsCapture> statistics;
        };
        std::vector<uint32_t> viewFinals(m_scheduledViews.size());
        std::unordered_map<uint64_t, ScreenStack> screenStacks;
        for (const auto index : m_viewSchedule.order) {
            const auto *graph = m_scheduledViews[index].graph;
            const auto &camera = graph->GetCachedCameraView();
            if (graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game && !camera.renderToTexture) {
                auto [stack, inserted] = screenStacks.try_emplace(camera.worldId);
                if (inserted)
                    stack->second.firstView = index;
                stack->second.finalView = index;
            }
        }
        for (const auto index : m_viewSchedule.order) {
            const auto &view = m_scheduledViews[index];
            std::vector<uint32_t> dependencies = frameDependencies;
            const auto &camera = view.graph->GetCachedCameraView();
            ScreenStack *stack = nullptr;
            if (view.graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game && !camera.renderToTexture) {
                stack = &screenStacks.at(camera.worldId);
                if (stack->firstView == index) {
                    if (camera.worldId == m_gameStatisticsWorld) {
                        const auto output = GameScreens().Find(camera.worldId);
                        if (output->statisticsRequested || output->statisticsAcceptedGeneration != output->generation)
                            stack->statistics = std::make_shared<GameScreenStatisticsCapture>();
                    }
                    const bool partial = camera.rect != glm::vec4(0, 0, 1, 1);
                    const bool preserveColor = PreservesCameraScreenColor(camera.rect, camera.clearFlags);
                    const bool preserveDepth = partial || camera.clearFlags == CameraClearFlags::DontClear;
                    stack->preserveWork = GameScreens().AppendPreserve(submission, camera.worldId, frameDependencies,
                                                                       preserveColor, preserveDepth);
                }
                if (stack->preserveWork)
                    dependencies.push_back(stack->preserveWork);
            }
            for (const auto producer : m_viewSchedule.predecessors[index])
                dependencies.push_back(viewFinals[producer]);
            const bool completesScreen = stack && stack->finalView == index;
            const auto *earlier = completesScreen ? &stack->earlierCameras : nullptr;
            if (!appendView(view.graph, view.scene, view.graph->GetCachedView(), dependencies, earlier,
                            viewFinals[index], stack ? stack->statistics : nullptr))
                return false;
            if (stack && viewFinals[index]) {
                if (const auto &plan = view.graph->GetAppliedPlan();
                    plan && plan->graph && plan->graph->fullscreenShaderGuids)
                    stack->cameraShaderGuids.push_back(plan->graph->fullscreenShaderGuids);
                if (completesScreen)
                    GameScreens().PublishOnCompletion(submission, camera.worldId, m_gameSources.at(camera.worldId),
                                                      viewFinals[index], stack->statistics,
                                                      std::move(stack->cameraShaderGuids));
                else
                    stack->earlierCameras.push_back(viewFinals[index]);
            }
        }

        if (sceneViewActive && m_sceneRenderGraph)
            activateView(m_sceneRenderGraph.get());

        return true;
    });
}

} // namespace infernux
